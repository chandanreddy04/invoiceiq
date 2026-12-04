"""
Every screen and document that says how much is owed must read the
balance (billed minus recorded payments and credit notes), not the
original total - the 2026-09-06 QA audit's "one remaining-balance
calculation for every financial surface". Deterministic, no LLM.
"""

from datetime import date, timedelta
from decimal import Decimal

import fitz

from app.agents import collections_agent, communication_agent, payment_ap_agent
from app.models.models import (
    CreditNote, Invoice, InvoiceDirection, InvoiceStatus, Payment, PaymentStatus,
)
from app.services import balance_service, invoice_pdf_service
from app.tools import invoice_tools

OVERDUE = date.today() - timedelta(days=10)


def make(db, org, party, number, total, direction=InvoiceDirection.outgoing, due=OVERDUE, paid=None, credited=None, status=PaymentStatus.unpaid):
    inv = Invoice(
        organization_id=org.id, direction=direction, invoice_number=number,
        customer_id=party.id if direction == InvoiceDirection.outgoing else None,
        vendor_id=party.id if direction == InvoiceDirection.incoming else None,
        invoice_date=due - timedelta(days=30), due_date=due,
        subtotal=Decimal(total), tax=Decimal("0"), discount=Decimal("0"), total=Decimal(total), currency="USD",
        payment_status=status, invoice_status=InvoiceStatus.validated,
    )
    db.add(inv)
    db.commit()
    if paid:
        db.add(Payment(invoice_id=inv.id, amount=Decimal(paid), paid_date=date.today(), status="completed"))
    if credited:
        db.add(CreditNote(organization_id=org.id, invoice_id=inv.id, credit_note_number=f"CN-{number}", reason="t",
                          amount=Decimal(credited), currency="USD", created_by="t"))
    db.commit()
    return inv


# ------------------------------------------------------------ balance helpers
def test_open_invoices_keeps_only_those_that_still_owe_money(db_session, org, customer):
    owing = make(db_session, org, customer, "A", "100.00", paid="40.00")
    make(db_session, org, customer, "B", "100.00", credited="100.00")                       # fully credited, label unpaid
    make(db_session, org, customer, "C", "100.00", status=PaymentStatus.paid)               # labelled paid
    found = balance_service.open_invoices(db_session, db_session.query(Invoice).all())
    assert [(i.invoice_number, i.balance_due) for i in found] == [("A", Decimal("60.00"))]
    assert found[0] is owing


def test_balance_due_falls_back_to_total_for_an_invoice_outside_any_session():
    inv = Invoice(total=Decimal("75.00"))
    assert balance_service.balance_due(inv) == Decimal("75.00")


# ------------------------------------------------------------------ dashboard
def test_outstanding_and_overdue_totals_are_what_is_still_owed(db_session, org, customer, vendor):
    make(db_session, org, customer, "AR-1", "500.00", paid="200.00")                        # owes 300, overdue
    make(db_session, org, customer, "AR-2", "100.00", credited="100.00")                    # owes nothing
    make(db_session, org, vendor, "AP-1", "400.00", direction=InvoiceDirection.incoming, due=date.today() + timedelta(days=5), paid="150.00")

    summary = invoice_tools.generate_financial_summary(db_session, org.id)

    assert summary["total_receivable_outstanding_by_currency"] == {"USD": Decimal("300.00")}
    assert summary["total_payable_outstanding_by_currency"] == {"USD": Decimal("250.00")}
    assert summary["overdue_total_by_currency"] == {"USD": Decimal("300.00")}
    assert summary["count_overdue"] == 1                      # the fully credited invoice is not overdue money
    assert summary["count_invoices"] == 3


def test_aging_buckets_total_the_balance_owed(db_session, org, customer):
    make(db_session, org, customer, "AR-1", "500.00", paid="450.00", due=date.today() - timedelta(days=40))
    stats = invoice_tools.get_dashboard_stats(db_session, org.id)
    bucket = next(b for b in stats["aging_report"] if b["label"] == "31-60")
    assert bucket["count"] == 1 and bucket["total_by_currency"] == {"USD": Decimal("50.00")}


# ------------------------------------------------------------------ collections
def test_collections_ranks_only_invoices_that_still_owe_and_carries_the_balance(db_session, org, customer):
    make(db_session, org, customer, "AR-OWES", "500.00", paid="200.00")
    make(db_session, org, customer, "AR-CREDITED", "500.00", credited="500.00")

    ranked, escalate = collections_agent.rank_outstanding_receivables(db_session, org.id)

    assert [(inv.invoice_number, inv.balance_due) for _, inv in ranked] == [("AR-OWES", Decimal("300.00"))]


def test_collections_amount_nudge_follows_the_balance_not_the_total(db_session, org, customer):
    big_but_nearly_paid = make(db_session, org, customer, "BIG", "20000.00", paid="19900.00")
    small = make(db_session, org, customer, "SMALL", "100.00")
    big_score, _ = collections_agent.compute_priority(big_but_nearly_paid)
    small_score, _ = collections_agent.compute_priority(small)
    assert abs(big_score - small_score) < 1e-6


def test_collections_summary_text_states_what_is_still_owed(db_session, org, customer):
    make(db_session, org, customer, "AR-1", "500.00", paid="200.00")
    ranked, escalate = collections_agent.rank_outstanding_receivables(db_session, org.id)
    prompt = collections_agent._narration_prompt(ranked, escalate)
    assert "$300.00 still owed" in prompt and "$500" not in prompt


# ----------------------------------------------------------------- payments (AP)
def test_payables_skip_a_fully_credited_bill_and_show_the_balance(db_session, org, vendor):
    make(db_session, org, vendor, "AP-OWES", "400.00", direction=InvoiceDirection.incoming, paid="100.00")
    make(db_session, org, vendor, "AP-CREDITED", "400.00", direction=InvoiceDirection.incoming, credited="400.00")

    ranked, held = payment_ap_agent.rank_unpaid_invoices(db_session, org.id)

    assert [(inv.invoice_number, inv.balance_due) for _, inv in ranked] == [("AP-OWES", Decimal("300.00"))]
    assert "$300.00 still owed" in payment_ap_agent._narration_prompt(ranked, held)


# ------------------------------------------------------------------------- PDF
def pdf_text(invoice) -> str:
    doc = fitz.open(stream=invoice_pdf_service.generate_invoice_pdf(invoice), filetype="pdf")
    return "\n".join(page.get_text() for page in doc)


def test_pdf_of_an_untouched_invoice_still_says_total_due(db_session, org, customer):
    inv = make(db_session, org, customer, "PDF-1", "500.00")
    text = pdf_text(inv)
    assert "Total Due: 500.00 USD" in text and "Balance Due" not in text


def test_pdf_of_a_part_paid_and_credited_invoice_shows_the_balance(db_session, org, customer):
    inv = make(db_session, org, customer, "PDF-2", "500.00", paid="300.00", credited="50.00")
    text = pdf_text(inv)
    assert "Invoice Total: 500.00 USD" in text
    assert "Paid: -300.00 USD" in text and "Credited: -50.00 USD" in text
    assert "Balance Due: 150.00 USD" in text


# -------------------------------------------------------------------- reminders
def test_a_reminder_asks_for_what_is_still_owed(db_session, org, customer, monkeypatch):
    import ollama

    def broken(*a, **k):
        raise ConnectionError("no LLM")
    monkeypatch.setattr(ollama, "chat", broken)
    inv = make(db_session, org, customer, "REM-1", "500.00", paid="350.00")

    draft = communication_agent.draft_reminder(db_session, inv)

    assert "150.00 USD still owed" in draft.body and "of an original 500.00" in draft.body
