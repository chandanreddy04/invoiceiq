"""
Tests for balance_service - the one definition of "how much is still
owed on this invoice". Deterministic, no LLM.
"""

from datetime import date, timedelta
from decimal import Decimal

from app.models.models import (
    CreditNote, Invoice, InvoiceDirection, InvoiceStatus, Payment, PaymentStatus,
)
from app.services import balance_service


def make_invoice(db_session, org, customer, total, number="INV-1"):
    invoice = Invoice(
        organization_id=org.id, direction=InvoiceDirection.outgoing, invoice_number=number,
        customer_id=customer.id, invoice_date=date(2026, 5, 1), due_date=date(2026, 5, 1) + timedelta(days=30),
        subtotal=total, tax=Decimal("0"), discount=Decimal("0"), total=total, currency="USD",
        payment_status=PaymentStatus.unpaid, invoice_status=InvoiceStatus.validated,
    )
    db_session.add(invoice)
    db_session.commit()
    db_session.refresh(invoice)
    return invoice


def add_payment(db_session, invoice, amount):
    db_session.add(Payment(invoice_id=invoice.id, amount=Decimal(amount), paid_date=date(2026, 6, 1), status="completed"))
    db_session.commit()


def add_credit(db_session, org, invoice, amount):
    db_session.add(CreditNote(
        organization_id=org.id, invoice_id=invoice.id, credit_note_number="CN-X", reason="test",
        amount=Decimal(amount), currency="USD", created_by="t@example.com",
    ))
    db_session.commit()


def test_untouched_invoice_owes_its_full_total(db_session, org, customer):
    invoice = make_invoice(db_session, org, customer, Decimal("100.00"))
    assert balance_service.remaining_balance(db_session, invoice) == Decimal("100.00")


def test_payments_reduce_the_balance(db_session, org, customer):
    invoice = make_invoice(db_session, org, customer, Decimal("100.00"))
    add_payment(db_session, invoice, "80.00")
    assert balance_service.remaining_balance(db_session, invoice) == Decimal("20.00")


def test_credit_notes_reduce_the_balance(db_session, org, customer):
    invoice = make_invoice(db_session, org, customer, Decimal("100.00"))
    add_credit(db_session, org, invoice, "30.00")
    assert balance_service.remaining_balance(db_session, invoice) == Decimal("70.00")


def test_payments_and_credits_both_count(db_session, org, customer):
    invoice = make_invoice(db_session, org, customer, Decimal("100.00"))
    add_payment(db_session, invoice, "50.00")
    add_credit(db_session, org, invoice, "30.00")
    assert balance_service.remaining_balance(db_session, invoice) == Decimal("20.00")


def test_balance_never_goes_below_zero(db_session, org, customer):
    invoice = make_invoice(db_session, org, customer, Decimal("100.00"))
    add_payment(db_session, invoice, "120.00")  # an overpayment
    assert balance_service.remaining_balance(db_session, invoice) == Decimal("0")


def test_other_invoices_payments_are_not_counted(db_session, org, customer):
    first = make_invoice(db_session, org, customer, Decimal("100.00"), number="INV-A")
    second = make_invoice(db_session, org, customer, Decimal("100.00"), number="INV-B")
    add_payment(db_session, first, "100.00")
    assert balance_service.remaining_balance(db_session, second) == Decimal("100.00")


def test_balance_comes_from_payment_rows_not_the_paid_label(db_session, org, customer):
    """payment_status is a label a person can flip by hand with no money
    behind it; the ledger of record is the Payment rows."""
    invoice = make_invoice(db_session, org, customer, Decimal("100.00"))
    invoice.payment_status = PaymentStatus.paid
    db_session.commit()
    assert balance_service.remaining_balance(db_session, invoice) == Decimal("100.00")


def test_batch_matches_single_and_handles_empty(db_session, org, customer):
    a = make_invoice(db_session, org, customer, Decimal("100.00"), number="INV-A")
    b = make_invoice(db_session, org, customer, Decimal("250.00"), number="INV-B")
    add_payment(db_session, a, "40.00")
    add_credit(db_session, org, b, "50.00")

    batch = balance_service.remaining_balances(db_session, [a, b])

    assert batch == {a.id: Decimal("60.00"), b.id: Decimal("200.00")}
    assert batch[a.id] == balance_service.remaining_balance(db_session, a)
    assert balance_service.remaining_balances(db_session, []) == {}
