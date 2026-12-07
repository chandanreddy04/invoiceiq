"""
Editing an invoice must not leave it with the risk, review status and
categories of the invoice it USED to be (2026-09-06 QA audit, P1), and a
rejected edit must change nothing. Deterministic; the LLM is unreachable
in these tests, so the agents use their documented fallbacks.
"""

from datetime import date, timedelta
from decimal import Decimal

import pytest

from app.models.models import (
    AgentLog, ApprovalRequest, CreditNote, FraudFlag, Invoice, InvoiceStatus, Payment, PaymentStatus,
)
from app.schemas.invoice import InvoiceCreate, InvoiceItemCreate, InvoiceUpdate
from app.services import invoice_service
from app.services.validation_service import InvoiceValidationError


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    import ollama

    def down(*a, **k):
        raise ConnectionError("no LLM in this test")
    monkeypatch.setattr(ollama, "chat", down)


HIGH = Decimal("0.7")      # fraud_risk_agent.HIGH_RISK_THRESHOLD: at or above this an invoice goes to review


@pytest.fixture
def established_customer(db_session, org):
    """A customer added long ago. The default `customer` fixture is brand new, which scores
    0.30 'new party' risk by itself - and with a 100x amount (0.45) reaches the 0.7 review bar."""
    from app.models.models import Customer
    from app.utils.time import utcnow_naive
    c = Customer(organization_id=org.id, name="Old Customer", email="old@test.example", created_at=utcnow_naive() - timedelta(days=400))
    db_session.add(c)
    db_session.commit()
    db_session.refresh(c)
    return c


def make(db, org, customer, number="INV-1", price="100", **kw):
    payload = InvoiceCreate(
        direction="outgoing", invoice_number=number, customer_id=customer.id,
        invoice_date=date.today() - timedelta(days=20), due_date=date.today() + timedelta(days=10),
        tax=Decimal("0"), discount=Decimal("0"), currency="USD",
        items=[InvoiceItemCreate(description="Flour", quantity=Decimal("1"), unit_price=Decimal(price))],
        **kw,
    )
    # a history for the customer so amounts have something to be compared against
    return invoice_service.create_invoice(db, org.id, payload)


def seed_history(db, org, customer):
    for n, price in (("H-1", "100"), ("H-2", "110"), ("H-3", "95")):
        make(db, org, customer, number=n, price=price)


def edit_price(db, invoice, price):
    return invoice_service.update_invoice(db, invoice, InvoiceUpdate(
        items=[InvoiceItemCreate(description="Flour", quantity=Decimal("1"), unit_price=Decimal(price))],
    ))


def pending_requests(db, invoice):
    return db.query(ApprovalRequest).filter(
        ApprovalRequest.related_id == invoice.id, ApprovalRequest.type == "high_risk_invoice", ApprovalRequest.status == "pending",
    ).count()


# --------------------------------------------------------------- risk re-check
def test_the_audits_case_a_clean_invoice_edited_to_a_huge_amount_is_escalated(db_session, org, customer):
    seed_history(db_session, org, customer)
    inv = make(db_session, org, customer, number="INV-EDIT", price="100")
    assert inv.invoice_status == InvoiceStatus.validated and inv.risk_score < HIGH

    edit_price(db_session, inv, "100000")

    db_session.refresh(inv)
    assert inv.risk_score >= HIGH
    assert inv.invoice_status == InvoiceStatus.pending_review
    assert pending_requests(db_session, inv) == 1
    assert db_session.query(FraudFlag).filter(FraudFlag.invoice_id == inv.id).count() == 2     # create + edit


def test_a_big_jump_alone_updates_the_score_but_is_not_escalated_by_policy(db_session, org, established_customer):
    """Same rule as at creation: one strong signal by itself stays below the 0.7 review bar.
    What the audit found was a STALE score; now the score always reflects the invoice as it is."""
    seed_history(db_session, org, established_customer)
    inv = make(db_session, org, established_customer, number="INV-SPIKE")
    assert inv.risk_score == Decimal("0.000")

    edit_price(db_session, inv, "100000")

    db_session.refresh(inv)
    assert inv.risk_score == Decimal("0.450") and inv.invoice_status == InvoiceStatus.validated


def test_the_recheck_is_logged_as_an_edit_on_agent_activity(db_session, org, customer):
    seed_history(db_session, org, customer)
    inv = make(db_session, org, customer, number="INV-LOG")
    edit_price(db_session, inv, "100000")
    logs = db_session.query(AgentLog).filter(AgentLog.invoice_id == inv.id, AgentLog.agent_name == "fraud_risk_agent").all()
    assert any("EDIT of invoice" in (l.input_summary or "") for l in logs)


def test_a_second_edit_while_waiting_for_review_does_not_stack_requests(db_session, org, customer):
    seed_history(db_session, org, customer)
    inv = make(db_session, org, customer, number="INV-TWICE")
    edit_price(db_session, inv, "100000")
    edit_price(db_session, inv, "120000")
    assert pending_requests(db_session, inv) == 1 and inv.invoice_status == InvoiceStatus.pending_review


def test_an_edit_can_never_quietly_clear_an_invoice_awaiting_review(db_session, org, customer):
    """Edit the amount back down while the owner has not decided yet: it stays in review."""
    seed_history(db_session, org, customer)
    inv = make(db_session, org, customer, number="INV-DOWN")
    edit_price(db_session, inv, "100000")
    edit_price(db_session, inv, "100")
    db_session.refresh(inv)
    assert inv.invoice_status == InvoiceStatus.pending_review and pending_requests(db_session, inv) == 1
    assert inv.risk_score < HIGH                               # but the score itself is up to date


def test_an_approval_does_not_survive_an_edit_that_is_still_risky(db_session, org, customer):
    seed_history(db_session, org, customer)
    inv = make(db_session, org, customer, number="INV-APPR")
    edit_price(db_session, inv, "100000")
    inv.invoice_status = InvoiceStatus.approved                # the owner approved the 100,000 invoice
    for r in db_session.query(ApprovalRequest).filter(ApprovalRequest.related_id == inv.id):
        r.status = "approved"
    db_session.commit()

    edit_price(db_session, inv, "150000")                      # ...then it was changed after approval

    db_session.refresh(inv)
    assert inv.invoice_status == InvoiceStatus.pending_review and pending_requests(db_session, inv) == 1


def test_an_approved_invoice_edited_to_something_unremarkable_returns_to_validated(db_session, org, customer):
    seed_history(db_session, org, customer)
    inv = make(db_session, org, customer, number="INV-APPR2")
    edit_price(db_session, inv, "100000")
    inv.invoice_status = InvoiceStatus.approved
    db_session.commit()
    edit_price(db_session, inv, "105")
    db_session.refresh(inv)
    assert inv.invoice_status == InvoiceStatus.validated


def test_a_rejected_invoice_stays_rejected_after_an_edit(db_session, org, customer):
    seed_history(db_session, org, customer)
    inv = make(db_session, org, customer, number="INV-REJ")
    inv.invoice_status = InvoiceStatus.rejected
    db_session.commit()
    edit_price(db_session, inv, "100000")
    db_session.refresh(inv)
    assert inv.invoice_status == InvoiceStatus.rejected and pending_requests(db_session, inv) == 0
    assert inv.risk_score >= HIGH


def test_changing_the_party_or_the_number_also_triggers_a_recheck(db_session, org, customer):
    seed_history(db_session, org, customer)
    inv = make(db_session, org, customer, number="INV-NUM")
    before = db_session.query(FraudFlag).filter(FraudFlag.invoice_id == inv.id).count()
    invoice_service.update_invoice(db_session, inv, InvoiceUpdate(invoice_number="INV-NUM-2"))
    assert db_session.query(FraudFlag).filter(FraudFlag.invoice_id == inv.id).count() == before + 1


def test_a_form_resubmitted_unchanged_does_not_rerun_anything(db_session, org, customer):
    inv = make(db_session, org, customer, number="INV-SAME")
    flags = db_session.query(FraudFlag).filter(FraudFlag.invoice_id == inv.id).count()
    invoice_service.update_invoice(db_session, inv, InvoiceUpdate(
        invoice_number=inv.invoice_number, customer_id=inv.customer_id, invoice_date=inv.invoice_date, due_date=inv.due_date,
        tax=inv.tax, discount=inv.discount, currency=inv.currency,
        items=[InvoiceItemCreate(description="Flour", quantity=Decimal("1"), unit_price=Decimal("100"))],
    ))
    assert db_session.query(FraudFlag).filter(FraudFlag.invoice_id == inv.id).count() == flags


def test_marking_paid_is_not_a_material_edit(db_session, org, customer):
    inv = make(db_session, org, customer, number="INV-PAID")
    flags = db_session.query(FraudFlag).filter(FraudFlag.invoice_id == inv.id).count()
    invoice_service.update_invoice(db_session, inv, InvoiceUpdate(payment_status=PaymentStatus.paid))
    assert db_session.query(FraudFlag).filter(FraudFlag.invoice_id == inv.id).count() == flags


# ------------------------------------------------------------ classification
def test_only_new_line_items_are_classified_after_an_edit(db_session, org, customer):
    inv = make(db_session, org, customer, number="INV-CAT")
    inv.items[0].category = "Raw Ingredients"                 # a category a person or the agent already settled
    db_session.commit()

    invoice_service.update_invoice(db_session, inv, InvoiceUpdate(items=[
        InvoiceItemCreate(description="Flour", quantity=Decimal("1"), unit_price=Decimal("100")),
        InvoiceItemCreate(description="Delivery van rental", quantity=Decimal("1"), unit_price=Decimal("50")),
    ]))

    db_session.refresh(inv)
    cats = {i.description: i.category for i in inv.items}
    assert cats["Flour"] == "Raw Ingredients"                 # untouched
    assert cats["Delivery van rental"] is not None            # was uncategorized -> now has one (fallback "Other" with no LLM)


# ---------------------------------------------------- rejected edits change nothing
def test_a_duplicate_invoice_number_is_refused_on_edit_as_it_is_on_create(db_session, org, customer):
    make(db_session, org, customer, number="TAKEN")
    inv = make(db_session, org, customer, number="MINE")
    with pytest.raises(InvoiceValidationError, match="already exists"):
        invoice_service.update_invoice(db_session, inv, InvoiceUpdate(invoice_number="TAKEN"))
    db_session.refresh(inv)
    assert inv.invoice_number == "MINE"


def test_keeping_your_own_number_is_not_a_duplicate(db_session, org, customer):
    inv = make(db_session, org, customer, number="MINE")
    invoice_service.update_invoice(db_session, inv, InvoiceUpdate(invoice_number="MINE", currency="USD"))


def test_a_due_date_before_the_invoice_date_is_refused_even_without_line_items(db_session, org, customer):
    inv = make(db_session, org, customer, number="INV-DATE")
    with pytest.raises(InvoiceValidationError, match="Due date"):
        invoice_service.update_invoice(db_session, inv, InvoiceUpdate(due_date=inv.invoice_date - timedelta(days=1)))
    db_session.refresh(inv)
    assert inv.due_date > inv.invoice_date


def test_the_total_cannot_be_cut_below_what_is_already_paid(db_session, org, customer):
    inv = make(db_session, org, customer, number="INV-LOW", price="100")
    db_session.add(Payment(invoice_id=inv.id, amount=Decimal("80.00"), paid_date=date.today(), status="completed"))
    db_session.commit()
    with pytest.raises(InvoiceValidationError, match="credit note"):
        edit_price(db_session, inv, "50")
    db_session.refresh(inv)
    assert inv.total == Decimal("100.00") and inv.items[0].unit_price == Decimal("100.00")
    edit_price(db_session, inv, "90")                         # still covers the 80 paid: allowed


def test_paid_plus_credited_counts_toward_that_floor(db_session, org, customer):
    inv = make(db_session, org, customer, number="INV-CR", price="100")
    db_session.add(Payment(invoice_id=inv.id, amount=Decimal("50.00"), paid_date=date.today(), status="completed"))
    db_session.add(CreditNote(organization_id=org.id, invoice_id=inv.id, credit_note_number="CN-1", reason="t",
                              amount=Decimal("30.00"), currency="USD", created_by="t"))
    db_session.commit()
    with pytest.raises(InvoiceValidationError):
        edit_price(db_session, inv, "70")                     # 70 < 50 paid + 30 credited


def test_the_currency_cannot_change_once_money_is_recorded(db_session, org, customer):
    inv = make(db_session, org, customer, number="INV-CUR")
    db_session.add(Payment(invoice_id=inv.id, amount=Decimal("10.00"), paid_date=date.today(), status="completed"))
    db_session.commit()
    with pytest.raises(InvoiceValidationError, match="currency"):
        invoice_service.update_invoice(db_session, inv, InvoiceUpdate(currency="EUR"))
    db_session.refresh(inv)
    assert inv.currency == "USD"


def test_an_unpaid_invoice_may_still_change_currency(db_session, org, customer):
    inv = make(db_session, org, customer, number="INV-CUR2")
    invoice_service.update_invoice(db_session, inv, InvoiceUpdate(currency="EUR"))
    db_session.refresh(inv)
    assert inv.currency == "EUR"
