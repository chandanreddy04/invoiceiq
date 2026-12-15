"""
The Confirm button accepts a "likely" suggestion. The suggestion is saved when the
Reconciliation page loads, so by the time someone clicks, the suggested invoice may already
have been paid. Confirm must not record a second payment against it.
"""

from datetime import date, timedelta
from decimal import Decimal

from app.models.models import (
    AuditLog, BankTransaction, Customer, Invoice, InvoiceDirection, InvoiceStatus, Payment, PaymentStatus,
)
from tests.test_api import OWNER_EMAIL, OWNER_PASSWORD, client  # noqa: F401

# Far enough from the due date (more than 45 days) that a match is only "likely",
# so it is suggested rather than paid automatically.
DUE = date.today() - timedelta(days=120)


def _session():
    from app.database.session import get_db
    from app.main import app
    return next(app.dependency_overrides[get_db]())


def _sign_in(client):
    client.post("/web/login", data={"email": OWNER_EMAIL, "password": OWNER_PASSWORD}, follow_redirects=False)


def _confirm(client, txn_id):
    return client.post(f"/web/reconciliation/{txn_id}/confirm", follow_redirects=False)


def _ledger(db):
    """One $500 invoice, and two $500 bank lines that both look like they could pay it."""
    customer = Customer(organization_id=1, name="Harbor Lane Bakery", email="h@test.example")
    db.add(customer)
    db.commit()
    invoice = Invoice(
        organization_id=1, direction=InvoiceDirection.outgoing, invoice_number="LIK-5120",
        customer_id=customer.id, invoice_date=DUE - timedelta(days=30), due_date=DUE,
        subtotal=Decimal("500.00"), total=Decimal("500.00"),
        payment_status=PaymentStatus.unpaid, invoice_status=InvoiceStatus.validated,
    )
    db.add(invoice)
    first = BankTransaction(organization_id=1, transaction_date=date.today(),
                            description="DEPOSIT 70412", amount=Decimal("500.00"))
    second = BankTransaction(organization_id=1, transaction_date=date.today(),
                             description="DEPOSIT 70413", amount=Decimal("500.00"))
    db.add_all([first, second])
    db.commit()
    return invoice, first, second


def test_both_lines_are_suggested_the_same_invoice(client):
    """The set-up the next test relies on: neither line is paid automatically,
    and both point at the one invoice."""
    db = _session()
    invoice, first, second = _ledger(db)
    _sign_in(client)

    client.get("/web/reconciliation")

    db.expire_all()
    for txn_id in (first.id, second.id):
        line = db.get(BankTransaction, txn_id)
        assert (line.status, line.match_confidence, line.suggested_invoice_id) == ("unmatched", "likely", invoice.id)
    assert db.query(Payment).count() == 0


def test_confirm_does_not_pay_an_invoice_that_is_already_paid(client):
    db = _session()
    invoice, first, second = _ledger(db)
    _sign_in(client)
    client.get("/web/reconciliation")      # both lines now suggest the same invoice

    _confirm(client, first.id)             # the invoice is now fully paid
    db.expire_all()
    assert db.get(Invoice, invoice.id).payment_status == PaymentStatus.paid

    response = _confirm(client, second.id)  # the stale suggestion on the other line

    assert response.headers["location"].endswith("msg=suggestion_stale")
    db.expire_all()
    payments = db.query(Payment).filter(Payment.invoice_id == invoice.id).all()
    assert len(payments) == 1, (
        f"invoice owed $500 but {len(payments)} payments totalling "
        f"${sum(p.amount for p in payments)} were recorded against it"
    )
    assert db.get(BankTransaction, second.id).status == "unmatched"
    refused = db.query(AuditLog).filter(AuditLog.action == "confirm_match_refused_stale").one()
    assert refused.entity_id == second.id


def test_after_a_refusal_the_page_explains_and_drops_the_old_suggestion(client):
    db = _session()
    invoice, first, second = _ledger(db)
    _sign_in(client)
    client.get("/web/reconciliation")
    _confirm(client, first.id)
    _confirm(client, second.id)

    page = client.get("/web/reconciliation?msg=suggestion_stale").text

    assert "the suggested invoice no longer owes this amount" in page
    db.expire_all()
    assert db.get(BankTransaction, second.id).suggested_invoice_id is None


def test_confirm_still_records_a_suggestion_that_fits(client):
    db = _session()
    invoice, first, _ = _ledger(db)
    _sign_in(client)
    client.get("/web/reconciliation")

    response = _confirm(client, first.id)

    assert response.headers["location"] == "/web/reconciliation"
    db.expire_all()
    paid = db.query(Payment).one()
    assert (paid.invoice_id, paid.amount, paid.bank_transaction_id) == (invoice.id, Decimal("500.00"), first.id)
    line = db.get(BankTransaction, first.id)
    assert (line.status, line.matched_invoice_id) == ("matched", invoice.id)
    assert db.get(Invoice, invoice.id).payment_status == PaymentStatus.paid


def test_a_partly_paid_invoice_is_refused_when_it_owes_less_than_the_line(client):
    """Paid in part some other way (here $200 by cheque): it now owes $300, not $500."""
    db = _session()
    invoice, first, _ = _ledger(db)
    _sign_in(client)
    client.get("/web/reconciliation")
    db.add(Payment(invoice_id=invoice.id, amount=Decimal("200.00"), paid_date=date.today(),
                   method="check", status="completed"))
    db.commit()

    response = _confirm(client, first.id)

    assert response.headers["location"].endswith("msg=suggestion_stale")
    assert db.query(Payment).count() == 1
