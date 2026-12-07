"""
Above the owner-approval limit (5000 by default) only the account owner may record money
or mark an invoice paid - by every route a person has. Before this, only the newer
reconciliation buttons checked; a bookkeeper could use the older ones, or simply mark
the invoice paid.
"""

from datetime import date, timedelta
from decimal import Decimal

import pytest

from app.models.models import (
    AuditLog, BankTransaction, Customer, Invoice, InvoiceDirection, InvoiceItem, InvoiceStatus, Payment, PaymentStatus,
)
from app.services import api_key_service, on_account_service
from tests.test_api import BOOKKEEPER_EMAIL, BOOKKEEPER_PASSWORD, OWNER_EMAIL, OWNER_PASSWORD, client  # noqa: F401

DUE = date.today() - timedelta(days=3)


def _session():
    from app.database.session import get_db
    from app.main import app
    return next(app.dependency_overrides[get_db]())


def _customer(db, name="Big Buyer"):
    c = Customer(organization_id=1, name=name, email="big@test.example")
    db.add(c)
    db.commit()
    return c


def _invoice(db, customer, number, total, due=DUE, status=PaymentStatus.unpaid):
    inv = Invoice(
        organization_id=1, direction=InvoiceDirection.outgoing, invoice_number=number, customer_id=customer.id,
        invoice_date=due - timedelta(days=30), due_date=due, subtotal=Decimal(total), total=Decimal(total),
        payment_status=status, invoice_status=InvoiceStatus.validated,
    )
    inv.items = [InvoiceItem(description="Goods", quantity=1, unit_price=Decimal(total), line_total=Decimal(total))]
    db.add(inv)
    db.commit()
    return inv


def _bank(db, amount, description="BIG BUYER"):
    txn = BankTransaction(organization_id=1, transaction_date=date.today(), description=description, amount=Decimal(amount))
    db.add(txn)
    db.commit()
    return txn


def _as_bookkeeper(client):
    client.post("/web/login", data={"email": BOOKKEEPER_EMAIL, "password": BOOKKEEPER_PASSWORD}, follow_redirects=False)


def _as_owner(client):
    client.post("/web/login", data={"email": OWNER_EMAIL, "password": OWNER_PASSWORD}, follow_redirects=False)


def _status(db, inv):
    db.expire_all()
    return db.get(Invoice, inv.id).payment_status


def _edit_form(inv, **changes):
    data = {
        "invoice_number": inv.invoice_number, "customer_id": inv.customer_id, "invoice_date": str(inv.invoice_date),
        "due_date": str(inv.due_date), "tax": "0", "discount": "0", "currency": "USD", "payment_terms": "Net 30",
        "payment_status": "paid", "item_description_0": "Goods", "item_quantity_0": "1", "item_unit_price_0": str(inv.total),
    }
    data.update(changes)
    return data


# ------------------------------------------------------------------ marking an invoice paid
def test_bulk_mark_paid_skips_large_invoices_for_a_bookkeeper_and_says_so(client):
    db = _session()
    buyer = _customer(db)
    large, small = _invoice(db, buyer, "BIG-1", "7500.00"), _invoice(db, buyer, "SMALL-1", "80.00")
    _as_bookkeeper(client)

    response = client.post("/web/invoices/bulk-mark-paid", data={"invoice_ids": [large.id, small.id]}, follow_redirects=False)

    assert _status(db, large) == PaymentStatus.unpaid and _status(db, small) == PaymentStatus.paid
    assert "needs_owner=1" in response.headers["location"]
    assert "only the account owner can do that" in client.get(response.headers["location"]).text
    assert db.query(AuditLog).filter(AuditLog.action == "mark_paid_refused_needs_owner").count() == 1


def test_the_owner_can_bulk_mark_a_large_invoice_paid(client):
    db = _session()
    large = _invoice(db, _customer(db), "BIG-1", "7500.00")
    _as_owner(client)

    client.post("/web/invoices/bulk-mark-paid", data={"invoice_ids": [large.id]}, follow_redirects=False)

    assert _status(db, large) == PaymentStatus.paid


def test_exactly_the_limit_is_still_allowed(client):
    db = _session()
    inv = _invoice(db, _customer(db), "EVEN-1", "5000.00")
    _as_bookkeeper(client)

    client.post("/web/invoices/bulk-mark-paid", data={"invoice_ids": [inv.id]}, follow_redirects=False)

    assert _status(db, inv) == PaymentStatus.paid


@pytest.mark.parametrize("sneaky", [{}, {"item_unit_price_0": "100.00"}])
def test_the_edit_form_refuses_even_if_the_amount_is_lowered_in_the_same_save(client, sneaky):
    db = _session()
    large = _invoice(db, _customer(db), "BIG-1", "7500.00")
    _as_bookkeeper(client)

    response = client.post(f"/web/invoices/{large.id}", data=_edit_form(large, **sneaky), follow_redirects=False)

    assert response.status_code == 422 and "Only the account owner" in response.text
    assert _status(db, large) == PaymentStatus.unpaid
    assert db.get(Invoice, large.id).total == Decimal("7500.00")


def test_a_bookkeeper_can_still_edit_a_large_invoice_already_paid(client):
    db = _session()
    paid = _invoice(db, _customer(db), "BIG-1", "7500.00", status=PaymentStatus.paid)
    _as_bookkeeper(client)

    response = client.post(f"/web/invoices/{paid.id}", data=_edit_form(paid, payment_terms="Net 45"), follow_redirects=False)

    assert response.status_code == 303 and _status(db, paid) == PaymentStatus.paid


def test_the_data_api_refuses_a_bookkeeper_and_an_api_key(client):
    db = _session()
    large = _invoice(db, _customer(db), "BIG-1", "7500.00")
    _as_bookkeeper(client)
    as_user = client.put(f"/invoices/{large.id}", json={"payment_status": "paid"})
    client.cookies.clear()
    client.auto_login = False
    _, secret = api_key_service.create_key(db, 1, "script", OWNER_EMAIL)
    as_key = client.put(f"/invoices/{large.id}", json={"payment_status": "paid"}, headers={"Authorization": f"Bearer {secret}"})

    assert (as_user.status_code, as_key.status_code) == (403, 403)
    assert _status(db, large) == PaymentStatus.unpaid


def test_the_data_api_allows_the_owner(client):
    db = _session()
    large = _invoice(db, _customer(db), "BIG-1", "7500.00")
    _as_owner(client)

    assert client.put(f"/invoices/{large.id}", json={"payment_status": "paid"}).status_code == 200


def test_pages_tell_a_bookkeeper_before_they_try(client):
    db = _session()
    buyer = _customer(db)
    large, small = _invoice(db, buyer, "BIG-1", "7500.00"), _invoice(db, buyer, "SMALL-1", "80.00")
    _as_bookkeeper(client)

    detail, listing = client.get(f"/web/invoices/{large.id}").text, client.get("/web/invoices").text

    assert "only the account owner can mark this paid" in detail
    assert listing.count("only the account owner can mark this paid") == 1
    assert "only the account owner can mark this paid" not in client.get(f"/web/invoices/{small.id}").text


# ------------------------------------------------------------------ the older reconciliation buttons
def _likely_suggestion(db):
    """Same amount but far from the due date: suggested with a Confirm button, never auto-matched."""
    inv = _invoice(db, _customer(db), "BIG-OLD", "7500.00", due=date.today() - timedelta(days=200))
    return inv, _bank(db, "7500.00")


def _split_suggestion(db):
    buyer = _customer(db)
    a, b = _invoice(db, buyer, "SPLIT-1", "3000.00"), _invoice(db, buyer, "SPLIT-2", "3200.00")
    return (a, b), _bank(db, "6200.00")


def test_confirm_is_owner_only_above_the_limit(client):
    db = _session()
    inv, txn = _likely_suggestion(db)
    _as_bookkeeper(client)
    page = client.get("/web/reconciliation").text

    response = client.post(f"/web/reconciliation/{txn.id}/confirm", follow_redirects=False)

    assert "owner only" in page and f"/web/reconciliation/{txn.id}/confirm" not in page
    assert response.headers["location"].endswith("msg=payment_needs_owner")
    assert db.query(Payment).count() == 0
    _as_owner(client)
    client.post(f"/web/reconciliation/{txn.id}/confirm", follow_redirects=False)
    assert _status(db, inv) == PaymentStatus.paid


def test_apply_allocation_is_owner_only_above_the_limit(client):
    db = _session()
    (a, b), txn = _split_suggestion(db)
    _as_bookkeeper(client)
    page = client.get("/web/reconciliation").text

    response = client.post(f"/web/reconciliation/{txn.id}/apply-allocation", follow_redirects=False)

    assert f"/web/reconciliation/{txn.id}/apply-allocation" not in page
    assert response.headers["location"].endswith("msg=payment_needs_owner")
    assert db.query(Payment).count() == 0
    _as_owner(client)
    client.post(f"/web/reconciliation/{txn.id}/apply-allocation", follow_redirects=False)
    assert _status(db, a) == PaymentStatus.paid and _status(db, b) == PaymentStatus.paid


# ------------------------------------------------------------------ on-account credit
def _credit(db, inv, amount):
    return on_account_service.create_credit(
        db, 1, customer_id=inv.customer_id, amount=Decimal(amount), currency="USD", created_by=OWNER_EMAIL,
    )


def _apply(client, inv, credit, amount):
    return client.post(f"/web/invoices/{inv.id}/apply-credit", data={"credit_id": credit.id, "amount": amount}, follow_redirects=False)


@pytest.mark.parametrize("total, paid_already, amount", [
    ("7500.00", None, "7500.00"),      # a large amount
    ("7500.00", "7000.00", "500.00"),  # a small amount that finishes off a large invoice
])
def test_a_bookkeeper_cannot_settle_a_large_invoice_with_credit(client, total, paid_already, amount):
    db = _session()
    inv = _invoice(db, _customer(db), "BIG-1", total)
    if paid_already:
        db.add(Payment(invoice_id=inv.id, amount=Decimal(paid_already), paid_date=date.today(), method="bank_transfer"))
        db.commit()
    credit = _credit(db, inv, "8000.00")
    before = db.query(Payment).count()
    _as_bookkeeper(client)

    response = _apply(client, inv, credit, amount)

    assert response.headers["location"].endswith("credit=needs_owner")
    assert db.query(Payment).count() == before


def test_a_bookkeeper_can_apply_a_small_part_to_a_large_invoice(client):
    db = _session()
    inv = _invoice(db, _customer(db), "BIG-1", "7500.00")
    credit = _credit(db, inv, "200.00")
    _as_bookkeeper(client)

    response = _apply(client, inv, credit, "200.00")

    assert response.headers["location"].endswith("credit=applied")
    assert _status(db, inv) == PaymentStatus.partially_paid


# ------------------------------------------------------------------ found while testing the above
def test_a_refused_edit_of_a_customer_invoice_shows_the_reason_instead_of_crashing(client):
    db = _session()
    inv = _invoice(db, _customer(db), "SMALL-1", "80.00")
    _as_owner(client)

    response = client.post(
        f"/web/invoices/{inv.id}",
        data=_edit_form(inv, payment_status="unpaid", due_date=str(inv.invoice_date - timedelta(days=1))),
        follow_redirects=False,
    )

    assert response.status_code == 422 and "Due date cannot be before the invoice date." in response.text
    assert db.get(Invoice, inv.id).due_date == DUE
