"""
An "ambiguous" bank line - several invoices owe exactly that amount - used to offer only
Ignore, and its AI note was written as if NO invoice had the amount. The page now lists
the invoices with a button each, and no AI note.
"""

from datetime import date, timedelta
from decimal import Decimal

import pytest

from app.agents import cash_application_agent, reconciliation_agent
from app.models.models import (
    AuditLog, BankTransaction, Customer, Invoice, InvoiceDirection, InvoiceStatus, Payment, PaymentStatus,
    SuggestedAllocation,
)
from tests.test_api import BOOKKEEPER_EMAIL, BOOKKEEPER_PASSWORD, OWNER_EMAIL, OWNER_PASSWORD, client  # noqa: F401

DUE = date.today() - timedelta(days=3)


def _session():
    from app.database.session import get_db
    from app.main import app
    return next(app.dependency_overrides[get_db]())


def _invoice(db, customer, number, total, status=InvoiceStatus.validated):
    inv = Invoice(
        organization_id=1, direction=InvoiceDirection.outgoing, invoice_number=number, customer_id=customer.id,
        invoice_date=DUE - timedelta(days=30), due_date=DUE, subtotal=Decimal(total), total=Decimal(total),
        payment_status=PaymentStatus.unpaid, invoice_status=status,
    )
    db.add(inv)
    db.commit()
    return inv


def _ledger(db, amount="275.00"):
    cafe = Customer(organization_id=1, name="Cedar Street Cafe", email="c@test.example")
    db.add(cafe)
    db.commit()
    first = _invoice(db, cafe, "AMB-8341", amount)
    second = _invoice(db, cafe, "AMB-1967", amount)
    txn = BankTransaction(organization_id=1, transaction_date=date.today(), description="WIRE TRANSFER 55821",
                          amount=Decimal(amount), explanation="Check for an invoice not yet entered.")
    db.add(txn)
    db.commit()
    return cafe, first, second, txn


def _sign_in(client, email=OWNER_EMAIL, password=OWNER_PASSWORD):
    client.post("/web/login", data={"email": email, "password": password}, follow_redirects=False)


def _choose(client, txn_id, invoice_id):
    return client.post(f"/web/reconciliation/{txn_id}/choose", data={"invoice_id": invoice_id}, follow_redirects=False)


def test_page_lists_both_invoices_with_a_button_and_no_wrong_ai_note(client):
    db = _session()
    _, first, second, txn = _ledger(db)
    _sign_in(client)

    page = client.get("/web/reconciliation").text

    assert "2 invoices each owe exactly this amount" in page
    assert "Apply to AMB-8341" in page and "Apply to AMB-1967" in page and "Cedar Street Cafe" in page
    assert "not yet entered" not in page                       # the stored wrong note is gone
    assert f"/web/reconciliation/{txn.id}/explain" not in page
    db.expire_all()
    assert db.get(BankTransaction, txn.id).explanation is None


def test_explain_does_not_ask_the_ai_about_an_ambiguous_line(client, monkeypatch):
    db = _session()
    *_, txn = _ledger(db)
    _sign_in(client)
    client.get("/web/reconciliation")
    monkeypatch.setattr(reconciliation_agent, "explain_unmatched_with_llm",
                        lambda *a: pytest.fail("the AI must not be asked"))

    client.post(f"/web/reconciliation/{txn.id}/explain", follow_redirects=False)

    db.expire_all()
    assert db.get(BankTransaction, txn.id).explanation is None


def test_choosing_records_the_payment_against_that_invoice_only(client):
    db = _session()
    _, first, second, txn = _ledger(db)
    _sign_in(client)
    client.get("/web/reconciliation")

    response = _choose(client, txn.id, second.id)

    assert response.headers["location"].endswith("msg=chosen")
    db.expire_all()
    assert db.get(Invoice, second.id).payment_status == PaymentStatus.paid
    assert db.get(Invoice, first.id).payment_status == PaymentStatus.unpaid
    paid = db.query(Payment).one()
    assert (paid.invoice_id, paid.amount, paid.bank_transaction_id) == (second.id, Decimal("275.00"), txn.id)
    line = db.get(BankTransaction, txn.id)
    assert (line.status, line.matched_invoice_id, line.match_confidence) == ("matched", second.id, "chosen")
    assert db.query(AuditLog).filter(AuditLog.action == "choose_invoice").count() == 1


def test_a_second_click_records_nothing_more(client):
    db = _session()
    _, first, second, txn = _ledger(db)
    _sign_in(client)
    _choose(client, txn.id, second.id)

    response = _choose(client, txn.id, first.id)

    assert response.headers["location"].endswith("msg=not_open")
    assert db.query(Payment).count() == 1


@pytest.mark.parametrize("spoil", ["paid", "held", "other_amount"])
def test_a_choice_that_no_longer_fits_is_refused(client, spoil):
    db = _session()
    cafe, first, second, txn = _ledger(db)
    _sign_in(client)
    if spoil == "paid":
        second.payment_status = PaymentStatus.paid
    elif spoil == "held":
        second.invoice_status = InvoiceStatus.pending_review
    else:
        second = _invoice(db, cafe, "AMB-OTHER", "999.00")
    db.commit()

    response = _choose(client, txn.id, second.id)

    assert response.headers["location"].endswith("msg=choice_stale")
    assert db.query(Payment).count() == 0


def test_above_the_limit_only_the_owner_may_choose(client):
    db = _session()
    _, first, second, txn = _ledger(db, amount="7500.00")
    _sign_in(client, BOOKKEEPER_EMAIL, BOOKKEEPER_PASSWORD)

    page = client.get("/web/reconciliation").text
    response = _choose(client, txn.id, first.id)

    assert "owner only" in page and "Apply to AMB-8341" not in page
    assert response.headers["location"].endswith("msg=choice_needs_owner")
    assert db.query(Payment).count() == 0


def test_choosing_needs_a_login(client):
    db = _session()
    _, first, second, txn = _ledger(db)

    _choose(client, txn.id, first.id)

    assert db.query(Payment).count() == 0


def test_no_part_payment_is_proposed_when_whole_invoices_fit(client):
    db = _session()
    cafe, first, second, txn = _ledger(db)
    _invoice(db, cafe, "AMB-BIG", "900.00")
    reconciliation_agent.run_reconciliation(db, 1)

    cash_application_agent.run_cash_application(db, 1)

    assert db.query(SuggestedAllocation).count() == 0


# ------------------------------- rows the Resolver explains: no contradicting AI note, one button per action
def _awkward_rows(db):
    """An overpayment, a deposit with no invoice, and one payment covering two invoices."""
    north = Customer(organization_id=1, name="Northgate Catering", email="n@test.example")
    fox = Customer(organization_id=1, name="Foxglove Events", email="f@test.example")
    lake = Customer(organization_id=1, name="Lakeside Bakery", email="l@test.example")
    db.add_all([north, fox, lake])
    db.commit()
    _invoice(db, north, "ROW-3562", "400.00")
    _invoice(db, lake, "ROW-5108", "480.00")
    _invoice(db, lake, "ROW-7625", "525.00")
    for description, amount in (("NORTHGATE CATERING ROW-3562", "450.00"), ("FOXGLOVE EVENTS DEPOSIT", "640.00"),
                                ("LAKESIDE BAKERY ROW-5108 ROW-7625", "1005.00")):
        db.add(BankTransaction(organization_id=1, transaction_date=date.today(), description=description,
                               amount=Decimal(amount), explanation="Check for a partial payment."))
    db.commit()


def test_rows_the_resolver_explains_carry_no_ai_note_or_button(client):
    db = _session()
    _awkward_rows(db)
    _sign_in(client)

    page = client.get("/web/reconciliation").text

    assert page.count("Resolver: ") == 3
    assert "Check for a partial payment." not in page and "Explain (AI)" not in page
    assert "no invoice on file matches this amount" not in page
    assert page.count("see the Resolver&#39;s reading below") + page.count("see the Resolver's reading below") == 2


def test_explain_does_not_ask_the_ai_about_a_row_the_resolver_explains(client, monkeypatch):
    db = _session()
    _awkward_rows(db)
    _sign_in(client)
    client.get("/web/reconciliation")
    txn = db.query(BankTransaction).filter(BankTransaction.description.like("FOXGLOVE%")).one()
    txn.explanation = None
    db.commit()
    monkeypatch.setattr(reconciliation_agent, "explain_unmatched_with_llm",
                        lambda *a: pytest.fail("the AI must not be asked"))

    client.post(f"/web/reconciliation/{txn.id}/explain", follow_redirects=False)

    db.expire_all()
    assert db.get(BankTransaction, txn.id).explanation is None


def test_a_proposal_both_matchers_agree_on_has_one_button(client):
    db = _session()
    _awkward_rows(db)
    _sign_in(client)

    page = client.get("/web/reconciliation").text

    assert page.count("Accept resolver proposal") == 1
    assert "Apply allocation" not in page
