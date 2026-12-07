"""
Writing off a short payment (a bank fee or small discount): the money
received is applied and the gap is credited, together or not at all, by an
owner only, from a re-check of the current ledger.
"""

from datetime import date
from decimal import Decimal

import pytest

from app.core import config
from app.models.models import (
    AuditLog, CreditNote, Invoice, InvoiceStatus, Payment, PaymentStatus, ResolverCase, SuggestedAllocation,
)
from app.services import credit_note_service
from app.services import resolver_case_service as svc
from scripts.resolver_scenarios import Ledger, fresh_session


@pytest.fixture
def ledger():
    db = fresh_session()
    try:
        yield Ledger(db)
    finally:
        db.close()


def short_pay(ledger, owed="1000.00", received="985.00", memo="ACME CORPORATION INV-10001"):
    invoice = ledger.invoice("INV-10001", ledger.customer("Acme Corporation"), owed)
    txn = ledger.bank(received, memo)
    svc.run_resolver_scan(ledger.db, ledger.org.id)
    return invoice, txn


def case_of(ledger, txn):
    return ledger.db.query(ResolverCase).filter(ResolverCase.bank_transaction_id == txn.id).one()


# ------------------------------------------------------------------- the offer
class TestOffer:
    def test_a_cited_short_payment_within_policy_offers_the_gap(self, ledger):
        _, txn = short_pay(ledger)
        assert case_of(ledger, txn).writeoff_gap == Decimal("15.00")
        assert svc.cases_for(ledger.db, [txn.id])[txn.id]["writeoff_gap"] == Decimal("15.00")

    def test_a_gap_over_the_fee_policy_is_not_offered(self, ledger):
        _, txn = short_pay(ledger, owed="1000.00", received="900.00")        # 100 short: a part payment, not a fee
        assert case_of(ledger, txn).writeoff_gap is None

    def test_a_payment_not_tied_to_the_invoice_by_the_memo_or_name_is_not_offered(self, ledger):
        """The only invoice it COULD be, but nothing says it is: too weak to give money away on."""
        _, txn = short_pay(ledger, memo="WIRE 99120")
        assert case_of(ledger, txn).writeoff_gap is None

    def test_a_blocked_invoice_is_not_offered(self, ledger):
        invoice = ledger.invoice("INV-10001", ledger.customer("Acme Corporation"), "1000.00", status=InvoiceStatus.pending_review)
        txn = ledger.bank("985.00", "ACME CORPORATION INV-10001")
        svc.run_resolver_scan(ledger.db, ledger.org.id)
        assert case_of(ledger, txn).writeoff_gap is None

    def test_an_overpayment_is_never_a_write_off(self, ledger):
        _, txn = short_pay(ledger, owed="400.00", received="450.00", memo="ACME CORPORATION INV-10001")
        assert case_of(ledger, txn).writeoff_gap is None

    def test_the_minimum_confidence_is_configurable(self, ledger, monkeypatch):
        monkeypatch.setattr(config, "RESOLVER_WRITEOFF_MIN_SCORE", 0.99)
        _, txn = short_pay(ledger)
        assert case_of(ledger, txn).writeoff_gap is None


# ------------------------------------------------------------------- the action
class TestWriteOff:
    def test_applies_the_payment_credits_the_gap_and_settles_the_invoice(self, ledger):
        invoice, txn = short_pay(ledger)

        out = svc.write_off_gap(ledger.db, ledger.org.id, txn, "owner@example.com", is_owner=True)

        assert (out.ok, out.code) == (True, "written_off")
        ledger.db.expire_all()
        assert [(p.amount, p.bank_transaction_id) for p in ledger.db.query(Payment)] == [(Decimal("985.00"), txn.id)]
        note = ledger.db.query(CreditNote).one()
        assert (note.amount, note.invoice_id, note.created_by) == (Decimal("15.00"), invoice.id, "owner@example.com")
        assert "written off" in note.reason and f"#{txn.id}" in note.reason
        assert ledger.db.get(Invoice, invoice.id).payment_status == PaymentStatus.paid
        assert ledger.db.get(type(txn), txn.id).status == "matched"
        assert case_of(ledger, txn).decision == "written_off"
        assert ledger.db.query(SuggestedAllocation).count() == 0

    def test_the_credit_note_is_a_real_numbered_document(self, ledger):
        _, txn = short_pay(ledger)
        svc.write_off_gap(ledger.db, ledger.org.id, txn, "owner@example.com", True)
        assert ledger.db.query(CreditNote).one().credit_note_number == "CN-0001"

    def test_a_vendor_bill_paid_short_is_written_off_too(self, ledger):
        flour = ledger.vendor("Flour Mill")
        bill = ledger.invoice("FM-501", flour, "1000.00")
        txn = ledger.bank("-985.00", "FLOUR MILL FM-501")
        svc.run_resolver_scan(ledger.db, ledger.org.id)
        assert svc.write_off_gap(ledger.db, ledger.org.id, txn, "owner@example.com", True).ok
        ledger.db.expire_all()
        assert ledger.db.get(Invoice, bill.id).payment_status == PaymentStatus.paid

    def test_only_an_owner_may_do_it_and_nothing_changes_otherwise(self, ledger):
        invoice, txn = short_pay(ledger)
        out = svc.write_off_gap(ledger.db, ledger.org.id, txn, "bookkeeper@example.com", is_owner=False)
        assert (out.ok, out.code) == (False, "needs_owner")
        assert ledger.db.query(Payment).count() == 0 and ledger.db.query(CreditNote).count() == 0
        assert ledger.db.get(type(txn), txn.id).status == "unmatched"

    def test_without_an_offer_there_is_nothing_to_write_off(self, ledger):
        _, txn = short_pay(ledger, received="900.00")
        out = svc.write_off_gap(ledger.db, ledger.org.id, txn, "owner@example.com", True)
        assert out.code == "no_writeoff" and ledger.db.query(CreditNote).count() == 0

    def test_before_any_scan_there_is_nothing_to_write_off(self, ledger):
        ledger.invoice("INV-10001", ledger.customer("Acme Corporation"), "1000.00")
        txn = ledger.bank("985.00", "ACME CORPORATION INV-10001")
        assert svc.write_off_gap(ledger.db, ledger.org.id, txn, "owner@example.com", True).code == "no_writeoff"

    def test_it_cannot_be_done_twice(self, ledger):
        _, txn = short_pay(ledger)
        svc.write_off_gap(ledger.db, ledger.org.id, txn, "owner@example.com", True)
        assert svc.write_off_gap(ledger.db, ledger.org.id, txn, "owner@example.com", True).code == "not_open"
        assert ledger.db.query(CreditNote).count() == 1

    def test_a_ledger_that_changed_since_the_offer_is_refused_and_refreshed(self, ledger):
        invoice, txn = short_pay(ledger)
        # someone records a 200 payment by hand: the invoice now owes 800, so 985 is no longer 'short'
        ledger.db.add(Payment(invoice_id=invoice.id, amount=Decimal("200.00"), paid_date=date.today(), status="completed"))
        ledger.db.commit()

        out = svc.write_off_gap(ledger.db, ledger.org.id, txn, "owner@example.com", True)

        assert (out.ok, out.code) == (False, "changed")
        assert ledger.db.query(CreditNote).count() == 0 and ledger.db.query(Payment).count() == 1
        assert case_of(ledger, txn).writeoff_gap is None          # the stored offer was refreshed away

    def test_if_the_credit_note_fails_the_payment_is_not_recorded_either(self, ledger, monkeypatch):
        invoice, txn = short_pay(ledger)

        def refuse(*a, **k):
            raise credit_note_service.CreditNoteError("simulated failure")
        monkeypatch.setattr(credit_note_service, "create_credit_note", refuse)

        out = svc.write_off_gap(ledger.db, ledger.org.id, txn, "owner@example.com", True)

        assert (out.ok, out.code) == (False, "stale")
        ledger.db.expire_all()
        assert ledger.db.query(Payment).count() == 0               # all or nothing
        assert ledger.db.get(Invoice, invoice.id).payment_status == PaymentStatus.unpaid
        assert ledger.db.get(type(txn), txn.id).status == "unmatched"

    def test_an_invoice_held_for_review_after_the_scan_stops_it(self, ledger):
        invoice, txn = short_pay(ledger)
        invoice.invoice_status = InvoiceStatus.pending_review
        ledger.db.commit()
        out = svc.write_off_gap(ledger.db, ledger.org.id, txn, "owner@example.com", True)
        assert not out.ok and ledger.db.query(Payment).count() == 0 and ledger.db.query(CreditNote).count() == 0


def test_a_credit_note_can_still_be_created_the_normal_way(ledger):
    """commit=True stays the default for the existing credit-note screen."""
    invoice = ledger.invoice("INV-1", ledger.customer("Acme Corporation"), "100.00")
    note = credit_note_service.create_credit_note(ledger.db, ledger.org.id, invoice, "r", Decimal("10.00"), "t@example.com")
    ledger.db.rollback()
    assert ledger.db.query(CreditNote).filter(CreditNote.id == note.id).count() == 1     # committed


def test_a_database_created_before_this_column_gets_it_on_startup(monkeypatch):
    """No migration framework here: _add_missing_columns() is what makes a new column reach an old database."""
    from sqlalchemy import create_engine, inspect, text
    from sqlalchemy.pool import StaticPool
    from app.database import session as session_module

    old = create_engine("sqlite:///:memory:", poolclass=StaticPool, connect_args={"check_same_thread": False})
    with old.begin() as conn:
        conn.execute(text("CREATE TABLE resolver_cases (id INTEGER PRIMARY KEY, status VARCHAR(20))"))
        for table, column, _ in session_module._MIGRATIONS:
            if table != "resolver_cases":
                conn.execute(text(f"CREATE TABLE IF NOT EXISTS {table} (id INTEGER PRIMARY KEY, {column} TEXT)"))
    monkeypatch.setattr(session_module, "engine", old)

    session_module._add_missing_columns()

    assert "writeoff_gap" in {c["name"] for c in inspect(old).get_columns("resolver_cases")}
