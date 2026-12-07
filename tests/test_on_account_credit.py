"""
On-account credit: holding money for a payer that is not (all) attached to an
invoice - an overpayment's excess, or a deposit for an invoice not entered
yet - and using it later. Deterministic, no LLM.
"""

from datetime import date
from decimal import Decimal

import pytest

from app.core import config
from app.models.models import (
    CreditApplication, Invoice, InvoiceStatus, OnAccountCredit, Payment, PaymentStatus, ResolverCase,
)
from app.services import balance_service, invoice_service, on_account_service as oa
from app.services import resolver_case_service as svc
from scripts.resolver_scenarios import Ledger, fresh_session


@pytest.fixture
def ledger():
    db = fresh_session()
    try:
        yield Ledger(db)
    finally:
        db.close()


def D(x):
    return Decimal(x)


def credit_for(ledger, customer, amount="100.00", currency="USD"):
    return oa.create_credit(ledger.db, ledger.org.id, customer_id=customer.id, amount=D(amount), currency=currency, created_by="t@example.com")


# ---------------------------------------------------------------- the service
class TestCredit:
    def test_a_new_credit_is_fully_available(self, ledger):
        credit = credit_for(ledger, ledger.customer("Acme Corporation"))
        assert oa.available(ledger.db, credit) == D("100.00")

    def test_a_credit_belongs_to_exactly_one_party(self, ledger):
        acme, mill = ledger.customer("Acme Corporation"), ledger.vendor("Flour Mill")
        with pytest.raises(oa.OnAccountError):
            oa.create_credit(ledger.db, ledger.org.id, customer_id=acme.id, vendor_id=mill.id, amount=D("5"), currency="USD", created_by="t")
        with pytest.raises(oa.OnAccountError):
            oa.create_credit(ledger.db, ledger.org.id, amount=D("5"), currency="USD", created_by="t")

    def test_zero_or_negative_and_unknown_party_are_refused(self, ledger):
        acme = ledger.customer("Acme Corporation")
        for amount in ("0", "-5"):
            with pytest.raises(oa.OnAccountError):
                credit_for(ledger, acme, amount)
        with pytest.raises(oa.OnAccountError):
            oa.create_credit(ledger.db, ledger.org.id, customer_id=999, amount=D("5"), currency="USD", created_by="t")


class TestApply:
    def test_applying_pays_the_invoice_through_an_ordinary_payment(self, ledger):
        acme = ledger.customer("Acme Corporation")
        invoice = ledger.invoice("INV-1", acme, "300.00")
        credit = credit_for(ledger, acme, "100.00")

        payment = oa.apply_credit(ledger.db, credit, invoice, D("100.00"), "owner@example.com")

        assert (payment.method, payment.amount, payment.bank_transaction_id) == ("on_account_credit", D("100.00"), None)
        assert balance_service.remaining_balance(ledger.db, invoice) == D("200.00")
        assert invoice.payment_status == PaymentStatus.partially_paid
        assert oa.available(ledger.db, credit) == D("0")
        assert ledger.db.query(CreditApplication).one().payment_id == payment.id

    def test_covering_the_whole_balance_marks_it_paid(self, ledger):
        acme = ledger.customer("Acme Corporation")
        invoice = ledger.invoice("INV-1", acme, "80.00")
        oa.apply_credit(ledger.db, credit_for(ledger, acme, "100.00"), invoice, D("80.00"), "t")
        assert invoice.payment_status == PaymentStatus.paid

    def test_a_credit_can_be_spread_over_several_invoices(self, ledger):
        acme = ledger.customer("Acme Corporation")
        credit = credit_for(ledger, acme, "100.00")
        oa.apply_credit(ledger.db, credit, ledger.invoice("A", acme, "60.00"), D("60.00"), "t")
        oa.apply_credit(ledger.db, credit, ledger.invoice("B", acme, "60.00"), D("40.00"), "t")
        assert oa.available(ledger.db, credit) == D("0")

    @pytest.mark.parametrize("amount,why", [("0", "more than zero"), ("150.00", "still available"), ("-1", "more than zero")])
    def test_more_than_is_available_or_not_positive_is_refused(self, ledger, amount, why):
        acme = ledger.customer("Acme Corporation")
        invoice = ledger.invoice("INV-1", acme, "500.00")
        credit = credit_for(ledger, acme, "100.00")
        with pytest.raises(oa.OnAccountError, match=why):
            oa.apply_credit(ledger.db, credit, invoice, D(amount), "t")
        assert ledger.db.query(Payment).count() == 0

    def test_more_than_the_invoice_owes_is_refused(self, ledger):
        acme = ledger.customer("Acme Corporation")
        invoice = ledger.invoice("INV-1", acme, "50.00")
        with pytest.raises(oa.OnAccountError, match="only owes"):
            oa.apply_credit(ledger.db, credit_for(ledger, acme, "100.00"), invoice, D("60.00"), "t")

    def test_it_only_ever_pays_the_same_party(self, ledger):
        acme, birch = ledger.customer("Acme Corporation"), ledger.customer("Birch Bistro")
        with pytest.raises(oa.OnAccountError, match="same customer or vendor"):
            oa.apply_credit(ledger.db, credit_for(ledger, acme), ledger.invoice("INV-1", birch, "50.00"), D("10"), "t")

    def test_it_only_ever_pays_the_same_currency(self, ledger):
        acme = ledger.customer("Acme Corporation")
        invoice = ledger.invoice("INV-1", acme, "50.00")
        with pytest.raises(oa.OnAccountError, match="EUR"):
            oa.apply_credit(ledger.db, credit_for(ledger, acme, currency="EUR"), invoice, D("10"), "t")

    def test_a_customer_credit_cannot_pay_a_vendor_bill(self, ledger):
        acme, mill = ledger.customer("Acme Corporation"), ledger.vendor("Flour Mill")
        with pytest.raises(oa.OnAccountError):
            oa.apply_credit(ledger.db, credit_for(ledger, acme), ledger.invoice("FM-1", mill, "50.00"), D("10"), "t")

    def test_an_invoice_held_for_review_cannot_be_paid_from_credit(self, ledger):
        acme = ledger.customer("Acme Corporation")
        invoice = ledger.invoice("INV-1", acme, "50.00", status=InvoiceStatus.pending_review)
        with pytest.raises(oa.OnAccountError, match="review"):
            oa.apply_credit(ledger.db, credit_for(ledger, acme), invoice, D("10"), "t")

    def test_available_for_invoice_lists_only_matching_credits_with_something_left(self, ledger):
        acme, birch = ledger.customer("Acme Corporation"), ledger.customer("Birch Bistro")
        invoice = ledger.invoice("INV-1", acme, "500.00")
        mine = credit_for(ledger, acme, "40.00")
        credit_for(ledger, acme, "10.00", currency="EUR")
        credit_for(ledger, birch, "99.00")
        spent = credit_for(ledger, acme, "5.00")
        oa.apply_credit(ledger.db, spent, invoice, D("5.00"), "t")
        assert [(c.id, left) for c, left in oa.available_for_invoice(ledger.db, invoice)] == [(mine.id, D("40.00"))]

    def test_party_totals_group_by_currency(self, ledger):
        acme = ledger.customer("Acme Corporation")
        credit_for(ledger, acme, "40.00"); credit_for(ledger, acme, "10.00"); credit_for(ledger, acme, "7.00", currency="EUR")
        assert oa.party_totals(ledger.db, ledger.org.id, customer_id=acme.id) == {"USD": D("50.00"), "EUR": D("7.00")}


class TestRefund:
    def test_a_refund_reduces_what_is_available(self, ledger):
        credit = credit_for(ledger, ledger.customer("Acme Corporation"), "100.00")
        oa.record_refund(ledger.db, credit, D("30.00"))
        assert oa.available(ledger.db, credit) == D("70.00")

    def test_a_refund_cannot_exceed_what_is_left(self, ledger):
        acme = ledger.customer("Acme Corporation")
        credit = credit_for(ledger, acme, "100.00")
        oa.apply_credit(ledger.db, credit, ledger.invoice("INV-1", acme, "80.00"), D("80.00"), "t")
        with pytest.raises(oa.OnAccountError, match="20.00"):
            oa.record_refund(ledger.db, credit, D("25.00"))
        oa.record_refund(ledger.db, credit, D("20.00"))
        assert oa.available(ledger.db, credit) == D("0")

    def test_a_refunded_credit_can_no_longer_be_applied(self, ledger):
        acme = ledger.customer("Acme Corporation")
        credit = credit_for(ledger, acme, "100.00")
        oa.record_refund(ledger.db, credit, D("100.00"))
        with pytest.raises(oa.OnAccountError):
            oa.apply_credit(ledger.db, credit, ledger.invoice("INV-1", acme, "50.00"), D("10"), "t")


def test_deleting_an_invoice_gives_the_credit_back(ledger):
    acme = ledger.customer("Acme Corporation")
    invoice = ledger.invoice("INV-1", acme, "80.00")
    credit = credit_for(ledger, acme, "100.00")
    oa.apply_credit(ledger.db, credit, invoice, D("80.00"), "t")
    assert oa.available(ledger.db, credit) == D("20.00")

    invoice_service.delete_invoice(ledger.db, invoice)

    assert oa.available(ledger.db, credit) == D("100.00")
    assert ledger.db.query(CreditApplication).count() == 0 and ledger.db.query(Payment).count() == 0


# -------------------------------------------------- the Resolver's "keep on account"
def overpay(ledger, owed="400.00", received="450.00", memo="ACME CORPORATION INV-11001"):
    acme = ledger.customer("Acme Corporation")
    invoice = ledger.invoice("INV-11001", acme, owed)
    txn = ledger.bank(received, memo)
    svc.run_resolver_scan(ledger.db, ledger.org.id)
    return acme, invoice, txn


def case_of(ledger, txn):
    return ledger.db.query(ResolverCase).filter(ResolverCase.bank_transaction_id == txn.id).one()


class TestOffer:
    def test_a_cited_overpayment_offers_to_keep_the_excess(self, ledger):
        _, _, txn = overpay(ledger)
        assert case_of(ledger, txn).onaccount_amount == D("50.00")
        assert svc.cases_for(ledger.db, [txn.id])[txn.id]["onaccount_applies"] is True

    def test_an_overpayment_not_tied_to_the_invoice_is_not_offered(self, ledger):
        _, _, txn = overpay(ledger, memo="WIRE 4411")
        assert case_of(ledger, txn).onaccount_amount is None

    def test_a_huge_excess_holds_everything_instead_of_guessing_how_to_split_it(self, ledger):
        """900 against a 100 invoice is more than double what is owed, so it is not read as 'an overpayment'.
        The payer is known (the memo names them), so all of it is offered to be kept on account - nothing is
        applied to the invoice automatically - and a person can apply credit to INV-11001 in one click afterwards."""
        _, _, txn = overpay(ledger, owed="100.00", received="900.00")
        assert case_of(ledger, txn).onaccount_amount == D("900.00")
        assert svc.cases_for(ledger.db, [txn.id])[txn.id]["onaccount_applies"] is False

    def test_money_from_a_named_party_with_nothing_open_offers_to_keep_all_of_it(self, ledger):
        ledger.invoice("INV-1", ledger.customer("Acme Corporation"), "120.00")
        ledger.customer("Birch Bistro")
        txn = ledger.bank("640.00", "BIRCH BISTRO deposit")
        svc.run_resolver_scan(ledger.db, ledger.org.id)
        assert case_of(ledger, txn).onaccount_amount == D("640.00")
        assert svc.cases_for(ledger.db, [txn.id])[txn.id]["onaccount_applies"] is False

    def test_an_unnamed_unexplained_payment_is_not_offered(self, ledger):
        ledger.invoice("INV-1", ledger.customer("Acme Corporation"), "500.00")
        ledger.invoice("INV-2", ledger.customer("Birch Bistro"), "800.00")
        txn = ledger.bank("77.77", "MISC CREDIT")
        svc.run_resolver_scan(ledger.db, ledger.org.id)
        assert case_of(ledger, txn).onaccount_amount is None

    def test_a_short_payment_is_a_write_off_question_not_an_on_account_one(self, ledger):
        _, _, txn = overpay(ledger, owed="1000.00", received="985.00")
        assert case_of(ledger, txn).onaccount_amount is None

    def test_the_confidence_bar_is_configurable(self, ledger, monkeypatch):
        monkeypatch.setattr(config, "RESOLVER_ONACCOUNT_MIN_SCORE", 0.99)
        _, _, txn = overpay(ledger)
        assert case_of(ledger, txn).onaccount_amount is None


class TestKeepOnAccount:
    def test_an_overpayment_pays_the_invoice_and_holds_the_rest(self, ledger):
        acme, invoice, txn = overpay(ledger)

        out = svc.keep_on_account(ledger.db, ledger.org.id, txn, "bk@example.com", is_owner=False)

        assert (out.ok, out.code) == (True, "kept_on_account")
        ledger.db.expire_all()
        assert [(p.amount, p.bank_transaction_id) for p in ledger.db.query(Payment)] == [(D("400.00"), txn.id)]
        assert ledger.db.get(Invoice, invoice.id).payment_status == PaymentStatus.paid
        credit = ledger.db.query(OnAccountCredit).one()
        assert (credit.customer_id, credit.amount, credit.currency, credit.source_bank_transaction_id) == (acme.id, D("50.00"), "USD", txn.id)
        assert ledger.db.get(type(txn), txn.id).status == "matched" and case_of(ledger, txn).decision == "kept_on_account"
        # every cent of the 450 is accounted for: 400 on the invoice + 50 held
        assert sum(p.amount for p in ledger.db.query(Payment)) + credit.amount == D("450.00")

    def test_money_for_an_invoice_not_entered_yet_is_held_in_full_and_used_later(self, ledger):
        ledger.invoice("INV-1", ledger.customer("Acme Corporation"), "120.00")
        birch = ledger.customer("Birch Bistro")
        txn = ledger.bank("640.00", "BIRCH BISTRO deposit")
        svc.run_resolver_scan(ledger.db, ledger.org.id)

        assert svc.keep_on_account(ledger.db, ledger.org.id, txn, "bk@example.com", False).ok
        assert ledger.db.query(Payment).count() == 0
        credit = ledger.db.query(OnAccountCredit).one()
        assert (credit.customer_id, credit.amount) == (birch.id, D("640.00"))
        assert ledger.db.get(type(txn), txn.id).status == "matched"

        later = ledger.invoice("INV-2", birch, "640.00")             # the invoice is entered afterwards
        oa.apply_credit(ledger.db, credit, later, D("640.00"), "bk@example.com")
        assert later.payment_status == PaymentStatus.paid and oa.available(ledger.db, credit) == D("0")

    def test_a_vendor_overpaid_by_us_becomes_a_vendor_credit(self, ledger):
        mill = ledger.vendor("Flour Mill")
        bill = ledger.invoice("FM-101", mill, "400.00")
        txn = ledger.bank("-450.00", "FLOUR MILL FM-101")
        svc.run_resolver_scan(ledger.db, ledger.org.id)

        assert svc.keep_on_account(ledger.db, ledger.org.id, txn, "bk@example.com", False).ok
        credit = ledger.db.query(OnAccountCredit).one()
        assert (credit.vendor_id, credit.customer_id, credit.amount) == (mill.id, None, D("50.00"))
        assert ledger.db.get(Invoice, bill.id).payment_status == PaymentStatus.paid

    def test_a_large_amount_needs_the_owner(self, ledger, monkeypatch):
        monkeypatch.setattr(config, "RESOLVER_OWNER_APPROVAL_ABOVE", D("100.00"))
        _, _, txn = overpay(ledger)
        refused = svc.keep_on_account(ledger.db, ledger.org.id, txn, "bk@example.com", is_owner=False)
        assert (refused.ok, refused.code) == (False, "needs_owner")
        assert ledger.db.query(Payment).count() == 0 and ledger.db.query(OnAccountCredit).count() == 0
        assert svc.keep_on_account(ledger.db, ledger.org.id, txn, "owner@example.com", is_owner=True).ok

    def test_it_cannot_be_done_twice(self, ledger):
        _, _, txn = overpay(ledger)
        svc.keep_on_account(ledger.db, ledger.org.id, txn, "t", True)
        assert svc.keep_on_account(ledger.db, ledger.org.id, txn, "t", True).code == "not_open"
        assert ledger.db.query(OnAccountCredit).count() == 1

    def test_nothing_to_keep_means_refused(self, ledger):
        _, _, txn = overpay(ledger, memo="WIRE 4411")
        assert svc.keep_on_account(ledger.db, ledger.org.id, txn, "t", True).code == "no_onaccount"

    def test_a_ledger_that_changed_since_the_offer_is_refused_and_refreshed(self, ledger):
        _, invoice, txn = overpay(ledger)
        ledger.db.add(Payment(invoice_id=invoice.id, amount=D("100.00"), paid_date=date.today(), status="completed"))
        ledger.db.commit()                                              # the invoice now owes 300, so 450 is 150 over
        out = svc.keep_on_account(ledger.db, ledger.org.id, txn, "t", True)
        assert (out.ok, out.code) == (False, "changed")
        assert ledger.db.query(OnAccountCredit).count() == 0

    def test_if_creating_the_credit_fails_the_payment_is_not_recorded_either(self, ledger, monkeypatch):
        _, invoice, txn = overpay(ledger)

        def refuse(*a, **k):
            raise oa.OnAccountError("simulated failure")
        monkeypatch.setattr(oa, "create_credit", refuse)

        out = svc.keep_on_account(ledger.db, ledger.org.id, txn, "t", True)

        assert (out.ok, out.code) == (False, "stale")
        ledger.db.expire_all()
        assert ledger.db.query(Payment).count() == 0
        assert ledger.db.get(Invoice, invoice.id).payment_status == PaymentStatus.unpaid
        assert ledger.db.get(type(txn), txn.id).status == "unmatched"


def test_a_backup_restores_credits_and_their_applications(tmp_path):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool
    from app.database.session import Base
    from app.services import backup_service

    db = fresh_session()
    ledger = Ledger(db)
    acme = ledger.customer("Acme Corporation")
    credit = credit_for(ledger, acme, "100.00")
    oa.apply_credit(db, credit, ledger.invoice("INV-1", acme, "60.00"), D("60.00"), "t@example.com")
    path = tmp_path / "b.zip"
    archive = backup_service.create_backup(db)
    path.write_bytes(archive.read())

    target = create_engine("sqlite:///:memory:", poolclass=StaticPool, connect_args={"check_same_thread": False})
    Base.metadata.create_all(target)
    backup_service.restore_backup(target, path)
    restored = sessionmaker(bind=target)()
    assert oa.available(restored, restored.query(OnAccountCredit).one()) == D("40.00")
