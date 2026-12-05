"""
Tests for resolver_case_service: storing the resolver's answers, and the
only path from a proposal to real payments (re-checked at click time).
Deterministic, no LLM.
"""

from datetime import date
from decimal import Decimal

import pytest

from app.core import config
from app.models.models import (
    BankTransaction, Invoice, Payment, PaymentStatus, ResolverCase, SuggestedAllocation,
)
from app.services import resolver_case_service as svc
from scripts.resolver_scenarios import Ledger, fresh_session


@pytest.fixture
def ledger():
    db = fresh_session()
    try:
        yield Ledger(db)
    finally:
        db.close()


def bundle(ledger, memo="ACME CORPORATION INV-4001 INV-4002"):
    acme = ledger.customer("Acme Corporation")
    a = ledger.invoice("INV-4001", acme, "100.00")
    b = ledger.invoice("INV-4002", acme, "250.00")
    ledger.invoice("INV-4003", acme, "75.00")
    return ledger.bank("350.00", memo), a, b


def tie(ledger):
    acme = ledger.customer("Acme Corporation")
    ledger.invoice("INV-1", acme, "300.00")
    ledger.invoice("INV-2", acme, "300.00")
    return ledger.bank("300.00", "WIRE 9921")


def payments(ledger):
    return ledger.db.query(Payment).order_by(Payment.id).all()


# ------------------------------------------------------------------ the scan
class TestScan:
    def test_stores_one_case_per_unmatched_transaction(self, ledger):
        txn, _, _ = bundle(ledger)
        ledger.bank("1.00", "MISC")
        result = svc.run_resolver_scan(ledger.db, ledger.org.id)
        assert result == {"scanned": 2, "proposals": 1, "needs_review": 1}
        assert ledger.db.query(ResolverCase).count() == 2

    def test_rescanning_updates_the_case_instead_of_duplicating_it(self, ledger):
        bundle(ledger)
        svc.run_resolver_scan(ledger.db, ledger.org.id)
        svc.run_resolver_scan(ledger.db, ledger.org.id)
        assert ledger.db.query(ResolverCase).count() == 1

    def test_a_case_follows_the_ledger(self, ledger):
        txn = tie(ledger)
        svc.run_resolver_scan(ledger.db, ledger.org.id)
        assert svc.cases_for(ledger.db, [txn.id])[txn.id]["status"] == "needs_review"
        # one of the two invoices gets paid elsewhere; the other is now the only fit
        ledger.db.query(Invoice).filter(Invoice.invoice_number == "INV-2").one().payment_status = PaymentStatus.paid
        ledger.db.commit()
        svc.run_resolver_scan(ledger.db, ledger.org.id)
        assert svc.cases_for(ledger.db, [txn.id])[txn.id]["allocations"][0]["invoice_number"] == "INV-1"

    def test_only_unmatched_transactions_are_resolved(self, ledger):
        txn, _, _ = bundle(ledger)
        txn.status = "matched"
        ledger.db.commit()
        assert svc.run_resolver_scan(ledger.db, ledger.org.id)["scanned"] == 0

    def test_the_scan_is_limited_to_the_newest_transactions(self, ledger, monkeypatch):
        monkeypatch.setattr(config, "RESOLVER_SCAN_LIMIT", 2)
        for day in (1, 2, 3):
            ledger.bank("5.00", f"MISC {day}", when=date(2026, 6, day))
        assert svc.run_resolver_scan(ledger.db, ledger.org.id)["scanned"] == 2
        stored = {c.bank_transaction.transaction_date for c in ledger.db.query(ResolverCase).all()}
        assert stored == {date(2026, 6, 3), date(2026, 6, 2)}

    def test_the_scan_never_writes_payments(self, ledger):
        bundle(ledger)
        svc.run_resolver_scan(ledger.db, ledger.org.id)
        assert payments(ledger) == [] and ledger.db.query(SuggestedAllocation).count() == 0

    def test_case_view_is_plain_parsed_data(self, ledger):
        txn, a, _ = bundle(ledger)
        svc.run_resolver_scan(ledger.db, ledger.org.id)
        view = svc.cases_for(ledger.db, [txn.id])[txn.id]
        assert view["status"] == "proposal" and view["hypothesis"] == "bundle"
        assert {x["invoice_number"] for x in view["allocations"]} == {"INV-4001", "INV-4002"}
        assert view["evidence"] and isinstance(view["evidence"][0], str)

    def test_cases_for_nothing_is_empty(self, ledger):
        assert svc.cases_for(ledger.db, []) == {}


# ------------------------------------------------------------------ accepting
class TestAccept:
    def test_accepting_a_bundle_records_a_payment_per_invoice_and_matches_the_transaction(self, ledger):
        txn, a, b = bundle(ledger)
        svc.run_resolver_scan(ledger.db, ledger.org.id)

        out = svc.accept_case(ledger.db, ledger.org.id, txn, is_owner=True)

        assert out.ok and out.code == "accepted"
        assert [(p.invoice_id, p.amount, p.bank_transaction_id) for p in payments(ledger)] == [
            (a.id, Decimal("100.00"), txn.id), (b.id, Decimal("250.00"), txn.id),
        ]
        ledger.db.expire_all()
        assert ledger.db.get(Invoice, a.id).payment_status == PaymentStatus.paid
        assert ledger.db.get(Invoice, b.id).payment_status == PaymentStatus.paid
        assert ledger.db.get(BankTransaction, txn.id).status == "matched"
        assert ledger.db.query(ResolverCase).one().decision == "accepted"
        assert ledger.db.query(SuggestedAllocation).count() == 0

    def test_accepting_a_part_payment_leaves_the_invoice_partially_paid(self, ledger):
        invoice = ledger.invoice("INV-10101", ledger.customer("Acme Corporation"), "1000.00", items=("Wedding cake",))
        txn = ledger.bank("400.00", "ACME CORPORATION INV-10101 part payment")
        svc.run_resolver_scan(ledger.db, ledger.org.id)
        assert svc.accept_case(ledger.db, ledger.org.id, txn, True).ok
        ledger.db.expire_all()
        assert ledger.db.get(Invoice, invoice.id).payment_status == PaymentStatus.partially_paid

    def test_accepting_money_out_pays_the_vendor_bill(self, ledger):
        flour = ledger.vendor("Flour Mill")
        a = ledger.invoice("FM-101", flour, "100.00")
        b = ledger.invoice("FM-102", flour, "250.00")
        txn = ledger.bank("-350.00", "FLOUR MILL FM-101 FM-102")
        svc.run_resolver_scan(ledger.db, ledger.org.id)
        assert svc.accept_case(ledger.db, ledger.org.id, txn, True).ok
        assert sorted(p.amount for p in payments(ledger)) == [Decimal("100.00"), Decimal("250.00")]

    def test_a_needs_review_case_cannot_be_accepted(self, ledger):
        txn = tie(ledger)
        svc.run_resolver_scan(ledger.db, ledger.org.id)
        out = svc.accept_case(ledger.db, ledger.org.id, txn, True)
        assert (out.ok, out.code) == (False, "no_proposal") and payments(ledger) == []

    def test_accepting_without_a_scan_is_refused(self, ledger):
        txn, _, _ = bundle(ledger)
        assert svc.accept_case(ledger.db, ledger.org.id, txn, True).code == "no_proposal"

    def test_it_cannot_be_accepted_twice(self, ledger):
        txn, _, _ = bundle(ledger)
        svc.run_resolver_scan(ledger.db, ledger.org.id)
        svc.accept_case(ledger.db, ledger.org.id, txn, True)
        assert svc.accept_case(ledger.db, ledger.org.id, txn, True).code == "not_open"
        assert len(payments(ledger)) == 2

    def test_a_ledger_that_changed_since_the_proposal_is_refused_and_refreshed(self, ledger):
        txn, a, b = bundle(ledger)
        svc.run_resolver_scan(ledger.db, ledger.org.id)
        # someone pays INV-4001 by hand after the page was shown
        ledger.db.add(Payment(invoice_id=a.id, amount=Decimal("100.00"), paid_date=date(2026, 6, 6), method="cash", status="completed"))
        a.payment_status = PaymentStatus.paid
        ledger.db.commit()

        out = svc.accept_case(ledger.db, ledger.org.id, txn, True)

        assert (out.ok, out.code) == (False, "changed")
        assert len(payments(ledger)) == 1                       # only the manual one - nothing was applied
        assert ledger.db.get(BankTransaction, txn.id).status == "unmatched"
        assert svc.cases_for(ledger.db, [txn.id])[txn.id]["status"] == "needs_review"   # the page now tells the truth

    def test_a_large_amount_needs_the_owner(self, ledger, monkeypatch):
        monkeypatch.setattr(config, "RESOLVER_OWNER_APPROVAL_ABOVE", Decimal("100.00"))
        txn, _, _ = bundle(ledger)
        svc.run_resolver_scan(ledger.db, ledger.org.id)

        refused = svc.accept_case(ledger.db, ledger.org.id, txn, is_owner=False)
        assert (refused.ok, refused.code) == (False, "needs_owner") and payments(ledger) == []

        assert svc.accept_case(ledger.db, ledger.org.id, txn, is_owner=True).ok

    def test_a_bookkeeper_may_accept_up_to_the_limit(self, ledger, monkeypatch):
        monkeypatch.setattr(config, "RESOLVER_OWNER_APPROVAL_ABOVE", Decimal("350.00"))
        txn, _, _ = bundle(ledger)
        svc.run_resolver_scan(ledger.db, ledger.org.id)
        assert svc.accept_case(ledger.db, ledger.org.id, txn, is_owner=False).ok

    def test_accepting_replaces_a_competing_agent_proposal(self, ledger):
        txn, a, b = bundle(ledger)
        stale = ledger.db.query(Invoice).filter(Invoice.invoice_number == "INV-4003").one()
        ledger.db.add(SuggestedAllocation(bank_transaction_id=txn.id, invoice_id=stale.id, amount=Decimal("75.00"), kind="partial"))
        ledger.db.commit()
        svc.run_resolver_scan(ledger.db, ledger.org.id)

        assert svc.accept_case(ledger.db, ledger.org.id, txn, True).ok
        assert {p.invoice_id for p in payments(ledger)} == {a.id, b.id}      # not the older agent's pick

    def test_an_invoice_held_for_review_after_the_scan_stops_the_accept(self, ledger):
        from app.models.models import InvoiceStatus
        txn, a, b = bundle(ledger)
        svc.run_resolver_scan(ledger.db, ledger.org.id)
        b.invoice_status = InvoiceStatus.pending_review
        ledger.db.commit()
        out = svc.accept_case(ledger.db, ledger.org.id, txn, True)
        assert not out.ok and payments(ledger) == []


# ------------------------------------------------- the older agent's suggestions
class TestDisagreeingAllocations:
    def run_both_agents(self, ledger):
        from app.agents import cash_application_agent
        for txn in ledger.db.query(BankTransaction).all():
            cash_application_agent.propose_allocation(ledger.db, ledger.org.id, txn)
        ledger.db.commit()
        svc.run_resolver_scan(ledger.db, ledger.org.id)
        txns = ledger.db.query(BankTransaction).all()
        return txns, svc.cases_for(ledger.db, [t.id for t in txns])

    def test_an_unsupported_partial_payment_suggestion_is_flagged(self, ledger):
        """A 300 receipt that fits two 300 invoices exactly; the older agent offers it as a part payment of an unrelated 1000 invoice."""
        cedar = ledger.customer("Cedar Cafe")
        ledger.invoice("INV-8001", cedar, "300.00"); ledger.invoice("INV-8002", cedar, "300.00")
        ledger.invoice("INV-9000", ledger.customer("Birch Bistro"), "1000.00")
        txn = ledger.bank("300.00", "WIRE 9921")
        txns, cases = self.run_both_agents(ledger)
        assert txn.allocations                                     # the older agent did propose something
        assert svc.disagreeing_allocations(txns, cases) == {txn.id}

    def test_a_suggestion_the_resolver_also_proposes_is_not_flagged(self, ledger):
        bundle(ledger)
        txns, cases = self.run_both_agents(ledger)
        assert txns[0].allocations and svc.disagreeing_allocations(txns, cases) == set()

    def test_a_transaction_with_no_stored_case_is_never_flagged(self, ledger):
        txn, _, _ = bundle(ledger)
        from app.agents import cash_application_agent
        cash_application_agent.propose_allocation(ledger.db, ledger.org.id, txn)
        assert svc.disagreeing_allocations([txn], {}) == set()
