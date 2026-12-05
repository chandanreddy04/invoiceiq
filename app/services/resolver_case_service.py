"""
Stores the reconciliation resolver's answers and turns an ACCEPTED
proposal into real payments - the integration layer between the resolver
(read-only, app/services/reconciliation_resolver.py) and the app.

Two rules shape everything here:

1. The stored case is a display copy, never an instruction. Accepting it
   re-derives the answer from the CURRENT ledger and refuses if it no
   longer matches what the person was shown (an invoice was paid, credited
   or rejected in the meantime, a better-evidenced rival appeared). They
   are told, and the stored case is refreshed.
2. The resolver never writes a Payment. Accepting hands the re-derived
   allocation to cash_application_agent.apply_allocation(), the one place
   that moves money for splits and part-payments, which re-checks every
   line against the current remaining balance before writing anything.

Only SCRIPTED answers are stored and accepted here. The model-driven loop
(app/agents/reconciliation_resolver_agent.py) is not part of the page scan
- see docs/RECONCILIATION_RESOLVER.md for why.
"""

import json
from dataclasses import dataclass
from decimal import Decimal

from sqlalchemy.orm import Session

from app.agents import cash_application_agent
from app.core import config
from app.models.models import BankTransaction, Invoice, PaymentStatus, ResolverCase, SuggestedAllocation
from app.services import balance_service, credit_note_service, on_account_service
from app.services import reconciliation_resolver as resolver
from app.services.reconciliation_resolver import Hypothesis, Resolution


# ----------------------------------------------------------------- storing
def _allocations(candidate) -> list[dict]:
    return [
        {"invoice_id": a.invoice_id, "invoice_number": a.invoice_number, "amount": str(a.amount)}
        for a in (candidate.allocations if candidate else [])
    ]


def writeoff_offer(resolution: Resolution) -> Decimal | None:
    """The gap an owner may write off, if this resolution offers one - else None.

    Offered only when the best reading is a single-invoice short payment that is
    small (the resolver's own fee/discount policy produced it), has no violations
    (not a blocked invoice) and is identified with real evidence - the memo cites
    the invoice or names its customer/vendor - rather than merely "the only
    invoice it could be". Writing off money is only as safe as knowing WHICH
    invoice was paid."""
    best = resolution.best
    if (
        best is None or best.hypothesis != Hypothesis.FEE_OR_DISCOUNT or best.violations
        or len(best.allocations) != 1 or best.invoice_gap <= 0
        or best.score < config.RESOLVER_WRITEOFF_MIN_SCORE
    ):
        return None
    return best.invoice_gap


def onaccount_offer(resolution: Resolution) -> Decimal | None:
    """The amount that could be KEPT ON ACCOUNT for the payer, if this
    resolution offers it - else None. Two readings qualify, both only when the
    resolver is sure whose money it is (a score of at least
    RESOLVER_ONACCOUNT_MIN_SCORE: the memo cites the invoice, or names the party):
      - an overpayment: the invoice is paid what it owes, the excess is kept
      - money from a known party with nothing open that fits ("invoice not yet
        entered"): all of it is kept, to apply when the invoice exists
    Never when something blocks the reading (a violation)."""
    best = resolution.best
    if best is None or best.violations or best.party_id is None or best.unapplied_cash <= 0:
        return None
    if best.score < config.RESOLVER_ONACCOUNT_MIN_SCORE:
        return None
    if best.hypothesis == Hypothesis.OVERPAYMENT and len(best.allocations) == 1:
        return best.unapplied_cash
    if best.hypothesis == Hypothesis.INVOICE_NOT_ENTERED and not best.allocations:
        return best.unapplied_cash
    return None


def save_resolution(db: Session, org_id: int, resolution: Resolution) -> ResolverCase:
    """Upsert: one case per transaction, always the latest answer. Does not
    commit - the caller owns the transaction."""
    case = db.query(ResolverCase).filter(ResolverCase.bank_transaction_id == resolution.transaction_id).first()
    if case is None:
        case = ResolverCase(organization_id=org_id, bank_transaction_id=resolution.transaction_id)
        db.add(case)
    best = resolution.best
    case.status = resolution.status
    case.hypothesis = best.hypothesis.value
    case.score = Decimal(str(round(best.score, 2)))
    case.reason = resolution.reason
    case.allocations_json = json.dumps(_allocations(best))
    case.evidence_json = json.dumps(best.evidence)
    case.alternatives_json = json.dumps([
        {"hypothesis": c.hypothesis.value, "summary": resolver._describe(c), "score": round(c.score, 2)}
        for c in resolution.alternatives
    ])
    case.source = "scripted"
    case.writeoff_gap = writeoff_offer(resolution)
    case.onaccount_amount = onaccount_offer(resolution)
    return case


def case_view(case: ResolverCase) -> dict:
    """A template-friendly copy (plain data, parsed)."""
    return {
        "status": case.status, "hypothesis": case.hypothesis.replace("_", " "), "score": case.score, "reason": case.reason,
        "allocations": json.loads(case.allocations_json), "evidence": json.loads(case.evidence_json),
        "alternatives": json.loads(case.alternatives_json),
        "writeoff_gap": case.writeoff_gap,
        "onaccount_amount": case.onaccount_amount,
        "onaccount_applies": bool(json.loads(case.allocations_json)),   # False: nothing to pay, all of it is kept
    }


def run_resolver_scan(db: Session, org_id: int) -> dict:
    """Resolve the newest unmatched transactions and store each answer.
    Scripted and read-only apart from the case rows it writes."""
    unmatched = (
        db.query(BankTransaction)
        .filter(BankTransaction.organization_id == org_id, BankTransaction.status == "unmatched")
        .order_by(BankTransaction.transaction_date.desc(), BankTransaction.id.desc())
        .limit(config.RESOLVER_SCAN_LIMIT)
        .all()
    )
    proposals = 0
    for txn in unmatched:
        resolution = resolver.resolve_transaction(db, org_id, txn)
        save_resolution(db, org_id, resolution)
        proposals += resolution.status == "proposal"
    db.commit()
    return {"scanned": len(unmatched), "proposals": proposals, "needs_review": len(unmatched) - proposals}


def disagreeing_allocations(transactions: list[BankTransaction], cases: dict[int, dict]) -> set[int]:
    """Ids of transactions where the Cash Application Agent has a one-click
    allocation proposal that the Resolver does NOT support: it has no proposal
    of its own, or it proposes something different. The older agent proposes
    from amounts alone (a 300 payment as a "partial payment" of an unrelated
    1000 invoice); the Resolver weighs memo, party and line items. The page
    warns before applying such a suggestion rather than hiding it - a person
    may still know better. Transactions with no stored case are not flagged."""
    flagged = set()
    for txn in transactions:
        case = cases.get(txn.id)
        if not txn.allocations or case is None:
            continue
        theirs = {(a.invoice_id, Decimal(a.amount)) for a in txn.allocations}
        ours = {(a["invoice_id"], Decimal(a["amount"])) for a in case["allocations"]}
        if case["status"] != "proposal" or theirs != ours:
            flagged.add(txn.id)
    return flagged


def cases_for(db: Session, txn_ids: list[int]) -> dict[int, dict]:
    if not txn_ids:
        return {}
    rows = db.query(ResolverCase).filter(ResolverCase.bank_transaction_id.in_(txn_ids)).all()
    return {c.bank_transaction_id: case_view(c) for c in rows}


# --------------------------------------------------------------- accepting
@dataclass(frozen=True)
class AcceptResult:
    ok: bool
    code: str            # accepted | no_proposal | changed | needs_owner | stale | not_open
    invoice_ids: tuple = ()


def accept_case(db: Session, org_id: int, txn: BankTransaction, is_owner: bool) -> AcceptResult:
    """Apply the resolver's proposal for this transaction, if it still holds.
    Commits on success; on a refusal the stored case is refreshed (and
    committed) so the page shows the current answer."""
    if txn.status != "unmatched":
        return AcceptResult(False, "not_open")
    case = db.query(ResolverCase).filter(ResolverCase.bank_transaction_id == txn.id).first()
    if case is None or case.status != "proposal":
        return AcceptResult(False, "no_proposal")

    shown = {(a["invoice_id"], Decimal(a["amount"])) for a in json.loads(case.allocations_json)}
    fresh = resolver.resolve_transaction(db, org_id, txn)
    now = {(a.invoice_id, a.amount) for a in fresh.best.allocations}
    if fresh.status != "proposal" or now != shown:
        save_resolution(db, org_id, fresh)
        db.commit()
        return AcceptResult(False, "changed")

    if abs(txn.amount) > config.RESOLVER_OWNER_APPROVAL_ABOVE and not is_owner:
        return AcceptResult(False, "needs_owner")

    db.query(SuggestedAllocation).filter(SuggestedAllocation.bank_transaction_id == txn.id).delete()
    for line in fresh.best.allocations:
        db.add(SuggestedAllocation(bank_transaction_id=txn.id, invoice_id=line.invoice_id, amount=line.amount, kind="resolver"))
    db.flush()
    if not cash_application_agent.apply_allocation(db, txn):
        db.commit()
        return AcceptResult(False, "stale")

    txn.suggested_invoice_id = None
    case.decision = "accepted"
    db.commit()
    return AcceptResult(True, "accepted", tuple(line.invoice_id for line in fresh.best.allocations))


def write_off_gap(db: Session, org_id: int, txn: BankTransaction, user_email: str, is_owner: bool) -> AcceptResult:
    """Record a short payment as received IN FULL SETTLEMENT: apply the money
    that arrived to the invoice, and write the small gap off with a credit
    note, so the invoice ends paid. OWNER ONLY - a write-off gives up money
    the customer owes (or, on a vendor bill, takes a discount the vendor
    allowed), which is a bigger decision than applying a payment.

    Re-derived from the current ledger first, like accept_case(); refused if
    the offer is gone or different. Payment and credit note are written in ONE
    transaction: if either part fails, neither is recorded. Codes:
      written_off | not_open | no_writeoff | changed | needs_owner | stale"""
    if txn.status != "unmatched":
        return AcceptResult(False, "not_open")
    case = db.query(ResolverCase).filter(ResolverCase.bank_transaction_id == txn.id).first()
    if case is None or case.writeoff_gap is None:
        return AcceptResult(False, "no_writeoff")

    fresh = resolver.resolve_transaction(db, org_id, txn)
    gap = writeoff_offer(fresh)
    shown = {(a["invoice_id"], Decimal(a["amount"])) for a in json.loads(case.allocations_json)}
    if gap is None or gap != Decimal(case.writeoff_gap) or {(a.invoice_id, a.amount) for a in fresh.best.allocations} != shown:
        save_resolution(db, org_id, fresh)
        db.commit()
        return AcceptResult(False, "changed")
    if not is_owner:
        return AcceptResult(False, "needs_owner")

    line = fresh.best.allocations[0]
    invoice = db.get(Invoice, line.invoice_id)
    try:
        db.query(SuggestedAllocation).filter(SuggestedAllocation.bank_transaction_id == txn.id).delete()
        db.add(SuggestedAllocation(bank_transaction_id=txn.id, invoice_id=invoice.id, amount=line.amount, kind="resolver"))
        db.flush()
        if not cash_application_agent.apply_allocation(db, txn):
            db.rollback()
            return AcceptResult(False, "stale")
        note = credit_note_service.create_credit_note(
            db, org_id, invoice,
            reason=(f"Short payment written off (bank fee or discount): {line.amount} received on {txn.transaction_date} "
                    f"(bank transaction #{txn.id}), {gap} short of the amount owed."),
            amount=gap, created_by=user_email, commit=False,
        )
        if balance_service.remaining_balance(db, invoice) != 0:
            raise credit_note_service.CreditNoteError("the invoice would not be fully settled")
        invoice.payment_status = PaymentStatus.paid
        txn.suggested_invoice_id = None
        case.decision = "written_off"
        case.decided_by = user_email
        db.commit()
    except credit_note_service.CreditNoteError:
        db.rollback()                       # the payment is rolled back with it: all or nothing
        return AcceptResult(False, "stale")
    return AcceptResult(True, "written_off", (invoice.id,))


def keep_on_account(db: Session, org_id: int, txn: BankTransaction, user_email: str, is_owner: bool) -> AcceptResult:
    """Apply what the invoice owes (if the payment is for one) and keep the
    rest ON ACCOUNT for the payer, together or not at all. Re-derived from
    the current ledger first, like accept_case(); the same owner-approval
    limit applies (the amount is the whole transaction). Codes:
      kept_on_account | not_open | no_onaccount | changed | needs_owner | stale"""
    if txn.status != "unmatched":
        return AcceptResult(False, "not_open")
    case = db.query(ResolverCase).filter(ResolverCase.bank_transaction_id == txn.id).first()
    if case is None or case.onaccount_amount is None:
        return AcceptResult(False, "no_onaccount")

    fresh = resolver.resolve_transaction(db, org_id, txn)
    amount = onaccount_offer(fresh)
    shown = {(a["invoice_id"], Decimal(a["amount"])) for a in json.loads(case.allocations_json)}
    if amount is None or amount != Decimal(case.onaccount_amount) or {(a.invoice_id, a.amount) for a in fresh.best.allocations} != shown:
        save_resolution(db, org_id, fresh)
        db.commit()
        return AcceptResult(False, "changed")
    if abs(txn.amount) > config.RESOLVER_OWNER_APPROVAL_ABOVE and not is_owner:
        return AcceptResult(False, "needs_owner")

    party_id = fresh.best.party_id
    customer_id, vendor_id = (party_id, None) if txn.amount > 0 else (None, party_id)
    try:
        invoice_ids = []
        if fresh.best.allocations:
            db.query(SuggestedAllocation).filter(SuggestedAllocation.bank_transaction_id == txn.id).delete()
            for line in fresh.best.allocations:
                db.add(SuggestedAllocation(bank_transaction_id=txn.id, invoice_id=line.invoice_id, amount=line.amount, kind="resolver"))
                invoice_ids.append(line.invoice_id)
            db.flush()
            if not cash_application_agent.apply_allocation(db, txn):
                db.rollback()
                return AcceptResult(False, "stale")
        else:
            txn.status = "matched"
        on_account_service.create_credit(
            db, org_id, customer_id=customer_id, vendor_id=vendor_id, amount=amount, currency=txn.currency, created_by=user_email,
            note=f"Kept on account from bank transaction #{txn.id} ({txn.transaction_date}): {txn.description[:200]}",
            source_bank_transaction_id=txn.id, commit=False,
        )
        txn.suggested_invoice_id = None
        case.decision = "kept_on_account"
        case.decided_by = user_email
        db.commit()
    except on_account_service.OnAccountError:
        db.rollback()
        return AcceptResult(False, "stale")
    return AcceptResult(True, "kept_on_account", tuple(invoice_ids))
