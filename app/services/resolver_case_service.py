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
from app.models.models import BankTransaction, ResolverCase, SuggestedAllocation
from app.services import reconciliation_resolver as resolver
from app.services.reconciliation_resolver import Resolution


# ----------------------------------------------------------------- storing
def _allocations(candidate) -> list[dict]:
    return [
        {"invoice_id": a.invoice_id, "invoice_number": a.invoice_number, "amount": str(a.amount)}
        for a in (candidate.allocations if candidate else [])
    ]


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
    return case


def case_view(case: ResolverCase) -> dict:
    """A template-friendly copy (plain data, parsed)."""
    return {
        "status": case.status, "hypothesis": case.hypothesis.replace("_", " "), "score": case.score, "reason": case.reason,
        "allocations": json.loads(case.allocations_json), "evidence": json.loads(case.evidence_json),
        "alternatives": json.loads(case.alternatives_json),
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
