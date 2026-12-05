"""
The reconciliation resolver, step 2: a SCRIPTED baseline - no LLM anywhere.

Takes a bank transaction the two existing agents could not settle and tries
every explanation in turn (exact, final instalment, bundle, partial, short-
pay with a fee/discount, overpayment, duplicate, refund, invoice not yet
entered). Each explanation is a plain-arithmetic candidate that is scored
from evidence and then checked against invariants. Result: either a
PROPOSAL (one explanation clearly ahead, applicable as-is) or NEEDS REVIEW
(ambiguous, unexplained, or needing a decision only a person can make),
with every alternative and the steps taken.

Why a baseline with no model: it measures how far plain code gets on the
same scenarios (scripts/resolver_scenarios.py) BEFORE a model is allowed
to choose the next lookup. The model is only worth adding if it beats this
on the cases this leaves unresolved.

Read-only by construction: nothing here writes a Payment, changes an
invoice, or touches the approval queue. Turning a proposal into payments
stays with cash_application_agent.apply_allocation(), behind a human click,
with its own apply-time re-check.

THE SCORING RULES (all deterministic; thresholds are named constants):
  start from a base score per explanation (an exact single match and an
  exact-sum bundle both start at 0.60 - each is unlikely by coincidence), then
    + memo cites every invoice used      (0.30)  /  cites some of them (0.20)
    - memo cites a different open invoice (0.25)  - evidence of a contradiction
    + memo names the invoices' customer/vendor (0.20)
    + exact match whose date is near the due date (0.10)
    + nothing else explains an amount-exact reading equally well (0.10)
    + memo words appear in this reading's line items and in no rival's (0.30)
    - they appear in a rival's line items and not in this reading's (0.25)
    - 0.20 per other invoice that explains it EQUALLY well or better
      (a rival that memo evidence ranks lower does not count against it)
  A proposal needs: a payable explanation with no violations, a score of at
  least PROPOSE_THRESHOLD, and no close rival (RUNNER_UP_MARGIN; see
  _is_close_rival for why an amount-exact reading and an inexact one such
  as an instalment are not weighed on score alone).
Fees, discounts, overpayments, duplicates, refunds and "invoice not yet
entered" are NEVER proposals - each needs a human decision; the resolver
explains it instead. (A short payment that fits the fee policy and is well
identified may be applied and written off by an OWNER, as an explicit action -
see resolver_case_service.write_off_gap(). An overpayment's excess, or money
from a known payer with no open invoice, can likewise be KEPT ON ACCOUNT - see
resolver_case_service.keep_on_account() and on_account_service.)
"""

from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum

from sqlalchemy.orm import Session

from app.agents.cash_application_agent import MIN_PARTIAL_FRACTION
from app.agents.reconciliation_agent import MATCH_WINDOW_DAYS
from app.models.models import BankTransaction, InvoiceDirection
from app.tools import reconciliation_tools as tools

PROPOSE_THRESHOLD = 0.80
RUNNER_UP_MARGIN = 0.15
PARTY_MATCH_MIN = 0.60

# An overpayment can't exceed this multiple of what the invoice still owes
# (1.0 = at most double). Without a bound, any large payment would be read
# as a huge "overpayment" on any small invoice the memo happens to name.
OVERPAYMENT_MAX_EXCESS_FRACTION = Decimal("1.0")

ZERO = Decimal("0")


class Hypothesis(str, Enum):
    EXACT = "exact"
    FINAL_INSTALMENT = "final_instalment"
    BUNDLE = "bundle"
    PARTIAL = "partial"
    FEE_OR_DISCOUNT = "fee_or_discount"
    OVERPAYMENT = "overpayment"
    DUPLICATE_PAYMENT = "duplicate_payment"
    REFUND = "refund"
    INVOICE_NOT_ENTERED = "invoice_not_entered"
    UNRELATED = "unrelated"


# Explanations where applying the allocations as-is settles the whole
# payment with nothing left over - the only ones that can be proposals.
PAYABLE = frozenset({Hypothesis.EXACT, Hypothesis.FINAL_INSTALMENT, Hypothesis.BUNDLE, Hypothesis.PARTIAL})
# Readings where the amount fits what is owed to the cent, vs readings that
# only work if it does NOT fit (an instalment, a short-pay, an overpayment).
_FULL_SETTLEMENT = frozenset({Hypothesis.EXACT, Hypothesis.FINAL_INSTALMENT, Hypothesis.BUNDLE})
_INEXACT = frozenset({Hypothesis.PARTIAL, Hypothesis.FEE_OR_DISCOUNT, Hypothesis.OVERPAYMENT})

_BASE_SCORE = {
    Hypothesis.EXACT: 0.60, Hypothesis.FINAL_INSTALMENT: 0.60, Hypothesis.BUNDLE: 0.60,
    Hypothesis.PARTIAL: 0.35, Hypothesis.FEE_OR_DISCOUNT: 0.40, Hypothesis.OVERPAYMENT: 0.35,
    Hypothesis.DUPLICATE_PAYMENT: 0.45, Hypothesis.REFUND: 0.40, Hypothesis.INVOICE_NOT_ENTERED: 0.45,
    Hypothesis.UNRELATED: 0.30,
}

_NEEDS_DECISION = {
    Hypothesis.FEE_OR_DISCOUNT: (
        "Looks like a payment short by a bank fee or discount. A person must decide: if the shortfall is "
        "accepted, the account owner can apply the payment and write the gap off with a credit note; "
        "otherwise follow up for the difference."
    ),
    Hypothesis.OVERPAYMENT: (
        "Looks like an overpayment. A person must decide what to do with the excess: where the payer is "
        "clearly identified it can be kept on account (and applied to a later invoice or refunded); "
        "otherwise apply the owed amount and handle the rest by hand."
    ),
    Hypothesis.DUPLICATE_PAYMENT: "Looks like a duplicate of a payment already recorded - check before applying anything.",
    Hypothesis.REFUND: "Looks like money coming back (a refund), not a payment against an invoice.",
    Hypothesis.INVOICE_NOT_ENTERED: "The memo names a known party, but nothing they owe fits - an invoice may not be entered yet.",
    Hypothesis.UNRELATED: "Nothing in the ledger explains this transaction.",
}


@dataclass(frozen=True)
class AllocationLine:
    invoice_id: int
    invoice_number: str
    amount: Decimal


@dataclass
class Candidate:
    hypothesis: Hypothesis
    allocations: list[AllocationLine]
    unapplied_cash: Decimal = ZERO     # money in the transaction that no allocation absorbs
    invoice_gap: Decimal = ZERO        # still owed on the invoice after this, read as a fee/discount
    score: float = 0.0
    evidence: list[str] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)
    party_id: int | None = None        # whose money this is, when the reading identifies them (overpayment, not-yet-entered)

    @property
    def invoice_ids(self) -> frozenset:
        return frozenset(a.invoice_id for a in self.allocations)


@dataclass(frozen=True)
class Step:
    tool: str
    summary: str


@dataclass
class Resolution:
    transaction_id: int
    status: str                          # "proposal" | "needs_review"
    best: Candidate | None
    alternatives: list[Candidate]
    reason: str
    steps: list[Step]
    candidates: list[Candidate] = field(default_factory=list)   # every candidate, ranked (best first)
    ctx: "_Ctx | None" = None                                   # what the lookups returned, for the agent loop


@dataclass
class _Ctx:
    txn: BankTransaction
    amount: Decimal
    memo: tools.ParsedMemo
    open: list[tools.OpenInvoice]
    open_by_id: dict
    party_scores: dict                   # party_id -> score, only those >= PARTY_MATCH_MIN
    party_names: dict
    mentioned: list[tools.MentionedInvoice]
    policy: tools.ResolverPolicy
    item_words: dict = field(default_factory=dict)   # invoice id -> content words of its line items (empty = signal off)


# ------------------------------------------------------------------ invariants
def check_invariants(
    amount: Decimal, allocations: list[AllocationLine], unapplied_cash: Decimal,
    hypothesis: Hypothesis, open_by_id: dict,
) -> list[str]:
    """The "laws of physics" for a resolution, independent of how it was
    produced - a scripted candidate today, a model's proposal in step 3.
    Returns the violations (empty = the arithmetic and the ledger agree)."""
    problems: list[str] = []
    seen: set = set()
    for a in allocations:
        if a.amount <= 0:
            problems.append(f"allocation to {a.invoice_number} is not positive")
        if a.invoice_id in seen:
            problems.append(f"invoice {a.invoice_number} appears twice")
        seen.add(a.invoice_id)
        inv = open_by_id.get(a.invoice_id)
        if inv is None:
            problems.append(f"invoice {a.invoice_number} is not open on this side of the ledger in this currency")
            continue
        if a.amount > inv.remaining:
            problems.append(f"allocation {a.amount} to {a.invoice_number} exceeds the {inv.remaining} still owed")
        if inv.blocked:
            problems.append(f"invoice {a.invoice_number} is {inv.status}; it cannot be applied until reviewed")
    if unapplied_cash < 0:
        problems.append("unapplied cash is negative")
    if sum((a.amount for a in allocations), ZERO) + unapplied_cash != amount:
        problems.append("allocations plus unapplied cash do not add up to the transaction amount")
    if hypothesis in PAYABLE and unapplied_cash != 0:
        problems.append("a payable explanation must leave no unapplied cash")
    return problems


# ---------------------------------------------------------------- generators
def _line(inv: tools.OpenInvoice, amount: Decimal) -> AllocationLine:
    return AllocationLine(inv.id, inv.number, amount)


def _corroborated(ctx: _Ctx, inv: tools.OpenInvoice) -> bool:
    return ctx.memo.mentions_invoice(inv.number) or inv.party_id in ctx.party_scores


def _exact(ctx: _Ctx) -> list[Candidate]:
    out = []
    for inv in ctx.open:
        if inv.remaining != ctx.amount:
            continue
        is_final = inv.remaining < inv.total
        c = Candidate(Hypothesis.FINAL_INSTALMENT if is_final else Hypothesis.EXACT, [_line(inv, ctx.amount)])
        c.evidence.append(
            f"Invoice {inv.number} still owes exactly {ctx.amount}"
            + (f" ({inv.total - inv.remaining} of its {inv.total} already paid or credited)." if is_final else ".")
        )
        out.append(c)
    return out


def _bundle(ctx: _Ctx) -> list[Candidate]:
    """Bundles never mix parties - one remittance covering several of ONE
    customer's (or vendor's) invoices is a real pattern; a coincidence
    across two is not."""
    out = []
    by_party: dict = {}
    for inv in ctx.open:
        if inv.party_id is not None:
            by_party.setdefault(inv.party_id, []).append(inv)
    for group in by_party.values():
        if len(group) < 2:
            continue
        search = tools.find_combinations(group, ctx.amount)
        for combo in search.matches:
            c = Candidate(Hypothesis.BUNDLE, [_line(i, i.remaining) for i in combo])
            c.evidence.append(
                f"{len(combo)} invoices for {combo[0].party_name} owe {ctx.amount} together: "
                + ", ".join(i.number for i in combo) + "."
            )
            if search.truncated:
                c.evidence.append("The bundle search hit a size cap, so other combinations may exist.")
            out.append(c)
    return out


def _partial_and_short(ctx: _Ctx) -> list[Candidate]:
    """Payment below what an invoice still owes: either an instalment
    (PARTIAL) or short by a plausible fee/discount (FEE_OR_DISCOUNT, which
    explains more, so it replaces PARTIAL for the same invoice). Without any
    corroboration this is a guess, so it is only offered when memo or party
    backs the invoice, or when it is the only invoice it could be."""
    fits = [inv for inv in ctx.open if inv.remaining > ctx.amount]
    only_one = len(fits) == 1
    out = []
    for inv in fits:
        if not (_corroborated(ctx, inv) or only_one):
            continue
        gap = inv.remaining - ctx.amount
        if ctx.policy.gap_is_plausible_fee(gap, inv.remaining):
            c = Candidate(Hypothesis.FEE_OR_DISCOUNT, [_line(inv, ctx.amount)], invoice_gap=gap)
            c.evidence.append(
                f"Payment is {gap} short of the {inv.remaining} owed on {inv.number} - within the fee/discount "
                f"policy (at most {ctx.policy.max_fee_amount} and {ctx.policy.max_fee_percent}%)."
            )
            out.append(c)
        elif ctx.amount >= inv.remaining * MIN_PARTIAL_FRACTION:
            c = Candidate(Hypothesis.PARTIAL, [_line(inv, ctx.amount)])
            c.evidence.append(f"Payment is below the {inv.remaining} still owed on {inv.number}: an instalment.")
            out.append(c)
    return out


def _overpayment(ctx: _Ctx) -> list[Candidate]:
    out = []
    for inv in ctx.open:
        if inv.remaining < ctx.amount and _corroborated(ctx, inv):
            excess = ctx.amount - inv.remaining
            if excess > inv.remaining * OVERPAYMENT_MAX_EXCESS_FRACTION:
                continue
            c = Candidate(Hypothesis.OVERPAYMENT, [_line(inv, inv.remaining)], unapplied_cash=excess, party_id=inv.party_id)
            c.evidence.append(f"Payment is {excess} more than the {inv.remaining} owed on {inv.number}.")
            out.append(c)
    return out


def _duplicate(ctx: _Ctx, evidence: list[tools.Evidence]) -> list[Candidate]:
    paid_cited = [m for m in ctx.mentioned if m.remaining == 0]
    if not evidence and not paid_cited:
        return []
    kinds = {e.kind for e in evidence}
    score = _BASE_SCORE[Hypothesis.DUPLICATE_PAYMENT]
    if "same_amount_payment" in kinds:
        score += 0.30
    if "same_amount_transaction" in kinds:
        score += 0.10
    if paid_cited:
        score += 0.25
    c = Candidate(Hypothesis.DUPLICATE_PAYMENT, [], unapplied_cash=ctx.amount, score=min(score, 1.0))
    c.evidence += [e.detail for e in evidence]
    c.evidence += [f"The memo cites invoice {m.number}, which is already fully paid." for m in paid_cited]
    return [c]


def _refund(ctx: _Ctx, evidence: list[tools.Evidence], counterparty_ids: set) -> list[Candidate]:
    """counterparty_ids: parties on the OPPOSITE side of the ledger that the
    memo names. A refund of a vendor payment arrives as money IN, so the
    party to look for is a vendor, not one of the customers party_scores holds
    (customer and vendor ids are separate numbering spaces)."""
    if not evidence:
        return []
    score = _BASE_SCORE[Hypothesis.REFUND] + 0.35
    if any(e.party_id in counterparty_ids for e in evidence):
        score += 0.20
    c = Candidate(Hypothesis.REFUND, [], unapplied_cash=ctx.amount, score=min(score, 1.0))
    c.evidence += [e.detail for e in evidence]
    return [c]


def _not_entered(ctx: _Ctx, payable: list[Candidate]) -> list[Candidate]:
    if not ctx.party_scores:
        return []
    best_id = max(ctx.party_scores, key=ctx.party_scores.get)
    used = {inv_id for c in payable for inv_id in c.invoice_ids}
    if any(ctx.open_by_id[i].party_id == best_id for i in used if i in ctx.open_by_id):
        return []
    owed = [inv.remaining for inv in ctx.open if inv.party_id == best_id]
    c = Candidate(
        Hypothesis.INVOICE_NOT_ENTERED, [], unapplied_cash=ctx.amount, party_id=best_id,
        score=min(_BASE_SCORE[Hypothesis.INVOICE_NOT_ENTERED] + 0.30 * ctx.party_scores[best_id], 1.0),
    )
    c.evidence.append(
        f"The memo names {ctx.party_names[best_id]} ({ctx.party_scores[best_id]:.2f}), but nothing they owe fits this amount"
        + (f" (their open invoices owe: {', '.join(str(o) for o in owed)})." if owed else " (they have no open invoices).")
    )
    return [c]


# ------------------------------------------------------------------- scoring
def _item_links(cands: list[Candidate], ctx: _Ctx) -> dict:
    """candidate -> memo words that appear in its invoices' LINE ITEMS and in
    no rival reading's. "Wedding cake" in the memo and on one invoice's line
    item, but not on the other invoice, is evidence plain amount matching
    cannot see. Empty when the signal is off or nothing separates the
    candidates (words both readings share prove nothing)."""
    if not ctx.item_words:
        return {id(c): set() for c in cands}
    memo_words = tools.content_words(ctx.memo.raw)
    pool = [c for c in cands if c.hypothesis in PAYABLE and c.allocations]

    def words(c: Candidate) -> set:
        return set().union(*(ctx.item_words.get(a.invoice_id, set()) for a in c.allocations))

    links = {}
    for c in cands:
        rivals = [o for o in pool if o is not c and o.invoice_ids != c.invoice_ids]
        rival_words = set().union(*(words(o) for o in rivals), set())
        links[id(c)] = (memo_words & (words(c) - rival_words)) if c.allocations else set()
    return links


def _level(c: Candidate, ctx: _Ctx, linked: bool = False) -> int:
    """How strongly the memo backs this candidate, to compare rivals: a
    rival the memo ranks lower should not count as an equal."""
    if not c.allocations:
        return 0
    invs = [ctx.open_by_id[a.invoice_id] for a in c.allocations if a.invoice_id in ctx.open_by_id]
    if not invs:
        return 0
    cited = [ctx.memo.mentions_invoice(i.number) for i in invs]
    level = 2 if all(cited) else 1 if any(cited) else 0
    return level + (1 if all(i.party_id in ctx.party_scores for i in invs) else 0) + (1 if linked else 0)


def _score_allocation_candidates(cands: list[Candidate], ctx: _Ctx) -> None:
    links = _item_links(cands, ctx)
    levels = {id(c): _level(c, ctx, bool(links[id(c)])) for c in cands}
    for c in cands:
        score = _BASE_SCORE[c.hypothesis]
        invs = [ctx.open_by_id[a.invoice_id] for a in c.allocations if a.invoice_id in ctx.open_by_id]
        cited = [ctx.memo.mentions_invoice(i.number) for i in invs]
        if invs and all(cited):
            score += 0.30
            c.evidence.append("The memo cites " + ", ".join(i.number for i in invs) + ".")
        elif invs and any(cited):
            score += 0.20
            c.evidence.append("The memo cites some of these invoices.")
        else:
            elsewhere = [m for m in ctx.mentioned if m.remaining > 0 and m.id not in {i.id for i in invs}]
            if elsewhere:
                score -= 0.25
                c.evidence.append(
                    "The memo cites " + ", ".join(m.number for m in elsewhere) + ", which this explanation does not use."
                )
        if invs and all(i.party_id in ctx.party_scores for i in invs):
            score += 0.20
            names = {i.party_name for i in invs}
            c.evidence.append(f"The memo names {', '.join(sorted(n for n in names if n))}.")
        if not links[id(c)] and c.hypothesis in PAYABLE and any(
            links[id(o)] for o in cands if o is not c and o.hypothesis in PAYABLE and o.invoice_ids != c.invoice_ids
        ):
            # The memo describes a DIFFERENT reading's invoice (even one that is blocked
            # and so cannot be applied): applying this one would contradict it.
            score -= 0.25
            c.evidence.append("The memo's words match another invoice's line items, which this reading does not use.")
        if links[id(c)]:
            score += 0.30
            c.evidence.append(
                "The memo's words " + ", ".join(f"'{w}'" for w in sorted(links[id(c)])[:4])
                + " appear in this invoice's line items and in no other reading's."
            )
        if c.hypothesis in (Hypothesis.EXACT, Hypothesis.FINAL_INSTALMENT) and invs:
            if abs((ctx.txn.transaction_date - invs[0].due_date).days) <= MATCH_WINDOW_DAYS:
                score += 0.10
                c.evidence.append(f"Paid within {MATCH_WINDOW_DAYS} days of the due date.")
        rivals = [
            o for o in cands
            if o is not c and o.hypothesis == c.hypothesis and o.invoice_ids != c.invoice_ids
            and levels[id(o)] >= levels[id(c)] and not _has_violations(o, ctx)
        ]
        if rivals:
            score -= 0.20 * len(rivals)
            c.evidence.append(f"{len(rivals)} other explanation(s) of the same kind fit equally well.")
        elif c.hypothesis in _FULL_SETTLEMENT:
            score += 0.10
            c.evidence.append("Nothing else in the ledger explains this amount equally well.")
        c.score = max(0.0, min(1.0, round(score, 2)))


def _has_violations(c: Candidate, ctx: _Ctx) -> bool:
    return bool(check_invariants(ctx.amount, c.allocations, c.unapplied_cash, c.hypothesis, ctx.open_by_id))


# ------------------------------------------------------------------- resolve
def _is_close_rival(best: Candidate, other: Candidate) -> bool:
    """Does `other` stop `best` from being a proposal?

    An amount that matches what is owed to the cent is hard to get by
    coincidence; a reading that needs the amount NOT to fit (an instalment,
    a short-pay, an overpayment) explains less. So:
      - an inexact reading never counts against an amount-exact best, however
        well the memo backs it (a bundle is not in doubt because "one of its
        invoices, overpaid" also fits);
      - an amount-exact reading always counts against an inexact best (when
        the best is "an instalment" but a full-settlement reading also
        exists, a person decides);
      - everything else is a rival when it scores within RUNNER_UP_MARGIN.
    Same invoices under another payable label is the same answer, not a rival."""
    if other.hypothesis in PAYABLE and other.invoice_ids == best.invoice_ids and best.hypothesis in PAYABLE:
        return False
    if best.hypothesis in _FULL_SETTLEMENT and other.hypothesis in _INEXACT:
        return False
    if best.hypothesis in _INEXACT and other.hypothesis in _FULL_SETTLEMENT:
        return True
    return other.score >= best.score - RUNNER_UP_MARGIN


def _describe(c: Candidate) -> str:
    if c.allocations:
        lines = ", ".join(f"{a.amount} to {a.invoice_number}" for a in c.allocations)
        return f"{c.hypothesis.value}: apply {lines}"
    return c.hypothesis.value


def resolve_transaction(db: Session, org_id: int, txn: BankTransaction, use_item_evidence: bool = True) -> Resolution:
    steps: list[Step] = []
    direction = InvoiceDirection.incoming if txn.amount < 0 else InvoiceDirection.outgoing
    amount = abs(txn.amount)

    memo = tools.parse_memo(txn.description)
    steps.append(Step("parse_memo", f"{len(memo.name_tokens)} name word(s) found"))

    open_invoices = tools.find_open_invoices(db, org_id, direction, txn.currency)
    steps.append(Step("find_open_invoices", f"{len(open_invoices)} open {direction.value} invoice(s) in {txn.currency}"))

    matches = tools.match_party(db, org_id, direction, memo)
    party_scores = {m.party_id: m.score for m in matches if m.score >= PARTY_MATCH_MIN}
    party_names = {m.party_id: m.name for m in matches}
    steps.append(Step("match_party", ", ".join(f"{m.name} ({m.score:.2f})" for m in matches) or "no party named in the memo"))

    mentioned = tools.find_invoices_mentioned(db, org_id, direction, memo)
    steps.append(Step("find_invoices_mentioned", ", ".join(m.number for m in mentioned) or "the memo cites no invoice number"))

    ctx = _Ctx(
        txn=txn, amount=amount, memo=memo, open=open_invoices, open_by_id={i.id: i for i in open_invoices},
        party_scores=party_scores, party_names=party_names, mentioned=mentioned, policy=tools.get_policy(),
    )

    payable_and_fee = _exact(ctx) + _bundle(ctx) + _partial_and_short(ctx) + _overpayment(ctx)
    # A fee/discount reading of an invoice replaces the plain-instalment reading of the same one.
    fee_invoices = {i for c in payable_and_fee if c.hypothesis == Hypothesis.FEE_OR_DISCOUNT for i in c.invoice_ids}
    candidates = [c for c in payable_and_fee if not (c.hypothesis == Hypothesis.PARTIAL and c.invoice_ids <= fee_invoices)]
    steps.append(Step("generate_hypotheses", f"{len(candidates)} allocation explanation(s)"))
    if use_item_evidence and candidates:
        ctx.item_words = tools.invoice_item_words(db, sorted({i for c in candidates for i in c.invoice_ids}))
        steps.append(Step("invoice_item_words", f"line items read for {len(ctx.item_words)} invoice(s)"))

    _score_allocation_candidates(candidates, ctx)

    dup = tools.find_duplicate_evidence(db, org_id, txn)
    steps.append(Step("find_duplicate_evidence", f"{len(dup)} sign(s) of a repeat"))
    refund = tools.find_refund_evidence(db, org_id, txn)
    steps.append(Step("find_refund_evidence", f"{len(refund)} sign(s) of money coming back"))

    opposite = InvoiceDirection.outgoing if direction == InvoiceDirection.incoming else InvoiceDirection.incoming
    refund_parties = {
        m.party_id for m in tools.match_party(db, org_id, opposite, memo) if m.score >= PARTY_MATCH_MIN
    }
    steps.append(Step("match_party", f"{len(refund_parties)} {opposite.value}-side party(ies) named, for refund evidence"))

    candidates += _duplicate(ctx, dup) + _refund(ctx, refund, refund_parties) + _not_entered(ctx, candidates)
    if not candidates:
        c = Candidate(Hypothesis.UNRELATED, [], unapplied_cash=amount, score=_BASE_SCORE[Hypothesis.UNRELATED])
        c.evidence.append("No invoice, bundle, duplicate or refund explains this amount, and no known party is named.")
        candidates = [c]

    for c in candidates:
        c.violations = check_invariants(amount, c.allocations, c.unapplied_cash, c.hypothesis, ctx.open_by_id)
    steps.append(Step("check_invariants", f"{sum(1 for c in candidates if c.violations)} candidate(s) rejected"))

    valid = sorted((c for c in candidates if not c.violations), key=lambda c: (-c.score, c.hypothesis.value))
    invalid = sorted((c for c in candidates if c.violations), key=lambda c: (-c.score, c.hypothesis.value))
    ranked = valid + invalid
    best, others = ranked[0], ranked[1:]

    if best.violations:
        status, reason = "needs_review", "The best explanation cannot be applied yet: " + "; ".join(best.violations) + "."
    elif best.hypothesis not in PAYABLE:
        status, reason = "needs_review", _NEEDS_DECISION[best.hypothesis]
    elif best.score < PROPOSE_THRESHOLD:
        status = "needs_review"
        reason = f"Best explanation ({_describe(best)}) scores {best.score:.2f}, below the {PROPOSE_THRESHOLD:.2f} needed."
    else:
        rivals = [o for o in valid[1:] if _is_close_rival(best, o)]
        if rivals:
            status = "needs_review"
            reason = f"Close alternative: {_describe(rivals[0])} ({rivals[0].score:.2f}) vs {_describe(best)} ({best.score:.2f})."
        else:
            status, reason = "proposal", f"Apply: {_describe(best)} (score {best.score:.2f})."

    return Resolution(txn.id, status, best, others[:3], reason, steps, candidates=ranked, ctx=ctx)


def resolve_unmatched(db: Session, org_id: int) -> list[Resolution]:
    """Read-only pass over every still-unmatched transaction."""
    unmatched = (
        db.query(BankTransaction)
        .filter(BankTransaction.organization_id == org_id, BankTransaction.status == "unmatched")
        .order_by(BankTransaction.transaction_date.desc(), BankTransaction.id.desc())
        .all()
    )
    return [resolve_transaction(db, org_id, t) for t in unmatched]
