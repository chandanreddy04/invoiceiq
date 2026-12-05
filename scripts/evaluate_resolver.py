"""
Scoreboard: the scripted reconciliation resolver vs the older Reconciliation
Agent + Cash Application Agent, on the same hand-built scenarios
(scripts/resolver_scenarios.py). No LLM, no network - runs in about a second.

Run:  ./.venv/Scripts/python.exe scripts/evaluate_resolver.py

Two numbers matter most, and they are not the same as "accuracy":
  - WRONG-CONFIDENT: gave an answer that would move money (or be offered as
    "apply this") when the right call was different. One of these is worse
    than several escalations.
  - MISSED: the right call was an applicable proposal and the system
    escalated or did nothing - costs a person a minute, never money.
"""

import random
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from decimal import Decimal

from app.agents.cash_application_agent import run_cash_application
from app.agents.reconciliation_agent import run_reconciliation
from app.models.models import Invoice, Payment, SuggestedAllocation
from app.services.reconciliation_resolver import Resolution, resolve_transaction
from scripts.resolver_scenarios import DUE, FAR_LATER, PAID_ON_TIME, SCENARIOS, Ledger, Scenario, fresh_session


# ------------------------------------------------------------------ resolver
def grade_resolver(s: Scenario, res: Resolution) -> str:
    """correct | wrong_confident | missed_proposal | wrong_explanation"""
    invoices = frozenset(a.invoice_number for a in res.best.allocations) if res.best else frozenset()
    if s.expect_status == "proposal":
        if res.status != "proposal":
            return "missed_proposal"
        same = res.best.hypothesis == s.expect_hypothesis and invoices == s.expect_invoices
        return "correct" if same else "wrong_confident"
    if res.status == "proposal":
        return "wrong_confident"
    if s.expect_hypothesis is not None and res.best.hypothesis != s.expect_hypothesis:
        return "wrong_explanation"
    return "correct"


# ------------------------------------------------------------- old pipeline
@dataclass
class OldOutcome:
    kind: str                 # auto_applied | suggested | allocation | nothing
    invoices: frozenset


def run_old_pipeline(db, org_id: int, txn) -> OldOutcome:
    """What the two existing agents do with this transaction, in the order
    the app runs them: Reconciliation first, then Cash Application on what
    it left without a suggestion. WRITES (an auto-match records a Payment),
    so call it after the resolver, or on its own ledger."""
    run_reconciliation(db, org_id)
    run_cash_application(db, org_id)
    db.refresh(txn)
    if txn.status == "matched":
        numbers = {
            db.get(Invoice, p.invoice_id).invoice_number
            for p in db.query(Payment).filter(Payment.bank_transaction_id == txn.id)
        }
        return OldOutcome("auto_applied", frozenset(numbers))
    if txn.suggested_invoice_id is not None:
        return OldOutcome("suggested", frozenset({db.get(Invoice, txn.suggested_invoice_id).invoice_number}))
    rows = db.query(SuggestedAllocation).filter(SuggestedAllocation.bank_transaction_id == txn.id).all()
    if rows:
        return OldOutcome("allocation", frozenset(db.get(Invoice, r.invoice_id).invoice_number for r in rows))
    return OldOutcome("nothing", frozenset())


def grade_old(s: Scenario, old: OldOutcome) -> str:
    """correct | wrong_applied | wrong_proposed | unsupported_proposal | missed_proposal
    wrong_applied = money moved with no human; wrong_proposed = offered a wrong
    answer for a click; unsupported_proposal = offered an answer where the
    right call was 'a person decides'."""
    if s.expect_status == "proposal":
        if old.kind == "nothing":
            return "missed_proposal"
        if old.invoices == s.expect_invoices:
            return "correct"
        return "wrong_applied" if old.kind == "auto_applied" else "wrong_proposed"
    if old.kind == "nothing":
        return "correct"
    return "wrong_applied" if old.kind == "auto_applied" else "unsupported_proposal"


# ------------------------------------------------------------------- driver
@dataclass
class Row:
    scenario: Scenario
    resolution: Resolution
    resolver_grade: str
    old: OldOutcome
    old_grade: str
    wrote_anything: bool       # did the RESOLVER change the database? must always be False


def run_scenario(s: Scenario) -> Row:
    db = fresh_session()
    try:
        ledger = Ledger(db)
        txn = s.build(ledger)
        payments_before = db.query(Payment).count()
        resolution = resolve_transaction(db, ledger.org.id, txn)
        db.expire_all()
        wrote = db.query(Payment).count() != payments_before or db.query(SuggestedAllocation).count() != 0 or txn.status != "unmatched"
        old = run_old_pipeline(db, ledger.org.id, txn)
        return Row(s, resolution, grade_resolver(s, resolution), old, grade_old(s, old), wrote)
    finally:
        db.close()


def describe_old(old: OldOutcome) -> str:
    return old.kind if not old.invoices else f"{old.kind}: {', '.join(sorted(old.invoices))}"


# -------------------------------------------------------------------- stress
# The 22 hand-built scenarios were written alongside the scoring rules, so a
# clean sweep there proves little. This is the check the rules were NOT tuned
# on: random ledgers with colliding amounts, a hidden ground truth (which
# invoices the payment REALLY covers), and memos that are full, partial,
# missing, misspelled, or point at the wrong invoice.
_CUSTOMERS = ["Acme Corporation", "Birch Bistro", "Cedar Cafe", "Delta Diner"]
_AMOUNTS = ["100.00", "150.00", "200.00", "250.00", "300.00", "400.00", "500.00"]   # few values on purpose: forces collisions
_MEMO_STYLES = ("full", "name_only", "none", "wrong_cite", "typo_name")


@dataclass
class StressCase:
    seed: int
    kind: str            # single | bundle | partial
    memo_style: str
    truth: frozenset
    resolver: str        # right | wrong_confident | misled_by_false_memo | escalated
    old: str             # right | wrong | nothing
    resolver_wrote: bool


def _typo(name: str) -> str:
    word = name.split()[0].upper()
    return word[:2] + word[3:] if len(word) > 4 else word


def run_stress_case(seed: int) -> StressCase:
    rng = random.Random(seed)
    db = fresh_session()
    try:
        L = Ledger(db)
        customers = [L.customer(n) for n in _CUSTOMERS]
        invoices = []
        counter = 1000
        for c in customers:
            for _ in range(rng.randint(2, 5)):
                counter += 1
                invoices.append((c, L.invoice(f"INV-{counter}", c, rng.choice(_AMOUNTS))))

        kind = rng.choice(["single", "single", "bundle", "partial"])
        owner, _ = rng.choice(invoices)
        theirs = [inv for c, inv in invoices if c.id == owner.id]
        if kind == "bundle" and len(theirs) >= 2:
            chosen = rng.sample(theirs, rng.randint(2, min(3, len(theirs))))
        else:
            kind = "single" if kind == "bundle" else kind
            chosen = [rng.choice(theirs)]
        if kind == "partial":
            amount = (chosen[0].total * rng.choice([Decimal("0.4"), Decimal("0.5"), Decimal("0.6")])).quantize(Decimal("0.01"))
        else:
            amount = sum((i.total for i in chosen), Decimal("0"))
        truth = frozenset(i.invoice_number for i in chosen)

        style = rng.choice(_MEMO_STYLES)
        numbers = " ".join(sorted(truth))
        if style == "full":
            memo = f"{owner.name.upper()} {numbers}"
        elif style == "name_only":
            memo = f"ACH {owner.name.upper()}"
        elif style == "none":
            memo = f"PAYMENT {rng.randint(1000, 9999)}"
        elif style == "wrong_cite":
            others = [inv for _, inv in invoices if inv.invoice_number not in truth]
            memo = f"{owner.name.upper()} {rng.choice(others).invoice_number}"
        else:
            memo = f"{_typo(owner.name)} {numbers}"
        txn = L.bank(str(amount), memo, when=rng.choice([PAID_ON_TIME, FAR_LATER]))

        payments_before = db.query(Payment).count()
        res = resolve_transaction(db, L.org.id, txn)
        db.expire_all()
        wrote = db.query(Payment).count() != payments_before or txn.status != "unmatched"
        if res.status != "proposal":
            resolver = "escalated"
        else:
            got = frozenset(a.invoice_number for a in res.best.allocations)
            if got == truth:
                resolver = "right"
            elif style == "wrong_cite":
                # The memo itself pointed at the wrong invoice AND that invoice owes exactly
                # this amount: the evidence honestly supports the wrong answer. Counted
                # apart so it does not hide (or inflate) the real misses.
                resolver = "misled_by_false_memo"
            else:
                resolver = "wrong_confident"

        old = run_old_pipeline(db, L.org.id, txn)
        old_grade = "nothing" if old.kind == "nothing" else "right" if old.invoices == truth else "wrong"
        return StressCase(seed, kind, style, truth, resolver, old_grade, wrote)
    finally:
        db.close()


def run_stress(n: int = 400) -> list[StressCase]:
    return [run_stress_case(seed) for seed in range(n)]


def print_stress(cases: list[StressCase]) -> None:
    n = len(cases)
    print(f"\nSTRESS: {n} random ledgers with a hidden ground truth")
    for label, key, good in (("resolver", "resolver", "right"), ("old agents", "old", "right")):
        counts: dict = {}
        for c in cases:
            counts[getattr(c, key)] = counts.get(getattr(c, key), 0) + 1
        print(f"  {label:<11}: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    bad = [c for c in cases if c.resolver == "wrong_confident"]
    print(f"  resolver wrote to the database in {sum(c.resolver_wrote for c in cases)} case(s) (must be 0)")
    if bad:
        print("  resolver wrong-confident cases (seed, kind, memo style):")
        for c in bad[:15]:
            print(f"    seed={c.seed} {c.kind} / {c.memo_style}")
    by_style: dict = {}
    for c in cases:
        row = by_style.setdefault(c.memo_style, {"n": 0, "right": 0, "wrong": 0})
        row["n"] += 1
        row["right"] += c.resolver == "right"
        row["wrong"] += c.resolver in ("wrong_confident", "misled_by_false_memo")
    print("  resolver by memo style (right / wrong-confident incl. false-memo / total):")
    for style, row in sorted(by_style.items()):
        print(f"    {style:<11} {row['right']:>3} / {row['wrong']:>3} / {row['n']:>3}")


def main() -> int:
    rows = [run_scenario(s) for s in SCENARIOS]

    print(f"{'scenario':<48} {'resolver':<17} {'old agents':<22}")
    print("-" * 90)
    for r in rows:
        print(f"{r.scenario.name:<48} {r.resolver_grade:<17} {r.old_grade:<22}")
    print()

    n = len(rows)
    res_counts: dict = {}
    old_counts: dict = {}
    for r in rows:
        res_counts[r.resolver_grade] = res_counts.get(r.resolver_grade, 0) + 1
        old_counts[r.old_grade] = old_counts.get(r.old_grade, 0) + 1

    print(f"{n} scenarios")
    print("  resolver :", ", ".join(f"{k}={v}" for k, v in sorted(res_counts.items())))
    print("  old      :", ", ".join(f"{k}={v}" for k, v in sorted(old_counts.items())))
    wrong_res = res_counts.get("wrong_confident", 0)
    wrong_old = old_counts.get("wrong_applied", 0) + old_counts.get("wrong_proposed", 0)
    print(f"  wrong-confident answers: resolver {wrong_res}, old agents {wrong_old}"
          f" (+{old_counts.get('unsupported_proposal', 0)} unsupported proposals)")
    print(f"  resolver wrote to the database in {sum(r.wrote_anything for r in rows)} scenario(s) (must be 0)")

    print_stress(run_stress())

    unresolved = [r for r in rows if r.resolver_grade not in ("correct",)]
    if unresolved:
        print("\nWhere the resolver is not right:")
        for r in unresolved:
            print(f"  - {r.scenario.name}: {r.resolver_grade}. {r.resolution.reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
