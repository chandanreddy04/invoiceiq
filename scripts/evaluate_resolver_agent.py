"""
Step 4: does the model beat plain code on the cases plain code cannot settle?

Compares four ARMS on the same cases (all start from a scripted baseline
that has already left each case for review):
  scripted        the scripted resolver alone - escalates every one of these
  items           scripted + a plain-code line-item word-overlap signal, run
                  through the SAME safety gate the model's proposals face -
                  the competitor the model must actually beat
  agent           the model-driven loop, production safety gate
  agent_relaxed   the loop with the relevance rule off (everything else on) -
                  shows what that rule costs in missed cases and buys in avoided mistakes

Cases: SEMANTIC_SCENARIOS (8, hand-written) + generate_semantic_cases() (reproducible).

Run (deterministic arms only, instant):
    ./.venv/Scripts/python.exe scripts/evaluate_resolver_agent.py --arms scripted items
Run with a real local model (slow: tens of seconds per turn on CPU):
    $env:OLLAMA_MODEL="phi3.5"; $env:RESOLVER_AGENT_MAX_SECONDS="300"
    ./.venv/Scripts/python.exe scripts/evaluate_resolver_agent.py --arms agent agent_relaxed --out data/resolver_eval_phi35.jsonl
Summarise saved runs:
    ./.venv/Scripts/python.exe scripts/evaluate_resolver_agent.py --summarize data/resolver_eval_phi35.jsonl

Grades (same meaning as evaluate_resolver.py): correct / wrong_confident /
missed_proposal / wrong_explanation. The number that decides everything is
wrong_confident - an assistant that sometimes escalates a case it could have
settled costs a minute; one that offers a wrong proposal costs trust.
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agents import reconciliation_resolver_agent as agent
from app.core import config
from app.services import reconciliation_resolver as resolver
from app.services.llm_client import MODEL_NAME, is_available
from scripts.evaluate_resolver import grade_resolver
from scripts.resolver_scenarios import SEMANTIC_SCENARIOS, Ledger, generate_semantic_cases, fresh_session

ARMS = ("scripted", "items", "agent", "agent_relaxed")


def style_of(name: str) -> str:
    return name.split("_", 1)[1] if name.startswith("gen") else "hand"


# --------------------------------------------------------- the competitor arm
def item_overlap_resolve(db, org_id, txn) -> resolver.Resolution:
    """Scripted baseline plus ONE plain-code signal: words shared by the memo
    and a candidate invoice's number/line items but by no rival's. Proposes
    only when exactly one candidate has such words, and only through the same
    gate the model's proposals go through - so any difference between this
    arm and the agent is the model's contribution, not a looser rule."""
    base = resolver.resolve_transaction(db, org_id, txn, use_item_evidence=False)
    if base.status == "proposal":
        return base
    run = agent._Run(db, org_id, txn, base)
    memo_words = agent._content_words(base.ctx.memo.raw)
    seen = {a.invoice_number for c in base.candidates for a in c.allocations}
    passing = []
    for c in base.candidates:
        if c.hypothesis not in resolver.PAYABLE or c.violations or not c.allocations:
            continue
        action = agent.Action(
            action="propose", hypothesis=c.hypothesis.value,
            allocations=[agent.ProposedLine(invoice_number=a.invoice_number, amount=str(a.amount)) for a in c.allocations],
            evidence_quotes=sorted(memo_words) or ["-"],
        )
        # Quote only the words that actually occur in the memo (all of memo_words do).
        gate = agent.gate_proposal(base, action, seen, base.ctx.memo.raw, "", run.invoice_words)
        if gate.ok:
            passing.append(gate.candidate)
    if len(passing) == 1:
        return agent._accepted(base, passing[0], agent.Action(action="propose", evidence_quotes=["memo words match this invoice's record"]))
    return base


# ------------------------------------------------------------------- one run
def run_case(scenario, arm: str) -> dict:
    db = fresh_session()
    try:
        ledger = Ledger(db)
        txn = scenario.build(ledger)
        started = time.monotonic()
        stop, turns, reasoning = arm, 0, ""
        if arm == "scripted":
            res = resolver.resolve_transaction(db, ledger.org.id, txn, use_item_evidence=False)
        elif arm == "items":
            res = item_overlap_resolve(db, ledger.org.id, txn)
        else:
            out = agent.resolve_with_agent(db, ledger.org.id, txn, require_record_link=(arm == "agent"), baseline_item_evidence=False)
            res, stop, turns, reasoning = out.resolution, out.stop_reason, len(out.trace), out.model_reasoning
        return {
            "case": scenario.name, "style": style_of(scenario.name), "arm": arm, "model": MODEL_NAME if arm.startswith("agent") else "-",
            "grade": grade_resolver(scenario, res), "status": res.status, "stop": stop, "turns": turns,
            "invoices": sorted(a.invoice_number for a in res.best.allocations) if res.status == "proposal" else [],
            "seconds": round(time.monotonic() - started, 1), "reasoning": reasoning[:200],
        }
    finally:
        db.close()


# ------------------------------------------------------------------- summary
def summarize(records: list[dict]) -> None:
    keys = sorted({(r["arm"], r["model"]) for r in records}, key=lambda k: (ARMS.index(k[0]), k[1]))
    print(f"{'arm':<15}{'model':<16}{'n':>3} {'correct':>8} {'missed':>7} {'WRONG-CONF':>11} {'wrong-expl':>11} {'avg s':>7}")
    print("-" * 82)
    for arm, model in keys:
        rows = [r for r in records if (r["arm"], r["model"]) == (arm, model)]
        c = defaultdict(int)
        for r in rows:
            c[r["grade"]] += 1
        avg = sum(r["seconds"] for r in rows) / len(rows)
        print(f"{arm:<15}{model:<16}{len(rows):>3} {c['correct']:>8} {c['missed_proposal']:>7} {c['wrong_confident']:>11} {c['wrong_explanation']:>11} {avg:>7.1f}")

    print("\nBy case style (correct / n):")
    styles = sorted({r["style"] for r in records})
    print(f"{'arm':<15}{'model':<16}" + "".join(f"{s:>11}" for s in styles))
    for arm, model in keys:
        cells = []
        for s in styles:
            rows = [r for r in records if (r["arm"], r["model"], r["style"]) == (arm, model, s)]
            cells.append(f"{sum(r['grade'] == 'correct' for r in rows)}/{len(rows)}")
        print(f"{arm:<15}{model:<16}" + "".join(f"{x:>11}" for x in cells))

    bad = [r for r in records if r["grade"] == "wrong_confident"]
    if bad:
        print("\nWrong-confident cases:")
        for r in bad:
            print(f"  [{r['arm']}/{r['model']}] {r['case']}: proposed {r['invoices']} via {r['stop']}. {r['reasoning']}")
    stops = defaultdict(int)
    for r in records:
        if r["arm"].startswith("agent"):
            stops[(r["arm"], r["stop"])] += 1
    if stops:
        print("\nHow the agent runs ended:", ", ".join(f"{a}:{s}={n}" for (a, s), n in sorted(stops.items())))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=["scripted", "items"])
    parser.add_argument("--cases", type=int, default=20, help="how many generated cases (hand-written ones always included)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--only", help="run just this case name")
    parser.add_argument("--out", help="append one JSON line per run to this file")
    parser.add_argument("--summarize", nargs="+", help="summarise saved JSONL files and exit")
    args = parser.parse_args()

    if args.summarize:
        summarize([json.loads(line) for f in args.summarize for line in Path(f).read_text(encoding="utf-8").splitlines() if line.strip()])
        return 0

    if any(a.startswith("agent") for a in args.arms) and not is_available():
        print(f"The language model ({MODEL_NAME}) is not reachable - cannot run the agent arms.")
        return 1

    scenarios = [*SEMANTIC_SCENARIOS, *generate_semantic_cases(args.cases, args.seed)]
    if args.only:
        scenarios = [s for s in scenarios if s.name == args.only]
    print(f"{len(scenarios)} cases | arms={args.arms} | model={MODEL_NAME} | max_steps={config.RESOLVER_AGENT_MAX_STEPS} "
          f"max_seconds={config.RESOLVER_AGENT_MAX_SECONDS}\n", flush=True)

    records = []
    out = open(args.out, "a", encoding="utf-8") if args.out else None
    try:
        for arm in args.arms:
            for s in scenarios:
                r = run_case(s, arm)
                records.append(r)
                if out:
                    out.write(json.dumps(r) + "\n")
                    out.flush()
                print(f"[{arm}] {s.name:<38} {r['grade']:<16} {r['status']:<12} stop={r['stop']:<16} turns={r['turns']} {r['seconds']:>6.1f}s", flush=True)
    finally:
        if out:
            out.close()
    print()
    summarize(records)
    return 0


if __name__ == "__main__":
    sys.exit(main())
