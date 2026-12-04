"""
Runs the REAL model through the resolver loop on the cases plain code
cannot settle (scripts/resolver_scenarios.py SEMANTIC_SCENARIOS) and
reports what it did. Slow and model-dependent - this is a measurement, not
a test (the loop's rules are tested without a model in
tests/test_reconciliation_resolver_agent.py).

Run:  ./.venv/Scripts/python.exe scripts/evaluate_resolver_agent.py
      OLLAMA_MODEL=llama3.1:8b ./.venv/Scripts/python.exe scripts/evaluate_resolver_agent.py --only sem_bundle_by_job
      (PowerShell: $env:OLLAMA_MODEL="llama3.1:8b"; ./.venv/Scripts/python.exe scripts/evaluate_resolver_agent.py --repeat 3)

Output per scenario: the grade of the FINAL status (correct / wrong_confident /
missed_proposal / wrong_explanation, same meaning as evaluate_resolver.py),
how the loop ended, how many turns it used, and the lookups it chose. The
number to watch is wrong_confident: a model that sometimes misses a
proposal is fine; one that ever applies a wrong one is not.

--repeat N runs every scenario N times (temperature is 0 but local models
still vary), because one run of a model proves little.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agents.reconciliation_resolver_agent import resolve_with_agent
from app.core import config
from app.services.llm_client import MODEL_NAME, is_available
from scripts.evaluate_resolver import grade_resolver
from scripts.resolver_scenarios import SEMANTIC_SCENARIOS, Ledger, fresh_session


def run_once(scenario):
    db = fresh_session()
    try:
        ledger = Ledger(db)
        txn = scenario.build(ledger)
        started = time.monotonic()
        result = resolve_with_agent(db, ledger.org.id, txn)
        elapsed = time.monotonic() - started
        grade = grade_resolver(scenario, result.resolution)
        invoices = sorted(a.invoice_number for a in result.resolution.best.allocations) if result.resolution.best else []
        return {
            "grade": grade, "status": result.resolution.status, "stop": result.stop_reason, "source": result.source,
            "turns": len(result.trace), "path": [t.kind + (":" + t.summary.split()[0] if t.kind == "lookup" else "") for t in result.trace],
            "invoices": invoices, "seconds": elapsed, "reasoning": result.model_reasoning,
            "rejections": [t.summary for t in result.trace if t.kind in ("rejected", "invalid")],
        }
    finally:
        db.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="run just this scenario name")
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()

    if not is_available():
        print(f"The language model ({MODEL_NAME}) is not reachable - nothing to evaluate.")
        return 1

    scenarios = [s for s in SEMANTIC_SCENARIOS if not args.only or s.name == args.only]
    print(f"model={MODEL_NAME}  max_steps={config.RESOLVER_AGENT_MAX_STEPS}  max_seconds={config.RESOLVER_AGENT_MAX_SECONDS}  repeat={args.repeat}\n")

    totals: dict = {}
    for s in scenarios:
        for n in range(args.repeat):
            r = run_once(s)
            totals[r["grade"]] = totals.get(r["grade"], 0) + 1
            print(f"{s.name:<40} {r['grade']:<17} {r['status']:<12} stop={r['stop']:<17} turns={r['turns']} {r['seconds']:>5.1f}s")
            print(f"    path: {' > '.join(r['path']) or '(none)'}  -> {', '.join(r['invoices']) or '-'}")
            for why in r["rejections"]:
                print(f"    rejected/invalid: {why}")
    print("\nTOTAL:", ", ".join(f"{k}={v}" for k, v in sorted(totals.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
