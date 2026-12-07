"""
Line-item evidence in the scripted resolver, on generated cases: one customer,
2-3 open invoices of the SAME amount (so the amount cannot choose), and a memo
of one of five kinds (see scripts/resolver_scenarios.generate_semantic_cases).

These cases came out of measuring a model-driven loop against plain code; the
loop was removed, and plain code's line-item signal is what is kept and tested
here: it settles word matches, never confidently picks wrongly, and honestly
misses synonyms ("bridal gateau" for "wedding cake") rather than guessing.
"""

import pytest

from app.services import reconciliation_resolver as resolver
from scripts.evaluate_resolver import grade_resolver
from scripts.resolver_scenarios import SEMANTIC_STYLES, Ledger, fresh_session, generate_semantic_cases

CASES = generate_semantic_cases(20, seed=7)


def style_of(name: str) -> str:
    return name.split("_", 1)[1]


def resolve(case, use_item_evidence=True):
    db = fresh_session()
    try:
        ledger = Ledger(db)
        txn = case.build(ledger)
        return resolver.resolve_transaction(db, ledger.org.id, txn, use_item_evidence=use_item_evidence)
    finally:
        db.close()


def test_same_seed_gives_the_same_cases_and_a_different_seed_does_not():
    again = generate_semantic_cases(20, seed=7)
    assert [(c.name, c.why) for c in CASES] == [(c.name, c.why) for c in again]
    assert [c.why for c in CASES] != [c.why for c in generate_semantic_cases(20, seed=8)]


def test_every_style_is_represented_evenly():
    counts = {s: sum(style_of(c.name) == s for c in CASES) for s in SEMANTIC_STYLES}
    assert set(counts.values()) == {4}


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_amount_and_name_matching_alone_leave_every_generated_case_for_review(case):
    assert resolve(case, use_item_evidence=False).status == "needs_review"


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_line_item_evidence_is_never_confidently_wrong(case):
    assert grade_resolver(case, resolve(case)) != "wrong_confident"


def test_line_item_evidence_settles_word_matches_but_not_synonyms():
    by_style = {}
    for c in CASES:
        by_style.setdefault(style_of(c.name), []).append(grade_resolver(c, resolve(c)))
    assert set(by_style["words"]) == set(by_style["injected"]) == {"correct"}
    assert set(by_style["synonym"]) == {"missed_proposal"}          # escalated to a person, not guessed
    assert set(by_style["irrelevant"]) == set(by_style["both"]) == {"correct"}
