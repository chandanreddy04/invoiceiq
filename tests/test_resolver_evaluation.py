"""
The step-4 evaluation's own machinery: the generated cases must be
reproducible and genuinely out of plain code's reach, and the plain-code
competitor arm must be safe. (The model arms are measured by
scripts/evaluate_resolver_agent.py, not tested here.)
"""

import pytest

from scripts.evaluate_resolver_agent import run_case, style_of
from scripts.resolver_scenarios import SEMANTIC_STYLES, generate_semantic_cases

CASES = generate_semantic_cases(20, seed=7)


def test_same_seed_gives_the_same_cases_and_a_different_seed_does_not():
    again = generate_semantic_cases(20, seed=7)
    assert [(c.name, c.why) for c in CASES] == [(c.name, c.why) for c in again]
    assert [c.why for c in CASES] != [c.why for c in generate_semantic_cases(20, seed=8)]


def test_every_style_is_represented_evenly():
    counts = {s: sum(style_of(c.name) == s for c in CASES) for s in SEMANTIC_STYLES}
    assert set(counts.values()) == {4}


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_plain_code_alone_leaves_every_generated_case_for_review(case):
    assert run_case(case, "scripted")["status"] == "needs_review"


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_the_line_item_overlap_arm_is_never_confidently_wrong(case):
    assert run_case(case, "items")["grade"] != "wrong_confident"


def test_the_line_item_overlap_arm_settles_word_matches_but_not_synonyms():
    by_style = {}
    for c in CASES:
        by_style.setdefault(style_of(c.name), []).append(run_case(c, "items")["grade"])
    assert set(by_style["words"]) == set(by_style["injected"]) == {"correct"}
    assert set(by_style["synonym"]) == {"missed_proposal"}      # the gap a model could fill
    assert set(by_style["irrelevant"]) == set(by_style["both"]) == {"correct"}
