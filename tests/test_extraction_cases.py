"""
The extraction test set must be right before its results mean anything: every
answer has to be on the page, the money has to add up, and the scorer has to
notice the mistakes it is there to count. No AI is called here.
"""

from decimal import Decimal

import httpx
import pytest

from app.services import extraction_service, llm_extraction_service
from app.services.llm_client import LLMUnavailableError
from scripts import evaluate_extraction, extraction_cases
from scripts.evaluate_extraction import score

CASES = extraction_cases.all_cases()


def _perfect(case):
    return {
        "vendor_name": case.vendor_name, "vendor_tax_id": case.vendor_tax_id, "invoice_number": case.invoice_number,
        "invoice_date": case.invoice_date.isoformat(), "due_date": case.due_date.isoformat(), "currency": case.currency,
        "tax": float(case.tax), "discount": float(case.discount),
        "line_items": [{"description": d, "quantity": q, "unit_price": float(p)} for d, q, p in case.lines],
    }


def test_the_set_is_48_invoices_with_unique_names():
    assert len(CASES) == 48 and len({c.name for c in CASES}) == 48
    assert sum(c.scanned for c in CASES) == 8


def test_the_set_is_the_same_every_time():
    again = extraction_cases.all_cases()
    assert [(c.name, c.invoice_number, c.total) for c in CASES] == [(c.name, c.invoice_number, c.total) for c in again]


def test_every_answer_is_printed_on_its_page():
    for case in CASES:
        text = extraction_service.extract_text_from_pdf(extraction_cases.render(case))
        expected = [case.vendor_name, case.invoice_number, case.printed["invoice_date"], case.printed["due_date"],
                    case.printed["total"], case.vendor_tax_id or case.vendor_name] + [d for d, _, _ in case.lines]
        missing = [value for value in expected if value not in text]
        assert not missing, f"{case.name}: not on the page: {missing}"


def test_the_money_adds_up_and_the_mix_covers_tax_discount_and_currencies():
    for case in CASES:
        assert case.total == extraction_cases.money(sum(q * p for _, q, p in case.lines) + case.tax - case.discount)
        assert case.total > 0 and case.due_date > case.invoice_date
    assert any(c.tax for c in CASES) and any(c.discount for c in CASES)
    assert {c.currency for c in CASES} == {"USD", "EUR", "GBP"}
    assert max(len(c.lines) for c in CASES) >= 8


def test_a_perfect_reading_scores_everything_right():
    for case in CASES:
        assert all(score(case, _perfect(case)).values()), case.name


def test_a_dropped_line_or_a_misread_price_makes_the_money_wrong():
    case = next(c for c in CASES if len(c.lines) >= 3)
    dropped = _perfect(case)
    dropped["line_items"] = dropped["line_items"][1:]
    misread = _perfect(case)
    misread["line_items"][0]["unit_price"] += 0.5

    for read in (dropped, misread):
        result = score(case, read)
        assert not result["lines"] and not result["money"]
        assert result["invoice_number"] and result["vendor_name"]


def test_no_reply_scores_nothing():
    assert not any(score(CASES[0], None).values())


def test_tax_read_as_zero_is_caught():
    case = next(c for c in CASES if c.tax > Decimal("0"))
    read = _perfect(case)
    read["tax"] = 0

    result = score(case, read)

    assert not result["tax"] and not result["money"] and result["lines"]


# ---------------------------------------------------- a busy or refusing service is not a wrong reading
def _service(monkeypatch, *outcomes):
    """The reader gives these in turn: an HTTP status (raised the way the app raises it) or an answer."""
    monkeypatch.setattr(evaluate_extraction.time, "sleep", lambda seconds: None)
    turns = iter(outcomes)

    def extract(text):
        outcome = next(turns)
        if isinstance(outcome, dict):
            return llm_extraction_service.LLMExtractedInvoice.model_validate(outcome)
        if outcome == "gibberish":
            raise LLMUnavailableError("bad json") from ValueError("bad json")
        request = httpx.Request("POST", "https://example.test")
        response = httpx.Response(outcome, request=request, headers={"retry-after": "1"})
        raise LLMUnavailableError("http") from httpx.HTTPStatusError("x", request=request, response=response)

    monkeypatch.setattr(llm_extraction_service, "extract_invoice_with_llm", extract)


def test_a_rate_limit_is_waited_out(monkeypatch):
    _service(monkeypatch, 429, 503, _perfect(CASES[0]))
    read, why, _ = evaluate_extraction.read_invoice(CASES[0])
    assert why is None and all(score(CASES[0], read).values())


@pytest.mark.parametrize("outcome", [401, 403])
def test_a_refused_key_stops_the_run_instead_of_scoring_zero(monkeypatch, outcome):
    _service(monkeypatch, outcome)
    with pytest.raises(evaluate_extraction.ServiceProblem):
        evaluate_extraction.read_invoice(CASES[0])


@pytest.mark.parametrize("outcome, why", [(400, "service error 400"), ("gibberish", "reply was not usable")])
def test_an_answer_the_app_could_not_use_is_counted_and_named(monkeypatch, outcome, why):
    _service(monkeypatch, outcome)
    read, reason, _ = evaluate_extraction.read_invoice(CASES[0])
    assert read is None and reason == why
