"""
The extraction test set must be right before its results mean anything: every
answer has to be on the page, the money has to add up, and the scorer has to
notice the mistakes it is there to count. No AI is called here.
"""

from decimal import Decimal

from app.services import extraction_service
from scripts import extraction_cases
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
