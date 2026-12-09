"""
What the app does with an AI's reading of an invoice, for the mistakes the
hosted model really made on the extraction test set (2026-12-09).
"""

import json

import pytest

from app.schemas.extraction import LLMExtractedInvoice
from app.services import llm_extraction_service as svc
from app.services.llm_client import LLMUnavailableError

LINE = {"description": "Flour", "quantity": 2, "unit_price": 10.5}


def _read(monkeypatch, scanned=False, **fields):
    reply = json.dumps({"vendor_name": "Golden Grain", "line_items": [LINE], **fields})
    monkeypatch.setattr(svc, "chat", lambda **kwargs: reply)
    monkeypatch.setattr(svc, "chat_with_image", lambda **kwargs: reply)
    return svc.extract_invoice_from_image(b"picture") if scanned else svc.extract_invoice_with_llm("text")


@pytest.mark.parametrize("scanned", [False, True])
def test_a_blank_tax_or_discount_is_zero_not_a_failed_reading(monkeypatch, scanned):
    result = _read(monkeypatch, scanned, tax=None, discount=None, currency=None)

    assert (result.vendor_name, result.tax, result.discount, result.currency) == ("Golden Grain", 0, 0, "USD")
    assert len(result.line_items) == 1


def test_blank_line_numbers_and_a_blank_list_take_their_defaults(monkeypatch):
    result = _read(monkeypatch, line_items=[{"description": "Flour", "quantity": None, "unit_price": None}])
    assert (result.line_items[0].quantity, result.line_items[0].unit_price) == (1, 0)
    assert _read(monkeypatch, line_items=None).line_items == []


@pytest.mark.parametrize("printed", [-106.21, 106.21, "-106.21"])
def test_a_discount_is_an_amount_to_take_off_whatever_its_sign(monkeypatch, printed):
    assert _read(monkeypatch, discount=printed).discount == 106.21


def test_a_negative_price_or_tax_is_left_alone(monkeypatch):
    """A credit line or a tax refund really is negative."""
    result = _read(monkeypatch, tax=-5, line_items=[{**LINE, "unit_price": -10.5}])
    assert result.tax == -5 and result.line_items[0].unit_price == -10.5


@pytest.mark.parametrize("field", ["tax", "discount", "line_items"])
def test_a_value_that_makes_no_sense_is_still_refused(monkeypatch, field):
    with pytest.raises(LLMUnavailableError):
        _read(monkeypatch, **{field: "lots"})


def test_blank_lists_are_never_shared_between_invoices():
    first, second = (LLMExtractedInvoice(line_items=None) for _ in range(2))
    assert first.line_items is not second.line_items


@pytest.mark.parametrize("prompt", [svc.SYSTEM_PROMPT, svc.VISION_PROMPT])
def test_both_prompts_cover_invoices_that_print_the_buyer_first(prompt):
    assert "some invoices print the buyer first" in prompt
    assert "almost always the very first line" not in prompt
