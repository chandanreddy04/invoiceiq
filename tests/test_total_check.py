"""
The warning shown when an uploaded invoice's amounts don't add up to the total
the document prints. No AI is called: the reading is supplied by each test.
"""

import json
import re
from decimal import Decimal

import pytest

from app.schemas.extraction import LLMExtractedInvoice
from app.services import extraction_service, llm_extraction_service, total_check_service
from scripts import evaluate_extraction, extraction_cases
from tests.test_api import OWNER_EMAIL, OWNER_PASSWORD, _blank_png_bytes, _login, client  # noqa: F401

LINES = [{"description": "Flour", "quantity": 2, "unit_price": 10.5}, {"description": "Sugar", "quantity": 1, "unit_price": 79.0}]


# --------------------------------------------------------------------------- the arithmetic

@pytest.mark.parametrize("printed, status, difference", [
    (105.0, "match", "0.00"),
    ("105.00", "match", "0.00"),
    (105.01, "mismatch", "0.01"),
    (95, "mismatch", "10.00"),
    (None, "unknown", None),
    ("", "unknown", None),
    ("nonsense", "unknown", None),
])
def test_the_lines_tax_and_discount_are_compared_with_the_printed_total(printed, status, difference):
    result = total_check_service.check(LINES, tax=10, discount=5, printed=printed)      # 21 + 79 + 10 - 5

    assert result["computed"] == Decimal("105.00") and result["status"] == status
    assert result["difference"] == (Decimal(difference) if difference else None)


def test_lines_are_rounded_the_way_the_saved_invoice_rounds_them():
    items = [{"quantity": 0.333, "unit_price": 10.0}] * 3               # 3.33 each, not 9.99 rounded up
    assert total_check_service.check(items, 0, 0, "9.99")["status"] == "match"


def test_no_line_items_read_at_all_is_a_mismatch():
    assert total_check_service.check([], 0, 0, 50)["status"] == "mismatch"


@pytest.mark.parametrize("bad", ["abc", "NaN", "Infinity", None, ""])
def test_a_typo_in_the_form_counts_as_zero_and_never_crashes(bad):
    items = [*LINES, {"quantity": bad, "unit_price": bad}]
    assert total_check_service.check(items, tax=bad, discount=bad, printed=100)["status"] == "match"


@pytest.mark.parametrize("text", [
    "Total Due: 1234.50", "Total $1,234.50", "Gesamt 1.234,50 €", "Total 1 234,50", "TOTAL 1'234.50", "x\n1234.5\ny", "2 1,234.50",
])
def test_an_amount_is_found_however_it_is_printed(text):
    assert total_check_service.is_printed_in(text, Decimal("1234.50"))


@pytest.mark.parametrize("text", ["", "no numbers", "Total 1234.51", "Ref 91234.50", "1234.50.1"])
def test_an_amount_that_is_not_there_is_not_found(text):
    assert not total_check_service.is_printed_in(text, Decimal("1234.50"))


# --------------------------------------------------------------------------- reading the total

def _read(monkeypatch, text="Total Due: 105.00", **fields):
    reply = json.dumps({"tax": 10, "discount": 5, "line_items": LINES, **fields})
    monkeypatch.setattr(llm_extraction_service, "chat", lambda **kwargs: reply)
    return llm_extraction_service.extract_invoice_with_llm(text)


def test_the_printed_total_is_read(monkeypatch):
    assert _read(monkeypatch, total=105.0).total == 105.0


def test_a_total_the_model_worked_out_itself_is_not_trusted(monkeypatch):
    """A line is missing, and the model "read" a total that fits what it did read."""
    assert _read(monkeypatch, text="Total Due: 140.00", total=105.0).total is None


@pytest.mark.parametrize("total", ["about a hundred", -5, [], {}, "NaN", True])
def test_an_unreadable_total_never_loses_the_rest_of_the_reading(monkeypatch, total):
    result = _read(monkeypatch, total=total)
    assert result.total is None and len(result.line_items) == 2


def test_a_reply_without_a_total_still_works(monkeypatch):
    assert _read(monkeypatch).total is None


@pytest.mark.parametrize("case", extraction_cases.all_cases(), ids=lambda c: c.name)
def test_a_perfect_reading_of_every_test_invoice_passes_the_check(case):
    if not case.scanned:
        text = extraction_service.extract_text_from_pdf(extraction_cases.render(case))
        assert total_check_service.is_printed_in(text, case.total)
    items = [{"quantity": q, "unit_price": p} for _, q, p in case.lines]
    assert total_check_service.check(items, case.tax, case.discount, case.total)["status"] == "match"


# --------------------------------------------------------------------------- what the person sees

def _boxes(html):
    return [" ".join(re.sub(r"<[^>]+>", "", b).split()) for b in re.findall(r'<div class="flash total-check.*?</div>', html, re.S)]


def _upload(client, monkeypatch, **fields):
    reading = LLMExtractedInvoice(**{
        "vendor_name": "Golden Grain", "invoice_number": "GG-1", "invoice_date": "2026-01-01", "due_date": "2026-01-31",
        "tax": 10, "discount": 5, "line_items": LINES, "total": 105.0, **fields,
    })
    monkeypatch.setattr(llm_extraction_service, "extract_invoice_from_image", lambda image: reading)
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    resp = client.post("/web/invoices/new/upload", files={"file": ("photo.png", _blank_png_bytes(), "image/png")})
    assert resp.status_code == 200
    return resp.text


def test_a_mismatch_is_shown_at_the_top_and_beside_the_button(client, monkeypatch):
    boxes = _boxes(_upload(client, monkeypatch, total=140.0))

    assert len(boxes) == 2
    for box in boxes:
        assert "Please check the amounts." in box
        assert "total is 140.00" in box and "add up to 105.00" in box and "difference of 35.00" in box


def test_amounts_that_add_up_say_so(client, monkeypatch):
    for box in _boxes(_upload(client, monkeypatch)):
        assert "add up to the total printed on the document: 105.00" in box and "Please check" not in box


def test_a_missing_total_says_nothing_was_checked(client, monkeypatch):
    for box in _boxes(_upload(client, monkeypatch, total=None)):
        assert "No printed total could be read" in box and "add up to 105.00" in box


def test_the_warning_survives_a_refused_save(client, monkeypatch):
    _upload(client, monkeypatch, total=140.0)
    form = {
        "direction": "incoming", "vendor_id": "1", "invoice_number": "GG-1", "invoice_date": "2026-01-31", "due_date": "2026-01-01",
        "tax": "10", "discount": "5", "printed_total": "140.00", "item_description_0": "Flour", "item_quantity_0": "1", "item_unit_price_0": "100",
    }
    resp = client.post("/web/invoices/new", data=form)

    assert resp.status_code == 422
    assert all("difference of 35.00" in box for box in _boxes(resp.text)) and len(_boxes(resp.text)) == 2


@pytest.mark.parametrize("bad", ["<script>alert(1)</script>", "abc", "-1"])
def test_a_tampered_total_is_ignored(client, monkeypatch, bad):
    _upload(client, monkeypatch)
    resp = client.post("/web/invoices/new", data={
        "direction": "incoming", "vendor_id": "1", "invoice_number": "X", "invoice_date": "2026-01-31", "due_date": "2026-01-01",
        "printed_total": bad, "item_description_0": "Flour", "item_quantity_0": "1", "item_unit_price_0": "100",
    })
    assert resp.status_code == 422 and "<script>alert" not in resp.text
    assert "No printed total" in _boxes(resp.text)[0]


def test_a_mismatch_warns_but_does_not_stop_the_save(client, monkeypatch):
    _upload(client, monkeypatch, total=140.0)
    resp = client.post("/web/invoices/new", data={
        "direction": "incoming", "vendor_id": "1", "invoice_number": "GG-1", "invoice_date": "2026-01-01", "due_date": "2026-01-31",
        "printed_total": "140.00", "item_description_0": "Flour", "item_quantity_0": "1", "item_unit_price_0": "100",
    }, follow_redirects=False)
    assert resp.status_code == 303


def test_an_invoice_typed_in_by_hand_shows_no_check(client):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    assert _boxes(client.get("/web/invoices/new").text) == []


# --------------------------------------------------------------------------- measuring it

def test_the_evaluation_counts_what_the_check_caught():
    def row(money, total):
        read = {"line_items": LINES, "tax": 10, "discount": 5, "total": total}
        score = {**{f: True for f in evaluate_extraction.FIELDS}, "money": money}
        return {"scanned": False, "layout": "plain", "seconds": 1, "score": score, "read": read}

    out = evaluate_extraction.report({"a": row(True, 105), "b": row(True, 104), "c": row(False, 140), "d": row(False, 105), "e": row(False, None)})

    assert re.search(r"wrong amounts it warned about +2 of 3", out)
    assert re.search(r"right amounts it called wrong +1 of 2", out)
