"""
Does what the AI read from an uploaded invoice add up to the total the
document itself prints?

A wrong reading looks exactly like a right one: on the extraction test set the
local model got 20 of 40 invoices' amounts wrong with nothing to warn anyone.
The printed total is an independent check, so the review form compares it with
the total worked out from the lines, tax and discount. It only ever warns - the
person reviewing decides. Plain arithmetic, no AI.
"""

import re
from decimal import Decimal, InvalidOperation

from app.services.validation_service import calculate_line_total

ZERO = Decimal("0")
_NUMBER = re.compile(r"\d[\d.,'  ]*\d|\d")


def to_amount(value) -> Decimal | None:
    """A finite, non-negative money amount, or None if it isn't one."""
    try:
        amount = Decimal(str(value).replace(",", "").strip())
        return amount.quantize(Decimal("0.01")) if amount.is_finite() and amount >= 0 else None
    except InvalidOperation:
        return None


def _number(value) -> Decimal:
    """What the form or the model gave, or 0 - a typo in the form must not break the page."""
    try:
        number = Decimal(str(value or 0))
    except InvalidOperation:
        return ZERO
    return number if number.is_finite() else ZERO


def _readings(token: str) -> set[Decimal]:
    """Every amount a printed number could be: 1,234.50 and 1.234,50 are both 1234.50."""
    token = re.sub(r"['  ]", "", token).strip(".,")
    out = set()
    for thousands, point in ((",", "."), (".", ",")):
        amount = to_amount(token.replace(thousands, "").replace(point, "."))
        if amount is not None:
            out.add(amount)
    return out


def is_printed_in(text: str, amount: Decimal) -> bool:
    """Whether the document really shows this amount. A model asked for the
    printed total sometimes adds the lines up itself - and a total made from a
    wrong reading always agrees with that reading, so it would prove nothing."""
    for token in _NUMBER.findall(text):
        # "12 5.25" may be two numbers or one, so try the whole run and its pieces
        if any(amount in _readings(piece) for piece in (token, *token.split())):
            return True
    return False


def check(items: list[dict], tax, discount, printed) -> dict:
    """items: dicts with quantity and unit_price. Returns status ("match" |
    "mismatch" | "unknown"), the printed and computed totals, and - for a
    mismatch - how far apart they are."""
    printed = to_amount(printed) if printed not in (None, "") else None
    computed = sum((calculate_line_total(_number(i.get("quantity")), _number(i.get("unit_price"))) for i in items), ZERO)
    computed += _number(tax) - _number(discount)
    computed = computed.quantize(Decimal("0.01"))
    if printed is None:
        status = "unknown"
    else:
        status = "match" if printed == computed else "mismatch"
    return {
        "status": status, "printed": printed, "computed": computed,
        "difference": abs(printed - computed) if printed is not None else None,
    }
