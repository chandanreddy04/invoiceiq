"""
Bank/ledger CSV import - turns an uploaded statement into BankTransaction
rows. Deterministic, no LLM.

Columns: date (YYYY-MM-DD), description, amount (signed: negative = money
out, settles a vendor bill; positive = money in, settles a customer
invoice), and an OPTIONAL currency (3-letter code, default USD). Two
real gaps from the 2026-09-06 QA audit are closed here:

- Currency used to be ignored entirely, so every imported row became USD
  and a EUR payment could never match a EUR invoice.
- Uploading the same statement twice created every row twice, which then
  looked like a second set of unmatched payments.

De-duplication compares each row with what is already stored and with
the other rows in the same file as a MULTISET: a row that appears k times
in the file is imported only (k - already stored) times. That drops an
exact re-upload completely, yet still keeps two genuinely identical
payments that really did happen on the same day (two identical 25.00
coffee-supplier debits), which a plain "skip if it already exists"
rule would silently lose.

Malformed rows are skipped, not fatal - the same "degrade, don't block"
rule the rest of this app uses.
"""

import csv
import io
from collections import Counter
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

from sqlalchemy.orm import Session

from app.models.models import BankTransaction

_CENT = Decimal("0.01")


@dataclass
class ImportResult:
    created: int = 0
    skipped_duplicate: int = 0
    skipped_invalid: int = 0


def _parse_row(row: dict) -> tuple[date, str, Decimal, str] | None:
    try:
        txn_date = date.fromisoformat((row.get("date") or "").strip())
        description = (row.get("description") or "").strip() or "(no description)"
        amount = Decimal((row.get("amount") or "").strip()).quantize(_CENT, rounding=ROUND_HALF_UP)
        currency = (row.get("currency") or "USD").strip().upper()
    except (ValueError, InvalidOperation, AttributeError):
        return None
    if len(currency) != 3 or not currency.isalpha():
        return None
    return txn_date, description, amount, currency


def import_bank_csv(db: Session, org_id: int, csv_text: str) -> ImportResult:
    result = ImportResult()
    parsed: list[tuple[date, str, Decimal, str]] = []
    for row in csv.DictReader(io.StringIO(csv_text)):
        item = _parse_row(row)
        if item is None:
            result.skipped_invalid += 1
        else:
            parsed.append(item)

    if not parsed:
        return result

    file_dates = {item[0] for item in parsed}
    existing = Counter(
        (t.transaction_date, t.description, Decimal(t.amount).quantize(_CENT), t.currency)
        for t in db.query(BankTransaction).filter(
            BankTransaction.organization_id == org_id,
            BankTransaction.transaction_date.in_(file_dates),
        )
    )

    for txn_date, description, amount, currency in parsed:
        key = (txn_date, description, amount, currency)
        if existing[key] > 0:
            existing[key] -= 1
            result.skipped_duplicate += 1
            continue
        db.add(BankTransaction(
            organization_id=org_id, transaction_date=txn_date, description=description,
            amount=amount, currency=currency,
        ))
        result.created += 1

    db.commit()
    return result
