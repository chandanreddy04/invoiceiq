"""
The one definition of "how much of this invoice is still owed" - what
was billed, minus every payment recorded against it, minus every credit
note issued against it, never below zero.

Before this existed, the same question was answered three different
ways: credit_note_service nets out payments and credits, but
reconciliation_agent and cash_application_agent compared a bank
transaction against the invoice's ORIGINAL total. The result (found by
the 2026-09-06 QA audit): the final instalment on a part-paid invoice
never matched anything, and Cash Application could propose more than
was actually still owed. Every caller that needs a balance should come
through here, so the answer can only be wrong in one place.

Payments are summed from Payment rows - the ledger of record - not from
Invoice.payment_status, which is a label that can be flipped by hand
with no money behind it.
"""

from decimal import Decimal
from typing import Iterable

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.models.models import CreditNote, Invoice, Payment

ZERO = Decimal("0")

# SQLite's default cap on bound parameters is 999; stay well under it.
_CHUNK = 500


def _to_decimal(value) -> Decimal:
    # str() first: building a Decimal straight from a float (which SQLite
    # can hand back for an aggregate) would carry binary-rounding noise.
    return Decimal(str(value)) if value is not None else ZERO


def _sums_by_invoice(db: Session, model, ids: list[int]) -> dict[int, Decimal]:
    totals: dict[int, Decimal] = {}
    for start in range(0, len(ids), _CHUNK):
        chunk = ids[start:start + _CHUNK]
        rows = (
            db.query(model.invoice_id, func.sum(model.amount))
            .filter(model.invoice_id.in_(chunk))
            .group_by(model.invoice_id)
            .all()
        )
        for invoice_id, total in rows:
            totals[invoice_id] = _to_decimal(total)
    return totals


def amount_paid(db: Session, invoice_id: int) -> Decimal:
    return _sums_by_invoice(db, Payment, [invoice_id]).get(invoice_id, ZERO)


def amount_credited(db: Session, invoice_id: int) -> Decimal:
    return _sums_by_invoice(db, CreditNote, [invoice_id]).get(invoice_id, ZERO)


def remaining_balances(db: Session, invoices: Iterable[Invoice]) -> dict[int, Decimal]:
    """Batch form: two grouped queries for any number of invoices, so a
    page that scans a whole ledger doesn't issue two queries per invoice."""
    invoices = list(invoices)
    ids = [inv.id for inv in invoices]
    if not ids:
        return {}
    paid = _sums_by_invoice(db, Payment, ids)
    credited = _sums_by_invoice(db, CreditNote, ids)
    result: dict[int, Decimal] = {}
    for inv in invoices:
        left = Decimal(inv.total) - paid.get(inv.id, ZERO) - credited.get(inv.id, ZERO)
        result[inv.id] = left if left > ZERO else ZERO
    return result


def remaining_balance(db: Session, invoice: Invoice) -> Decimal:
    return remaining_balances(db, [invoice])[invoice.id]
