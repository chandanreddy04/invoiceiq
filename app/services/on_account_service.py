"""
On-account credit: money held for a party that is not yet attached to an
invoice - the excess of an overpayment, or a deposit received before its
invoice was entered. Until this existed there was nowhere to put that money,
so the Resolver could only say "overpayment" and leave it to a person.

The rules, and the one idea behind them:
  - A credit is its own record (OnAccountCredit). It is never silently
    folded into an invoice or dropped.
  - Using a credit on an invoice writes an ordinary Payment row
    (method="on_account_credit") plus a CreditApplication linking the two.
    Invoice balances still come from payments and credit notes only
    (balance_service) - there is no second way to be "paid".
  - What is still available = amount - applied - refunded. It can never go
    below zero, and a credit only ever pays an invoice of the SAME party in
    the SAME currency.
  - Refunding is recorded here, not performed: the owner sends the money
    back outside the app and records that it happened. Nothing here moves
    real money.

Everything validates before it writes, and the `commit` flag lets a caller
(the Resolver's "keep on account") make credit creation part of a larger
all-or-nothing change.
"""

from datetime import date
from decimal import Decimal

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.agents.reconciliation_agent import REVIEW_BLOCKED_STATUSES
from app.models.models import (
    CreditApplication, Customer, Invoice, InvoiceDirection, OnAccountCredit, Payment, PaymentStatus, Vendor,
)
from app.services import balance_service

ZERO = Decimal("0")


class OnAccountError(Exception):
    """A credit operation that would break one of the rules above. Never clamped silently."""


def _applied(db: Session, credit_id: int) -> Decimal:
    total = db.query(func.sum(CreditApplication.amount)).filter(CreditApplication.credit_id == credit_id).scalar()
    return Decimal(str(total)) if total is not None else ZERO


def available(db: Session, credit: OnAccountCredit) -> Decimal:
    return max(Decimal(credit.amount) - _applied(db, credit.id) - Decimal(credit.refunded_amount or 0), ZERO)


def create_credit(
    db: Session, org_id: int, *, customer_id: int | None = None, vendor_id: int | None = None,
    amount: Decimal, currency: str, created_by: str, note: str | None = None,
    source_bank_transaction_id: int | None = None, commit: bool = True,
) -> OnAccountCredit:
    if (customer_id is None) == (vendor_id is None):
        raise OnAccountError("A credit belongs to exactly one customer or one vendor.")
    if amount <= 0:
        raise OnAccountError("A credit must be for more than zero.")
    party = db.get(Customer, customer_id) if customer_id is not None else db.get(Vendor, vendor_id)
    if party is None or party.organization_id != org_id:
        raise OnAccountError("Unknown customer or vendor.")
    credit = OnAccountCredit(
        organization_id=org_id, customer_id=customer_id, vendor_id=vendor_id, amount=amount, currency=currency.upper(),
        refunded_amount=ZERO, source_bank_transaction_id=source_bank_transaction_id, note=note, created_by=created_by,
    )
    db.add(credit)
    if commit:
        db.commit()
        db.refresh(credit)
    else:
        db.flush()
    return credit


def credits_for_party(db: Session, org_id: int, *, customer_id: int | None = None, vendor_id: int | None = None) -> list[OnAccountCredit]:
    query = db.query(OnAccountCredit).filter(OnAccountCredit.organization_id == org_id)
    query = query.filter(OnAccountCredit.customer_id == customer_id) if customer_id is not None else query.filter(OnAccountCredit.vendor_id == vendor_id)
    return query.order_by(OnAccountCredit.created_at.asc(), OnAccountCredit.id.asc()).all()


def available_for_invoice(db: Session, invoice: Invoice) -> list[tuple[OnAccountCredit, Decimal]]:
    """The party's credits that could be applied to this invoice (same party,
    same currency, something left), oldest first, with what is left of each."""
    credits = credits_for_party(db, invoice.organization_id, customer_id=invoice.customer_id) if invoice.customer_id is not None \
        else credits_for_party(db, invoice.organization_id, vendor_id=invoice.vendor_id)
    out = []
    for credit in credits:
        left = available(db, credit)
        if left > 0 and credit.currency.upper() == invoice.currency.upper():
            out.append((credit, left))
    return out


def party_totals(db: Session, org_id: int, *, customer_id: int | None = None, vendor_id: int | None = None) -> dict[str, Decimal]:
    """Currency -> total still available across the party's credits."""
    totals: dict[str, Decimal] = {}
    for credit in credits_for_party(db, org_id, customer_id=customer_id, vendor_id=vendor_id):
        left = available(db, credit)
        if left > 0:
            totals[credit.currency] = totals.get(credit.currency, ZERO) + left
    return totals


def apply_credit(
    db: Session, credit: OnAccountCredit, invoice: Invoice, amount: Decimal, applied_by: str, commit: bool = True,
) -> Payment:
    """Use `amount` of this credit to pay down the invoice."""
    if amount <= 0:
        raise OnAccountError("The amount to apply must be more than zero.")
    if credit.organization_id != invoice.organization_id:
        raise OnAccountError("That credit belongs to another organization.")
    same_party = (
        invoice.customer_id == credit.customer_id if credit.customer_id is not None else invoice.vendor_id == credit.vendor_id
    )
    if not same_party:
        raise OnAccountError("A credit can only pay an invoice of the same customer or vendor.")
    if credit.currency.upper() != invoice.currency.upper():
        raise OnAccountError(f"The credit is in {credit.currency}, the invoice in {invoice.currency}.")
    if invoice.invoice_status in REVIEW_BLOCKED_STATUSES:
        raise OnAccountError(f"The invoice is {invoice.invoice_status.value}; resolve its review before paying it.")

    left = available(db, credit)
    if amount > left:
        raise OnAccountError(f"Only {left} of this credit is still available.")
    owed = balance_service.remaining_balance(db, invoice)
    if amount > owed:
        raise OnAccountError(f"The invoice only owes {owed}.")

    payment = Payment(
        invoice_id=invoice.id, amount=amount, paid_date=date.today(), method="on_account_credit", status="completed",
    )
    db.add(payment)
    db.flush()
    db.add(CreditApplication(credit_id=credit.id, invoice_id=invoice.id, payment_id=payment.id, amount=amount, applied_by=applied_by))
    invoice.payment_status = PaymentStatus.paid if amount >= owed else PaymentStatus.partially_paid
    if commit:
        db.commit()
    else:
        db.flush()
    return payment


def record_refund(db: Session, credit: OnAccountCredit, amount: Decimal) -> OnAccountCredit:
    """Note that `amount` of this credit was sent back (the transfer itself
    happens outside the app). Reduces what is available; never below zero."""
    if amount <= 0:
        raise OnAccountError("The refund must be more than zero.")
    left = available(db, credit)
    if amount > left:
        raise OnAccountError(f"Only {left} of this credit is still available to refund.")
    credit.refunded_amount = Decimal(credit.refunded_amount or 0) + amount
    db.commit()
    return credit


def remove_applications_for_invoice(db: Session, invoice_id: int) -> None:
    """Deleting an invoice deletes its payments; the credit that paid it must
    become available again, so its applications go too. Does not commit."""
    db.query(CreditApplication).filter(CreditApplication.invoice_id == invoice_id).delete()
