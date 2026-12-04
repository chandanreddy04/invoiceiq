"""
Real online payment collection via Stripe Checkout - config-gated the
same way llm_client.py and email_service.py are: unset STRIPE_SECRET_KEY
means "not configured", and every caller already has a working
fallback for that ("mark paid" stays the only option, exactly as
before this file existed).

The actual card entry happens entirely on Stripe's own hosted Checkout
page, never in this app - this project has no business handling raw
card numbers (PCI scope), and Stripe Checkout is the standard way to
avoid ever needing to.
"""

import json
import logging
from datetime import date
from decimal import Decimal

import stripe
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import STRIPE_SECRET_KEY, STRIPE_WEBHOOK_SECRET
from app.models.models import AuditLog, Invoice, InvoiceDirection, Payment, PaymentStatus, StripePayment
from app.services import balance_service

logger = logging.getLogger(__name__)

# Stripe's own list of currencies with no fractional/smallest unit -
# the amount is passed as-is, not multiplied by 100 like USD cents.
# https://docs.stripe.com/currencies#zero-decimal
_ZERO_DECIMAL_CURRENCIES = {
    "bif", "clp", "djf", "gnf", "jpy", "kmf", "krw", "mga", "pyg",
    "rwf", "ugx", "vnd", "vuv", "xaf", "xof", "xpf",
}


class PaymentServiceError(Exception):
    """Raised on a Stripe API failure, or a webhook that fails
    signature verification (see verify_and_parse_webhook) - never
    silently swallowed, same discipline as EmailSendError."""


def is_configured() -> bool:
    return bool(STRIPE_SECRET_KEY)


def _amount_in_smallest_unit(amount: Decimal, currency: str) -> int:
    if currency.lower() in _ZERO_DECIMAL_CURRENCIES:
        return int(amount)
    return int((amount * 100).to_integral_value())


def _amount_from_smallest_unit(amount: int, currency: str) -> Decimal:
    if currency.lower() in _ZERO_DECIMAL_CURRENCIES:
        return Decimal(amount)
    return (Decimal(amount) / 100).quantize(Decimal("0.01"))


def create_checkout_session(invoice: Invoice, success_url: str, cancel_url: str) -> str:
    """Returns the Stripe-hosted Checkout URL to redirect the customer
    to. The amount charged is what is still OWED (billed minus recorded
    payments and credit notes) - charging the original total re-billed
    customers for money they had already paid. metadata.invoice_id is how
    the webhook handler below knows which invoice a completed session paid
    for - Stripe echoes it back unmodified on the event, it's never
    something the client can alter."""
    if not is_configured():
        raise PaymentServiceError("Stripe is not configured (STRIPE_SECRET_KEY unset).")
    amount_due = balance_service.balance_due(invoice)
    if amount_due <= 0:
        raise PaymentServiceError("Nothing is owed on this invoice.")

    try:
        session = stripe.checkout.Session.create(
            api_key=STRIPE_SECRET_KEY,
            mode="payment",
            line_items=[{
                "price_data": {
                    "currency": invoice.currency.lower(),
                    "product_data": {"name": f"Invoice #{invoice.invoice_number}"},
                    "unit_amount": _amount_in_smallest_unit(amount_due, invoice.currency),
                },
                "quantity": 1,
            }],
            metadata={"invoice_id": str(invoice.id), "amount_due": str(amount_due)},
            success_url=success_url,
            cancel_url=cancel_url,
        )
    except stripe.StripeError as e:
        logger.warning("Stripe Checkout Session creation failed for invoice %s: %s", invoice.id, e)
        raise PaymentServiceError(str(e)) from e

    return session.url


def verify_and_parse_webhook(payload: bytes, sig_header: str):
    """Confirms `payload` genuinely came from Stripe (HMAC signature
    check against STRIPE_WEBHOOK_SECRET) before the caller trusts
    anything in it - marking an invoice paid is exactly the kind of
    action that must never be spoofable by a POST from anyone else."""
    if not STRIPE_WEBHOOK_SECRET:
        raise PaymentServiceError("Stripe webhook secret is not configured (STRIPE_WEBHOOK_SECRET unset).")
    try:
        return stripe.Webhook.construct_event(payload, sig_header, STRIPE_WEBHOOK_SECRET)
    except (ValueError, stripe.SignatureVerificationError) as e:
        raise PaymentServiceError(f"Webhook verification failed: {e}") from e



# ------------------------------------------------------- recording a payment
def _field(obj, key: str):
    """Stripe's SDK objects support "in" and "[]" like a dict but NOT .get()."""
    return obj[key] if key in obj else None


def _audit(db: Session, invoice_id: int, action: str, details: dict) -> None:
    db.add(AuditLog(
        entity_type="invoice", entity_id=invoice_id, action=action, performed_by="stripe",
        details_json=json.dumps(details),
    ))


def record_checkout_payment(db: Session, session) -> str:
    """Turns a signature-verified Stripe Checkout session into a real
    Payment row, or explains why not. Returns a short code:

      recorded           a Payment was written and the invoice status updated
      duplicate          this session was already recorded (Stripe retried)
      not_paid           the session is not actually paid yet (e.g. a bank debit
                         still clearing) - a later event will carry the money
      no_invoice         no matching outgoing invoice for this session
      currency_mismatch  paid in a currency other than the invoice's - NOT recorded
                         (an amount in another currency is not an amount of this
                         invoice); flagged in the audit log for a person
      no_amount          no positive amount on the session

    The old behaviour flipped the invoice to paid on ANY completed session:
    an unpaid session, or a one-cent session, "paid" it in full, and no
    Payment row was ever written, so every balance calculation disagreed.
    Now the status follows the money actually received: paid only when the
    amount covers what was still owed, otherwise partially paid. Money
    received is always recorded - if it exceeds what was owed (a second
    checkout, a credit note issued mid-checkout) the excess is flagged in
    the audit log so a person can refund it."""
    if _field(session, "payment_status") != "paid":
        return "not_paid"

    session_id = _field(session, "id")
    metadata = _field(session, "metadata") or {}
    raw_invoice_id = _field(metadata, "invoice_id")
    try:
        invoice = db.get(Invoice, int(raw_invoice_id)) if raw_invoice_id else None
    except (TypeError, ValueError):
        invoice = None
    if invoice is None or invoice.direction != InvoiceDirection.outgoing or not session_id:
        return "no_invoice"

    if db.query(StripePayment).filter(StripePayment.session_id == session_id).first() is not None:
        return "duplicate"

    currency = (_field(session, "currency") or "").lower()
    if currency != invoice.currency.lower():
        _audit(db, invoice.id, "stripe_payment_not_recorded", {
            "session_id": session_id, "reason": "currency_mismatch",
            "paid_currency": currency, "invoice_currency": invoice.currency.lower(),
        })
        db.commit()
        return "currency_mismatch"

    amount_total = _field(session, "amount_total")
    amount = _amount_from_smallest_unit(int(amount_total), currency) if amount_total else Decimal("0")
    if amount <= 0:
        return "no_amount"

    owed = balance_service.remaining_balance(db, invoice)
    payment = Payment(
        invoice_id=invoice.id, amount=amount, paid_date=date.today(), method="stripe", status="completed",
    )
    db.add(payment)
    db.flush()
    db.add(StripePayment(session_id=session_id, invoice_id=invoice.id, payment_id=payment.id, amount=amount))
    invoice.payment_status = PaymentStatus.paid if amount >= owed else PaymentStatus.partially_paid

    details = {"session_id": session_id, "amount": str(amount), "owed_before": str(owed)}
    expected = _field(metadata, "amount_due")
    if amount > owed:
        details["excess"] = str(amount - owed)
        _audit(db, invoice.id, "stripe_overpayment", details)
    elif expected is not None and Decimal(expected) != amount:
        _audit(db, invoice.id, "stripe_amount_differs_from_request", {**details, "requested": expected})
    _audit(db, invoice.id, "stripe_payment", details)

    try:
        db.commit()
    except IntegrityError:        # a concurrent delivery of the same session won the race
        db.rollback()
        return "duplicate"
    logger.info("Invoice %s: recorded Stripe payment of %s (session %s)", invoice.id, amount, session_id)
    return "recorded"
