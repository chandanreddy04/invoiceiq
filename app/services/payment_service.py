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
from datetime import date, datetime, timezone
from decimal import Decimal

import stripe
from sqlalchemy import func, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import STRIPE_SECRET_KEY, STRIPE_WEBHOOK_SECRET
from app.models.models import AuditLog, Invoice, InvoiceDirection, Payment, PaymentStatus, StripeDispute, StripePayment
from app.services import balance_service
from app.utils.time import utcnow_naive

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
    intent = _field(session, "payment_intent")
    db.add(StripePayment(
        session_id=session_id, invoice_id=invoice.id, payment_id=payment.id, amount=amount,
        payment_intent_id=intent if isinstance(intent, str) else None, reversed_amount=Decimal("0"),
    ))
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
    if isinstance(intent, str):
        record_fee(db, session_id, intent, currency)
    return "recorded"


def record_fee(db: Session, session_id: str, payment_intent: str, currency: str) -> Decimal | None:
    """Ask Stripe what it kept from a payment and remember it. Best effort and
    AFTER the payment is safely recorded: if Stripe cannot be asked, or has not
    settled the fee yet, the payment stands and the fee stays unknown.

    The fee comes from the charge's balance transaction, which is in the
    account's settlement currency; if that differs from the invoice's currency
    it is not recorded (it would not be an amount of this invoice).

    Built from Stripe's documented objects; NOT verified against real Stripe."""
    if not is_configured():
        return None
    try:
        intent = stripe.PaymentIntent.retrieve(
            payment_intent, expand=["latest_charge.balance_transaction"], api_key=STRIPE_SECRET_KEY,
        )
        balance = _field(_field(intent, "latest_charge") or {}, "balance_transaction")
        if balance is None or isinstance(balance, str) or (_field(balance, "currency") or "").lower() != currency.lower():
            return None
        fee = _amount_from_smallest_unit(int(_field(balance, "fee")), currency)
        row = db.query(StripePayment).filter(StripePayment.session_id == session_id).one()
        row.fee_amount = fee
        db.commit()
        return fee
    except Exception:
        db.rollback()
        logger.warning("Could not read Stripe's fee for session %s", session_id, exc_info=True)
        return None


def fees_by_payment(db: Session, invoice_id: int) -> dict[int, Decimal]:
    """payment id -> Stripe fee, for the payments of one invoice where it is known."""
    rows = db.query(StripePayment).filter(StripePayment.invoice_id == invoice_id, StripePayment.fee_amount.isnot(None))
    return {r.payment_id: r.fee_amount for r in rows}



# ------------------------------------------------- money taken back afterwards
# A card payment is not final the moment it is recorded: the customer may be
# refunded, or dispute the charge with their bank. The ledger must follow, or
# an invoice stays "paid" for money we no longer have. Reversals are recorded
# as NEGATIVE payments (method stripe_refund / stripe_dispute_lost), so every
# balance in the app - which sums payments - corrects itself with no special case.

def _stripe_payment_for(db: Session, payment_intent) -> StripePayment | None:
    if not isinstance(payment_intent, str) or not payment_intent:
        return None
    return db.query(StripePayment).filter(StripePayment.payment_intent_id == payment_intent).first()


def _resettle(db: Session, invoice: Invoice) -> None:
    """Set the payment status from the money that is actually there now."""
    owed = balance_service.remaining_balance(db, invoice)
    if owed <= 0:
        invoice.payment_status = PaymentStatus.paid
    elif balance_service.amount_paid(db, invoice.id) + balance_service.amount_credited(db, invoice.id) <= 0:
        invoice.payment_status = PaymentStatus.unpaid
    else:
        invoice.payment_status = PaymentStatus.partially_paid


def _reverse(db: Session, sp: StripePayment, amount: Decimal, method: str, audit_action: str, details: dict) -> bool:
    """Record `amount` taken back against a Stripe payment. Returns False (and
    records nothing) if another delivery of the same event got there first.
    The guard is a compare-and-set on the running total, so two simultaneous
    deliveries cannot both write a reversal."""
    previous = Decimal(sp.reversed_amount or 0)
    claimed = db.execute(
        update(StripePayment)
        .where(StripePayment.id == sp.id, func.coalesce(StripePayment.reversed_amount, 0) == previous)
        .values(reversed_amount=previous + amount)
    )
    if claimed.rowcount != 1:
        db.rollback()
        return False
    invoice = db.get(Invoice, sp.invoice_id)
    db.add(Payment(invoice_id=invoice.id, amount=-amount, paid_date=date.today(), method=method, status="completed"))
    db.flush()
    _resettle(db, invoice)
    _audit(db, invoice.id, audit_action, {**details, "amount": str(amount), "invoice_now_owes": str(balance_service.remaining_balance(db, invoice))})
    return True


def record_refund(db: Session, charge) -> str:
    """A signature-verified `charge.refunded`. The charge carries the CUMULATIVE
    amount refunded, so only the part not yet recorded is written - which also
    makes a re-delivered event harmless. Codes:
      recorded          a negative payment was written; the invoice owes again
      duplicate         nothing new to record
      unknown_payment   not a payment this app recorded (e.g. made outside it)"""
    sp = _stripe_payment_for(db, _field(charge, "payment_intent"))
    if sp is None:
        return "unknown_payment"
    currency = (_field(charge, "currency") or "").lower()
    refunded_total = _amount_from_smallest_unit(int(_field(charge, "amount_refunded") or 0), currency or "usd")
    already = Decimal(sp.reversed_amount or 0)
    delta = min(refunded_total - already, Decimal(sp.amount) - already)       # never more than was received
    if delta <= 0:
        return "duplicate"
    if not _reverse(db, sp, delta, "stripe_refund", "stripe_refund", {"charge_id": _field(charge, "id"), "refunded_total": str(refunded_total)}):
        return "duplicate"
    db.commit()
    return "recorded"


def _due_by(dispute) -> datetime | None:
    details = _field(dispute, "evidence_details") or {}
    due = _field(details, "due_by")
    return datetime.fromtimestamp(int(due), tz=timezone.utc).replace(tzinfo=None) if due else None


def record_dispute_opened(db: Session, dispute) -> str:
    """`charge.dispute.created`: remember it so the owner is told to respond
    before the deadline. The ledger does not change yet - the money is only
    gone if the dispute is lost. Codes: recorded | duplicate | unknown_payment"""
    sp = _stripe_payment_for(db, _field(dispute, "payment_intent"))
    if sp is None:
        return "unknown_payment"
    dispute_id = _field(dispute, "id")
    if not dispute_id or db.query(StripeDispute).filter(StripeDispute.dispute_id == dispute_id).first() is not None:
        return "duplicate"
    currency = (_field(dispute, "currency") or "").lower()
    amount = _amount_from_smallest_unit(int(_field(dispute, "amount") or 0), currency or "usd")
    db.add(StripeDispute(
        dispute_id=dispute_id, invoice_id=sp.invoice_id, amount=amount, currency=currency.upper() or "USD",
        reason=_field(dispute, "reason"), status=_field(dispute, "status") or "needs_response", evidence_due_by=_due_by(dispute),
    ))
    _audit(db, sp.invoice_id, "stripe_dispute_opened", {"dispute_id": dispute_id, "amount": str(amount), "reason": _field(dispute, "reason")})
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        return "duplicate"
    return "recorded"


_FINAL_DISPUTE = {"won", "lost", "warning_closed"}


def record_dispute_closed(db: Session, dispute) -> str:
    """`charge.dispute.closed`. Lost: the money is gone, so the payment is
    reversed (a negative payment, the invoice owes again). Won, or an early
    inquiry closed: nothing changes in the ledger. Codes:
      lost_recorded | won | duplicate | unknown_payment | still_open"""
    status = _field(dispute, "status")
    if status not in _FINAL_DISPUTE:
        return "still_open"
    sp = _stripe_payment_for(db, _field(dispute, "payment_intent"))
    if sp is None:
        return "unknown_payment"
    record = db.query(StripeDispute).filter(StripeDispute.dispute_id == _field(dispute, "id")).first()
    if record is None:                      # we missed the "created" event: record it now so the history is complete
        if record_dispute_opened(db, dispute) == "unknown_payment":
            return "unknown_payment"
        record = db.query(StripeDispute).filter(StripeDispute.dispute_id == _field(dispute, "id")).first()
    if record.status in _FINAL_DISPUTE and (record.status != "lost" or record.reversal_recorded):
        return "duplicate"

    record.status = status
    record.closed_at = utcnow_naive()
    if status != "lost":
        _audit(db, record.invoice_id, "stripe_dispute_closed", {"dispute_id": record.dispute_id, "outcome": status})
        db.commit()
        return "won"
    already = Decimal(sp.reversed_amount or 0)
    amount = min(Decimal(record.amount), Decimal(sp.amount) - already)
    if amount > 0 and not _reverse(db, sp, amount, "stripe_dispute_lost", "stripe_dispute_lost", {"dispute_id": record.dispute_id}):
        return "duplicate"
    record.reversal_recorded = True
    db.commit()
    return "lost_recorded"


def open_disputes(db: Session) -> list[dict]:
    """Disputes still awaiting an answer, soonest deadline first - what the
    owner's Dashboard warns about. Missing the evidence deadline loses the dispute by default."""
    rows = (
        db.query(StripeDispute, Invoice)
        .join(Invoice, Invoice.id == StripeDispute.invoice_id)
        .filter(StripeDispute.status.notin_(_FINAL_DISPUTE))
        .order_by(StripeDispute.evidence_due_by.is_(None), StripeDispute.evidence_due_by.asc())
        .all()
    )
    return [{"dispute": d, "invoice": inv} for d, inv in rows]
