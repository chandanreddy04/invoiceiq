"""
Tests for the config-gated Stripe integration. No real Stripe account
needed - the Checkout Session call is mocked, and webhook signature
verification is tested against Stripe's own SDK-generated signatures
(stripe.WebhookSignature.generate_signature_header), the same helper
Stripe's own test suite uses - so this proves real signature
verification works, not just that some function returns True.
"""

import json

import pytest
import stripe

from app.services import payment_service
from app.models.models import Invoice, InvoiceDirection, InvoiceStatus, PaymentStatus
from datetime import date, timedelta
from decimal import Decimal


def make_outgoing_invoice(**overrides):
    defaults = dict(
        organization_id=1, direction=InvoiceDirection.outgoing, invoice_number="PAY-TEST-1",
        customer_id=1, invoice_date=date.today(), due_date=date.today() + timedelta(days=30),
        subtotal=Decimal("100.00"), tax=Decimal("0"), discount=Decimal("0"), total=Decimal("100.00"),
        currency="USD", payment_status=PaymentStatus.unpaid, invoice_status=InvoiceStatus.validated,
    )
    defaults.update(overrides)
    return Invoice(**defaults)


def test_not_configured_by_default(monkeypatch):
    monkeypatch.setattr(payment_service, "STRIPE_SECRET_KEY", "")
    assert payment_service.is_configured() is False


def test_configured_when_key_set(monkeypatch):
    monkeypatch.setattr(payment_service, "STRIPE_SECRET_KEY", "sk_test_fake")
    assert payment_service.is_configured() is True


def test_create_checkout_session_raises_when_not_configured(monkeypatch):
    monkeypatch.setattr(payment_service, "STRIPE_SECRET_KEY", "")
    with pytest.raises(payment_service.PaymentServiceError):
        payment_service.create_checkout_session(make_outgoing_invoice(), "http://x/success", "http://x/cancel")


def test_create_checkout_session_uses_correct_amount_and_currency(monkeypatch):
    monkeypatch.setattr(payment_service, "STRIPE_SECRET_KEY", "sk_test_fake")
    captured = {}

    class FakeSession:
        url = "https://checkout.stripe.com/fake-session"

    def fake_create(**kwargs):
        captured.update(kwargs)
        return FakeSession()

    monkeypatch.setattr(stripe.checkout.Session, "create", staticmethod(fake_create))

    invoice = make_outgoing_invoice(total=Decimal("49.99"), currency="USD")
    url = payment_service.create_checkout_session(invoice, "http://x/success", "http://x/cancel")

    assert url == "https://checkout.stripe.com/fake-session"
    assert captured["line_items"][0]["price_data"]["unit_amount"] == 4999  # cents
    assert captured["line_items"][0]["price_data"]["currency"] == "usd"
    assert captured["metadata"]["invoice_id"] == str(invoice.id)


def test_create_checkout_session_handles_zero_decimal_currency(monkeypatch):
    """JPY has no cents - Stripe expects the raw integer amount, not x100."""
    monkeypatch.setattr(payment_service, "STRIPE_SECRET_KEY", "sk_test_fake")
    captured = {}

    class FakeSession:
        url = "https://checkout.stripe.com/fake-session"

    def fake_create(**kwargs):
        captured.update(kwargs)
        return FakeSession()

    monkeypatch.setattr(stripe.checkout.Session, "create", staticmethod(fake_create))

    invoice = make_outgoing_invoice(total=Decimal("500"), currency="JPY")
    payment_service.create_checkout_session(invoice, "http://x/success", "http://x/cancel")
    assert captured["line_items"][0]["price_data"]["unit_amount"] == 500


def test_create_checkout_session_wraps_stripe_errors(monkeypatch):
    monkeypatch.setattr(payment_service, "STRIPE_SECRET_KEY", "sk_test_fake")

    def failing_create(**kwargs):
        raise stripe.InvalidRequestError("Invalid API Key", param=None)

    monkeypatch.setattr(stripe.checkout.Session, "create", staticmethod(failing_create))

    with pytest.raises(payment_service.PaymentServiceError):
        payment_service.create_checkout_session(make_outgoing_invoice(), "http://x/success", "http://x/cancel")


def test_verify_webhook_accepts_genuinely_signed_payload(monkeypatch):
    monkeypatch.setattr(payment_service, "STRIPE_WEBHOOK_SECRET", "whsec_test_secret")
    payload = json.dumps({
        "id": "evt_test", "type": "checkout.session.completed",
        "data": {"object": {"id": "cs_test", "metadata": {"invoice_id": "42"}}},
    })
    sig_header = stripe.WebhookSignature.generate_signature_header(payload, "whsec_test_secret")

    event = payment_service.verify_and_parse_webhook(payload.encode(), sig_header)
    assert event["type"] == "checkout.session.completed"
    assert event["data"]["object"]["metadata"]["invoice_id"] == "42"


def test_verify_webhook_rejects_wrong_secret(monkeypatch):
    monkeypatch.setattr(payment_service, "STRIPE_WEBHOOK_SECRET", "whsec_real_secret")
    payload = json.dumps({"id": "evt_test", "type": "checkout.session.completed", "data": {"object": {}}})
    # Signed with a DIFFERENT secret than what's configured - simulates a spoofed request.
    sig_header = stripe.WebhookSignature.generate_signature_header(payload, "whsec_attacker_secret")

    with pytest.raises(payment_service.PaymentServiceError, match="verification failed"):
        payment_service.verify_and_parse_webhook(payload.encode(), sig_header)


def test_verify_webhook_raises_when_secret_not_configured(monkeypatch):
    monkeypatch.setattr(payment_service, "STRIPE_WEBHOOK_SECRET", "")
    with pytest.raises(payment_service.PaymentServiceError, match="not configured"):
        payment_service.verify_and_parse_webhook(b"{}", "some-sig")



# --- recording a paid Checkout session (record_checkout_payment) --------------

from app.models.models import AuditLog, CreditNote, Payment, StripePayment


@pytest.fixture
def outgoing(db_session, org, customer):
    inv = make_outgoing_invoice(organization_id=org.id, customer_id=customer.id)
    db_session.add(inv)
    db_session.commit()
    return inv


def session(invoice, **over):
    base = {
        "id": "cs_1", "payment_status": "paid", "amount_total": 10000, "currency": "usd",
        "metadata": {"invoice_id": str(invoice.id), "amount_due": "100.00"},
    }
    base.update(over)
    return base


def test_full_payment_records_a_payment_row_and_marks_paid(db_session, outgoing):
    assert payment_service.record_checkout_payment(db_session, session(outgoing)) == "recorded"
    db_session.refresh(outgoing)
    assert outgoing.payment_status == PaymentStatus.paid
    pay = db_session.query(Payment).one()
    assert (pay.amount, pay.method, pay.invoice_id) == (Decimal("100.00"), "stripe", outgoing.id)
    assert db_session.query(StripePayment).one().payment_id == pay.id


def test_a_payment_below_what_is_owed_is_partial(db_session, outgoing):
    payment_service.record_checkout_payment(db_session, session(outgoing, amount_total=4000))
    db_session.refresh(outgoing)
    assert outgoing.payment_status == PaymentStatus.partially_paid


def test_what_counts_as_owed_includes_earlier_payments_and_credits(db_session, outgoing):
    db_session.add(Payment(invoice_id=outgoing.id, amount=Decimal("60.00"), paid_date=date.today(), status="completed"))
    db_session.add(CreditNote(organization_id=outgoing.organization_id, invoice_id=outgoing.id, credit_note_number="CN-1",
                              reason="t", amount=Decimal("10.00"), currency="USD", created_by="t"))
    db_session.commit()
    payment_service.record_checkout_payment(db_session, session(outgoing, amount_total=3000))   # exactly the 30.00 left
    db_session.refresh(outgoing)
    assert outgoing.payment_status == PaymentStatus.paid


def test_an_unpaid_session_changes_nothing(db_session, outgoing):
    assert payment_service.record_checkout_payment(db_session, session(outgoing, payment_status="unpaid")) == "not_paid"
    db_session.refresh(outgoing)
    assert outgoing.payment_status == PaymentStatus.unpaid and db_session.query(Payment).count() == 0


def test_the_same_session_twice_is_recorded_once(db_session, outgoing):
    assert payment_service.record_checkout_payment(db_session, session(outgoing)) == "recorded"
    assert payment_service.record_checkout_payment(db_session, session(outgoing)) == "duplicate"
    assert db_session.query(Payment).count() == 1


def test_a_payment_in_another_currency_is_not_recorded_but_is_flagged(db_session, outgoing):
    assert payment_service.record_checkout_payment(db_session, session(outgoing, currency="eur")) == "currency_mismatch"
    assert db_session.query(Payment).count() == 0
    assert db_session.query(AuditLog).filter(AuditLog.action == "stripe_payment_not_recorded").count() == 1


def test_money_received_beyond_what_was_owed_is_recorded_and_flagged(db_session, outgoing):
    """A second checkout, or a credit note issued mid-checkout: the money is real, so it is
    recorded - and a person is told there is an excess to refund."""
    payment_service.record_checkout_payment(db_session, session(outgoing, id="cs_a"))
    assert payment_service.record_checkout_payment(db_session, session(outgoing, id="cs_b")) == "recorded"
    assert db_session.query(Payment).count() == 2
    flag = db_session.query(AuditLog).filter(AuditLog.action == "stripe_overpayment").one()
    assert '"excess": "100.00"' in flag.details_json


def test_an_unknown_or_malformed_invoice_reference_is_ignored(db_session, outgoing):
    assert payment_service.record_checkout_payment(db_session, session(outgoing, metadata={})) == "no_invoice"
    assert payment_service.record_checkout_payment(db_session, session(outgoing, metadata={"invoice_id": "abc"})) == "no_invoice"
    assert payment_service.record_checkout_payment(db_session, session(outgoing, metadata={"invoice_id": "999999"})) == "no_invoice"
    assert db_session.query(Payment).count() == 0


def test_a_vendor_bill_can_never_be_paid_by_a_checkout_session(db_session, org, vendor):
    bill = make_outgoing_invoice(organization_id=org.id, customer_id=None, vendor_id=vendor.id, direction=InvoiceDirection.incoming)
    db_session.add(bill)
    db_session.commit()
    assert payment_service.record_checkout_payment(db_session, session(bill)) == "no_invoice"


def test_zero_decimal_currencies_are_not_divided_by_100(db_session, org, customer):
    inv = make_outgoing_invoice(organization_id=org.id, customer_id=customer.id, currency="JPY", total=Decimal("5000"), subtotal=Decimal("5000"))
    db_session.add(inv)
    db_session.commit()
    payment_service.record_checkout_payment(db_session, session(inv, amount_total=5000, currency="jpy"))
    assert db_session.query(Payment).one().amount == Decimal("5000")


def test_checkout_amount_is_the_balance_still_owed(db_session, outgoing, monkeypatch):
    monkeypatch.setattr(payment_service, "STRIPE_SECRET_KEY", "sk_test_fake")
    db_session.add(Payment(invoice_id=outgoing.id, amount=Decimal("80.00"), paid_date=date.today(), status="completed"))
    db_session.commit()
    seen = {}

    class FakeSession:
        url = "https://checkout.stripe.com/x"
    monkeypatch.setattr(stripe.checkout.Session, "create", staticmethod(lambda **kw: seen.update(kw) or FakeSession()))

    payment_service.create_checkout_session(outgoing, "http://x/ok", "http://x/no")

    assert seen["line_items"][0]["price_data"]["unit_amount"] == 2000
    assert seen["metadata"]["amount_due"] == "20.00"


def test_no_checkout_when_nothing_is_owed(db_session, outgoing, monkeypatch):
    monkeypatch.setattr(payment_service, "STRIPE_SECRET_KEY", "sk_test_fake")
    db_session.add(Payment(invoice_id=outgoing.id, amount=Decimal("100.00"), paid_date=date.today(), status="completed"))
    db_session.commit()
    with pytest.raises(payment_service.PaymentServiceError):
        payment_service.create_checkout_session(outgoing, "http://x/ok", "http://x/no")
