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


# --- Refunds and disputes: the ledger follows money taken back ------------------------

from app.models.models import StripeDispute


def paid_session(invoice, intent="pi_1", session_id="cs_1", amount_total=10000):
    return {
        "id": session_id, "payment_status": "paid", "amount_total": amount_total, "currency": "usd",
        "payment_intent": intent, "metadata": {"invoice_id": str(invoice.id), "amount_due": "100.00"},
    }


def charge(intent="pi_1", refunded=10000, currency="usd"):
    return {"id": "ch_1", "payment_intent": intent, "amount_refunded": refunded, "currency": currency}


def dispute(intent="pi_1", status="needs_response", amount=10000, dispute_id="dp_1", due_by=1_800_000_000):
    return {
        "id": dispute_id, "payment_intent": intent, "amount": amount, "currency": "usd", "status": status,
        "reason": "fraudulent", "evidence_details": {"due_by": due_by},
    }


@pytest.fixture
def paid_invoice(db_session, outgoing):
    payment_service.record_checkout_payment(db_session, paid_session(outgoing))
    db_session.refresh(outgoing)
    assert outgoing.payment_status == PaymentStatus.paid
    return outgoing


def test_the_payment_intent_is_remembered_so_later_events_can_find_the_payment(db_session, paid_invoice):
    assert db_session.query(StripePayment).one().payment_intent_id == "pi_1"


class TestRefund:
    def test_a_full_refund_makes_the_invoice_owe_again(self, db_session, paid_invoice):
        assert payment_service.record_refund(db_session, charge(refunded=10000)) == "recorded"
        db_session.refresh(paid_invoice)
        assert paid_invoice.payment_status == PaymentStatus.unpaid
        from app.services import balance_service
        assert balance_service.remaining_balance(db_session, paid_invoice) == Decimal("100.00")
        reversal = db_session.query(Payment).filter(Payment.method == "stripe_refund").one()
        assert reversal.amount == Decimal("-100.00")

    def test_a_partial_refund_leaves_it_partially_paid(self, db_session, paid_invoice):
        payment_service.record_refund(db_session, charge(refunded=3000))
        db_session.refresh(paid_invoice)
        assert paid_invoice.payment_status == PaymentStatus.partially_paid
        from app.services import balance_service
        assert balance_service.remaining_balance(db_session, paid_invoice) == Decimal("30.00")

    def test_a_redelivered_event_records_nothing_more(self, db_session, paid_invoice):
        payment_service.record_refund(db_session, charge(refunded=3000))
        assert payment_service.record_refund(db_session, charge(refunded=3000)) == "duplicate"
        assert db_session.query(Payment).filter(Payment.method == "stripe_refund").count() == 1

    def test_a_second_partial_refund_records_only_the_new_part(self, db_session, paid_invoice):
        """Stripe reports the CUMULATIVE amount refunded on the charge."""
        payment_service.record_refund(db_session, charge(refunded=3000))
        payment_service.record_refund(db_session, charge(refunded=5000))
        amounts = sorted(p.amount for p in db_session.query(Payment).filter(Payment.method == "stripe_refund"))
        assert amounts == [Decimal("-30.00"), Decimal("-20.00")] or amounts == [Decimal("-20.00"), Decimal("-30.00")]
        assert db_session.query(StripePayment).one().reversed_amount == Decimal("50.00")

    def test_a_refund_can_never_exceed_what_was_received(self, db_session, paid_invoice):
        payment_service.record_refund(db_session, charge(refunded=99999))
        assert db_session.query(StripePayment).one().reversed_amount == Decimal("100.00")

    def test_a_refund_of_a_payment_made_outside_the_app_is_ignored(self, db_session, paid_invoice):
        assert payment_service.record_refund(db_session, charge(intent="pi_unknown")) == "unknown_payment"
        assert db_session.query(Payment).filter(Payment.method == "stripe_refund").count() == 0

    def test_a_refund_is_audit_logged_with_what_the_invoice_now_owes(self, db_session, paid_invoice):
        payment_service.record_refund(db_session, charge(refunded=4000))
        row = db_session.query(AuditLog).filter(AuditLog.action == "stripe_refund").one()
        assert '"amount": "40.00"' in row.details_json and '"invoice_now_owes": "40.00"' in row.details_json

    def test_credit_notes_still_count_after_a_refund(self, db_session, paid_invoice):
        """Paid 100, then 20 credited and 100 refunded: it owes 80 - not 100, not 0."""
        db_session.add(CreditNote(organization_id=paid_invoice.organization_id, invoice_id=paid_invoice.id, credit_note_number="CN-1",
                                  reason="t", amount=Decimal("20.00"), currency="USD", created_by="t"))
        db_session.commit()
        payment_service.record_refund(db_session, charge(refunded=10000))
        db_session.refresh(paid_invoice)
        from app.services import balance_service
        assert balance_service.remaining_balance(db_session, paid_invoice) == Decimal("80.00")
        assert paid_invoice.payment_status == PaymentStatus.partially_paid           # a 20 credit is still applied


class TestDispute:
    def test_an_opened_dispute_is_remembered_but_the_ledger_does_not_move(self, db_session, paid_invoice):
        assert payment_service.record_dispute_opened(db_session, dispute()) == "recorded"
        db_session.refresh(paid_invoice)
        assert paid_invoice.payment_status == PaymentStatus.paid
        d = db_session.query(StripeDispute).one()
        assert (d.amount, d.status, d.reason) == (Decimal("100.00"), "needs_response", "fraudulent")
        assert d.evidence_due_by is not None
        assert db_session.query(AuditLog).filter(AuditLog.action == "stripe_dispute_opened").count() == 1

    def test_the_same_dispute_twice_is_recorded_once(self, db_session, paid_invoice):
        payment_service.record_dispute_opened(db_session, dispute())
        assert payment_service.record_dispute_opened(db_session, dispute()) == "duplicate"
        assert db_session.query(StripeDispute).count() == 1

    def test_open_disputes_are_listed_soonest_deadline_first(self, db_session, paid_invoice):
        payment_service.record_dispute_opened(db_session, dispute(dispute_id="dp_late", due_by=1_900_000_000))
        payment_service.record_dispute_opened(db_session, dispute(dispute_id="dp_soon", due_by=1_800_000_000))
        assert [r["dispute"].dispute_id for r in payment_service.open_disputes(db_session)] == ["dp_soon", "dp_late"]

    def test_a_lost_dispute_reverses_the_payment(self, db_session, paid_invoice):
        payment_service.record_dispute_opened(db_session, dispute())
        assert payment_service.record_dispute_closed(db_session, dispute(status="lost")) == "lost_recorded"
        db_session.refresh(paid_invoice)
        assert paid_invoice.payment_status == PaymentStatus.unpaid
        assert db_session.query(Payment).filter(Payment.method == "stripe_dispute_lost").one().amount == Decimal("-100.00")
        assert payment_service.open_disputes(db_session) == []

    def test_a_won_dispute_changes_nothing_in_the_ledger(self, db_session, paid_invoice):
        payment_service.record_dispute_opened(db_session, dispute())
        assert payment_service.record_dispute_closed(db_session, dispute(status="won")) == "won"
        db_session.refresh(paid_invoice)
        assert paid_invoice.payment_status == PaymentStatus.paid and db_session.query(Payment).count() == 1
        assert payment_service.open_disputes(db_session) == []

    def test_a_lost_dispute_is_reversed_only_once(self, db_session, paid_invoice):
        payment_service.record_dispute_opened(db_session, dispute())
        payment_service.record_dispute_closed(db_session, dispute(status="lost"))
        assert payment_service.record_dispute_closed(db_session, dispute(status="lost")) == "duplicate"
        assert db_session.query(Payment).filter(Payment.method == "stripe_dispute_lost").count() == 1

    def test_a_dispute_that_closed_without_us_seeing_it_open_is_still_recorded(self, db_session, paid_invoice):
        assert payment_service.record_dispute_closed(db_session, dispute(status="lost")) == "lost_recorded"
        assert db_session.query(StripeDispute).one().reversal_recorded is True

    def test_a_dispute_still_in_progress_is_not_closed(self, db_session, paid_invoice):
        assert payment_service.record_dispute_closed(db_session, dispute(status="under_review")) == "still_open"

    def test_a_refund_then_a_lost_dispute_cannot_take_back_more_than_was_received(self, db_session, paid_invoice):
        payment_service.record_refund(db_session, charge(refunded=6000))
        payment_service.record_dispute_opened(db_session, dispute(amount=10000))
        payment_service.record_dispute_closed(db_session, dispute(status="lost", amount=10000))
        assert db_session.query(StripePayment).one().reversed_amount == Decimal("100.00")        # 60 refunded + only the remaining 40

    def test_a_dispute_on_an_unknown_payment_is_ignored(self, db_session, paid_invoice):
        assert payment_service.record_dispute_opened(db_session, dispute(intent="pi_other")) == "unknown_payment"
        assert db_session.query(StripeDispute).count() == 0


def test_deleting_an_invoice_removes_its_stripe_records_too(db_session, paid_invoice):
    from app.services import invoice_service
    payment_service.record_dispute_opened(db_session, dispute())
    invoice_service.delete_invoice(db_session, paid_invoice)
    assert db_session.query(StripePayment).count() == 0 and db_session.query(StripeDispute).count() == 0


# --- Stripe's fee (built from Stripe's documented objects; not verified against real Stripe) ----

def intent_with(fee=320, currency="usd"):
    return {"latest_charge": {"balance_transaction": {"fee": fee, "currency": currency}}}


@pytest.fixture
def stripe_fee_api(monkeypatch):
    monkeypatch.setattr(payment_service, "STRIPE_SECRET_KEY", "sk_test_fake")
    calls = []
    answer = {"value": intent_with()}

    def retrieve(pi, **kwargs):
        calls.append((pi, kwargs.get("expand")))
        if isinstance(answer["value"], Exception):
            raise answer["value"]
        return answer["value"]
    monkeypatch.setattr(stripe.PaymentIntent, "retrieve", staticmethod(retrieve))
    return answer, calls


def test_the_fee_is_recorded_with_the_payment(db_session, outgoing, stripe_fee_api):
    answer, calls = stripe_fee_api
    payment_service.record_checkout_payment(db_session, paid_session(outgoing))
    assert db_session.query(StripePayment).one().fee_amount == Decimal("3.20")
    assert calls == [("pi_1", ["latest_charge.balance_transaction"])]
    pay = db_session.query(Payment).one()
    assert pay.amount == Decimal("100.00")                                   # the customer paid the full amount
    assert payment_service.fees_by_payment(db_session, outgoing.id) == {pay.id: Decimal("3.20")}


@pytest.mark.parametrize("response", [
    RuntimeError("stripe is down"), intent_with(currency="eur"), {"latest_charge": None},
    {"latest_charge": {"balance_transaction": "txn_not_expanded"}},
])
def test_a_fee_that_cannot_be_read_never_costs_the_payment(db_session, outgoing, stripe_fee_api, response):
    answer, _ = stripe_fee_api
    answer["value"] = response
    assert payment_service.record_checkout_payment(db_session, paid_session(outgoing)) == "recorded"
    assert db_session.query(StripePayment).one().fee_amount is None
    db_session.refresh(outgoing)
    assert outgoing.payment_status == PaymentStatus.paid


def test_no_fee_lookup_without_a_stripe_key(db_session, outgoing, monkeypatch):
    monkeypatch.setattr(payment_service, "STRIPE_SECRET_KEY", "")
    monkeypatch.setattr(stripe.PaymentIntent, "retrieve", staticmethod(lambda *a, **k: pytest.fail("must not call Stripe")))
    payment_service.record_checkout_payment(db_session, paid_session(outgoing))
    assert db_session.query(StripePayment).one().fee_amount is None
