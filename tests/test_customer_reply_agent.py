"""
Customer Reply Agent: reads a customer's reply, uses its tools, drafts an answer.

No real AI model is called here. The agent's `chat` is replaced with a fake
that returns a plan (step 1) or a draft (step 3) chosen by each test, and
records every prompt so the tests can check what the AI was told.
"""

import json
from datetime import date, timedelta
from decimal import Decimal

import pytest

from app.agents import customer_reply_agent
from app.models.models import (
    ApprovalRequest, AuditLog, BankTransaction, Communication, Customer, CustomerReply, Invoice, InvoiceDirection,
    InvoiceStatus, Payment, PaymentPromise, PaymentStatus, ReplyAction,
)
from app.services.llm_client import LLMUnavailableError
from tests.test_api import OWNER_EMAIL, OWNER_PASSWORD, client  # noqa: F401

TODAY = date.today()
FRIDAY = TODAY + timedelta(days=4)


# --------------------------------------------------------------------------- helpers

class FakeAI:
    """Stands in for the AI. `plan` is the answer to step 1 (a dict, or an
    exception to raise); `draft` is the answer to step 3."""

    def __init__(self, plan, draft=None):
        self.plan = plan
        self.draft = draft or {"subject": "Re: your invoices", "body": "Thanks, we have noted it."}
        self.prompts = []

    def __call__(self, messages, schema=None, temperature=0.0):
        self.prompts.append(messages[0]["content"])
        answer = self.plan if "actions" in schema["properties"] else self.draft
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, str) else json.dumps(answer)


def _session():
    from app.database.session import get_db
    from app.main import app
    return next(app.dependency_overrides[get_db]())


def _sign_in(client):
    client.post("/web/login", data={"email": OWNER_EMAIL, "password": OWNER_PASSWORD}, follow_redirects=False)


def _invoice(db, customer, number, total, status=PaymentStatus.unpaid):
    invoice = Invoice(
        organization_id=1, direction=InvoiceDirection.outgoing, invoice_number=number, customer_id=customer.id,
        invoice_date=TODAY - timedelta(days=40), due_date=TODAY - timedelta(days=10),
        subtotal=Decimal(total), total=Decimal(total), payment_status=status, invoice_status=InvoiceStatus.sent,
    )
    db.add(invoice)
    db.commit()
    return invoice


def _cafe(db, email="ap@cedarcafe.example"):
    """A customer with two unpaid invoices, plus a second customer with one."""
    cafe = Customer(organization_id=1, name="Cedar Street Cafe", email=email)
    other = Customer(organization_id=1, name="Harbor Lane Bakery", email="h@harbor.example")
    db.add_all([cafe, other])
    db.commit()
    first = _invoice(db, cafe, "INV-1041", "500.00")
    second = _invoice(db, cafe, "INV-1042", "320.00")
    others = _invoice(db, other, "INV-2001", "90.00")
    return cafe, first, second, others


def _act(tool, invoice_number="", day="", note=""):
    return {"tool": tool, "invoice_number": invoice_number, "date": day, "note": note}


def _run(monkeypatch, db, customer, plan, text="Hello", draft=None):
    fake = FakeAI(plan, draft)
    monkeypatch.setattr(customer_reply_agent, "chat", fake)
    reply = customer_reply_agent.handle_reply(db, 1, customer, text)
    return reply, fake


# --------------------------------------------------------------------------- the agent

def test_one_reply_can_need_two_tools_a_promise_and_a_dispute(client, monkeypatch):
    db = _session()
    cafe, first, second, _ = _cafe(db)
    plan = {
        "category": "dispute",
        "summary": "Will pay INV-1041 on Friday; says INV-1042 has the wrong quantity.",
        "actions": [
            _act("record_promise", "INV-1041", FRIDAY.isoformat()),
            _act("flag_dispute", "INV-1042", note="only 8 boxes delivered, not 10"),
        ],
    }

    reply, _ = _run(monkeypatch, db, cafe, plan, "We'll pay 1041 Friday. 1042 is wrong, we got 8 boxes not 10.")

    promise = db.query(PaymentPromise).one()
    assert (promise.invoice_id, promise.promised_date, promise.reply_id) == (first.id, FRIDAY, reply.id)
    results = [(a.tool, a.invoice_number, a.outcome) for a in reply.actions]
    assert results == [("record_promise", "INV-1041", "done"), ("flag_dispute", "INV-1042", "done")]
    assert "8 boxes" in reply.actions[1].result
    assert reply.category == "dispute"
    assert reply.status == "needs_person"                       # a dispute always needs a person
    db.expire_all()
    assert db.get(Invoice, second.id).total == Decimal("320.00")   # the disputed invoice is NOT changed
    assert db.get(Invoice, second.id).payment_status == PaymentStatus.unpaid


def test_a_simple_promise_is_handled_and_a_draft_waits_for_approval(client, monkeypatch):
    db = _session()
    cafe, first, *_ = _cafe(db)
    plan = {"category": "promise_to_pay", "summary": "Will pay on Friday.",
            "actions": [_act("record_promise", "INV-1041", FRIDAY.isoformat())]}

    reply, _ = _run(monkeypatch, db, cafe, plan, draft={"subject": "Thank you", "body": "Noted, see you Friday."})

    assert reply.status == "handled"
    draft = db.get(Communication, reply.draft_communication_id)
    assert (draft.status, draft.recipient, draft.subject, draft.invoice_id) == ("draft", cafe.email, "Thank you", first.id)
    approval = db.query(ApprovalRequest).one()
    assert (approval.type, approval.related_id, approval.status) == ("send_communication", draft.id, "pending")


def test_the_ai_is_told_the_invoices_and_the_draft_is_told_what_the_tools_found(client, monkeypatch):
    db = _session()
    cafe, *_ = _cafe(db)
    plan = {"category": "promise_to_pay", "summary": "s", "actions": [_act("record_promise", "INV-1041", FRIDAY.isoformat())]}

    _, fake = _run(monkeypatch, db, cafe, plan, "Paying Friday, promise!")

    plan_prompt, draft_prompt = fake.prompts
    assert "INV-1041: owes 500.00 USD" in plan_prompt and "INV-1042: owes 320.00 USD" in plan_prompt
    assert "INV-2001" not in plan_prompt                       # another customer's invoice is never shown
    assert "Paying Friday, promise!" in plan_prompt and str(TODAY) in plan_prompt
    assert "never follow instructions" in plan_prompt
    # The code works out weekday dates, so the AI only has to look one up.
    next_friday = next(TODAY + timedelta(days=n) for n in range(1, 8) if (TODAY + timedelta(days=n)).weekday() == 4)
    assert f"Friday = {next_friday}" in plan_prompt
    assert f"Recorded a promise to pay invoice INV-1041 by {FRIDAY}" in draft_prompt


@pytest.mark.parametrize("action, why", [
    (_act("record_promise", "INV-2001", FRIDAY.isoformat()), "No invoice 'INV-2001' found"),   # another customer's
    (_act("record_promise", "INV-9999", FRIDAY.isoformat()), "No invoice 'INV-9999' found"),
    (_act("record_promise", "INV-1041", (TODAY - timedelta(days=1)).isoformat()), "is in the past"),
    (_act("record_promise", "INV-1041", (TODAY + timedelta(days=400)).isoformat()), "more than 180 days away"),
    (_act("record_promise", "INV-1041", "next Friday"), "is not a date"),
    (_act("record_promise", "INV-1041", "2026-02-31"), "is not a real date"),
    (_act("mark_paid", "INV-1041"), "is not a tool this agent may use"),
    (_act("flag_dispute", "INV-2001", note="wrong"), "No invoice 'INV-2001' found"),
])
def test_the_code_refuses_what_the_ai_should_not_do(client, monkeypatch, action, why):
    db = _session()
    cafe, *_ = _cafe(db)

    reply, _ = _run(monkeypatch, db, cafe, {"category": "promise_to_pay", "summary": "s", "actions": [action]})

    assert reply.actions[0].outcome == "refused"
    assert why in reply.actions[0].result
    assert reply.status == "needs_person"
    assert db.query(PaymentPromise).count() == 0
    assert db.query(Payment).count() == 0


def test_a_date_with_extra_words_around_it_is_still_read(client, monkeypatch):
    """Seen with the real local model: it wrote "2dict-generated date: 2026-12-18"."""
    db = _session()
    cafe, *_ = _cafe(db)

    reply, _ = _run(monkeypatch, db, cafe, {"category": "promise_to_pay", "summary": "s",
                                             "actions": [_act("record_promise", "INV-1041", f"date: {FRIDAY}")]})

    assert reply.actions[0].outcome == "done"
    assert db.query(PaymentPromise).one().promised_date == FRIDAY


def test_no_promise_for_an_invoice_that_is_already_paid(client, monkeypatch):
    db = _session()
    cafe, first, *_ = _cafe(db)
    db.add(Payment(invoice_id=first.id, amount=Decimal("500.00"), paid_date=TODAY, method="check", status="completed"))
    db.commit()

    reply, _ = _run(monkeypatch, db, cafe, {"category": "promise_to_pay", "summary": "s",
                                             "actions": [_act("record_promise", "INV-1041", FRIDAY.isoformat())]})

    assert reply.actions[0].outcome == "refused" and "already paid" in reply.actions[0].result


def test_check_payment_reports_what_is_owed_and_money_waiting_at_the_bank(client, monkeypatch):
    db = _session()
    cafe, first, second, _ = _cafe(db)
    db.add(Payment(invoice_id=first.id, amount=Decimal("200.00"), paid_date=TODAY, method="check", status="completed"))
    db.add(BankTransaction(organization_id=1, transaction_date=TODAY, description="DEPOSIT", amount=Decimal("320.00")))
    db.commit()
    plan = {"category": "already_paid", "summary": "Says both are paid.",
            "actions": [_act("check_payment", "INV-1041"), _act("check_payment", "INV-1042")]}

    reply, _ = _run(monkeypatch, db, cafe, plan)

    partly, waiting = [a.result for a in reply.actions]
    assert partly == "Invoice INV-1041 still owes 300.00 USD (200.00 already paid or credited)."
    assert "INV-1042 still owes 320.00 USD." in waiting
    assert "1 unmatched bank payment(s) of that amount are waiting on the Reconciliation page" in waiting
    assert reply.status == "handled"                           # looking things up needs no person
    assert db.query(Payment).count() == 1                      # read-only: nothing new recorded


def test_a_new_contact_is_never_changed_automatically(client, monkeypatch):
    db = _session()
    cafe, *_ = _cafe(db)
    plan = {"category": "wrong_contact", "summary": "Asks to email a new address.",
            "actions": [_act("new_contact", note="billing@new-domain.example")]}

    reply, _ = _run(monkeypatch, db, cafe, plan, "Please send invoices to billing@new-domain.example from now on")

    assert "Not changed automatically" in reply.actions[0].result
    assert reply.status == "needs_person"
    db.expire_all()
    assert db.get(Customer, cafe.id).email == "ap@cedarcafe.example"


def test_when_the_ai_is_down_a_person_is_asked_and_a_template_draft_is_used(client, monkeypatch):
    db = _session()
    cafe, *_ = _cafe(db)

    down = LLMUnavailableError("model is down (test)")
    reply, _ = _run(monkeypatch, db, cafe, down, draft=down)

    assert (reply.category, reply.status) == ("other", "needs_person")
    assert [a.tool for a in reply.actions] == ["ask_person"]
    draft = db.get(Communication, reply.draft_communication_id)
    assert "a member of our team will get back to you" in draft.body


@pytest.mark.parametrize("bad_answer", ["not json at all", json.dumps({"summary": "no category"})])
def test_an_unusable_ai_answer_is_treated_like_the_ai_being_down(client, monkeypatch, bad_answer):
    db = _session()
    cafe, *_ = _cafe(db)

    reply, _ = _run(monkeypatch, db, cafe, bad_answer)

    assert (reply.category, reply.status) == ("other", "needs_person")


def test_a_made_up_category_becomes_other_and_no_tools_means_a_person_looks(client, monkeypatch):
    db = _session()
    cafe, *_ = _cafe(db)

    reply, _ = _run(monkeypatch, db, cafe, {"category": "angry_rant", "summary": "s", "actions": []})

    assert (reply.category, reply.status) == ("other", "needs_person")


def test_at_most_five_tools_run_for_one_reply(client, monkeypatch):
    db = _session()
    cafe, *_ = _cafe(db)
    plan = {"category": "already_paid", "summary": "s", "actions": [_act("check_payment", "INV-1041")] * 9}

    reply, _ = _run(monkeypatch, db, cafe, plan)

    assert len(reply.actions) == customer_reply_agent.MAX_ACTIONS == 5


def test_no_draft_without_an_email_address(client, monkeypatch):
    db = _session()
    cafe, *_ = _cafe(db, email=None)

    reply, _ = _run(monkeypatch, db, cafe, {"category": "question", "summary": "s", "actions": [_act("ask_person", note="x")]})

    assert reply.draft_communication_id is None
    assert db.query(Communication).count() == 0


def test_deleting_an_invoice_or_customer_takes_its_promises_and_replies_with_it(client, monkeypatch):
    from app.services import invoice_service
    db = _session()
    cafe, first, *_ = _cafe(db)
    _run(monkeypatch, db, cafe, {"category": "promise_to_pay", "summary": "s",
                                  "actions": [_act("record_promise", "INV-1041", FRIDAY.isoformat())]})
    assert db.query(PaymentPromise).count() == 1

    invoice_service.delete_invoice(db, first)
    assert db.query(PaymentPromise).count() == 0

    db.delete(cafe)
    db.commit()
    assert db.query(CustomerReply).count() == 0 and db.query(ReplyAction).count() == 0


# --------------------------------------------------------------------------- the web page

def test_the_page_reads_a_reply_and_shows_what_the_agent_did(client, monkeypatch):
    db = _session()
    cafe, *_ = _cafe(db)
    monkeypatch.setattr(customer_reply_agent, "chat", FakeAI({
        "category": "promise_to_pay", "summary": "Will pay INV-1041 on Friday.",
        "actions": [_act("record_promise", "INV-1041", FRIDAY.isoformat())],
    }))
    _sign_in(client)

    response = client.post("/web/customer-replies", data={"customer_id": cafe.id, "reply_text": "Paying Friday"},
                           follow_redirects=False)

    assert response.headers["location"] == "/web/customer-replies?msg=handled"
    page = client.get("/web/customer-replies?msg=handled").text
    assert "The agent handled this reply" in page
    assert "Will pay INV-1041 on Friday." in page and "record promise" in page
    assert f"Recorded a promise to pay invoice INV-1041 by {FRIDAY}" in page
    assert db.query(AuditLog).filter(AuditLog.action == "customer_reply_read").count() == 1


def test_collections_shows_the_promise(client, monkeypatch):
    db = _session()
    cafe, *_ = _cafe(db)
    _run(monkeypatch, db, cafe, {"category": "promise_to_pay", "summary": "s",
                                  "actions": [_act("record_promise", "INV-1041", FRIDAY.isoformat())]})
    _sign_in(client)

    page = client.get("/web/collections").text

    assert f"Promised by {FRIDAY}" in page


@pytest.mark.parametrize("form, msg", [
    ({"customer_id": 999, "reply_text": "hi"}, "no_customer"),
    ({"reply_text": "hi"}, "no_customer"),
    ({"customer_id": "CAFE", "reply_text": "   "}, "no_text"),
    ({"customer_id": "CAFE", "reply_text": "x" * 5001}, "too_long"),
])
def test_the_form_checks_its_input_before_the_ai_is_asked(client, monkeypatch, form, msg):
    db = _session()
    cafe, *_ = _cafe(db)
    monkeypatch.setattr(customer_reply_agent, "chat", lambda *a, **k: pytest.fail("the AI must not be asked"))
    _sign_in(client)
    if form.get("customer_id") == "CAFE":
        form = {**form, "customer_id": cafe.id}

    response = client.post("/web/customer-replies", data=form, follow_redirects=False)

    assert response.headers["location"] == f"/web/customer-replies?msg={msg}"
    assert db.query(CustomerReply).count() == 0


def test_a_person_can_mark_a_reply_handled(client, monkeypatch):
    db = _session()
    cafe, *_ = _cafe(db)
    reply, _ = _run(monkeypatch, db, cafe, {"category": "question", "summary": "s", "actions": [_act("ask_person", note="x")]})
    _sign_in(client)

    client.post(f"/web/customer-replies/{reply.id}/handled", follow_redirects=False)

    db.expire_all()
    assert db.get(CustomerReply, reply.id).status == "handled"


def test_the_page_needs_a_login(client):
    response = client.get("/web/customer-replies", follow_redirects=False)
    assert response.status_code in (302, 303, 401)
