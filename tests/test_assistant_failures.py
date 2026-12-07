"""
The AI Assistant must say when it did not (or could not) answer the question
asked. The 2026-09-06 QA audit got a business-wide summary for "Show paid
outgoing invoices" and, on a retry, every invoice - both presented as answers.
Here a stand-in model drops the filters (exactly the failure seen), and the
deterministic safety nets plus honest labelling are what is tested.
"""

from datetime import date, timedelta
from decimal import Decimal

import pytest

from app.agents import financial_analysis_agent as fa
from app.models.models import (
    Customer, Invoice, InvoiceDirection, InvoiceStatus, Payment, PaymentStatus, Vendor,
)
from app.schemas.query_intent import QueryIntent
from app.services.llm_client import LLMUnavailableError


@pytest.fixture
def ledger(db_session, org):
    """Paid + unpaid, incoming + outgoing, with part-payments - enough to tell a right answer from a wrong one."""
    acme = Customer(organization_id=org.id, name="Acme Corporation", email="a@x.example")
    downtown = Vendor(organization_id=org.id, name="Downtown Catering", email="d@x.example")
    flour = Vendor(organization_id=org.id, name="Flour Mill", email="f@x.example")
    db_session.add_all([acme, downtown, flour])
    db_session.commit()

    def add(number, direction, party, total, status=PaymentStatus.unpaid, paid=None, due=None):
        inv = Invoice(
            organization_id=org.id, direction=direction, invoice_number=number,
            customer_id=party.id if direction == InvoiceDirection.outgoing else None,
            vendor_id=party.id if direction == InvoiceDirection.incoming else None,
            invoice_date=date.today() - timedelta(days=40), due_date=due or date.today() + timedelta(days=10),
            subtotal=Decimal(total), tax=Decimal("0"), discount=Decimal("0"), total=Decimal(total), currency="USD",
            payment_status=status, invoice_status=InvoiceStatus.validated,
        )
        db_session.add(inv)
        db_session.commit()
        if paid:
            db_session.add(Payment(invoice_id=inv.id, amount=Decimal(paid), paid_date=date.today(), status="completed"))
            db_session.commit()
        return inv

    add("OUT-PAID", InvoiceDirection.outgoing, acme, "340.00", status=PaymentStatus.paid, paid="340.00")
    add("OUT-OPEN", InvoiceDirection.outgoing, acme, "900.00")
    add("IN-PAID", InvoiceDirection.incoming, flour, "120.00", status=PaymentStatus.paid, paid="120.00")
    add("IN-DT-1", InvoiceDirection.incoming, downtown, "1100.00", status=PaymentStatus.partially_paid, paid="1050.00")
    add("IN-OVERDUE", InvoiceDirection.incoming, flour, "1500.00", due=date.today() - timedelta(days=15))


def model_says(monkeypatch, **fields):
    """The stand-in model: always returns this intent, whatever the question."""
    intent = QueryIntent(**fields)
    monkeypatch.setattr(fa, "parse_intent", lambda q: intent)
    monkeypatch.setattr(fa, "parse_intent_decomposed", lambda q: intent)


def numbers(result):
    return {line.split(" ")[1].lstrip("#") for line in result["answer"].splitlines() if line.startswith("- #")}


# ---------------------------------------------------- the audit's own failures
def test_paid_outgoing_when_the_model_returns_a_bare_summary(db_session, org, ledger, monkeypatch):
    model_says(monkeypatch, wants_summary=True)                       # audit: "generic financial summary"
    result = fa.answer_question(db_session, org.id, "Show paid outgoing invoices")
    assert numbers(result) == {"OUT-PAID"}
    assert result["status"] == "adjusted"
    assert any("paid" in n for n in result["notes"]) and any("outgoing" in n for n in result["notes"])


def test_paid_outgoing_when_the_model_drops_every_filter(db_session, org, ledger, monkeypatch):
    model_says(monkeypatch)                                           # audit: "all 20 invoices"
    result = fa.answer_question(db_session, org.id, "Show paid outgoing invoices")
    assert numbers(result) == {"OUT-PAID"} and result["status"] == "adjusted"


def test_a_ranking_question_the_model_read_as_a_summary_is_corrected_and_says_so(db_session, org, ledger, monkeypatch):
    model_says(monkeypatch, wants_summary=True)
    result = fa.answer_question(db_session, org.id, "Which vendor do I spend the most with?")
    assert "leads at" in result["answer"] and result["status"] == "adjusted"
    assert any("ranking" in n for n in result["notes"])


def test_a_question_about_one_party_is_answered_about_that_party(db_session, org, ledger, monkeypatch):
    """Audit: "How much does Downtown Catering still owe after payments?" got a business-wide summary."""
    model_says(monkeypatch, wants_summary=True)
    result = fa.answer_question(db_session, org.id, "How much does Downtown Catering still owe after payments?")
    assert numbers(result) == {"IN-DT-1"}
    assert "50.00 still owed" in result["answer"]                     # 1100 billed, 1050 paid
    assert any("Downtown Catering" in n for n in result["notes"])


# ------------------------------------------------------------- the safety nets
@pytest.mark.parametrize("question,expected", [
    ("Show unpaid invoices", "unpaid"), ("Show paid invoices", "paid"), ("show partially paid invoices", "partially_paid"),
])
def test_status_words_are_applied_when_the_model_missed_them(db_session, org, ledger, monkeypatch, question, expected):
    model_says(monkeypatch)
    result = fa.answer_question(db_session, org.id, question)
    assert result["intent"]["payment_status"] == expected


def test_unpaid_is_not_mistaken_for_paid(db_session, org, ledger, monkeypatch):
    model_says(monkeypatch)
    assert fa.answer_question(db_session, org.id, "Show unpaid invoices")["intent"]["payment_status"] == "unpaid"


def test_a_question_with_two_status_words_is_left_to_the_model(db_session, org, ledger, monkeypatch):
    model_says(monkeypatch, payment_status="unpaid")
    result = fa.answer_question(db_session, org.id, "Show unpaid or paid invoices")
    assert result["intent"]["payment_status"] == "unpaid"


def test_a_status_that_contradicts_an_explicit_word_is_corrected(db_session, org, ledger, monkeypatch):
    model_says(monkeypatch, payment_status="unpaid")
    result = fa.answer_question(db_session, org.id, "Show paid invoices")
    assert result["intent"]["payment_status"] == "paid" and result["status"] == "adjusted"


def test_overdue_and_amounts_are_applied(db_session, org, ledger, monkeypatch):
    model_says(monkeypatch)
    result = fa.answer_question(db_session, org.id, "Show overdue invoices over $1,000")
    assert result["intent"]["overdue_only"] is True and result["intent"]["min_total"] == 1000.0
    assert numbers(result) == {"IN-OVERDUE"}


def test_a_maximum_amount_is_applied(db_session, org, ledger, monkeypatch):
    model_says(monkeypatch)
    assert fa.answer_question(db_session, org.id, "List invoices under 500")["intent"]["max_total"] == 500.0


def test_a_correct_reading_is_left_exactly_as_it_was(db_session, org, ledger, monkeypatch):
    model_says(monkeypatch, direction="outgoing", payment_status="paid")
    result = fa.answer_question(db_session, org.id, "Show paid outgoing invoices")
    assert result["status"] == "ok" and result["notes"] == []
    assert numbers(result) == {"OUT-PAID"}


def test_a_party_named_by_the_model_is_not_overridden(db_session, org, ledger, monkeypatch):
    model_says(monkeypatch, party_name="Flour")
    result = fa.answer_question(db_session, org.id, "List Flour Mill invoices")
    assert result["intent"]["party_name"] == "Flour"


def test_what_is_still_owed_is_shown_for_part_paid_invoices_only(db_session, org, ledger, monkeypatch):
    model_says(monkeypatch)
    answer = fa.answer_question(db_session, org.id, "Show all invoices")["answer"]
    assert "50.00 still owed" in answer
    paid_line = next(l for l in answer.splitlines() if "OUT-PAID" in l)
    assert "still owed" not in paid_line


# --------------------------------------------------- being honest about failure
def test_an_unreachable_model_is_labelled_not_passed_off_as_an_answer(db_session, org, ledger, monkeypatch):
    def down(question):
        raise LLMUnavailableError("service down")
    monkeypatch.setattr(fa, "parse_intent", down)
    monkeypatch.setattr(fa, "parse_intent_decomposed", down)

    result = fa.answer_question(db_session, org.id, "Show paid outgoing invoices")

    assert result["status"] == "fallback"
    assert "NOT an answer to your question" in result["notes"][0]
    assert result["interpretation"] == []                  # nothing was "read", so nothing is claimed
    assert "You have 5 invoice(s) total" in result["answer"]


def test_an_unusable_model_reply_is_also_labelled(db_session, org, ledger, monkeypatch):
    import app.agents.financial_analysis_agent as agent_module
    monkeypatch.setattr(agent_module, "chat", lambda **k: "this is not json")
    result = fa.answer_question(db_session, org.id, "Show paid outgoing invoices")
    assert result["status"] == "fallback"


def test_a_question_with_nothing_to_filter_by_lists_nothing(db_session, org, ledger, monkeypatch):
    model_says(monkeypatch)
    result = fa.answer_question(db_session, org.id, "Tell me something interesting")
    assert result["status"] == "unclear" and result["result_count"] == 0
    assert "couldn't tell" in result["answer"] and "- #" not in result["answer"]


@pytest.mark.parametrize("question", ["Show all invoices", "list every invoice", "show me everything"])
def test_asking_for_everything_explicitly_lists_everything(db_session, org, ledger, monkeypatch, question):
    model_says(monkeypatch)
    result = fa.answer_question(db_session, org.id, question)
    assert result["status"] == "ok" and result["result_count"] == 5
    assert result["interpretation"] == ["No filters - every invoice"]


def test_the_reading_is_described_in_plain_english(db_session, org, ledger, monkeypatch):
    model_says(monkeypatch)
    result = fa.answer_question(db_session, org.id, "Show unpaid outgoing invoices over 500")
    assert result["interpretation"] == ["outgoing invoices", "status: unpaid", "at least 500"]


def test_the_orchestrator_reports_an_internal_error_instead_of_hiding_it(db_session, org, monkeypatch):
    from app.agents import orchestrator

    def boom(*a, **k):
        raise RuntimeError("bug")
    monkeypatch.setattr(fa, "answer_question", boom)

    result = orchestrator.route_query(db_session, org.id, "Show paid invoices")

    assert result["status"] == "error" and "could not answer" in result["answer"]
    assert result["notes"]


# ------------------------------------- "what does X still owe?" must include part-paid invoices
def test_a_model_that_reads_owe_as_unpaid_does_not_hide_part_paid_invoices(db_session, org, ledger, monkeypatch):
    """Found by testing with the real local model: it set payment_status="unpaid", which listed nothing
    for a customer whose only open invoice was part-paid (or silently left such invoices out)."""
    model_says(monkeypatch, payment_status="unpaid", party_name="Downtown Catering")

    result = fa.answer_question(db_session, org.id, "How much does Downtown Catering still owe after payments?")

    assert numbers(result) == {"IN-DT-1"}
    assert "50.00 still owed" in result["answer"]
    assert "Total still owed on Downtown Catering's invoices: 50.00 USD." in result["answer"]
    assert result["status"] == "adjusted" and any("part-paid" in n for n in result["notes"])
    assert "money still owed (includes part-paid)" in result["interpretation"]
    assert "status: unpaid" not in result["interpretation"]


def test_only_invoices_with_money_left_are_listed(db_session, org, ledger, monkeypatch):
    model_says(monkeypatch, party_name="Acme Corporation")
    result = fa.answer_question(db_session, org.id, "What does Acme Corporation owe us?")
    assert numbers(result) == {"OUT-OPEN"}                      # not the one already paid
    assert "Total still owed on Acme Corporation's invoices: 900.00 USD." in result["answer"]


def test_part_paid_and_unpaid_are_both_counted_and_totalled(db_session, org, ledger, monkeypatch):
    model_says(monkeypatch, payment_status="unpaid", party_name="Flour Mill")
    result = fa.answer_question(db_session, org.id, "How much is still owing to Flour Mill?")
    assert numbers(result) == {"IN-OVERDUE"}
    assert "1500.00 USD." in result["answer"]


def test_a_party_that_owes_nothing_is_told_plainly(db_session, org, ledger, monkeypatch):
    from app.models.models import Invoice, PaymentStatus
    db_session.query(Invoice).filter(Invoice.invoice_number == "OUT-OPEN").one().payment_status = PaymentStatus.paid
    db_session.commit()
    model_says(monkeypatch, payment_status="unpaid", party_name="Acme Corporation")
    result = fa.answer_question(db_session, org.id, "Does Acme Corporation still owe anything?")
    assert result["answer"] == "Nothing is still owed on Acme Corporation's invoices."


def test_a_question_that_says_unpaid_keeps_that_filter(db_session, org, ledger, monkeypatch):
    model_says(monkeypatch, payment_status="unpaid")
    result = fa.answer_question(db_session, org.id, "Show unpaid invoices we are owed")
    assert result["intent"]["payment_status"] == "unpaid" and "IN-DT-1" not in numbers(result)


def test_the_overall_what_do_i_owe_summary_is_unchanged(db_session, org, ledger, monkeypatch):
    model_says(monkeypatch, wants_summary=True)
    result = fa.answer_question(db_session, org.id, "What do I owe?")
    assert "Outstanding payable" in result["answer"] and result["status"] == "ok"


def test_a_list_of_what_is_owed_without_a_name_is_answered_not_called_unclear(db_session, org, ledger, monkeypatch):
    model_says(monkeypatch)
    result = fa.answer_question(db_session, org.id, "List invoices with money outstanding")
    assert numbers(result) == {"OUT-OPEN", "IN-DT-1", "IN-OVERDUE"}
    assert "Total still owed" not in result["answer"]           # money in and money out are not added together
