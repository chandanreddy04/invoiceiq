"""
The demo data loader can be pointed at a LIVE database, so what matters most is
what it must not do: touch real records, leave anything behind, or change
anything without a backup and a yes.

Every test uses a throwaway database with real-looking records in it first. It
enforces foreign keys, as the live PostgreSQL does (SQLite doesn't by default);
in CI the core tests also run on a real PostgreSQL (POSTGRES_TEST_URL).
"""

import os
import sys
from datetime import date, timedelta
from decimal import Decimal

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import close_all_sessions, sessionmaker

from app.agents import cash_application_agent, fraud_risk_agent, orchestrator, reconciliation_agent
from app.database.session import Base
from app.models.models import (
    ApprovalRequest, AuditLog, BankTransaction, Communication, CreditNote, Customer, FraudFlag, Invoice,
    InvoiceDirection, InvoiceItem, OnAccountCredit, Payment, PaymentStatus, RecurringInvoice, ResolverCase,
    StoredDocument, SuggestedAllocation, Vendor,
)
from app.services import bank_import_service, invoice_service, llm_client, on_account_service
from scripts import backup_database, load_demo_data
from tests.test_backup_service import populate, rows

ENGINES = ["sqlite", pytest.param("postgres", marks=[
    pytest.mark.postgres, pytest.mark.skipif(not os.getenv("POSTGRES_TEST_URL"), reason="POSTGRES_TEST_URL is not set"),
])]
LOGS = {"audit_logs", "agent_logs"}      # histories: they grow, and are kept on purpose


def _session(url):
    engine = create_engine(url)
    if engine.dialect.name == "sqlite":
        event.listen(engine, "connect", lambda conn, _: conn.execute("PRAGMA foreign_keys=ON"))
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    populate(db)
    scan(db)                             # settle the real records first, as opening the page would
    return db


def scan(db):
    """What opening the Reconciliation page runs."""
    orchestrator.run_reconciliation_scan(db, 1)
    orchestrator.run_cash_application_scan(db, 1)
    orchestrator.run_resolver_scan(db, 1)


@pytest.fixture(autouse=True)
def no_ai(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("the demo loader must not call an AI")
    for name in ("_chat_ollama", "_chat_groq", "_chat_vision_ollama", "_chat_vision_groq"):
        monkeypatch.setattr(llm_client, name, forbidden)


@pytest.fixture
def sqlite_url(tmp_path):
    return f"sqlite:///{(tmp_path / 'throwaway.db').as_posix()}"


@pytest.fixture(params=ENGINES)
def db(request, sqlite_url):
    session = _session(sqlite_url if request.param == "sqlite" else os.environ["POSTGRES_TEST_URL"])
    yield session
    engine = session.get_bind()
    close_all_sessions()
    Base.metadata.drop_all(engine)
    engine.dispose()


def snapshot(db):
    db.rollback()
    return {t.name: rows(db.get_bind(), t) for t in Base.metadata.sorted_tables if t.name not in LOGS}


def invoice(db, number):
    return db.query(Invoice).filter_by(invoice_number=number).one()


def bank_line(db, text):
    return db.query(BankTransaction).filter(BankTransaction.description.like(f"%{text}%")).one()


def real_invoice(db, number, total, customer=None):
    """A real customer's open invoice."""
    customer = customer or db.query(Customer).filter_by(name="Acme Corporation").one()
    inv = Invoice(
        organization_id=1, direction=InvoiceDirection.outgoing, invoice_number=number, customer_id=customer.id,
        invoice_date=date.today() - timedelta(days=20), due_date=date.today(), subtotal=Decimal(total), total=Decimal(total),
    )
    db.add(inv)
    db.commit()
    return inv


# --------------------------------------------------------------------------- load

def test_loading_fills_every_kind_of_record(db):
    load_demo_data.load(db)

    demo = db.query(Invoice).filter(Invoice.invoice_number.like("DEMO-%"))
    assert demo.filter(Invoice.direction == InvoiceDirection.outgoing).count() == len(load_demo_data.OUTGOING)
    assert demo.filter(Invoice.direction == InvoiceDirection.incoming).count() == len(load_demo_data.INCOMING)
    for name in load_demo_data.CUSTOMERS:
        assert db.query(Customer).filter_by(name=name).count() == 1
    for name in load_demo_data.VENDORS:
        assert db.query(Vendor).filter_by(name=name).count() == 1
    assert db.query(RecurringInvoice).count() == 2
    assert {c.status for c in db.query(Communication)} == {"sent", "draft"}
    assert db.query(CreditNote).filter_by(invoice_id=invoice(db, "DEMO-8173").id).one().amount == Decimal("80.00")
    assert invoice(db, "DEMO-5921").payment_status == PaymentStatus.paid
    assert invoice(db, "DEMO-6452").payment_status == PaymentStatus.partially_paid


def test_every_invoice_line_has_its_category_and_every_invoice_a_risk_score(db):
    load_demo_data.load(db)

    for inv in db.query(Invoice).filter(Invoice.invoice_number.like("DEMO-%")):
        assert inv.risk_score is not None, inv.invoice_number
        assert all(item.category for item in inv.items), inv.invoice_number


def test_the_risky_vendor_is_held_for_review(db):
    load_demo_data.load(db)

    risky = invoice(db, "DEMO-AX-001")
    assert risky.invoice_status.value == "pending_review"
    assert db.query(ApprovalRequest).filter_by(type="high_risk_invoice", related_id=risky.id).one().status == "pending"


def test_each_bank_line_shows_the_result_it_is_there_to_show(db):
    load_demo_data.load(db)

    for text, number in (("DEMO-7314", "DEMO-7314"), ("DEMO-2086", "DEMO-2086"), ("DEMO-GG-4471", "DEMO-GG-4471")):
        line = bank_line(db, text)
        assert (line.status, line.matched_invoice_id) == ("matched", invoice(db, number).id)
    split = bank_line(db, "DEMO-5108 DEMO-7625")
    assert {a.invoice.invoice_number for a in split.allocations} == {"DEMO-5108", "DEMO-7625"}
    assert bank_line(db, "WIRE TRANSFER 55821").match_confidence == "ambiguous"
    for text in ("DEMO-6893", "DEMO-3562", "FOXGLOVE", "POS SETTLEMENT"):
        line = bank_line(db, text)
        assert line.status == "unmatched"
        assert db.query(ResolverCase).filter_by(bank_transaction_id=line.id).count() == 1


def test_loading_twice_is_refused_and_changes_nothing(db):
    load_demo_data.load(db)
    before = snapshot(db)

    with pytest.raises(SystemExit):
        load_demo_data.load(db)

    assert snapshot(db) == before


def test_the_apps_own_steps_are_put_back_even_when_loading_fails(db, monkeypatch):
    monkeypatch.setattr(load_demo_data, "_parties", lambda *a: 1 / 0)
    pipeline, explain = orchestrator.run_invoice_pipeline, fraud_risk_agent.explain_risk_with_llm

    with pytest.raises(ZeroDivisionError):
        load_demo_data.load(db)

    assert orchestrator.run_invoice_pipeline is pipeline and fraud_risk_agent.explain_risk_with_llm is explain


# --------------------------------------------------------------------------- remove

def test_remove_leaves_the_database_exactly_as_it_was(db):
    before = snapshot(db)

    load_demo_data.load(db)
    assert snapshot(db) != before
    load_demo_data.remove(db)

    assert snapshot(db) == before


def test_remove_with_no_demo_data_changes_nothing(db):
    before = snapshot(db)
    assert set(load_demo_data.remove(db).values()) == {0}
    assert snapshot(db) == before


def test_it_can_be_loaded_again_after_a_remove(db):
    load_demo_data.load(db)
    load_demo_data.remove(db)
    load_demo_data.load(db)
    assert load_demo_data.demo_invoice_count(db) == len(load_demo_data.OUTGOING) + len(load_demo_data.INCOMING)


def test_a_real_customer_with_a_sample_name_is_reused_and_kept(db):
    real = Customer(organization_id=1, name="Riverside Cafe", email="owner@riverside.real")
    db.add(real)
    db.commit()
    real_id = real.id
    before = snapshot(db)

    load_demo_data.load(db)
    assert invoice(db, "DEMO-7314").customer_id == real_id
    load_demo_data.remove(db)

    assert snapshot(db) == before


def test_remove_also_takes_out_what_was_done_to_demo_records_afterwards(db):
    before = snapshot(db)
    load_demo_data.load(db)
    reconciliation_agent.confirm_match(db, invoice(db, "DEMO-1967"), bank_line(db, "WIRE TRANSFER 55821"))
    assert cash_application_agent.apply_allocation(db, bank_line(db, "DEMO-5108 DEMO-7625"))
    db.commit()
    scan(db)

    load_demo_data.remove(db)

    assert snapshot(db) == before


def test_the_audit_log_is_kept(db):
    load_demo_data.load(db)
    logged = db.query(AuditLog).count()

    load_demo_data.remove(db)

    assert db.query(AuditLog).count() >= logged > 0


# --------------------------------------------------------------------------- real money and demo money must not mix

def test_a_demo_bank_line_never_pays_a_real_invoice(db):
    """Same amount as a demo bank line nothing explains: it would match by itself."""
    real = real_invoice(db, "REAL-1", "93.15")

    load_demo_data.load(db)

    db.refresh(real)
    assert real.payment_status == PaymentStatus.unpaid
    assert db.query(Payment).filter_by(invoice_id=real.id).count() == 0


def test_remove_undoes_a_demo_bank_line_that_later_paid_a_real_invoice(db):
    load_demo_data.load(db)
    real = real_invoice(db, "REAL-1", "93.15")       # entered after the load
    scan(db)                                         # someone opens the Reconciliation page
    db.refresh(real)
    assert real.payment_status == PaymentStatus.paid # the app cannot tell the line is a sample

    load_demo_data.remove(db)

    db.refresh(real)
    assert real.payment_status == PaymentStatus.unpaid
    assert db.query(Payment).filter_by(invoice_id=real.id).count() == 0


def test_remove_keeps_a_real_part_payment_when_it_undoes_a_demo_one(db):
    load_demo_data.load(db)
    real = real_invoice(db, "REAL-1", "193.15")
    db.add(Payment(invoice_id=real.id, amount=Decimal("100.00"), paid_date=date.today()))
    real.payment_status = PaymentStatus.partially_paid
    db.commit()
    scan(db)
    db.refresh(real)
    assert real.payment_status == PaymentStatus.paid

    load_demo_data.remove(db)

    db.refresh(real)
    assert real.payment_status == PaymentStatus.partially_paid
    assert [p.amount for p in db.query(Payment).filter_by(invoice_id=real.id)] == [Decimal("100.00")]


def test_remove_undoes_demo_credit_spent_on_a_real_invoice(db):
    customer = Customer(organization_id=1, name="Riverside Cafe", email="owner@riverside.real")
    db.add(customer)
    db.commit()
    real = real_invoice(db, "REAL-1", "50.00", customer)
    load_demo_data.load(db)
    credit = db.query(OnAccountCredit).filter(OnAccountCredit.note.like("%[demo]")).one()
    on_account_service.apply_credit(db, credit, real, Decimal("50.00"), "someone")
    assert real.payment_status == PaymentStatus.paid

    load_demo_data.remove(db)

    db.refresh(real)
    assert real.payment_status == PaymentStatus.unpaid
    assert db.query(Payment).filter_by(invoice_id=real.id).count() == 0


def test_a_real_bank_line_matched_to_a_demo_invoice_is_free_to_match_again(db):
    load_demo_data.load(db)
    bank_import_service.import_bank_csv(db, 1, f"date,description,amount\n{date.today()},REAL DEPOSIT,860.00\n")
    line = bank_line(db, "REAL DEPOSIT")
    reconciliation_agent.confirm_match(db, invoice(db, "DEMO-8341"), line)
    db.commit()

    load_demo_data.remove(db)

    db.refresh(line)
    assert (line.status, line.matched_invoice_id, line.match_confidence) == ("unmatched", None, None)


# --------------------------------------------------------------------------- the command: backup, confirmation, failure

@pytest.fixture
def command(sqlite_url, tmp_path, monkeypatch):
    db = _session(sqlite_url)
    backups = tmp_path / "backups"
    backups.mkdir()

    def run(*args, answer="yes"):
        monkeypatch.setattr("builtins.input", lambda prompt: answer)
        monkeypatch.setattr(sys, "argv", ["load_demo_data.py", "--database-url", sqlite_url, "--backup-folder", str(backups), *args])
        return load_demo_data.main()

    run.db, run.backups = db, backups
    yield run
    close_all_sessions()
    db.get_bind().dispose()


def test_the_command_backs_up_loads_and_removes(command):
    before = snapshot(command.db)

    assert command() == 0
    command.db.rollback()
    assert load_demo_data.demo_invoice_count(command.db) == 24
    saved = list(command.backups.glob("*.zip"))
    assert len(saved) == 1 and backup_database.verify(saved[0])["invoices"] == len(before["invoices"])

    assert command("--remove") == 0
    assert snapshot(command.db) == before


@pytest.mark.parametrize("args", [(), ("--remove",)])
@pytest.mark.parametrize("answer", ["", "y", "no"])
def test_anything_but_yes_changes_nothing(command, args, answer):
    before = snapshot(command.db)
    assert command(*args, answer=answer) == 1
    assert snapshot(command.db) == before
    assert list(command.backups.iterdir()) == []


@pytest.mark.parametrize("args", [(), ("--remove",)])
def test_a_failed_backup_changes_nothing(command, monkeypatch, args):
    load_demo_data.load(command.db)
    load = []
    monkeypatch.setattr(load_demo_data, "load", lambda db: load.append(1))
    monkeypatch.setattr(backup_database, "verify", lambda path: 1 / 0)
    before = snapshot(command.db)

    assert command(*args) == 1

    assert snapshot(command.db) == before and load == []


def _fail_at(monkeypatch, point):
    def broken(*args, **kwargs):
        raise RuntimeError("broken on purpose")

    if point == "third invoice":
        real, calls = invoice_service.create_invoice, []

        def sometimes(*args, **kwargs):
            calls.append(1)
            return broken() if len(calls) == 3 else real(*args, **kwargs)
        monkeypatch.setattr(invoice_service, "create_invoice", sometimes)
    else:
        monkeypatch.setattr(*{
            "first invoice": (invoice_service, "create_invoice"),
            "credit": (on_account_service, "apply_credit"),
            "bank lines": (bank_import_service, "import_bank_csv"),
            "last step": (orchestrator, "run_resolver_scan"),
        }[point], broken)


@pytest.mark.parametrize("point", ["first invoice", "third invoice", "credit", "bank lines", "last step"])
def test_a_load_that_fails_partway_leaves_nothing_behind(command, monkeypatch, capsys, point):
    before = snapshot(command.db)
    _fail_at(monkeypatch, point)

    assert command() == 1

    assert "RuntimeError" in capsys.readouterr().out
    assert snapshot(command.db) == before


def test_the_password_in_the_address_is_never_printed(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(sys, "argv", ["x", "--database-url", "postgresql://user:s3cret@127.0.0.1:1/nothing", "--backup-folder", str(tmp_path)])
    assert load_demo_data.main() == 1
    assert "s3cret" not in capsys.readouterr().out
