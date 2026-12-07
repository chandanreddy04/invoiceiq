"""
A backup is only worth anything if it restores. The central test builds a
populated database, exports it, loads the file into a brand-new empty
database, and compares every table row for row (and every document byte for
byte). The rest cover refusals: a damaged file, a non-empty target, a file
that is not a backup.
"""

import json
import zipfile
from datetime import date, timedelta
from decimal import Decimal

import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database.session import Base
from app.models import models  # noqa: F401
from app.models.models import AuditLog, Invoice, StoredDocument, User, UserRole
from app.security.auth import hash_password
from app.services import backup_service, document_service
from scripts.resolver_scenarios import Ledger, fresh_session


def populated():
    """A fresh SQLite database with a bit of everything that matters."""
    db = fresh_session()
    return db, populate(db)


def populate(db):
    """Fills any database session with a bit of everything that matters, including a document and a login."""
    ledger = Ledger(db)
    acme = ledger.customer("Acme Corporation")
    inv = ledger.invoice("INV-1", acme, "500.00", paid=(("200.00", date(2026, 6, 1)),), credited="50.00", items=("Flour", "Sugar"))
    flour = ledger.vendor("Flour Mill")
    ledger.invoice("FM-1", flour, "80.00")
    ledger.bank("-80.00", "FLOUR MILL FM-1")
    document_service.save_document(db, ledger.org.id, b"%PDF-1.4 original \x00\xff bytes", ".pdf")
    inv.source_pdf_filename = db.query(StoredDocument).one().filename
    db.add(User(organization_id=ledger.org.id, email="owner@example.com", password_hash=hash_password("secret-pass-1"), role=UserRole.owner))
    db.commit()
    return ledger


def empty_engine():
    engine = create_engine("sqlite:///:memory:", poolclass=StaticPool, connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    return engine


def write(tmp_path, db, name="backup.zip"):
    archive = backup_service.create_backup(db)
    path = tmp_path / name
    path.write_bytes(archive.read())
    archive.close()
    return path


def rows(engine_or_db, table):
    conn = engine_or_db.connect() if hasattr(engine_or_db, "connect") else engine_or_db.connection()
    try:
        return sorted(
            (tuple(sorted(r.items())) for r in conn.execute(select(table)).mappings()), key=repr,
        )
    finally:
        conn.close()


# ----------------------------------------------------------------- round trip
def test_a_backup_restores_into_a_fresh_database_identically(tmp_path):
    db, _ = populated()
    path = write(tmp_path, db)

    target = empty_engine()
    loaded = backup_service.restore_backup(target, path)

    assert loaded["invoices"] == 2 and loaded["payments"] == 1 and loaded["credit_notes"] == 1 and loaded["stored_documents"] == 1
    for table in Base.metadata.sorted_tables:
        assert rows(db.get_bind(), table) == rows(target, table), f"{table.name} differs after restore"


def test_amounts_dates_and_enums_come_back_as_the_same_types(tmp_path):
    db, _ = populated()
    target = empty_engine()
    backup_service.restore_backup(target, write(tmp_path, db))
    restored = sessionmaker(bind=target)()
    inv = restored.query(Invoice).filter(Invoice.invoice_number == "INV-1").one()
    assert inv.total == Decimal("500.00") and isinstance(inv.total, Decimal)
    assert isinstance(inv.due_date, date) and inv.direction.value == "outgoing" and inv.payment_status.value == "partially_paid"
    assert [i.description for i in inv.items] == ["Flour", "Sugar"]


def test_documents_come_back_byte_for_byte(tmp_path):
    db, ledger = populated()
    original = db.query(StoredDocument).one()
    target = empty_engine()
    backup_service.restore_backup(target, write(tmp_path, db))
    restored = sessionmaker(bind=target)()
    doc = restored.query(StoredDocument).one()
    assert doc.filename == original.filename and doc.content == b"%PDF-1.4 original \x00\xff bytes"


def test_a_restored_login_still_works(tmp_path):
    from app.security.auth import verify_password
    db, _ = populated()
    target = empty_engine()
    backup_service.restore_backup(target, write(tmp_path, db))
    user = sessionmaker(bind=target)().query(User).one()
    assert verify_password("secret-pass-1", user.password_hash)


def test_the_restored_database_accepts_new_rows_after_the_old_ones(tmp_path):
    db, _ = populated()
    target = empty_engine()
    backup_service.restore_backup(target, write(tmp_path, db))
    restored = sessionmaker(bind=target)()
    before = restored.query(func.max(Invoice.id)).scalar()
    restored.add(Invoice(
        organization_id=1, direction="incoming", invoice_number="NEW", vendor_id=1, invoice_date=date(2026, 1, 1),
        due_date=date(2026, 1, 31), subtotal=Decimal("1"), tax=Decimal("0"), discount=Decimal("0"), total=Decimal("1"), currency="USD",
    ))
    restored.commit()
    assert restored.query(func.max(Invoice.id)).scalar() == before + 1


# --------------------------------------------------------------- the file itself
def test_the_manifest_describes_the_contents(tmp_path):
    db, _ = populated()
    path = write(tmp_path, db)
    with zipfile.ZipFile(path) as zf:
        manifest = json.loads(zf.read("manifest.json"))
        names = set(zf.namelist())
    assert manifest["format_version"] == 1 and manifest["tables"]["invoices"] == 2
    assert "data/invoices.json" in names and any(n.startswith("documents/") for n in names)
    assert set(manifest["sha256"]) == names - {"manifest.json"}


def test_document_bytes_are_not_duplicated_inside_the_table_json(tmp_path):
    db, _ = populated()
    with zipfile.ZipFile(write(tmp_path, db)) as zf:
        record = json.loads(zf.read("data/stored_documents.json"))[0]
    assert "content" not in record and record["size_bytes"] > 0


# -------------------------------------------------------------------- refusals
def test_a_file_that_was_changed_after_it_was_made_is_refused(tmp_path):
    db, _ = populated()
    path = write(tmp_path, db)
    tampered = tmp_path / "tampered.zip"
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(tampered, "w") as dst:
        for name in src.namelist():
            data = src.read(name)
            if name == "data/payments.json":
                data = data.replace(b"200.00", b"999.00")
            dst.writestr(name, data)
    target = empty_engine()
    with pytest.raises(backup_service.BackupError, match="does not match the manifest"):
        backup_service.restore_backup(target, tampered)
    assert rows(target, Base.metadata.tables["payments"]) == []        # nothing was loaded


def test_a_file_missing_a_part_is_refused(tmp_path):
    db, _ = populated()
    path = write(tmp_path, db)
    cut = tmp_path / "cut.zip"
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(cut, "w") as dst:
        for name in src.namelist():
            if name != "data/invoices.json":
                dst.writestr(name, src.read(name))
    with pytest.raises(backup_service.BackupError, match="missing"):
        backup_service.restore_backup(empty_engine(), cut)


def test_a_zip_that_is_not_a_backup_is_refused(tmp_path):
    path = tmp_path / "other.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("hello.txt", "hi")
    with pytest.raises(backup_service.BackupError, match="not an InvoiceIQ backup"):
        backup_service.restore_backup(empty_engine(), path)


def test_restore_never_merges_into_a_database_that_already_has_data(tmp_path):
    db, _ = populated()
    path = write(tmp_path, db)
    with pytest.raises(backup_service.BackupError, match="not empty"):
        backup_service.restore_backup(db.get_bind(), path)             # the source itself


def test_a_failed_restore_leaves_the_target_empty(tmp_path, monkeypatch):
    db, _ = populated()
    path = write(tmp_path, db)
    target = empty_engine()
    original = backup_service._decode

    def explode(column, value):
        if column.table.name == "payments":                            # fails part-way through the load
            raise ValueError("simulated failure")
        return original(column, value)
    monkeypatch.setattr(backup_service, "_decode", explode)

    with pytest.raises(ValueError):
        backup_service.restore_backup(target, path)

    for table in Base.metadata.sorted_tables:
        assert rows(target, table) == [], f"{table.name} was left partly loaded"


# ------------------------------------------------------------- the nag
def test_backup_status_nags_until_a_backup_is_taken_then_goes_quiet(db_session):
    assert backup_service.backup_status(db_session) == {"last": None, "days_ago": None, "stale": True, "stale_after_days": 7}
    backup_service.record_backup(db_session, "owner@example.com", 123)
    status = backup_service.backup_status(db_session)
    assert status["stale"] is False and status["days_ago"] == 0


def test_an_old_backup_is_stale_again(db_session):
    backup_service.record_backup(db_session, "owner@example.com")
    from app.utils.time import utcnow_naive
    db_session.query(AuditLog).update({"timestamp": utcnow_naive() - timedelta(days=8)})
    db_session.commit()
    assert backup_service.backup_status(db_session)["stale"] is True


# ------------------------------------------------------- the shipped command-line tool
def test_the_restore_script_loads_a_backup_into_a_new_database_file(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    db, _ = populated()
    backup = write(tmp_path, db)
    target = tmp_path / "restored.db"
    script = Path(__file__).resolve().parent.parent / "scripts" / "restore_backup.py"

    ok = subprocess.run([sys.executable, str(script), str(backup), "--database-url", f"sqlite:///{target.as_posix()}"],
                        capture_output=True, text=True, timeout=120)
    assert ok.returncode == 0, ok.stderr
    assert "invoices: 2" in ok.stdout and "stored_documents: 1" in ok.stdout

    engine = create_engine(f"sqlite:///{target.as_posix()}")
    assert sessionmaker(bind=engine)().query(Invoice).count() == 2
    engine.dispose()

    again = subprocess.run([sys.executable, str(script), str(backup), "--database-url", f"sqlite:///{target.as_posix()}"],
                           capture_output=True, text=True, timeout=120)
    assert again.returncode == 1 and "not empty" in again.stdout           # a second run refuses to overwrite


# ---------------------------------------- backing up a database an OLDER app version created
NEWER_TABLES = {"stored_documents", "on_account_credits", "credit_applications", "stripe_payments", "stripe_disputes", "resolver_cases"}


def older_database(path):
    """A database as the previous release created it: none of the newer tables."""
    engine = create_engine(f"sqlite:///{path.as_posix()}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine, tables=[t for t in Base.metadata.sorted_tables if t.name not in NEWER_TABLES])
    db = sessionmaker(bind=engine)()
    ledger = Ledger(db)
    ledger.invoice("INV-OLD", ledger.customer("Acme Corporation"), "100.00", paid=(("40.00", date(2026, 6, 1)),), items=("Flour",))
    db.close()
    return engine


def test_an_older_database_can_be_backed_up_and_restored_into_the_new_schema(tmp_path):
    engine = older_database(tmp_path / "old.db")
    db = sessionmaker(bind=engine)()
    path = write(tmp_path, db)
    db.close()

    with zipfile.ZipFile(path) as zf:
        manifest = json.loads(zf.read("manifest.json"))
    assert not (NEWER_TABLES & set(manifest["tables"]))

    target = empty_engine()
    loaded = backup_service.restore_backup(target, path)
    assert loaded["invoices"] == 1 and loaded["payments"] == 1
    restored = sessionmaker(bind=target)()
    assert restored.query(Invoice).one().total == Decimal("100.00")
    engine.dispose()


def test_a_database_missing_a_newer_column_is_still_backed_up(tmp_path):
    from sqlalchemy import text
    db, _ = populated()
    with db.get_bind().begin() as conn:
        conn.execute(text("ALTER TABLE vendors DROP COLUMN tax_id"))
    db.expire_all()
    target = empty_engine()
    assert backup_service.restore_backup(target, write(tmp_path, db))["vendors"] == 1


def run_backup_script(url, out):
    import subprocess
    import sys
    from pathlib import Path
    script = Path(__file__).resolve().parent.parent / "scripts" / "backup_database.py"
    return subprocess.run([sys.executable, str(script), "--database-url", url, "--out", str(out)], capture_output=True, text=True, timeout=120)


def test_the_backup_script_saves_and_verifies_an_older_database_without_changing_it(tmp_path):
    older_database(tmp_path / "old.db").dispose()
    before = (tmp_path / "old.db").read_bytes()

    result = run_backup_script(f"sqlite:///{(tmp_path / 'old.db').as_posix()}", tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "written and verified" in result.stdout and "invoices: 1" in result.stdout
    assert len(list(tmp_path.glob("invoiceiq-backup-*.zip"))) == 1
    assert (tmp_path / "old.db").read_bytes() == before             # read only


def test_the_backup_script_never_prints_the_address_when_it_fails(tmp_path):
    result = run_backup_script("postgresql://someone:s3cret-password@127.0.0.1:1/nothing", tmp_path)
    assert result.returncode == 1 and "Could not read that database" in result.stdout
    assert "s3cret-password" not in result.stdout + result.stderr


# ------------------------------------------------- what goes wrong when pasting an address
SECRET = "s3cret-pw"


@pytest.mark.parametrize("entered,expected", [
    ("", "paste probably did not go in"),
    ("\x16", "paste probably did not go in"),                       # what Ctrl+V sends to a hidden Windows prompt
    (f"PGPASSWORD={SECRET} psql -h dpg-x.oregon-postgres.render.com -U u db", "PSQL Command"),
    (f"psql postgresql://u:{SECRET}@h.example/db", "PSQL Command"),
    ("my database password is " + SECRET, "should start with postgresql://"),
    ("postgresql://justahost/db", "no user-and-password part"),
    (f"postgresql://u:{SECRET}@dpg-abc123-a/db", "Internal Database URL"),
])
def test_a_wrong_paste_is_explained_without_repeating_it(entered, expected):
    from scripts.backup_database import address_problem, clean
    message = address_problem(clean(entered))
    assert expected in message and SECRET not in message


@pytest.mark.parametrize("entered", [
    f"postgresql://u:{SECRET}@dpg-abc-a.oregon-postgres.render.com/db",
    f'  "postgres://u:{SECRET}@host.example.com:5432/db?sslmode=require"  \r\n',
    "sqlite:///./data/invoiceiq.db",
])
def test_a_real_address_is_accepted_even_with_quotes_or_a_newline_around_it(entered):
    from scripts.backup_database import address_problem, clean
    assert address_problem(clean(entered)) is None


def test_reading_from_the_clipboard_backs_up_without_ever_showing_the_address(tmp_path, monkeypatch, capsys):
    from scripts import backup_database
    older_database(tmp_path / "old.db").dispose()
    url = f"sqlite:///{(tmp_path / 'old.db').as_posix()}"
    monkeypatch.setattr(backup_database, "read_clipboard", lambda: f"  {url}\r\n")
    monkeypatch.setattr("sys.argv", ["backup_database.py", "--from-clipboard", "--out", str(tmp_path)])

    assert backup_database.main() == 0

    shown = capsys.readouterr().out
    assert "written and verified" in shown and "old.db" not in shown
