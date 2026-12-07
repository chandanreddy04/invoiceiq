"""
Backup and restore on a REAL PostgreSQL - the engine the deployed app uses.
Everything in test_backup_service.py runs on SQLite, which does not enforce
foreign keys, does not have native enum types, and does not need id counters
reset. PostgreSQL does all three, so this is where a restore can actually fail.

Skipped unless POSTGRES_TEST_URL is set (CI provides a postgres service; see
.github/workflows/test.yml). To run it yourself against a scratch database -
it DROPS AND RECREATES every table in it:

    POSTGRES_TEST_URL=postgresql://user:pw@localhost:5432/scratch pytest tests/test_backup_postgres.py
"""

import os
from datetime import date
from decimal import Decimal

import pytest
from sqlalchemy import create_engine, func
from sqlalchemy.orm import close_all_sessions, sessionmaker
from sqlalchemy.pool import StaticPool

from app.database.session import Base
from app.models import models  # noqa: F401
from app.models.models import Invoice, Organization, StoredDocument, User
from app.security.auth import verify_password
from app.services import backup_service
from tests.test_backup_service import populate, rows, write

URL = os.getenv("POSTGRES_TEST_URL")
pytestmark = [pytest.mark.postgres, pytest.mark.skipif(not URL, reason="POSTGRES_TEST_URL is not set")]


def reset(engine):
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)


@pytest.fixture
def pg():
    engine = create_engine(URL)
    reset(engine)
    yield engine
    # An ORM session left open by a test holds a transaction (and locks) on these tables, and
    # DROP TABLE would then wait for it forever. Close every session first, whatever the test did.
    close_all_sessions()
    Base.metadata.drop_all(engine)
    engine.dispose()


def snapshot(engine):
    return {t.name: rows(engine, t) for t in Base.metadata.sorted_tables}


def sqlite_engine():
    engine = create_engine("sqlite:///:memory:", poolclass=StaticPool, connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    return engine


def test_a_postgres_backup_restores_into_a_fresh_postgres_identically(pg, tmp_path):
    db = sessionmaker(bind=pg)()
    populate(db)
    path = write(tmp_path, db)
    before = snapshot(pg)
    db.close()

    reset(pg)                                              # a brand-new, empty database
    loaded = backup_service.restore_backup(pg, path)

    assert loaded["invoices"] == 2 and loaded["stored_documents"] == 1
    assert snapshot(pg) == before


def test_new_rows_get_ids_after_the_restored_ones(pg, tmp_path):
    """Rows were inserted with explicit ids, which leaves PostgreSQL's id counters at 1. Without the
    counter reset, the next ordinary insert collides with a restored row."""
    db = sessionmaker(bind=pg)()
    populate(db)
    path = write(tmp_path, db)
    db.close()
    reset(pg)
    backup_service.restore_backup(pg, path)

    session = sessionmaker(bind=pg)()
    before = session.query(func.max(Invoice.id)).scalar()
    org = session.query(Organization).one()
    vendor_id = session.query(Invoice.vendor_id).filter(Invoice.vendor_id.isnot(None)).first()[0]
    session.add(Invoice(
        organization_id=org.id, direction="incoming", invoice_number="AFTER-RESTORE", vendor_id=vendor_id,
        invoice_date=date(2026, 1, 1), due_date=date(2026, 1, 31), subtotal=Decimal("1"), tax=Decimal("0"),
        discount=Decimal("0"), total=Decimal("1"), currency="USD",
    ))
    session.commit()
    assert session.query(func.max(Invoice.id)).scalar() == before + 1
    session.close()


def test_documents_and_logins_survive_a_postgres_restore(pg, tmp_path):
    db = sessionmaker(bind=pg)()
    populate(db)
    path = write(tmp_path, db)
    db.close()
    reset(pg)
    backup_service.restore_backup(pg, path)
    session = sessionmaker(bind=pg)()
    try:
        assert session.query(StoredDocument).one().content == b"%PDF-1.4 original \x00\xff bytes"
        assert verify_password("secret-pass-1", session.query(User).one().password_hash)
    finally:
        session.close()


def test_a_sqlite_backup_restores_into_postgres(pg, tmp_path):
    """The realistic move: a backup made from a local SQLite copy loaded into the cloud database."""
    from scripts.resolver_scenarios import fresh_session
    source = fresh_session()
    populate(source)
    path = write(tmp_path, source)
    before = snapshot(source.get_bind())

    backup_service.restore_backup(pg, path)

    assert snapshot(pg) == before


def test_a_postgres_backup_restores_into_sqlite(pg, tmp_path):
    db = sessionmaker(bind=pg)()
    populate(db)
    path = write(tmp_path, db)
    before = snapshot(pg)
    db.close()

    target = sqlite_engine()
    backup_service.restore_backup(target, path)

    assert snapshot(target) == before


def test_restore_refuses_a_postgres_database_that_has_data(pg, tmp_path):
    db = sessionmaker(bind=pg)()
    populate(db)
    path = write(tmp_path, db)
    db.close()
    with pytest.raises(backup_service.BackupError, match="not empty"):
        backup_service.restore_backup(pg, path)


def test_a_failed_restore_leaves_postgres_untouched(pg, tmp_path, monkeypatch):
    db = sessionmaker(bind=pg)()
    populate(db)
    path = write(tmp_path, db)
    db.close()
    reset(pg)
    original = backup_service._decode

    def explode(column, value):
        if column.table.name == "payments":
            raise ValueError("simulated failure part-way through")
        return original(column, value)
    monkeypatch.setattr(backup_service, "_decode", explode)

    with pytest.raises(ValueError):
        backup_service.restore_backup(pg, path)

    assert all(rows(pg, t) == [] for t in Base.metadata.sorted_tables)         # one transaction: nothing was left behind


def test_an_older_postgres_database_can_be_backed_up_and_restored(pg, tmp_path):
    """The live site's situation: a PostgreSQL created by the previous release, read before upgrading."""
    from tests.test_backup_service import NEWER_TABLES
    from scripts.resolver_scenarios import Ledger
    from scripts.backup_database import _engine
    Base.metadata.drop_all(pg)
    Base.metadata.create_all(pg, tables=[t for t in Base.metadata.sorted_tables if t.name not in NEWER_TABLES])
    db = sessionmaker(bind=pg)()
    ledger = Ledger(db)
    ledger.invoice("INV-OLD", ledger.customer("Acme Corporation"), "100.00", items=("Flour",))
    db.close()

    reader = sessionmaker(bind=_engine(URL))()             # read-only, exactly as the script connects
    try:
        path = write(tmp_path, reader)
    finally:
        reader.close()

    target = sqlite_engine()
    assert backup_service.restore_backup(target, path)["invoices"] == 1
