"""
Original documents are kept in the database so they survive a redeploy, and
a client can no longer make the server hand over arbitrary files (the
2026-09-06 audit found the document missing after a redeploy; looking into it
found that the serving route trusted a client-influenced filename).
"""

import hashlib
from datetime import timedelta
from pathlib import Path

import pytest

from app.core import config
from app.models.models import Invoice, StoredDocument
from app.services import document_service
from app.utils.time import utcnow_naive

PDF = b"%PDF-1.4 durable test content"


# ------------------------------------------------------------------ the service
def test_a_saved_document_comes_back_byte_for_byte(db_session, org):
    name = document_service.save_document(db_session, org.id, PDF, ".pdf")
    doc = document_service.get_document(db_session, org.id, name)
    assert doc.content == PDF and doc.media_type == "application/pdf"
    assert doc.size_bytes == len(PDF) and doc.sha256 == hashlib.sha256(PDF).hexdigest()


def test_generated_names_match_the_strict_pattern(db_session, org):
    for ext in (".pdf", ".JPG", ".png", ".jpeg"):
        assert document_service.is_valid_filename(document_service.save_document(db_session, org.id, b"x", ext))


def test_an_unsupported_type_is_refused(db_session, org):
    with pytest.raises(ValueError):
        document_service.save_document(db_session, org.id, b"x", ".exe")


@pytest.mark.parametrize("bad", [
    "../secret.txt", "..\\secret.txt", "/etc/passwd", "a" * 32, "a" * 31 + ".pdf", "A" * 32 + ".pdf",
    "a" * 32 + ".pdf.exe", "a" * 32 + ".pdf\n", "a" * 32 + "/../x.pdf", "", None,
])
def test_anything_but_a_generated_name_is_invalid(bad):
    assert not document_service.is_valid_filename(bad)


def test_a_document_is_only_visible_to_its_own_organization(db_session, org):
    name = document_service.save_document(db_session, org.id, PDF, ".pdf")
    assert document_service.get_document(db_session, org.id + 1, name) is None


def test_a_malformed_name_never_reaches_the_database(db_session, org):
    assert document_service.get_document(db_session, org.id, "' OR 1=1 --") is None


# ------------------------------------------------------------------- clean-up
def make_invoice(db, org, vendor, number, filename):
    from datetime import date
    from decimal import Decimal
    inv = Invoice(
        organization_id=org.id, direction="incoming", invoice_number=number, vendor_id=vendor.id,
        invoice_date=date(2026, 1, 1), due_date=date(2026, 1, 31), subtotal=Decimal("5"), tax=Decimal("0"),
        discount=Decimal("0"), total=Decimal("5"), currency="USD", source_pdf_filename=filename,
    )
    db.add(inv)
    db.commit()
    return inv


def age(db, name, days):
    db.query(StoredDocument).filter(StoredDocument.filename == name).update({"created_at": utcnow_naive() - timedelta(days=days)})
    db.commit()


def test_an_abandoned_old_upload_is_purged_but_a_linked_or_recent_one_is_not(db_session, org, vendor):
    linked = document_service.save_document(db_session, org.id, b"1", ".pdf")
    abandoned = document_service.save_document(db_session, org.id, b"2", ".pdf")
    recent = document_service.save_document(db_session, org.id, b"3", ".pdf")
    make_invoice(db_session, org, vendor, "KEEP", linked)
    age(db_session, linked, 30)
    age(db_session, abandoned, 30)
    age(db_session, recent, 1)

    assert document_service.purge_orphans(db_session) == 1

    remaining = {d.filename for d in db_session.query(StoredDocument).all()}
    assert remaining == {linked, recent}


def test_the_grace_period_is_configurable(db_session, org):
    name = document_service.save_document(db_session, org.id, b"x", ".pdf")
    age(db_session, name, 2)
    assert document_service.purge_orphans(db_session, older_than_days=7) == 0
    assert document_service.purge_orphans(db_session, older_than_days=1) == 1


def test_deleting_an_invoice_removes_its_document_unless_another_invoice_shares_it(db_session, org, vendor):
    from app.services import invoice_service
    name = document_service.save_document(db_session, org.id, b"x", ".pdf")
    first = make_invoice(db_session, org, vendor, "A", name)
    second = make_invoice(db_session, org, vendor, "B", name)

    invoice_service.delete_invoice(db_session, first)
    assert db_session.query(StoredDocument).count() == 1           # still needed by B
    invoice_service.delete_invoice(db_session, second)
    assert db_session.query(StoredDocument).count() == 0


# ------------------------------------------------------------- legacy disk files
def test_files_the_old_upload_code_left_on_disk_are_imported_once(db_session, org, vendor, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "UPLOAD_DIR", tmp_path)
    name = "d" * 32 + ".pdf"
    (tmp_path / name).write_bytes(PDF)
    make_invoice(db_session, org, vendor, "OLD", name)
    make_invoice(db_session, org, vendor, "GONE", "e" * 32 + ".pdf")      # linked, but the file is already gone

    assert document_service.import_legacy_uploads(db_session) == 1
    assert document_service.import_legacy_uploads(db_session) == 0        # idempotent
    assert document_service.get_document(db_session, org.id, name).content == PDF


def test_legacy_reads_refuse_anything_outside_the_upload_directory(tmp_path, monkeypatch):
    inside = tmp_path / "uploads"
    inside.mkdir()
    (tmp_path / "secret.txt").write_text("secret")
    monkeypatch.setattr(config, "UPLOAD_DIR", inside)
    assert document_service.read_legacy_file("../secret.txt") is None
    (inside / ("f" * 32 + ".pdf")).write_bytes(PDF)
    assert document_service.read_legacy_file("f" * 32 + ".pdf") is not None
