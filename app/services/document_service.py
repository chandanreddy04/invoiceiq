"""
Durable storage for the original document behind an uploaded invoice.

Why the database: the Upload flow used to write each file to the server's
disk. On a free cloud tier a redeploy wipes that disk, so a previously
uploaded invoice kept its extracted data but lost its original (the
2026-09-06 QA audit: /source-pdf returned 404 on a live invoice). The
database is the one thing that survives, so the bytes live there now.
Trade-offs, stated plainly: the database grows by each file's size (the
upload limit is MAX_UPLOAD_SIZE_MB), and the document is exactly as durable
as the database - a free Postgres that expires takes them with it. Moving
the bytes to object storage later only means replacing the three functions
at the bottom of this file's public surface.

Filenames are generated here and checked against one strict pattern
everywhere they are used. That is also what closes a path-traversal hole:
the serving route used to join a client-influenced filename onto the upload
directory, so an authenticated user could point an invoice at "../../.env"
and download it.
"""

import hashlib
import logging
import re
import uuid
from datetime import timedelta
from pathlib import Path

from sqlalchemy.orm import Session

from app.core import config
from app.models.models import Invoice, StoredDocument
from app.utils.time import utcnow_naive

logger = logging.getLogger(__name__)

MEDIA_TYPES = {".pdf": "application/pdf", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}

# Exactly what save_document() generates: 32 lowercase hex characters + a known extension.
FILENAME_PATTERN = r"^[0-9a-f]{32}\.(pdf|jpg|jpeg|png)$"
_FILENAME_RE = re.compile(FILENAME_PATTERN)


def is_valid_filename(name: str | None) -> bool:
    return bool(name) and _FILENAME_RE.fullmatch(name) is not None


def save_document(db: Session, org_id: int, file_bytes: bytes, ext: str) -> str:
    """Stores the bytes and returns the generated filename to link an invoice to."""
    ext = ext.lower()
    if ext not in MEDIA_TYPES:
        raise ValueError(f"Unsupported document type: {ext}")
    filename = f"{uuid.uuid4().hex}{ext}"
    db.add(StoredDocument(
        organization_id=org_id, filename=filename, media_type=MEDIA_TYPES[ext], size_bytes=len(file_bytes),
        sha256=hashlib.sha256(file_bytes).hexdigest(), content=file_bytes,
    ))
    db.commit()
    return filename


def get_document(db: Session, org_id: int, filename: str | None) -> StoredDocument | None:
    """The stored document for this organization, or None (also None for a
    malformed filename - it never reaches the database)."""
    if not is_valid_filename(filename):
        return None
    return db.query(StoredDocument).filter(
        StoredDocument.organization_id == org_id, StoredDocument.filename == filename,
    ).first()


def read_legacy_file(filename: str | None) -> Path | None:
    """A file saved on disk by the old upload code, if it is still there.
    The filename must match the generated pattern AND resolve inside the
    upload directory - belt and braces against traversal."""
    if not is_valid_filename(filename):
        return None
    base = config.UPLOAD_DIR.resolve()
    path = (base / filename).resolve()
    if path.parent != base or not path.is_file():
        return None
    return path


def delete_for_invoice(db: Session, invoice: Invoice) -> None:
    """Remove the invoice's document when the invoice is deleted - unless
    another invoice still points at it. Does not commit."""
    name = invoice.source_pdf_filename
    if not is_valid_filename(name):
        return
    others = db.query(Invoice).filter(Invoice.source_pdf_filename == name, Invoice.id != invoice.id).count()
    if others == 0:
        db.query(StoredDocument).filter(StoredDocument.filename == name).delete()


def purge_orphans(db: Session, older_than_days: int | None = None) -> int:
    """Delete documents nothing links to (uploaded, extraction reviewed, then
    abandoned) once they are older than the grace period - long enough that
    an upload whose confirm form is still open is never touched. Returns how many."""
    days = config.DOCUMENT_ORPHAN_DAYS if older_than_days is None else older_than_days
    cutoff = utcnow_naive() - timedelta(days=days)
    linked = {name for (name,) in db.query(Invoice.source_pdf_filename).filter(Invoice.source_pdf_filename.isnot(None)).all()}
    stale = db.query(StoredDocument).filter(StoredDocument.created_at < cutoff).all()
    doomed = [d for d in stale if d.filename not in linked]
    for doc in doomed:
        db.delete(doc)
    db.commit()
    return len(doomed)


def import_legacy_uploads(db: Session) -> int:
    """One-time-per-file catch-up: documents the OLD upload code left on disk
    that an invoice still points at are copied into the database, so they
    become durable too. Idempotent - safe on every startup. Returns how many were imported."""
    imported = 0
    rows = db.query(Invoice.organization_id, Invoice.source_pdf_filename).filter(Invoice.source_pdf_filename.isnot(None)).all()
    for org_id, name in rows:
        path = read_legacy_file(name)
        if path is None or db.query(StoredDocument.id).filter(StoredDocument.filename == name).first() is not None:
            continue
        data = path.read_bytes()
        db.add(StoredDocument(
            organization_id=org_id, filename=name, media_type=MEDIA_TYPES[path.suffix.lower()], size_bytes=len(data),
            sha256=hashlib.sha256(data).hexdigest(), content=data,
        ))
        imported += 1
    if imported:
        db.commit()
        logger.info("Imported %d legacy upload(s) from disk into the database", imported)
    return imported
