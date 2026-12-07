"""
Export the whole database (and every stored document) to one file, and load
such a file back into an empty database.

Why this exists: uploaded originals, payments, credit notes and the audit
trail all live in ONE database, and on the free cloud tier that database
expires roughly every 30 days. Nothing else holds a second copy. A backup is
only worth having if it can be restored, so restore is built and tested here
too (tests/test_backup_service.py proves an export loads back into a fresh
database with every table and document identical).

The file is a ZIP:
  manifest.json            when, which tables, row counts, and a SHA-256 of
                           every other file - restore refuses a file that
                           does not match its own manifest
  data/<table>.json        every row of every table, values as plain JSON
  documents/<filename>     the original uploaded files (stored_documents rows
                           keep their metadata in data/, the bytes live here)

SENSITIVE: it holds all financial records, customer/vendor contact details
and the login password hashes. It is owner-only to download, and whoever
holds the file holds that data - store it like a bank statement.

Restore only ever loads into an EMPTY database (it will not merge into, or
overwrite, existing data), checks the manifest first, and on PostgreSQL
resets the id counters afterwards so new rows do not collide with restored ones.
"""

import base64
import hashlib
import json
import tempfile
import zipfile
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from pathlib import Path

from sqlalchemy import Boolean, Date, DateTime, LargeBinary, Numeric, Table, func, inspect, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from app.core import config
from app.database.session import Base
from app.models.models import AuditLog
from app.utils.time import utcnow_naive

FORMAT_VERSION = 1
DOCUMENT_TABLE = "stored_documents"
BACKUP_ACTION = "backup_download"
# After this many days without a backup the dashboard nags the owner.
STALE_AFTER_DAYS = 7
_SPOOL_BYTES = 32 * 1024 * 1024        # keep a backup in memory up to this size, then spill to disk


class BackupError(Exception):
    """The file is not a valid backup, does not match its manifest, or the target database is not empty."""


# ---------------------------------------------------------------- encoding
def _encode(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value.name if isinstance(value, Enum) else value
    if isinstance(value, Enum):
        return value.name
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray, memoryview)):          # PostgreSQL drivers may hand bytea back as memoryview
        return base64.b64encode(bytes(value)).decode("ascii")
    raise TypeError(f"Cannot back up a value of type {type(value).__name__}")


def _decode(column, value):
    if value is None:
        return None
    t = column.type
    if isinstance(t, Numeric):
        return Decimal(value)
    if isinstance(t, DateTime):
        return datetime.fromisoformat(value)
    if isinstance(t, Date):
        return date.fromisoformat(value)
    if isinstance(t, Boolean):
        return bool(value)
    if isinstance(t, LargeBinary):
        return base64.b64decode(value)
    return value                        # Enum: the member NAME, which the Enum type accepts as-is


def _tables() -> list[Table]:
    """Every table, parents before children (the order restore inserts in)."""
    return list(Base.metadata.sorted_tables)


# ------------------------------------------------------------------- backup
def create_backup(db: Session):
    """Returns an open, rewound, file-like object holding the ZIP. The caller
    reads it and closes it.

    Only tables and columns the database actually HAS are exported, so this
    can also back up a database that an OLDER version of the app created -
    the one you most want a copy of, just before upgrading it (see
    scripts/backup_database.py). Restoring such a file leaves the newer
    tables empty and newer columns at their defaults."""
    out = tempfile.SpooledTemporaryFile(max_size=_SPOOL_BYTES)
    checksums: dict[str, str] = {}
    counts: dict[str, int] = {}

    def add(zf: zipfile.ZipFile, name: str, payload: bytes) -> None:
        zf.writestr(name, payload)
        checksums[name] = hashlib.sha256(payload).hexdigest()

    inspector = inspect(db.connection())
    existing = set(inspector.get_table_names())

    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for table in _tables():
            if table.name not in existing:
                continue
            present = {c["name"] for c in inspector.get_columns(table.name)}
            rows = []
            for row in db.execute(select(*[c for c in table.columns if c.name in present])).mappings():
                record = {}
                for name, value in row.items():
                    if table.name == DOCUMENT_TABLE and name == "content":
                        add(zf, f"documents/{row['filename']}", bytes(value))      # the bytes go in as a real file
                        continue
                    record[name] = _encode(value)
                rows.append(record)
            counts[table.name] = len(rows)
            add(zf, f"data/{table.name}.json", json.dumps(rows, indent=1).encode("utf-8"))

        manifest = {
            "format_version": FORMAT_VERSION, "created_at": utcnow_naive().isoformat() + "Z",
            "tables": counts, "sha256": checksums,
        }
        zf.writestr("manifest.json", json.dumps(manifest, indent=1))
    out.seek(0)
    return out


def record_backup(db: Session, performed_by: str, size_bytes: int | None = None) -> None:
    """Writes the audit entry the dashboard's "last backup" reads. Commits."""
    db.add(AuditLog(
        entity_type="system", entity_id=0, action=BACKUP_ACTION, performed_by=performed_by,
        details_json=json.dumps({"bytes": size_bytes}) if size_bytes is not None else None,
    ))
    db.commit()


def last_backup_at(db: Session) -> datetime | None:
    return db.query(func.max(AuditLog.timestamp)).filter(
        AuditLog.entity_type == "system", AuditLog.action == BACKUP_ACTION,
    ).scalar()


def expiry_warning(today: date | None = None) -> dict | None:
    """What to tell the owner if the database is close to (or past) the date it
    will be deleted. None when no date is configured, it is far off, or the
    value is not a date."""
    try:
        expires = date.fromisoformat(config.DATABASE_EXPIRES_ON.strip())
    except ValueError:
        return None
    days = (expires - (today or utcnow_naive().date())).days
    return {"date": expires, "days": days} if days <= config.DATABASE_EXPIRY_WARN_DAYS else None


def backup_status(db: Session) -> dict:
    """What the dashboard shows the owner: when the last backup was taken and whether that is too long ago."""
    last = last_backup_at(db)
    days = (utcnow_naive() - last).days if last else None
    return {"last": last, "days_ago": days, "stale": last is None or days >= STALE_AFTER_DAYS, "stale_after_days": STALE_AFTER_DAYS}


# ------------------------------------------------------------------ restore
def _read_verified(zf: zipfile.ZipFile) -> dict:
    try:
        manifest = json.loads(zf.read("manifest.json"))
    except (KeyError, json.JSONDecodeError) as e:
        raise BackupError("This is not an InvoiceIQ backup (no readable manifest.json).") from e
    if manifest.get("format_version") != FORMAT_VERSION:
        raise BackupError(f"Unsupported backup format version: {manifest.get('format_version')!r}.")
    for name, expected in manifest["sha256"].items():
        try:
            actual = hashlib.sha256(zf.read(name)).hexdigest()
        except KeyError as e:
            raise BackupError(f"The backup is missing {name}.") from e
        if actual != expected:
            raise BackupError(f"{name} does not match the manifest - the backup is damaged or was changed.")
    return manifest


def restore_backup(engine: Engine, backup_path: str | Path) -> dict[str, int]:
    """Loads a backup into an EMPTY database (the tables must already exist -
    call init_db() first) and returns the rows loaded per table. All or
    nothing: one transaction."""
    with zipfile.ZipFile(backup_path) as zf:
        manifest = _read_verified(zf)
        tables = {t.name: t for t in _tables()}
        unknown = set(manifest["tables"]) - set(tables)
        if unknown:
            raise BackupError(f"The backup has tables this version does not know: {sorted(unknown)}.")

        with engine.begin() as conn:
            for table in tables.values():
                if conn.execute(select(func.count()).select_from(table)).scalar():
                    raise BackupError(f"The database is not empty ({table.name} has rows). Restore only loads into an empty database.")

            loaded: dict[str, int] = {}
            for table in _tables():
                if table.name not in manifest["tables"]:
                    continue
                rows = json.loads(zf.read(f"data/{table.name}.json"))
                columns = {c.name: c for c in table.columns}
                batch = []
                for record in rows:
                    values = {k: _decode(columns[k], v) for k, v in record.items()}
                    if table.name == DOCUMENT_TABLE:
                        values["content"] = zf.read(f"documents/{record['filename']}")
                        if hashlib.sha256(values["content"]).hexdigest() != record["sha256"]:
                            raise BackupError(f"Document {record['filename']} does not match its recorded checksum.")
                    batch.append(values)
                if batch:
                    conn.execute(table.insert(), batch)
                loaded[table.name] = len(batch)

            if conn.dialect.name == "postgresql":
                _reset_postgres_sequences(conn)
    return loaded


def _reset_postgres_sequences(conn) -> None:
    """Rows were inserted with explicit ids, which leaves each id counter at 1;
    point every counter past the largest restored id."""
    for table in _tables():
        if "id" in table.c and table.c.id.primary_key:
            conn.execute(text(
                f"SELECT setval(pg_get_serial_sequence('{table.name}', 'id'), COALESCE((SELECT MAX(id) FROM {table.name}), 0) + 1, false)"
            ))
