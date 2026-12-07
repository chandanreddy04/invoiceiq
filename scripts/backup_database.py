"""
Back up an InvoiceIQ database from your own computer - including one still
running an OLDER version of the app, which has no backup button. Use it just
before upgrading a live site.

    ./.venv/Scripts/python.exe scripts/backup_database.py --from-clipboard

Copy the address first (for Render: your database's "External Database URL"),
then run that. Nothing needs pasting and the address is never shown. Without
the flag it asks for the address and does not show what you type or paste
- but on Windows Ctrl+V often does not paste into a hidden prompt (use
right-click, or the flag above). Either way the password is not left on screen
or in your shell history. It only READS the database. The file
goes to your home folder, and before reporting success it is restored into a
temporary local database and checked.

The file holds every financial record and the login password hashes - store it
like a bank statement. To load it into an EMPTY database later:

    ./.venv/Scripts/python.exe scripts/restore_backup.py <file> --database-url <url>

Uploaded documents: versions before this one kept them on the server's disk,
not in the database, so a backup of such a database does not include them.
"""

import argparse
import getpass
import json
import os
import re
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database.session import Base
from app.models import models  # noqa: F401  (registers the tables)
from app.services import backup_service
from app.utils.time import utcnow_naive


def _engine(url: str):
    if url.startswith("postgres://"):                      # some hosts hand out the old scheme name
        url = "postgresql://" + url[len("postgres://"):]
    options = {"connect_args": {"check_same_thread": False}} if url.startswith("sqlite") else {}
    engine = create_engine(url, **options)
    if engine.dialect.name == "postgresql":
        engine = engine.execution_options(postgresql_readonly=True)      # the server itself refuses any write
    return engine


def clean(text: str) -> str:
    """What was copied or typed, without the things that sneak in around it."""
    text = "".join(c for c in (text or "") if c.isprintable()).strip()
    return text.strip("\"'").strip()


def address_problem(url: str) -> str | None:
    """Why this cannot be a database address, in words that never repeat it (it holds a password)."""
    if len(url) < 8:
        return ("Nothing usable arrived - the paste probably did not go in (on Windows, Ctrl+V often does not work\n"
                "at a hidden prompt). Copy the address again and run with --from-clipboard instead.")
    if url.lower().startswith(("psql", "pgpassword")):
        return 'That is the "PSQL Command". Copy the "External Database URL" instead - it starts with postgresql://'
    if not re.match(r"^(postgres(ql)?(\+\w+)?|sqlite)://", url):
        return f"That is not a database address: it should start with postgresql:// (what arrived is {len(url)} characters long)."
    if url.startswith("postgres"):
        if "@" not in url:
            return "The address has no user-and-password part. Copy the whole External Database URL."
        host = url.rsplit("@", 1)[1].split("/")[0].split(":")[0]
        if host.startswith("dpg-") and "." not in host:
            return 'That is the "Internal Database URL", which only works inside Render. Copy the "External Database URL".'
    return None


def read_clipboard() -> str:
    import tkinter
    root = tkinter.Tk()
    root.withdraw()
    try:
        return root.clipboard_get()
    except tkinter.TclError:
        return ""
    finally:
        root.destroy()


def verify(path: Path) -> dict[str, int]:
    """Restore into a throwaway database: the proof that the file is usable."""
    with tempfile.TemporaryDirectory() as folder:
        target = create_engine(f"sqlite:///{(Path(folder) / 'check.db').as_posix()}")
        try:
            Base.metadata.create_all(target)
            loaded = backup_service.restore_backup(target, path)
        finally:
            target.dispose()
    with zipfile.ZipFile(path) as zf:
        expected = json.loads(zf.read("manifest.json"))["tables"]
    if loaded != expected:
        raise backup_service.BackupError("The restored row counts do not match the backup's own record.")
    return loaded


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--database-url", default=os.getenv("BACKUP_DATABASE_URL"),
                        help="skip the prompt (avoid: it puts the password in your shell history)")
    parser.add_argument("--from-clipboard", action="store_true", help="read the address you just copied")
    parser.add_argument("--out", type=Path, default=Path.home(), help="folder for the backup file")
    args = parser.parse_args()

    if args.from_clipboard:
        url = read_clipboard()
    else:
        url = args.database_url or getpass.getpass("Database address (hidden as you paste it), then Enter: ")
    url = clean(url)
    if problem := address_problem(url):
        print(problem)
        return 1

    try:
        engine = _engine(url)
        session = sessionmaker(bind=engine)()
        try:
            archive = backup_service.create_backup(session)
        finally:
            session.close()
    except Exception as e:
        # The exception text can contain the address, password included: report only what kind it was.
        print(f"Could not read that database ({type(e).__name__}). Check the address; for a hosted database")
        print("you may need to add ?sslmode=require to the end of it.")
        return 1

    path = args.out / f"invoiceiq-backup-{utcnow_naive().strftime('%Y-%m-%d-%H%M%S')}.zip"
    path.write_bytes(archive.read())
    archive.close()

    try:
        counts = verify(path)
    except Exception as e:
        print(f"The backup was written to {path} but FAILED its check ({type(e).__name__}: {e}). Do not rely on it.")
        return 1

    if not counts.get("invoices") and not counts.get("users"):
        print("Warning: the database has no invoices or users. Is this the right one?")
    print(f"\nBackup written and verified: {path}  ({path.stat().st_size:,} bytes)")
    for table, count in counts.items():
        if count:
            print(f"  {table}: {count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
