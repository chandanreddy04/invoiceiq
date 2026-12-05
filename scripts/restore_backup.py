"""
Load an InvoiceIQ backup (made with "Download a backup" on the Dashboard) into
an EMPTY database.

    ./.venv/Scripts/python.exe scripts/restore_backup.py invoiceiq-backup-2026-12-05.zip
    ./.venv/Scripts/python.exe scripts/restore_backup.py backup.zip --database-url postgresql://user:pw@host/db

Without --database-url it uses DATABASE_URL (the app's own setting). It
creates any missing tables, refuses to load into a database that already has
data, checks the backup against its own manifest first, and does everything
in one transaction - a failure leaves the database as it was.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import create_engine

from app.database.session import Base
from app.models import models  # noqa: F401  (registers the tables)
from app.services import backup_service


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("backup", help="path to the backup .zip")
    parser.add_argument("--database-url", default=os.getenv("DATABASE_URL", "sqlite:///./data/invoiceiq.db"))
    args = parser.parse_args()

    connect_args = {"check_same_thread": False} if args.database_url.startswith("sqlite") else {}
    engine = create_engine(args.database_url, connect_args=connect_args)
    Base.metadata.create_all(engine)
    try:
        loaded = backup_service.restore_backup(engine, args.backup)
    except backup_service.BackupError as e:
        print(f"Restore refused: {e}")
        return 1
    print(f"Restored into {engine.url.render_as_string(hide_password=True)}:")
    for table, count in loaded.items():
        if count:
            print(f"  {table}: {count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
