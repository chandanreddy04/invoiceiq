"""
Database connection setup. Everything else in the app imports from
here rather than creating its own connection - one engine, one
source of truth for how we talk to the database.
"""

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

from app.core.config import DATABASE_URL

# check_same_thread=False is SQLite-specific: it allows the FastAPI
# dev server (which handles requests on different threads) to reuse
# the same connection safely. Not needed once we move to PostgreSQL.
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def get_db():
    """FastAPI dependency: gives each request its own DB session and
    always closes it afterward, even if the request raised an error."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Create all tables that don't exist yet. Safe to call every
    startup - it never touches tables that already exist."""
    from app.models import models  # noqa: F401  (import so models register with Base)
    Base.metadata.create_all(bind=engine)
    _add_missing_columns()


_MIGRATIONS = [
    ("invoices", "source_pdf_filename", "VARCHAR(255)"),
    ("customers", "created_at", "TIMESTAMP"),
    ("invoices", "public_token", "VARCHAR(64)"),
    ("vendors", "tax_id", "VARCHAR(50)"),
    ("payments", "bank_transaction_id", "INTEGER"),
    ("resolver_cases", "writeoff_gap", "NUMERIC(12, 2)"),
    ("resolver_cases", "onaccount_amount", "NUMERIC(12, 2)"),
    ("stripe_payments", "payment_intent_id", "VARCHAR(255)"),
    ("stripe_payments", "reversed_amount", "NUMERIC(12, 2)"),
    ("stripe_payments", "fee_amount", "NUMERIC(12, 2)"),
]

# Separate from _MIGRATIONS above because a plain ADD COLUMN never
# carries a model's unique=True/index=True along with it on an
# already-existing table - only a fresh create_all() honors those.
# "IF NOT EXISTS" (supported by both SQLite 3.3+ and Postgres 9.5+)
# makes this idempotent by the SQL itself, no inspector check needed.
_UNIQUE_INDEXES = [
    ("ix_invoices_public_token", "invoices", "public_token"),
]


def _add_missing_columns() -> None:
    """create_all() only creates tables that don't exist yet - it never
    alters a table that's already there, so a new column added to a
    model needs a matching migration here or it silently never applies
    to a database (local or cloud) that was created before the column
    existed. This project has no migration framework (Alembic would be
    overkill at this scale), so this is a small, explicit, idempotent
    substitute: check what's actually in the database before running
    ALTER TABLE, safe to call on every startup. ADD COLUMN syntax here
    works unchanged on both SQLite and Postgres."""
    from sqlalchemy import inspect, text

    inspector = inspect(engine)
    for table, column, sql_type in _MIGRATIONS:
        existing = {col["name"] for col in inspector.get_columns(table)}
        if column not in existing:
            with engine.begin() as conn:
                conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {sql_type}"))

    for index_name, table, column in _UNIQUE_INDEXES:
        with engine.begin() as conn:
            conn.execute(text(f"CREATE UNIQUE INDEX IF NOT EXISTS {index_name} ON {table} ({column})"))
