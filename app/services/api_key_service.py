"""
API keys for the JSON API: `Authorization: Bearer iq_...`. See models.ApiKey.
A request made with a key is treated like a BOOKKEEPER - never an owner - and
shows in the audit log as "api-key:<name>".
"""

import hashlib
import secrets
from dataclasses import dataclass
from datetime import timedelta

from sqlalchemy.orm import Session

from app.models.models import ApiKey, UserRole
from app.utils.time import utcnow_naive

KEY_PREFIX = "iq_"


@dataclass(frozen=True)
class ApiPrincipal:
    """Stands where a User stands for an API request made with a key."""
    organization_id: int
    email: str
    role: UserRole = UserRole.bookkeeper


def _hash(secret: str) -> str:
    return hashlib.sha256(secret.encode()).hexdigest()


def create_key(db: Session, org_id: int, name: str, created_by: str) -> tuple[ApiKey, str]:
    """Returns the stored row and the key itself - the only time it is available."""
    secret = KEY_PREFIX + secrets.token_urlsafe(32)
    row = ApiKey(
        organization_id=org_id, name=(name or "").strip()[:100] or "unnamed", prefix=secret[:10],
        key_hash=_hash(secret), created_by=created_by,
    )
    db.add(row)
    db.commit()
    return row, secret


def authenticate(db: Session, secret: str) -> ApiPrincipal | None:
    if not secret.startswith(KEY_PREFIX):
        return None
    row = db.query(ApiKey).filter(ApiKey.key_hash == _hash(secret), ApiKey.revoked_at.is_(None)).first()
    if row is None:
        return None
    principal = ApiPrincipal(organization_id=row.organization_id, email=f"api-key:{row.name}")
    now = utcnow_naive()
    if row.last_used_at is None or now - row.last_used_at > timedelta(minutes=1):
        row.last_used_at = now
        db.commit()
    return principal


def list_keys(db: Session, org_id: int) -> list[ApiKey]:
    return db.query(ApiKey).filter(ApiKey.organization_id == org_id).order_by(ApiKey.created_at.desc(), ApiKey.id.desc()).all()


def revoke(db: Session, row: ApiKey) -> None:
    if row.revoked_at is None:
        row.revoked_at = utcnow_naive()
        db.commit()


def revoke_created_by(db: Session, email: str) -> None:
    """Does not commit."""
    for row in db.query(ApiKey).filter(ApiKey.created_by == email, ApiKey.revoked_at.is_(None)):
        row.revoked_at = utcnow_naive()
