"""
The two seeded logins, and how a real deployment replaces their passwords.

The app seeds an owner and a bookkeeper so a fresh install can be signed into.
Their passwords are written in this public repository (and the README), which
is fine on your own machine and not fine on a public URL: anyone who finds the
site could sign in as the owner - who can approve, write amounts off and
download a full backup.

Set OWNER_PASSWORD and BOOKKEEPER_PASSWORD in the environment and the app sets
those passwords at startup - once per new value: a password later changed in the
app stays changed, until you give the setting a different value. It applies to users that ALREADY exist, which is
the case that matters: seeding skips a database that has users, so a seed-time
setting alone would never reach a live site. Leaving the variables unset changes
nothing.

Rules: at least MIN_PASSWORD_LENGTH characters and not one of the published
ones. A value that breaks a rule is ignored with an error in the log - the app
still starts, and the owner's Dashboard keeps warning. Passwords are never
logged. Changing a password ends every session signed in with the old one.
"""

import logging

from sqlalchemy.orm import Session

from app.core import config
from app.models.models import AppliedPassword, AuditLog, User
from app.security.auth import hash_password, verify_password

logger = logging.getLogger(__name__)

OWNER_EMAIL = "owner@maplestreet.example"
BOOKKEEPER_EMAIL = "bookkeeper@maplestreet.example"

# The passwords printed in this repository. Anything using one of these is not protected.
PUBLISHED_PASSWORDS = {
    OWNER_EMAIL: "owner-demo-pass123",
    BOOKKEEPER_EMAIL: "bookkeeper-demo-pass123",
}
MIN_PASSWORD_LENGTH = 12


def _configured() -> dict[str, tuple[str, str]]:
    """email -> (environment variable name, value)"""
    return {
        OWNER_EMAIL: ("OWNER_PASSWORD", config.OWNER_PASSWORD),
        BOOKKEEPER_EMAIL: ("BOOKKEEPER_PASSWORD", config.BOOKKEEPER_PASSWORD),
    }


def apply_configured_passwords(db: Session) -> list[str]:
    """Set each configured password on its seeded user, when the setting is new
    or its value has changed since it was last applied. Idempotent: an
    unchanged value writes nothing. Returns the emails whose password changed."""
    changed = []
    for email, (variable, password) in _configured().items():
        if not password:
            continue
        if len(password) < MIN_PASSWORD_LENGTH or password in PUBLISHED_PASSWORDS.values():
            logger.error(
                "%s was ignored: use at least %d characters and not a password published in this repository.",
                variable, MIN_PASSWORD_LENGTH,
            )
            continue
        user = db.query(User).filter(User.email == email).first()
        if user is None:
            logger.warning("%s is set but there is no user %s; nothing changed.", variable, email)
            continue
        record = db.query(AppliedPassword).filter(AppliedPassword.email == email).first()
        if record is not None and verify_password(password, record.applied_hash):
            continue                      # same setting as last time: leave whatever the app has since set
        if not verify_password(password, user.password_hash):
            user.password_hash = hash_password(password)
            db.add(AuditLog(entity_type="user", entity_id=user.id, action="password_set_from_environment", performed_by="system"))
            changed.append(email)
            logger.info("Password for %s set from %s.", email, variable)
        if record is None:
            db.add(AppliedPassword(email=email, applied_hash=hash_password(password)))
        else:
            record.applied_hash = hash_password(password)
    db.commit()
    return changed


def accounts_using_published_password(db: Session) -> list[str]:
    """Emails of seeded users whose password is still the published one."""
    users = db.query(User).filter(User.email.in_(list(PUBLISHED_PASSWORDS))).all()
    return sorted(u.email for u in users if verify_password(PUBLISHED_PASSWORDS[u.email], u.password_hash))
