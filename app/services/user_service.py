"""
Managing the people who can sign in: change your own password; for the owner,
add, reset and remove users. Rules enforced here, not in the pages:
passwords are long enough and never the published ones, the last owner cannot
be removed, and nobody removes themselves.
"""

import re

from sqlalchemy.orm import Session

from app.models.models import User, UserRole
from app.security.accounts import MIN_PASSWORD_LENGTH, PUBLISHED_PASSWORDS
from app.security.auth import hash_password, verify_password
from app.services import api_key_service

_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class UserError(Exception):
    """.code is a short, fixed identifier the pages turn into a sentence."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def check_new_password(password: str) -> None:
    if len(password) < MIN_PASSWORD_LENGTH:
        raise UserError("too_short")
    if password in PUBLISHED_PASSWORDS.values():
        raise UserError("published")


def change_own_password(db: Session, user: User, current: str, new: str, confirm: str) -> None:
    if not verify_password(current, user.password_hash):
        raise UserError("wrong_current")
    if new != confirm:
        raise UserError("mismatch")
    check_new_password(new)
    user.password_hash = hash_password(new)
    db.commit()


def create_user(db: Session, org_id: int, email: str, role: str, password: str) -> User:
    email = (email or "").strip().lower()
    if not _EMAIL.match(email):
        raise UserError("bad_email")
    if role not in (UserRole.owner.value, UserRole.bookkeeper.value):
        raise UserError("bad_role")
    if db.query(User).filter(User.email == email).first() is not None:
        raise UserError("email_taken")
    check_new_password(password)
    user = User(organization_id=org_id, email=email, role=UserRole(role), password_hash=hash_password(password))
    db.add(user)
    db.commit()
    return user


def reset_password(db: Session, target: User, new: str) -> None:
    check_new_password(new)
    target.password_hash = hash_password(new)
    db.commit()


def delete_user(db: Session, actor: User, target: User) -> None:
    if actor.id == target.id:
        raise UserError("self")
    if target.role == UserRole.owner:
        owners = db.query(User).filter(User.organization_id == target.organization_id, User.role == UserRole.owner).count()
        if owners <= 1:
            raise UserError("last_owner")
    api_key_service.revoke_created_by(db, target.email)          # their keys go with them
    db.delete(target)
    db.commit()
