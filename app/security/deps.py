"""
FastAPI dependencies for the auth gate and RBAC (Section 12) - for the
web UI (require_login redirects to the login page) and for the JSON API
(require_api_user answers 401 JSON). Until the 2026-09-06 QA audit the
JSON API had no gate at all; every route in app/api/* now requires a login.
"""

from fastapi import Depends, HTTPException, Request
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.models.models import User, UserRole
from app.security.auth import claimed_user_id, verify_session_token
from app.services import api_key_service

SESSION_COOKIE_NAME = "session"


class NotAuthenticated(Exception):
    def __init__(self, next_path: str = "/"):
        self.next_path = next_path


def get_current_user(request: Request, db: Session = Depends(get_db)) -> User | None:
    token = request.cookies.get(SESSION_COOKIE_NAME)
    if not token:
        return None
    claimed = claimed_user_id(token)
    user = db.get(User, claimed) if claimed is not None else None
    if user is None or verify_session_token(token, user.password_hash) != user.id:
        return None
    return user


def require_login(request: Request, db: Session = Depends(get_db)) -> User:
    user = get_current_user(request, db)
    if user is None:
        raise NotAuthenticated(next_path=request.url.path)
    return user


def require_api_user(request: Request, db: Session = Depends(get_db)) -> User:
    """The JSON API's login gate: an API key (`Authorization: Bearer iq_...`,
    see api_key_service) or the web UI's session cookie. A failure is a JSON
    401 - never the web UI's redirect to an HTML login page, which an API client
    cannot use. A request that PRESENTS a key is judged on the key alone."""
    authorization = request.headers.get("authorization", "")
    if authorization.lower().startswith("bearer "):
        principal = api_key_service.authenticate(db, authorization[7:].strip())
        if principal is None:
            raise HTTPException(status_code=401, detail="Authentication required: that API key is not valid.")
        return principal
    user = get_current_user(request, db)
    if user is None:
        raise HTTPException(
            status_code=401,
            detail="Authentication required. Sign in at /web/login; the API uses the same session cookie.",
        )
    return user


def require_owner(user: User = Depends(require_login)) -> User:
    """Section 12: approving/rejecting agent-flagged actions is
    reserved for the account owner - a bookkeeper can create and edit
    invoices, but cannot be the one who signs off on a high-risk one."""
    if user.role != UserRole.owner:
        raise HTTPException(status_code=403, detail="Only the account owner can approve or reject.")
    return user
