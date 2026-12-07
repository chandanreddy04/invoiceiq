"""
Two checks on incoming requests.

is_cross_site(): refuses a state-changing request that a browser says came from
ANOTHER site (a forged form, "CSRF"). Browsers attach an Origin header (or at
least a Referer) to such requests and a page cannot fake it. This sits on top of
the session cookie's SameSite=Lax. It needs nothing added to forms. Requests with
no browser headers at all (scripts, Stripe, tests) are not forgeries and pass.

safe_next(): where to send someone after login. Only a path on THIS site - the
login page used to follow any address, including another website's.
"""

from urllib.parse import urlsplit

from fastapi import Request

from app.core import config

UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}
# Server-to-server, authenticated by its own signature, never by a browser cookie.
EXEMPT_PATHS = {"/stripe/webhook"}


def is_cross_site(request: Request) -> bool:
    if request.method not in UNSAFE_METHODS or request.url.path in EXEMPT_PATHS:
        return False
    source = request.headers.get("origin") or request.headers.get("referer")
    if not source:
        return request.headers.get("sec-fetch-site") == "cross-site"
    allowed = {request.headers.get("host", "").lower()}
    if config.APP_BASE_URL:
        allowed.add(urlsplit(config.APP_BASE_URL).netloc.lower())
    return urlsplit(source).netloc.lower() not in allowed          # "null" has no host: refused


def safe_next(target: str | None, default: str = "/web/dashboard") -> str:
    if target and target.startswith("/") and not target.startswith("//") and "\\" not in target and target.isprintable():
        return target
    return default


def client_address(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"
