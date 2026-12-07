"""
Login throttling, the cross-site refusal, safe redirects, the secure cookie and
password-bound sessions. Pure checks here; route behaviour is in test_api.py.
"""

from types import SimpleNamespace

import pytest

from app.core import config
from app.security.auth import claimed_user_id, create_session_token, verify_session_token
from app.security.request_checks import client_address, is_cross_site, safe_next
from app.security.throttle import LoginThrottle


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def limits(monkeypatch):
    monkeypatch.setattr(config, "LOGIN_MAX_FAILURES_PER_SOURCE", 3)
    monkeypatch.setattr(config, "LOGIN_MAX_FAILURES_PER_ACCOUNT", 6)
    monkeypatch.setattr(config, "LOGIN_WINDOW_MINUTES", 10)


def fail(throttle, times, email="a@x.example", source="1.1.1.1"):
    for _ in range(times):
        throttle.record_failure(email, source)


class TestThrottle:
    def test_locks_after_the_limit_and_opens_again_after_the_window(self, limits):
        clock = Clock()
        t = LoginThrottle(clock)
        fail(t, 2)
        assert t.retry_after("a@x.example", "1.1.1.1") == 0
        fail(t, 1)
        assert 590 < t.retry_after("a@x.example", "1.1.1.1") <= 601
        clock.now += 601
        assert t.retry_after("a@x.example", "1.1.1.1") == 0

    def test_another_source_is_not_locked_by_one_sources_mistakes(self, limits):
        t = LoginThrottle(Clock())
        fail(t, 3)
        assert t.retry_after("a@x.example", "2.2.2.2") == 0

    def test_rotating_the_source_address_still_hits_the_account_ceiling(self, limits):
        t = LoginThrottle(Clock())
        for n in range(6):
            t.record_failure("a@x.example", f"10.0.0.{n}")
        assert t.retry_after("a@x.example", "10.0.0.99") > 0
        assert t.retry_after("b@x.example", "10.0.0.99") == 0

    def test_email_case_and_spaces_do_not_dodge_it(self, limits):
        t = LoginThrottle(Clock())
        fail(t, 3, email="A@X.example ")
        assert t.retry_after("a@x.example", "1.1.1.1") > 0

    def test_a_success_clears_that_sources_count(self, limits):
        t = LoginThrottle(Clock())
        fail(t, 2)
        t.record_success("a@x.example", "1.1.1.1")
        fail(t, 2)
        assert t.retry_after("a@x.example", "1.1.1.1") == 0

    def test_a_flood_of_made_up_addresses_cannot_grow_memory_without_limit(self, limits):
        t = LoginThrottle(Clock())
        for n in range(6000):
            t.record_failure(f"u{n}@x.example", "9.9.9.9")
        assert len(t._failures) <= 5000


def request(method="POST", path="/web/x", **headers):
    return SimpleNamespace(method=method, url=SimpleNamespace(path=path), headers={k.replace("_", "-"): v for k, v in headers.items()})


class TestCrossSite:
    @pytest.mark.parametrize("headers", [
        {"origin": "https://evil.example"}, {"origin": "null"}, {"referer": "https://evil.example/page"},
        {"sec_fetch_site": "cross-site"}, {"origin": "https://app.example.evil.com"},
    ])
    def test_a_change_asked_for_by_another_site_is_refused(self, headers):
        assert is_cross_site(request(host="app.example", **headers))

    @pytest.mark.parametrize("headers", [
        {"origin": "https://app.example"}, {"referer": "https://app.example/web/invoices"}, {}, {"sec_fetch_site": "same-origin"},
    ])
    def test_the_sites_own_pages_and_non_browser_clients_pass(self, headers):
        assert not is_cross_site(request(host="app.example", **headers))

    def test_reading_is_never_refused(self):
        assert not is_cross_site(request(method="GET", host="app.example", origin="https://evil.example"))

    def test_the_stripe_webhook_is_exempt(self):
        assert not is_cross_site(request(path="/stripe/webhook", host="app.example", origin="https://api.stripe.com"))

    def test_the_configured_public_address_is_also_accepted(self, monkeypatch):
        monkeypatch.setattr(config, "APP_BASE_URL", "https://public.example")
        assert not is_cross_site(request(host="internal:10000", origin="https://public.example"))


class TestSafeNext:
    @pytest.mark.parametrize("bad", ["https://evil.example", "//evil.example", "/\\evil.example", "javascript:alert(1)", "evil.example", "/a\r\nb", "", None])
    def test_only_a_path_on_this_site_is_followed(self, bad):
        assert safe_next(bad) == "/web/dashboard"

    def test_an_ordinary_path_is_kept(self):
        assert safe_next("/web/invoices/3?x=1") == "/web/invoices/3?x=1"


def test_the_source_address_is_the_forwarded_one_behind_a_proxy():
    r = SimpleNamespace(headers={"x-forwarded-for": "5.5.5.5, 10.0.0.1"}, client=SimpleNamespace(host="10.0.0.1"))
    assert client_address(r) == "5.5.5.5"


class TestSessionsAreBoundToThePassword:
    def test_the_same_password_verifies_and_a_changed_one_does_not(self):
        token = create_session_token(7, "hash-A")
        assert verify_session_token(token, "hash-A") == 7
        assert verify_session_token(token, "hash-B") is None
        assert claimed_user_id(token) == 7

    def test_a_nonsense_token_claims_nobody(self):
        assert claimed_user_id("abc.def") is None and claimed_user_id("") is None
