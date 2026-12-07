"""
User management and API keys: the rules, tested without the web layer.
"""

import pytest

from app.core import config
from app.models.models import AppliedPassword, ApiKey, Organization, User, UserRole
from app.security import accounts
from app.security.auth import hash_password, verify_password
from app.services import api_key_service, user_service

GOOD = "a-good-long-password"


@pytest.fixture
def people(db_session):
    org = Organization(name="Org")
    db_session.add(org)
    db_session.commit()
    owner = User(organization_id=org.id, email=accounts.OWNER_EMAIL, role=UserRole.owner, password_hash=hash_password("current-password-1"))
    db_session.add(owner)
    db_session.commit()
    return db_session, org, owner


def code_of(call):
    with pytest.raises(user_service.UserError) as e:
        call()
    return e.value.code


class TestPasswords:
    def test_changing_your_own(self, people):
        db, _, owner = people
        user_service.change_own_password(db, owner, "current-password-1", GOOD, GOOD)
        assert verify_password(GOOD, owner.password_hash)

    @pytest.mark.parametrize("current,new,confirm,code", [
        ("wrong", GOOD, GOOD, "wrong_current"),
        ("current-password-1", GOOD, GOOD + "x", "mismatch"),
        ("current-password-1", "short", "short", "too_short"),
        ("current-password-1", "owner-demo-pass123", "owner-demo-pass123", "published"),
    ])
    def test_the_rules(self, people, current, new, confirm, code):
        db, _, owner = people
        assert code_of(lambda: user_service.change_own_password(db, owner, current, new, confirm)) == code
        assert verify_password("current-password-1", owner.password_hash)


class TestUsers:
    def test_adding_one(self, people):
        db, org, _ = people
        user = user_service.create_user(db, org.id, " New@Example.com ", "bookkeeper", GOOD)
        assert (user.email, user.role) == ("new@example.com", UserRole.bookkeeper)

    @pytest.mark.parametrize("email,role,password,code", [
        ("not-an-email", "bookkeeper", GOOD, "bad_email"),
        ("x@example.com", "admin", GOOD, "bad_role"),
        ("x@example.com", "owner", "short", "too_short"),
        (accounts.OWNER_EMAIL, "owner", GOOD, "email_taken"),
    ])
    def test_refusals(self, people, email, role, password, code):
        db, org, _ = people
        assert code_of(lambda: user_service.create_user(db, org.id, email, role, password)) == code

    def test_you_cannot_remove_yourself_or_the_last_owner(self, people):
        db, org, owner = people
        assert code_of(lambda: user_service.delete_user(db, owner, owner)) == "self"
        helper = user_service.create_user(db, org.id, "h@example.com", "bookkeeper", GOOD)
        assert code_of(lambda: user_service.delete_user(db, helper, owner)) == "last_owner"

    def test_removing_a_user_revokes_the_keys_they_made(self, people):
        db, org, owner = people
        second = user_service.create_user(db, org.id, "o2@example.com", "owner", GOOD)
        _, secret = api_key_service.create_key(db, org.id, "sync", second.email)
        user_service.delete_user(db, owner, second)
        assert api_key_service.authenticate(db, secret) is None


class TestKeys:
    def test_only_a_hash_is_stored_and_the_key_works(self, people):
        db, org, owner = people
        row, secret = api_key_service.create_key(db, org.id, "sync", owner.email)
        assert secret.startswith("iq_") and len(secret) > 40
        stored = db.query(ApiKey).one()
        assert secret not in (stored.key_hash, stored.prefix) and stored.prefix == secret[:10]
        principal = api_key_service.authenticate(db, secret)
        assert (principal.email, principal.role, principal.organization_id) == ("api-key:sync", UserRole.bookkeeper, org.id)
        assert stored.last_used_at is not None

    def test_wrong_revoked_and_foreign_looking_keys_do_not(self, people):
        db, org, owner = people
        row, secret = api_key_service.create_key(db, org.id, "sync", owner.email)
        assert api_key_service.authenticate(db, secret + "x") is None
        assert api_key_service.authenticate(db, "sk_live_something") is None
        api_key_service.revoke(db, row)
        assert api_key_service.authenticate(db, secret) is None


def test_a_password_changed_in_the_app_is_not_reverted_by_a_restart(people, monkeypatch):
    """OWNER_PASSWORD is applied when its value CHANGES - not on every start."""
    db, _, owner = people
    monkeypatch.setattr(config, "BOOKKEEPER_PASSWORD", "")
    monkeypatch.setattr(config, "OWNER_PASSWORD", "from-the-environment-1")
    assert accounts.apply_configured_passwords(db) == [owner.email]
    user_service.change_own_password(db, owner, "from-the-environment-1", GOOD, GOOD)

    assert accounts.apply_configured_passwords(db) == []          # a restart with the same setting
    assert verify_password(GOOD, owner.password_hash)

    monkeypatch.setattr(config, "OWNER_PASSWORD", "from-the-environment-2")   # but a new value does take over
    assert accounts.apply_configured_passwords(db) == [owner.email]
    assert db.query(AppliedPassword).count() == 1


def test_a_setting_that_already_matches_is_just_remembered(people, monkeypatch):
    """The first start after this feature, on a site whose password already is the configured one."""
    db, _, owner = people
    monkeypatch.setattr(config, "BOOKKEEPER_PASSWORD", "")
    monkeypatch.setattr(config, "OWNER_PASSWORD", "current-password-1")
    before = owner.password_hash
    assert accounts.apply_configured_passwords(db) == []
    assert owner.password_hash == before and db.query(AppliedPassword).count() == 1
