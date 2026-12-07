"""
The seeded logins' passwords are published in this repository, so a public
deployment replaces them from the environment. The case that matters is a live
database that ALREADY has these users.
"""

import logging

import pytest
from sqlalchemy.orm import sessionmaker

from app.core import config
from app.models.models import AuditLog, Organization, User, UserRole
from app.security import accounts
from app.security.auth import hash_password, verify_password

NEW = "a-long-new-owner-password"
NEW_BK = "a-long-new-bookkeeper-password"


@pytest.fixture
def seeded(db_session):
    """A database as the app seeded it: both users on the published passwords."""
    org = Organization(name="Org")
    db_session.add(org)
    db_session.commit()
    for email, role in ((accounts.OWNER_EMAIL, UserRole.owner), (accounts.BOOKKEEPER_EMAIL, UserRole.bookkeeper)):
        db_session.add(User(organization_id=org.id, email=email, role=role, password_hash=hash_password(accounts.PUBLISHED_PASSWORDS[email])))
    db_session.commit()
    return db_session


@pytest.fixture(autouse=True)
def nothing_configured(monkeypatch):
    monkeypatch.setattr(config, "OWNER_PASSWORD", "")
    monkeypatch.setattr(config, "BOOKKEEPER_PASSWORD", "")


def hash_of(db, email):
    return db.query(User).filter(User.email == email).one().password_hash


def test_it_replaces_the_password_of_a_user_that_already_exists(seeded, monkeypatch):
    monkeypatch.setattr(config, "OWNER_PASSWORD", NEW)

    assert accounts.apply_configured_passwords(seeded) == [accounts.OWNER_EMAIL]

    assert verify_password(NEW, hash_of(seeded, accounts.OWNER_EMAIL))
    assert not verify_password(accounts.PUBLISHED_PASSWORDS[accounts.OWNER_EMAIL], hash_of(seeded, accounts.OWNER_EMAIL))
    row = seeded.query(AuditLog).filter(AuditLog.action == "password_set_from_environment").one()
    assert row.performed_by == "system" and row.details_json is None


def test_each_account_has_its_own_setting(seeded, monkeypatch):
    monkeypatch.setattr(config, "BOOKKEEPER_PASSWORD", NEW_BK)
    assert accounts.apply_configured_passwords(seeded) == [accounts.BOOKKEEPER_EMAIL]
    assert accounts.accounts_using_published_password(seeded) == [accounts.OWNER_EMAIL]


def test_restarting_with_the_same_value_writes_nothing(seeded, monkeypatch):
    monkeypatch.setattr(config, "OWNER_PASSWORD", NEW)
    accounts.apply_configured_passwords(seeded)
    first = hash_of(seeded, accounts.OWNER_EMAIL)

    assert accounts.apply_configured_passwords(seeded) == []

    assert hash_of(seeded, accounts.OWNER_EMAIL) == first
    assert seeded.query(AuditLog).count() == 1


def test_a_later_new_value_replaces_the_previous_one(seeded, monkeypatch):
    monkeypatch.setattr(config, "OWNER_PASSWORD", NEW)
    accounts.apply_configured_passwords(seeded)
    monkeypatch.setattr(config, "OWNER_PASSWORD", NEW + "-rotated")
    assert accounts.apply_configured_passwords(seeded) == [accounts.OWNER_EMAIL]
    assert verify_password(NEW + "-rotated", hash_of(seeded, accounts.OWNER_EMAIL))


def test_unset_changes_nothing(seeded):
    before = hash_of(seeded, accounts.OWNER_EMAIL)
    assert accounts.apply_configured_passwords(seeded) == []
    assert hash_of(seeded, accounts.OWNER_EMAIL) == before


@pytest.mark.parametrize("bad", ["short", "elevenchars", "owner-demo-pass123", "bookkeeper-demo-pass123"])
def test_a_weak_or_published_value_is_ignored_loudly(seeded, monkeypatch, caplog, bad):
    monkeypatch.setattr(config, "OWNER_PASSWORD", bad)
    before = hash_of(seeded, accounts.OWNER_EMAIL)
    with caplog.at_level(logging.ERROR):
        assert accounts.apply_configured_passwords(seeded) == []
    assert hash_of(seeded, accounts.OWNER_EMAIL) == before
    assert "OWNER_PASSWORD was ignored" in caplog.text


def test_the_password_is_never_written_to_the_log(seeded, monkeypatch, caplog):
    monkeypatch.setattr(config, "OWNER_PASSWORD", NEW)
    monkeypatch.setattr(config, "BOOKKEEPER_PASSWORD", "short-one")
    with caplog.at_level(logging.DEBUG):
        accounts.apply_configured_passwords(seeded)
    assert NEW not in caplog.text and "short-one" not in caplog.text


def test_a_database_without_that_user_is_left_alone(db_session, monkeypatch):
    monkeypatch.setattr(config, "OWNER_PASSWORD", NEW)
    assert accounts.apply_configured_passwords(db_session) == []
    assert db_session.query(User).count() == 0


def test_it_reports_which_accounts_still_use_a_published_password(seeded, monkeypatch):
    assert accounts.accounts_using_published_password(seeded) == sorted([accounts.OWNER_EMAIL, accounts.BOOKKEEPER_EMAIL])
    monkeypatch.setattr(config, "OWNER_PASSWORD", NEW)
    monkeypatch.setattr(config, "BOOKKEEPER_PASSWORD", NEW_BK)
    accounts.apply_configured_passwords(seeded)
    assert accounts.accounts_using_published_password(seeded) == []


def test_app_startup_applies_it_even_on_a_brand_new_database(db_session, monkeypatch):
    """The real wiring: startup seeds the demo users, then replaces their passwords before serving anything."""
    import app.main as main
    monkeypatch.setattr(main, "init_db", lambda: None)
    monkeypatch.setattr(main, "ensure_runtime_directories", lambda: None)
    monkeypatch.setattr(main, "SessionLocal", sessionmaker(bind=db_session.get_bind()))
    monkeypatch.setattr(config, "OWNER_PASSWORD", NEW)

    main.on_startup()

    assert verify_password(NEW, hash_of(db_session, accounts.OWNER_EMAIL))
