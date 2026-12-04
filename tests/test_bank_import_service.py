"""
Tests for bank_import_service - CSV parsing and de-duplication.
Deterministic, no LLM.
"""

from datetime import date
from decimal import Decimal

from app.models.models import BankTransaction, Organization
from app.services import bank_import_service


def rows(db_session, org):
    return db_session.query(BankTransaction).filter(BankTransaction.organization_id == org.id).all()


def test_imports_rows_and_defaults_currency_to_usd(db_session, org):
    csv_text = "date,description,amount\n2026-02-01,Vendor payment,-250.00\n2026-02-02,Customer receipt,400\n"

    result = bank_import_service.import_bank_csv(db_session, org.id, csv_text)

    assert (result.created, result.skipped_duplicate, result.skipped_invalid) == (2, 0, 0)
    stored = {t.description: t for t in rows(db_session, org)}
    assert stored["Vendor payment"].amount == Decimal("-250.00")
    assert stored["Customer receipt"].amount == Decimal("400.00")
    assert {t.currency for t in stored.values()} == {"USD"}


def test_currency_column_is_honoured_and_normalised(db_session, org):
    csv_text = "date,description,amount,currency\n2026-02-01,EU supplier,-100.00,eur\n2026-02-01,US supplier,-100.00,USD\n"

    bank_import_service.import_bank_csv(db_session, org.id, csv_text)

    assert {t.description: t.currency for t in rows(db_session, org)} == {"EU supplier": "EUR", "US supplier": "USD"}


def test_malformed_rows_are_skipped_and_counted(db_session, org):
    csv_text = (
        "date,description,amount,currency\n"
        "2026-02-01,Good row,-10.00,USD\n"
        "not-a-date,Bad date,-10.00,USD\n"
        "2026-02-03,Bad amount,abc,USD\n"
        "2026-02-04,Bad currency,-10.00,DOLLARS\n"
        "2026-02-05,Numeric currency,-10.00,123\n"
    )

    result = bank_import_service.import_bank_csv(db_session, org.id, csv_text)

    assert (result.created, result.skipped_invalid) == (1, 4)
    assert [t.description for t in rows(db_session, org)] == ["Good row"]


def test_missing_description_gets_a_placeholder(db_session, org):
    bank_import_service.import_bank_csv(db_session, org.id, "date,description,amount\n2026-02-01,,-5.00\n")
    assert rows(db_session, org)[0].description == "(no description)"


def test_reuploading_the_same_file_creates_nothing_new(db_session, org):
    csv_text = "date,description,amount\n2026-02-01,Vendor payment,-250.00\n2026-02-02,Customer receipt,400.00\n"
    bank_import_service.import_bank_csv(db_session, org.id, csv_text)

    again = bank_import_service.import_bank_csv(db_session, org.id, csv_text)

    assert (again.created, again.skipped_duplicate) == (0, 2)
    assert len(rows(db_session, org)) == 2


def test_two_genuinely_identical_payments_in_one_file_are_both_kept(db_session, org):
    """Two identical 25.00 debits on the same day really can happen; a
    naive "skip if it already exists" rule would silently lose one."""
    csv_text = "date,description,amount\n2026-02-01,Coffee supplier,-25.00\n2026-02-01,Coffee supplier,-25.00\n"

    result = bank_import_service.import_bank_csv(db_session, org.id, csv_text)

    assert (result.created, result.skipped_duplicate) == (2, 0)


def test_a_later_file_with_one_extra_identical_row_imports_only_the_extra(db_session, org):
    one = "date,description,amount\n2026-02-01,Coffee supplier,-25.00\n"
    two = "date,description,amount\n2026-02-01,Coffee supplier,-25.00\n2026-02-01,Coffee supplier,-25.00\n"
    bank_import_service.import_bank_csv(db_session, org.id, one)

    result = bank_import_service.import_bank_csv(db_session, org.id, two)

    assert (result.created, result.skipped_duplicate) == (1, 1)
    assert len(rows(db_session, org)) == 2


def test_same_amount_in_a_different_currency_is_not_a_duplicate(db_session, org):
    bank_import_service.import_bank_csv(db_session, org.id, "date,description,amount,currency\n2026-02-01,Pay,-100.00,USD\n")

    result = bank_import_service.import_bank_csv(db_session, org.id, "date,description,amount,currency\n2026-02-01,Pay,-100.00,EUR\n")

    assert result.created == 1


def test_duplicates_are_only_checked_within_the_same_organization(db_session, org):
    other = Organization(name="Other Co.")
    db_session.add(other)
    db_session.commit()
    csv_text = "date,description,amount\n2026-02-01,Vendor payment,-250.00\n"
    bank_import_service.import_bank_csv(db_session, other.id, csv_text)

    result = bank_import_service.import_bank_csv(db_session, org.id, csv_text)

    assert result.created == 1
    assert len(rows(db_session, org)) == 1


def test_amount_is_rounded_to_cents_before_comparing(db_session, org):
    bank_import_service.import_bank_csv(db_session, org.id, "date,description,amount\n2026-02-01,Pay,-10.5\n")

    result = bank_import_service.import_bank_csv(db_session, org.id, "date,description,amount\n2026-02-01,Pay,-10.50\n")

    assert (result.created, result.skipped_duplicate) == (0, 1)


def test_empty_or_headers_only_file_is_harmless(db_session, org):
    assert bank_import_service.import_bank_csv(db_session, org.id, "").created == 0
    assert bank_import_service.import_bank_csv(db_session, org.id, "date,description,amount\n").created == 0
