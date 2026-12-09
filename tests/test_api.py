"""
True integration tests through the real FastAPI app via TestClient -
actual HTTP requests, actual routing, actual response_model
validation. The database dependency is overridden to a fresh
in-memory DB per test; ollama.chat is mocked so these run fast.
"""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database.session import Base, get_db
from app.main import app
from app.models.models import Organization, Vendor, User, UserRole
from app.security.auth import hash_password

OWNER_EMAIL, OWNER_PASSWORD = "owner@test.example", "owner-pass-123"
BOOKKEEPER_EMAIL, BOOKKEEPER_PASSWORD = "bookkeeper@test.example", "bookkeeper-pass-123"

_API_PREFIXES = ("/invoices", "/customers", "/vendors")


class ApiTestClient(TestClient):
    """The JSON API requires a login (same session cookie as the web UI).
    Most of this file exercises what the API DOES, not that it is gated,
    so by default a call to an API path with no session yet signs in as the
    owner first - exactly what a real client has to do. A test that is about
    the gate itself sets client.auto_login = False, and a test that signs
    in as someone else (a bookkeeper) keeps that session."""

    auto_login = True

    def request(self, method, url, *args, **kwargs):
        path = str(url).split("?")[0]
        if self.auto_login and path.startswith(_API_PREFIXES) and "session" not in self.cookies:
            super().request("POST", "/web/login", data={"email": OWNER_EMAIL, "password": OWNER_PASSWORD, "next": "/web/dashboard"}, follow_redirects=False)
        return super().request(method, url, *args, **kwargs)


@pytest.fixture
def client(monkeypatch):
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    TestSessionLocal = sessionmaker(bind=engine)

    def override_get_db():
        db = TestSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    # Seed org id=1, since routers hardcode DEFAULT_ORG_ID = 1
    db = TestSessionLocal()
    db.add(Organization(id=1, name="Test Org"))
    db.add(Vendor(id=1, organization_id=1, name="Test Vendor", email="v@test.example"))
    db.add(User(organization_id=1, email=OWNER_EMAIL, password_hash=hash_password(OWNER_PASSWORD), role=UserRole.owner))
    db.add(User(organization_id=1, email=BOOKKEEPER_EMAIL, password_hash=hash_password(BOOKKEEPER_PASSWORD), role=UserRole.bookkeeper))
    db.commit()
    db.close()

    def _fake_chat(model, messages, format=None, options=None, stream=False):
        import json
        if stream:
            return iter([{"message": {"content": "mocked "}}, {"message": {"content": "stream"}}])
        if format is not None:
            props = format.get("properties", {})
            fake = {}
            for name, spec in props.items():
                t = spec.get("type")
                fake[name] = "" if t == "string" else 0 if t in ("number", "integer") else False if t == "boolean" else [] if t == "array" else None
            return {"message": {"content": json.dumps(fake)}}
        return {"message": {"content": "mocked"}}

    import ollama
    monkeypatch.setattr(ollama, "chat", _fake_chat)

    with ApiTestClient(app) as c:
        c.session_factory = TestSessionLocal  # lets tests inspect DB state the API doesn't return directly
        yield c

    app.dependency_overrides.clear()


def test_health_check(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_root_redirects_to_dashboard(client):
    resp = client.get("/", follow_redirects=False)
    assert resp.status_code in (302, 307)
    assert "/web/dashboard" in resp.headers["location"]


def test_create_and_get_invoice(client):
    payload = {
        "direction": "incoming", "invoice_number": "API-1", "vendor_id": 1,
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 5, "discount": 0, "currency": "USD",
        "items": [{"description": "Item A", "quantity": 2, "unit_price": 10}],
    }
    create_resp = client.post("/invoices", json=payload)
    assert create_resp.status_code == 201
    body = create_resp.json()
    assert body["subtotal"] == "20.00"
    assert body["total"] == "25.00"

    get_resp = client.get(f"/invoices/{body['id']}")
    assert get_resp.status_code == 200
    assert get_resp.json()["invoice_number"] == "API-1"


def test_create_invoice_validation_error_returns_422(client):
    payload = {
        "direction": "incoming", "invoice_number": "BAD-1", "vendor_id": 1,
        "invoice_date": "2026-01-10", "due_date": "2026-01-01",  # due before invoice date
        "tax": 0, "discount": 0, "currency": "USD",
        "items": [{"description": "Item A", "quantity": 1, "unit_price": 10}],
    }
    resp = client.post("/invoices", json=payload)
    assert resp.status_code == 422
    assert "Due date" in resp.json()["detail"]


def test_get_nonexistent_invoice_returns_404(client):
    resp = client.get("/invoices/9999")
    assert resp.status_code == 404


def test_list_invoices_filters_by_direction(client):
    for i in range(2):
        client.post("/invoices", json={
            "direction": "incoming", "invoice_number": f"IN-{i}", "vendor_id": 1,
            "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
            "items": [{"description": "X", "quantity": 1, "unit_price": 5}],
        })
    resp = client.get("/invoices", params={"direction": "incoming"})
    assert resp.status_code == 200
    assert len(resp.json()) == 2


def test_delete_invoice(client):
    create_resp = client.post("/invoices", json={
        "direction": "incoming", "invoice_number": "DEL-1", "vendor_id": 1,
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
        "items": [{"description": "X", "quantity": 1, "unit_price": 5}],
    })
    invoice_id = create_resp.json()["id"]
    del_resp = client.delete(f"/invoices/{invoice_id}")
    assert del_resp.status_code == 204
    assert client.get(f"/invoices/{invoice_id}").status_code == 404


def _login(client, email, password):
    return client.post(
        "/web/login", data={"email": email, "password": password, "next": "/web/dashboard"}, follow_redirects=False
    )


def test_dashboard_requires_login(client):
    resp = client.get("/web/dashboard", follow_redirects=False)
    assert resp.status_code == 303
    assert "/web/login" in resp.headers["location"]


def test_login_with_correct_credentials_then_dashboard_loads(client):
    login_resp = _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    assert login_resp.status_code == 303

    resp = client.get("/web/dashboard")
    assert resp.status_code == 200
    assert "Dashboard" in resp.text


def test_login_with_wrong_password_rejected(client):
    resp = _login(client, OWNER_EMAIL, "wrong-password")
    assert resp.status_code == 401
    assert "Invalid" in resp.text

    # and the dashboard should still be inaccessible
    dash_resp = client.get("/web/dashboard", follow_redirects=False)
    assert dash_resp.status_code == 303


def test_logout_clears_session(client):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    assert client.get("/web/dashboard").status_code == 200

    client.get("/web/logout")
    resp = client.get("/web/dashboard", follow_redirects=False)
    assert resp.status_code == 303


def test_owner_can_access_approvals_actions(client):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    # No pending approval to act on, but the route itself should not 403 an owner
    resp = client.post("/web/approvals/9999/approve", follow_redirects=False)
    assert resp.status_code == 303  # redirects back to /web/approvals either way


def test_bookkeeper_cannot_access_approvals_actions(client):
    _login(client, BOOKKEEPER_EMAIL, BOOKKEEPER_PASSWORD)
    resp = client.post("/web/approvals/9999/approve")
    assert resp.status_code == 403


def test_approvals_page_hides_approve_reject_buttons_for_bookkeeper(client, mock_ollama_chat):
    """Real gap found live: the buttons rendered for a bookkeeper even
    though clicking one would 403 server-side (already covered by
    test_bookkeeper_cannot_access_approvals_actions above) - confusing,
    not a security hole. The page should only ever offer an action a
    role can actually take."""
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    payload = {
        "direction": "incoming", "invoice_number": "RBAC-UI-1", "vendor_id": 1,
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
        "items": [{"description": "Item A", "quantity": 1, "unit_price": 10}],
    }
    invoice_id = client.post("/invoices", json=payload).json()["id"]
    client.post(f"/web/invoices/{invoice_id}/draft-reminder")

    _login(client, BOOKKEEPER_EMAIL, BOOKKEEPER_PASSWORD)
    bookkeeper_page = client.get("/web/approvals").text
    assert "Only an owner can approve or reject" in bookkeeper_page
    assert "/approve" not in bookkeeper_page
    assert "/reject" not in bookkeeper_page

    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    owner_page = client.get("/web/approvals").text
    assert "✅ Approve" in owner_page
    assert "❌ Reject" in owner_page


def test_creating_invoice_via_web_ui_writes_audit_log(client):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    resp = client.post("/web/invoices/new", data={
        "direction": "incoming", "invoice_number": "AUDIT-1", "vendor_id": "1",
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": "0", "discount": "0", "currency": "USD",
        "item_description_0": "Widget", "item_quantity_0": "1", "item_unit_price_0": "10",
    }, follow_redirects=False)
    assert resp.status_code == 303

    from app.models.models import AuditLog
    db = client.session_factory()
    try:
        entry = db.query(AuditLog).filter(AuditLog.entity_type == "invoice", AuditLog.action == "create").first()
        assert entry is not None
        assert entry.performed_by == OWNER_EMAIL
    finally:
        db.close()


def test_bulk_mark_paid_marks_selected_invoices_and_skips_unselected(client):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)

    ids = []
    for n in ("BULK-1", "BULK-2", "BULK-3"):
        resp = client.post("/invoices", json={
            "direction": "incoming", "invoice_number": n, "vendor_id": 1,
            "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
            "items": [{"description": "X", "quantity": 1, "unit_price": 5}],
        })
        ids.append(resp.json()["id"])

    resp = client.post(
        "/web/invoices/bulk-mark-paid",
        data={"invoice_ids": [str(ids[0]), str(ids[1])]},
        follow_redirects=False,
    )
    assert resp.status_code == 303

    marked = client.get(f"/invoices/{ids[0]}").json()
    also_marked = client.get(f"/invoices/{ids[1]}").json()
    untouched = client.get(f"/invoices/{ids[2]}").json()
    assert marked["payment_status"] == "paid"
    assert also_marked["payment_status"] == "paid"
    assert untouched["payment_status"] == "unpaid"


def test_owner_can_override_invoice_status_back_and_forth(client):
    """Regression test for a real gap: invoice_status was write-once
    outside of creation - the Approvals page can only decide a request
    once, and there was no other way to change it back. An owner should
    be able to move an invoice between any status, in either direction."""
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    resp = client.post("/invoices", json={
        "direction": "incoming", "invoice_number": "OVERRIDE-1", "vendor_id": 1,
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
        "items": [{"description": "X", "quantity": 1, "unit_price": 5}],
    })
    invoice_id = resp.json()["id"]
    assert resp.json()["invoice_status"] == "validated"

    resp = client.post(f"/web/invoices/{invoice_id}/override-status", data={"new_status": "rejected"}, follow_redirects=False)
    assert resp.status_code == 303
    assert client.get(f"/invoices/{invoice_id}").json()["invoice_status"] == "rejected"

    # And back again - this is the actual gap being fixed, not just a one-way change
    resp = client.post(f"/web/invoices/{invoice_id}/override-status", data={"new_status": "validated"}, follow_redirects=False)
    assert resp.status_code == 303
    assert client.get(f"/invoices/{invoice_id}").json()["invoice_status"] == "validated"

    from app.models.models import AuditLog
    db = client.session_factory()
    try:
        entry = db.query(AuditLog).filter(AuditLog.entity_type == "invoice", AuditLog.action == "status_override").first()
        assert entry is not None
        assert entry.performed_by == OWNER_EMAIL
    finally:
        db.close()


def test_bookkeeper_cannot_override_invoice_status(client):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    resp = client.post("/invoices", json={
        "direction": "incoming", "invoice_number": "OVERRIDE-2", "vendor_id": 1,
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
        "items": [{"description": "X", "quantity": 1, "unit_price": 5}],
    })
    invoice_id = resp.json()["id"]

    _login(client, BOOKKEEPER_EMAIL, BOOKKEEPER_PASSWORD)
    resp = client.post(f"/web/invoices/{invoice_id}/override-status", data={"new_status": "rejected"})
    assert resp.status_code == 403
    assert client.get(f"/invoices/{invoice_id}").json()["invoice_status"] == "validated"


def test_invoice_detail_page_renders_with_communication_and_shows_full_body(client, mock_ollama_chat):
    """Regression test for a real Jinja TemplateSyntaxError (mismatched
    {% if %}/{% endif %} left over from an edit) that made this exact page
    return a 500 for any invoice with at least one drafted communication -
    every other test happened to create invoices without ever GETting
    this page with comms present, so 89 passing tests missed it entirely.
    Also covers the actual gap reported live: the invoice detail page
    used to show only a communication's status/subject/date, never the
    body - you had to leave the page to read what was actually drafted."""
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    resp = client.post("/invoices", json={
        "direction": "incoming", "invoice_number": "COMM-DETAIL-1", "vendor_id": 1,
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
        "items": [{"description": "X", "quantity": 1, "unit_price": 5}],
    })
    invoice_id = resp.json()["id"]

    draft_resp = client.post(f"/web/invoices/{invoice_id}/draft-reminder", follow_redirects=False)
    assert draft_resp.status_code == 303

    detail_resp = client.get(f"/web/invoices/{invoice_id}")
    assert detail_resp.status_code == 200

    from app.models.models import Communication
    db = client.session_factory()
    try:
        comm = db.query(Communication).filter(Communication.invoice_id == invoice_id).first()
        assert comm is not None
        assert comm.body in detail_resp.text  # full content visible on the page itself, not just a summary row
    finally:
        db.close()


def test_owner_can_edit_a_draft_communication_before_approval(client, mock_ollama_chat):
    """Requested directly after the visibility fix: viewing a draft's
    content isn't enough - a typo or wording issue should be fixable
    before it goes to Approvals, without regenerating the whole draft."""
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    resp = client.post("/invoices", json={
        "direction": "incoming", "invoice_number": "COMM-EDIT-1", "vendor_id": 1,
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
        "items": [{"description": "X", "quantity": 1, "unit_price": 5}],
    })
    invoice_id = resp.json()["id"]
    client.post(f"/web/invoices/{invoice_id}/draft-reminder")

    from app.models.models import Communication
    db = client.session_factory()
    try:
        comm = db.query(Communication).filter(Communication.invoice_id == invoice_id).first()
        comm_id = comm.id
    finally:
        db.close()

    edit_resp = client.post(
        f"/web/invoices/{invoice_id}/communications/{comm_id}/edit",
        data={"subject": "Edited subject line", "body": "Edited body text."},
        follow_redirects=False,
    )
    assert edit_resp.status_code == 303

    db = client.session_factory()
    try:
        comm = db.get(Communication, comm_id)
        assert comm.subject == "Edited subject line"
        assert comm.body == "Edited body text."
    finally:
        db.close()

    from app.models.models import AuditLog
    db = client.session_factory()
    try:
        entry = db.query(AuditLog).filter(AuditLog.entity_type == "communication", AuditLog.action == "edit").first()
        assert entry is not None
        assert entry.performed_by == OWNER_EMAIL
    finally:
        db.close()


def test_editing_a_sent_communication_is_a_no_op(client, mock_ollama_chat):
    """A sent/rejected message is a historical record - editing it after
    the fact would let someone quietly rewrite what was already approved
    and (simulated-)sent, which defeats the point of the approval gate."""
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    resp = client.post("/invoices", json={
        "direction": "incoming", "invoice_number": "COMM-EDIT-2", "vendor_id": 1,
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
        "items": [{"description": "X", "quantity": 1, "unit_price": 5}],
    })
    invoice_id = resp.json()["id"]
    client.post(f"/web/invoices/{invoice_id}/draft-reminder")

    from app.models.models import Communication, ApprovalRequest
    db = client.session_factory()
    try:
        comm = db.query(Communication).filter(Communication.invoice_id == invoice_id).first()
        comm_id = comm.id
        original_body = comm.body
        approval = db.query(ApprovalRequest).filter(
            ApprovalRequest.type == "send_communication", ApprovalRequest.related_id == comm_id
        ).first()
        approval_id = approval.id
    finally:
        db.close()

    client.post(f"/web/approvals/{approval_id}/approve")

    client.post(
        f"/web/invoices/{invoice_id}/communications/{comm_id}/edit",
        data={"subject": "Should not apply", "body": "Should not apply."},
    )

    db = client.session_factory()
    try:
        comm = db.get(Communication, comm_id)
        assert comm.status == "sent"
        assert comm.body == original_body
    finally:
        db.close()


def test_create_vendor_via_web_ui_and_view_detail_page(client):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    resp = client.post("/web/vendors", data={"name": "New Vendor Co.", "email": "nv@test.example"}, follow_redirects=False)
    assert resp.status_code == 303

    list_resp = client.get("/web/vendors")
    assert "New Vendor Co." in list_resp.text

    from app.models.models import Vendor
    db = client.session_factory()
    try:
        vendor = db.query(Vendor).filter(Vendor.name == "New Vendor Co.").first()
        assert vendor is not None
    finally:
        db.close()

    detail_resp = client.get(f"/web/vendors/{vendor.id}")
    assert detail_resp.status_code == 200
    assert "New Vendor Co." in detail_resp.text

    from app.models.models import AuditLog
    db = client.session_factory()
    try:
        entry = db.query(AuditLog).filter(AuditLog.entity_type == "vendor", AuditLog.action == "create").first()
        assert entry is not None
    finally:
        db.close()


def test_create_customer_via_web_ui_and_view_detail_page(client):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    resp = client.post("/web/customers", data={"name": "New Customer LLC"}, follow_redirects=False)
    assert resp.status_code == 303

    from app.models.models import Customer
    db = client.session_factory()
    try:
        customer = db.query(Customer).filter(Customer.name == "New Customer LLC").first()
        assert customer is not None
    finally:
        db.close()

    detail_resp = client.get(f"/web/customers/{customer.id}")
    assert detail_resp.status_code == 200
    assert "New Customer LLC" in detail_resp.text


def test_audit_log_page_lists_entries_and_filters_by_entity_type(client):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    client.post("/web/vendors", data={"name": "Audit Test Vendor"})

    resp = client.get("/web/audit-log")
    assert resp.status_code == 200
    assert "Audit Test Vendor" in resp.text or "vendor" in resp.text

    filtered = client.get("/web/audit-log", params={"entity_type": "vendor"})
    assert filtered.status_code == 200

    filtered_out = client.get("/web/audit-log", params={"entity_type": "communication"})
    assert "Audit Test Vendor" not in filtered_out.text


def test_source_pdf_is_served_when_linked_and_present(client):
    """Regression test for a real gap: the Upload flow saved every PDF
    to disk but never recorded where, so nothing could find it again.
    This proves the fix end-to-end - link a filename to an invoice at
    creation, then confirm the invoice actually serves that file back."""
    from app.core.config import UPLOAD_DIR

    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    fake_pdf = UPLOAD_DIR / ("a" * 32 + ".pdf")
    fake_pdf.write_bytes(b"%PDF-1.4 fake content for testing")
    try:
        resp = client.post("/invoices", json={
            "direction": "incoming", "invoice_number": "PDF-LINK-1", "vendor_id": 1,
            "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
            "items": [{"description": "X", "quantity": 1, "unit_price": 5}],
            "source_pdf_filename": "a" * 32 + ".pdf",
        })
        invoice_id = resp.json()["id"]
        assert resp.json()["source_pdf_filename"] == "a" * 32 + ".pdf"

        pdf_resp = client.get(f"/web/invoices/{invoice_id}/source-pdf")
        assert pdf_resp.status_code == 200
        assert pdf_resp.headers["content-type"] == "application/pdf"
        assert pdf_resp.content == b"%PDF-1.4 fake content for testing"
    finally:
        fake_pdf.unlink(missing_ok=True)


def test_source_pdf_returns_404_when_no_pdf_linked(client):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    resp = client.post("/invoices", json={
        "direction": "incoming", "invoice_number": "NO-PDF-1", "vendor_id": 1,
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
        "items": [{"description": "X", "quantity": 1, "unit_price": 5}],
    })
    invoice_id = resp.json()["id"]
    assert resp.json()["source_pdf_filename"] is None

    pdf_resp = client.get(f"/web/invoices/{invoice_id}/source-pdf")
    assert pdf_resp.status_code == 404
    assert "No original document" in pdf_resp.json()["detail"]


def test_source_pdf_returns_clear_404_when_linked_but_file_missing_from_disk(client):
    """The exact scenario this fix documents rather than hides: a cloud
    redeploy wipes the ephemeral disk, but the database record (and the
    rest of the invoice) survives untouched. This should read as a clear
    message, not a crash or a broken-looking link."""
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    resp = client.post("/invoices", json={
        "direction": "incoming", "invoice_number": "MISSING-PDF-1", "vendor_id": 1,
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
        "items": [{"description": "X", "quantity": 1, "unit_price": 5}],
        "source_pdf_filename": "b" * 32 + ".pdf",
    })
    invoice_id = resp.json()["id"]

    pdf_resp = client.get(f"/web/invoices/{invoice_id}/source-pdf")
    assert pdf_resp.status_code == 404
    assert "no longer stored" in pdf_resp.json()["detail"]


def test_view_nonexistent_invoice_returns_404_not_500(client):
    """The real bug: this route used to fall through and try to render
    invoice_form.html for invoice=None anyway - that template's JS block
    always references suggested_invoice_number, which this route never
    provided, and Jinja's Undefined sentinel hit |tojson and raised a raw
    500 instead of a clean not-found response."""
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    resp = client.get("/web/invoices/999999")
    assert resp.status_code == 404
    assert "not found" in resp.json()["detail"].lower()


def test_view_deleted_invoice_returns_404_not_500(client):
    """Same bug, the actual reported path: view a real invoice's page
    after it's been deleted (e.g. a stale bookmark or a second tab)."""
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    resp = client.post("/invoices", json={
        "direction": "incoming", "invoice_number": "DELETE-THEN-VIEW-1", "vendor_id": 1,
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
        "items": [{"description": "X", "quantity": 1, "unit_price": 5}],
    })
    invoice_id = resp.json()["id"]

    client.post(f"/web/invoices/{invoice_id}/delete")
    view_resp = client.get(f"/web/invoices/{invoice_id}")
    assert view_resp.status_code == 404


def test_update_nonexistent_invoice_returns_404_not_500(client):
    """Same class of gap in the sibling POST route: submitting an edit
    for an invoice that's already been deleted must fail cleanly, not
    call update_invoice() with invoice=None."""
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    resp = client.post("/web/invoices/999999", data={
        "direction": "incoming", "invoice_number": "X", "invoice_date": "2026-01-01", "due_date": "2026-01-31",
        "currency": "USD", "tax": "0", "discount": "0",
        "item_description_0": "Widget", "item_quantity_0": "1", "item_unit_price_0": "10",
    })
    assert resp.status_code == 404


def test_export_invoices_csv_contains_real_data_and_respects_filters(client):
    import csv, io

    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    client.post("/invoices", json={
        "direction": "incoming", "invoice_number": "CSV-EXPORT-1", "vendor_id": 1,
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
        "items": [{"description": "Widget", "quantity": 2, "unit_price": 10}],
    })
    client.post("/invoices", json={
        "direction": "outgoing", "invoice_number": "CSV-EXPORT-2", "customer_id": 1,
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
        "items": [{"description": "Service", "quantity": 1, "unit_price": 50}],
    })

    resp = client.get("/web/invoices/export.csv")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/csv")
    assert "attachment" in resp.headers["content-disposition"]

    rows = list(csv.reader(io.StringIO(resp.text)))
    header, data_rows = rows[0], rows[1:]
    assert header[0] == "Invoice Number"
    numbers = [r[0] for r in data_rows]
    assert "CSV-EXPORT-1" in numbers
    assert "CSV-EXPORT-2" in numbers

    # Filtered export should only include the incoming one
    filtered = client.get("/web/invoices/export.csv", params={"direction": "incoming"})
    filtered_rows = list(csv.reader(io.StringIO(filtered.text)))[1:]
    filtered_numbers = [r[0] for r in filtered_rows]
    assert "CSV-EXPORT-1" in filtered_numbers
    assert "CSV-EXPORT-2" not in filtered_numbers


def test_export_general_ledger_csv_breaks_out_by_line_item(client):
    import csv, io

    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    client.post("/invoices", json={
        "direction": "incoming", "invoice_number": "GL-EXPORT-1", "vendor_id": 1,
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
        "items": [
            {"description": "Item A", "quantity": 1, "unit_price": 10},
            {"description": "Item B", "quantity": 2, "unit_price": 5},
        ],
    })

    resp = client.get("/web/invoices/export/general-ledger.csv")
    assert resp.status_code == 200
    rows = list(csv.reader(io.StringIO(resp.text)))
    header, data_rows = rows[0], rows[1:]
    assert header[0] == "Invoice Number"
    assert header[3] == "Line Description"

    gl_rows = [r for r in data_rows if r[0] == "GL-EXPORT-1"]
    assert len(gl_rows) == 2  # one row per line item, not one per invoice
    descriptions = {r[3] for r in gl_rows}
    assert descriptions == {"Item A", "Item B"}


def test_risk_explanation_stream_returns_sse_chunks(client):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    resp = client.post("/invoices", json={
        "direction": "incoming", "invoice_number": "STREAM-1", "vendor_id": 1,
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
        "items": [{"description": "X", "quantity": 1, "unit_price": 5}],
    })
    invoice_id = resp.json()["id"]

    stream_resp = client.get(f"/web/invoices/{invoice_id}/risk-explanation/stream")
    assert stream_resp.status_code == 200
    assert stream_resp.headers["content-type"].startswith("text/event-stream")
    assert "data: mocked" in stream_resp.text
    assert "event: done" in stream_resp.text


def test_payment_narration_stream_returns_sse_chunks(client):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    client.post("/invoices", json={
        "direction": "incoming", "invoice_number": "STREAM-PAY-1", "vendor_id": 1,
        "invoice_date": "2026-01-01", "due_date": "2026-01-05", "tax": 0, "discount": 0, "currency": "USD",
        "items": [{"description": "X", "quantity": 1, "unit_price": 5}],
    })

    stream_resp = client.get("/web/payments/narration/stream")
    assert stream_resp.status_code == 200
    assert stream_resp.headers["content-type"].startswith("text/event-stream")
    assert "event: done" in stream_resp.text


_NEW_INVOICE = {
    "direction": "incoming", "invoice_number": "AUTH-1", "vendor_id": 1,
    "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
    "items": [{"description": "X", "quantity": 1, "unit_price": 5}],
}


@pytest.mark.parametrize("method,path,body", [
    ("get", "/invoices", None), ("get", "/invoices/1", None), ("post", "/invoices", _NEW_INVOICE),
    ("put", "/invoices/1", {"payment_status": "paid"}), ("delete", "/invoices/1", None),
    ("get", "/customers", None), ("get", "/customers/1", None), ("post", "/customers", {"name": "X", "email": "x@x.example"}),
    ("get", "/vendors", None), ("get", "/vendors/1", None), ("post", "/vendors", {"name": "X", "email": "x@x.example"}),
])
def test_every_json_api_route_requires_a_login(client, method, path, body):
    """The QA audit's #1 finding: anonymous requests could list every invoice (public pay tokens
    included) and change payment_status. Now each is a JSON 401 - not a redirect, and no change."""
    client.auto_login = False
    resp = getattr(client, method)(path, **({"json": body} if body is not None else {}), follow_redirects=False)
    assert resp.status_code == 401
    assert resp.headers["content-type"].startswith("application/json")
    assert "Authentication required" in resp.json()["detail"]


def test_an_anonymous_api_call_changes_nothing(client):
    from app.models.models import Invoice
    client.auto_login = False
    client.post("/invoices", json=_NEW_INVOICE)
    client.put("/invoices/1", json={"payment_status": "paid"})
    db = client.session_factory()
    assert db.query(Invoice).count() == 0
    db.close()


def test_a_forged_or_expired_session_is_rejected_by_the_api(client):
    client.auto_login = False
    client.cookies.set("session", "not-a-real-token")
    assert client.get("/invoices").status_code == 401


def test_a_logged_in_user_can_use_the_api(client):
    client.auto_login = False
    _login(client, BOOKKEEPER_EMAIL, BOOKKEEPER_PASSWORD)
    assert client.post("/invoices", json=_NEW_INVOICE).status_code == 201
    assert len(client.get("/invoices").json()) == 1


def test_api_writes_are_audited_with_who_did_them(client):
    from app.models.models import AuditLog
    client.auto_login = False
    _login(client, BOOKKEEPER_EMAIL, BOOKKEEPER_PASSWORD)
    invoice_id = client.post("/invoices", json=_NEW_INVOICE).json()["id"]
    client.put(f"/invoices/{invoice_id}", json={"payment_status": "paid"})
    client.delete(f"/invoices/{invoice_id}")
    db = client.session_factory()
    rows = db.query(AuditLog).filter(AuditLog.entity_type == "invoice", AuditLog.entity_id == invoice_id).order_by(AuditLog.id).all()
    db.close()
    assert [(r.action, r.performed_by) for r in rows] == [
        ("create", BOOKKEEPER_EMAIL), ("update", BOOKKEEPER_EMAIL), ("delete", BOOKKEEPER_EMAIL),
    ]
    assert all('"via": "api"' in r.details_json for r in rows)


def test_a_bookkeeper_cannot_change_review_status_through_the_api(client):
    """The web UI reserves status override for the owner; the API must not be a way around it."""
    client.auto_login = False
    _login(client, BOOKKEEPER_EMAIL, BOOKKEEPER_PASSWORD)
    invoice_id = client.post("/invoices", json=_NEW_INVOICE).json()["id"]
    before = client.get(f"/invoices/{invoice_id}").json()["invoice_status"]
    target = "approved" if before != "approved" else "rejected"

    resp = client.put(f"/invoices/{invoice_id}", json={"invoice_status": target})

    assert resp.status_code == 403
    assert client.get(f"/invoices/{invoice_id}").json()["invoice_status"] == before
    # ...but an ordinary edit is still fine, and re-sending the CURRENT status is not a change
    assert client.put(f"/invoices/{invoice_id}", json={"payment_status": "paid"}).status_code == 200
    assert client.put(f"/invoices/{invoice_id}", json={"invoice_status": before}).status_code == 200


def test_an_owner_can_change_review_status_through_the_api_and_it_is_audited(client):
    from app.models.models import AuditLog
    client.auto_login = False
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    invoice_id = client.post("/invoices", json=_NEW_INVOICE).json()["id"]
    before = client.get(f"/invoices/{invoice_id}").json()["invoice_status"]
    target = "approved" if before != "approved" else "rejected"

    assert client.put(f"/invoices/{invoice_id}", json={"invoice_status": target}).status_code == 200

    db = client.session_factory()
    row = db.query(AuditLog).filter(AuditLog.action == "status_override", AuditLog.entity_id == invoice_id).one()
    db.close()
    assert f'"to": "{target}"' in row.details_json


def test_the_api_does_not_reveal_other_organizations_records(client):
    """Same 404 for 'missing' and 'someone else's' so ids cannot be probed."""
    from app.models.models import Customer, Invoice, Organization, Vendor
    from datetime import date
    from decimal import Decimal
    db = client.session_factory()
    db.add(Organization(id=2, name="Other Org"))
    db.add(Vendor(id=50, organization_id=2, name="Theirs", email="t@x.example"))
    db.add(Customer(id=50, organization_id=2, name="Theirs", email="t@x.example"))
    db.add(Invoice(
        id=500, organization_id=2, direction="incoming", invoice_number="THEIRS-1", vendor_id=50,
        invoice_date=date(2026, 1, 1), due_date=date(2026, 1, 31), subtotal=Decimal("5"), tax=Decimal("0"),
        discount=Decimal("0"), total=Decimal("5"), currency="USD",
    ))
    db.commit()
    db.close()

    assert client.get("/invoices/500").status_code == 404
    assert client.put("/invoices/500", json={"payment_status": "paid"}).status_code == 404
    assert client.delete("/invoices/500").status_code == 404
    assert client.get("/customers/50").status_code == 404
    assert client.get("/vendors/50").status_code == 404
    assert "THEIRS-1" not in client.get("/invoices").text
    assert all(c["id"] != 50 for c in client.get("/customers").json())
    db = client.session_factory()
    assert db.get(Invoice, 500) is not None          # the delete did nothing
    db.close()


def test_creating_a_customer_or_vendor_through_the_api_is_audited(client):
    from app.models.models import AuditLog
    c = client.post("/customers", json={"name": "API Cust", "email": "c@x.example"}).json()
    v = client.post("/vendors", json={"name": "API Vend", "email": "v@x.example"}).json()
    db = client.session_factory()
    actions = {(r.entity_type, r.entity_id, r.action, r.performed_by) for r in db.query(AuditLog).all()}
    db.close()
    assert ("customer", c["id"], "create", OWNER_EMAIL) in actions
    assert ("vendor", v["id"], "create", OWNER_EMAIL) in actions


def test_the_public_pay_page_and_webhook_still_need_no_login(client):
    """Only the JSON API was gated. The customer-facing pay page and Stripe's webhook are public by design."""
    client.auto_login = False
    assert client.get("/pay/no-such-token").status_code == 404           # reachable (and not a 401)
    assert client.post("/stripe/webhook", content=b"{}").status_code == 400   # rejected for its signature, not for a login


def _seed_customer(client) -> int:
    from app.models.models import Customer
    db = client.session_factory()
    try:
        c = Customer(organization_id=1, name="PDF Test Customer", email="pdftest@test.example", address="1 Test St")
        db.add(c)
        db.commit()
        db.refresh(c)
        return c.id
    finally:
        db.close()


def test_download_invoice_pdf_returns_real_pdf_for_outgoing_invoice(client):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    customer_id = _seed_customer(client)
    resp = client.post("/invoices", json={
        "direction": "outgoing", "invoice_number": "PDF-ROUTE-1", "customer_id": customer_id,
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
        "items": [{"description": "Consulting", "quantity": 1, "unit_price": 500}],
    })
    invoice_id = resp.json()["id"]

    pdf_resp = client.get(f"/web/invoices/{invoice_id}/pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content[:5] == b"%PDF-"


def test_download_invoice_pdf_rejects_incoming_invoice(client):
    """A vendor invoice was never ours to "generate" - it already has
    its own original document (source-pdf) if one was uploaded."""
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    resp = client.post("/invoices", json={
        "direction": "incoming", "invoice_number": "PDF-ROUTE-2", "vendor_id": 1,
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
        "items": [{"description": "X", "quantity": 1, "unit_price": 5}],
    })
    invoice_id = resp.json()["id"]

    pdf_resp = client.get(f"/web/invoices/{invoice_id}/pdf")
    assert pdf_resp.status_code == 400
    assert "outgoing" in pdf_resp.json()["detail"].lower()


def test_download_invoice_pdf_404s_for_missing_invoice(client):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    resp = client.get("/web/invoices/999999/pdf")
    assert resp.status_code == 404


def test_draft_invoice_email_route_creates_pending_approval(client):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    customer_id = _seed_customer(client)
    resp = client.post("/invoices", json={
        "direction": "outgoing", "invoice_number": "EMAIL-ROUTE-1", "customer_id": customer_id,
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
        "items": [{"description": "Consulting", "quantity": 1, "unit_price": 500}],
    })
    invoice_id = resp.json()["id"]

    draft_resp = client.post(f"/web/invoices/{invoice_id}/draft-invoice-email", follow_redirects=False)
    assert draft_resp.status_code == 303
    assert draft_resp.headers["location"] == f"/web/invoices/{invoice_id}"

    from app.models.models import Communication, ApprovalRequest
    db = client.session_factory()
    try:
        comm = db.query(Communication).filter(Communication.invoice_id == invoice_id).first()
        assert comm is not None
        assert comm.status == "draft"
        req = db.query(ApprovalRequest).filter(ApprovalRequest.related_id == comm.id, ApprovalRequest.type == "send_communication").first()
        assert req is not None
        assert req.status == "pending"
    finally:
        db.close()


def _get_pending_send_approval_id(client, comm_id):
    from app.models.models import ApprovalRequest
    db = client.session_factory()
    try:
        return db.query(ApprovalRequest).filter(
            ApprovalRequest.type == "send_communication", ApprovalRequest.related_id == comm_id, ApprovalRequest.status == "pending"
        ).first().id
    finally:
        db.close()


def test_approving_communication_stays_simulated_when_smtp_not_configured(client, mock_ollama_chat, monkeypatch):
    """Default behavior (no SMTP_* env vars) must stay exactly as it
    always was - approving a draft marks it "sent" without any real
    network call."""
    from app.services import email_service
    monkeypatch.setattr(email_service, "SMTP_HOST", "")

    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    resp = client.post("/invoices", json={
        "direction": "incoming", "invoice_number": "SMTP-OFF-1", "vendor_id": 1,
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
        "items": [{"description": "X", "quantity": 1, "unit_price": 5}],
    })
    invoice_id = resp.json()["id"]
    client.post(f"/web/invoices/{invoice_id}/draft-reminder")

    from app.models.models import Communication
    db = client.session_factory()
    comm_id = db.query(Communication).filter(Communication.invoice_id == invoice_id).first().id
    db.close()

    client.post(f"/web/approvals/{_get_pending_send_approval_id(client, comm_id)}/approve")

    db = client.session_factory()
    try:
        comm = db.query(Communication).filter(Communication.id == comm_id).first()
        assert comm.status == "sent"
    finally:
        db.close()


def test_approving_outgoing_invoice_communication_sends_real_email_with_pdf_when_smtp_configured(client, mock_ollama_chat, monkeypatch):
    from app.services import email_service
    monkeypatch.setattr(email_service, "SMTP_HOST", "smtp.example.com")
    monkeypatch.setattr(email_service, "SMTP_USER", "biz@example.com")
    monkeypatch.setattr(email_service, "SMTP_PASSWORD", "app-password")

    sent_calls = []

    def fake_send_email(to, subject, body, attachment=None):
        sent_calls.append({"to": to, "subject": subject, "attachment": attachment})

    from app.web import routes
    monkeypatch.setattr(routes.email_service, "send_email", fake_send_email)

    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    customer_id = _seed_customer(client)
    resp = client.post("/invoices", json={
        "direction": "outgoing", "invoice_number": "SMTP-ON-1", "customer_id": customer_id,
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
        "items": [{"description": "Consulting", "quantity": 1, "unit_price": 500}],
    })
    invoice_id = resp.json()["id"]
    client.post(f"/web/invoices/{invoice_id}/draft-invoice-email")

    from app.models.models import Communication
    db = client.session_factory()
    comm_id = db.query(Communication).filter(Communication.invoice_id == invoice_id).first().id
    db.close()

    client.post(f"/web/approvals/{_get_pending_send_approval_id(client, comm_id)}/approve")

    assert len(sent_calls) == 1
    assert sent_calls[0]["to"] == "pdftest@test.example"
    filename, pdf_bytes = sent_calls[0]["attachment"]
    assert filename == "SMTP-ON-1.pdf"
    assert pdf_bytes[:5] == b"%PDF-"

    db = client.session_factory()
    try:
        comm = db.query(Communication).filter(Communication.id == comm_id).first()
        assert comm.status == "sent"
    finally:
        db.close()


def test_approving_communication_marks_send_failed_on_real_smtp_error(client, mock_ollama_chat, monkeypatch):
    from app.services import email_service
    monkeypatch.setattr(email_service, "SMTP_HOST", "smtp.example.com")
    monkeypatch.setattr(email_service, "SMTP_USER", "biz@example.com")
    monkeypatch.setattr(email_service, "SMTP_PASSWORD", "wrong-password")

    def failing_send_email(*a, **kw):
        raise email_service.EmailSendError("535 Authentication failed")

    from app.web import routes
    monkeypatch.setattr(routes.email_service, "send_email", failing_send_email)

    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    resp = client.post("/invoices", json={
        "direction": "incoming", "invoice_number": "SMTP-FAIL-1", "vendor_id": 1,
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
        "items": [{"description": "X", "quantity": 1, "unit_price": 5}],
    })
    invoice_id = resp.json()["id"]
    client.post(f"/web/invoices/{invoice_id}/draft-reminder")

    from app.models.models import Communication
    db = client.session_factory()
    comm_id = db.query(Communication).filter(Communication.invoice_id == invoice_id).first().id
    db.close()

    client.post(f"/web/approvals/{_get_pending_send_approval_id(client, comm_id)}/approve")

    db = client.session_factory()
    try:
        comm = db.query(Communication).filter(Communication.id == comm_id).first()
        assert comm.status == "send_failed"
    finally:
        db.close()


def _create_outgoing_invoice_get_token(client, invoice_number="PUBLIC-PAGE-1"):
    customer_id = _seed_customer(client)
    resp = client.post("/invoices", json={
        "direction": "outgoing", "invoice_number": invoice_number, "customer_id": customer_id,
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
        "items": [{"description": "Consulting", "quantity": 1, "unit_price": 500}],
    })
    body = resp.json()
    return body["id"], body["public_token"]


def test_public_pay_page_shows_real_invoice_no_login_required(client):
    """No _login() call anywhere in this test - that's the point."""
    invoice_id, token = _create_outgoing_invoice_get_token(client)
    resp = client.get(f"/pay/{token}")
    assert resp.status_code == 200
    assert "PUBLIC-PAGE-1" in resp.text
    assert "500" in resp.text


def test_public_pay_page_404s_for_unknown_token(client):
    resp = client.get("/pay/not-a-real-token-at-all")
    assert resp.status_code == 404


def test_public_pay_page_never_shows_the_internal_staff_nav(client):
    """The whole reason pay.html doesn't extend base.html - a customer
    must never see Approvals/Agent Activity/Audit Log links."""
    invoice_id, token = _create_outgoing_invoice_get_token(client)
    resp = client.get(f"/pay/{token}")
    assert "Agent Activity" not in resp.text
    assert "Approvals" not in resp.text


def test_public_pdf_download_works_without_login(client):
    invoice_id, token = _create_outgoing_invoice_get_token(client)
    resp = client.get(f"/pay/{token}/pdf")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/pdf"
    assert resp.content[:5] == b"%PDF-"


def test_public_checkout_returns_400_when_stripe_not_configured(client):
    invoice_id, token = _create_outgoing_invoice_get_token(client)
    resp = client.post(f"/pay/{token}/checkout")
    assert resp.status_code == 400


def test_public_checkout_redirects_to_stripe_when_configured(client, monkeypatch):
    from app.services import payment_service
    monkeypatch.setattr(payment_service, "STRIPE_SECRET_KEY", "sk_test_fake")
    monkeypatch.setattr(payment_service, "create_checkout_session", lambda invoice, success_url, cancel_url: "https://checkout.stripe.com/fake")

    invoice_id, token = _create_outgoing_invoice_get_token(client)
    resp = client.post(f"/pay/{token}/checkout", follow_redirects=False)
    assert resp.status_code == 303
    assert resp.headers["location"] == "https://checkout.stripe.com/fake"


def test_public_checkout_skips_stripe_when_already_paid(client, monkeypatch):
    from app.services import payment_service
    monkeypatch.setattr(payment_service, "STRIPE_SECRET_KEY", "sk_test_fake")
    called = []
    monkeypatch.setattr(payment_service, "create_checkout_session", lambda *a, **kw: called.append(1) or "https://x")

    invoice_id, token = _create_outgoing_invoice_get_token(client)
    db = client.session_factory()
    from app.models.models import Invoice, PaymentStatus
    inv = db.query(Invoice).filter(Invoice.id == invoice_id).first()
    inv.payment_status = PaymentStatus.paid
    db.commit()
    db.close()

    resp = client.post(f"/pay/{token}/checkout", follow_redirects=False)
    assert resp.status_code == 303
    assert called == []  # never even attempted a new checkout for an already-paid invoice


def test_stripe_webhook_marks_invoice_paid_on_valid_signed_event(client, monkeypatch):
    import json
    import stripe as stripe_sdk
    from app.services import payment_service

    monkeypatch.setattr(payment_service, "STRIPE_WEBHOOK_SECRET", "whsec_test_secret")

    invoice_id, token = _create_outgoing_invoice_get_token(client, invoice_number="WEBHOOK-PAID-1")

    payload = json.dumps({
        "id": "evt_1", "type": "checkout.session.completed",
        "data": {"object": {
            "id": "cs_1", "payment_status": "paid", "amount_total": 50000, "currency": "usd",
            "metadata": {"invoice_id": str(invoice_id)},
        }},
    })
    sig = stripe_sdk.WebhookSignature.generate_signature_header(payload, "whsec_test_secret")

    resp = client.post("/stripe/webhook", content=payload, headers={"stripe-signature": sig})
    assert resp.status_code == 200

    from app.models.models import Invoice, Payment
    db = client.session_factory()
    try:
        inv = db.query(Invoice).filter(Invoice.id == invoice_id).first()
        assert inv.payment_status.value == "paid"
        assert [(p.amount, p.method) for p in db.query(Payment).filter(Payment.invoice_id == invoice_id)] == [(500, "stripe")]
    finally:
        db.close()


def test_stripe_webhook_rejects_unsigned_request_and_does_not_mark_paid(client, monkeypatch):
    """The security-critical case: a POST with no valid Stripe signature
    must never be able to mark an invoice paid for free."""
    import json
    from app.services import payment_service

    monkeypatch.setattr(payment_service, "STRIPE_WEBHOOK_SECRET", "whsec_real_secret")

    invoice_id, token = _create_outgoing_invoice_get_token(client, invoice_number="WEBHOOK-SPOOF-1")

    payload = json.dumps({
        "id": "evt_2", "type": "checkout.session.completed",
        "data": {"object": {"id": "cs_2", "metadata": {"invoice_id": str(invoice_id)}}},
    })
    resp = client.post("/stripe/webhook", content=payload, headers={"stripe-signature": "fake-unsigned-header"})
    assert resp.status_code == 400

    from app.models.models import Invoice
    db = client.session_factory()
    try:
        inv = db.query(Invoice).filter(Invoice.id == invoice_id).first()
        assert inv.payment_status.value == "unpaid"
    finally:
        db.close()


def test_create_and_list_recurring_invoice(client, mock_ollama_chat):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    customer_id = _seed_customer(client)

    resp = client.post("/web/recurring/new", data={
        "customer_id": str(customer_id), "name": "Monthly retainer", "frequency": "monthly",
        "next_run_date": "2026-01-01", "due_days": "30", "currency": "USD", "payment_terms": "Net 30",
        "tax": "0", "discount": "0",
        "item_description_0": "Retainer", "item_quantity_0": "1", "item_unit_price_0": "500",
    }, follow_redirects=False)
    assert resp.status_code == 303

    list_resp = client.get("/web/recurring")
    assert "Monthly retainer" in list_resp.text


def test_generate_due_recurring_creates_real_invoice(client, mock_ollama_chat):
    from decimal import Decimal
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    customer_id = _seed_customer(client)

    client.post("/web/recurring/new", data={
        "customer_id": str(customer_id), "name": "Weekly cleanup", "frequency": "weekly",
        "next_run_date": "2026-01-01", "due_days": "7", "currency": "USD", "payment_terms": "Net 7",
        "tax": "0", "discount": "0",
        "item_description_0": "Cleanup service", "item_quantity_0": "1", "item_unit_price_0": "75",
    })

    from app.models.models import Invoice
    before_count = client.session_factory().query(Invoice).count()

    resp = client.post("/web/recurring/generate-due", follow_redirects=False)
    assert resp.status_code == 303

    db = client.session_factory()
    try:
        after_count = db.query(Invoice).count()
        assert after_count == before_count + 1
        new_invoice = db.query(Invoice).order_by(Invoice.id.desc()).first()
        assert new_invoice.total == Decimal("75.00")
        assert new_invoice.customer_id == customer_id
    finally:
        db.close()


def test_toggle_and_delete_recurring_invoice(client, mock_ollama_chat):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    customer_id = _seed_customer(client)

    client.post("/web/recurring/new", data={
        "customer_id": str(customer_id), "name": "Toggle test", "frequency": "monthly",
        "next_run_date": "2026-01-01", "due_days": "30", "currency": "USD", "payment_terms": "Net 30",
        "tax": "0", "discount": "0",
        "item_description_0": "X", "item_quantity_0": "1", "item_unit_price_0": "10",
    })

    from app.models.models import RecurringInvoice
    db = client.session_factory()
    template_id = db.query(RecurringInvoice).filter(RecurringInvoice.name == "Toggle test").first().id
    db.close()

    client.post(f"/web/recurring/{template_id}/toggle")
    db = client.session_factory()
    assert db.query(RecurringInvoice).filter(RecurringInvoice.id == template_id).first().is_active is False
    db.close()

    client.post(f"/web/recurring/{template_id}/delete")
    db = client.session_factory()
    assert db.query(RecurringInvoice).filter(RecurringInvoice.id == template_id).count() == 0
    db.close()


def test_issue_credit_note_and_download_its_pdf(client, mock_ollama_chat):
    from decimal import Decimal
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    customer_id = _seed_customer(client)
    resp = client.post("/invoices", json={
        "direction": "outgoing", "invoice_number": "CN-ROUTE-1", "customer_id": customer_id,
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
        "items": [{"description": "Consulting", "quantity": 1, "unit_price": 200}],
    })
    invoice_id = resp.json()["id"]

    cn_resp = client.post(f"/web/invoices/{invoice_id}/credit-notes/new", data={
        "reason": "Client returned half the order", "amount": "50.00",
    }, follow_redirects=False)
    assert cn_resp.status_code == 303

    from app.models.models import CreditNote
    db = client.session_factory()
    try:
        note = db.query(CreditNote).filter(CreditNote.invoice_id == invoice_id).first()
        assert note is not None
        assert note.amount == Decimal("50.00")
        assert note.credit_note_number == "CN-0001"
        note_id = note.id
    finally:
        db.close()

    pdf_resp = client.get(f"/web/credit-notes/{note_id}/pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content[:5] == b"%PDF-"


def test_credit_note_over_invoice_total_is_rejected_not_silently_clamped(client, mock_ollama_chat):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    customer_id = _seed_customer(client)
    resp = client.post("/invoices", json={
        "direction": "outgoing", "invoice_number": "CN-ROUTE-2", "customer_id": customer_id,
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
        "items": [{"description": "Consulting", "quantity": 1, "unit_price": 100}],
    })
    invoice_id = resp.json()["id"]

    client.post(f"/web/invoices/{invoice_id}/credit-notes/new", data={"reason": "Too much", "amount": "500.00"})

    from app.models.models import CreditNote
    db = client.session_factory()
    try:
        assert db.query(CreditNote).filter(CreditNote.invoice_id == invoice_id).count() == 0
    finally:
        db.close()


def test_invoice_page_shows_remaining_creditable_and_issued_notes(client, mock_ollama_chat):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    customer_id = _seed_customer(client)
    resp = client.post("/invoices", json={
        "direction": "outgoing", "invoice_number": "CN-ROUTE-3", "customer_id": customer_id,
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
        "items": [{"description": "Consulting", "quantity": 1, "unit_price": 100}],
    })
    invoice_id = resp.json()["id"]

    client.post(f"/web/invoices/{invoice_id}/credit-notes/new", data={"reason": "Partial refund", "amount": "40.00"})

    page = client.get(f"/web/invoices/{invoice_id}").text
    assert "CN-0001" in page
    assert "Partial refund" in page


def test_upload_confirm_auto_creates_vendor_when_no_match(client):
    """The real bug this session fixed: the vendor dropdown always came
    back blank after upload, even though the document's own name was
    right there. Now an unmatched extracted name creates a real vendor
    automatically, with whatever address/tax ID were also extracted."""
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    resp = client.post("/web/invoices/new", data={
        "direction": "incoming", "vendor_id": "",
        "extracted_vendor_name": "Brand New Vendor LLC",
        "extracted_vendor_address": "42 New St",
        "extracted_vendor_tax_id": "12-3456789",
        "invoice_number": "AUTO-VENDOR-1", "invoice_date": "2026-01-01", "due_date": "2026-01-31",
        "currency": "USD", "tax": "0", "discount": "0",
        "item_description_0": "Widget", "item_quantity_0": "1", "item_unit_price_0": "10",
    }, follow_redirects=False)
    assert resp.status_code == 303

    from app.models.models import Vendor, Invoice
    db = client.session_factory()
    try:
        vendor = db.query(Vendor).filter(Vendor.name == "Brand New Vendor LLC").first()
        assert vendor is not None
        assert vendor.address == "42 New St"
        assert vendor.tax_id == "12-3456789"
        invoice = db.query(Invoice).filter(Invoice.invoice_number == "AUTO-VENDOR-1").first()
        assert invoice.vendor_id == vendor.id
    finally:
        db.close()


def test_upload_confirm_reuses_existing_vendor_when_selected(client):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    resp = client.post("/web/invoices/new", data={
        "direction": "incoming", "vendor_id": "1",  # seeded "Test Vendor"
        "extracted_vendor_name": "Some Unrelated Extracted Name",
        "invoice_number": "AUTO-VENDOR-2", "invoice_date": "2026-01-01", "due_date": "2026-01-31",
        "currency": "USD", "tax": "0", "discount": "0",
        "item_description_0": "Widget", "item_quantity_0": "1", "item_unit_price_0": "10",
    }, follow_redirects=False)
    assert resp.status_code == 303

    from app.models.models import Vendor, Invoice
    db = client.session_factory()
    try:
        # No second vendor should have been created from the extracted name.
        assert db.query(Vendor).filter(Vendor.name == "Some Unrelated Extracted Name").count() == 0
        invoice = db.query(Invoice).filter(Invoice.invoice_number == "AUTO-VENDOR-2").first()
        assert invoice.vendor_id == 1
    finally:
        db.close()


def test_upload_confirm_errors_clearly_with_no_vendor_and_no_extracted_name(client):
    """Simulates a real (if edge-case) upload where extraction found no
    vendor name at all: source_pdf_filename is present (this came from
    the PDF-upload path) but neither vendor_id nor extracted_vendor_name
    is - this must still surface a clear error, not silently save a
    vendor-less invoice, unlike plain manual entry with no PDF at all."""
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    resp = client.post("/web/invoices/new", data={
        "direction": "incoming", "vendor_id": "", "source_pdf_filename": "c" * 32 + ".pdf",
        "invoice_number": "AUTO-VENDOR-3", "invoice_date": "2026-01-01", "due_date": "2026-01-31",
        "currency": "USD", "tax": "0", "discount": "0",
        "item_description_0": "Widget", "item_quantity_0": "1", "item_unit_price_0": "10",
    })
    assert resp.status_code == 422
    assert "no vendor" in resp.text.lower() or "vendor name" in resp.text.lower()


def test_upload_confirm_enriches_matched_vendor_missing_address_and_tax_id(client):
    """Requested directly: matching an existing vendor by name/tax ID
    used to leave that vendor's own record exactly as it was, even if
    this invoice's extraction found an address/Tax ID it was missing."""
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    resp = client.post("/web/invoices/new", data={
        "direction": "incoming", "vendor_id": "1",  # seeded "Test Vendor" - no address/tax_id
        "extracted_vendor_address": "1 Test Vendor Ave",
        "extracted_vendor_tax_id": "44-5556667",
        "invoice_number": "ENRICH-1", "invoice_date": "2026-01-01", "due_date": "2026-01-31",
        "currency": "USD", "tax": "0", "discount": "0",
        "item_description_0": "Widget", "item_quantity_0": "1", "item_unit_price_0": "10",
    }, follow_redirects=False)
    assert resp.status_code == 303

    from app.models.models import Vendor
    db = client.session_factory()
    try:
        vendor = db.get(Vendor, 1)
        assert vendor.address == "1 Test Vendor Ave"
        assert vendor.tax_id == "44-5556667"
    finally:
        db.close()


def test_manual_incoming_invoice_with_no_vendor_still_allowed(client):
    """The Upload page was folded into New Invoice, but plain manual
    entry (no PDF involved at all) must keep working exactly as before:
    an incoming invoice with no vendor picked and nothing extracted is
    not an error - only a real upload that came back with nothing
    usable should be."""
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    resp = client.post("/web/invoices/new", data={
        "direction": "incoming", "vendor_id": "",
        "invoice_number": "NO-VENDOR-1", "invoice_date": "2026-01-01", "due_date": "2026-01-31",
        "currency": "USD", "tax": "0", "discount": "0",
        "item_description_0": "Widget", "item_quantity_0": "1", "item_unit_price_0": "10",
    }, follow_redirects=False)
    assert resp.status_code == 303

    from app.models.models import Invoice
    db = client.session_factory()
    try:
        invoice = db.query(Invoice).filter(Invoice.invoice_number == "NO-VENDOR-1").first()
        assert invoice is not None
        assert invoice.vendor_id is None
    finally:
        db.close()


def _blank_png_bytes() -> bytes:
    import fitz
    pix = fitz.Pixmap(fitz.csRGB, (0, 0, 10, 10), False)
    pix.set_rect(pix.irect, (255, 255, 255))
    return pix.tobytes("png")


def _blank_one_page_pdf_bytes() -> bytes:
    import fitz
    doc = fitz.open()
    doc.new_page()
    return doc.tobytes()


def test_upload_rejects_unsupported_file_type(client):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    resp = client.post("/web/invoices/new/upload", files={"file": ("notes.txt", b"just some text", "text/plain")})
    assert resp.status_code == 422
    assert "only pdf, jpg, or png" in resp.text.lower()


def test_upload_image_triggers_vision_extraction(client):
    """The core new path: a JPG/PNG upload never had a text layer to
    begin with, so it must go straight to the vision model - never the
    text-extraction/regex-fallback path (there's no text to feed either
    one)."""
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    resp = client.post("/web/invoices/new/upload", files={"file": ("photo.png", _blank_png_bytes(), "image/png")})
    assert resp.status_code == 200
    assert "read directly as an image" in resp.text.lower()
    assert '.png"' in resp.text  # the saved source filename hidden field, generated with a .png extension


def test_upload_scanned_pdf_falls_back_to_vision_extraction(client):
    """A PDF with no text layer (has_extractable_text() says no) must
    fall through to the same vision path a direct image upload takes,
    not silently produce an all-empty extraction."""
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    resp = client.post("/web/invoices/new/upload", files={"file": ("scanned.pdf", _blank_one_page_pdf_bytes(), "application/pdf")})
    assert resp.status_code == 200
    assert "read directly as an image" in resp.text.lower()


def test_upload_image_shows_clear_error_when_vision_llm_unavailable(client, monkeypatch):
    """Unlike the text path, there is no naive regex fallback possible
    here - the whole reason this branch runs is that there's no text at
    all. This must surface as a clear, actionable error, not a crash or
    a silently blank form."""
    from app.services import llm_extraction_service

    def _raise(*a, **kw):
        raise llm_extraction_service.LLMUnavailableError("no vision model")
    monkeypatch.setattr(llm_extraction_service, "extract_invoice_from_image", _raise)

    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    resp = client.post("/web/invoices/new/upload", files={"file": ("photo.png", _blank_png_bytes(), "image/png")})
    assert resp.status_code == 422
    assert "vision ai is unavailable" in resp.text.lower()


def test_standalone_upload_page_no_longer_exists(client):
    """The Upload Invoice page was removed - its function now lives on
    the New Invoice page (POST /web/invoices/new/upload)."""
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    assert client.get("/web/upload").status_code == 404
    assert client.post("/web/upload/confirm", data={}).status_code == 404


def test_delete_vendor_with_no_invoices_succeeds(client):
    """Real gap found live: a vendor/customer accumulated purely from
    testing had no way to be removed at all - only invoices had a
    delete route. Guarded to only allow this when the record has zero
    invoices, since Invoice.vendor_id has no ON DELETE behavior."""
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    create_resp = client.post(
        "/web/vendors", data={"name": "Throwaway Vendor", "email": "", "address": "", "tax_id": ""},
        follow_redirects=False,
    )
    assert create_resp.status_code == 303

    db = client.session_factory()
    vendor = db.query(Vendor).filter(Vendor.name == "Throwaway Vendor").first()
    vendor_id = vendor.id
    db.close()

    del_resp = client.post(f"/web/vendors/{vendor_id}/delete", follow_redirects=False)
    assert del_resp.status_code == 303
    assert del_resp.headers["location"] == "/web/vendors"

    db = client.session_factory()
    assert db.get(Vendor, vendor_id) is None
    db.close()


def test_delete_vendor_with_invoices_is_refused(client):
    payload = {
        "direction": "incoming", "invoice_number": "KEEP-ME-1", "vendor_id": 1,
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
        "items": [{"description": "Item A", "quantity": 1, "unit_price": 10}],
    }
    assert client.post("/invoices", json=payload).status_code == 201

    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    del_resp = client.post("/web/vendors/1/delete", follow_redirects=False)
    assert del_resp.status_code == 303  # redirects either way - no error page, just a silent no-op

    db = client.session_factory()
    assert db.get(Vendor, 1) is not None  # still there - the invoice above blocked it
    db.close()


def test_delete_customer_with_no_invoices_succeeds(client):
    from app.models.models import Customer
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    create_resp = client.post(
        "/web/customers", data={"name": "Throwaway Customer", "email": "", "address": ""}, follow_redirects=False,
    )
    assert create_resp.status_code == 303

    db = client.session_factory()
    customer = db.query(Customer).filter(Customer.name == "Throwaway Customer").first()
    customer_id = customer.id
    db.close()

    del_resp = client.post(f"/web/customers/{customer_id}/delete", follow_redirects=False)
    assert del_resp.status_code == 303

    db = client.session_factory()
    assert db.get(Customer, customer_id) is None
    db.close()


def test_reconciliation_upload_auto_matches_exact_transaction_and_creates_payment(client):
    """End-to-end: a CSV bank statement, uploaded through the real route,
    auto-matches an unambiguous transaction and writes a real Payment
    row - the deterministic matching logic itself is unit-tested in
    test_reconciliation_agent.py; this proves the upload/parse/route
    wiring around it actually works."""
    payload = {
        "direction": "incoming", "invoice_number": "RECON-1", "vendor_id": 1,
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
        "items": [{"description": "Item A", "quantity": 1, "unit_price": 250}],
    }
    invoice_id = client.post("/invoices", json=payload).json()["id"]

    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    csv_content = "date,description,amount\n2026-02-01,Vendor payment,-250.00\n"
    resp = client.post(
        "/web/reconciliation/upload",
        files={"file": ("bank.csv", csv_content, "text/csv")},
        follow_redirects=False,
    )
    assert resp.status_code == 303

    page = client.get("/web/reconciliation").text
    assert "RECON-1" in page  # shows up in "Recently matched"

    from app.models.models import Invoice, PaymentStatus, Payment
    db = client.session_factory()
    invoice = db.get(Invoice, invoice_id)
    assert invoice.payment_status == PaymentStatus.paid
    assert db.query(Payment).filter(Payment.invoice_id == invoice_id).count() == 1
    db.close()


def test_reconciliation_unmatched_transaction_can_be_ignored(client):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    csv_content = "date,description,amount\n2026-02-01,Unrelated transfer,-999999.00\n"
    client.post("/web/reconciliation/upload", files={"file": ("bank.csv", csv_content, "text/csv")})

    from app.models.models import BankTransaction
    db = client.session_factory()
    txn = db.query(BankTransaction).filter(BankTransaction.description == "Unrelated transfer").first()
    txn_id = txn.id
    assert txn.status == "unmatched"
    db.close()

    resp = client.post(f"/web/reconciliation/{txn_id}/ignore", follow_redirects=False)
    assert resp.status_code == 303

    db = client.session_factory()
    assert db.get(BankTransaction, txn_id).status == "ignored"
    db.close()


def test_reconciliation_upload_reading_currency_and_ignoring_a_repeat_upload(client):
    """Route-level proof of the two import fixes: a currency column is
    honoured, and uploading the same statement twice does not create every
    row a second time (the unit rules live in test_bank_import_service.py)."""
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    csv_content = "date,description,amount,currency\n2026-03-01,Repeat-upload check,-77.00,EUR\n"

    for _ in range(2):
        resp = client.post(
            "/web/reconciliation/upload",
            files={"file": ("bank.csv", csv_content, "text/csv")},
            follow_redirects=False,
        )
        assert resp.status_code == 303

    from app.models.models import BankTransaction
    db = client.session_factory()
    matching = db.query(BankTransaction).filter(BankTransaction.description == "Repeat-upload check").all()
    db.close()
    assert len(matching) == 1
    assert matching[0].currency == "EUR"


# --- Reconciliation resolver panel ------------------------------------------

def _seed_bundle(client):
    """Org #1: one customer with three open invoices and a 350 receipt that
    is exactly two of them, with a memo citing both."""
    from app.models.models import BankTransaction, Organization
    from scripts.resolver_scenarios import Ledger
    db = client.session_factory()
    ledger = Ledger(db, org=db.get(Organization, 1))
    acme = ledger.customer("Acme Corporation")
    ledger.invoice("INV-4001", acme, "100.00")
    ledger.invoice("INV-4002", acme, "250.00")
    ledger.invoice("INV-4003", acme, "75.00")
    txn = ledger.bank("350.00", "ACME CORPORATION INV-4001 INV-4002")
    txn_id = txn.id
    db.close()
    return txn_id


def test_reconciliation_page_shows_the_resolvers_proposal_and_evidence(client):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    txn_id = _seed_bundle(client)

    html = client.get("/web/reconciliation").text

    assert "Resolver: proposal" in html
    assert "INV-4001" in html and "INV-4002" in html
    assert f"/web/reconciliation/{txn_id}/accept-resolution" in html
    assert "Why (" in html


def test_owner_accepting_a_resolver_proposal_records_payments_and_an_audit_entry(client):
    from app.models.models import AuditLog, Payment
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    txn_id = _seed_bundle(client)
    client.get("/web/reconciliation")           # the page load is what scans

    resp = client.post(f"/web/reconciliation/{txn_id}/accept-resolution", follow_redirects=False)

    assert resp.status_code == 303 and resp.headers["location"].endswith("msg=accepted")
    db = client.session_factory()
    assert sorted(p.amount for p in db.query(Payment).all()) == [100, 250]
    assert db.query(AuditLog).filter(AuditLog.action == "accept_resolution", AuditLog.entity_id == txn_id).count() == 1
    db.close()
    assert "Applied." in client.get(resp.headers["location"]).text


def test_a_bookkeeper_cannot_accept_above_the_owner_limit(client, monkeypatch):
    from app.core import config
    from app.models.models import AuditLog, Payment
    from decimal import Decimal
    monkeypatch.setattr(config, "RESOLVER_OWNER_APPROVAL_ABOVE", Decimal("100.00"))
    _login(client, BOOKKEEPER_EMAIL, BOOKKEEPER_PASSWORD)
    txn_id = _seed_bundle(client)

    page = client.get("/web/reconciliation").text
    assert "only the account owner can accept this" in page
    assert f"/web/reconciliation/{txn_id}/accept-resolution" not in page         # no button to click

    resp = client.post(f"/web/reconciliation/{txn_id}/accept-resolution", follow_redirects=False)   # forged click
    assert resp.headers["location"].endswith("msg=needs_owner")
    db = client.session_factory()
    assert db.query(Payment).count() == 0
    assert db.query(AuditLog).filter(AuditLog.action == "accept_resolution_refused_needs_owner").count() == 1
    db.close()
    assert "above the owner-approval limit" in client.get(resp.headers["location"]).text


def test_the_notice_comes_from_a_fixed_code_never_from_the_url(client):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    html = client.get("/web/reconciliation?msg=<script>alert(1)</script>").text
    assert "<script>alert(1)</script>" not in html


def test_accepting_a_resolution_requires_login(client):
    resp = client.post("/web/reconciliation/1/accept-resolution", follow_redirects=False)
    assert resp.status_code in (302, 303, 307) and "login" in resp.headers["location"]



# --- Money surfaces use the balance still owed (not the original total) ------

def _pay_down(client, invoice_id, paid=None, credited=None):
    from datetime import date
    from decimal import Decimal
    from app.models.models import CreditNote, Payment
    db = client.session_factory()
    if paid:
        db.add(Payment(invoice_id=invoice_id, amount=Decimal(paid), paid_date=date(2026, 2, 1), method="bank_transfer", status="completed"))
    if credited:
        db.add(CreditNote(organization_id=1, invoice_id=invoice_id, credit_note_number="CN-T", reason="t",
                          amount=Decimal(credited), currency="USD", created_by="t@example.com"))
    db.commit()
    db.close()


def _signed(client_payload: dict, secret="whsec_test_secret") -> tuple[str, dict]:
    import json
    import stripe as stripe_sdk
    payload = json.dumps(client_payload)
    return payload, {"stripe-signature": stripe_sdk.WebhookSignature.generate_signature_header(payload, secret)}


def _session_event(invoice_id, session_id="cs_x", amount_total=50000, payment_status="paid", currency="usd", event_type="checkout.session.completed", extra_meta=None):
    return {
        "id": "evt_" + session_id, "type": event_type,
        "data": {"object": {
            "id": session_id, "payment_status": payment_status, "amount_total": amount_total, "currency": currency,
            "metadata": {"invoice_id": str(invoice_id), **(extra_meta or {})},
        }},
    }


def test_public_pay_page_shows_the_balance_after_a_payment_and_a_credit(client):
    invoice_id, token = _create_outgoing_invoice_get_token(client)
    _pay_down(client, invoice_id, paid="300.00", credited="50.00")
    html = client.get(f"/pay/{token}").text
    assert "Balance due: 150.00 USD" in html
    assert "Paid so far: -300.00" in html and "Credited: -50.00" in html


def test_checkout_charges_the_remaining_balance_not_the_original_total(client, monkeypatch):
    import stripe
    from app.services import payment_service
    monkeypatch.setattr(payment_service, "STRIPE_SECRET_KEY", "sk_test_fake")
    seen = {}

    class FakeSession:
        url = "https://checkout.stripe.com/fake"

    def fake_create(**kwargs):
        seen.update(kwargs)
        return FakeSession()
    monkeypatch.setattr(stripe.checkout.Session, "create", staticmethod(fake_create))

    invoice_id, token = _create_outgoing_invoice_get_token(client)       # 500.00
    _pay_down(client, invoice_id, paid="400.00")
    resp = client.post(f"/pay/{token}/checkout", follow_redirects=False)

    assert resp.status_code == 303
    assert seen["line_items"][0]["price_data"]["unit_amount"] == 10000     # 100.00, not 50000
    assert seen["metadata"]["amount_due"] == "100.00"


def test_checkout_is_never_started_when_nothing_is_owed(client, monkeypatch):
    from app.services import payment_service
    monkeypatch.setattr(payment_service, "STRIPE_SECRET_KEY", "sk_test_fake")
    called = []
    monkeypatch.setattr(payment_service, "create_checkout_session", lambda *a, **k: called.append(1) or "https://x")

    invoice_id, token = _create_outgoing_invoice_get_token(client)
    _pay_down(client, invoice_id, credited="500.00")                      # fully credited, label still unpaid
    resp = client.post(f"/pay/{token}/checkout", follow_redirects=False)

    assert resp.status_code == 303 and called == []
    assert "Nothing is owed" in client.get(f"/pay/{token}").text


def test_webhook_for_a_part_payment_leaves_the_invoice_partially_paid(client, monkeypatch):
    from app.models.models import Invoice, Payment
    from app.services import payment_service
    monkeypatch.setattr(payment_service, "STRIPE_WEBHOOK_SECRET", "whsec_test_secret")
    invoice_id, _ = _create_outgoing_invoice_get_token(client)
    payload, headers = _signed(_session_event(invoice_id, amount_total=20000))

    assert client.post("/stripe/webhook", content=payload, headers=headers).status_code == 200

    db = client.session_factory()
    assert db.get(Invoice, invoice_id).payment_status.value == "partially_paid"
    assert [p.amount for p in db.query(Payment).filter(Payment.invoice_id == invoice_id)] == [200]
    db.close()


def test_webhook_ignores_a_session_that_is_not_paid_yet(client, monkeypatch):
    """The audit's synthetic case: payment_status=unpaid used to mark the invoice paid."""
    from app.models.models import Invoice, Payment
    from app.services import payment_service
    monkeypatch.setattr(payment_service, "STRIPE_WEBHOOK_SECRET", "whsec_test_secret")
    invoice_id, _ = _create_outgoing_invoice_get_token(client)
    payload, headers = _signed(_session_event(invoice_id, payment_status="unpaid"))

    assert client.post("/stripe/webhook", content=payload, headers=headers).status_code == 200

    db = client.session_factory()
    assert db.get(Invoice, invoice_id).payment_status.value == "unpaid" and db.query(Payment).count() == 0
    db.close()


def test_webhook_one_cent_does_not_pay_the_invoice_in_full(client, monkeypatch):
    from app.models.models import Invoice
    from app.services import payment_service
    monkeypatch.setattr(payment_service, "STRIPE_WEBHOOK_SECRET", "whsec_test_secret")
    invoice_id, _ = _create_outgoing_invoice_get_token(client)
    payload, headers = _signed(_session_event(invoice_id, amount_total=1))

    client.post("/stripe/webhook", content=payload, headers=headers)

    db = client.session_factory()
    assert db.get(Invoice, invoice_id).payment_status.value == "partially_paid"
    db.close()


def test_a_redelivered_webhook_does_not_record_the_payment_twice(client, monkeypatch):
    from app.models.models import Payment
    from app.services import payment_service
    monkeypatch.setattr(payment_service, "STRIPE_WEBHOOK_SECRET", "whsec_test_secret")
    invoice_id, _ = _create_outgoing_invoice_get_token(client)
    payload, headers = _signed(_session_event(invoice_id, session_id="cs_same"))

    for _ in range(3):
        assert client.post("/stripe/webhook", content=payload, headers=headers).status_code == 200

    db = client.session_factory()
    assert db.query(Payment).count() == 1
    db.close()


def test_an_async_payment_succeeded_event_records_the_money(client, monkeypatch):
    from app.models.models import Invoice
    from app.services import payment_service
    monkeypatch.setattr(payment_service, "STRIPE_WEBHOOK_SECRET", "whsec_test_secret")
    invoice_id, _ = _create_outgoing_invoice_get_token(client)

    pending, h1 = _signed(_session_event(invoice_id, session_id="cs_ach", payment_status="unpaid"))
    done, h2 = _signed(_session_event(invoice_id, session_id="cs_ach", event_type="checkout.session.async_payment_succeeded"))
    client.post("/stripe/webhook", content=pending, headers=h1)
    db = client.session_factory()
    assert db.get(Invoice, invoice_id).payment_status.value == "unpaid"
    db.close()
    client.post("/stripe/webhook", content=done, headers=h2)

    db = client.session_factory()
    assert db.get(Invoice, invoice_id).payment_status.value == "paid"
    db.close()


# --- Editing an invoice re-assesses it (and refuses edits that break the ledger) ----

def _incoming(client, number, price):
    return client.post("/invoices", json={
        "direction": "incoming", "invoice_number": number, "vendor_id": 1,
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
        "items": [{"description": "Flour", "quantity": 1, "unit_price": price}],
    }).json()


def test_editing_the_amount_through_the_api_reassesses_the_invoice(client):
    for n, price in (("H-1", 100), ("H-2", 105), ("H-3", 98)):
        _incoming(client, n, price)
    target = _incoming(client, "EDIT-ME", 100)
    assert target["invoice_status"] == "validated"

    resp = client.put(f"/invoices/{target['id']}", json={"items": [{"description": "Flour", "quantity": 1, "unit_price": 100000}]})

    assert resp.status_code == 200
    body = client.get(f"/invoices/{target['id']}").json()
    assert float(body["risk_score"]) >= 0.7 and body["invoice_status"] == "pending_review"


def test_the_api_refuses_an_edit_to_a_duplicate_invoice_number(client):
    _incoming(client, "FIRST", 10)
    second = _incoming(client, "SECOND", 10)
    resp = client.put(f"/invoices/{second['id']}", json={"invoice_number": "FIRST"})
    assert resp.status_code == 422 and "already exists" in resp.json()["detail"]
    assert client.get(f"/invoices/{second['id']}").json()["invoice_number"] == "SECOND"


def test_the_api_refuses_to_cut_a_total_below_what_is_paid(client):
    from datetime import date
    from decimal import Decimal
    from app.models.models import Payment
    inv = _incoming(client, "PAID-80", 100)
    db = client.session_factory()
    db.add(Payment(invoice_id=inv["id"], amount=Decimal("80.00"), paid_date=date(2026, 2, 1), method="bank_transfer", status="completed"))
    db.commit()
    db.close()

    resp = client.put(f"/invoices/{inv['id']}", json={"items": [{"description": "Flour", "quantity": 1, "unit_price": 50}]})

    assert resp.status_code == 422 and "credit note" in resp.json()["detail"]
    assert float(client.get(f"/invoices/{inv['id']}").json()["total"]) == 100.0


def test_the_web_edit_form_shows_the_error_and_keeps_the_invoice_for_a_duplicate_number(client):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    _incoming(client, "WEB-FIRST", 10)
    second = _incoming(client, "WEB-SECOND", 10)
    resp = client.post(f"/web/invoices/{second['id']}", data={
        "invoice_number": "WEB-FIRST", "vendor_id": "1", "invoice_date": "2026-01-01", "due_date": "2026-01-31",
        "tax": "0", "discount": "0", "currency": "USD", "payment_status": "unpaid",
        "item_description_0": "Flour", "item_quantity_0": "1", "item_unit_price_0": "10",
    }, follow_redirects=False)
    assert resp.status_code == 422 and "already exists" in resp.text
    assert client.get(f"/invoices/{second['id']}").json()["invoice_number"] == "WEB-SECOND"



# --- The assistant page says when it did not answer the question ------------------

def test_the_assistant_page_warns_when_the_ai_service_is_down(client, monkeypatch):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    import ollama

    def down(*a, **k):
        raise ConnectionError("down")
    monkeypatch.setattr(ollama, "chat", down)

    html = client.post("/web/assistant", data={"question": "Show paid outgoing invoices"}).text

    assert "This is NOT an answer to your question" in html


def test_the_assistant_page_shows_what_it_adjusted_and_how_it_read_the_question(client):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    # this file's stand-in model returns an empty reading for every question
    html = client.post("/web/assistant", data={"question": "Show paid outgoing invoices"}).text
    assert "I adjusted how I read your question" in html
    assert "How I read it:" in html and "outgoing invoices" in html and "status: paid" in html


def test_the_assistant_page_says_when_it_could_not_tell_what_was_meant(client):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    html = client.post("/web/assistant", data={"question": "Tell me something interesting"}).text
    assert "tell what you meant" in html.replace("&#39;", "'") or "t tell what you meant" in html.replace("&#39;", "'")
    assert "- #" not in html


# --- Original documents: durable storage and the path-traversal fix ------------------

def _upload_with_stubbed_extraction(client, monkeypatch, content=b"%PDF-1.4 uploaded through the route"):
    """Runs the real upload route with the text extraction + model stubbed out."""
    from app.services import extraction_service, llm_extraction_service
    monkeypatch.setattr(extraction_service, "extract_text_from_pdf", lambda b: "Invoice INV-77 total 10.00 " * 20)
    monkeypatch.setattr(extraction_service, "has_extractable_text", lambda t: True)

    class Extracted:
        vendor_name = "Upload Vendor"; vendor_address = None; vendor_tax_id = None; invoice_number = "UP-1"
        invoice_date = "2026-01-01"; due_date = "2026-01-31"; currency = "USD"; tax = 0; discount = 0; line_items = []; total = None
    monkeypatch.setattr(llm_extraction_service, "extract_invoice_with_llm", lambda text: Extracted())
    return client.post("/web/invoices/new/upload", files={"file": ("inv.pdf", content, "application/pdf")})


def test_an_uploaded_document_is_stored_in_the_database_and_served_back(client, monkeypatch):
    import re
    from app.models.models import StoredDocument
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)

    resp = _upload_with_stubbed_extraction(client, monkeypatch)
    assert resp.status_code == 200
    name = re.search(r'name="source_pdf_filename" value="([0-9a-f]{32}\.pdf)"', resp.text).group(1)

    db = client.session_factory()
    assert db.query(StoredDocument).filter(StoredDocument.filename == name).one().content == b"%PDF-1.4 uploaded through the route"
    db.close()

    created = client.post("/invoices", json={
        "direction": "incoming", "invoice_number": "FROM-UPLOAD", "vendor_id": 1,
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
        "items": [{"description": "X", "quantity": 1, "unit_price": 5}], "source_pdf_filename": name,
    }).json()

    # ...and survives the server's disk being wiped: nothing under UPLOAD_DIR is involved
    from app.core.config import UPLOAD_DIR
    assert not (UPLOAD_DIR / name).exists()
    got = client.get(f"/web/invoices/{created['id']}/source-pdf")
    assert got.status_code == 200 and got.content == b"%PDF-1.4 uploaded through the route"
    assert got.headers["content-type"] == "application/pdf"
    assert "FROM-UPLOAD.pdf" in got.headers["content-disposition"]


def test_a_client_cannot_point_an_invoice_at_an_arbitrary_server_file(client):
    """The audit-adjacent hole: source_pdf_filename used to be joined onto the upload directory,
    so '../something' downloaded any readable server file."""
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    for bad in ("../traversal_secret.txt", "..\\traversal_secret.txt", "/etc/passwd", "plain.pdf", "x" * 32 + ".exe"):
        resp = client.post("/invoices", json={
            "direction": "incoming", "invoice_number": "TRAV", "vendor_id": 1,
            "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
            "items": [{"description": "X", "quantity": 1, "unit_price": 5}], "source_pdf_filename": bad,
        })
        assert resp.status_code == 422, bad


def test_a_bad_filename_already_in_the_database_is_never_served(client):
    """An invoice that got a traversal path before this fix must not leak it now."""
    from pathlib import Path
    from app.core.config import UPLOAD_DIR
    from app.models.models import Invoice
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    secret = Path(UPLOAD_DIR).parent / "traversal_secret.txt"
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    secret.write_text("TOP SECRET SERVER FILE")
    try:
        created = client.post("/invoices", json={
            "direction": "incoming", "invoice_number": "OLD-BAD", "vendor_id": 1,
            "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
            "items": [{"description": "X", "quantity": 1, "unit_price": 5}],
        }).json()
        db = client.session_factory()
        db.get(Invoice, created["id"]).source_pdf_filename = "../traversal_secret.txt"
        db.commit()
        db.close()

        got = client.get(f"/web/invoices/{created['id']}/source-pdf")

        assert got.status_code == 404 and b"TOP SECRET" not in got.content
    finally:
        secret.unlink(missing_ok=True)


def test_deleting_an_invoice_through_the_api_removes_its_stored_document(client, monkeypatch):
    import re
    from app.models.models import StoredDocument
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    name = re.search(r'value="([0-9a-f]{32}\.pdf)"', _upload_with_stubbed_extraction(client, monkeypatch).text).group(1)
    created = client.post("/invoices", json={
        "direction": "incoming", "invoice_number": "DEL-DOC", "vendor_id": 1,
        "invoice_date": "2026-01-01", "due_date": "2026-01-31", "tax": 0, "discount": 0, "currency": "USD",
        "items": [{"description": "X", "quantity": 1, "unit_price": 5}], "source_pdf_filename": name,
    }).json()
    assert client.delete(f"/invoices/{created['id']}").status_code == 204
    db = client.session_factory()
    assert db.query(StoredDocument).count() == 0
    db.close()


# --- Writing off a short payment from the Reconciliation page ---------------------

def _seed_short_payment(client):
    from app.models.models import Organization
    from scripts.resolver_scenarios import Ledger
    db = client.session_factory()
    ledger = Ledger(db, org=db.get(Organization, 1))
    ledger.invoice("INV-10001", ledger.customer("Acme Corporation"), "1000.00")
    txn_id = ledger.bank("985.00", "ACME CORPORATION INV-10001").id
    db.close()
    return txn_id


def test_the_owner_sees_and_uses_the_write_off_button(client):
    from app.models.models import AuditLog, CreditNote, Payment
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    txn_id = _seed_short_payment(client)

    page = client.get("/web/reconciliation").text
    assert "short payment" in page and f"/web/reconciliation/{txn_id}/write-off-gap" in page

    resp = client.post(f"/web/reconciliation/{txn_id}/write-off-gap", follow_redirects=False)
    assert resp.headers["location"].endswith("msg=written_off")
    db = client.session_factory()
    assert db.query(CreditNote).one().amount == 15 and db.query(Payment).one().amount == 985
    assert db.query(AuditLog).filter(AuditLog.action == "write_off_gap", AuditLog.entity_id == txn_id).count() == 1
    db.close()
    assert "written off with a credit note" in client.get(resp.headers["location"]).text


def test_a_bookkeeper_gets_no_button_and_a_forged_click_changes_nothing(client):
    from app.models.models import AuditLog, CreditNote, Payment
    _login(client, BOOKKEEPER_EMAIL, BOOKKEEPER_PASSWORD)
    txn_id = _seed_short_payment(client)

    page = client.get("/web/reconciliation").text
    assert "Only the account owner can write off" in page
    assert f"/web/reconciliation/{txn_id}/write-off-gap" not in page

    resp = client.post(f"/web/reconciliation/{txn_id}/write-off-gap", follow_redirects=False)
    assert resp.headers["location"].endswith("msg=writeoff_needs_owner")
    db = client.session_factory()
    assert db.query(CreditNote).count() == 0 and db.query(Payment).count() == 0
    assert db.query(AuditLog).filter(AuditLog.action == "write_off_gap_refused_needs_owner").count() == 1
    db.close()


def test_writing_off_requires_login(client):
    resp = client.post("/web/reconciliation/1/write-off-gap", follow_redirects=False)
    assert resp.status_code in (302, 303, 307) and "login" in resp.headers["location"]


def _cedar_ledger(client, with_two_exact: bool):
    from app.models.models import Organization
    from scripts.resolver_scenarios import Ledger
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    db = client.session_factory()
    ledger = Ledger(db, org=db.get(Organization, 1))
    if with_two_exact:
        cedar = ledger.customer("Cedar Cafe")
        ledger.invoice("INV-8001", cedar, "300.00")
        ledger.invoice("INV-8002", cedar, "300.00")
    ledger.invoice("INV-9000", ledger.customer("Birch Bistro"), "1000.00")
    ledger.bank("300.00", "WIRE 9921")
    db.close()


def test_the_page_warns_when_the_older_agents_suggestion_is_not_supported_by_the_resolver(client):
    """A 300 receipt with only a 1000 invoice open is offered as a 'partial payment' from the amount alone;
    the Resolver cannot support that, so the one-click button must ask first."""
    _cedar_ledger(client, with_two_exact=False)

    html = client.get("/web/reconciliation").text

    assert "The Resolver does not support this suggestion" in html
    assert "Apply it anyway?" in html


def test_no_partial_payment_is_suggested_when_two_invoices_fit_exactly(client):
    """Found by looking at the page: a 300 receipt that fits two 300 invoices exactly was offered as a
    'partial payment' of an unrelated 1000 invoice. It now offers the two invoices and nothing else."""
    _cedar_ledger(client, with_two_exact=True)

    html = client.get("/web/reconciliation").text

    assert "Apply to INV-8001" in html and "Apply to INV-8002" in html
    assert "partial payment toward" not in html and "Apply allocation" not in html


def test_the_page_does_not_warn_when_both_agree(client):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    _seed_bundle(client)
    html = client.get("/web/reconciliation").text
    assert "Resolver: proposal" in html and "does not support this suggestion" not in html


# --- Database backup (owner-only) ------------------------------------------------

def test_the_owner_downloads_a_backup_zip_and_it_is_audited(client):
    import io, json, zipfile
    from app.models.models import AuditLog
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    _seed_bundle(client)

    resp = client.post("/web/backup/download")

    assert resp.status_code == 200 and resp.headers["content-type"] == "application/zip"
    assert resp.headers["content-disposition"].startswith('attachment; filename="invoiceiq-backup-')
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        manifest = json.loads(zf.read("manifest.json"))
    assert manifest["tables"]["invoices"] == 3 and manifest["tables"]["users"] == 2
    db = client.session_factory()
    assert db.query(AuditLog).filter(AuditLog.action == "backup_download", AuditLog.performed_by == OWNER_EMAIL).count() == 1
    db.close()


def test_a_bookkeeper_cannot_download_a_backup(client):
    _login(client, BOOKKEEPER_EMAIL, BOOKKEEPER_PASSWORD)
    resp = client.post("/web/backup/download")
    assert resp.status_code == 403 and resp.headers["content-type"].startswith("application/json")


def test_downloading_a_backup_requires_login(client):
    resp = client.post("/web/backup/download", follow_redirects=False)
    assert resp.status_code in (302, 303, 307) and "login" in resp.headers["location"]


def test_a_backup_is_not_available_as_a_get(client):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    assert client.get("/web/backup/download").status_code == 405


def test_the_dashboard_nags_the_owner_about_backups_and_goes_quiet_after_one(client):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    assert "no backup has ever been downloaded" in client.get("/web/dashboard").text
    client.post("/web/backup/download")
    page = client.get("/web/dashboard").text
    assert "no backup has ever been downloaded" not in page and "last downloaded" in page


def test_the_dashboard_shows_a_bookkeeper_no_backup_controls(client):
    _login(client, BOOKKEEPER_EMAIL, BOOKKEEPER_PASSWORD)
    page = client.get("/web/dashboard").text
    assert "Download a backup" not in page and "no backup has ever" not in page


# --- On-account credit (overpayments and deposits) --------------------------------

def _seed_overpayment(client, memo="ACME CORPORATION INV-11001"):
    from app.models.models import Organization
    from scripts.resolver_scenarios import Ledger
    db = client.session_factory()
    ledger = Ledger(db, org=db.get(Organization, 1))
    acme = ledger.customer("Acme Corporation")
    ledger.invoice("INV-11001", acme, "400.00")
    txn_id = ledger.bank("450.00", memo).id
    ids = (acme.id, txn_id)
    db.close()
    return ids


def test_an_overpayment_can_be_kept_on_account_from_the_reconciliation_page(client):
    from app.models.models import AuditLog, OnAccountCredit, Payment
    _login(client, BOOKKEEPER_EMAIL, BOOKKEEPER_PASSWORD)
    customer_id, txn_id = _seed_overpayment(client)

    page = client.get("/web/reconciliation").text
    assert "overpayment" in page and f"/web/reconciliation/{txn_id}/keep-on-account" in page

    resp = client.post(f"/web/reconciliation/{txn_id}/keep-on-account", follow_redirects=False)
    assert resp.headers["location"].endswith("msg=kept_on_account")
    db = client.session_factory()
    assert [p.amount for p in db.query(Payment)] == [400] and db.query(OnAccountCredit).one().amount == 50
    assert db.query(AuditLog).filter(AuditLog.action == "keep_on_account", AuditLog.entity_id == txn_id).count() == 1
    db.close()

    party_page = client.get(f"/web/customers/{customer_id}").text
    assert "On-account credit" in party_page and "50.00 USD" in party_page


def test_the_credit_is_applied_from_the_invoice_page_and_misuse_is_refused(client):
    from app.models.models import OnAccountCredit, Payment
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    customer_id, txn_id = _seed_overpayment(client)
    client.get("/web/reconciliation")
    client.post(f"/web/reconciliation/{txn_id}/keep-on-account")

    db = client.session_factory()
    from scripts.resolver_scenarios import Ledger
    from app.models.models import Customer, Organization
    ledger = Ledger(db, org=db.get(Organization, 1))
    new_invoice = ledger.invoice("INV-NEXT", db.get(Customer, customer_id), "80.00")
    credit_id, new_id = db.query(OnAccountCredit).one().id, new_invoice.id
    db.close()

    page = client.get(f"/web/invoices/{new_id}").text
    assert "On-account credit" in page and "50.00 USD available" in page

    too_much = client.post(f"/web/invoices/{new_id}/apply-credit", data={"credit_id": credit_id, "amount": "60.00"}, follow_redirects=False)
    assert too_much.headers["location"].endswith("credit=invalid")
    assert "Nothing was applied" in client.get(too_much.headers["location"]).text

    ok = client.post(f"/web/invoices/{new_id}/apply-credit", data={"credit_id": credit_id, "amount": "50.00"}, follow_redirects=False)
    assert ok.headers["location"].endswith("credit=applied")
    assert "on-account credit was used" in client.get(ok.headers["location"]).text
    db = client.session_factory()
    assert sorted(p.method for p in db.query(Payment)) == ["bank_transfer", "on_account_credit"]
    db.close()


def test_only_the_owner_can_record_a_refund_of_credit(client):
    from app.models.models import OnAccountCredit
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    customer_id, txn_id = _seed_overpayment(client)
    client.get("/web/reconciliation")
    client.post(f"/web/reconciliation/{txn_id}/keep-on-account")
    db = client.session_factory()
    credit_id = db.query(OnAccountCredit).one().id
    db.close()

    assert "Record refund" in client.get(f"/web/customers/{customer_id}").text
    client.post(f"/web/credits/{credit_id}/refund", data={"amount": "20.00"})
    db = client.session_factory()
    assert db.query(OnAccountCredit).one().refunded_amount == 20
    db.close()

    _login(client, BOOKKEEPER_EMAIL, BOOKKEEPER_PASSWORD)
    assert "Record refund" not in client.get(f"/web/customers/{customer_id}").text
    assert client.post(f"/web/credits/{credit_id}/refund", data={"amount": "5.00"}).status_code == 403
    db = client.session_factory()
    assert db.query(OnAccountCredit).one().refunded_amount == 20
    db.close()


# --- Stripe refunds and disputes arriving by webhook ------------------------------------

def _paid_through_stripe(client, monkeypatch, invoice_number="REFUND-1"):
    from app.services import payment_service
    monkeypatch.setattr(payment_service, "STRIPE_WEBHOOK_SECRET", "whsec_test_secret")
    invoice_id, _ = _create_outgoing_invoice_get_token(client, invoice_number=invoice_number)
    event = _session_event(invoice_id, session_id="cs_refund")
    event["data"]["object"]["payment_intent"] = "pi_web"
    payload, headers = _signed(event)
    assert client.post("/stripe/webhook", content=payload, headers=headers).status_code == 200
    return invoice_id


def _post_event(client, event_type, obj):
    payload, headers = _signed({"id": "evt_" + event_type, "type": event_type, "data": {"object": obj}})
    return client.post("/stripe/webhook", content=payload, headers=headers)


def test_a_refund_webhook_makes_the_invoice_owe_again_and_shows_on_its_page(client, monkeypatch):
    from app.models.models import Invoice
    invoice_id = _paid_through_stripe(client, monkeypatch)

    assert _post_event(client, "charge.refunded", {"id": "ch_1", "payment_intent": "pi_web", "amount_refunded": 50000, "currency": "usd"}).status_code == 200

    db = client.session_factory()
    assert db.get(Invoice, invoice_id).payment_status.value == "unpaid"
    db.close()
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    page = client.get(f"/web/invoices/{invoice_id}").text
    assert "-500.00 USD via stripe_refund" in page


def test_the_same_refund_delivered_twice_is_recorded_once(client, monkeypatch):
    from app.models.models import Payment
    invoice_id = _paid_through_stripe(client, monkeypatch)
    for _ in range(3):
        _post_event(client, "charge.refunded", {"id": "ch_1", "payment_intent": "pi_web", "amount_refunded": 20000, "currency": "usd"})
    db = client.session_factory()
    assert [p.amount for p in db.query(Payment).filter(Payment.method == "stripe_refund")] == [-200]
    db.close()


def test_an_unsigned_refund_event_changes_nothing(client, monkeypatch):
    import json
    from app.models.models import Invoice
    invoice_id = _paid_through_stripe(client, monkeypatch)
    forged = json.dumps({"id": "evt_x", "type": "charge.refunded", "data": {"object": {"payment_intent": "pi_web", "amount_refunded": 50000, "currency": "usd"}}})
    assert client.post("/stripe/webhook", content=forged, headers={"stripe-signature": "forged"}).status_code == 400
    db = client.session_factory()
    assert db.get(Invoice, invoice_id).payment_status.value == "paid"
    db.close()


def test_an_open_dispute_is_flagged_to_the_owner_on_the_dashboard_until_it_closes(client, monkeypatch):
    invoice_id = _paid_through_stripe(client, monkeypatch, invoice_number="DISPUTE-1")
    dispute = {"id": "dp_web", "payment_intent": "pi_web", "amount": 50000, "currency": "usd", "status": "needs_response",
               "reason": "product_not_received", "evidence_details": {"due_by": 1_900_000_000}}
    _post_event(client, "charge.dispute.created", dispute)

    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    page = client.get("/web/dashboard").text
    assert "1 open card dispute" in page and "DISPUTE-1" in page and "product not received" in page and "respond by" in page

    _login(client, BOOKKEEPER_EMAIL, BOOKKEEPER_PASSWORD)
    assert "open card dispute" not in client.get("/web/dashboard").text         # owner-only

    _post_event(client, "charge.dispute.closed", {**dispute, "status": "lost"})
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    assert "open card dispute" not in client.get("/web/dashboard").text
    from app.models.models import Invoice
    db = client.session_factory()
    assert db.get(Invoice, invoice_id).payment_status.value == "unpaid"          # the lost dispute reversed the payment
    db.close()


# --- Published demo passwords on a real deployment --------------------------------

def _add_published_accounts(client):
    from app.security import accounts
    db = client.session_factory()
    for email, role in ((accounts.OWNER_EMAIL, UserRole.owner), (accounts.BOOKKEEPER_EMAIL, UserRole.bookkeeper)):
        db.add(User(organization_id=1, email=email, role=role, password_hash=hash_password(accounts.PUBLISHED_PASSWORDS[email])))
    db.commit()
    db.close()


def test_production_warns_the_owner_while_a_published_password_is_in_use(client, monkeypatch):
    from app.core import config
    _add_published_accounts(client)
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    monkeypatch.setattr(config, "APP_ENV", "production")
    page = client.get("/web/dashboard").text
    assert "Anyone can sign in to this site" in page and "owner@maplestreet.example" in page

    _login(client, BOOKKEEPER_EMAIL, BOOKKEEPER_PASSWORD)
    assert "Anyone can sign in" not in client.get("/web/dashboard").text         # the owner's to fix


def test_a_local_development_run_does_not_nag_about_demo_passwords(client, monkeypatch):
    from app.core import config
    _add_published_accounts(client)
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    monkeypatch.setattr(config, "APP_ENV", "development")
    assert "Anyone can sign in" not in client.get("/web/dashboard").text


def test_after_the_override_the_old_published_password_no_longer_signs_in(client, monkeypatch):
    from app.core import config
    from app.security import accounts
    _add_published_accounts(client)
    published = accounts.PUBLISHED_PASSWORDS[accounts.OWNER_EMAIL]
    assert _login(client, accounts.OWNER_EMAIL, published).status_code == 303
    client.cookies.clear()

    monkeypatch.setattr(config, "OWNER_PASSWORD", "a-long-new-owner-password")
    db = client.session_factory()
    accounts.apply_configured_passwords(db)
    db.close()

    assert _login(client, accounts.OWNER_EMAIL, published).status_code == 401
    assert _login(client, accounts.OWNER_EMAIL, "a-long-new-owner-password").status_code == 303


def test_the_demo_credentials_hint_is_hidden_in_production(client, monkeypatch):
    from app.core import config
    client.auto_login = False
    monkeypatch.setattr(config, "APP_ENV", "development")
    assert "Demo credentials" in client.get("/web/login").text
    monkeypatch.setattr(config, "APP_ENV", "production")
    assert "Demo credentials" not in client.get("/web/login").text


# --- Login hardening ---------------------------------------------------------------

def test_repeated_wrong_passwords_are_throttled_even_when_the_right_one_follows(client, monkeypatch):
    from app.core import config
    from app.models.models import AuditLog
    monkeypatch.setattr(config, "LOGIN_MAX_FAILURES_PER_SOURCE", 3)
    client.auto_login = False
    for _ in range(3):
        assert _login(client, OWNER_EMAIL, "wrong").status_code == 401

    locked = _login(client, OWNER_EMAIL, OWNER_PASSWORD)           # correct password, still refused while locked

    assert locked.status_code == 429 and "Too many failed attempts" in locked.text
    db = client.session_factory()
    assert db.query(AuditLog).filter(AuditLog.action == "login_locked").count() == 1
    db.close()


def test_the_login_page_will_not_send_you_to_another_website(client):
    client.auto_login = False
    resp = client.post("/web/login", data={"email": OWNER_EMAIL, "password": OWNER_PASSWORD, "next": "https://evil.example/steal"}, follow_redirects=False)
    assert resp.status_code == 303 and resp.headers["location"] == "/web/dashboard"


def test_the_session_cookie_is_marked_secure_in_production_only(client, monkeypatch):
    from app.core import config
    client.auto_login = False
    monkeypatch.setattr(config, "APP_ENV", "development")
    assert "secure" not in _login(client, OWNER_EMAIL, OWNER_PASSWORD).headers["set-cookie"].lower()
    client.cookies.clear()
    monkeypatch.setattr(config, "APP_ENV", "production")
    cookie = _login(client, OWNER_EMAIL, OWNER_PASSWORD).headers["set-cookie"].lower()
    assert "secure" in cookie and "httponly" in cookie and "samesite=lax" in cookie


def test_a_form_posted_from_another_site_changes_nothing(client):
    from app.models.models import Invoice
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    created = _incoming(client, "CSRF-1", 10)
    forged = client.post(f"/web/invoices/{created['id']}/delete", headers={"origin": "https://evil.example"}, follow_redirects=False)
    assert forged.status_code == 403
    db = client.session_factory()
    assert db.get(Invoice, created["id"]) is not None
    db.close()
    ok = client.post(f"/web/invoices/{created['id']}/delete", headers={"origin": "http://testserver"}, follow_redirects=False)
    assert ok.status_code == 303


# --- Account, users and API keys ------------------------------------------------------

def _other_browser(client):
    """A second, separate browser on the same app."""
    return TestClient(app)


def test_changing_your_password_keeps_you_signed_in_and_ends_other_sessions(client):
    _login(client, BOOKKEEPER_EMAIL, BOOKKEEPER_PASSWORD)
    other = _other_browser(client)
    _login(other, BOOKKEEPER_EMAIL, BOOKKEEPER_PASSWORD)
    assert other.get("/web/dashboard", follow_redirects=False).status_code == 200

    resp = client.post("/web/account/password", data={"current": BOOKKEEPER_PASSWORD, "new": "my-brand-new-password", "confirm": "my-brand-new-password"}, follow_redirects=False)

    assert resp.headers["location"].endswith("msg=changed")
    assert client.get("/web/dashboard", follow_redirects=False).status_code == 200       # this browser carries on
    assert other.get("/web/dashboard", follow_redirects=False).status_code == 303        # the other one is signed out
    assert "password was changed" in client.get("/web/account?msg=changed").text
    other.cookies.clear()
    assert _login(other, BOOKKEEPER_EMAIL, BOOKKEEPER_PASSWORD).status_code == 401


def test_only_the_owner_sees_and_uses_user_management(client):
    _login(client, BOOKKEEPER_EMAIL, BOOKKEEPER_PASSWORD)
    assert client.get("/web/users").status_code == 403
    assert client.post("/web/users", data={"email": "x@y.example", "role": "owner", "password": "a-good-long-password"}).status_code == 403
    assert client.post("/web/api-keys", data={"name": "x"}).status_code == 403
    assert 'href="/web/users"' not in client.get("/web/dashboard").text


def test_the_owner_adds_a_user_who_can_then_sign_in_and_removes_them(client):
    from app.models.models import AuditLog
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    client.post("/web/users", data={"email": "temp@y.example", "role": "bookkeeper", "password": "a-good-long-password"})
    other = _other_browser(client)
    assert _login(other, "temp@y.example", "a-good-long-password").status_code == 303
    db = client.session_factory()
    uid = db.query(User).filter(User.email == "temp@y.example").one().id
    db.close()

    client.post(f"/web/users/{uid}/delete")

    assert other.get("/web/dashboard", follow_redirects=False).status_code == 303
    db = client.session_factory()
    assert {r.action for r in db.query(AuditLog).filter(AuditLog.entity_type == "user", AuditLog.entity_id == uid)} == {"create", "delete"}
    db.close()


def test_an_api_key_is_shown_once_works_for_the_api_and_stops_when_revoked(client):
    import re
    from app.models.models import ApiKey, AuditLog
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    page = client.post("/web/api-keys", data={"name": "accounting sync"})
    key = re.search(r"(iq_[A-Za-z0-9_\-]{30,})", page.text).group(1)
    assert key not in client.get("/web/users").text                      # never shown again

    script = _other_browser(client)                                      # no cookies at all
    auth = {"Authorization": f"Bearer {key}"}
    created = script.post("/invoices", json={**_NEW_INVOICE, "invoice_number": "BY-KEY"}, headers=auth)
    assert created.status_code == 201
    invoice_id = created.json()["id"]
    assert script.get("/invoices", headers=auth).status_code == 200
    # a key is never an owner, and the web pages do not accept keys at all
    assert script.put(f"/invoices/{invoice_id}", json={"invoice_status": "approved"}, headers=auth).status_code == 403
    assert script.get("/web/dashboard", headers=auth, follow_redirects=False).status_code == 303
    db = client.session_factory()
    assert db.query(AuditLog).filter(AuditLog.performed_by == "api-key:accounting sync").count() == 1
    key_id = db.query(ApiKey).one().id
    db.close()

    client.post(f"/web/api-keys/{key_id}/revoke")
    assert script.get("/invoices", headers=auth).status_code == 401


def test_a_bad_key_is_refused_even_with_a_valid_session(client):
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    assert client.get("/invoices", headers={"Authorization": "Bearer iq_not-a-real-key"}).status_code == 401


# --- Database expiry reminder ------------------------------------------------------

@pytest.mark.parametrize("days,expected", [(3, "expires in 3 days"), (1, "expires in 1 day "), (-2, "passed its expiry date"), (60, None)])
def test_the_owner_is_warned_before_the_database_expires(client, monkeypatch, days, expected):
    from datetime import timedelta
    from app.core import config
    from app.utils.time import utcnow_naive
    monkeypatch.setattr(config, "DATABASE_EXPIRES_ON", (utcnow_naive().date() + timedelta(days=days)).isoformat())
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    page = client.get("/web/dashboard").text
    assert (expected in page) if expected else ("database expires" not in page.lower())


def test_no_date_or_a_bad_date_shows_nothing_and_bookkeepers_never_see_it(client, monkeypatch):
    from app.core import config
    from app.utils.time import utcnow_naive
    _login(client, OWNER_EMAIL, OWNER_PASSWORD)
    for value in ("", "next month"):
        monkeypatch.setattr(config, "DATABASE_EXPIRES_ON", value)
        assert "expiry date" not in client.get("/web/dashboard").text
    monkeypatch.setattr(config, "DATABASE_EXPIRES_ON", utcnow_naive().date().isoformat())
    _login(client, BOOKKEEPER_EMAIL, BOOKKEEPER_PASSWORD)
    assert "The database expires" not in client.get("/web/dashboard").text
