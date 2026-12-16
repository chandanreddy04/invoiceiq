"""
Server-rendered HTML pages. Every route here either reads via the
shared service layer or builds a Pydantic schema from form data and
hands it to the exact same invoice_service functions the JSON API
uses - so validation and totals math behave identically no matter
which interface was used.

Every route except /login itself requires a logged-in user
(Depends(require_login)); approve/reject additionally requires the
owner role (Depends(require_owner)) - see app/security/deps.py.
"""

import csv
import io
import json
import logging
import mimetypes
import uuid
from pathlib import Path
from datetime import date
from decimal import Decimal, InvalidOperation

from fastapi import APIRouter, Depends, HTTPException, Request, Response, UploadFile, File, Form
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from app.core import config
from app.core.config import UPLOAD_DIR, MAX_UPLOAD_SIZE_BYTES, MAX_UPLOAD_SIZE_MB, GROQ_API_KEY
from app.utils.time import utcnow_naive
from app.database.session import get_db
from app.models.models import (
    Invoice, Customer, Vendor, InvoiceDirection, PaymentStatus, InvoiceStatus,
    FraudFlag, AgentLog, Communication, ApprovalRequest, User, AuditLog, CreditNote, BankTransaction,
    SuggestedAllocation, UserRole, OnAccountCredit, ApiKey, CustomerReply, PaymentPromise,
)
from app.schemas.invoice import InvoiceCreate, InvoiceItemCreate, InvoiceUpdate
from app.schemas.party import VendorCreate, CustomerCreate
from app.services import invoice_service, extraction_service, llm_extraction_service, invoice_pdf_service, email_service, recurring_invoice_service, credit_note_service, bank_import_service, resolver_case_service, document_service, backup_service, on_account_service, payment_service, user_service, api_key_service, balance_service, total_check_service
from app.schemas.recurring_invoice import RecurringInvoiceCreate
from app.services.validation_service import InvoiceValidationError, OwnerApprovalNeeded
from app.agents import orchestrator, communication_agent, payment_ap_agent, collections_agent, fraud_risk_agent, reconciliation_agent, cash_application_agent, customer_reply_agent
from app.tools import invoice_tools
from app.security.auth import verify_password, create_session_token
from app.security import accounts, approval_limit
from app.security.request_checks import client_address, safe_next
from app.security.throttle import login_throttle
from app.security.deps import require_login, require_owner, get_current_user, SESSION_COOKIE_NAME

router = APIRouter(prefix="/web", tags=["web"])
templates = Jinja2Templates(directory="app/templates")
templates.env.filters["money"] = invoice_tools.format_money_by_currency
templates.env.globals["needs_owner"] = approval_limit.needs_owner
templates.env.globals["approval_limit"] = approval_limit.limit
logger = logging.getLogger(__name__)

DEFAULT_ORG_ID = 1


def _parse_items_from_form(form) -> list[InvoiceItemCreate]:
    """The line-items table on the New/Edit Invoice and Recurring Invoice
    forms grows dynamically (one row at a time, as the last row gets
    filled in) rather than showing a fixed block of empty boxes, so this
    needs to read well past whatever the smallest real invoice would
    need - 50 is a generous ceiling, not an expected typical count."""
    items = []
    for i in range(50):
        desc = (form.get(f"item_description_{i}") or "").strip()
        if not desc:
            continue
        try:
            qty = Decimal(form.get(f"item_quantity_{i}") or "0")
            price = Decimal(form.get(f"item_unit_price_{i}") or "0")
        except InvalidOperation:
            continue
        items.append(InvoiceItemCreate(description=desc, quantity=qty, unit_price=price))
    return items


def _match_vendor(vendors: list, extracted_name: str | None, extracted_tax_id: str | None) -> tuple[int | None, str | None]:
    """Tax ID is checked first and wins outright when it matches - two
    real businesses never share a real tax ID, but they can easily
    share a near-identical name (a franchise, a rebrand, a typo in the
    extraction). Falls back to a case/whitespace-insensitive name
    match only when no tax ID match was found. Returns (vendor_id,
    matched_by) - matched_by is "tax_id" | "name" | None, reported
    separately from "did the document merely contain a tax ID" so the
    review page never claims a tax-ID match that didn't actually
    happen (e.g. the document has one, but the matched vendor's own
    record doesn't, so the real match was by name)."""
    tax_id = (extracted_tax_id or "").strip().lower()
    if tax_id:
        for v in vendors:
            if v.tax_id and v.tax_id.strip().lower() == tax_id:
                return v.id, "tax_id"

    name = (extracted_name or "").strip().lower()
    if name:
        for v in vendors:
            if v.name.strip().lower() == name:
                return v.id, "name"

    return None, None


def _enrich_vendor_if_blank(vendor: Vendor, form) -> None:
    """A vendor matched by name (or picked manually) can still be
    missing its address/Tax ID - filling those in from THIS invoice's
    extraction closes a real gap otherwise: a vendor identified purely
    by name would never pick up its Tax ID just because a later
    invoice happened to print one. Only ever fills in a field that was
    genuinely blank - never overwrites a value already on file, even
    if this extraction disagrees with it."""
    extracted_address = (form.get("extracted_vendor_address") or "").strip()
    extracted_tax_id = (form.get("extracted_vendor_tax_id") or "").strip()
    if not vendor.address and extracted_address:
        vendor.address = extracted_address
    if not vendor.tax_id and extracted_tax_id:
        vendor.tax_id = extracted_tax_id


def _resolve_or_create_vendor(db: Session, org_id: int, form) -> int:
    """An explicit vendor_id from the review page's dropdown always
    wins - a human deciding "use this existing vendor" beats a guess.
    That vendor still gets enriched with any address/Tax ID this
    invoice's extraction found and it was missing (see
    _enrich_vendor_if_blank). Otherwise, if extraction found a vendor
    name that didn't match anyone on file, create that vendor now
    (with whatever address/tax ID were also extracted) - the same
    record a human would end up with by going to the Vendors page and
    adding it themselves first, just without the extra trip."""
    vendor_id = form.get("vendor_id")
    if vendor_id:
        vendor_id = int(vendor_id)
        vendor = db.get(Vendor, vendor_id)
        if vendor is not None:
            _enrich_vendor_if_blank(vendor, form)
            db.commit()
        return vendor_id

    extracted_name = (form.get("extracted_vendor_name") or "").strip()
    if not extracted_name:
        raise InvoiceValidationError("No vendor selected, and no vendor name was extracted to create one from.")

    new_vendor = Vendor(
        organization_id=org_id, name=extracted_name,
        address=(form.get("extracted_vendor_address") or "").strip() or None,
        tax_id=(form.get("extracted_vendor_tax_id") or "").strip() or None,
    )
    db.add(new_vendor)
    db.commit()
    db.refresh(new_vendor)
    return new_vendor.id


def _audit(db: Session, entity_type: str, entity_id: int, action: str, performed_by: str, details: dict | None = None):
    db.add(AuditLog(
        entity_type=entity_type, entity_id=entity_id, action=action,
        performed_by=performed_by, details_json=json.dumps(details) if details else None,
    ))
    db.commit()


# --- Auth --------------------------------------------------------------

@router.get("/login", response_class=HTMLResponse)
def web_login_form(request: Request, next: str = "/web/dashboard", db: Session = Depends(get_db)):
    if get_current_user(request, db) is not None:
        return RedirectResponse(safe_next(next), status_code=303)
    return templates.TemplateResponse("login.html", {"request": request, "next": next, "show_demo_hint": config.APP_ENV != "production"})


@router.post("/login", response_class=HTMLResponse)
def web_login_submit(
    request: Request, email: str = Form(...), password: str = Form(...),
    next: str = Form("/web/dashboard"), db: Session = Depends(get_db),
):
    next = safe_next(next)
    source = client_address(request)

    def refused(message: str, status: int):
        return templates.TemplateResponse(
            "login.html", {"request": request, "next": next, "error": message}, status_code=status
        )

    wait = login_throttle.retry_after(email, source)
    if wait:
        # Checked BEFORE the password, so guesses made while locked out learn nothing.
        return refused(f"Too many failed attempts. Try again in {max(1, round(wait / 60))} minute(s).", 429)
    user = db.query(User).filter(User.email == email).first()
    if user is None or not verify_password(password, user.password_hash):
        login_throttle.record_failure(email, source)
        if login_throttle.retry_after(email, source):
            _audit(db, "user", user.id if user else 0, "login_locked", email[:255], {"source": source[:100]})
        return refused("Invalid email or password.", 401)
    login_throttle.record_success(email, source)
    resp = RedirectResponse(next, status_code=303)
    _set_session_cookie(resp, user)
    return resp


def _set_session_cookie(resp, user: User) -> None:
    resp.set_cookie(
        SESSION_COOKIE_NAME, create_session_token(user.id, user.password_hash),
        httponly=True, samesite="lax",
        secure=config.APP_ENV == "production",      # never sent over plain http on a deployment
    )


@router.get("/logout")
def web_logout():
    resp = RedirectResponse("/web/login", status_code=303)
    resp.delete_cookie(SESSION_COOKIE_NAME)
    return resp


# --- Accounts, users and API keys ----------------------------------------

# Fixed sentences for fixed codes: the query string can never put text on the page.
_ACCOUNT_NOTICES = {
    "changed": ("success", "Your password was changed. Any other session signed in with the old one has ended."),
    "wrong_current": ("error", "Your current password was not right."),
    "mismatch": ("error", "The two new passwords do not match."),
    "too_short": ("error", f"Use at least {accounts.MIN_PASSWORD_LENGTH} characters."),
    "published": ("error", "That password is published in the project's code. Choose another."),
    "bad_email": ("error", "That is not an email address."),
    "bad_role": ("error", "Unknown role."),
    "email_taken": ("error", "There is already a user with that email."),
    "self": ("error", "You cannot remove yourself."),
    "last_owner": ("error", "There must always be at least one owner."),
    "user_added": ("success", "User added."),
    "password_reset": ("success", "Password set. Their other sessions have ended."),
    "user_removed": ("success", "User removed, along with any API keys they created."),
    "key_revoked": ("success", "Key revoked. It stops working immediately."),
}


@router.get("/account", response_class=HTMLResponse)
def web_account(request: Request, msg: str = "", current_user: User = Depends(require_login)):
    return templates.TemplateResponse("account.html", {
        "request": request, "current_user": current_user, "notice": _ACCOUNT_NOTICES.get(msg),
        "min_length": accounts.MIN_PASSWORD_LENGTH,
    })


@router.post("/account/password")
def web_change_password(
    current: str = Form(...), new: str = Form(...), confirm: str = Form(...),
    db: Session = Depends(get_db), current_user: User = Depends(require_login),
):
    try:
        user_service.change_own_password(db, current_user, current, new, confirm)
    except user_service.UserError as e:
        return RedirectResponse(f"/web/account?msg={e.code}", status_code=303)
    _audit(db, "user", current_user.id, "password_changed", current_user.email)
    resp = RedirectResponse("/web/account?msg=changed", status_code=303)
    _set_session_cookie(resp, current_user)          # their own session carries on; every other one has ended
    return resp


def _users_page(request: Request, db: Session, current_user: User, msg: str = "", new_key: str | None = None):
    return templates.TemplateResponse("users.html", {
        "request": request, "current_user": current_user, "notice": _ACCOUNT_NOTICES.get(msg), "new_key": new_key,
        "users": db.query(User).filter(User.organization_id == current_user.organization_id).order_by(User.email).all(),
        "keys": api_key_service.list_keys(db, current_user.organization_id), "min_length": accounts.MIN_PASSWORD_LENGTH,
    })


def _own_org_user(db: Session, user_id: int, current_user: User) -> User:
    target = db.get(User, user_id)
    if target is None or target.organization_id != current_user.organization_id:
        raise HTTPException(status_code=404, detail="User not found.")
    return target


@router.get("/users", response_class=HTMLResponse)
def web_users(request: Request, msg: str = "", db: Session = Depends(get_db), current_user: User = Depends(require_owner)):
    return _users_page(request, db, current_user, msg)


@router.post("/users")
def web_add_user(
    email: str = Form(...), role: str = Form(...), password: str = Form(...),
    db: Session = Depends(get_db), current_user: User = Depends(require_owner),
):
    try:
        user = user_service.create_user(db, current_user.organization_id, email, role, password)
    except user_service.UserError as e:
        return RedirectResponse(f"/web/users?msg={e.code}", status_code=303)
    _audit(db, "user", user.id, "create", current_user.email, {"email": user.email, "role": user.role.value})
    return RedirectResponse("/web/users?msg=user_added", status_code=303)


@router.post("/users/{user_id}/password")
def web_reset_user_password(user_id: int, password: str = Form(...), db: Session = Depends(get_db), current_user: User = Depends(require_owner)):
    target = _own_org_user(db, user_id, current_user)
    try:
        user_service.reset_password(db, target, password)
    except user_service.UserError as e:
        return RedirectResponse(f"/web/users?msg={e.code}", status_code=303)
    _audit(db, "user", target.id, "password_reset", current_user.email)
    resp = RedirectResponse("/web/users?msg=password_reset", status_code=303)
    if target.id == current_user.id:
        _set_session_cookie(resp, target)
    return resp


@router.post("/users/{user_id}/delete")
def web_delete_user(user_id: int, db: Session = Depends(get_db), current_user: User = Depends(require_owner)):
    target = _own_org_user(db, user_id, current_user)
    email = target.email
    try:
        user_service.delete_user(db, current_user, target)
    except user_service.UserError as e:
        return RedirectResponse(f"/web/users?msg={e.code}", status_code=303)
    _audit(db, "user", user_id, "delete", current_user.email, {"email": email})
    return RedirectResponse("/web/users?msg=user_removed", status_code=303)


@router.post("/api-keys", response_class=HTMLResponse)
def web_create_api_key(request: Request, name: str = Form(...), db: Session = Depends(get_db), current_user: User = Depends(require_owner)):
    row, secret = api_key_service.create_key(db, current_user.organization_id, name, current_user.email)
    _audit(db, "api_key", row.id, "create", current_user.email, {"name": row.name})
    # Rendered directly, never redirected: the key must not end up in an address or a log.
    return _users_page(request, db, current_user, new_key=secret)


@router.post("/api-keys/{key_id}/revoke")
def web_revoke_api_key(key_id: int, db: Session = Depends(get_db), current_user: User = Depends(require_owner)):
    row = db.get(ApiKey, key_id)
    if row is None or row.organization_id != current_user.organization_id:
        raise HTTPException(status_code=404, detail="Key not found.")
    api_key_service.revoke(db, row)
    _audit(db, "api_key", key_id, "revoke", current_user.email)
    return RedirectResponse("/web/users?msg=key_revoked", status_code=303)


# --- Dashboard -----------------------------------------------------------

@router.get("/dashboard", response_class=HTMLResponse)
def web_dashboard(request: Request, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    stats = invoice_tools.get_dashboard_stats(db, DEFAULT_ORG_ID)
    is_owner = current_user.role == UserRole.owner
    backup = backup_service.backup_status(db) if is_owner else None
    expiry = backup_service.expiry_warning() if is_owner else None
    disputes = payment_service.open_disputes(db) if is_owner else []
    # Only on a production deployment: locally the published demo passwords are the point.
    published = accounts.accounts_using_published_password(db) if is_owner and config.APP_ENV == "production" else []
    return templates.TemplateResponse("dashboard.html", {
        "request": request, "stats": stats, "backup": backup, "disputes": disputes, "current_user": current_user,
        "published_password_accounts": published, "database_expiry": expiry,
    })


@router.post("/backup/download")
def web_download_backup(db: Session = Depends(get_db), current_user: User = Depends(require_owner)):
    """Owner-only: the whole database plus every stored document, as one ZIP
    (see backup_service for what it holds and why it is sensitive). A POST,
    not a link, so a prefetching browser or a pasted URL can never trigger
    an export. Each download is audit-logged and is what the Dashboard's
    "last backup" reads."""
    archive = backup_service.create_backup(db)
    size = archive.seek(0, 2)
    archive.seek(0)
    backup_service.record_backup(db, current_user.email, size)

    def chunks():
        try:
            while block := archive.read(1024 * 1024):
                yield block
        finally:
            archive.close()

    stamp = utcnow_naive().strftime("%Y-%m-%d-%H%M")
    return StreamingResponse(chunks(), media_type="application/zip", headers={
        "Content-Disposition": f'attachment; filename="invoiceiq-backup-{stamp}.zip"', "Content-Length": str(size),
    })


# --- Invoices --------------------------------------------------------------

@router.get("/invoices", response_class=HTMLResponse)
def web_list_invoices(
    request: Request,
    direction: str | None = None,
    payment_status: str | None = None,
    q: str | None = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_login),
):
    invoices = invoice_service.list_invoices(
        db,
        DEFAULT_ORG_ID,
        InvoiceDirection(direction) if direction else None,
        PaymentStatus(payment_status) if payment_status else None,
        q=q,
    )
    return templates.TemplateResponse(
        "invoices_list.html",
        {"request": request, "invoices": invoices, "direction": direction, "payment_status": payment_status, "q": q, "current_user": current_user},
    )


@router.get("/invoices/export.csv")
def web_export_invoices_csv(
    direction: str | None = None,
    payment_status: str | None = None,
    q: str | None = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_login),
):
    """A real, buildable piece of "accounting ecosystem integration" -
    a full QuickBooks/Xero OAuth sync needs developer credentials on
    their platforms this project doesn't have, but CSV is genuinely how
    most accounting software actually imports data, QuickBooks and Xero
    both included. Respects whatever filter is active on the Invoices
    page, so exporting "just what I'm looking at" works for free."""
    invoices = invoice_service.list_invoices(
        db, DEFAULT_ORG_ID,
        InvoiceDirection(direction) if direction else None,
        PaymentStatus(payment_status) if payment_status else None,
        q=q,
    )
    # Read every field into plain Python values *before* returning -
    # StreamingResponse iterates its generator only after this function
    # has already returned, by which point the request-scoped `db`
    # session (Depends(get_db)) has closed. A real bug caught by testing:
    # touching a lazy-loaded ORM attribute (like .vendor) from inside the
    # generator raised DetachedInstanceError, since there was no open
    # session left to run that query.
    rows = [
        (
            inv.invoice_number, inv.direction.value,
            inv.vendor.name if inv.vendor else (inv.customer.name if inv.customer else ""),
            inv.invoice_date, inv.due_date, inv.subtotal, inv.tax, inv.discount, inv.total, inv.currency,
            inv.payment_status.value, inv.invoice_status.value,
            f"{inv.risk_score:.3f}" if inv.risk_score is not None else "",
        )
        for inv in invoices
    ]

    def _generate():
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow([
            "Invoice Number", "Direction", "Party", "Invoice Date", "Due Date",
            "Subtotal", "Tax", "Discount", "Total", "Currency",
            "Payment Status", "Invoice Status", "Risk Score",
        ])
        yield buffer.getvalue()
        for row in rows:
            buffer.seek(0); buffer.truncate(0)
            writer.writerow(row)
            yield buffer.getvalue()

    return StreamingResponse(
        _generate(), media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=invoiceiq_invoices.csv"},
    )


@router.get("/invoices/export/general-ledger.csv")
def web_export_general_ledger_csv(
    direction: str | None = None,
    payment_status: str | None = None,
    q: str | None = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_login),
):
    """Line-item-level export instead of one row per invoice - the shape
    an actual GL import wants, since posting to the right expense
    category happens at the line-item level, not the invoice level."""
    invoices = invoice_service.list_invoices(
        db, DEFAULT_ORG_ID,
        InvoiceDirection(direction) if direction else None,
        PaymentStatus(payment_status) if payment_status else None,
        q=q,
    )
    # Same fix as the invoice export above: materialize every field into
    # plain Python values now, while the session is still open, since the
    # generator below only runs after this function has already returned.
    rows = [
        (
            inv.invoice_number, inv.invoice_date,
            inv.vendor.name if inv.vendor else (inv.customer.name if inv.customer else ""),
            item.description, item.category or "", item.quantity, item.unit_price, item.line_total, inv.currency,
        )
        for inv in invoices
        for item in inv.items
    ]

    def _generate():
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow([
            "Invoice Number", "Invoice Date", "Party", "Line Description",
            "Category", "Quantity", "Unit Price", "Line Total", "Currency",
        ])
        yield buffer.getvalue()
        for row in rows:
            buffer.seek(0); buffer.truncate(0)
            writer.writerow(row)
            yield buffer.getvalue()

    return StreamingResponse(
        _generate(), media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=invoiceiq_general_ledger.csv"},
    )


@router.post("/invoices/bulk-mark-paid")
async def web_bulk_mark_paid(request: Request, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    form = await request.form()
    invoice_ids = [int(v) for v in form.getlist("invoice_ids")]
    refused = 0
    for invoice_id in invoice_ids:
        invoice = db.query(Invoice).filter(Invoice.id == invoice_id, Invoice.organization_id == DEFAULT_ORG_ID).first()
        if invoice is None:
            continue
        try:
            invoice_service.update_invoice(
                db, invoice, InvoiceUpdate(payment_status=PaymentStatus.paid), is_owner=current_user.role == UserRole.owner,
            )
        except OwnerApprovalNeeded:
            refused += 1
            _audit(db, "invoice", invoice.id, "mark_paid_refused_needs_owner", current_user.email)
            continue
        _audit(db, "invoice", invoice.id, "bulk_mark_paid", current_user.email)

    from urllib.parse import urlencode
    keep = {k: v for k in ("direction", "payment_status", "q") if (v := form.get(k))}
    if refused:
        keep["needs_owner"] = refused
    qs = urlencode(keep)
    return RedirectResponse(f"/web/invoices{'?' + qs if qs else ''}", status_code=303)


@router.get("/invoices/new", response_class=HTMLResponse)
def web_new_invoice_form(request: Request, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    vendors = db.query(Vendor).filter(Vendor.organization_id == DEFAULT_ORG_ID).all()
    customers = db.query(Customer).filter(Customer.organization_id == DEFAULT_ORG_ID).all()
    return templates.TemplateResponse(
        "invoice_form.html",
        {"request": request, "invoice": None, "vendors": vendors, "customers": customers, "values": {},
         "line_items": None, "extraction": None,
         "form_action": "/web/invoices/new", "current_user": current_user,
         "suggested_invoice_number": invoice_service.suggest_next_invoice_number(db, DEFAULT_ORG_ID)},
    )


@router.post("/invoices/new/upload", response_class=HTMLResponse)
async def web_new_invoice_upload(
    request: Request, file: UploadFile = File(...), db: Session = Depends(get_db), current_user: User = Depends(require_login)
):
    """The Upload Invoice page used to be a separate destination from
    New Invoice, even though both do the same thing - add a new
    (incoming) invoice, just with or without a PDF to extract from
    first. This folds the extraction step directly into the New
    Invoice page: it re-renders the same invoice_form.html, pre-filled
    from whatever was extracted, instead of a separate review page."""
    vendors = db.query(Vendor).filter(Vendor.organization_id == DEFAULT_ORG_ID).all()
    customers = db.query(Customer).filter(Customer.organization_id == DEFAULT_ORG_ID).all()

    def _blank_form_with_error(error: str):
        return templates.TemplateResponse(
            "invoice_form.html",
            {"request": request, "invoice": None, "vendors": vendors, "customers": customers, "values": {},
             "line_items": None, "extraction": None, "error": error,
             "form_action": "/web/invoices/new", "current_user": current_user,
             "suggested_invoice_number": invoice_service.suggest_next_invoice_number(db, DEFAULT_ORG_ID)},
            status_code=422,
        )

    # ".pdf" always goes through the text pipeline first; a scanned PDF
    # with no text layer falls through to the same vision path a direct
    # image upload takes (see has_extractable_text() below) - one extra
    # branch, not a second copy of this route.
    UPLOAD_EXTENSION_KINDS = {".pdf": "pdf", ".jpg": "image", ".jpeg": "image", ".png": "image"}
    filename = (file.filename or "").lower()
    ext = next((e for e in UPLOAD_EXTENSION_KINDS if filename.endswith(e)), None)
    if ext is None:
        return _blank_form_with_error("Only PDF, JPG, or PNG files are supported.")

    file_bytes = await file.read()
    if len(file_bytes) > MAX_UPLOAD_SIZE_BYTES:
        return _blank_form_with_error(f"File is larger than the {MAX_UPLOAD_SIZE_MB}MB limit.")

    # Keep the original upload, under a generated name - never the
    # client-supplied filename, which closes off path traversal
    # (e.g. "../../etc/passwd.pdf") entirely rather than trying to
    # sanitize it. It is stored in the DATABASE so it survives a redeploy
    # (see document_service); documents abandoned before an invoice was
    # created are cleared out after a grace period.
    saved_name = document_service.save_document(db, DEFAULT_ORG_ID, file_bytes, ext)
    document_service.purge_orphans(db)

    raw_text = ""
    image_bytes = None
    if UPLOAD_EXTENSION_KINDS[ext] == "pdf":
        try:
            raw_text = extraction_service.extract_text_from_pdf(file_bytes)
        except Exception:
            logger.exception("Failed to read PDF %s", saved_name)
            return _blank_form_with_error("Could not read this PDF - it may be corrupted or password-protected.")
        if not extraction_service.has_extractable_text(raw_text):
            try:
                image_bytes = extraction_service.render_pdf_page_to_image(file_bytes)
            except Exception:
                logger.exception("Failed to render scanned PDF page %s", saved_name)
                return _blank_form_with_error("Could not read this PDF - it has no text layer, and the page itself couldn't be rendered as an image either.")
    else:
        image_bytes = file_bytes

    if image_bytes is not None:
        try:
            vision_result = llm_extraction_service.extract_invoice_from_image(image_bytes)
            extracted = {
                "method": "llm_vision",
                "vendor_name": vision_result.vendor_name,
                "vendor_address": vision_result.vendor_address,
                "vendor_tax_id": vision_result.vendor_tax_id,
                "invoice_number": vision_result.invoice_number,
                "invoice_date": vision_result.invoice_date,
                "due_date": vision_result.due_date,
                "currency": vision_result.currency,
                "tax": vision_result.tax,
                "discount": vision_result.discount,
                "line_items": [item.model_dump() for item in vision_result.line_items],
                "total": vision_result.total,
            }
        except llm_extraction_service.LLMUnavailableError as e:
            # No naive fallback is possible here, unlike the text path
            # below - the entire reason this branch runs is that there's
            # no text to regex-parse (see has_extractable_text()).
            logger.info("Vision extraction unavailable, no fallback possible: %s", e)
            return _blank_form_with_error(
                "Could not read this document - the vision AI is unavailable right now, "
                "and there's no text layer here to fall back to. Try again shortly, or enter this invoice manually."
            )
    else:
        try:
            llm_result = llm_extraction_service.extract_invoice_with_llm(raw_text)
            extracted = {
                "method": "llm",
                "vendor_name": llm_result.vendor_name,
                "vendor_address": llm_result.vendor_address,
                "vendor_tax_id": llm_result.vendor_tax_id,
                "invoice_number": llm_result.invoice_number,
                "invoice_date": llm_result.invoice_date,
                "due_date": llm_result.due_date,
                "currency": llm_result.currency,
                "tax": llm_result.tax,
                "discount": llm_result.discount,
                "line_items": [item.model_dump() for item in llm_result.line_items],
                "total": llm_result.total,
            }
        except llm_extraction_service.LLMUnavailableError as e:
            logger.info("Falling back to naive regex extraction: %s", e)
            naive = extraction_service.naive_parse_invoice_fields(raw_text)
            extracted = {
                "method": "regex_fallback",
                "vendor_name": naive.vendor_name,
                "vendor_address": naive.vendor_address,
                "vendor_tax_id": naive.vendor_tax_id,
                "invoice_number": naive.invoice_number,
                "invoice_date": naive.invoice_date.isoformat() if naive.invoice_date else None,
                "due_date": naive.due_date.isoformat() if naive.due_date else None,
                "currency": "USD",
                "tax": 0,
                "discount": 0,
                "line_items": [],
                "total": naive.total,
            }

    matched_vendor_id, matched_by = _match_vendor(vendors, extracted.get("vendor_name"), extracted.get("vendor_tax_id"))

    values = {
        "direction": "incoming",
        "vendor_id": matched_vendor_id,
        "invoice_number": extracted.get("invoice_number") or "",
        "invoice_date": extracted.get("invoice_date") or "",
        "due_date": extracted.get("due_date") or "",
        "currency": extracted.get("currency") or "USD",
        "tax": extracted.get("tax") or 0,
        "discount": extracted.get("discount") or 0,
    }
    extraction = {
        "method": extracted["method"],
        "vendor_name": extracted.get("vendor_name"),
        "vendor_address": extracted.get("vendor_address"),
        "vendor_tax_id": extracted.get("vendor_tax_id"),
        "raw_text": raw_text if extracted["method"] != "llm_vision" else None,
        "matched_vendor_id": matched_vendor_id,
        "matched_by": matched_by,
        "saved_pdf_filename": saved_name,
        "llm_backend_label": _llm_vision_backend_label() if extracted["method"] == "llm_vision" else _llm_backend_label(),
    }

    return templates.TemplateResponse(
        "invoice_form.html",
        {
            "request": request, "invoice": None, "vendors": vendors, "customers": customers,
            "values": values, "line_items": extracted.get("line_items"), "extraction": extraction,
            "total_check": total_check_service.check(
                extracted["line_items"], values["tax"], values["discount"], extracted.get("total"),
            ),
            "form_action": "/web/invoices/new", "current_user": current_user,
            "suggested_invoice_number": invoice_service.suggest_next_invoice_number(db, DEFAULT_ORG_ID),
        },
    )


def _llm_backend_label() -> str:
    """A real, found-live inaccuracy: this page used to hardcode "the
    local LLM (phi3.5)" regardless of which backend actually served the
    request - true locally, but flatly wrong on the cloud deployment,
    which has no local model at all and runs on Groq instead."""
    return f"Groq ({llm_extraction_service.MODEL_NAME})" if GROQ_API_KEY else f"the local LLM ({llm_extraction_service.MODEL_NAME})"


def _llm_vision_backend_label() -> str:
    """Same idea as _llm_backend_label() above, for the vision model
    used when there's no text layer to read (see has_extractable_text())."""
    return f"Groq ({llm_extraction_service.VISION_MODEL_NAME})" if GROQ_API_KEY else f"the local vision LLM ({llm_extraction_service.VISION_MODEL_NAME})"


@router.post("/invoices/new", response_class=HTMLResponse)
async def web_create_invoice(request: Request, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    form = await request.form()
    items = _parse_items_from_form(form)
    vendors = db.query(Vendor).filter(Vendor.organization_id == DEFAULT_ORG_ID).all()
    customers = db.query(Customer).filter(Customer.organization_id == DEFAULT_ORG_ID).all()
    direction = form.get("direction")

    def _retry_render(error: str, vendor_id_for_dropdown: int | None):
        values = {
            "direction": direction,
            "invoice_number": form.get("invoice_number"),
            "invoice_date": form.get("invoice_date"),
            "due_date": form.get("due_date"),
            "currency": form.get("currency") or "USD",
            "tax": form.get("tax") or 0,
            "discount": form.get("discount") or 0,
            "vendor_id": vendor_id_for_dropdown,
        }
        # Only present if this submission came from the PDF-upload path
        # (carried forward via hidden fields) - keeps the vendor
        # match/auto-create hint accurate on a retry after a validation
        # error, instead of losing the extraction context entirely.
        total_check = None
        if form.get("printed_total") is not None:
            total_check = total_check_service.check(
                [item.model_dump() for item in items], form.get("tax"), form.get("discount"), form.get("printed_total"),
            )
        extraction = None
        if form.get("extracted_vendor_name"):
            extraction = {
                "method": None,
                "vendor_name": form.get("extracted_vendor_name"),
                "vendor_address": form.get("extracted_vendor_address"),
                "vendor_tax_id": form.get("extracted_vendor_tax_id"),
                "raw_text": None,
                "matched_vendor_id": vendor_id_for_dropdown,
                "matched_by": None,
                "saved_pdf_filename": form.get("source_pdf_filename"),
            }
        return templates.TemplateResponse(
            "invoice_form.html",
            {
                "request": request, "invoice": None, "vendors": vendors, "customers": customers,
                "values": values, "line_items": [item.model_dump() for item in items], "extraction": extraction,
                "total_check": total_check,
                "form_action": "/web/invoices/new", "error": error, "current_user": current_user,
                "suggested_invoice_number": invoice_service.suggest_next_invoice_number(db, DEFAULT_ORG_ID),
            },
            status_code=422,
        )

    vendor_id = None
    if direction == "incoming" and (
        form.get("vendor_id") or form.get("extracted_vendor_name") or form.get("source_pdf_filename")
    ):
        # Only resolve/auto-create/enrich when there's actually a signal
        # to resolve from - a plain manual entry with no vendor picked
        # stays vendor-less, same as before this page gained the
        # upload/extraction path. But a submission carrying
        # source_pdf_filename came from that path, so if extraction
        # found no vendor name AND nothing was picked manually either,
        # that should still surface a clear error rather than silently
        # saving a vendor-less invoice.
        try:
            vendor_id = _resolve_or_create_vendor(db, DEFAULT_ORG_ID, form)
        except InvoiceValidationError as e:
            return _retry_render(str(e), None)

    try:
        payload = InvoiceCreate(
            direction=direction,
            invoice_number=form["invoice_number"],
            vendor_id=vendor_id,
            customer_id=int(form["customer_id"]) if form.get("customer_id") else None,
            invoice_date=form["invoice_date"],
            due_date=form["due_date"],
            tax=Decimal(form.get("tax") or "0"),
            discount=Decimal(form.get("discount") or "0"),
            currency=(form.get("currency") or "USD").upper(),
            payment_terms=form.get("payment_terms") or "Net 30",
            items=items,
            source_pdf_filename=form.get("source_pdf_filename") or None,
        )
        invoice = invoice_service.create_invoice(db, DEFAULT_ORG_ID, payload)
        _audit(db, "invoice", invoice.id, "create", current_user.email, {"invoice_number": invoice.invoice_number})
    except (InvoiceValidationError, ValueError) as e:
        return _retry_render(str(e), vendor_id)
    return RedirectResponse("/web/invoices", status_code=303)


@router.get("/invoices/{invoice_id}", response_class=HTMLResponse)
def web_view_invoice(invoice_id: int, request: Request, credit: str = "", db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    invoice = invoice_service.get_invoice(db, invoice_id)
    if invoice is None:
        # Real bug found live: this route used to fall through and try to
        # render invoice_form.html anyway - it doesn't pass
        # suggested_invoice_number (only the New Invoice routes do), and
        # that template's JS block always references it, so Jinja's
        # Undefined sentinel hit `|tojson` and raised a raw 500 instead of
        # a clean "not found." A missing/deleted invoice_id should 404,
        # same as web_view_source_pdf already does for a missing file.
        raise HTTPException(status_code=404, detail="Invoice not found.")
    return _invoice_page(request, db, invoice, current_user, credit_notice=_CREDIT_NOTICES.get(credit))


def _invoice_page(request: Request, db: Session, invoice: Invoice, current_user: User, *,
                  credit_notice=None, error: str | None = None, status_code: int = 200):
    """The one way the saved-invoice page is built - for viewing it AND for showing why an edit was
    refused. The refusal used to pass only some of this, so for a customer invoice it crashed."""
    vendors = db.query(Vendor).filter(Vendor.organization_id == DEFAULT_ORG_ID).all()
    customers = db.query(Customer).filter(Customer.organization_id == DEFAULT_ORG_ID).all()
    fraud_flag = db.query(FraudFlag).filter(FraudFlag.invoice_id == invoice.id).order_by(FraudFlag.created_at.desc()).first()
    comms = db.query(Communication).filter(Communication.invoice_id == invoice.id).order_by(Communication.created_at.desc()).all()
    remaining_creditable = credit_note_service.remaining_creditable(db, invoice)
    return templates.TemplateResponse(
        "invoice_form.html",
        {
            "request": request, "invoice": invoice, "vendors": vendors, "customers": customers,
            "usable_credits": on_account_service.available_for_invoice(db, invoice) if remaining_creditable else [],
            "stripe_fees": payment_service.fees_by_payment(db, invoice.id), "credit_notice": credit_notice,
            "values": {}, "line_items": None, "extraction": None,
            "form_action": f"/web/invoices/{invoice.id}", "fraud_flag": fraud_flag, "comms": comms,
            "credit_notes": credit_note_service.get_credit_notes_for_invoice(db, invoice.id),
            "remaining_creditable": remaining_creditable,
            "paid_total": credit_note_service.total_paid(db, invoice.id),
            "current_user": current_user, "error": error,
        },
        status_code=status_code,
    )


@router.post("/invoices/{invoice_id}/override-status")
def web_override_invoice_status(
    invoice_id: int, new_status: str = Form(...), db: Session = Depends(get_db), current_user: User = Depends(require_owner),
):
    """A real gap found live: invoice_status was write-once outside of
    invoice creation - the Approvals page can only decide a *pending*
    request exactly once (_decide_approval() refuses anything already
    decided), and the invoice detail page rendered the status as plain
    text with no field at all. There was no way back if an owner
    approved something by mistake, or wanted to reopen a rejected
    invoice. Deliberately owner-only and a separate route from the
    general edit form (require_login) - a bookkeeper must never be able
    to self-approve a flagged invoice by editing a field, which is
    exactly the scenario the whole Approvals gate exists to prevent."""
    invoice = invoice_service.get_invoice(db, invoice_id)
    if invoice is not None:
        old_status = invoice.invoice_status.value
        invoice.invoice_status = InvoiceStatus(new_status)
        db.commit()
        _audit(db, "invoice", invoice.id, "status_override", current_user.email, {"from": old_status, "to": new_status})
    return RedirectResponse(f"/web/invoices/{invoice_id}", status_code=303)


@router.get("/invoices/{invoice_id}/risk-explanation/stream")
def web_stream_risk_explanation(invoice_id: int, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    """Server-Sent Events endpoint powering the "regenerate live" button
    on the invoice detail page. Re-narrates the SAME already-computed
    risk_score/reasons from the most recent FraudFlag row - never
    recomputes the verdict, only re-generates the explanation sentence,
    token by token, so a person watching isn't staring at a blank space
    for the 15-30s a real local model call takes."""
    fraud_flag = (
        db.query(FraudFlag).filter(FraudFlag.invoice_id == invoice_id).order_by(FraudFlag.created_at.desc()).first()
    )

    def _generate():
        if fraud_flag is None:
            yield "data: No risk assessment exists for this invoice.\n\n"
            yield "event: done\ndata: \n\n"
            return
        reasons = json.loads(fraud_flag.reasons_json) if fraud_flag.reasons_json else []
        try:
            for chunk in fraud_risk_agent.explain_risk_with_llm_stream(float(fraud_flag.risk_score), reasons):
                yield f"data: {chunk.replace(chr(10), ' ')}\n\n"
        except llm_extraction_service.LLMUnavailableError:
            yield f"data: [LLM unavailable] {' '.join(reasons)}\n\n"
        yield "event: done\ndata: \n\n"

    return StreamingResponse(_generate(), media_type="text/event-stream")


@router.post("/invoices/{invoice_id}", response_class=HTMLResponse)
async def web_update_invoice(invoice_id: int, request: Request, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    form = await request.form()
    invoice = invoice_service.get_invoice(db, invoice_id)
    if invoice is None:
        # Same class of gap as web_view_invoice above: this invoice was
        # deleted (or never existed) between page load and submit -
        # continuing would call update_invoice() with invoice=None and
        # crash instead of failing cleanly.
        raise HTTPException(status_code=404, detail="Invoice not found.")
    items = _parse_items_from_form(form)

    try:
        payload = InvoiceUpdate(
            invoice_number=form.get("invoice_number"),
            vendor_id=int(form["vendor_id"]) if form.get("vendor_id") else None,
            customer_id=int(form["customer_id"]) if form.get("customer_id") else None,
            invoice_date=form.get("invoice_date") or None,
            due_date=form.get("due_date") or None,
            tax=Decimal(form["tax"]) if form.get("tax") else None,
            discount=Decimal(form["discount"]) if form.get("discount") else None,
            currency=(form.get("currency") or None),
            payment_terms=form.get("payment_terms"),
            payment_status=form.get("payment_status"),
            # invoice_status is intentionally NOT settable from this form (Phase 8) -
            # it can only change via the Approvals queue or automatic agent actions.
            # Omitted entirely (not passed as None) so exclude_unset leaves it untouched.
            items=items,
        )
        invoice_service.update_invoice(db, invoice, payload, is_owner=current_user.role == UserRole.owner)
        _audit(db, "invoice", invoice_id, "update", current_user.email, {"fields": list(payload.model_dump(exclude_unset=True).keys())})
    except (InvoiceValidationError, ValueError) as e:
        if isinstance(e, OwnerApprovalNeeded):
            _audit(db, "invoice", invoice_id, "mark_paid_refused_needs_owner", current_user.email)
        return _invoice_page(request, db, invoice, current_user, error=str(e), status_code=422)
    return RedirectResponse(f"/web/invoices/{invoice_id}", status_code=303)


@router.post("/invoices/{invoice_id}/delete")
def web_delete_invoice(invoice_id: int, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    invoice = invoice_service.get_invoice(db, invoice_id)
    if invoice is not None:
        invoice_service.delete_invoice(db, invoice)
        _audit(db, "invoice", invoice_id, "delete", current_user.email)
    return RedirectResponse("/web/invoices", status_code=303)


@router.post("/invoices/{invoice_id}/draft-reminder")
def web_draft_reminder(invoice_id: int, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    invoice = invoice_service.get_invoice(db, invoice_id)
    if invoice is not None:
        try:
            communication_agent.draft_reminder(db, invoice)
        except Exception:
            logger.exception("Failed to draft reminder for invoice %s", invoice_id)
    return RedirectResponse(f"/web/invoices/{invoice_id}", status_code=303)


@router.post("/invoices/{invoice_id}/draft-invoice-email")
def web_draft_invoice_email(invoice_id: int, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    invoice = invoice_service.get_invoice(db, invoice_id)
    if invoice is not None:
        try:
            communication_agent.draft_invoice_email(db, invoice)
        except Exception:
            logger.exception("Failed to draft invoice email for invoice %s", invoice_id)
    return RedirectResponse(f"/web/invoices/{invoice_id}", status_code=303)


@router.post("/invoices/{invoice_id}/communications/{comm_id}/edit")
async def web_edit_communication(
    invoice_id: int, comm_id: int, request: Request, db: Session = Depends(get_db), current_user: User = Depends(require_login),
):
    """Requested directly: a drafted message was previously read-only
    (approve or reject as-is) - no way to fix a typo or reword something
    before it goes to Approvals. Same permission level as drafting one in
    the first place (require_login, not owner-only) since editing text
    isn't the risk-sensitive action - approving/sending it still is, and
    that gate (require_owner on /approvals/*) is untouched. Only allowed
    while status is still "draft"; a sent or rejected message is a
    historical record and shouldn't be rewritable after the fact."""
    form = await request.form()
    comm = db.get(Communication, comm_id)
    if comm is not None and comm.invoice_id == invoice_id and comm.status == "draft":
        comm.subject = form.get("subject", comm.subject)
        comm.body = form.get("body", comm.body)
        db.commit()
        _audit(db, "communication", comm.id, "edit", current_user.email)
    return RedirectResponse(f"/web/invoices/{invoice_id}", status_code=303)


# --- Recurring invoices -------------------------------------------------

@router.get("/recurring", response_class=HTMLResponse)
def web_list_recurring(request: Request, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    templates_list = recurring_invoice_service.list_recurring_invoices(db, DEFAULT_ORG_ID)
    return templates.TemplateResponse("recurring_list.html", {
        "request": request, "templates_list": templates_list, "today": date.today(), "current_user": current_user,
    })


@router.get("/recurring/new", response_class=HTMLResponse)
def web_new_recurring_form(request: Request, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    customers = db.query(Customer).filter(Customer.organization_id == DEFAULT_ORG_ID).all()
    return templates.TemplateResponse("recurring_form.html", {"request": request, "customers": customers, "error": None, "current_user": current_user})


@router.post("/recurring/new", response_class=HTMLResponse)
async def web_create_recurring(request: Request, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    form = await request.form()
    items = _parse_items_from_form(form)
    customers = db.query(Customer).filter(Customer.organization_id == DEFAULT_ORG_ID).all()

    try:
        payload = RecurringInvoiceCreate(
            customer_id=int(form["customer_id"]),
            name=form["name"],
            frequency=form["frequency"],
            next_run_date=form["next_run_date"],
            due_days=int(form.get("due_days") or 30),
            tax=Decimal(form.get("tax") or "0"),
            discount=Decimal(form.get("discount") or "0"),
            currency=form.get("currency") or "USD",
            payment_terms=form.get("payment_terms") or "Net 30",
            items=items,
        )
    except (ValueError, KeyError) as e:
        return templates.TemplateResponse(
            "recurring_form.html",
            {"request": request, "customers": customers, "error": str(e), "current_user": current_user},
            status_code=422,
        )

    template = recurring_invoice_service.create_recurring_invoice(db, DEFAULT_ORG_ID, payload)
    _audit(db, "recurring_invoice", template.id, "create", current_user.email)
    return RedirectResponse("/web/recurring", status_code=303)


@router.post("/recurring/{recurring_id}/toggle")
def web_toggle_recurring(recurring_id: int, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    template = recurring_invoice_service.get_recurring_invoice(db, recurring_id)
    if template is not None:
        recurring_invoice_service.set_active(db, template, not template.is_active)
        _audit(db, "recurring_invoice", template.id, "toggle_active", current_user.email, {"is_active": template.is_active})
    return RedirectResponse("/web/recurring", status_code=303)


@router.post("/recurring/{recurring_id}/delete")
def web_delete_recurring(recurring_id: int, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    template = recurring_invoice_service.get_recurring_invoice(db, recurring_id)
    if template is not None:
        recurring_invoice_service.delete_recurring_invoice(db, template)
        _audit(db, "recurring_invoice", recurring_id, "delete", current_user.email)
    return RedirectResponse("/web/recurring", status_code=303)


@router.post("/recurring/generate-due")
def web_generate_due_recurring(db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    """The manual trigger for a person clicking "Generate due invoices
    now". Also the same route an external scheduler (Render Cron Jobs,
    or any host that can hit a URL on a schedule) would call for real
    automation - this app has no background job runner of its own, see
    recurring_invoice_service.py's module docstring."""
    created = recurring_invoice_service.generate_due_invoices(db, DEFAULT_ORG_ID)
    for invoice in created:
        _audit(db, "invoice", invoice.id, "create", "system (recurring)", {"recurring": True})
    return RedirectResponse("/web/recurring", status_code=303)


# --- Payments / Communications ---------------------------------------------

@router.get("/payments", response_class=HTMLResponse)
def web_payments(request: Request, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    result = orchestrator.run_payment_scan(db, DEFAULT_ORG_ID)
    return templates.TemplateResponse("payments.html", {"request": request, "result": result, "current_user": current_user})


@router.get("/payments/narration/stream")
def web_stream_payment_narration(db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    """SSE twin of web_payments()'s narration paragraph. Recomputes the
    same ranking (rank_unpaid_invoices() is deterministic - no LLM in
    it) and streams a fresh narration of it live."""
    ranked, held = payment_ap_agent.rank_unpaid_invoices(db, DEFAULT_ORG_ID)

    def _generate():
        try:
            for chunk in payment_ap_agent.explain_payments_stream(ranked, held):
                yield f"data: {chunk.replace(chr(10), ' ')}\n\n"
        except llm_extraction_service.LLMUnavailableError:
            yield "data: [LLM unavailable]\n\n"
        yield "event: done\ndata: \n\n"

    return StreamingResponse(_generate(), media_type="text/event-stream")


@router.get("/collections", response_class=HTMLResponse)
def web_collections(request: Request, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    result = orchestrator.run_collections_scan(db, DEFAULT_ORG_ID)
    # Promises to pay that customers made in their replies (Customer Reply Agent):
    # invoice id -> the latest promised date that hasn't passed yet.
    promises = {}
    upcoming = db.query(PaymentPromise).filter(
        PaymentPromise.organization_id == DEFAULT_ORG_ID, PaymentPromise.promised_date >= date.today(),
    ).order_by(PaymentPromise.created_at).all()
    for promise in upcoming:
        promises[promise.invoice_id] = promise.promised_date
    return templates.TemplateResponse(
        "collections.html", {"request": request, "result": result, "promises": promises, "current_user": current_user}
    )


@router.get("/collections/narration/stream")
def web_stream_collections_narration(db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    """SSE twin of web_collections()'s narration paragraph. Recomputes the
    same ranking (rank_outstanding_receivables() is deterministic - no
    LLM in it) and streams a fresh narration of it live."""
    ranked, escalate = collections_agent.rank_outstanding_receivables(db, DEFAULT_ORG_ID)

    def _generate():
        try:
            for chunk in collections_agent.explain_collections_stream(ranked, escalate):
                yield f"data: {chunk.replace(chr(10), ' ')}\n\n"
        except llm_extraction_service.LLMUnavailableError:
            yield "data: [LLM unavailable]\n\n"
        yield "event: done\ndata: \n\n"

    return StreamingResponse(_generate(), media_type="text/event-stream")


@router.get("/reconciliation", response_class=HTMLResponse)
def web_reconciliation(request: Request, msg: str = "", db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    """Re-runs the (fast, deterministic, no-LLM) matching pass every time
    this page loads - a newly created invoice might now make a
    previously-unmatched transaction an unambiguous match. See
    reconciliation_agent's docstring for why this is safe to do on every
    page view but the LLM explanation below never is."""
    result = orchestrator.run_reconciliation_scan(db, DEFAULT_ORG_ID)
    cash_app_result = orchestrator.run_cash_application_scan(db, DEFAULT_ORG_ID)
    resolver_result = orchestrator.run_resolver_scan(db, DEFAULT_ORG_ID)
    unmatched = (
        db.query(BankTransaction)
        .filter(BankTransaction.organization_id == DEFAULT_ORG_ID, BankTransaction.status == "unmatched")
        .order_by(BankTransaction.transaction_date.desc())
        .all()
    )
    matched = (
        db.query(BankTransaction)
        .filter(BankTransaction.organization_id == DEFAULT_ORG_ID, BankTransaction.status == "matched")
        .order_by(BankTransaction.transaction_date.desc())
        .limit(25)
        .all()
    )
    resolver_cases = resolver_case_service.cases_for(db, [t.id for t in unmatched])
    choices = {
        t.id: reconciliation_agent.choosable_invoices(db, DEFAULT_ORG_ID, t)
        for t in unmatched if t.match_confidence == "ambiguous"
    }
    return templates.TemplateResponse("reconciliation.html", {
        "choices": choices,
        "request": request, "result": result, "cash_app_result": cash_app_result,
        "resolver_result": resolver_result, "resolver_cases": resolver_cases,
        "allocation_disagrees": resolver_case_service.disagreeing_allocations(unmatched, resolver_cases),
        "owner_limit": config.RESOLVER_OWNER_APPROVAL_ABOVE, "is_owner": current_user.role == UserRole.owner,
        "notice": _RESOLVER_NOTICES.get(msg), "unmatched": unmatched, "matched": matched, "current_user": current_user,
    })


# What a person is told after clicking "Accept" on a resolver proposal.
# Keyed by a fixed code (never echoed from the URL), so the query string
# cannot be used to put arbitrary text on the page.
_RESOLVER_NOTICES = {
    "accepted": ("success", "Applied. The payment(s) were recorded against the invoice(s)."),
    "changed": ("", "Nothing was applied: the ledger changed since this proposal was made, so it was re-checked and is shown again below."),
    "stale": ("", "Nothing was applied: an invoice no longer owes that amount (it may have been paid, credited or rejected). The page now shows the current picture."),
    "needs_owner": ("", "Nothing was applied: this amount is above the owner-approval limit. Ask the account owner to accept it."),
    "no_proposal": ("", "There is no proposal to accept for that transaction."),
    "written_off": ("success", "Done. The payment was applied and the short amount was written off with a credit note; the invoice is now paid."),
    "no_writeoff": ("", "There is no write-off to make for that transaction."),
    "kept_on_account": ("success", "Done. The invoice was paid what it owed and the rest is now held on account for the payer - see their customer or vendor page."),
    "no_onaccount": ("", "There is nothing to keep on account for that transaction."),
    "onaccount_needs_owner": ("", "Nothing was recorded: this amount is above the owner-approval limit. Ask the account owner to do it."),
    "onaccount_changed": ("", "Nothing was recorded: the ledger changed since this was offered, so it was re-checked and is shown again below."),
    "onaccount_stale": ("", "Nothing was recorded: the invoice no longer owes what it did (it may have been paid, credited or rejected)."),
    "writeoff_needs_owner": ("", "Nothing was written off: only the account owner can write off a short payment."),
    "writeoff_changed": ("", "Nothing was written off: the ledger changed since this was offered, so it was re-checked and is shown again below."),
    "writeoff_stale": ("", "Nothing was written off or applied: the invoice no longer owes what it did (it may have been paid, credited or rejected)."),
    "not_open": ("", "That transaction is no longer waiting for review."),
    "payment_needs_owner": ("", "Nothing was recorded: this amount is above the owner-approval limit. Ask the account owner to do it."),
    "suggestion_stale": ("", "Nothing was recorded: the suggested invoice no longer owes this amount (it may have been paid or credited). The page now shows the current picture."),
    "chosen": ("success", "Applied. The payment was recorded against the invoice you chose."),
    "choice_stale": ("", "Nothing was recorded: that invoice no longer owes this amount (it may have been paid, credited or held for review). The page now shows the current picture."),
    "choice_needs_owner": ("", "Nothing was recorded: this amount is above the owner-approval limit. Ask the account owner to choose."),
}


@router.post("/reconciliation/upload")
async def web_reconciliation_upload(file: UploadFile = File(...), db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    """CSV columns: date (YYYY-MM-DD), description, amount (signed -
    negative = money out/settles a vendor bill, positive = money
    in/settles a customer invoice), and an optional currency (default
    USD). Malformed rows are skipped rather than failing the whole
    import, and rows already imported are not duplicated - see
    bank_import_service for the rules."""
    content = (await file.read()).decode("utf-8-sig")
    result = bank_import_service.import_bank_csv(db, DEFAULT_ORG_ID, content)
    _audit(
        db, "bank_transaction", 0, "upload", current_user.email,
        {
            "rows_created": result.created,
            "rows_skipped_duplicate": result.skipped_duplicate,
            "rows_skipped_invalid": result.skipped_invalid,
        },
    )
    orchestrator.run_reconciliation_scan(db, DEFAULT_ORG_ID)
    return RedirectResponse("/web/reconciliation", status_code=303)


@router.post("/reconciliation/{txn_id}/explain")
def web_reconciliation_explain(txn_id: int, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    """On-demand, one transaction at a time, and cached - never called
    in bulk from the page-load scan above. Explains whichever suggestion
    actually exists for this transaction: Reconciliation Agent's
    single-invoice one, or Cash Application Agent's allocation - never
    both, since Cash Application only ever runs on transactions
    Reconciliation left with no suggestion of its own."""
    txn = db.query(BankTransaction).filter(BankTransaction.id == txn_id, BankTransaction.organization_id == DEFAULT_ORG_ID).first()
    if (
        txn is not None and txn.status == "unmatched" and not txn.explanation and txn.match_confidence != "ambiguous"
        and not resolver_case_service.cases_for(db, [txn.id])      # the Resolver has already explained it
    ):
        if txn.allocations:
            txn.explanation = cash_application_agent.explain_allocation_with_llm(txn, txn.allocations)
        else:
            suggested = db.get(Invoice, txn.suggested_invoice_id) if txn.suggested_invoice_id else None
            txn.explanation = reconciliation_agent.explain_unmatched_with_llm(txn, suggested)
        db.commit()
    return RedirectResponse("/web/reconciliation", status_code=303)


@router.post("/reconciliation/{txn_id}/confirm")
def web_reconciliation_confirm(txn_id: int, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    txn = db.query(BankTransaction).filter(BankTransaction.id == txn_id, BankTransaction.organization_id == DEFAULT_ORG_ID).first()
    if txn is not None and txn.status == "unmatched" and txn.suggested_invoice_id is not None:
        if approval_limit.needs_owner(txn.amount, current_user):
            _audit(db, "bank_transaction", txn_id, "confirm_match_refused_needs_owner", current_user.email)
            return RedirectResponse("/web/reconciliation?msg=payment_needs_owner", status_code=303)
        invoice = db.get(Invoice, txn.suggested_invoice_id)
        if invoice is not None and not reconciliation_agent.still_fits(db, DEFAULT_ORG_ID, txn, invoice):
            _audit(db, "bank_transaction", txn_id, "confirm_match_refused_stale", current_user.email, {"invoice_id": invoice.id})
            return RedirectResponse("/web/reconciliation?msg=suggestion_stale", status_code=303)
        if invoice is not None:
            reconciliation_agent.confirm_match(db, invoice, txn)
            db.commit()
            _audit(db, "bank_transaction", txn_id, "confirm_match", current_user.email, {"invoice_id": invoice.id})
    return RedirectResponse("/web/reconciliation", status_code=303)


@router.post("/reconciliation/{txn_id}/choose")
def web_reconciliation_choose(
    txn_id: int, invoice_id: int = Form(...), db: Session = Depends(get_db), current_user: User = Depends(require_login),
):
    """A person picks which of several equally-fitting invoices a transaction paid. The choice
    is checked against the current ledger, and the owner-approval limit applies as it does to
    resolver proposals."""
    txn = db.query(BankTransaction).filter(BankTransaction.id == txn_id, BankTransaction.organization_id == DEFAULT_ORG_ID).first()
    if txn is None:
        return RedirectResponse("/web/reconciliation", status_code=303)
    invoice = None
    if txn.status != "unmatched":
        code = "not_open"
    else:
        invoice = next((i for i in reconciliation_agent.choosable_invoices(db, DEFAULT_ORG_ID, txn) if i.id == invoice_id), None)
        if invoice is None:
            code = "choice_stale"
        elif approval_limit.needs_owner(txn.amount, current_user):
            code = "choice_needs_owner"
        else:
            reconciliation_agent.confirm_match(db, invoice, txn)
            txn.match_confidence = "chosen"
            db.commit()
            code = "chosen"
    _audit(
        db, "bank_transaction", txn_id, "choose_invoice" if code == "chosen" else f"choose_invoice_refused_{code}",
        current_user.email, {"invoice_id": invoice_id},
    )
    return RedirectResponse(f"/web/reconciliation?msg={code}", status_code=303)


@router.post("/reconciliation/{txn_id}/apply-allocation")
def web_reconciliation_apply_allocation(txn_id: int, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    """The human-confirmed action for a Cash Application Agent proposal -
    the only place this feature writes real Payment rows. See
    cash_application_agent.apply_allocation()'s docstring."""
    txn = db.query(BankTransaction).filter(BankTransaction.id == txn_id, BankTransaction.organization_id == DEFAULT_ORG_ID).first()
    if txn is not None and txn.status == "unmatched" and txn.allocations:
        if approval_limit.needs_owner(txn.amount, current_user):
            _audit(db, "bank_transaction", txn_id, "apply_allocation_refused_needs_owner", current_user.email)
            return RedirectResponse("/web/reconciliation?msg=payment_needs_owner", status_code=303)
        invoice_ids = [a.invoice_id for a in txn.allocations]
        applied = cash_application_agent.apply_allocation(db, txn)
        db.commit()
        _audit(
            db, "bank_transaction", txn_id,
            "apply_allocation" if applied else "apply_allocation_stale",
            current_user.email, {"invoice_ids": invoice_ids},
        )
    return RedirectResponse("/web/reconciliation", status_code=303)


@router.post("/reconciliation/{txn_id}/accept-resolution")
def web_reconciliation_accept_resolution(txn_id: int, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    """The human click that turns a resolver PROPOSAL into payments. The
    answer is re-derived from the current ledger first and refused if it
    changed; amounts above RESOLVER_OWNER_APPROVAL_ABOVE need an owner.
    See resolver_case_service.accept_case()."""
    txn = db.query(BankTransaction).filter(BankTransaction.id == txn_id, BankTransaction.organization_id == DEFAULT_ORG_ID).first()
    if txn is None:
        return RedirectResponse("/web/reconciliation", status_code=303)
    outcome = resolver_case_service.accept_case(db, DEFAULT_ORG_ID, txn, is_owner=current_user.role == UserRole.owner)
    _audit(
        db, "bank_transaction", txn_id, "accept_resolution" if outcome.ok else f"accept_resolution_refused_{outcome.code}",
        current_user.email, {"invoice_ids": list(outcome.invoice_ids)} if outcome.ok else None,
    )
    return RedirectResponse(f"/web/reconciliation?msg={outcome.code}", status_code=303)


@router.post("/reconciliation/{txn_id}/write-off-gap")
def web_reconciliation_write_off_gap(txn_id: int, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    """Owner-only. Applies a short payment and writes the small gap off with a
    credit note, in one all-or-nothing step. See resolver_case_service.write_off_gap()."""
    txn = db.query(BankTransaction).filter(BankTransaction.id == txn_id, BankTransaction.organization_id == DEFAULT_ORG_ID).first()
    if txn is None:
        return RedirectResponse("/web/reconciliation", status_code=303)
    outcome = resolver_case_service.write_off_gap(
        db, DEFAULT_ORG_ID, txn, user_email=current_user.email, is_owner=current_user.role == UserRole.owner,
    )
    _audit(
        db, "bank_transaction", txn_id, "write_off_gap" if outcome.ok else f"write_off_gap_refused_{outcome.code}",
        current_user.email, {"invoice_ids": list(outcome.invoice_ids)} if outcome.ok else None,
    )
    code = f"writeoff_{outcome.code}" if outcome.code in ("needs_owner", "changed", "stale") else outcome.code
    return RedirectResponse(f"/web/reconciliation?msg={code}", status_code=303)


@router.post("/reconciliation/{txn_id}/keep-on-account")
def web_reconciliation_keep_on_account(txn_id: int, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    """Applies what an invoice owes and holds the excess (or, with no invoice entered yet,
    the whole payment) on account for the payer - all or nothing. Over the owner-approval
    limit it needs an owner. See resolver_case_service.keep_on_account()."""
    txn = db.query(BankTransaction).filter(BankTransaction.id == txn_id, BankTransaction.organization_id == DEFAULT_ORG_ID).first()
    if txn is None:
        return RedirectResponse("/web/reconciliation", status_code=303)
    outcome = resolver_case_service.keep_on_account(
        db, DEFAULT_ORG_ID, txn, user_email=current_user.email, is_owner=current_user.role == UserRole.owner,
    )
    _audit(
        db, "bank_transaction", txn_id, "keep_on_account" if outcome.ok else f"keep_on_account_refused_{outcome.code}",
        current_user.email, {"invoice_ids": list(outcome.invoice_ids)} if outcome.ok else None,
    )
    code = f"onaccount_{outcome.code}" if outcome.code in ("needs_owner", "changed", "stale") else outcome.code
    return RedirectResponse(f"/web/reconciliation?msg={code}", status_code=303)


@router.post("/reconciliation/{txn_id}/ignore")
def web_reconciliation_ignore(txn_id: int, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    txn = db.query(BankTransaction).filter(BankTransaction.id == txn_id, BankTransaction.organization_id == DEFAULT_ORG_ID).first()
    if txn is not None:
        txn.status = "ignored"
        db.commit()
        _audit(db, "bank_transaction", txn_id, "ignore", current_user.email)
    return RedirectResponse("/web/reconciliation", status_code=303)


# --- Customer replies (Customer Reply Agent) ---------------------------------

REPLY_MESSAGES = {
    "handled": ("success", "The agent handled this reply. Check its draft answer on the Approvals page."),
    "needs_person": ("", "The agent did what it could, but a person needs to look at this reply (see below)."),
    "no_customer": ("error", "Pick the customer who sent the reply."),
    "no_text": ("error", "Paste the customer's reply first."),
    "too_long": ("error", "That reply is too long (5,000 characters at most)."),
}
MAX_REPLY_LENGTH = 5000


@router.get("/customer-replies", response_class=HTMLResponse)
def web_customer_replies(request: Request, msg: str = "", db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    customers = db.query(Customer).filter(Customer.organization_id == DEFAULT_ORG_ID).order_by(Customer.name).all()
    replies = (
        db.query(CustomerReply)
        .filter(CustomerReply.organization_id == DEFAULT_ORG_ID)
        .order_by(CustomerReply.created_at.desc(), CustomerReply.id.desc())
        .limit(50)
        .all()
    )
    kind, text = REPLY_MESSAGES.get(msg, ("", ""))
    return templates.TemplateResponse("customer_replies.html", {
        "request": request, "customers": customers, "replies": replies, "current_user": current_user,
        "error": text if kind == "error" else None, "success": text if kind == "success" else None,
        "notice": text if kind == "" else None,
    })


@router.post("/customer-replies")
def web_customer_reply_submit(
    customer_id: int = Form(0), reply_text: str = Form(""),
    db: Session = Depends(get_db), current_user: User = Depends(require_login),
):
    """A person pastes a reply a customer sent; the Customer Reply Agent reads it and acts on it."""
    customer = db.query(Customer).filter(Customer.id == customer_id, Customer.organization_id == DEFAULT_ORG_ID).first()
    reply_text = reply_text.strip()
    if customer is None:
        return RedirectResponse("/web/customer-replies?msg=no_customer", status_code=303)
    if reply_text == "":
        return RedirectResponse("/web/customer-replies?msg=no_text", status_code=303)
    if len(reply_text) > MAX_REPLY_LENGTH:
        return RedirectResponse("/web/customer-replies?msg=too_long", status_code=303)

    reply = customer_reply_agent.handle_reply(db, DEFAULT_ORG_ID, customer, reply_text)
    _audit(db, "customer_reply", reply.id, "customer_reply_read", current_user.email,
           {"customer_id": customer.id, "category": reply.category, "status": reply.status})
    return RedirectResponse(f"/web/customer-replies?msg={reply.status}", status_code=303)


@router.post("/customer-replies/{reply_id}/handled")
def web_customer_reply_handled(reply_id: int, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    """A person has dealt with a reply the agent couldn't finish."""
    reply = db.query(CustomerReply).filter(CustomerReply.id == reply_id, CustomerReply.organization_id == DEFAULT_ORG_ID).first()
    if reply is not None and reply.status == "needs_person":
        reply.status = "handled"
        db.commit()
        _audit(db, "customer_reply", reply.id, "customer_reply_marked_handled", current_user.email)
    return RedirectResponse("/web/customer-replies", status_code=303)


@router.get("/communications", response_class=HTMLResponse)
def web_communications(request: Request, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    comms = db.query(Communication).order_by(Communication.created_at.desc()).all()
    return templates.TemplateResponse("communications.html", {"request": request, "comms": comms, "current_user": current_user})


# --- Approvals (owner-only decisions) ---------------------------------------

@router.get("/approvals", response_class=HTMLResponse)
def web_approvals(request: Request, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    pending = db.query(ApprovalRequest).filter(ApprovalRequest.status == "pending").order_by(ApprovalRequest.created_at.asc()).all()
    decided = db.query(ApprovalRequest).filter(ApprovalRequest.status != "pending").order_by(ApprovalRequest.decided_at.desc()).limit(20).all()
    return templates.TemplateResponse(
        "approvals.html", {"request": request, "requests": pending, "decided": decided, "current_user": current_user}
    )


def _send_or_simulate(db: Session, comm: Communication) -> None:
    """The approval-time send step. Same simulated behavior as before
    (unchanged) when SMTP isn't configured. When it is, actually sends
    over SMTP - attaching the real generated invoice PDF (see
    invoice_pdf_service.py) for an outgoing invoice's email, since
    that's the whole point of sending this one for real. A real send
    failure marks the draft "send_failed" rather than pretending it
    went out - the human still sees it and can retry or send manually."""
    if not email_service.is_configured():
        comm.status = "sent"
        comm.sent_at = utcnow_naive()
        logger.info("SIMULATED SEND to %s: %s", comm.recipient, comm.subject)
        return

    attachment = None
    invoice = invoice_service.get_invoice(db, comm.invoice_id)
    if invoice is not None and invoice.direction == InvoiceDirection.outgoing:
        attachment = (f"{invoice.invoice_number}.pdf", invoice_pdf_service.generate_invoice_pdf(invoice))

    try:
        email_service.send_email(comm.recipient, comm.subject, comm.body, attachment=attachment)
        comm.status = "sent"
        comm.sent_at = utcnow_naive()
        logger.info("REAL SEND to %s: %s", comm.recipient, comm.subject)
    except email_service.EmailSendError:
        comm.status = "send_failed"
        logger.exception("Real email send failed for communication %s", comm.id)


def _decide_approval(db: Session, request_id: int, approve: bool, performed_by: str) -> None:
    req = db.get(ApprovalRequest, request_id)
    if req is None or req.status != "pending":
        return

    if req.type == "high_risk_invoice":
        invoice = invoice_service.get_invoice(db, req.related_id)
        if invoice is not None:
            invoice.invoice_status = InvoiceStatus.validated if approve else InvoiceStatus.rejected
    elif req.type == "send_communication":
        comm = db.get(Communication, req.related_id)
        if comm is not None and comm.status == "draft":
            if approve:
                _send_or_simulate(db, comm)
            else:
                comm.status = "rejected"

    req.status = "approved" if approve else "rejected"
    req.decided_at = utcnow_naive()
    db.commit()
    _audit(db, "approval_request", req.id, "approved" if approve else "rejected", performed_by, {"type": req.type, "related_id": req.related_id})


@router.post("/approvals/{request_id}/approve")
def web_approve(request_id: int, db: Session = Depends(get_db), current_user: User = Depends(require_owner)):
    _decide_approval(db, request_id, approve=True, performed_by=current_user.email)
    return RedirectResponse("/web/approvals", status_code=303)


@router.post("/approvals/{request_id}/reject")
def web_reject(request_id: int, db: Session = Depends(get_db), current_user: User = Depends(require_owner)):
    _decide_approval(db, request_id, approve=False, performed_by=current_user.email)
    return RedirectResponse("/web/approvals", status_code=303)


# --- AI Assistant ------------------------------------------------------------

@router.get("/assistant", response_class=HTMLResponse)
def web_assistant_form(request: Request, current_user: User = Depends(require_login)):
    return templates.TemplateResponse("assistant.html", {"request": request, "current_user": current_user})


@router.post("/assistant", response_class=HTMLResponse)
async def web_assistant_ask(request: Request, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    form = await request.form()
    question = form.get("question", "").strip()
    result = orchestrator.route_query(db, DEFAULT_ORG_ID, question) if question else None
    return templates.TemplateResponse(
        "assistant.html", {"request": request, "question": question, "result": result, "current_user": current_user}
    )


# --- Agent Activity ----------------------------------------------------------

@router.get("/agent-activity", response_class=HTMLResponse)
def web_agent_activity(request: Request, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    logs = db.query(AgentLog).order_by(AgentLog.created_at.desc()).limit(100).all()
    return templates.TemplateResponse("agent_activity.html", {"request": request, "logs": logs, "current_user": current_user})


# --- Audit Log -----------------------------------------------------------

@router.get("/audit-log", response_class=HTMLResponse)
def web_audit_log(request: Request, entity_type: str | None = None, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    """AuditLog rows are written on every invoice create/update/delete and
    every approval decision (app/web/routes.py::_audit) - this is the
    first page that actually lets a person browse them. The data existed
    from Phase 11 onward; there was just never a UI for it until now."""
    query = db.query(AuditLog).order_by(AuditLog.timestamp.desc())
    if entity_type:
        query = query.filter(AuditLog.entity_type == entity_type)
    entries = query.limit(200).all()
    return templates.TemplateResponse(
        "audit_log.html", {"request": request, "entries": entries, "entity_type": entity_type, "current_user": current_user}
    )


# --- Vendors / Customers --------------------------------------------------

@router.get("/vendors", response_class=HTMLResponse)
def web_list_vendors(request: Request, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    vendors = db.query(Vendor).filter(Vendor.organization_id == DEFAULT_ORG_ID).order_by(Vendor.name).all()
    return templates.TemplateResponse("vendors_list.html", {"request": request, "vendors": vendors, "current_user": current_user})


@router.post("/vendors", response_class=HTMLResponse)
async def web_create_vendor(request: Request, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    form = await request.form()
    vendor = Vendor(organization_id=DEFAULT_ORG_ID, **VendorCreate(
        name=form.get("name", ""), email=form.get("email") or None, address=form.get("address") or None,
        tax_id=form.get("tax_id") or None,
    ).model_dump())
    db.add(vendor)
    db.commit()
    _audit(db, "vendor", vendor.id, "create", current_user.email, {"name": vendor.name})
    return RedirectResponse("/web/vendors", status_code=303)


@router.get("/vendors/{vendor_id}", response_class=HTMLResponse)
def web_vendor_detail(vendor_id: int, request: Request, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    vendor = db.query(Vendor).filter(Vendor.id == vendor_id, Vendor.organization_id == DEFAULT_ORG_ID).first()
    if vendor is None:
        return RedirectResponse("/web/vendors", status_code=303)
    invoices = invoice_tools.search_invoices(db, DEFAULT_ORG_ID, party_name=vendor.name)
    invoices = [i for i in invoices if i.vendor_id == vendor_id]  # party_name search also matches customers by name
    total_billed = invoice_tools.format_money_by_currency(invoice_tools.totals_by_currency(invoices))
    risky = [i for i in invoices if i.risk_score is not None and float(i.risk_score) >= 0.5]
    return templates.TemplateResponse("vendor_detail.html", {
        "request": request, "vendor": vendor, "invoices": invoices, "total_billed": total_billed,
        "risky_count": len(risky), "current_user": current_user,
        "credits": _credit_rows(db, vendor_id=vendor_id), "is_owner": current_user.role == UserRole.owner,
    })


@router.post("/vendors/{vendor_id}/delete")
def web_delete_vendor(vendor_id: int, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    """Guarded: only deletes when this vendor has zero invoices. Invoice.vendor_id
    has no ON DELETE behavior configured, so deleting a vendor with real invoice
    history would orphan those rows - the same class of gap 0a5aa82 already fixed
    once for invoice deletion itself. The only real use case is a vendor record
    accumulated purely from testing/exploration that never actually got used on
    an invoice; vendor_detail.html only renders this button in that same case,
    so this check is a backstop, not the only thing standing between a user and
    a bad delete."""
    vendor = db.query(Vendor).filter(Vendor.id == vendor_id, Vendor.organization_id == DEFAULT_ORG_ID).first()
    if vendor is not None and not vendor.invoices:
        name = vendor.name
        db.delete(vendor)
        db.commit()
        _audit(db, "vendor", vendor_id, "delete", current_user.email, {"name": name})
    return RedirectResponse("/web/vendors", status_code=303)


@router.get("/customers", response_class=HTMLResponse)
def web_list_customers(request: Request, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    customers = db.query(Customer).filter(Customer.organization_id == DEFAULT_ORG_ID).order_by(Customer.name).all()
    return templates.TemplateResponse("customers_list.html", {"request": request, "customers": customers, "current_user": current_user})


@router.post("/customers", response_class=HTMLResponse)
async def web_create_customer(request: Request, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    form = await request.form()
    customer = Customer(organization_id=DEFAULT_ORG_ID, **CustomerCreate(
        name=form.get("name", ""), email=form.get("email") or None, address=form.get("address") or None,
    ).model_dump())
    db.add(customer)
    db.commit()
    _audit(db, "customer", customer.id, "create", current_user.email, {"name": customer.name})
    return RedirectResponse("/web/customers", status_code=303)


def _credit_rows(db: Session, customer_id: int | None = None, vendor_id: int | None = None) -> list[dict]:
    """A party's on-account credits for display: the credit and what is still available of it."""
    return [
        {"credit": c, "available": on_account_service.available(db, c)}
        for c in on_account_service.credits_for_party(db, DEFAULT_ORG_ID, customer_id=customer_id, vendor_id=vendor_id)
    ]


@router.get("/customers/{customer_id}", response_class=HTMLResponse)
def web_customer_detail(customer_id: int, request: Request, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    customer = db.query(Customer).filter(Customer.id == customer_id, Customer.organization_id == DEFAULT_ORG_ID).first()
    if customer is None:
        return RedirectResponse("/web/customers", status_code=303)
    invoices = invoice_tools.search_invoices(db, DEFAULT_ORG_ID, party_name=customer.name)
    invoices = [i for i in invoices if i.customer_id == customer_id]
    total_billed = invoice_tools.format_money_by_currency(invoice_tools.totals_by_currency(invoices))
    return templates.TemplateResponse("customer_detail.html", {
        "request": request, "customer": customer, "invoices": invoices, "total_billed": total_billed,
        "current_user": current_user,
        "credits": _credit_rows(db, customer_id=customer_id), "is_owner": current_user.role == UserRole.owner,
    })


@router.post("/customers/{customer_id}/delete")
def web_delete_customer(customer_id: int, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    """Same guard as web_delete_vendor above, mirrored for Customer."""
    customer = db.query(Customer).filter(Customer.id == customer_id, Customer.organization_id == DEFAULT_ORG_ID).first()
    if customer is not None and not customer.invoices:
        name = customer.name
        db.delete(customer)
        db.commit()
        _audit(db, "customer", customer_id, "delete", current_user.email, {"name": name})
    return RedirectResponse("/web/customers", status_code=303)


# --- (Upload/extraction now lives inline on the New Invoice page - see
# web_new_invoice_upload above, under "Invoices".) ------------------------


@router.get("/invoices/{invoice_id}/source-pdf")
def web_view_source_pdf(invoice_id: int, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    """The other half of the real gap found live: the Upload flow saved
    every PDF to disk but never linked it to the invoice it created, so
    there was no way to look at the original again. Only ever serves
    the exact filename already stored on the invoice record - never a
    filename taken from the request - so there's no path-traversal
    surface here at all.

    Despite the field's name (source_pdf_filename, unchanged since
    before vision extraction existed - not worth a migration just to
    rename it), this now also serves scanned/photographed invoices
    saved as .jpg/.png by the vision upload path - hence guessing the
    media type from the actual saved extension rather than hardcoding
    application/pdf, which would have served an image's bytes mislabeled."""
    invoice = invoice_service.get_invoice(db, invoice_id)
    if invoice is None or not invoice.source_pdf_filename:
        raise HTTPException(status_code=404, detail="No original document is linked to this invoice.")

    name = invoice.source_pdf_filename
    document = document_service.get_document(db, invoice.organization_id, name)
    if document is not None:
        ext = Path(name).suffix
        return Response(
            content=document.content, media_type=document.media_type,
            headers={"Content-Disposition": f'attachment; filename="{invoice.invoice_number}{ext}"'.replace("\r", "").replace("\n", "")},
        )

    # Uploaded before documents were kept in the database: still served from
    # disk if the file survived (read_legacy_file refuses anything that is not
    # a generated name inside the upload directory).
    legacy = document_service.read_legacy_file(name)
    if legacy is not None:
        media_type = mimetypes.guess_type(legacy.name)[0] or "application/octet-stream"
        return FileResponse(legacy, media_type=media_type, filename=f"{invoice.invoice_number}{legacy.suffix}")

    raise HTTPException(
        status_code=404,
        detail="This invoice has a linked document, but the file is no longer stored. It was uploaded before documents "
               "were kept in the database and was on a server disk that has since been wiped - the extracted invoice data is unaffected.",
    )


@router.get("/invoices/{invoice_id}/pdf")
def web_download_invoice_pdf(invoice_id: int, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    """The outgoing-side counterpart to source-pdf above: generates a
    real PDF for an invoice WE issued to a customer (source-pdf is the
    opposite direction - a PDF a vendor already sent US). Only makes
    sense for outgoing invoices - an incoming one already has its own
    original document (source-pdf) if one was uploaded, and generating
    a fake "invoice we're sending" for money we owe a vendor would be
    actively wrong, not just unavailable."""
    invoice = invoice_service.get_invoice(db, invoice_id)
    if invoice is None:
        raise HTTPException(status_code=404, detail="Invoice not found.")
    if invoice.direction != InvoiceDirection.outgoing:
        raise HTTPException(status_code=400, detail="PDF generation is only available for outgoing (customer) invoices.")

    pdf_bytes = invoice_pdf_service.generate_invoice_pdf(invoice)
    return Response(
        content=pdf_bytes, media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{invoice.invoice_number}.pdf"'},
    )


@router.post("/invoices/{invoice_id}/generate-pay-link")
def web_generate_pay_link(invoice_id: int, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    """Older outgoing invoices (created before public_token existed)
    have none yet - create_invoice() generates one automatically for
    every new one now, this is just the catch-up path for existing data."""
    invoice = invoice_service.get_invoice(db, invoice_id)
    if invoice is not None:
        invoice_service.get_or_create_public_token(db, invoice)
    return RedirectResponse(f"/web/invoices/{invoice_id}", status_code=303)


_CREDIT_NOTICES = {
    "applied": ("success", "Applied. The on-account credit was used to pay this invoice."),
    "needs_owner": ("error", "Nothing was applied: only the account owner can apply an amount, or settle an invoice, above the owner-approval limit."),
    "invalid": ("error", "Nothing was applied: that amount is not available (it may exceed the credit, or what the invoice still owes), or the invoice is held for review."),
}


@router.post("/invoices/{invoice_id}/apply-credit")
async def web_apply_on_account_credit(invoice_id: int, request: Request, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    """Pays down an invoice from the same customer's/vendor's on-account credit.
    Every rule (same party, same currency, never more than is available or owed,
    not while held for review) lives in on_account_service.apply_credit()."""
    form = await request.form()
    invoice = invoice_service.get_invoice(db, invoice_id)
    if invoice is None or invoice.organization_id != DEFAULT_ORG_ID:
        raise HTTPException(status_code=404, detail="Invoice not found.")
    outcome = "invalid"
    try:
        credit = db.get(OnAccountCredit, int(form.get("credit_id") or 0))
        amount = Decimal(form.get("amount") or "0")
        # a large amount, or one that finishes off a large invoice, is the owner's call
        settles = amount >= balance_service.remaining_balance(db, invoice)
        if approval_limit.needs_owner(amount, current_user) or (settles and approval_limit.needs_owner(invoice.total, current_user)):
            _audit(db, "invoice", invoice.id, "apply_credit_refused_needs_owner", current_user.email, {"amount": str(amount)})
            return RedirectResponse(f"/web/invoices/{invoice_id}?credit=needs_owner", status_code=303)
        if credit is not None:
            on_account_service.apply_credit(db, credit, invoice, amount, applied_by=current_user.email)
            _audit(db, "invoice", invoice_id, "apply_credit", current_user.email, {"credit_id": credit.id, "amount": str(amount)})
            outcome = "applied"
    except (on_account_service.OnAccountError, InvalidOperation, ValueError) as e:
        db.rollback()
        logger.warning("On-account credit not applied to invoice %s: %s", invoice_id, e)
    return RedirectResponse(f"/web/invoices/{invoice_id}?credit={outcome}", status_code=303)


@router.post("/credits/{credit_id}/refund")
async def web_record_credit_refund(credit_id: int, request: Request, db: Session = Depends(get_db), current_user: User = Depends(require_owner)):
    """Owner-only. RECORDS that some of a credit was sent back to the payer (the transfer itself
    happens outside this app); it reduces what is available and never goes below zero."""
    form = await request.form()
    credit = db.get(OnAccountCredit, credit_id)
    if credit is None or credit.organization_id != DEFAULT_ORG_ID:
        raise HTTPException(status_code=404, detail="Credit not found.")
    try:
        amount = Decimal(form.get("amount") or "0")
        on_account_service.record_refund(db, credit, amount)
        _audit(db, "on_account_credit", credit_id, "refund", current_user.email, {"amount": str(amount), "note": (form.get("note") or "")[:200]})
    except (on_account_service.OnAccountError, InvalidOperation) as e:
        db.rollback()
        logger.warning("Credit refund not recorded for credit %s: %s", credit_id, e)
    back = f"/web/customers/{credit.customer_id}" if credit.customer_id is not None else f"/web/vendors/{credit.vendor_id}"
    return RedirectResponse(back, status_code=303)


@router.post("/invoices/{invoice_id}/credit-notes/new")
async def web_create_credit_note(invoice_id: int, request: Request, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    form = await request.form()
    invoice = invoice_service.get_invoice(db, invoice_id)
    if invoice is not None:
        try:
            amount = Decimal(form.get("amount") or "0")
            credit_note_service.create_credit_note(
                db, DEFAULT_ORG_ID, invoice, reason=form.get("reason", "").strip(), amount=amount, created_by=current_user.email,
            )
            _audit(db, "credit_note", invoice.id, "create", current_user.email, {"amount": str(amount)})
        except (credit_note_service.CreditNoteError, InvalidOperation) as e:
            logger.warning("Credit note rejected for invoice %s: %s", invoice_id, e)
    return RedirectResponse(f"/web/invoices/{invoice_id}", status_code=303)


@router.get("/credit-notes/{credit_note_id}/pdf")
def web_download_credit_note_pdf(credit_note_id: int, db: Session = Depends(get_db), current_user: User = Depends(require_login)):
    note = db.get(CreditNote, credit_note_id)
    if note is None:
        raise HTTPException(status_code=404, detail="Credit note not found.")
    invoice = invoice_service.get_invoice(db, note.invoice_id)
    pdf_bytes = invoice_pdf_service.generate_credit_note_pdf(note, invoice)
    return Response(
        content=pdf_bytes, media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{note.credit_note_number}.pdf"'},
    )
