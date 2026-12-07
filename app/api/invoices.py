"""
Invoice CRUD JSON API. All the actual logic lives in
app/services/invoice_service.py so it's shared with the HTML pages
in app/web/routes.py - this file is just the HTTP layer on top.

Every route requires a login (the same session cookie as the web UI) and
writes the same audit entries the web UI does. Changing an invoice's REVIEW
status is owner-only here too - the web UI's equivalent is its owner-only
status-override route - so the API cannot be used to skip that control.
"""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.models.models import Invoice, InvoiceDirection, PaymentStatus, User, UserRole
from app.schemas.invoice import InvoiceCreate, InvoiceRead, InvoiceUpdate
from app.security.deps import require_api_user
from app.services import audit_service, invoice_service
from app.services.validation_service import InvoiceValidationError, OwnerApprovalNeeded

router = APIRouter(prefix="/invoices", tags=["invoices"])

DEFAULT_ORG_ID = 1


def _get_own_invoice(db: Session, invoice_id: int, user: User) -> Invoice:
    """404 for a missing invoice AND for one in another organization - the
    caller must not be able to tell the two apart."""
    invoice = invoice_service.get_invoice(db, invoice_id)
    if invoice is None or invoice.organization_id != user.organization_id:
        raise HTTPException(status_code=404, detail="Invoice not found")
    return invoice


@router.post("", response_model=InvoiceRead, status_code=201)
def create_invoice(payload: InvoiceCreate, db: Session = Depends(get_db), user: User = Depends(require_api_user)):
    try:
        invoice = invoice_service.create_invoice(db, DEFAULT_ORG_ID, payload)
    except InvoiceValidationError as e:
        raise HTTPException(status_code=422, detail=str(e))
    audit_service.record(db, "invoice", invoice.id, "create", user.email, {"invoice_number": invoice.invoice_number, "via": "api"})
    return invoice


@router.get("", response_model=list[InvoiceRead])
def list_invoices(
    direction: InvoiceDirection | None = None,
    payment_status: PaymentStatus | None = None,
    q: str | None = None,
    db: Session = Depends(get_db),
    user: User = Depends(require_api_user),
):
    return invoice_service.list_invoices(db, user.organization_id, direction, payment_status, q=q)


@router.get("/{invoice_id}", response_model=InvoiceRead)
def get_invoice(invoice_id: int, db: Session = Depends(get_db), user: User = Depends(require_api_user)):
    return _get_own_invoice(db, invoice_id, user)


@router.put("/{invoice_id}", response_model=InvoiceRead)
def update_invoice(invoice_id: int, payload: InvoiceUpdate, db: Session = Depends(get_db), user: User = Depends(require_api_user)):
    invoice = _get_own_invoice(db, invoice_id, user)
    old_review_status = invoice.invoice_status.value
    changes_review_status = payload.invoice_status is not None and payload.invoice_status != invoice.invoice_status
    if changes_review_status and user.role != UserRole.owner:
        raise HTTPException(status_code=403, detail="Only the account owner can change an invoice's review status.")
    fields = list(payload.model_dump(exclude_unset=True).keys())
    try:
        updated = invoice_service.update_invoice(db, invoice, payload, is_owner=user.role == UserRole.owner)
    except OwnerApprovalNeeded as e:
        audit_service.record(db, "invoice", invoice_id, "mark_paid_refused_needs_owner", user.email, {"via": "api"})
        raise HTTPException(status_code=403, detail=str(e))
    except InvoiceValidationError as e:
        raise HTTPException(status_code=422, detail=str(e))
    audit_service.record(db, "invoice", invoice_id, "update", user.email, {"fields": fields, "via": "api"})
    if changes_review_status:
        audit_service.record(
            db, "invoice", invoice_id, "status_override", user.email,
            {"from": old_review_status, "to": updated.invoice_status.value, "via": "api"},
        )
    return updated


@router.delete("/{invoice_id}", status_code=204)
def delete_invoice(invoice_id: int, db: Session = Depends(get_db), user: User = Depends(require_api_user)):
    invoice = _get_own_invoice(db, invoice_id, user)
    invoice_service.delete_invoice(db, invoice)
    audit_service.record(db, "invoice", invoice_id, "delete", user.email, {"via": "api"})
    return None
