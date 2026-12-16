"""
ORM models for Phase 1: the core invoicing tables from the Section 9
database design. Auth (users/roles) and the AI-related tables
(agent_actions, fraud_flags, approval_requests, etc.) are deliberately
left out here - they get added in the phases that actually need them,
so each phase's schema changes are easy to see and explain.

We use plain autoincrementing integer IDs rather than UUIDs for this
phase - simpler to read and type while learning/debugging. Swapping to
UUIDs later is a column-type change, not a redesign.
"""

import enum

from sqlalchemy import (
    Column, Integer, String, Numeric, Date, DateTime, ForeignKey, Enum, Boolean, Text, LargeBinary
)
from sqlalchemy.orm import relationship, deferred

from app.utils.time import utcnow_naive

from app.database.session import Base


class InvoiceDirection(str, enum.Enum):
    incoming = "incoming"   # a vendor billing us
    outgoing = "outgoing"   # us billing a customer


class PaymentStatus(str, enum.Enum):
    unpaid = "unpaid"
    partially_paid = "partially_paid"
    paid = "paid"
    overdue = "overdue"


class InvoiceStatus(str, enum.Enum):
    draft = "draft"
    pending_review = "pending_review"
    validated = "validated"
    approved = "approved"
    rejected = "rejected"
    sent = "sent"


class Organization(Base):
    __tablename__ = "organizations"

    id = Column(Integer, primary_key=True)
    name = Column(String(255), nullable=False)
    created_at = Column(DateTime, default=utcnow_naive)

    customers = relationship("Customer", back_populates="organization")
    vendors = relationship("Vendor", back_populates="organization")
    invoices = relationship("Invoice", back_populates="organization")


class Customer(Base):
    __tablename__ = "customers"

    id = Column(Integer, primary_key=True)
    organization_id = Column(Integer, ForeignKey("organizations.id"), nullable=False)
    name = Column(String(255), nullable=False)
    email = Column(String(255))
    address = Column(String(500))
    # Real gap found while exploring customer invoicing: Vendor has had
    # this since Phase 1 (it powers the "new vendor" risk signal) -
    # Customer never got the same column, which made an equivalent
    # signal for outgoing/customer invoices structurally impossible.
    created_at = Column(DateTime, default=utcnow_naive)

    organization = relationship("Organization", back_populates="customers")
    invoices = relationship("Invoice", back_populates="customer")
    # Deleting a customer also deletes the replies they sent (Customer Reply Agent).
    replies = relationship("CustomerReply", back_populates="customer", cascade="all, delete-orphan")


class Vendor(Base):
    __tablename__ = "vendors"

    id = Column(Integer, primary_key=True)
    organization_id = Column(Integer, ForeignKey("organizations.id"), nullable=False)
    name = Column(String(255), nullable=False)
    email = Column(String(255))
    address = Column(String(500))
    # A business's Tax ID/EIN/license number is a far more reliable
    # match key than its name - two different vendors can share a
    # near-identical name, but never a real tax ID. Used by the
    # upload-review flow to identify a vendor already on file even
    # when the extracted name doesn't match it exactly.
    tax_id = Column(String(50))
    created_at = Column(DateTime, default=utcnow_naive)

    organization = relationship("Organization", back_populates="vendors")
    invoices = relationship("Invoice", back_populates="vendor")


class Invoice(Base):
    __tablename__ = "invoices"

    id = Column(Integer, primary_key=True)
    organization_id = Column(Integer, ForeignKey("organizations.id"), nullable=False)
    direction = Column(Enum(InvoiceDirection), nullable=False)

    invoice_number = Column(String(100), nullable=False)
    vendor_id = Column(Integer, ForeignKey("vendors.id"), nullable=True)
    customer_id = Column(Integer, ForeignKey("customers.id"), nullable=True)

    invoice_date = Column(Date, nullable=False)
    due_date = Column(Date, nullable=False)

    subtotal = Column(Numeric(12, 2), nullable=False, default=0)
    tax = Column(Numeric(12, 2), nullable=False, default=0)
    discount = Column(Numeric(12, 2), nullable=False, default=0)
    total = Column(Numeric(12, 2), nullable=False, default=0)
    currency = Column(String(3), nullable=False, default="USD")

    payment_terms = Column(String(50), default="Net 30")
    payment_status = Column(Enum(PaymentStatus), nullable=False, default=PaymentStatus.unpaid)
    invoice_status = Column(Enum(InvoiceStatus), nullable=False, default=InvoiceStatus.draft)

    confidence_score = Column(Numeric(4, 3), nullable=True)   # set by Extraction Agent in Phase 2+
    risk_score = Column(Numeric(4, 3), nullable=True)          # set by Fraud Agent in Phase 7+

    # A real gap found live: the Upload flow saved every PDF to disk
    # under a generated name, but never recorded that name anywhere -
    # the file existed, but nothing in the app could ever find it again.
    # Only the filename is stored (not a full path) - UPLOAD_DIR is
    # already known from config, so this stays portable if that
    # directory ever moves.
    source_pdf_filename = Column(String(255), nullable=True)

    # The unguessable identifier the public /pay/<token> page (and a
    # Stripe Checkout redirect back to it) uses instead of the
    # sequential `id` - a customer paying their own invoice must never
    # be able to page through 1, 2, 3... and see (or pay!) someone
    # else's. Only outgoing invoices get one (see
    # invoice_service.get_or_create_public_token()) - there is no
    # "customer view" of an invoice we owe a vendor.
    public_token = Column(String(64), nullable=True, unique=True, index=True)

    created_at = Column(DateTime, default=utcnow_naive)

    organization = relationship("Organization", back_populates="invoices")
    vendor = relationship("Vendor", back_populates="invoices")
    customer = relationship("Customer", back_populates="invoices")
    items = relationship("InvoiceItem", back_populates="invoice", cascade="all, delete-orphan")
    payments = relationship("Payment", back_populates="invoice", cascade="all, delete-orphan")

    # FraudFlag/AgentLog/Communication weren't declared as relationships
    # here at all until this fix - each had an invoice_id foreign key
    # from ITS side, but nothing cascaded from the Invoice side. SQLite
    # doesn't enforce foreign keys by default, so deleting an invoice
    # silently left orphaned rows behind; Postgres correctly rejects
    # the delete outright with a foreign-key violation. Found via a
    # real 500 error on the live Postgres deployment - SQLite had been
    # masking this the entire time it was the only database tested
    # against.
    fraud_flags = relationship("FraudFlag", cascade="all, delete-orphan")
    agent_logs = relationship("AgentLog", cascade="all, delete-orphan")
    communications = relationship("Communication", cascade="all, delete-orphan")
    credit_notes = relationship("CreditNote", cascade="all, delete-orphan")
    # Deleting an invoice also deletes any promises to pay it (Customer Reply Agent).
    payment_promises = relationship("PaymentPromise", back_populates="invoice", cascade="all, delete-orphan")


class InvoiceItem(Base):
    __tablename__ = "invoice_items"

    id = Column(Integer, primary_key=True)
    invoice_id = Column(Integer, ForeignKey("invoices.id"), nullable=False)
    description = Column(String(500), nullable=False)
    quantity = Column(Numeric(12, 3), nullable=False, default=1)
    unit_price = Column(Numeric(12, 2), nullable=False, default=0)
    line_total = Column(Numeric(12, 2), nullable=False, default=0)
    category = Column(String(100), nullable=True)  # set by Classification Agent in Phase 4+

    invoice = relationship("Invoice", back_populates="items")


class Payment(Base):
    __tablename__ = "payments"

    id = Column(Integer, primary_key=True)
    invoice_id = Column(Integer, ForeignKey("invoices.id"), nullable=False)
    amount = Column(Numeric(12, 2), nullable=False)
    paid_date = Column(Date, nullable=False)
    method = Column(String(50), default="bank_transfer")
    status = Column(String(50), default="completed")
    # Which imported bank transaction this Payment came from, if any -
    # nullable because a human can still mark an invoice paid with no
    # bank record behind it (cash, check never digitized). Set by both
    # the Reconciliation Agent's auto/confirmed match and the Cash
    # Application Agent's applied allocations, so a Payment's origin is
    # always traceable back to the statement line that produced it.
    bank_transaction_id = Column(Integer, ForeignKey("bank_transactions.id"), nullable=True)

    invoice = relationship("Invoice", back_populates="payments")


class FraudFlag(Base):
    """
    Phase 4: one row per fraud/risk assessment. Kept separate from the
    Invoice table (even though Invoice also carries a denormalized
    risk_score for quick display) because a full assessment has
    several human-readable reasons and an LLM-written explanation
    attached to it - that's assessment history, not a single number.
    """
    __tablename__ = "fraud_flags"

    id = Column(Integer, primary_key=True)
    invoice_id = Column(Integer, ForeignKey("invoices.id"), nullable=False)
    risk_score = Column(Numeric(4, 3), nullable=False)
    reasons_json = Column(String(2000), nullable=False)  # JSON-encoded list[str] of rule-based reasons
    explanation = Column(String(2000), nullable=True)     # LLM-written prose version of the reasons
    created_at = Column(DateTime, default=utcnow_naive)

    invoice = relationship("Invoice", back_populates="fraud_flags")


class AgentLog(Base):
    """
    Phase 5: one row per agent step the Orchestrator runs. This is
    Section 21's observability requirement made real - it's what
    powers the Agent Activity page, and it's the actual evidence (not
    just a claim) of which agent ran, why, and whether it succeeded.
    """
    __tablename__ = "agent_logs"

    id = Column(Integer, primary_key=True)
    task_id = Column(String(64), nullable=False)          # groups all steps from one pipeline run
    invoice_id = Column(Integer, ForeignKey("invoices.id"), nullable=True)
    agent_name = Column(String(100), nullable=False)
    status = Column(String(20), nullable=False)             # success | failed
    input_summary = Column(String(500), nullable=True)
    output_summary = Column(String(500), nullable=True)
    duration_ms = Column(Integer, nullable=False)
    error = Column(String(1000), nullable=True)
    created_at = Column(DateTime, default=utcnow_naive)


class Communication(Base):
    """
    Phase 7: a drafted (and, once approved, sent) message. "sent" is a
    simulated status change by default (no SMTP configured) - the same
    pattern this project uses for simulated payments, demonstrating the
    human-in-the-loop approval gate itself. Setting SMTP_HOST/USER/
    PASSWORD (see app/services/email_service.py) makes it a genuine
    SMTP send instead; a real send that fails lands in "send_failed"
    rather than silently pretending to succeed.
    """
    __tablename__ = "communications"

    id = Column(Integer, primary_key=True)
    invoice_id = Column(Integer, ForeignKey("invoices.id"), nullable=False)
    recipient = Column(String(255), nullable=False)
    subject = Column(String(255), nullable=False)
    body = Column(String(3000), nullable=False)
    status = Column(String(20), nullable=False, default="draft")  # draft | sent | send_failed | rejected
    created_at = Column(DateTime, default=utcnow_naive)
    sent_at = Column(DateTime, nullable=True)

    invoice = relationship("Invoice", back_populates="communications")


class ApprovalRequest(Base):
    """
    Phase 8: the single unified human-in-the-loop queue (Section 39).
    Before this, "requires approval" was two disconnected, ad-hoc
    mechanisms - an invoice_status value a human could freely edit
    away, and a Communications page button. This table is what makes
    approval a real, tracked event: which agent asked for it, why, and
    who decided what. `type` + `related_id` point at whatever needs
    approval (an Invoice or a Communication) rather than one column
    per approvable thing, since the list of approvable action types
    will keep growing.
    """
    __tablename__ = "approval_requests"

    id = Column(Integer, primary_key=True)
    type = Column(String(50), nullable=False)              # "high_risk_invoice" | "send_communication"
    related_id = Column(Integer, nullable=False)
    requested_by_agent = Column(String(100), nullable=False)
    reason = Column(String(1000), nullable=False)
    status = Column(String(20), nullable=False, default="pending")  # pending | approved | rejected
    created_at = Column(DateTime, default=utcnow_naive)
    decided_at = Column(DateTime, nullable=True)


class UserRole(str, enum.Enum):
    owner = "owner"          # can approve/reject, everything a bookkeeper can
    bookkeeper = "bookkeeper"  # can create/edit/upload invoices, cannot approve


class User(Base):
    """
    Phase 11: the first real login in this project. Password is never
    stored or compared in plain text - see app/security/auth.py, which
    uses hashlib.scrypt (Python's stdlib, no third-party dependency)
    rather than storing anything reversible.
    """
    __tablename__ = "users"

    id = Column(Integer, primary_key=True)
    organization_id = Column(Integer, ForeignKey("organizations.id"), nullable=False)
    email = Column(String(255), nullable=False, unique=True)
    password_hash = Column(String(255), nullable=False)
    role = Column(Enum(UserRole), nullable=False, default=UserRole.bookkeeper)
    created_at = Column(DateTime, default=utcnow_naive)


class AuditLog(Base):
    """
    Phase 11: Section 9's audit_logs table, finally built. Distinct
    from AgentLog (which records agent decisions) - this records
    HUMAN actions: who created, edited, or deleted what, and when.
    Append-only in spirit - nothing in this app ever updates or
    deletes an AuditLog row once written.
    """
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True)
    entity_type = Column(String(50), nullable=False)   # "invoice" | "communication" | ...
    entity_id = Column(Integer, nullable=False)
    action = Column(String(50), nullable=False)          # "create" | "update" | "delete"
    performed_by = Column(String(255), nullable=False)    # user email, or "system" for unauthenticated/API actions
    timestamp = Column(DateTime, default=utcnow_naive)
    details_json = Column(String(1000), nullable=True)


class RecurringFrequency(str, enum.Enum):
    weekly = "weekly"
    monthly = "monthly"
    quarterly = "quarterly"
    yearly = "yearly"


class RecurringInvoice(Base):
    """
    Real gap from a "could a local business actually run on this"
    review: every invoice was a one-off - a business billing the same
    customer every month (a retainer, a subscription) had no help at
    all with that pattern, just re-typing the same invoice by hand each
    time. This is a reusable template, not an invoice itself -
    recurring_invoice_service.generate_due_invoices() turns a due one
    into a real Invoice through the exact same invoice_service.create_
    invoice() path everything else uses, so fraud/classification still
    run on every generated invoice like normal.

    Outgoing/customer-only - there's no equivalent concept for a
    vendor invoice; those arrive from the vendor on their own schedule,
    we don't generate them.
    """
    __tablename__ = "recurring_invoices"

    id = Column(Integer, primary_key=True)
    organization_id = Column(Integer, ForeignKey("organizations.id"), nullable=False)
    customer_id = Column(Integer, ForeignKey("customers.id"), nullable=False)
    name = Column(String(255), nullable=False)  # e.g. "Monthly retainer - Riverside Cafe"
    frequency = Column(Enum(RecurringFrequency), nullable=False)
    next_run_date = Column(Date, nullable=False)
    due_days = Column(Integer, nullable=False, default=30)  # generated invoice's due_date = its invoice_date + this
    currency = Column(String(3), nullable=False, default="USD")
    tax = Column(Numeric(12, 2), nullable=False, default=0)
    discount = Column(Numeric(12, 2), nullable=False, default=0)
    payment_terms = Column(String(50), default="Net 30")
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime, default=utcnow_naive)

    customer = relationship("Customer")
    items = relationship("RecurringInvoiceItem", back_populates="recurring_invoice", cascade="all, delete-orphan")


class RecurringInvoiceItem(Base):
    __tablename__ = "recurring_invoice_items"

    id = Column(Integer, primary_key=True)
    recurring_invoice_id = Column(Integer, ForeignKey("recurring_invoices.id"), nullable=False)
    description = Column(String(500), nullable=False)
    quantity = Column(Numeric(12, 3), nullable=False, default=1)
    unit_price = Column(Numeric(12, 2), nullable=False, default=0)

    recurring_invoice = relationship("RecurringInvoice", back_populates="items")


class BankTransaction(Base):
    """
    Reconciliation Agent's input and working state - one row per line
    from an imported bank/ledger CSV export. Deliberately separate from
    Payment: a BankTransaction is a claim from the bank that hasn't
    necessarily been tied to anything yet; a Payment is the confirmed,
    reconciled fact once one has been matched to an invoice (see
    app/agents/reconciliation_agent.py's _record_payment() - the first
    code in this project to ever write a Payment row; the table existed
    in the schema since Phase 1, but every prior "mark paid" action just
    flipped Invoice.payment_status directly with no record behind it).
    """
    __tablename__ = "bank_transactions"

    id = Column(Integer, primary_key=True)
    organization_id = Column(Integer, ForeignKey("organizations.id"), nullable=False)
    transaction_date = Column(Date, nullable=False)
    description = Column(String(500), nullable=False)
    # Signed, standard bank-statement convention: negative = money out
    # (can only settle an incoming/vendor bill), positive = money in
    # (can only settle an outgoing/customer invoice). This sign is what
    # reconciliation_agent._candidate_invoices() uses to never cross-match
    # a vendor bill against a customer invoice that happens to share a total.
    amount = Column(Numeric(12, 2), nullable=False)
    currency = Column(String(3), nullable=False, default="USD")
    status = Column(String(20), nullable=False, default="unmatched")  # unmatched | matched | ignored
    matched_invoice_id = Column(Integer, ForeignKey("invoices.id"), nullable=True)
    suggested_invoice_id = Column(Integer, ForeignKey("invoices.id"), nullable=True)
    match_confidence = Column(String(20), nullable=True)  # "exact" | "likely" | "ambiguous" | None
    # LLM-written, cached the first time this transaction is left
    # unmatched - never regenerated on every re-scan, so opening the
    # Reconciliation page can't trigger a pile of LLM calls (a real
    # mistake made and fixed once already this project - see the
    # reasoning-model second-opinion feature's history).
    explanation = Column(String(1000), nullable=True)
    created_at = Column(DateTime, default=utcnow_naive)

    matched_invoice = relationship("Invoice", foreign_keys=[matched_invoice_id])
    suggested_invoice = relationship("Invoice", foreign_keys=[suggested_invoice_id])
    # Cash Application Agent's proposed breakdown, if Reconciliation Agent
    # itself found no single-invoice suggestion - see that agent's docstring.
    allocations = relationship("SuggestedAllocation", back_populates="bank_transaction", cascade="all, delete-orphan")
    # A split allocation settles several invoices with no single
    # matched_invoice_id to point to - this is how the "Recently matched"
    # view finds them all after apply_allocation() clears the
    # SuggestedAllocation rows it came from.
    payments = relationship("Payment")


class SuggestedAllocation(Base):
    """
    The Cash Application Agent's proposed breakdown of one
    BankTransaction across one or more invoices - the thing Reconciliation
    Agent's single exact-amount match can't express. A transaction gets a
    fresh set of these rows each time it's scanned (old ones cleared
    first); nothing here moves money or changes an invoice's status until
    a human applies the whole set via cash_application_agent.apply_
    allocation() - proposing an allocation and applying one are
    deliberately different actions, same as every other agent's
    suggest-then-confirm pattern in this app.
    """
    __tablename__ = "suggested_allocations"

    id = Column(Integer, primary_key=True)
    bank_transaction_id = Column(Integer, ForeignKey("bank_transactions.id"), nullable=False)
    invoice_id = Column(Integer, ForeignKey("invoices.id"), nullable=False)
    amount = Column(Numeric(12, 2), nullable=False)
    kind = Column(String(20), nullable=False)  # "partial" | "split_share"
    created_at = Column(DateTime, default=utcnow_naive)

    bank_transaction = relationship("BankTransaction", back_populates="allocations")
    invoice = relationship("Invoice")


class StoredDocument(Base):
    """
    The original file behind an uploaded invoice (PDF, scan or photo),
    kept in the database so it survives a redeploy. The invoice points at it
    through Invoice.source_pdf_filename (the generated name below; the field
    keeps its old name rather than get a migration just to be renamed). A
    new table rather than a column on invoices because create_all() builds
    new tables for free. `content` is deferred: listing or checking
    documents never drags every file's bytes into memory.
    """
    __tablename__ = "stored_documents"

    id = Column(Integer, primary_key=True)
    organization_id = Column(Integer, ForeignKey("organizations.id"), nullable=False)
    filename = Column(String(64), nullable=False, unique=True)     # server-generated, see document_service
    media_type = Column(String(100), nullable=False)
    size_bytes = Column(Integer, nullable=False)
    sha256 = Column(String(64), nullable=False)
    content = deferred(Column(LargeBinary, nullable=False))
    created_at = Column(DateTime, default=utcnow_naive)


class OnAccountCredit(Base):
    """
    Money a customer (or, for a vendor, we) paid that is not yet attached to
    any invoice: an overpayment's excess, or a deposit received before the
    invoice existed. Holding it as its own record - rather than leaving it
    unrecorded or forcing it onto an invoice that does not owe it - is what
    lets the books stay honest about money we are holding for someone.

    Exactly one of customer_id / vendor_id is set (money in from a customer,
    or money out that a vendor now owes back). What is still AVAILABLE is
    amount - sum(applications) - refunded_amount; see on_account_service.
    Applying credit to an invoice writes an ordinary Payment row
    (method="on_account_credit"), so every balance in the app keeps coming
    from the one place balances come from.
    """
    __tablename__ = "on_account_credits"

    id = Column(Integer, primary_key=True)
    organization_id = Column(Integer, ForeignKey("organizations.id"), nullable=False)
    customer_id = Column(Integer, ForeignKey("customers.id"), nullable=True)
    vendor_id = Column(Integer, ForeignKey("vendors.id"), nullable=True)
    amount = Column(Numeric(12, 2), nullable=False)
    currency = Column(String(3), nullable=False)
    refunded_amount = Column(Numeric(12, 2), nullable=False, default=0)
    source_bank_transaction_id = Column(Integer, ForeignKey("bank_transactions.id"), nullable=True, unique=True)
    note = Column(String(500), nullable=True)
    created_by = Column(String(255), nullable=False)
    created_at = Column(DateTime, default=utcnow_naive)

    customer = relationship("Customer")
    vendor = relationship("Vendor")
    applications = relationship("CreditApplication", back_populates="credit")


class CreditApplication(Base):
    """One use of an on-account credit: how much of it went onto which invoice (through which Payment)."""
    __tablename__ = "credit_applications"

    id = Column(Integer, primary_key=True)
    credit_id = Column(Integer, ForeignKey("on_account_credits.id"), nullable=False)
    invoice_id = Column(Integer, ForeignKey("invoices.id"), nullable=False)
    payment_id = Column(Integer, ForeignKey("payments.id"), nullable=False)
    amount = Column(Numeric(12, 2), nullable=False)
    applied_by = Column(String(255), nullable=False)
    applied_at = Column(DateTime, default=utcnow_naive)

    credit = relationship("OnAccountCredit", back_populates="applications")


class AppliedPassword(Base):
    """
    Which value of OWNER_PASSWORD / BOOKKEEPER_PASSWORD was last applied (as a
    hash). The setting is applied when it CHANGES, not on every start - or a
    password changed in the app would silently revert at the next restart.
    """
    __tablename__ = "applied_passwords"

    id = Column(Integer, primary_key=True)
    email = Column(String(255), nullable=False, unique=True)
    applied_hash = Column(String(255), nullable=False)
    applied_at = Column(DateTime, default=utcnow_naive)


class ApiKey(Base):
    """
    A key for something that is not a person in a browser to use the JSON API.
    Only a SHA-256 of the key is stored (the key is long and random, so a fast
    hash is enough); the key itself is shown once, when created. A key never has
    owner rights: it can read and write records, not change review status.
    """
    __tablename__ = "api_keys"

    id = Column(Integer, primary_key=True)
    organization_id = Column(Integer, ForeignKey("organizations.id"), nullable=False)
    name = Column(String(100), nullable=False)
    prefix = Column(String(16), nullable=False)               # to tell keys apart on screen
    key_hash = Column(String(64), nullable=False, unique=True)
    created_by = Column(String(255), nullable=False)
    created_at = Column(DateTime, default=utcnow_naive)
    last_used_at = Column(DateTime, nullable=True)
    revoked_at = Column(DateTime, nullable=True)


class StripePayment(Base):
    """
    One row per Stripe Checkout session already turned into a Payment.
    Stripe retries webhooks (and can deliver an event twice), so "mark it
    paid" must be safe to repeat: the unique session_id is what makes a
    second delivery of the same session a no-op instead of a second
    Payment. A separate table rather than a column on payments, because
    this app creates tables with create_all() and has no migrations - a
    new column on an existing table would never reach a deployed database.
    """
    __tablename__ = "stripe_payments"

    id = Column(Integer, primary_key=True)
    session_id = Column(String(255), nullable=False, unique=True)
    invoice_id = Column(Integer, ForeignKey("invoices.id"), nullable=False)
    payment_id = Column(Integer, ForeignKey("payments.id"), nullable=False)
    amount = Column(Numeric(12, 2), nullable=False)
    # Stripe's id for the charge's payment: how a LATER refund or dispute event finds this payment.
    payment_intent_id = Column(String(255), nullable=True, index=True)
    # Money taken back since: refunds plus lost disputes (cumulative). Makes a re-delivered event a no-op.
    reversed_amount = Column(Numeric(12, 2), nullable=True, default=0)
    # What Stripe kept from this payment, in the invoice's currency; None if not known.
    fee_amount = Column(Numeric(12, 2), nullable=True)
    created_at = Column(DateTime, default=utcnow_naive)


class StripeDispute(Base):
    """
    A card dispute (chargeback) on a payment we recorded. While it is open the
    money is at risk and someone has to answer it in Stripe before a deadline,
    so it is shown on the owner's Dashboard. The ledger changes only when it is
    FINAL: a lost dispute reverses the payment; a won one changes nothing.
    """
    __tablename__ = "stripe_disputes"

    id = Column(Integer, primary_key=True)
    dispute_id = Column(String(255), nullable=False, unique=True)
    invoice_id = Column(Integer, ForeignKey("invoices.id"), nullable=False)
    amount = Column(Numeric(12, 2), nullable=False)
    currency = Column(String(3), nullable=False)
    reason = Column(String(100), nullable=True)
    status = Column(String(40), nullable=False)          # Stripe's: needs_response, under_review, won, lost, ...
    evidence_due_by = Column(DateTime, nullable=True)
    reversal_recorded = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime, default=utcnow_naive)
    closed_at = Column(DateTime, nullable=True)


class ResolverCase(Base):
    """
    The Reconciliation Resolver's latest answer for one bank transaction:
    what it thinks the money is, the evidence, and the readings it ruled
    out. One row per transaction, rewritten on every scan (so it always
    reflects the CURRENT ledger); decision records what a person did with
    it. Nothing here moves money - accepting a proposal goes through
    resolver_case_service.accept_case(), which re-derives the answer and
    hands it to cash_application_agent.apply_allocation() (its own
    apply-time check included).
    """
    __tablename__ = "resolver_cases"

    id = Column(Integer, primary_key=True)
    organization_id = Column(Integer, ForeignKey("organizations.id"), nullable=False)
    bank_transaction_id = Column(Integer, ForeignKey("bank_transactions.id"), nullable=False, unique=True)
    status = Column(String(20), nullable=False)          # "proposal" | "needs_review"
    hypothesis = Column(String(30), nullable=False)
    score = Column(Numeric(4, 2), nullable=False, default=0)
    reason = Column(Text, nullable=False)
    allocations_json = Column(Text, nullable=False, default="[]")    # [{invoice_id, invoice_number, amount}]
    evidence_json = Column(Text, nullable=False, default="[]")       # [str]
    alternatives_json = Column(Text, nullable=False, default="[]")   # [{hypothesis, summary, score}]
    source = Column(String(20), nullable=False, default="scripted")  # "scripted" | "model"
    # Set only when the best reading is a short payment small enough, and well
    # enough identified, that an owner may write the gap off (see
    # resolver_case_service.writeoff_offer). The amount that would be credited.
    writeoff_gap = Column(Numeric(12, 2), nullable=True)
    # Set when the money (or its excess over the invoice) can be kept on account - the amount that would be.
    onaccount_amount = Column(Numeric(12, 2), nullable=True)
    decision = Column(String(20), nullable=True)                     # "accepted" | "written_off" | None
    decided_by = Column(String(255), nullable=True)
    created_at = Column(DateTime, default=utcnow_naive)
    updated_at = Column(DateTime, default=utcnow_naive, onupdate=utcnow_naive)

    bank_transaction = relationship("BankTransaction")


class CreditNote(Base):
    """
    Real gap from a "could a local business actually run on this"
    review: no way to record a refund or a billing correction against
    an outgoing invoice - the invoice's own line items and total are
    the original bill and should stay that way as a historical record;
    a credit note is a separate document referencing it, the same way
    real accounting handles this (never edit the original invoice).

    Deliberately does NOT auto-change Invoice.payment_status - that
    field is only ever changed by an explicit human action elsewhere
    in this app (mark paid, an owner's status override), and a credit
    note isn't the same fact as "we received money." A human decides
    what a credit note means for the invoice's status, same as every
    other financial status change in this app.
    """
    __tablename__ = "credit_notes"

    id = Column(Integer, primary_key=True)
    organization_id = Column(Integer, ForeignKey("organizations.id"), nullable=False)
    invoice_id = Column(Integer, ForeignKey("invoices.id"), nullable=False)
    credit_note_number = Column(String(100), nullable=False)
    reason = Column(String(500), nullable=False)
    amount = Column(Numeric(12, 2), nullable=False)
    currency = Column(String(3), nullable=False)
    created_by = Column(String(255), nullable=False)
    created_at = Column(DateTime, default=utcnow_naive)

    invoice = relationship("Invoice", back_populates="credit_notes")


# --------------------------------------------------------------------------
# Customer Reply Agent (see app/agents/customer_reply_agent.py)
# --------------------------------------------------------------------------

class CustomerReply(Base):
    """
    One message a customer sent back to us, for example an answer to a
    payment reminder. The Customer Reply Agent reads it, decides what it
    means, and records what it did in ReplyAction rows (below).
    """
    __tablename__ = "customer_replies"

    id = Column(Integer, primary_key=True)
    organization_id = Column(Integer, ForeignKey("organizations.id"), nullable=False)
    customer_id = Column(Integer, ForeignKey("customers.id"), nullable=False)
    reply_text = Column(Text, nullable=False)              # what the customer wrote
    category = Column(String(30), nullable=False, default="other")   # e.g. "promise_to_pay", "dispute"
    summary = Column(String(500), nullable=False, default="")        # one line, written by the AI
    status = Column(String(20), nullable=False, default="needs_person")  # "handled" | "needs_person"
    draft_communication_id = Column(Integer, nullable=True)  # the draft answer, if one was written
    created_at = Column(DateTime, default=utcnow_naive)

    customer = relationship("Customer", back_populates="replies")
    # "cascade" means: when a reply is deleted, its actions are deleted too.
    actions = relationship("ReplyAction", back_populates="reply", cascade="all, delete-orphan")


class ReplyAction(Base):
    """One tool the agent used for a reply, and what happened."""
    __tablename__ = "reply_actions"

    id = Column(Integer, primary_key=True)
    reply_id = Column(Integer, ForeignKey("customer_replies.id"), nullable=False)
    tool = Column(String(30), nullable=False)                   # e.g. "record_promise"
    invoice_number = Column(String(100), nullable=False, default="")
    outcome = Column(String(20), nullable=False)                # "done" | "refused" | "info"
    result = Column(String(500), nullable=False)                # a sentence saying what happened

    reply = relationship("CustomerReply", back_populates="actions")


class PaymentPromise(Base):
    """A customer's promise to pay an invoice by a certain date."""
    __tablename__ = "payment_promises"

    id = Column(Integer, primary_key=True)
    organization_id = Column(Integer, ForeignKey("organizations.id"), nullable=False)
    invoice_id = Column(Integer, ForeignKey("invoices.id"), nullable=False)
    promised_date = Column(Date, nullable=False)
    reply_id = Column(Integer, nullable=True)    # the reply the promise came from
    created_at = Column(DateTime, default=utcnow_naive)

    invoice = relationship("Invoice", back_populates="payment_promises")
