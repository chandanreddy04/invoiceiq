"""
Read-only lookups for the reconciliation resolver - the "questions it can
ask the database". Every function here only READS and returns plain,
structured data; none writes a payment, changes an invoice, or sends
anything. That is deliberate: when a model is later allowed to choose
which of these to call next (step 3 of the resolver design), the worst a
bad choice can do is waste a lookup.

Same rule as invoice_tools.py: the only way the resolver touches the
database is through named, fixed functions - never raw SQL, never an
arbitrary query.

Bank descriptions are UNTRUSTED text - anyone who can pay you can type
anything into one. They are only ever tokenised and pattern-matched here;
nothing in a description is ever executed, followed, or used to pick which
tool runs.
"""

import difflib
import re
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from itertools import combinations

from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.agents.reconciliation_agent import REVIEW_BLOCKED_STATUSES
from app.core import config
from app.models.models import (
    BankTransaction, Customer, Invoice, InvoiceDirection, InvoiceItem, Payment, PaymentStatus, Vendor,
)
from app.services import balance_service

MAX_BUNDLE_SIZE = 6        # real remittances bundle a handful of invoices, not dozens
MAX_BUNDLE_POOL = 20       # C(20, 2..6) is about 60k subsets - cheap; C(60, 6) is not
MAX_BUNDLE_MATCHES = 25    # beyond this the answer is "ambiguous" either way

# Words that carry no information about WHO paid. Also stripped from party
# names before comparing, so "Acme Co." and "Acme Corporation" both reduce to "acme".
_STOP_WORDS = frozenset({
    "payment", "pmt", "pay", "paid", "ach", "wire", "transfer", "xfer", "from", "for", "the", "and",
    "inv", "invoice", "ref", "reference", "bank", "deposit", "credit", "debit", "check", "cheque",
    "online", "bill", "customer", "vendor", "co", "inc", "llc", "ltd", "corp", "company",
    "corporation", "limited",
})
_WORD = re.compile(r"[a-z0-9]+")
# An invoice number shorter than this (e.g. "1") would match almost any memo.
_MIN_INVOICE_REF_LEN = 3


# --------------------------------------------------------------------- memo
@dataclass(frozen=True)
class ParsedMemo:
    raw: str
    name_tokens: tuple[str, ...]

    def mentions_invoice(self, invoice_number: str) -> bool:
        """True if the memo cites this invoice number - tolerant of
        separators ("INV-1043", "INV1043", "inv 1043") but not of longer
        numbers ("INV-10431" is not "INV-1043")."""
        parts = re.findall(r"[A-Za-z0-9]+", invoice_number or "")
        if len("".join(parts)) < _MIN_INVOICE_REF_LEN:
            return False
        pattern = (
            r"(?<![A-Za-z0-9])" + r"[\W_]*".join(re.escape(p) for p in parts) + r"(?![A-Za-z0-9])"
        )
        return re.search(pattern, self.raw, re.IGNORECASE) is not None


def content_words(text: str) -> set:
    """Words (3+ letters or digits, no filler) that say what something IS -
    used to compare a memo with an invoice's line items. Unlike _name_words
    this keeps digits ("50kg", "2024")."""
    return {w for w in _WORD.findall((text or "").lower()) if len(w) >= 3 and w not in _STOP_WORDS}


def _name_words(text: str) -> list[str]:
    return [
        w for w in _WORD.findall((text or "").lower())
        if len(w) >= 3 and w not in _STOP_WORDS and not any(c.isdigit() for c in w)
    ]


def parse_memo(description: str) -> ParsedMemo:
    raw = description or ""
    return ParsedMemo(raw=raw, name_tokens=tuple(dict.fromkeys(_name_words(raw))))


# ----------------------------------------------------------- open invoices
@dataclass(frozen=True)
class OpenInvoice:
    id: int
    number: str
    party_id: int | None
    party_name: str | None
    total: Decimal
    remaining: Decimal
    due_date: date
    status: str
    risk_score: Decimal | None
    blocked: bool          # rejected, or flagged and awaiting an owner's review


def find_open_invoices(db: Session, org_id: int, direction: InvoiceDirection, currency: str) -> list[OpenInvoice]:
    """Invoices that still owe something, oldest due date first. REMAINING
    comes from balance_service, never the original total."""
    invoices = (
        db.query(Invoice)
        .filter(
            Invoice.organization_id == org_id,
            Invoice.direction == direction,
            Invoice.payment_status != PaymentStatus.paid,
            Invoice.currency == currency,
        )
        .order_by(Invoice.due_date.asc(), Invoice.id.asc())
        .all()
    )
    remaining = balance_service.remaining_balances(db, invoices)
    found = []
    for inv in invoices:
        if remaining[inv.id] <= 0:
            continue
        party = inv.vendor if inv.vendor_id is not None else inv.customer
        found.append(OpenInvoice(
            id=inv.id, number=inv.invoice_number,
            party_id=party.id if party is not None else None,
            party_name=party.name if party is not None else None,
            total=inv.total, remaining=remaining[inv.id], due_date=inv.due_date,
            status=inv.invoice_status.value, risk_score=inv.risk_score,
            blocked=inv.invoice_status in REVIEW_BLOCKED_STATUSES,
        ))
    return found


@dataclass(frozen=True)
class MentionedInvoice:
    id: int
    number: str
    remaining: Decimal
    party_id: int | None


def find_invoices_mentioned(db: Session, org_id: int, direction: InvoiceDirection, memo: ParsedMemo) -> list[MentionedInvoice]:
    """Every invoice (open OR already paid) whose number the memo cites.
    A memo that cites an invoice that is already fully paid is itself a
    clue - it points at a duplicate payment."""
    invoices = (
        db.query(Invoice)
        .filter(Invoice.organization_id == org_id, Invoice.direction == direction)
        .all()
    )
    hits = [inv for inv in invoices if memo.mentions_invoice(inv.invoice_number)]
    remaining = balance_service.remaining_balances(db, hits)
    out = []
    for inv in hits:
        party_id = inv.vendor_id if inv.vendor_id is not None else inv.customer_id
        left = remaining[inv.id]
        if inv.payment_status == PaymentStatus.paid:
            left = Decimal("0")
        out.append(MentionedInvoice(id=inv.id, number=inv.invoice_number, remaining=left, party_id=party_id))
    return out


def invoice_item_words(db: Session, invoice_ids: list[int]) -> dict[int, set]:
    """invoice id -> content words of its line-item descriptions (one query).
    Line items come from uploaded documents: UNTRUSTED, only ever tokenised."""
    if not invoice_ids:
        return {}
    words: dict[int, set] = {i: set() for i in invoice_ids}
    for item in db.query(InvoiceItem).filter(InvoiceItem.invoice_id.in_(invoice_ids)).all():
        words[item.invoice_id] |= content_words(item.description)
    return words


@dataclass(frozen=True)
class InvoiceDetails:
    id: int
    number: str
    party_name: str | None
    total: Decimal
    remaining: Decimal
    invoice_date: date
    due_date: date
    status: str
    blocked: bool
    items: tuple[str, ...]                          # line-item descriptions - UNTRUSTED text from an uploaded invoice
    payments: tuple[tuple[Decimal, date], ...]


def get_invoice_details(db: Session, org_id: int, direction: InvoiceDirection, invoice_number: str) -> InvoiceDetails | None:
    """One invoice's line items and payment history - the extra context a
    memo like "flour delivery for March" can be compared against."""
    wanted = (invoice_number or "").strip().lower()
    if not wanted:
        return None
    inv = next(
        (i for i in db.query(Invoice).filter(Invoice.organization_id == org_id, Invoice.direction == direction).all()
         if i.invoice_number.strip().lower() == wanted),
        None,
    )
    if inv is None:
        return None
    party = inv.vendor if inv.vendor_id is not None else inv.customer
    return InvoiceDetails(
        id=inv.id, number=inv.invoice_number, party_name=party.name if party is not None else None,
        total=inv.total, remaining=balance_service.remaining_balance(db, inv),
        invoice_date=inv.invoice_date, due_date=inv.due_date, status=inv.invoice_status.value,
        blocked=inv.invoice_status in REVIEW_BLOCKED_STATUSES,
        items=tuple(i.description for i in inv.items),
        payments=tuple((p.amount, p.paid_date) for p in inv.payments),
    )


# ------------------------------------------------------------------ parties
@dataclass(frozen=True)
class PartyMatch:
    party_id: int
    name: str
    score: float


def match_party(db: Session, org_id: int, direction: InvoiceDirection, memo: ParsedMemo, limit: int = 3) -> list[PartyMatch]:
    """Which customer (money in) or vendor (money out) does the memo
    name? Score is the larger of: the share of the party's name-words
    found in the memo, and a fuzzy string similarity (catches a typo like
    "riversd cafe"). Below 0.5 is noise and is dropped."""
    model = Vendor if direction == InvoiceDirection.incoming else Customer
    memo_text = " ".join(memo.name_tokens)
    matches = []
    for party in db.query(model).filter(model.organization_id == org_id).all():
        words = list(dict.fromkeys(_name_words(party.name)))
        if not words or not memo_text:
            continue
        overlap = len(set(words) & set(memo.name_tokens)) / len(words)
        fuzzy = difflib.SequenceMatcher(None, " ".join(words), memo_text).ratio()
        score = round(max(overlap, fuzzy), 2)
        if score >= 0.5:
            matches.append(PartyMatch(party_id=party.id, name=party.name, score=score))
    matches.sort(key=lambda m: (-m.score, m.name))
    return matches[:limit]


# -------------------------------------------------------------- combinations
@dataclass(frozen=True)
class CombinationSearch:
    matches: tuple[tuple[OpenInvoice, ...], ...]
    truncated: bool      # the pool or the match list hit a cap - the search was not exhaustive


def find_combinations(invoices: list[OpenInvoice], target: Decimal) -> CombinationSearch:
    """Every set of 2+ invoices whose remaining balances sum EXACTLY to
    the target. Returns all of them, not the first one found - how many
    there are IS the answer to "is this ambiguous". Members must each owe
    less than the target; a single invoice equal to it is an exact match,
    not a bundle."""
    pool = [i for i in invoices if i.remaining < target]
    truncated = False
    if len(pool) > MAX_BUNDLE_POOL:
        pool, truncated = pool[:MAX_BUNDLE_POOL], True
    matches: list[tuple[OpenInvoice, ...]] = []
    for size in range(2, min(len(pool), MAX_BUNDLE_SIZE) + 1):
        for combo in combinations(pool, size):
            if sum((i.remaining for i in combo), Decimal("0")) == target:
                matches.append(combo)
                if len(matches) >= MAX_BUNDLE_MATCHES:
                    return CombinationSearch(tuple(matches), True)
    return CombinationSearch(tuple(matches), truncated)


# ----------------------------------------------- duplicate / refund evidence
@dataclass(frozen=True)
class Evidence:
    kind: str
    detail: str
    ref_id: int | None = None
    party_id: int | None = None


def find_duplicate_evidence(db: Session, org_id: int, txn: BankTransaction, window_days: int = 7) -> list[Evidence]:
    """Signs this transaction repeats something already seen: another
    bank line with the identical amount nearby, or a payment of exactly
    this amount already recorded against an invoice on the same side."""
    low = txn.transaction_date - timedelta(days=window_days)
    high = txn.transaction_date + timedelta(days=window_days)
    found: list[Evidence] = []

    twins = (
        db.query(BankTransaction)
        .filter(
            BankTransaction.organization_id == org_id, BankTransaction.id != txn.id,
            BankTransaction.currency == txn.currency, BankTransaction.amount == txn.amount,
            BankTransaction.transaction_date >= low, BankTransaction.transaction_date <= high,
        )
        .all()
    )
    for other in twins:
        found.append(Evidence(
            "same_amount_transaction",
            f"Transaction #{other.id} on {other.transaction_date} has the identical amount (status: {other.status}).",
            ref_id=other.id,
        ))

    direction = InvoiceDirection.incoming if txn.amount < 0 else InvoiceDirection.outgoing
    payments = (
        db.query(Payment).join(Invoice, Payment.invoice_id == Invoice.id)
        .filter(
            Invoice.organization_id == org_id, Invoice.direction == direction, Invoice.currency == txn.currency,
            Payment.amount == abs(txn.amount),
            Payment.paid_date >= low, Payment.paid_date <= high,
            or_(Payment.bank_transaction_id.is_(None), Payment.bank_transaction_id != txn.id),
        )
        .all()
    )
    for pay in payments:
        inv = pay.invoice
        found.append(Evidence(
            "same_amount_payment",
            f"A payment of {pay.amount} on invoice {inv.invoice_number} was already recorded on {pay.paid_date}.",
            ref_id=pay.id, party_id=inv.vendor_id if inv.vendor_id is not None else inv.customer_id,
        ))
    return found


def find_refund_evidence(db: Session, org_id: int, txn: BankTransaction, lookback_days: int = 120) -> list[Evidence]:
    """Signs this is money coming BACK: incoming money equal to a payment
    we earlier made to a vendor, or outgoing money equal to a payment a
    customer earlier made to us."""
    direction = InvoiceDirection.outgoing if txn.amount < 0 else InvoiceDirection.incoming
    payments = (
        db.query(Payment).join(Invoice, Payment.invoice_id == Invoice.id)
        .filter(
            Invoice.organization_id == org_id, Invoice.direction == direction, Invoice.currency == txn.currency,
            Payment.amount == abs(txn.amount),
            Payment.paid_date <= txn.transaction_date,
            Payment.paid_date >= txn.transaction_date - timedelta(days=lookback_days),
        )
        .all()
    )
    return [
        Evidence(
            "refundable_payment",
            f"A payment of {pay.amount} on invoice {pay.invoice.invoice_number} was made on {pay.paid_date}; "
            f"this transaction moves the same amount the other way.",
            ref_id=pay.id,
            party_id=pay.invoice.vendor_id if pay.invoice.vendor_id is not None else pay.invoice.customer_id,
        )
        for pay in payments
    ]


# ------------------------------------------------------------------- policy
@dataclass(frozen=True)
class ResolverPolicy:
    max_fee_amount: Decimal
    max_fee_percent: Decimal

    def gap_is_plausible_fee(self, gap: Decimal, owed: Decimal) -> bool:
        """A shortfall small enough to read as a bank fee or early-payment
        discount - BOTH limits must hold."""
        return 0 < gap <= self.max_fee_amount and gap <= owed * self.max_fee_percent / Decimal("100")


def get_policy() -> ResolverPolicy:
    return ResolverPolicy(config.RESOLVER_MAX_FEE_AMOUNT, config.RESOLVER_MAX_FEE_PERCENT)
