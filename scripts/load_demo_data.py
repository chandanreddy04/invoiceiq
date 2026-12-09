"""
Puts realistic SAMPLE data into an InvoiceIQ database - including a live one - so
every page has something to look at. All names are fictional and every record is
labelled, so it can be taken out again.

    .\\.venv\\Scripts\\python.exe scripts\\load_demo_data.py --from-clipboard
    .\\.venv\\Scripts\\python.exe scripts\\load_demo_data.py --from-clipboard --remove

Copy the database address first (for Render: your database's "External Database
URL"). It is read from the clipboard and never shown. Before changing anything the
script saves a verified backup to your home folder, then asks you to confirm.

How demo records are told apart (this is what --remove deletes):
  invoices            number starts with DEMO-, or belongs to a demo customer/vendor
  customers, vendors  email ends with @demo.example
  bank lines          description ends with [demo]
  recurring, credits  name or note ends with [demo]
Anything you attach to a demo invoice or demo customer afterwards goes with it.
Sample money is never left on a real invoice: a payment made from a demo bank line
or demo credit is taken back, and a real bank line matched to a demo invoice goes
back to unmatched.
The audit log is never deleted.

No AI is called: dates are set relative to today, risk scores come from the app's
own rules, and the reminder emails are written here, not by the AI.
"""

import argparse
import getpass
import os
import sys
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import create_engine, func, or_
from sqlalchemy.orm import Session, sessionmaker

from app.agents import fraud_risk_agent, orchestrator
from app.models.models import (
    AgentLog, ApprovalRequest, BankTransaction, Communication, CreditApplication, CreditNote, Customer, FraudFlag,
    Invoice, InvoiceDirection, InvoiceItem, OnAccountCredit, Organization, Payment, PaymentStatus,
    RecurringFrequency, RecurringInvoice, RecurringInvoiceItem, ResolverCase, StoredDocument, StripeDispute,
    StripePayment, SuggestedAllocation, Vendor,
)
from app.schemas.invoice import InvoiceCreate, InvoiceItemCreate
from app.schemas.recurring_invoice import RecurringInvoiceCreate
from app.services import (
    audit_service, backup_service, balance_service, bank_import_service, credit_note_service, document_service, invoice_service,
    on_account_service, recurring_invoice_service,
)
from app.services.llm_client import LLMUnavailableError
from app.utils.time import utcnow_naive
from scripts import backup_database

ORG_ID = 1
WHO = "demo data loader"
PARTY_DOMAIN = "@demo.example"
INVOICE_PREFIX = "DEMO-"
TAG = " [demo]"

TODAY = date.today()


def day(offset: int) -> date:
    """offset days from today (negative = in the past)."""
    return TODAY + timedelta(days=offset)


# --------------------------------------------------------------------------- the sample ledger

# name: (email, address, days since "added"). Starter parties are reused as they are.
CUSTOMERS = {
    "Riverside Cafe": None,
    "The Corner Bistro": None,
    "Harbor View Hotel": ("accounts@harborview", "4 Quay Road", 420),
    "Cedar Street Cafe": ("office@cedarstreet", "311 Cedar Street", 380),
    "Lakeside Bakery": ("pay@lakeside", "9 Shore Lane", 505),
    "Birchwood Bistro": ("finance@birchwood", "27 Birch Avenue", 290),
    "Northgate Catering": ("ap@northgate", "150 North Gate", 340),
    "Foxglove Events": ("hello@foxglove", "62 Meadow Court", 120),
}
VENDORS = {
    "Golden Grain Milling": None,
    "Sunrise Packaging Co.": None,
    "Prairie Dairy Cooperative": ("billing@prairiedairy", "1200 County Road 7", 610),
    "Coastal Sugar Traders": ("invoices@coastalsugar", "75 Dockside Drive", 450),
    "Metro Freight Lines": ("ar@metrofreight", "880 Depot Street", 390),
    "Apex Equipment Brokers": ("sales@apexequip", "PO Box 4418", 0),          # added today: looks risky on purpose
}

FLOUR, PACK, KIT, SHIP, SERVICE = (
    "Raw Ingredients", "Packaging & Supplies", "Equipment & Repairs", "Shipping & Freight", "Professional Services",
)

# (number, party, days ago raised, due offset from today, [(description, qty, price, category)], currency)
OUTGOING = [
    ("DEMO-5921", "The Corner Bistro", 92, -62, [("Bread flour 25 kg", 15, "34.00", FLOUR), ("Instant yeast 500 g", 21, "5.00", FLOUR)], "USD"),
    ("DEMO-3807", "Lakeside Bakery", 78, -48, [("Pastry flour 25 kg", 24, "36.50", FLOUR), ("Cake boxes (100)", 8, "45.50", PACK)], "USD"),
    ("DEMO-4290", "The Corner Bistro", 82, -52, [("Rye flour 25 kg", 20, "39.00", FLOUR), ("Sea salt 10 kg", 17, "35.00", FLOUR)], "USD"),
    ("DEMO-7314", "Riverside Cafe", 46, -16, [("Bread flour 25 kg", 18, "34.00", FLOUR), ("Parchment sheets (500)", 5, "46.10", PACK)], "USD"),
    ("DEMO-2086", "Harbor View Hotel", 41, -11, [("Croissant dough, case", 24, "68.00", FLOUR), ("Butter 5 kg", 8, "42.00", FLOUR)], "USD"),
    ("DEMO-6452", "Cedar Street Cafe", 50, -20, [("Espresso cake mix, case", 20, "62.00", FLOUR), ("Takeaway cartons (250)", 14, "65.00", PACK)], "USD"),
    ("DEMO-9036", "Harbor View Hotel", 39, -9, [("Banquet dessert supplies", 1, "2850.00", FLOUR), ("Chilled delivery", 3, "190.00", SHIP)], "USD"),
    ("DEMO-5108", "Lakeside Bakery", 37, -7, [("Whole wheat flour 25 kg", 8, "37.50", FLOUR)], "USD"),
    ("DEMO-7625", "Lakeside Bakery", 34, -4, [("Almond flour 10 kg", 7, "75.00", FLOUR)], "USD"),
    ("DEMO-6893", "Birchwood Bistro", 36, -6, [("Monthly baking supplies", 1, "1000.00", FLOUR)], "USD"),
    ("DEMO-3562", "Northgate Catering", 33, -3, [("Sandwich boxes (200)", 5, "80.00", PACK)], "USD"),
    ("DEMO-8341", "Cedar Street Cafe", 32, -2, [("Muffin liners and trays", 1, "275.00", PACK)], "USD"),
    ("DEMO-1967", "Cedar Street Cafe", 31, -1, [("Cocoa powder 5 kg", 5, "55.00", FLOUR)], "USD"),
    ("DEMO-8173", "Northgate Catering", 18, 12, [("Event catering supplies", 1, "860.00", PACK), ("Delivery", 1, "120.00", SHIP)], "USD"),
    ("DEMO-2754", "Riverside Cafe", 9, 21, [("Oat flour 10 kg", 10, "46.00", FLOUR)], "USD"),
    ("DEMO-4478", "Lakeside Bakery", 15, 15, [("Imported chocolate couverture", 12, "60.00", FLOUR)], "EUR"),
]
INCOMING = [
    ("DEMO-GG-2210", "Golden Grain Milling", 88, -58, [("Wheat flour, pallet", 2, "1080.00", FLOUR)], "USD"),
    ("DEMO-GG-4471", "Golden Grain Milling", 44, -14, [("Wheat flour, pallet", 2, "1155.00", FLOUR)], "USD"),
    ("DEMO-GG-5830", "Golden Grain Milling", 24, 6, [("Rye and wheat flour", 1, "1875.00", FLOUR)], "USD"),
    ("DEMO-SP-208", "Sunrise Packaging Co.", 35, -5, [("Kraft bags (1000)", 4, "160.00", PACK)], "USD"),
    ("DEMO-PD-9917", "Prairie Dairy Cooperative", 16, 14, [("Butter, bulk 25 kg", 7, "160.00", FLOUR)], "USD"),
    ("DEMO-CS-3305", "Coastal Sugar Traders", 28, 2, [("Cane sugar 25 kg", 20, "44.50", FLOUR)], "USD"),
    ("DEMO-MF-762", "Metro Freight Lines", 27, 3, [("Regional delivery runs", 5, "67.00", SHIP)], "USD"),
    ("DEMO-AX-001", "Apex Equipment Brokers", 1, 7, [("Commercial deck oven, deposit", 1, "12400.00", KIT)], "USD"),
]

# (invoice number, amount, days ago) - payments recorded by hand
PAYMENTS = [
    ("DEMO-5921", "615.00", 60), ("DEMO-3807", "1240.00", 45), ("DEMO-GG-2210", "2160.00", 55),
    ("DEMO-6452", "1000.00", 12), ("DEMO-CS-3305", "400.00", 8),
]

# (days ago, bank description, signed amount). One of each kind of reconciliation result.
BANK = [
    (14, "RIVERSIDE CAFE DEMO-7314", "842.50"),                       # matches by itself
    (9, "HARBOR VIEW HOTEL DEMO-2086", "1968.00"),                    # matches by itself
    (12, "GOLDEN GRAIN MILLING DEMO-GG-4471", "-2310.00"),            # money out, matches by itself
    (3, "LAKESIDE BAKERY DEMO-5108 DEMO-7625", "825.00"),             # one payment, two invoices
    (3, "BIRCHWOOD BISTRO DEMO-6893", "985.00"),                      # 15.00 short
    (2, "NORTHGATE CATERING DEMO-3562", "450.00"),                    # 50.00 over
    (1, "WIRE TRANSFER 55821", "275.00"),                             # two invoices fit: a person decides
    (2, "FOXGLOVE EVENTS DEPOSIT", "640.00"),                         # payer with no invoice yet
    (4, "POS SETTLEMENT 4471", "93.15"),                              # nothing explains it
]

REMINDERS = [   # (invoice number, already sent?, subject, body)
    ("DEMO-4290", True, "Overdue: invoice DEMO-4290",
     "Hello,\n\nInvoice DEMO-4290 for 1375.00 USD is now well past its due date. Could you arrange payment this week, "
     "or let us know if there is a problem with it?\n\nThank you,\nMaple Street Bakery Supply Co."),
    ("DEMO-9036", False, "Reminder: invoice DEMO-9036",
     "Hello,\n\nA quick reminder that invoice DEMO-9036 for 3420.00 USD is past due. Please let us know when we can "
     "expect payment.\n\nThank you,\nMaple Street Bakery Supply Co."),
    ("DEMO-6452", False, "Balance remaining on invoice DEMO-6452",
     "Hello,\n\nThank you for your part payment. 1150.00 USD is still owed on invoice DEMO-6452. Please send the "
     "balance when you can.\n\nMaple Street Bakery Supply Co."),
]


# --------------------------------------------------------------------------- load

def demo_invoice_count(db: Session) -> int:
    return db.query(Invoice).filter(Invoice.invoice_number.like(INVOICE_PREFIX + "%")).count()


def _no_ai(*args, **kwargs):
    raise LLMUnavailableError("sample data is loaded without AI")


def _risk_check_only(db: Session, invoice: Invoice) -> str:
    """The invoice pipeline without its AI classification step (categories are given above)."""
    orchestrator._log_step(
        db, "demo", invoice.id, "fraud_risk_agent",
        lambda: fraud_risk_agent.run_fraud_check(db, invoice) and "checked",
        input_summary=f"invoice #{invoice.invoice_number}, total={invoice.total}",
    )
    return "demo"


def _parties(db: Session, model, wanted: dict) -> dict:
    found = {}
    for name, details in wanted.items():
        party = db.query(model).filter(model.organization_id == ORG_ID, model.name == name).first()
        if party is None:
            local, address, age = details or (name.lower().replace(" ", "").replace(".", ""), "1 Sample Street", 400)
            party = model(
                organization_id=ORG_ID, name=name, email=local.replace("@", ".") + PARTY_DOMAIN, address=address,
                created_at=utcnow_naive() - timedelta(days=age),
            )
            db.add(party)
            db.commit()
        found[name] = party
    return found


def _original_document(db: Session) -> str:
    import fitz
    doc = fitz.open()
    page = doc.new_page()
    lines = ["GOLDEN GRAIN MILLING  (sample document)", "500 Mill Rd", "", "Invoice DEMO-GG-5830",
             f"Date {day(-24)}    Due {day(6)}", "Bill to: Maple Street Bakery Supply Co.", "",
             "Rye and wheat flour      1 x 1875.00", "", "Total due: USD 1875.00"]
    for i, line in enumerate(lines):
        page.insert_text((72, 80 + 20 * i), line, fontsize=12)
    return document_service.save_document(db, ORG_ID, doc.tobytes(), ".pdf")


def _safe_bank_lines(db: Session) -> list[tuple]:
    """BANK without any line whose amount is exactly what a REAL open invoice
    still owes: the app would match the two by itself and mark it paid."""
    real = db.query(Invoice).filter(
        Invoice.organization_id == ORG_ID, Invoice.payment_status != PaymentStatus.paid,
        Invoice.invoice_number.notlike(INVOICE_PREFIX + "%"),
    ).all()
    owed = balance_service.remaining_balances(db, real)
    taken = {(inv.direction, owed[inv.id]) for inv in real}
    safe = []
    for line in BANK:
        amount = Decimal(line[2])
        side = InvoiceDirection.incoming if amount < 0 else InvoiceDirection.outgoing
        if (side, abs(amount)) in taken:
            print(f"Left out the sample bank line for {line[2]}: a real invoice owes exactly that.")
        else:
            safe.append(line)
    return safe


def load(db: Session) -> None:
    if db.get(Organization, ORG_ID) is None:
        raise SystemExit("This database has no organization yet - start the app against it once first.")
    if demo_invoice_count(db):
        raise SystemExit("Demo data is already there. Run with --remove first if you want a fresh copy.")

    document = None
    original_pipeline, original_explain = orchestrator.run_invoice_pipeline, fraud_risk_agent.explain_risk_with_llm
    orchestrator.run_invoice_pipeline, fraud_risk_agent.explain_risk_with_llm = _risk_check_only, _no_ai
    try:
        customers = _parties(db, Customer, CUSTOMERS)
        vendors = _parties(db, Vendor, VENDORS)
        document = _original_document(db)

        invoices: dict[str, Invoice] = {}
        rows = [(InvoiceDirection.outgoing, r) for r in OUTGOING] + [(InvoiceDirection.incoming, r) for r in INCOMING]
        for direction, (number, party, raised, due, items, currency) in sorted(rows, key=lambda r: -r[1][2]):
            outgoing = direction == InvoiceDirection.outgoing
            invoice = invoice_service.create_invoice(db, ORG_ID, InvoiceCreate(
                direction=direction, invoice_number=number,
                customer_id=customers[party].id if outgoing else None,
                vendor_id=None if outgoing else vendors[party].id,
                invoice_date=day(-raised), due_date=day(due), currency=currency,
                items=[InvoiceItemCreate(description=d, quantity=Decimal(q), unit_price=Decimal(p)) for d, q, p, _ in items],
                source_pdf_filename=document if number == "DEMO-GG-5830" else None,
            ))
            for item, (_, _, _, category) in zip(invoice.items, items):
                item.category = category
            db.commit()
            invoices[number] = invoice
            audit_service.record(db, "invoice", invoice.id, "create", WHO, {"invoice_number": number})
            print(".", end="", flush=True)

        for number, amount, ago in PAYMENTS:
            invoice = invoices[number]
            db.add(Payment(invoice_id=invoice.id, amount=Decimal(amount), paid_date=day(-ago), method="bank_transfer", status="completed"))
            invoice.payment_status = PaymentStatus.paid if Decimal(amount) >= invoice.total else PaymentStatus.partially_paid
        db.commit()

        credit_note_service.create_credit_note(db, ORG_ID, invoices["DEMO-8173"], "Two damaged cartons returned", Decimal("80.00"), WHO)

        credit = on_account_service.create_credit(
            db, ORG_ID, customer_id=customers["Riverside Cafe"].id, amount=Decimal("150.00"), currency="USD",
            created_by=WHO, note="Overpayment held for next order" + TAG,
        )
        on_account_service.apply_credit(db, credit, invoices["DEMO-2754"], Decimal("100.00"), WHO)

        for name, party, frequency, first, items in (
            ("Weekly flour order - Riverside Cafe", "Riverside Cafe", RecurringFrequency.weekly, 5, [("Bread flour 25 kg", 6, "34.00")]),
            ("Monthly packaging - Harbor View Hotel", "Harbor View Hotel", RecurringFrequency.monthly, 18, [("Pastry boxes (250)", 4, "72.00")]),
        ):
            recurring_invoice_service.create_recurring_invoice(db, ORG_ID, RecurringInvoiceCreate(
                customer_id=customers[party].id, name=name + TAG, frequency=frequency, next_run_date=day(first),
                items=[InvoiceItemCreate(description=d, quantity=Decimal(q), unit_price=Decimal(p)) for d, q, p in items],
            ))

        for number, sent, subject, body in REMINDERS:
            invoice = invoices[number]
            comm = Communication(
                invoice_id=invoice.id, recipient=invoice.customer.email, subject=subject, body=body,
                status="sent" if sent else "draft", sent_at=utcnow_naive() - timedelta(days=6) if sent else None,
            )
            db.add(comm)
            db.flush()
            db.add(ApprovalRequest(
                type="send_communication", related_id=comm.id, requested_by_agent="communication_agent",
                reason=f'Sample reminder for {invoice.customer.name}: "{subject}"',
                status="approved" if sent else "pending",
                decided_at=utcnow_naive() - timedelta(days=6) if sent else None,
            ))
        db.commit()

        bank = _safe_bank_lines(db)
        csv = "date,description,amount\n" + "".join(f"{day(-ago)},{text}{TAG},{amount}\n" for ago, text, amount in bank)
        bank_import_service.import_bank_csv(db, ORG_ID, csv)
        orchestrator.run_reconciliation_scan(db, ORG_ID)
        orchestrator.run_cash_application_scan(db, ORG_ID)
        orchestrator.run_resolver_scan(db, ORG_ID)
        audit_service.record(db, "demo_data", 0, "load", WHO, {"invoices": len(invoices), "bank_lines": len(bank)})
        print()
    except BaseException:
        # remove() finds the document through its invoice, which may not exist yet
        db.rollback()
        _delete(db, StoredDocument, StoredDocument.filename == document)
        db.query(Invoice).filter(Invoice.source_pdf_filename == document, Invoice.source_pdf_filename.isnot(None)).update(
            {Invoice.source_pdf_filename: None}, synchronize_session=False)
        db.commit()
        raise
    finally:
        orchestrator.run_invoice_pipeline, fraud_risk_agent.explain_risk_with_llm = original_pipeline, original_explain


# --------------------------------------------------------------------------- remove

def _delete(db: Session, model, *conditions) -> int:
    return db.query(model).filter(or_(*conditions)).delete(synchronize_session=False)


def remove(db: Session) -> dict[str, int]:
    """Deletes the demo records in one transaction, children before parents."""
    db.rollback()
    customer_ids = [i for (i,) in db.query(Customer.id).filter(func.lower(Customer.email).like("%" + PARTY_DOMAIN))]
    vendor_ids = [i for (i,) in db.query(Vendor.id).filter(func.lower(Vendor.email).like("%" + PARTY_DOMAIN))]
    invoices = db.query(Invoice).filter(or_(
        Invoice.invoice_number.like(INVOICE_PREFIX + "%"),
        Invoice.customer_id.in_(customer_ids), Invoice.vendor_id.in_(vendor_ids),
    )).all()
    invoice_ids = [i.id for i in invoices]
    documents = [i.source_pdf_filename for i in invoices if i.source_pdf_filename]
    txn_ids = [i for (i,) in db.query(BankTransaction.id).filter(BankTransaction.description.like("%" + TAG))]
    credit_ids = [i for (i,) in db.query(OnAccountCredit.id).filter(or_(
        OnAccountCredit.note.like("%" + TAG), OnAccountCredit.customer_id.in_(customer_ids),
        OnAccountCredit.vendor_id.in_(vendor_ids), OnAccountCredit.source_bank_transaction_id.in_(txn_ids),
    ))]
    comm_ids = [i for (i,) in db.query(Communication.id).filter(Communication.invoice_id.in_(invoice_ids))]
    recurring_ids = [i for (i,) in db.query(RecurringInvoice.id).filter(or_(
        RecurringInvoice.name.like("%" + TAG), RecurringInvoice.customer_id.in_(customer_ids),
    ))]

    # sample money must not stay on a real invoice
    sample_payments = or_(
        Payment.bank_transaction_id.in_(txn_ids),
        Payment.id.in_([i for (i,) in db.query(CreditApplication.payment_id).filter(CreditApplication.credit_id.in_(credit_ids))]),
    )
    sample_payment_ids = [i for (i,) in db.query(Payment.id).filter(sample_payments)]
    real_invoice_ids = [i for (i,) in db.query(Payment.invoice_id).filter(
        Payment.id.in_(sample_payment_ids), Payment.invoice_id.notin_(invoice_ids)).distinct()]
    real_txn_ids = {i for (i,) in db.query(BankTransaction.id).filter(
        BankTransaction.matched_invoice_id.in_(invoice_ids), BankTransaction.id.notin_(txn_ids))}
    real_txn_ids |= {i for (i,) in db.query(Payment.bank_transaction_id).filter(
        Payment.invoice_id.in_(invoice_ids), Payment.bank_transaction_id.isnot(None),
        Payment.bank_transaction_id.notin_(txn_ids))}

    # anything real that merely points at a demo record is unhooked, not deleted
    for column in (BankTransaction.matched_invoice_id, BankTransaction.suggested_invoice_id):
        db.query(BankTransaction).filter(column.in_(invoice_ids)).update({column: None}, synchronize_session=False)

    counts = {}
    _delete(db, CreditApplication, CreditApplication.credit_id.in_(credit_ids), CreditApplication.invoice_id.in_(invoice_ids))
    counts["credits on account"] = _delete(db, OnAccountCredit, OnAccountCredit.id.in_(credit_ids))
    _delete(db, ResolverCase, ResolverCase.bank_transaction_id.in_(txn_ids))
    _delete(db, SuggestedAllocation, SuggestedAllocation.bank_transaction_id.in_(txn_ids), SuggestedAllocation.invoice_id.in_(invoice_ids))
    _delete(db, StripeDispute, StripeDispute.invoice_id.in_(invoice_ids))
    _delete(db, StripePayment, StripePayment.invoice_id.in_(invoice_ids))
    _delete(db, ApprovalRequest,
            (ApprovalRequest.type == "high_risk_invoice") & ApprovalRequest.related_id.in_(invoice_ids),
            (ApprovalRequest.type == "send_communication") & ApprovalRequest.related_id.in_(comm_ids))
    counts["reminders"] = _delete(db, Communication, Communication.id.in_(comm_ids))
    _delete(db, FraudFlag, FraudFlag.invoice_id.in_(invoice_ids))
    _delete(db, AgentLog, AgentLog.invoice_id.in_(invoice_ids))
    _delete(db, CreditNote, CreditNote.invoice_id.in_(invoice_ids))
    counts["payments"] = _delete(db, Payment, Payment.invoice_id.in_(invoice_ids), Payment.id.in_(sample_payment_ids))
    counts["bank lines"] = _delete(db, BankTransaction, BankTransaction.id.in_(txn_ids))
    _delete(db, RecurringInvoiceItem, RecurringInvoiceItem.recurring_invoice_id.in_(recurring_ids))
    counts["recurring"] = _delete(db, RecurringInvoice, RecurringInvoice.id.in_(recurring_ids))
    _delete(db, InvoiceItem, InvoiceItem.invoice_id.in_(invoice_ids))
    counts["invoices"] = _delete(db, Invoice, Invoice.id.in_(invoice_ids))
    _delete(db, StoredDocument, StoredDocument.filename.in_(documents))
    counts["customers"] = _delete(db, Customer, Customer.id.in_(customer_ids))
    counts["vendors"] = _delete(db, Vendor, Vendor.id.in_(vendor_ids))
    counts["real invoices put right"] = _put_right(db, real_invoice_ids, real_txn_ids)
    db.commit()
    return counts


def _put_right(db: Session, invoice_ids: list[int], txn_ids: set[int]) -> int:
    """Real records that sample ones had settled: status from the real payments that are left."""
    db.expire_all()
    for invoice in db.query(Invoice).filter(Invoice.id.in_(invoice_ids)):
        if balance_service.remaining_balance(db, invoice) <= 0:
            continue
        paid = balance_service.amount_paid(db, invoice.id) > 0
        invoice.payment_status = PaymentStatus.partially_paid if paid else PaymentStatus.unpaid
    for txn in db.query(BankTransaction).filter(BankTransaction.id.in_(txn_ids)):
        if not txn.payments:             # a split that also paid real invoices stays matched
            txn.status, txn.match_confidence = "unmatched", None
    return len(invoice_ids)


# --------------------------------------------------------------------------- command line

def save_backup(db: Session, folder: Path) -> Path:
    archive = backup_service.create_backup(db)
    path = folder / f"invoiceiq-backup-{utcnow_naive().strftime('%Y-%m-%d-%H%M%S')}.zip"
    path.write_bytes(archive.read())
    archive.close()
    backup_database.verify(path)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--database-url", default=os.getenv("DEMO_DATABASE_URL"), help="skip the prompt (not for passwords)")
    parser.add_argument("--from-clipboard", action="store_true", help="read the address you just copied")
    parser.add_argument("--remove", action="store_true", help="take the demo data out again")
    parser.add_argument("--backup-folder", type=Path, default=Path.home())
    parser.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    args = parser.parse_args()

    if args.from_clipboard:
        url = backup_database.read_clipboard()
    else:
        url = args.database_url or getpass.getpass("Database address (hidden as you paste it), then Enter: ")
    url = backup_database.clean(url)
    if problem := backup_database.address_problem(url):
        print(problem)
        return 1

    where = url.rsplit("@", 1)[-1].split("?")[0] if "@" in url else url      # never the user or password
    try:
        engine = create_engine(url.replace("postgres://", "postgresql://", 1))
        db = sessionmaker(bind=engine)()
        existing = db.query(Invoice).count()
    except Exception as e:
        print(f"Could not open that database ({type(e).__name__}). Check the address; a hosted database may need")
        print("?sslmode=require added to the end of it.")
        return 1

    action = "REMOVE the demo data from" if args.remove else "ADD demo data to"
    print(f"About to {action}: {where}\nIt currently holds {existing} invoice(s), {demo_invoice_count(db)} of them demo.")
    if not args.yes and input("Type yes to continue: ").strip().lower() != "yes":
        print("Nothing was changed.")
        return 1

    try:
        path = save_backup(db, args.backup_folder)
    except Exception as e:
        print(f"Could not make a backup first ({type(e).__name__}), so nothing was changed.")
        return 1
    print(f"Backup of the database as it was: {path}")

    if args.remove:
        counts = remove(db)
        audit_service.record(db, "demo_data", 0, "remove", WHO, counts)
        print("Removed: " + ", ".join(f"{n} {what}" for what, n in counts.items()))
        return 0

    try:
        load(db)
    except Exception as e:
        print(f"\nLoading failed ({type(e).__name__}). Taking the partial demo data out again...")
        remove(db)
        print("Removed. Your database is as it was; please send me the error name above.")
        return 1
    print(f"Done: {db.query(Invoice).count()} invoices, {db.query(Payment).count()} payments, "
          f"{db.query(BankTransaction).count()} bank lines, {db.query(Communication).count()} reminders.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
