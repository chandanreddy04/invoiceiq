"""
A throwaway demo database with one ready-made case for each recent feature, so
you can click through them. It never touches your real data: it (re)creates
data/walkthrough.db only.

    ./.venv/Scripts/python.exe scripts/seed_walkthrough.py

Then run the app on it (PowerShell):

    $env:DATABASE_URL = "sqlite:///./data/walkthrough.db"; ./.venv/Scripts/python.exe -m uvicorn app.main:app --port 8000

Sign in with the demo logins from the README. When you close that terminal the
setting is gone and the app uses your normal database again.
"""

import os
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = ROOT / "data" / "walkthrough.db"
PAY_TOKEN = "walkthrough-pay"


def seed(db) -> None:
    from app.models.models import InvoiceStatus
    from app.services import document_service, payment_service
    from scripts import seed_demo_data
    from scripts.resolver_scenarios import Ledger

    org = seed_demo_data.seed_org_and_parties(db)
    seed_demo_data.seed_users(db, org)
    L = Ledger(db, org=org)

    # Reconciliation: balance-based matching, and a held invoice that must not auto-match
    instal = L.customer("Instalment Inn")
    L.invoice("INV-LAST", instal, "777.00", paid=(("700.00", date(2026, 5, 20)),))
    L.bank("77.00", "INSTALMENT INN final")
    held = L.customer("Held House")
    L.invoice("INV-HELD", held, "888.00", status=InvoiceStatus.pending_review)
    L.bank("888.00", "HELD HOUSE")

    # Resolver: a bundle, line items deciding between two equal invoices
    acme = L.customer("Acme Corporation")
    L.invoice("INV-4001", acme, "100.00"); L.invoice("INV-4002", acme, "250.00"); L.invoice("INV-4003", acme, "75.00")
    L.bank("350.00", "ACME CORPORATION INV-4001 INV-4002")
    gulf = L.customer("Gulf Grill")
    L.invoice("INV-CAKE", gulf, "320.00", items=("Wedding cake order",))
    L.invoice("INV-FLOUR", gulf, "320.00", items=("Flour and sugar supply",))
    L.bank("320.00", "GULF GRILL wedding cake")

    # The older agent's suggestion the Resolver does not support (kept apart by using EUR)
    cedar = L.customer("Cedar Cafe")
    for number, total, party in (("EUR-1", "300.00", cedar), ("EUR-2", "300.00", cedar), ("EUR-BIG", "1000.00", L.customer("Harbor Hotel"))):
        inv = L.invoice(number, party, total)
        inv.currency = "EUR"
    db.commit()
    txn = L.bank("300.00", "WIRE 9921")
    txn.currency = "EUR"
    db.commit()

    # Short payment (write-off), overpayment (on account), deposit with no invoice yet
    L.invoice("INV-SHORT", L.customer("Birch Bistro"), "1000.00")
    L.bank("985.00", "BIRCH BISTRO INV-SHORT")
    echo = L.customer("Echo Eats")
    L.invoice("INV-OVER", echo, "400.00")
    L.bank("450.00", "ECHO EATS INV-OVER")
    L.invoice("INV-NEXT", echo, "80.00")
    L.customer("Foxtrot Foods")
    L.bank("640.00", "FOXTROT FOODS deposit")

    # Balances on the pay page, PDF, collections and reminders: 500 billed, 300 paid, 50 credited
    delta = L.customer("Delta Diner")
    part = L.invoice("INV-PART", delta, "500.00", paid=(("300.00", date(2026, 5, 20)),), credited="50.00", items=("Monthly order",))
    part.public_token = PAY_TOKEN
    db.commit()

    # Card payments: one disputed, one partly refunded (synthetic Stripe events)
    card = L.customer("Card Client")
    for number, total, intent, sid in (("INV-DISPUTE", "500.00", "pi_dispute", "cs_dispute"), ("INV-REFUND", "120.00", "pi_refund", "cs_refund")):
        inv = L.invoice(number, card, total)
        payment_service.record_checkout_payment(db, {
            "id": sid, "payment_status": "paid", "amount_total": int(float(total) * 100), "currency": "usd",
            "payment_intent": intent, "metadata": {"invoice_id": str(inv.id)},
        })
    payment_service.record_dispute_opened(db, {
        "id": "dp_demo", "payment_intent": "pi_dispute", "amount": 50000, "currency": "usd", "status": "needs_response",
        "reason": "product_not_received", "evidence_details": {"due_by": 1_830_000_000},
    })
    payment_service.record_refund(db, {"id": "ch_demo", "payment_intent": "pi_refund", "amount_refunded": 2000, "currency": "usd"})

    # An original document kept in the database
    import fitz
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "Golden Grain Milling - original vendor invoice")
    name = document_service.save_document(db, org.id, doc.tobytes(), ".pdf")
    from app.models.models import Vendor
    mill = db.query(Vendor).filter(Vendor.name == "Golden Grain Milling").one()
    bill = L.invoice("GGM-DOC", mill, "210.00", items=("Flour",))
    bill.source_pdf_filename = name
    db.commit()


def main() -> int:
    os.environ["DATABASE_URL"] = f"sqlite:///{DEFAULT_DB.as_posix()}"
    os.environ.pop("STRIPE_SECRET_KEY", None)
    sys.path.insert(0, str(ROOT))
    if DEFAULT_DB.exists():
        DEFAULT_DB.unlink()
    from app.database.session import SessionLocal, init_db
    init_db()
    db = SessionLocal()
    try:
        seed(db)
    finally:
        db.close()
    print(f"\nDemo database ready: {DEFAULT_DB}")
    print(f"Public pay page once the app runs: http://localhost:8000/pay/{PAY_TOKEN}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
