"""
Test invoices with known answers, for measuring what the AI reads from an upload.

48 invoices in 8 layouts (5 text PDFs and 1 scanned image of each), generated from
the answers themselves, so a mismatch is the reader's mistake and not a typo in the
key. Deterministic: the same files every run. All names are fictional.

Used by scripts/evaluate_extraction.py; checked by tests/test_extraction_cases.py.
"""

import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal

import fitz

BUYER = ("Maple Street Bakery Supply Co.", "40 Maple Street, Springfield")

VENDORS = [
    ("Golden Grain Milling", "500 Mill Road, Fairview", "47-2210983"),
    ("Sunrise Packaging Co.", "21 Industrial Way, Eastport", "81-5540276"),
    ("Prairie Dairy Cooperative", "1200 County Road 7, Millbrook", "36-9081142"),
    ("Coastal Sugar Traders Ltd", "75 Dockside Drive, Harborton", "GB 284 7719 03"),
    ("Metro Freight Lines", "880 Depot Street, Junction City", "52-3367019"),
    ("Hartwell Oven Services", "14 Forge Lane, Brickfield", None),
    ("Bellmont Spice Importers", "9 Quay Passage, Westhaven", "DE 811 569 224"),
    ("Orchard Fruit Supply", "300 Cider Press Road, Appleby", None),
]

ITEMS = [
    ("Bread flour 25 kg", "34.00"), ("Pastry flour 25 kg", "36.50"), ("Instant yeast 500 g", "5.25"),
    ("Cane sugar 10 kg", "18.40"), ("Sea salt 5 kg", "9.75"), ("Unsalted butter 25 kg", "162.00"),
    ("Kraft bags (1000 pack)", "78.90"), ("Cake boxes, 10 inch", "0.85"), ("Parchment sheets", "46.10"),
    ("Oven repair labour", "95.00"), ("Door seal for deck oven", "212.00"), ("Chilled delivery", "65.00"),
    ("Cinnamon quills 1 kg", "23.60"), ("Vanilla paste 250 ml", "41.20"), ("Apricot glaze 5 kg", "29.90"),
    ("Almond flour 10 kg", "75.00"), ("Cocoa powder 5 kg", "55.30"), ("Pallet handling fee", "40.00"),
]

LAYOUTS = ["plain", "columns", "long_dates", "tax_discount", "foreign", "buyer_first", "cluttered", "long_list"]

CENT = Decimal("0.01")


def money(value) -> Decimal:
    return Decimal(value).quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass
class Case:
    name: str
    layout: str
    scanned: bool
    vendor_name: str
    vendor_tax_id: str | None
    invoice_number: str
    invoice_date: date
    due_date: date
    currency: str
    lines: list          # (description, quantity: int, unit_price: Decimal)
    tax: Decimal = Decimal("0")
    discount: Decimal = Decimal("0")
    vendor_address: str = ""
    # exactly how the page prints each answer (used to check the pages against the key)
    printed: dict = field(default_factory=dict)

    @property
    def subtotal(self) -> Decimal:
        return money(sum((q * p for _, q, p in self.lines), Decimal("0")))

    @property
    def total(self) -> Decimal:
        return money(self.subtotal + self.tax - self.discount)


# --------------------------------------------------------------------------- drawing

class _Page:
    def __init__(self):
        self.doc = fitz.open()
        self.page = self.doc.new_page()
        self.writer = fitz.TextWriter(self.page.rect)
        self.font, self.bold = fitz.Font("helv"), fitz.Font("hebo")
        self.y = 60

    def at(self, x, y, text, size=10, bold=False):
        self.writer.append((x, y), text, font=self.bold if bold else self.font, fontsize=size)

    def line(self, text="", size=10, bold=False, x=50, gap=16):
        if text:
            self.at(x, self.y, text, size, bold)
        self.y += gap

    def pdf(self) -> bytes:
        self.writer.write_text(self.page)
        return self.doc.tobytes()


def _date(case: Case, d: date) -> str:
    if case.layout == "long_dates":
        return f"{d:%B} {d.day}, {d.year}"
    if case.layout == "foreign":
        return f"{d.day} {d:%B} {d.year}"
    if case.layout == "buyer_first":
        return f"{d.month:02d}/{d.day:02d}/{d.year}"
    return d.isoformat()


def _amount(case: Case, value: Decimal) -> str:
    symbol = {"USD": "$", "EUR": "€", "GBP": "£"}[case.currency]
    if case.layout in ("long_dates", "foreign", "long_list"):
        return f"{symbol}{value:,.2f}"
    return f"{value:.2f}"


def render(case: Case) -> bytes:
    """The invoice as a one-page PDF with a real text layer."""
    p = _Page()
    label = {"long_dates": "Invoice No.", "foreign": "Invoice ref", "cluttered": "Inv #"}.get(case.layout, "Invoice Number")
    dated = [(label, case.invoice_number), ("Invoice Date", _date(case, case.invoice_date)), ("Due Date", _date(case, case.due_date))]
    case.printed = {"invoice_date": dated[1][1], "due_date": dated[2][1]}
    tax_label = "VAT No" if case.currency != "USD" else "Tax ID"

    if case.layout == "buyer_first":
        # the buyer is top left, the seller top right: the reader must not swap them
        p.at(50, 60, "BILL TO", 9, True)
        p.at(50, 76, BUYER[0])
        p.at(50, 90, BUYER[1])
        p.at(350, 60, case.vendor_name, 13, True)
        p.at(350, 76, case.vendor_address)
        if case.vendor_tax_id:
            p.at(350, 90, f"{tax_label}: {case.vendor_tax_id}")
        p.y = 130
        p.line("INVOICE", 14, True, gap=22)
        for name, value in dated:
            p.line(f"{name}: {value}")
    else:
        p.line(case.vendor_name, 14, True, gap=18)
        p.line(case.vendor_address)
        if case.vendor_tax_id:
            p.line(f"{tax_label}: {case.vendor_tax_id}")
        p.line()
        p.line("INVOICE", 14, True, gap=22)
        for name, value in dated:
            p.line(f"{name}: {value}")
        p.line()
        p.line("Bill To:", bold=True)
        p.line(BUYER[0])
        p.line(BUYER[1])
    if case.layout == "cluttered":
        p.line(f"Customer no: C-{1000 + len(case.lines) * 37}    Your PO: PO-{case.invoice_date.day:02d}{case.invoice_date.month:02d}-88")
        p.line(f"Delivery note: DN-55{case.invoice_date.day:02d}    Sales rep: J. Doe    Page 1 of 1")
    p.line()

    columns = case.layout in ("columns", "tax_discount", "foreign", "long_list", "buyer_first")
    if columns:
        for x, title in ((50, "Description"), (300, "Qty"), (370, "Unit Price"), (470, "Amount")):
            p.at(x, p.y, title, 10, True)
        p.y += 18
    for description, qty, price in case.lines:
        amount = _amount(case, money(qty * price))
        if columns:
            for x, value in ((50, description), (300, str(qty)), (370, _amount(case, price)), (470, amount)):
                p.at(x, p.y, value)
            p.y += 15
        else:
            p.line(f"{description}    Qty {qty}    Unit Price {_amount(case, price)}    Amount {amount}")
    p.line()

    if case.tax or case.discount:
        p.line(f"Subtotal: {_amount(case, case.subtotal)}", x=370)
        if case.discount:
            p.line(f"Discount: -{_amount(case, case.discount)}", x=370)
        if case.tax:
            p.line(f"{'VAT' if case.currency != 'USD' else 'Sales Tax'}: {_amount(case, case.tax)}", x=370)
    suffix = f" {case.currency}" if case.layout in ("foreign", "columns", "tax_discount") else ""
    p.line(f"Total Due: {_amount(case, case.total)}{suffix}", 11, True, x=370)
    case.printed["total"] = _amount(case, case.total)

    if case.layout == "cluttered":
        p.line()
        p.line("Pay by bank transfer: First Valley Bank, account 0042-7781-90, routing 051400549", 9)
        p.line(f"Quote reference REF-{case.invoice_date.year}-{case.lines[0][1]:03d} with your payment. Terms: Net 30.", 9)
        p.line("Late balances may attract 1.5% monthly interest. Questions: accounts desk, ext. 204.", 9)
    return p.pdf()


def page_image(pdf: bytes) -> bytes:
    """What a scan of the page looks like to the app: the same 150 dpi picture it makes of a
    PDF with no text layer. A clean scan - kinder than a phone photo."""
    with fitz.open(stream=pdf, filetype="pdf") as doc:
        return doc[0].get_pixmap(dpi=150).tobytes("png")


# --------------------------------------------------------------------------- the set

def _make(layout: str, index: int, scanned: bool) -> Case:
    rng = random.Random(f"{layout}-{index}-{int(scanned)}")
    vendor_name, address, tax_id = VENDORS[rng.randrange(len(VENDORS))]
    count = rng.randint(8, 11) if layout == "long_list" else rng.randint(1, 4)
    lines = [(d, rng.randint(1, 24), money(p)) for d, p in rng.sample(ITEMS, count)]
    raised = date(2026, 1, 5) + timedelta(days=rng.randrange(320))
    currency = rng.choice(["EUR", "GBP"]) if layout == "foreign" else "USD"
    number = rng.choice(["INV-{:05d}", "{:06d}", "A-{:04d}/26", "SI{:05d}"]).format(rng.randrange(100, 9999))
    case = Case(
        name=f"{layout}-{'scan' if scanned else index}", layout=layout, scanned=scanned,
        vendor_name=vendor_name, vendor_address=address, vendor_tax_id=tax_id, invoice_number=number,
        invoice_date=raised, due_date=raised + timedelta(days=rng.choice([7, 14, 30, 45])),
        currency=currency, lines=lines,
    )
    if layout == "tax_discount" or (layout in ("foreign", "long_list", "buyer_first") and index % 2):
        case.tax = money(case.subtotal * Decimal(rng.choice(["0.05", "0.08", "0.20"])))
    if layout == "tax_discount" and index % 2 == 0:
        case.discount = money(case.subtotal * Decimal("0.10"))
    render(case)             # fills in case.printed
    return case


def all_cases() -> list[Case]:
    return ([_make(layout, i, False) for layout in LAYOUTS for i in range(1, 6)]
            + [_make(layout, 1, True) for layout in LAYOUTS])
