"""
Measures what the AI actually reads from an uploaded invoice, using the same
functions the app uses on an upload, against the test set in extraction_cases.py.

    .\\.venv\\Scripts\\python.exe scripts\\evaluate_extraction.py              # everything (slow: local AI)
    .\\.venv\\Scripts\\python.exe scripts\\evaluate_extraction.py --kind text
    .\\.venv\\Scripts\\python.exe scripts\\evaluate_extraction.py --report     # re-print saved results
    .\\.venv\\Scripts\\python.exe scripts\\evaluate_extraction.py --live-models # the live site's hosted models

--live-models reads your Groq API key from the clipboard (copy it first; it is never shown or saved)
and runs the same invoices through the hosted models the deployed app uses. It spends the same
free allowance as the live site. Without it, the local Ollama models are measured.

Results are saved after every invoice to logs/extraction_eval_<model>.json, so an
interrupted run resumes where it stopped (use --fresh to start over).

The number that matters most is "money right": whether the lines, tax and discount
read from the page add up to what the invoice actually charges.
"""

import argparse
import json
import os
import re
import sys
import time
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _key_from_clipboard() -> str:
    import tkinter
    root = tkinter.Tk()
    root.withdraw()
    try:
        return root.clipboard_get().strip().strip("\"'")
    except tkinter.TclError:
        return ""
    finally:
        root.destroy()


# Must happen before the app is imported: it reads the key once, at import time.
if __name__ == "__main__" and "--live-models" in sys.argv and "--report" not in sys.argv:
    _key = _key_from_clipboard()
    if not _key.startswith("gsk_") or any(c.isspace() for c in _key):
        print("The clipboard does not hold a Groq API key (it starts with gsk_). Nothing was run.\n"
              "Copy the key, then run the command with the Run button - copying the command replaces the key.")
        raise SystemExit(1)
    os.environ["GROQ_API_KEY"] = _key
elif __name__ == "__main__" and "--live-models" in sys.argv:
    os.environ["GROQ_API_KEY"] = "report-only"      # just to pick the hosted model's results file

import httpx

from app.services import extraction_service, llm_extraction_service, total_check_service
from app.services.llm_client import MODEL_NAME, VISION_MODEL_NAME, LLMUnavailableError
from scripts import extraction_cases

ROOT = Path(__file__).resolve().parent.parent
FIELDS = ["vendor_name", "vendor_tax_id", "invoice_number", "invoice_date", "due_date", "currency", "tax", "discount", "lines"]


def _words(text) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(text or "").lower()))


def _close(a, b) -> bool:
    return abs(Decimal(str(a or 0)) - Decimal(str(b or 0))) < Decimal("0.005")


def score(case: extraction_cases.Case, read: dict | None) -> dict:
    """read: the model's answer as a dict (None if it returned nothing usable).
    Returns {field: right?} plus 'money' (the amounts add up to the true total)."""
    if read is None:
        return {**{f: False for f in FIELDS}, "money": False}
    lines = read.get("line_items") or []
    got = sorted((Decimal(str(i.get("quantity") or 0)), Decimal(str(i.get("unit_price") or 0)).quantize(extraction_cases.CENT))
                 for i in lines)
    want = sorted((Decimal(q), p) for _, q, p in case.lines)
    computed = sum((q * p for q, p in got), Decimal("0")) + Decimal(str(read.get("tax") or 0)) - Decimal(str(read.get("discount") or 0))
    return {
        "vendor_name": _words(read.get("vendor_name")) == _words(case.vendor_name),
        "vendor_tax_id": _words(read.get("vendor_tax_id")).replace(" ", "") == _words(case.vendor_tax_id).replace(" ", ""),
        "invoice_number": _words(read.get("invoice_number")) == _words(case.invoice_number),
        "invoice_date": read.get("invoice_date") == case.invoice_date.isoformat(),
        "due_date": read.get("due_date") == case.due_date.isoformat(),
        "currency": str(read.get("currency") or "").upper() == case.currency,
        "tax": _close(read.get("tax"), case.tax),
        "discount": _close(read.get("discount"), case.discount),
        "lines": len(got) == len(want) and all(g[0] == w[0] and g[1] == w[1] for g, w in zip(got, want)),
        "money": abs(computed - case.total) < Decimal("0.01"),
    }


class ServiceProblem(Exception):
    """The AI service would not take the request - says nothing about how well it reads."""


MAX_TRIES = 6
MAX_WAIT_SECONDS = 120


def read_invoice(case: extraction_cases.Case) -> tuple[dict | None, str | None, float]:
    """Exactly the app's upload path: PDF text, or a page picture when there is no text.
    Returns (answer or None, why there is none, seconds the answering call took). A busy or
    rate-limited service is waited for, never scored as a wrong reading."""
    pdf = extraction_cases.render(case)
    for _ in range(MAX_TRIES):
        start = time.monotonic()
        try:
            if case.scanned:
                result = llm_extraction_service.extract_invoice_from_image(extraction_cases.page_image(pdf))
            else:
                result = llm_extraction_service.extract_invoice_with_llm(extraction_service.extract_text_from_pdf(pdf))
            return result.model_dump(), None, time.monotonic() - start
        except LLMUnavailableError as e:
            cause = e.__cause__
            response = getattr(cause, "response", None)
            status = getattr(response, "status_code", None) or getattr(cause, "status_code", None)
            if status in (401, 403):
                raise ServiceProblem("the service refused the key")
            busy = status == 429 or (status or 0) >= 500 or isinstance(cause, (httpx.TransportError, ConnectionError))
            if not busy:
                why = f"service error {status}" if status and status > 0 else "reply was not usable"
                return None, why, time.monotonic() - start
            try:
                wait = float(response.headers.get("retry-after"))
            except (AttributeError, TypeError, ValueError):
                wait = 20.0
            if wait > MAX_WAIT_SECONDS:
                raise ServiceProblem(f"the usage limit is reached for about {wait / 60:.0f} minutes")
            print(f"    service busy, waiting {wait:.0f}s...", flush=True)
            time.sleep(wait + 1)
    raise ServiceProblem("the service stayed busy")


def _total_status(read: dict) -> str:
    return total_check_service.check(read["line_items"], read["tax"], read["discount"], read.get("total"))["status"]


def report(results: dict) -> str:
    out = []
    for scanned, title, model in ((False, "Text PDFs", MODEL_NAME), (True, "Scanned images", VISION_MODEL_NAME)):
        rows = [r for r in results.values() if r["scanned"] == scanned]
        if not rows:
            continue
        n = len(rows)
        pct = lambda hits: f"{hits}/{n} ({hits / n:.0%})"
        out.append(f"\n{title} - {n} invoices, model {model}")
        for name in FIELDS:
            out.append(f"  {name:<16}{pct(sum(r['score'][name] for r in rows))}")
        out.append(f"  {'MONEY RIGHT':<16}{pct(sum(r['score']['money'] for r in rows))}")
        out.append(f"  {'everything':<16}{pct(sum(all(r['score'].values()) for r in rows))}")
        read = [r for r in rows if r["read"] is not None]
        if any("total" in r["read"] for r in read):
            checked = [(r, _total_status(r["read"])) for r in read]
            wrong = [status for r, status in checked if not r["score"]["money"]]
            right = [status for r, status in checked if r["score"]["money"]]
            out.append("  the app's total check:")
            out.append(f"    wrong amounts it warned about   {sum(s != 'match' for s in wrong)} of {len(wrong)}")
            out.append(f"    right amounts it called wrong   {right.count('mismatch')} of {len(right)}")
            out.append(f"    right, but no total to check    {right.count('unknown')} of {len(right)}")
        out.append(f"  {'no usable reply':<16}{sum(r['read'] is None for r in rows)}")
        out.append(f"  {'seconds each':<16}{sum(r['seconds'] for r in rows) / n:.0f} on average")
        out.append("  by layout (money right):")
        for layout in extraction_cases.LAYOUTS:
            some = [r for r in rows if r["layout"] == layout]
            if some:
                out.append(f"    {layout:<14}{sum(r['score']['money'] for r in some)}/{len(some)}")
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", choices=["all", "text", "scanned"], default="all")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--report", action="store_true", help="only print what is already saved")
    parser.add_argument("--live-models", action="store_true", help="measure the deployed app's hosted models")
    args = parser.parse_args()

    path = ROOT / "logs" / f"extraction_eval_{re.sub(r'[^a-z0-9.]+', '-', MODEL_NAME.lower())}.json"
    results = {} if args.fresh or not path.exists() else json.loads(path.read_text(encoding="utf-8"))

    if not args.report:
        cases = [c for c in extraction_cases.all_cases()
                 if args.kind == "all" or c.scanned == (args.kind == "scanned")]
        for number, case in enumerate(cases[: args.limit], 1):
            if case.name in results:
                continue
            try:
                read, why, seconds = read_invoice(case)
            except ServiceProblem as e:
                print(f"\nStopped: {e}. {len(results)} invoice(s) are saved; run the same command again to continue.")
                break
            result = score(case, read)
            results[case.name] = {"scanned": case.scanned, "layout": case.layout, "seconds": round(seconds, 1),
                                  "score": result, "read": read, "why_no_reply": why, "expected_total": str(case.total)}
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(results, indent=1), encoding="utf-8")
            wrong = [f for f, ok in result.items() if not ok]
            note = why if why else "all right" if not wrong else "wrong: " + ", ".join(wrong)
            print(f"[{number}/{len(cases)}] {case.name:<20}{seconds:5.0f}s  {note}", flush=True)

    print(report(results))
    print(f"\nSaved: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
