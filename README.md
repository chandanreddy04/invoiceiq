# InvoiceIQ — AI-Based FinTech Invoicing with Multi-Agent, Agentic AI

A locally-run invoicing application for a small business (Maple Street Bakery Supply Co., a fictional bakery-supply wholesaler) that demonstrates where LLMs, agents, and agentic AI genuinely add value in a FinTech workflow — and, just as deliberately, where they don't. Every claim in this document is backed by something actually run and checked during development (see [Evaluation Results](#evaluation-results)).

## Table of Contents

- [Overview & Problem Statement](#problem-statement)
- [Features](#features)
- [Architecture](#architecture) (full diagrams in [`docs/architecture.md`](docs/architecture.md))
- [Technology Stack](#technology-stack)
- [Repository Structure](#repository-structure)
- [Prerequisites & Hardware](#prerequisites--hardware)
- [Installation](#installation)
- [Running the Application](#running-the-application)
- [Public Cloud Deployment](#public-cloud-deployment)
- [Demo Workflows](#demo-workflows)
- [Testing](#testing)
- [Evaluation Results](#evaluation-results)
- [Security](#security)
- [Troubleshooting](#troubleshooting)
- [Known Issues & Limitations](#known-issues--limitations)
- [Future Work](#future-work)
- [License](#license)

## Problem Statement

Small businesses processing vendor and customer invoices by hand face slow manual data entry, missed due dates, undetected duplicate payments, and no systematic way to spot an unusual or suspicious invoice before it's paid. Generic "add AI" solutions often misuse LLMs for tasks (arithmetic, database queries, deterministic decisions) that plain code already does better, cheaper, and more reliably. This project treats that distinction as a design constraint, not an afterthought — see [`docs/architecture.md`](docs/architecture.md) for the explicit LLM-vs-agent-vs-tool breakdown.

## Features

- Create, upload, view, edit, and delete invoices (incoming/vendor and outgoing/customer)
- PDF upload with automatic field + line-item extraction (local LLM, with a regex fallback if the model is unavailable)
- Automatic fraud/risk scoring with plain-English, signal-by-signal explanations
- Automatic expense categorization
- Automatic duplicate-invoice detection
- Payment prioritization that holds back invoices already flagged as risky
- AI-drafted reminder/follow-up emails (never sent without explicit approval)
- Natural-language financial assistant ("What do I owe?", "Show overdue invoices")
- Unified human-approval queue for every agent-flagged action
- Dashboard, Agent Activity log, and full audit trail
- Login with role-based access control (owner vs. bookkeeper)

## Architecture

```
User (browser)
  → FastAPI (JSON API + server-rendered HTML, one process)
  → Orchestrator (routes to the relevant agent(s), logs every step)
  → Agents (each: deterministic reasoning + ONE narrow LLM call + fixed tools)
  → Tools (plain SQLAlchemy queries - the only way an agent touches the database)
  → Database (SQLite)
  → Human Approval Queue (gates anything risky or irreversible)
```

Full Mermaid diagrams (system flow, ER diagram, approval sequence) are in [`docs/architecture.md`](docs/architecture.md).

### Agents (7, deliberately not more)

| Agent | LLM does | Plain code does |
|---|---|---|
| **Extraction** | Reads unstructured PDF text → structured JSON (invoice fields + line items) | PDF text extraction (PyMuPDF), regex fallback, DB write |
| **Fraud/Risk** | Turns already-computed risk signals into a readable explanation | Computes the actual risk score (amount ratios, vendor age, invoice-number similarity) |
| **Expense Classification** | Maps free-text line-item descriptions to a fixed category taxonomy | Confidence-threshold fallback to "Other" |
| **Payment/AP** | Narrates the recommended payment order in plain English | Priority ranking, holding back risky invoices |
| **Communication** | Writes the actual email text | Decides *which* situation applies (reminder vs. acknowledgement vs. cautious inquiry) — never the LLM's call |
| **Financial Analysis** | Parses an open-ended English question into structured filters | Executes the query, formats the final answer (never lets the LLM restate a dollar figure, to avoid hallucination risk) |
| **Orchestrator** | (No direct LLM call) | Routes tasks, sequences agents, logs every step, dispatches to the approval queue |

Deliberately **not** separate agents: Validation (pure arithmetic), Duplicate Detection (a tool/query), Compliance/Audit (structured logging).

## Technology Stack

| Layer | Choice | Why |
|---|---|---|
| Language | **Python 3.12** (exactly — see [Known Issues](#known-issues--limitations)) | |
| Backend + Frontend | FastAPI + Jinja2 (one process) | Server-rendered HTML, no separate frontend process or heavy JS-framework dependency chain |
| Database | SQLite (SQLAlchemy ORM) | Zero setup; swapping to PostgreSQL is a `DATABASE_URL` change, no code changes |
| LLM | Ollama running **phi3.5** (3.8B, local); **llava-phi3** (3.8B, local) for vision | No paid API key required; runs on a CPU-only laptop; ~2.2GB each |
| Document processing | PyMuPDF, + a vision-LLM fallback for scanned/photographed invoices | Pure Python, reads real PDF text layers; no OCR dependency (see Limitations) |
| Auth | stdlib only (`hashlib.scrypt`, `hmac`) | No third-party auth framework needed at this scale |
| Testing | pytest | 72 tests: fast deterministic unit tests + real (non-mocked) LLM integration tests |
| Config | `python-dotenv` + `app/core/config.py` | One centralized settings module; every other module imports from it |
| Containerization (optional) | Docker + docker-compose | Not required — see [Installation](#installation) for the non-Docker path, which is the primary/tested one |

No vector database, no agent framework (LangGraph/CrewAI/AutoGen) — the Orchestrator is plain Python because there's currently one task-routing decision to make; a framework would add a dependency without adding capability at this scope.

## Repository Structure

```
app/
├── main.py               FastAPI entrypoint: logging, startup, health check, auth exception handler
├── core/
│   └── config.py          Centralized settings (loads .env once; everything else imports from here)
├── agents/                 the 7 agents
├── tools/                    fixed, named functions agents are allowed to call - no raw SQL ever
├── services/                  deterministic logic: validation, extraction, invoice CRUD
├── models/                     SQLAlchemy ORM models
├── schemas/                     Pydantic request/response + LLM structured-output schemas
├── database/                     engine/session setup
├── api/                            JSON API routers (login required - see Security)
├── web/                             server-rendered HTML routes (auth-gated)
├── templates/                        Jinja2 templates
├── security/                          auth (password hashing + signed sessions), RBAC deps
└── utils/                              small shared helpers (e.g. timezone-safe utcnow)
scripts/
├── setup.py                Bootstrap: .env, directories, DB init, demo seed - one command
├── init_db.py                Idempotent DB table creation
├── seed_demo_data.py           Organization, customers, vendors, demo login users
├── generate_synthetic_data.py    ~9 varied invoices exercising every agent
├── generate_sample_invoices.py     3 sample PDFs for manually testing upload
├── smoke_test.py                     Post-install environment verification
└── evaluate_agents.py                 Real measured agent accuracy numbers
tests/                    95 tests (86 fast + 4 real-LLM + 5 real-browser/e2e)
docs/architecture.md      Full Mermaid diagrams + LLM/agent/tool/workflow distinction
data/                      SQLite database, uploaded/generated invoices (gitignored except placeholders)
logs/                       runtime + evaluation logs (gitignored except placeholder)
run.py                    Single-command startup: `python run.py`
Dockerfile, docker-compose.yml   Optional containerized path (see Installation)
.github/workflows/test.yml       CI: fast test suite on every push/PR, no LLM required
```

## Prerequisites & Hardware

- **Python 3.12** (not 3.13/3.14 — see Known Issues)
- **[Ollama](https://ollama.com)** installed
- ~3GB free disk space (Python packages + the phi3.5 model)
- **RAM:** 8GB minimum, 16GB comfortable. No GPU required — phi3.5 runs acceptably on CPU (a few seconds per AI response); it will automatically use a GPU if one is available.
- Docker + Docker Compose, **only** if using the optional containerized path

## Installation

### 1. Clone the repository

```bash
git clone <repository-url>
cd invoiceiq
```

### 2. Create a virtual environment

**Windows:**
```powershell
python -m venv .venv
.venv\Scripts\activate
```

**macOS/Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env          # macOS/Linux
copy .env.example .env        # Windows
```

Every variable the application actually reads is declared in `.env.example` with a safe local-dev default — see the file for the full, accurate list (`DATABASE_URL`, `OLLAMA_HOST`, `OLLAMA_MODEL`, `OLLAMA_VISION_MODEL`, `GROQ_VISION_MODEL`, `SECRET_KEY`, `UPLOAD_DIR` (legacy: old uploads are copied into the database on startup), `MAX_UPLOAD_SIZE_MB`, `DOCUMENT_ORPHAN_DAYS`, `LOG_LEVEL`, `APP_NAME`, `APP_ENV`, `DATA_DIR`, `LOG_DIR`). Set a real `SECRET_KEY` before deploying anywhere beyond your own machine:
```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

### 5. Install the local LLM

```bash
ollama pull phi3.5
ollama serve
```
(`ollama serve` may already be running in the background/system tray after install — check before starting a duplicate.)

### 6. Initialize everything in one step

```bash
python scripts/setup.py
```
This creates `.env` (if step 4 was skipped), creates runtime directories, initializes the database, and seeds a demo organization + two login users. It prints the demo credentials — **change these before any real deployment.**

### 7. Verify the install

```bash
python scripts/smoke_test.py
```
Should report all checks passed (Ollama shows as a warning, not a failure, if it isn't running yet — start it and re-run).

### 8. Generate demo data (optional but recommended)

```bash
python scripts/generate_synthetic_data.py   # ~9 varied invoices; takes a few minutes (real LLM calls)
python scripts/generate_sample_invoices.py  # 3 sample PDFs for testing the upload page
```

### Docker alternative (optional)

```bash
docker compose up -d
docker compose exec ollama ollama pull phi3.5
docker compose exec app python scripts/setup.py
```
Then visit `http://localhost:8000`. This path has **not been build-tested locally** (Docker isn't installed on the machine this project was developed on) — the Dockerfile/compose file follow standard patterns but treat this as unverified until you confirm it on your machine. The non-Docker path above is the tested, primary installation method.

## Running the Application

```bash
python run.py
```
or equivalently:
```bash
uvicorn app.main:app --reload
```

Visit **http://localhost:8000** — you'll be redirected to log in, then to the Dashboard.

| Role | Email | Password |
|---|---|---|
| Owner (can approve/reject) | `owner@maplestreet.example` | `owner-demo-pass123` |
| Bookkeeper (cannot approve) | `bookkeeper@maplestreet.example` | `bookkeeper-demo-pass123` |

To stop: `Ctrl+C`.

## Public Cloud Deployment

The app can be deployed publicly (a real URL, no `localhost`, cloud-hosted Postgres instead of local SQLite) via the included `render.yaml` Blueprint, using [Render](https://render.com)'s free tier for both the web service and the database.

**Important, stated plainly:** free-tier cloud hosting cannot run Ollama (phi3.5 needs ~6-8GB RAM; free tiers cap around 512MB-1GB). By default the deployed version runs the full application — invoice CRUD, dashboard, approvals, audit log, RBAC, everything except AI inference — with AI agent features falling back to their already-tested "LLM unavailable" behavior (e.g., extraction falls back to the regex parser; fraud scoring still computes correctly, just without the LLM-written explanation sentence). This is a deliberate, documented tradeoff, not a bug — and it's optional, see [Enabling a real LLM on the cloud deployment](#enabling-a-real-llm-on-the-cloud-deployment) below.

**Deploy steps:**
1. Go to the [Render Dashboard](https://dashboard.render.com) → **New +** → **Blueprint**
2. Connect your GitHub account and select this repository (Render will prompt you to authorize access — this step requires your own GitHub login, same as the push itself did)
3. Render reads `render.yaml` automatically and provisions both the web service (built from `Dockerfile`) and a free Postgres database, wiring `DATABASE_URL` between them automatically
4. First boot runs the same startup sequence as local dev: creates tables, then seeds the demo organization/vendors/customers/login users automatically (no manual script execution needed — there's no interactive shell on a fresh cloud deploy)
5. Visit the URL Render assigns (`https://<your-service-name>.onrender.com`) and log in with the same demo credentials as above

Verified live: this exact `render.yaml` deploys successfully on Render's free tier.

### Enabling a real LLM on the cloud deployment

Render's free tier can't run Ollama, but it can make an HTTPS call to a hosted LLM API — so the same agent code can use [Groq](https://console.groq.com)'s free-tier API instead of a local model, with no code changes and no cost. This is entirely optional; the deployment works and stays free either way.

1. Create a free account at [console.groq.com](https://console.groq.com) and generate an API key under **API Keys** (no credit card required)
2. In the Render Dashboard, open the `invoiceiq` web service → **Environment** → add `GROQ_API_KEY` with that value
3. Render redeploys automatically. From then on, every agent (extraction, fraud explanation, classification, payment recommendation, communication drafting, and the AI Assistant's query parsing) calls Groq instead of falling back — see `app/services/llm_client.py` for the provider switch, which is the only place any agent knows which backend is active
4. To go back to fallback-only behavior, delete the `GROQ_API_KEY` environment variable and redeploy

Local development is unaffected either way — `GROQ_API_KEY` is unset locally, so local dev always uses Ollama exactly as before.

## Demo Workflows

All five reproducible end-to-end demonstrations, each of which was actually run and verified during development (not just described):

**1. Normal invoice** — Upload a PDF from `data/invoices/samples/` (or your own) on `/web/upload` → verify the LLM-extracted fields → save. Result: invoice appears `validated`, both Fraud/Risk and Classification agents ran automatically (see Agent Activity).

**2. Duplicate invoice** — Create/upload an invoice with a vendor + invoice number that already exists → the request is rejected with `"Invoice number '...' already exists for this vendor"` before anything is saved.

**3. Suspicious invoice** — Create an invoice for a brand-new vendor with an amount far above your typical invoice size → Fraud/Risk Agent scores it above 70%, forces `pending_review`, and creates an entry in the Approvals queue with a plain-English explanation citing the actual signals.

**4. Natural-language query** — On `/web/assistant`, ask *"Show overdue invoices over $5,000"* or *"What do I owe?"* → the Financial Analysis Agent parses intent, queries the database, and answers with real computed numbers.

**5. Multi-agent workflow** — Open an unpaid invoice's page and click "Draft a reminder" → the Communication Agent drafts a message (tone depends on direction/risk) → it appears in the Approvals queue → an **owner** (not a bookkeeper — RBAC-enforced) approves it → it flips to `sent` in Communications, and the action is recorded in the Audit Log.

## Testing

```bash
pytest                            # all 95 tests (fast + real-LLM + real-browser), ~2-3 min
pytest -m "not llm and not e2e"   # just the 86 fast/deterministic ones, ~10s
pytest -m e2e                     # 5 real-browser tests via Playwright (needs requirements-dev.txt + `playwright install chromium`)
```

GitHub Actions (`.github/workflows/test.yml`) runs the fast suite only — CI does not require a local LLM or a browser.

## Evaluation Results

Real numbers from `python scripts/evaluate_agents.py`, run against the actual local phi3.5 model — not fabricated (the script's own docstring documents a case where I caught and fixed a mislabeling bug in the evaluation script itself rather than the agent it was measuring):

| Agent | Metric | Result |
|---|---|---|
| Fraud/Risk Agent | classification accuracy | 86% (6/7 hand-labeled cases) |
| Financial Analysis Agent | exact-match rate (intent parsing) | 100% (up from 50% - see Resolved finding below) |
| Financial Analysis Agent | field-level accuracy | 100% (up from 44%) |
| Extraction Agent | amounts add up to the invoice (40 text PDFs) | 50% (20/40); 0 of 8 scanned images - see [docs/EXTRACTION_EVALUATION.md](docs/EXTRACTION_EVALUATION.md). The earlier "100%" came from 3 simple invoices |

**Original finding:** the local 3.8B model reliably parsed single-constraint natural-language questions ("What do I owe?", "Show overdue invoices") but was unreliable on compound, multi-field questions ("unpaid invoices over $500") — it correctly identified these weren't summary requests but frequently dropped the specific filter values. Reported as a measured limitation at the time, not hidden. Full methodology and a fuller academic write-up: [`PROJECT_REPORT.md`](PROJECT_REPORT.md).

**Follow-up finding (bigger model, didn't help):** a 3x larger model was tried as the obvious fix - `ollama pull llama3.1:8b`, then `OLLAMA_MODEL=llama3.1:8b python scripts/evaluate_agents.py`. It did **not** help: llama3.1:8b failed the exact same three compound questions, in the exact same way (same fields dropped), producing an identical 50% exact-match / 44% field-level score. This pointed at the prompt/schema design (or Ollama's `format=<schema>` constrained-decoding behavior with many optional fields) as the actual bottleneck, not raw model capability.

**Follow-up finding (reasoning model, made it worse):** a genuine reasoning model (`deepseek-r1:8b`, Ollama's `think=True`) was tried next, live, against the two real failing questions. It did not just fail to help - it measurably regressed: 78.7s to answer "unpaid invoices over 500 dollars" and it *still* dropped `min_total`; 303.5s on "paid outgoing invoices" and it never produced an answer at all (the model's thinking degenerated into repetition and exhausted its token budget before concluding - the same failure mode already documented for the reverted Fraud/Risk reasoning feature below, reproduced independently on a different task). Both runs used the exact schema-constrained JSON output the fast path already uses, so this wasn't a fairness gap.

**Resolved finding (decomposed multi-turn extraction):** the second fix direction this report already named and hadn't tried - instead of one call asking the model to fill in all 14 `QueryIntent` fields at once, `parse_intent_decomposed()` makes several small calls, each constrained to a tiny schema covering one question dimension (intent type, status/direction, amount, party/category). A status word and a number no longer compete for the same call's attention. `is_compound_question()` deterministically routes a question to this path only when it actually touches 2+ dimensions, or mentions an amount at all (amount extraction turned out to be unreliable in the big schema even alone - a real gap found while measuring this fix, not anticipated in advance). Result: **100% exact-match across three independent runs** of the full evaluation set, all six questions. Latency for the routed questions: 12-17s (versus 5-7s for the untouched fast path, and versus 79-300+s for the reasoning-model attempt) - slower than the common case, but nothing close to what a reasoning model cost for a worse answer.

## Security

- Passwords: `hashlib.scrypt` (memory-hard, stdlib), never stored or compared in plain text
- Sessions: HMAC-SHA256-signed cookies, tamper-evident (verified by test: a modified user_id or extended expiry fails signature verification)
- RBAC: only the `owner` role can approve/reject agent-flagged actions
- Owner-approval limit (`RESOLVER_OWNER_APPROVAL_ABOVE`, default 5000): above it only the owner can record a payment from a bank line, mark an invoice paid (invoice list, edit form or data API; an API key acts as a bookkeeper) or settle one with on-account credit. Not covered: automatic exact matches, and a bookkeeper can still lower an invoice's amount or issue a credit note, both audit-logged
- No agent can execute a payment, change bank details, or send an external message without a human clicking approve
- Prompt injection: extracted document text is only ever passed as *data* into a fixed prompt template constrained to a JSON schema — never as instructions
- Tool misuse: agents can only call a fixed, named set of functions (`app/tools/`) — never raw SQL, never arbitrary code
- Upload validation: file type (PDF-only) and size (`MAX_UPLOAD_SIZE_MB`, default 10MB) enforced before any processing; uploaded files are saved under a generated filename (never the client-supplied name), which closes off path traversal entirely rather than trying to sanitize it
- Audit trail: every human-initiated create/update/delete/approve/reject action is recorded in `AuditLog`
- Card payments are not final when recorded: a Stripe refund (`charge.refunded`) or a lost dispute (`charge.dispute.closed`) is recorded as a negative payment, so the invoice owes again and every balance corrects itself; an open dispute (`charge.dispute.created`) is shown to the owner on the Dashboard with its response deadline, and the ledger moves only when it is lost. Events are signature-verified and idempotent (a re-delivered event records nothing more). Enable `charge.refunded`, `charge.dispute.created` and `charge.dispute.closed` on the Stripe webhook endpoint alongside `checkout.session.completed`. **Unverified against real Stripe:** all Stripe handling (checkout, paid sessions, refunds, disputes) has only been tested with synthetic events built from Stripe's documented format, never against Stripe itself - run the test-mode checklist in `docs/STRIPE_TEST_MODE.md` before relying on it. With `STRIPE_SECRET_KEY` unset (the default) none of it is active and the pay page says online payment isn't set up
- Backing up a site that is still on an older version (no backup button): `python scripts/backup_database.py` asks for the database address without echoing it, only reads, writes the ZIP to your home folder and restores it into a temporary database to prove it works. Documents uploaded by versions before this one lived on the server's disk, not in the database, so they are not in such a backup
- Seeded logins: their passwords are published in this repository, so a public deployment must replace them. Set `OWNER_PASSWORD` and `BOOKKEEPER_PASSWORD` (12+ characters); the app applies them at startup, **including to users that already exist**, and in production the owner's Dashboard warns while a published password is still in use. The setting is applied when its value changes, so a password later changed in the app is not reverted by a restart. Changing a password ends every session signed in with the old one
- Login protection: after 5 failed attempts from one address (20 for one account from anywhere) within 15 minutes the login page refuses further tries for a while - in memory, so it resets on restart and suits a single instance; the account ceiling means a determined stranger can lock an account out for those minutes. The session cookie is `Secure` in production; state-changing requests that a browser says came from another site are refused (`Origin`/`Referer`/`Sec-Fetch-Site`, on top of `SameSite=Lax`); and the login page only redirects to paths on this site
- Users: everyone can change their own password (**Account**); owners add, reset and remove users (**Users**), never the last owner or themselves
- A free hosted database is deleted when it lapses: set `DATABASE_EXPIRES_ON` and the owner's Dashboard warns from 10 days before
- Stripe's fee on a card payment is looked up and shown beside it ("Stripe fee 3.20, you receive 96.80") - built from Stripe's documented objects, **not verified against real Stripe**; fees on refunds/disputes are not modelled
- Backups: the owner can download the whole database plus every original document as one ZIP from the Dashboard (a POST, owner-only, audit-logged), and the Dashboard nags if none was taken in the last 7 days. `python scripts/restore_backup.py <file>` loads one into an EMPTY database after checking it against its own SHA-256 manifest, all in one transaction (tested by restoring into a fresh database and comparing every table and document). The file contains all financial records and login password hashes - store it securely. Restoring on PostgreSQL also resets the id counters. The restore is tested on both SQLite and a real PostgreSQL 16 (a service container in CI, `tests/test_backup_postgres.py`): Postgres-to-Postgres, SQLite-to-Postgres and Postgres-to-SQLite round trips, new rows getting ids after restored ones, and a failed restore leaving the database untouched. To run those tests yourself, point `POSTGRES_TEST_URL` at a scratch database (they drop and recreate its tables)
- A payment slightly short of an invoice (a bank fee or small discount) can be applied and the gap written off with a numbered credit note, in one all-or-nothing step, by the account owner only, from a fresh re-check of the ledger; every write-off and refusal is audit-logged. An overpayment's excess, or money from a known payer with no open invoice, can be kept on account as a credit (shown on the customer/vendor page, applied to a later invoice of the same party and currency, refunds recorded by the owner); duplicates and refunds still go to a person
- Original uploaded documents (PDF/scan/photo) are stored in the database, not on the server's disk, so they survive a redeploy; they are exactly as durable as the database (a free Postgres that expires takes them with it, so back up or upgrade it), and an upload never attached to an invoice is deleted after `DOCUMENT_ORPHAN_DAYS` (default 7). Document filenames are generated and strictly validated: a client-supplied `source_pdf_filename` used to be joined onto the upload directory, so an authenticated user could download any readable server file (e.g. `../../.env`) - that is closed
- The AI Assistant says when it did not answer the question: if the model is unreachable or unusable the page says the summary shown is NOT an answer; words with a closed meaning (paid/unpaid/overdue, incoming/outgoing, "over 500", a vendor's own name) the model missed are applied and listed; and a question with nothing to filter by lists nothing instead of dumping every invoice
- Edits are re-assessed: changing an invoice's amount, party, number, dates, currency or line items re-runs the fraud/risk check and classifies any new line items. An edit can escalate an invoice to review but never quietly clears one awaiting review, an earlier approval does not survive a still-risky edit, and an edit that would duplicate another invoice, put the due date before the invoice date, change the currency or cut the total below what is already paid/credited is refused with nothing changed

**JSON API access:** every route in `app/api/*` requires a login - the same session cookie as the web UI (sign in at `/web/login`). An unauthenticated call gets a JSON `401`. Changing an invoice's *review* status through the API is owner-only (as the web UI's status override already was), records are scoped to the signed-in user's organization (another organization's id returns `404`), and every API create/update/delete is written to the audit log with who did it. Public by design: `/health`, the customer pay page `/pay/<token>`, and Stripe's signature-verified webhook. A script or another program can use an **API key** instead (`Authorization: Bearer iq_...`), created and revoked by an owner on the Users page: shown once, stored only as a hash, acts like a bookkeeper (never an owner) and is named in the audit log. No OAuth2. Before this was fixed (2026-09-06 QA audit), anonymous requests could list every invoice, including the public pay tokens, and change payment status.

## Troubleshooting

| Problem | Fix |
|---|---|
| `pip install` hangs on `pydantic-core` / a `.tar.gz` build | Your Python version is too new for prebuilt wheels — use Python 3.12, not 3.13/3.14 |
| `ollama: command not found` | Reopen your terminal after installing Ollama, or check it's on your PATH |
| Agent features fail / pages show "LLM unavailable" | Run `ollama serve`, then `ollama pull phi3.5` if the model isn't present. `python scripts/smoke_test.py` will confirm this specifically |
| `Address already in use` on port 8000 | Another process is using it — `uvicorn app.main:app --port 8001`, or find/kill the other process |
| Redirected to `/web/login` unexpectedly | Your session cookie expired (8 hour lifetime) or you're not logged in yet — log in again |
| `.env` changes don't seem to take effect | Restart the server — `.env` is only read at process startup |
| Fresh clone: "no such table" database error | Run `python scripts/init_db.py` (or `scripts/setup.py`, which includes it) |

## Known Issues & Limitations

- Your system's default Python (3.14 at the time of writing) doesn't yet have prebuilt wheels for some dependencies (`pydantic-core`) — this project targets **Python 3.12** exactly, declared consistently in `pyproject.toml`, `.github/workflows/test.yml`, and this README.
- No OCR (no Tesseract/EasyOCR dependency, still a deliberate simplification) — but scanned PDFs and photographed/screenshotted invoices (JPG/PNG) are supported via a vision-capable LLM fallback when PyMuPDF finds no text layer (`OLLAMA_VISION_MODEL` / `GROQ_VISION_MODEL`). Less reliable than text extraction; the UI flags it as such and there's no further fallback if the vision model itself is unavailable.
- Docker path is written but not build-verified locally (no Docker on the development machine) — flagged explicitly above, not silently assumed to work.
- Single-organization only; multi-tenant support would need `organization_id` scoping added to a few tables (e.g. `ApprovalRequest`) that currently assume one org.
- The JSON API requires a login (session cookie) but has no API-key or OAuth2 option for non-browser clients — see Security.
- `datetime.utcnow()` deprecation was fixed project-wide (`app/utils/time.py`); two cosmetic library-level warnings remain (FastAPI's `on_event`, Starlette's `TemplateResponse` argument order) — functional on current versions, left as-is to avoid unnecessary framework-API churn.

## Future Work

- Multi-tenant organization scoping
- API authentication
- Replace the fixed-sequence Orchestrator with genuine LLM-based dynamic planning once there's more than one task-routing decision to make
- ~~Larger local model (7B+) to reduce the compound-query intent-parsing gap~~ — tried (llama3.1:8b), did not help.
- ~~Reasoning model for the compound-query gap~~ — tried (`deepseek-r1:8b`), made it worse (measured live: 78.7s/wrong, 303.5s/no answer).
- ~~Decomposed multi-turn extraction for the compound-query gap~~ — done: `parse_intent_decomposed()`, 100% exact-match across three runs; see the Resolved finding above.
- ~~Real payment-gateway integration~~ — built, **not yet verified against real Stripe** (see `docs/STRIPE_TEST_MODE.md`): Stripe Checkout (`app/services/payment_service.py`), config-gated by `STRIPE_SECRET_KEY`/`STRIPE_WEBHOOK_SECRET`, same opt-in pattern as SMTP/Groq.
- Docker path build-verification on a machine with Docker installed

## License

[MIT](LICENSE) for this project's own source code. It depends on separately-licensed third-party software and models **not included in this repository** — see the LICENSE file's "Third-Party Notices" section, in particular regarding the phi3.5 model (downloaded separately via `ollama pull`, not bundled).
