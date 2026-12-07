# Test report - changes made 4 to 7 December 2026

Code tested: branch `feature/security-and-ops-hardening` (`2cb880d`), which contains both releases, plus the
assistant fix described below.
Live site: `main` (`4004a7c`), i.e. the first release (PR #1) only. PR #2 is not merged.

## Overall

| Layer | Result |
|---|---|
| Automated fast suite (local), after the fix | 839 passed, 0 failed, 8 skipped (PostgreSQL tests) |
| CI on GitHub with real PostgreSQL 16 | passed on `2cb880d` (before the fix) |
| Browser end-to-end suite | 5 of 5 passed (before the fix) |
| Live local AI model tests (phi3.5) | 4 of 4 passed (before the fix) |
| End-to-end walkthrough of each feature in the running app, after the fix | 49 of 49 passed (first run: 48 of 49) |
| Live site, read-only requests | all as expected |

## The one failure found, now fixed

**AI Assistant, "How much does X still owe after payments?"** The local model read "still owe" as *unpaid only*,
so part-paid invoices were left out, with no warning. For "Card Client" it listed the 500.00 unpaid invoice and
omitted one with 20.00 still owed.

**Fix:** when a question uses "owe", "owed", "owing" or "outstanding" and does not itself say "paid" or "unpaid",
the assistant lists every matching invoice with money left on it, and totals them when one customer or vendor is
named. 7 regression tests added. Re-checked with the real model for three customers, twice each: all correct
(Card Client: both invoices, 520.00 USD).

**Limit:** it relies on those words. A differently worded question ("what is left to pay from X?") is still
read by the model alone.

**The live site does not have this fix** until it is merged to `main`.

## Details

"Walkthrough" = driven through the running app on demo data (scripts/seed_walkthrough.py). Numbers are
automated tests in that area, all passing. "Live" = on the live site now. "Local" = only on your computer
until PR #2 is merged.

### Reconciliation and the Resolver

| Change | Where it shows | How tested | Result | Where to check |
|---|---|---|---|---|
| Matching uses what is still owed (final instalment settles) | Reconciliation | Walkthrough; 15 | Pass | Live: /web/reconciliation |
| Invoices held for review are not auto-paid | Reconciliation | Walkthrough; 15 + 25 | Pass | Live: /web/reconciliation |
| Bank CSV: currency kept, repeat upload ignored | Reconciliation upload | Walkthrough; 11 | Pass | Live: /web/reconciliation |
| Resolver proposals with evidence and alternatives | Reconciliation panel | Walkthrough; 99 + 22 | Pass | Live |
| Accept a proposal (re-checked; payments recorded) | "Accept resolver proposal" | Walkthrough; 22 | Pass | Live |
| Owner-only above the amount limit | Same button | Walkthrough; 22 | Pass | Live |
| Line items decide between equal amounts | Panel "Why" | Walkthrough; 43 | Pass | Live |
| Warning on an unsupported older suggestion | Row above panel | Walkthrough; 3 | Pass | Live |
| Ambiguous cases are left to a person | Panel "needs your judgement" | Walkthrough | Pass | Live |
| Write off a short payment (owner) | "Apply & write off" | Walkthrough; 18 | Pass | Live |
| Overpayment: keep the excess on account | "Apply & keep ... on account" | Walkthrough; 36 | Pass | Live |
| Deposit with no invoice yet | "Keep ... on account" | Walkthrough | Pass | Live |
| Apply credit to a later invoice | Invoice page | Walkthrough | Pass | Live: /web/invoices/{id} |
| Record a credit refund (owner) | Customer page | Walkthrough | Pass | Live: /web/customers/{id} |
| Model-driven loop removed | (code) | Walkthrough: no references | Pass | docs/RECONCILIATION_RESOLVER.md |

### Money shown and Stripe

| Change | Where it shows | How tested | Result | Where to check |
|---|---|---|---|---|
| Balances (not totals) on dashboard and collections | Dashboard, Collections, Payments | Walkthrough; 19 | Pass | Live |
| Public pay page shows balance due | Customer pay link | Walkthrough | Pass | Live: /pay/{token} |
| PDF shows Balance Due | Invoice PDF | Walkthrough; 11 | Pass | Live |
| Reminders ask for what is owed | Communications | Walkthrough | Pass | Live: /web/communications |
| Checkout charges the balance | Pay button | Walkthrough (mocked Stripe); 47 | Pass* | Needs a Stripe account |
| Webhook records real money once | Invoice payments | Walkthrough (synthetic events) | Pass* | Needs a Stripe account |
| Refunds make the invoice owe again | Invoice payments | Walkthrough (synthetic) | Pass* | Needs a Stripe account |
| Disputes: owner alert, lost reverses | Dashboard | Walkthrough (synthetic) | Pass* | Needs a Stripe account |
| Stripe fee shown (PR #2) | Invoice payments | Walkthrough (mocked) | Pass* | Needs a Stripe account |

\* Never run against real Stripe.

### Invoices, documents, assistant

| Change | Where it shows | How tested | Result | Where to check |
|---|---|---|---|---|
| Edits re-run the risk check | Invoice page, Approvals | Walkthrough (0.30 -> 0.75, pending review); 19 | Pass | Live |
| Edits that break the books are refused | Invoice edit form | Walkthrough; 19 | Pass | Live |
| Uploaded originals kept in the database | Invoice "original document" | Walkthrough; 21 | Pass | Live: /web/invoices/new |
| File-read hole closed | API / upload | Walkthrough; 21 | Pass | Live (automated) |
| Assistant says when it did not answer | AI Assistant | Walkthrough with AI off; 23 | Pass | Live: /web/assistant |
| Assistant applies missed filters | AI Assistant | Walkthrough, real model; 23 + 17 | Pass | Live |
| Assistant lists nothing for vague questions | AI Assistant | Walkthrough, real model | Pass | Live |
| Assistant: "what does X still owe" | AI Assistant | Walkthrough, real model; 7 | Pass (after fix) | Local: /web/assistant |

### Access and security

| Change | Where it shows | How tested | Result | Where to check |
|---|---|---|---|---|
| JSON API needs a login | /invoices, /customers, /vendors | Walkthrough; live request (401) | Pass | Live |
| Review status is owner-only via API | API | Walkthrough | Pass | Live (automated) |
| Replace published demo passwords | Render settings | Walkthrough; 13; you signed in | Pass | Live |
| Failed-login throttling (PR #2) | Login page | Walkthrough; 30 | Pass | Local |
| Secure session cookie (PR #2) | Browser cookie | Walkthrough | Pass | Local |
| Forged requests from other sites refused (PR #2) | All forms | Walkthrough; 30 | Pass | Local |
| Login redirects only within the site (PR #2) | Login | Walkthrough | Pass | Local |
| Change password; other sessions end (PR #2) | Account | Walkthrough; 16 | Pass | Local: /web/account |
| Owner manages users (PR #2) | Users | Walkthrough; 16 | Pass | Local: /web/users |
| API keys (PR #2) | Users page | Walkthrough; 16 | Pass | Local: /web/users |

### Operations

| Change | Where it shows | How tested | Result | Where to check |
|---|---|---|---|---|
| Backup download and restore | Dashboard | Walkthrough; 30 + 8 PostgreSQL in CI | Pass | Live: /web/dashboard |
| "No recent backup" reminder | Dashboard | Walkthrough | Pass | Live |
| Command-line backup script | Terminal | Walkthrough; you used it on the live database | Pass | scripts/backup_database.py |
| Database expiry warning (PR #2) | Dashboard | Walkthrough | Pass | Local (set DATABASE_EXPIRES_ON) |
| AI status correct on a fresh server | /health | 4; live /health | Pass | Live: /health |
| CI stops stuck runs | GitHub Actions | Configuration | In place | GitHub |

## Not covered

- Real Stripe (no account). PostgreSQL only in CI, not on your machine.
- Live pages behind the login: not opened by the tester (needs your password).
- The live database holds only starter data, so most features have nothing to show there until you add invoices.

## See it yourself

    .\.venv\Scripts\python.exe scripts\seed_walkthrough.py
    $env:DATABASE_URL = "sqlite:///./data/walkthrough.db"; .\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000

Open http://localhost:8000 (demo logins are in the README). This uses only data/walkthrough.db.
