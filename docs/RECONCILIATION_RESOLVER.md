# Reconciliation Resolver

The Reconciliation Agent and Cash Application Agent settle the easy cases: an
exact amount, or an exact-sum split for one customer. The Resolver handles what
they leave behind. It tries to *explain* each unmatched bank transaction - which
invoice(s) it pays, or why it can't be applied - and proposes a resolution only
when the evidence is clear. A person always clicks the button that moves money.

## What it does for one transaction

It looks for an explanation of the amount, in this order, and scores each from
evidence:

| Reading | Proposal? |
|---|---|
| Exact match, final instalment of a part-paid invoice, bundle of one party's invoices | yes, if clearly ahead |
| Part payment (instalment) | yes, if clearly ahead and no full-settlement reading exists |
| Short by a bank fee / discount | never a plain proposal, but an **owner** may *apply the payment and write the gap off* with a credit note (see below) |
| Overpayment, invoice not yet entered | never a plain proposal, but when the payer is clearly identified the excess (or all of it) can be **kept on account** (see below) |
| Duplicate of a recorded payment, refund, unrelated | never - explained and left to a person |

Evidence it uses: invoice numbers in the memo, the customer/vendor named, how
close the date is to the due date, **memo words that appear in one invoice's
line items and in no rival's**, whether other readings fit as well, and hard
checks (duplicates, refunds, remaining balance, invoices held for review).
Rules and weights are in the module docstring of
`app/services/reconciliation_resolver.py`; every threshold is a named constant.

Invariants ("laws of physics") are checked on every reading: allocations are
positive, never exceed what an invoice still owes, never touch an invoice that is
rejected or pending review, never repeat an invoice, and sum exactly to the
transaction. A reading that breaks one cannot be a proposal.

## How it is wired into the app

- **Orchestrator task** `run_resolver_scan`, run last on every Reconciliation page
  load (scripted, no LLM, newest `RESOLVER_SCAN_LIMIT` unmatched transactions).
- **Stored answer**: one `resolver_cases` row per transaction, rewritten each scan.
- **Reconciliation page**: each unmatched transaction shows the Resolver's status,
  reason, allocations, "Why" evidence and "Other readings considered".
- **Accept** (`POST /web/reconciliation/{id}/accept-resolution`): re-derives the
  answer from the *current* ledger and refuses if it no longer matches what was
  shown; amounts above `RESOLVER_OWNER_APPROVAL_ABOVE` need an owner; then hands the
  allocation to `cash_application_agent.apply_allocation()` - the one place that
  moves money for splits - which re-checks every line against the current remaining
  balance. Every accept and every refusal is written to the audit log.
- The Resolver itself never writes a Payment (tested).

## Writing off a short payment

A payment a little short of what an invoice owes (a bank fee, an early-payment
discount) is the commonest thing an accountant settles by hand. When the gap is
within the fee policy, the invoice is identified by the memo or the party's name
(not merely "the only one it could be"), and nothing blocks it, the panel offers
**Apply & write off X** - to the account **owner only**. It re-checks the current
ledger, then in one all-or-nothing step applies the money received and issues a
numbered credit note for the gap (reason and bank transaction recorded), leaving
the invoice paid. If either half fails, neither is recorded. It works the same way
for a vendor bill paid short. Every write-off and every refusal is audit-logged.

## Keeping money on account

Money that belongs to a payer but not (all) to an invoice - an overpayment's
excess, or a deposit received before its invoice was entered - used to have
nowhere to go. It is now held as an **on-account credit** for that customer (or,
when we overpaid a vendor, that vendor):

- **From the Reconciliation page**, when the resolver is sure whose money it is
  (the memo cites the invoice, or names the payer; `RESOLVER_ONACCOUNT_MIN_SCORE`),
  an *Apply & keep X on account* button applies what the invoice owes and holds the
  rest - or, with no invoice entered yet, *Keep X on account* holds it all.
  Payment and credit are recorded together or not at all; the same
  owner-approval amount limit as Accept applies. A payment more than double what the
  invoice owes is never split automatically: it is held whole.
- **Using it:** an open invoice of the *same* customer/vendor in the *same* currency
  shows an *Apply credit* form. Applying writes an ordinary payment
  (`method="on_account_credit"`), so balances still come from one place. It can
  never exceed what is available or what the invoice owes, and never pays an
  invoice held for review.
- **Refunding:** an owner can *record* that some of a credit was sent back. The app
  never sends money; it only keeps the record honest.
- Credits show on the customer/vendor page (amount, applied, refunded, available).
  Deleting an invoice returns the credit that had paid it. Backups include them.

What is still not handled: refunds and duplicates stay with a person.

## What was measured

Hand-built scenarios (22) and random ledgers with colliding amounts and a hidden
ground truth (400), against the old Reconciliation + Cash Application pipeline:

- 22 scenarios: Resolver 22 correct, 0 wrong-confident; old pipeline 12 correct,
  3 wrong-confident, 4 unsupported proposals, 3 missed.
- 400 random ledgers: Resolver 172 right, 209 escalated, 5 wrong-confident
  (amount coincidences nothing can detect), 14 misled by a memo that cites the wrong
  invoice and also fits; old pipeline 99 right, 138 wrong (it was 101 and 180 before it
  stopped suggesting a split or part payment when whole invoices owe exactly the amount).
- The 22 scenarios were written alongside the rules, so the stress run is the
  fairer number. Its ledgers are far more collision-heavy than real life.
- 28 "semantic" cases plain amount/name matching cannot settle: with line-item
  evidence the Resolver gets 24 right, 0 wrong-confident, and misses only the 4
  where the memo describes the job in *different words* (synonyms).

Reproduce: `python scripts/evaluate_resolver.py` (the scoreboard against the older agents); the
generated line-item cases are checked by `tests/test_resolver_semantic_cases.py`.

## A model-driven loop was tried, measured, and removed

A loop in which a model chose its own next lookup (list open invoices, find invoices the
memo cites, compare line items, ...) and finished with *propose* or *escalate* was built
for the cases plain code leaves for review, behind a safety gate: only allocations the
arithmetic already supports, grounded invoice numbers, the invariants, a duplicate/refund
veto, quotes that must appear verbatim, and a quote tying the memo to the chosen invoice's
own record in words no rival shares. It had hard stop rules (steps, time, repeated lookup,
unusable output, model unreachable - all ending in "needs a person"), was tested without a
model, and was measured with a real one. It never ran in the app.

**Measured (phi3.5, local CPU, 28 cases plain amount/name matching cannot settle):**

| Arm | Correct | Missed | Wrong-confident | Avg time |
|---|---|---|---|---|
| Scripted + line-item words (now the resolver itself) | 24 | 4 | 0 | ~0.1 s |
| Model loop, production gate | 12 | 16 | 0 | 71 s |
| Model loop, relevance rule off | 10 | 12 | 6 | 64 s |

The model was strictly worse than plain code. The one signal its gate could verify
(memo words that appear in one invoice's line items and in no rival's) is something plain
code can compute directly, so it moved into the scripted resolver. The only room left for a
model was the four *synonym* cases ("bridal gateau" for "wedding cake"), and reaching them
meant relaxing the relevance rule - which produced 6 confident wrong proposals, two of them
picking the invoice whose line item contained injected instructions. (One small local model,
one run per case: this shows the design leaves a model little room, not that no model could
ever help.)

The raw per-case results (both model arms, 56 runs, synthetic data only) are in
`docs/evaluation/resolver_eval_phi35.jsonl`.

**Removed because** nothing in the app used it, it lost to plain code, and ~1,200 lines of
unused code made the review bigger and invited someone to switch it on. The latest commit that
still contains it is `0b075d7`: restore with
`git show 0b075d7:app/agents/reconciliation_resolver_agent.py` (and its test
`tests/test_reconciliation_resolver_agent.py`, and the evaluation harness
`scripts/evaluate_resolver_agent.py`). Revisit only with a stronger model, and only if it
beats the plain-code arm with zero wrong-confident proposals.

## Settings (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `RESOLVER_MAX_FEE_AMOUNT` / `RESOLVER_MAX_FEE_PERCENT` | 25.00 / 3.0 | a shortfall within both limits is read as a fee/discount (explained, never applied) |
| `RESOLVER_OWNER_APPROVAL_ABOVE` | 5000.00 | above this, only an owner may Accept |
| `RESOLVER_WRITEOFF_MIN_SCORE` | 0.60 | how sure the resolver must be which invoice a short payment belongs to before an owner is offered a write-off |
| `RESOLVER_SCAN_LIMIT` | 100 | newest unmatched transactions resolved per page load |

## Known limits

- On-account credit is held per customer/vendor and currency; there is no combined
  customer statement or credit-against-several-invoices wizard (apply it invoice by invoice).
- Line-item evidence trusts text from uploaded invoices. It is only ever
  compared as words (never followed), and a proposal still needs a person's click,
  but an invoice stuffed with a memo's likely words could pull a payment toward it.
- A memo that cites the wrong invoice that also fits the amount, and an amount
  coincidence with no memo, cannot be told apart from the truth by any code.
- Balance surfaces: dashboard outstanding/overdue/aging totals, collections and
  payables (ranking, amounts, summaries), the public pay page, Stripe checkout and
  the Stripe webhook, invoice PDFs and payment reminders all read the remaining
  balance through `balance_service` (step 6). Spend analytics (`aggregate` by
  vendor/customer/category) and invoice list/CSV deliberately still show amounts
  *billed*. Stripe refunds and lost disputes are recorded as negative payments (so the
  invoice owes again); open disputes are flagged on the owner's Dashboard. A payment in a
  different currency than the invoice is flagged in the audit log, not recorded.
  Not handled: the *Stripe fee* on a refunded/disputed charge, a refund of a payment
  made outside this app (ignored), and a card payment's own processing fees.
- The resolver panel and accept route exist in the authenticated web UI only; there
  is no JSON endpoint for them (the JSON API itself now requires a login).
- FX differences and per-party payment history are not yet used as evidence.
