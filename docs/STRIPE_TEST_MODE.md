# Trying the Stripe handling in test mode

**Why this exists.** Everything the app does with Stripe - the checkout link, recording
a paid session, refunds, disputes - has been checked only with *synthetic* events built
from Stripe's documented format (`tests/test_payment_service.py`, `tests/test_api.py`).
It has never talked to real Stripe. If the real events differ from the documented ones in
some detail, no automated test here would notice. This checklist is how to find out,
safely: **test mode moves no real money and needs no business verification** - you can
sign up and use it straight away.

Until you have done it, treat card payments as unverified. The app is safe without Stripe:
leave `STRIPE_SECRET_KEY` unset and the pay page simply says online payment isn't set up.

## What gets exercised

| App behaviour | Stripe event | What you should see |
|---|---|---|
| Customer pays the *balance still owed* | `checkout.session.completed` | A Payment (method `stripe`) on the invoice; status paid / partially paid |
| A slow bank debit finishes later | `checkout.session.async_payment_succeeded` | Same, once the money arrives |
| You refund a payment | `charge.refunded` | A *negative* payment (`stripe_refund`); the invoice owes again |
| A customer disputes a charge | `charge.dispute.created` | Red alert on the owner's Dashboard with the respond-by date; ledger unchanged |
| The dispute is decided | `charge.dispute.closed` | Lost: payment reversed (`stripe_dispute_lost`). Won: alert clears, ledger unchanged |

## Setup (about 15 minutes)

1. **Create a Stripe account** at https://dashboard.stripe.com/register and stay in **test mode**
   (the "Test mode" toggle in the dashboard; no activation or bank details needed).
2. **Get the test secret key**: Developers -> API keys -> *Secret key* (starts `sk_test_`).
3. **Run the app locally** with that key. Put it in your own `.env` (never commit it):
   ```
   STRIPE_SECRET_KEY=sk_test_...
   APP_BASE_URL=http://localhost:8000
   ```
4. **Get the events to your machine.** Stripe can't reach `localhost`, so use the Stripe CLI
   (https://docs.stripe.com/stripe-cli):
   ```
   stripe login
   stripe listen --forward-to localhost:8000/stripe/webhook \
     --events checkout.session.completed,checkout.session.async_payment_succeeded,charge.refunded,charge.dispute.created,charge.dispute.closed
   ```
   It prints a signing secret (`whsec_...`). Put it in `.env` as `STRIPE_WEBHOOK_SECRET=` and
   restart the app. (For a deployed app instead: Developers -> Webhooks -> *Add endpoint* ->
   `https://<your-domain>/stripe/webhook`, select the five events above, and use that endpoint's
   signing secret.)

## The checks

Use a throwaway database (or the demo data) and log in as the **owner**.

**A. A payment**
1. Create an outgoing invoice, open it, click *Get a customer pay link*, open the `/pay/...` link.
2. Pay with the test card `4242 4242 4242 4242`, any future expiry, any CVC.
3. Expect: the invoice becomes **paid**, its page lists a payment via `stripe`, the audit log has
   `stripe_payment`. Check the amount equals the *balance due*, not the original total (do this once
   with an invoice that already has a part payment).
4. In the `stripe listen` window, expect `200` for the event. Replaying the same event from the
   Stripe dashboard must **not** create a second payment.

**B. A refund**
1. In the Stripe dashboard open that payment -> *Refund* (try a partial refund first, then the rest).
2. Expect: each refund adds a negative payment `stripe_refund`; the invoice owes the refunded amount
   again and its status moves to partially paid / unpaid.

**C. A dispute**
1. Pay a second invoice with the test card that triggers a dispute. Stripe's list of test cards is at
   https://docs.stripe.com/testing#disputes - check it for the current number (it is `4000 0000 0000 0259`
   at the time of writing).
2. Expect: the owner Dashboard shows "1 open card dispute" with the invoice and a respond-by date; a
   bookkeeper login does not see it.
3. In the Stripe dashboard, resolve the test dispute as lost (then repeat with another as won).
   Lost: payment reversed, alert gone. Won: alert gone, payment stays.

## If something does not match

The most useful thing to bring back is the **raw event**: Stripe dashboard -> Developers -> Events (or
Webhooks -> your endpoint -> the event) -> copy the JSON. Remove nothing but secrets. With that I can check
exactly which field differs from what the app expects, and add the real event as a test fixture so it can't
regress. Likely places for a mismatch: `payment_intent` missing from a session (refunds and disputes find
their payment through it), `amount_refunded` semantics, `evidence_details.due_by`, and the dispute `status`
values.

## Before using real money

- Repeat the setup with **live** keys only after every check above passes in test mode.
- Check the invoice page shows "Stripe fee X, you receive Y" after payment A. The fee lookup is built
  from Stripe's documented objects and has never run against Stripe.
- The Stripe fee kept on a refunded or disputed charge is **not** modelled (the app records the customer's
  money coming back, not Stripe's fee).
- A refund of a payment made outside this app is ignored, by design.
