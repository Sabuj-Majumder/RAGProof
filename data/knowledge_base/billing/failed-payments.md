---
doc_id: billing/failed-payments
title: What happens when a payment fails
category: Billing
last_updated: 2025-11-03
visibility: public
---

# What happens when a payment fails

## Automatic retries

If a charge fails, we retry the payment method on file 3 times: 1 day, 3 days and 7 days after the original charge date. The workspace owner and billing admins get an email after each failed attempt.

## Past-due workspaces

A workspace with an unpaid invoice keeps working normally for 14 days after the original charge date. If the invoice is still unpaid after 14 days, the workspace becomes read-only: members can view and export data but can't create or edit anything.

## Suspension and deletion

If the invoice is still unpaid 30 days after the original charge date, the workspace is suspended and members can't open it. Data in a suspended workspace is kept for 90 days after suspension and then permanently deleted.

## Fixing a failed payment

Update your card in **Settings → Billing → Payment method**, then select **Retry payment**. When the payment succeeds, full access comes back immediately, including for suspended workspaces whose data hasn't been deleted yet.

Common reasons for a declined card:

- The card has expired.
- There aren't enough funds.
- Your bank blocks international payments. Taskvale charges are processed in the United States.
