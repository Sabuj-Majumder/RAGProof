---
doc_id: limits/usage-limits
title: Usage limits by plan
category: Plans
last_updated: 2026-03-01
visibility: public
---

# Usage limits by plan

| Limit | Free | Plus | Business | Enterprise |
|---|---|---|---|---|
| Maximum size per uploaded file | 10 MB | 250 MB | 2 GB | 2 GB |
| Automation runs per month | 100 | 1,000 | 25,000 | Unlimited |
| API requests per minute, per token | 30 | 100 | 300 | 1,000 |

Workspace storage is listed in [Plans and pricing](../plans/plans-and-pricing.md).

## Automation runs

A run is counted each time an automation's trigger fires and its actions run, even if an action fails. Runs reset on the 1st of each month at 00:00 UTC, and unused runs don't roll over.

When you reach your monthly limit, automations pause until the next reset. The owner and admins get an email at 80% and at 100% of the limit. To get more runs, upgrade your plan.

## File uploads

The size limit applies to each file. Files above the limit are rejected when you upload them.
