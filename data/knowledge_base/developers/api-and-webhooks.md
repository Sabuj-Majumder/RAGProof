---
doc_id: developers/api-and-webhooks
title: API and webhooks
category: Developers
last_updated: 2026-01-05
visibility: public
---

# API and webhooks

## API access

The Taskvale REST API is available on every plan. The base URL is https://api.taskvale.example/v2.

## Personal access tokens

Create a token in **Profile → Developer → Personal access tokens**. Tokens expire after 90 days by default, and you can set an expiry of up to 1 year. A token has the same permissions as the person who created it. If that person is removed from a workspace, their tokens stop working for it.

## Rate limits

Rate limits are counted per token, per minute, and depend on your plan (see [Usage limits by plan](../limits/usage-limits.md)). If you go over the limit, the API returns HTTP 429 Too Many Requests with a `Retry-After` header that says how many seconds to wait.

## Webhooks

Webhooks are available on Plus, Business and Enterprise. Create them in **Settings → Developer → Webhooks**.

If your endpoint doesn't return a 2xx status within 10 seconds, we retry the delivery up to 5 times with exponential backoff over about an hour. After 100 failed deliveries in a row, the webhook is turned off and the workspace owner gets an email. You can turn it back on in **Settings → Developer → Webhooks** after fixing your endpoint.

Every webhook request has an `X-Taskvale-Signature` header containing an HMAC-SHA256 signature of the request body, made with your webhook secret.
