---
doc_id: account/two-factor-authentication
title: Two-factor authentication (2FA)
category: Account and security
last_updated: 2025-10-02
visibility: public
---

# Two-factor authentication (2FA)

## Turning on 2FA

Go to **Profile → Security → Two-factor authentication**. You can use an authenticator app (such as Google Authenticator, Microsoft Authenticator or 1Password) or a security key that supports WebAuthn/FIDO2 (such as a YubiKey). You can register both.

Taskvale doesn't support SMS or email codes for two-factor authentication.

## Backup codes

When you turn on 2FA, we create 10 single-use backup codes. Keep them somewhere safe. You can create a new set at any time in **Profile → Security**, which cancels the old codes.

## Lost your phone or security key?

Sign in with one of your backup codes, then remove the lost device and add a new one.

If you don't have your backup codes, contact support from the email address on your account. We'll verify your identity before removing 2FA, which takes up to 3 business days. Support can't skip this check, even for workspace owners or urgent requests.

Taskvale support will never ask for your password or your backup codes.

## Requiring 2FA for everyone

On Business and Enterprise plans, the owner and admins can require 2FA for everyone in **Settings → Security**. People without 2FA are asked to set it up the next time they sign in and can't open the workspace until they do. The requirement also applies to guests.

Members who sign in with single sign-on use your identity provider's multi-factor authentication instead, so Taskvale's 2FA requirement doesn't apply to them.
