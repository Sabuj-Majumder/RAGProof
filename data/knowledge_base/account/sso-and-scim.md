---
doc_id: account/sso-and-scim
title: Single sign-on (SAML) and SCIM
category: Account and security
last_updated: 2026-02-03
visibility: public
---

# Single sign-on (SAML) and SCIM

## Availability

SAML single sign-on is available on Business and Enterprise plans. SCIM user provisioning is available on Enterprise only.

## Supported identity providers

Taskvale works with any identity provider that supports SAML 2.0. We have step-by-step guides for Okta, Microsoft Entra ID (formerly Azure AD), Google Workspace and OneLogin.

## Setting up single sign-on

Only the workspace owner and admins can set up single sign-on.

1. Verify your company's email domain in **Settings → Domains** by adding a DNS TXT record.
2. In **Settings → Security → Single sign-on**, copy the ACS URL and Entity ID into your identity provider.
3. Upload your identity provider's metadata XML, or paste its SSO URL and certificate.
4. Test the connection, then choose whether single sign-on is optional or required.

## Requiring single sign-on

When single sign-on is required, members whose email address is on your verified domain must sign in through your identity provider. Guests and members with other email domains keep signing in with email and password.

The workspace owner can always sign in with email and password, so you can't be locked out if your identity provider has problems.

## SCIM provisioning

With SCIM, people you create, update or deactivate in your identity provider are automatically added, updated or deactivated in Taskvale. SCIM works with Okta and Microsoft Entra ID.
