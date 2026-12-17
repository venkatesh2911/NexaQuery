/**
 * Auth0 Post-Login Action for NexaQuery.
 *
 * Reads Auth0's assigned roles from `event.authorization.roles`, normalizes case
 * and whitespace only for the canonical NexaQuery roles ("admin", "lecturer", "student"),
 * and emits an array claim at `https://nexaquery.app/roles` on both the ID token
 * (read by Streamlit's `st.user`) and the access token.
 *
 * Security invariants:
 * - Never grants a default role when Auth0 roles are missing or empty (emits `[]`).
 * - Never reads roles from user-editable `user_metadata`, emails, browser input,
 *   or unverified client parameters.
 * - Never hardcodes privileged accounts or bypasses RBAC.
 *
 * IMPORTANT: Committing/pushing this file to GitHub does NOT automatically deploy
 * it into your Auth0 tenant (`dev-czvgmma5i7sqm0xe.au.auth0.com`). You must deploy
 * the Action in the Auth0 Dashboard and attach it to the Login (Post-Login) flow.
 */
exports.onExecutePostLogin = async (event, api) => {
  const ROLE_CLAIM = "https://nexaquery.app/roles";
  const ALLOWED_ROLES = new Set(["admin", "lecturer", "student"]);

  const rawRoles =
    event &&
    event.authorization &&
    Array.isArray(event.authorization.roles)
      ? event.authorization.roles
      : [];

  const normalizedSet = new Set();
  for (const role of rawRoles) {
    if (typeof role !== "string") {
      continue;
    }
    const clean = role.trim().toLowerCase();
    if (ALLOWED_ROLES.has(clean)) {
      normalizedSet.add(clean);
    }
  }

  const normalizedRoles = Array.from(normalizedSet);
  api.idToken.setCustomClaim(ROLE_CLAIM, normalizedRoles);
  api.accessToken.setCustomClaim(ROLE_CLAIM, normalizedRoles);
};
