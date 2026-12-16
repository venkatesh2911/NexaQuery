/**
 * Auth0 Post-Login Action for NexaQuery (Auth0 Free Plan Compatible).
 *
 * Reads protected `event.user.app_metadata.nexaquery_role` (never user-editable
 * metadata, profile attributes, or paid RBAC role objects) and emits the namespaced
 * array claim `https://nexaquery.app/roles` only for exact allowed roles.
 */
exports.onExecutePostLogin = async (event, api) => {
  const ALLOWED_ROLES = new Set(["admin", "lecturer", "student"]);
  const appMeta = event && event.user && event.user.app_metadata;
  const rawRole = appMeta && typeof appMeta.nexaquery_role === "string"
    ? appMeta.nexaquery_role.trim()
    : "";

  if (ALLOWED_ROLES.has(rawRole)) {
    api.idToken.setCustomClaim("https://nexaquery.app/roles", [rawRole]);
  }
  // Missing, malformed, or unknown roles emit no authorized role claim -> Python fails closed.
};
