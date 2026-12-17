# NexaQuery — Streamlit Community Cloud Deployment Guide ($0/Month Target)

## 1. Architecture Summary
- **Runtime**: Streamlit Community Cloud (`Python 3.13`), entrypoint `code/streamlit-app/app.py`, single dependency manifest `code/streamlit-app/requirements.txt` (includes `Authlib==1.9.11` for native Streamlit OIDC; root `requirements.txt` is reserved for AWS CDK).
- **Identity (Temporary Public Guest Mode + Restorable Auth0 OIDC)**: By default (`NEXAQUERY_PUBLIC_GUEST_MODE=true`), public Streamlit Cloud visitors enter directly with an ephemeral `guest-<id>` session and strict least-privileged `student` permissions (`USER_ADMIN`, `FEEDBACK_REVIEW`, `DIAGNOSTICS_VIEW`, operator recovery, and custom external DB registration remain locked). Setting `NEXAQUERY_PUBLIC_GUEST_MODE=false` in Streamlit Secrets immediately restores mandatory Auth0 OIDC login (`st.login()`, `st.user`, `st.logout()` + `https://nexaquery.app/roles`) without deleting Auth0 settings or existing users.
- **Persistence (Neon PostgreSQL Free Tier)**: `PostgresSharedStore` (`sslmode=require`) persists shared sessions, feedback, approved examples, ec2_pricing snapshots, and hash-chained audit events across container sleeps/restarts.
- **Query & Verification Engine**: Built-in AWS EC2 sample dataset (`ec2_dg.zip` + `1,288`-row `us-east-1` pricing snapshot in SQLite/Neon Postgres) + workspace uploads + `AthenaGuard` + `NexaQuery Verify`, powered by **Cloudflare Workers AI** (`@cf/meta/llama-3.2-3b-instruct`, Free Plan 10,000 neurons/day) when configured in `[llm]` Secrets (stops cleanly on quota exhaustion without paid upgrade).

## 2. Auth0 Post-Login RBAC Setup (Required Manual Tenant Steps)
> **Important:** Pushing `deploy/streamlit_cloud/auth0_post_login_action.js` to GitHub does **NOT** automatically deploy or run that code inside your Auth0 tenant (`dev-czvgmma5i7sqm0xe.au.auth0.com`). You must deploy it in the Auth0 Dashboard and attach it to the **Login / Post Login** trigger.

1. Configure your **Auth0** Regular Web Application (`dev-czvgmma5i7sqm0xe.au.auth0.com`):
   - **Allowed Callback URLs**: `https://nexaquery-heitkpggbushmk9ezpypq4.streamlit.app/oauth2callback`
   - **Allowed Logout URLs**: `https://nexaquery-heitkpggbushmk9ezpypq4.streamlit.app/`
   - **Allowed Web Origins**: `https://nexaquery-heitkpggbushmk9ezpypq4.streamlit.app`
2. Create and deploy the **Post-Login Action**:
   - In **Auth0 Dashboard → Actions → Library → Create Action → Build from scratch**:
     - **Name**: `NexaQuery RBAC Role Claim`
     - **Trigger**: `Login / Post Login`
     - **Runtime**: `Node 18` or `Node 22`
   - Paste the exact contents of [auth0_post_login_action.js](auth0_post_login_action.js):
     - Reads `event.authorization.roles` (never `user_metadata`, `email`, browser input, or hardcoded admin accounts).
     - Normalizes whitespace and case only for `"admin"`, `"lecturer"`, `"student"`.
     - Emits `https://nexaquery.app/roles` as an array on both `api.idToken` (read by Streamlit `st.user`) and `api.accessToken`.
     - Emits `[]` if no assigned roles are present (preserving fail-closed default-deny).
   - Click **Deploy** (saving a draft alone does NOT run the Action).
3. Attach the Action to the **Login** flow:
   - Go to **Auth0 Dashboard → Actions → Triggers → post-login** (or **Actions → Flows → Login**).
   - Drag the deployed **NexaQuery RBAC Role Claim** Action between `Start` and `Complete`.
   - Click **Apply**.
4. **Assigning Roles to Auth0 Users (Manual)**:
   - Ensure Auth0 RBAC roles `admin`, `lecturer`, and `student` exist under **User Management → Roles**.
   - Go to **User Management → Users → Select User → Roles → Assign Roles**, and assign one of: `admin`, `lecturer`, or `student`.
   - Sign out and sign back in on Streamlit Cloud so Auth0 issues a fresh ID token containing `https://nexaquery.app/roles`. When a user's role is changed or removed, active server-side sessions with a mismatched or revoked role are immediately invalidated.

## 3. Neon & Streamlit Cloud Deployment Steps (Manual)
1. Create a free **Neon** PostgreSQL database and copy its pooled connection string (`?sslmode=require`).
2. In **Streamlit Community Cloud**:
   - **Repository**: `venkatesh2911/NexaQuery`
   - **Branch**: `team/core-integration` (or merged `main`)
   - **Main file path**: `code/streamlit-app/app.py`
   - **Python version**: `3.13`
   - **Secrets**: Paste `.streamlit/secrets.toml.example` with your real `NEXAQUERY_SESSION_SECRET`, `NEXAQUERY_DATABASE_URL`, and `[auth]` values (`redirect_uri`, `cookie_secret`, `client_id`, `client_secret`, `server_metadata_url`).

## 4. Known Free-Tier Resource Limitations
- Streamlit Community Cloud free tier provides ~1 GB RAM and sleeps after inactivity; heavy local models (`Ollama`, `onnxruntime` + `nli-deberta-v3-small`) are excluded and degrade safely to deterministic grounded extractive mode.
- EC2 pricing remains a static `us-east-1` snapshot (`544` missing Reserved prices shown as unavailable; Spot pricing excluded).
