# NexaQuery — Streamlit Community Cloud Deployment Guide ($0/Month Target)

## 1. Architecture Summary
- **Runtime**: Streamlit Community Cloud (`Python 3.13`), entrypoint `code/streamlit-app/app.py`, single dependency manifest `code/streamlit-app/requirements.txt` (includes `Authlib==1.9.11` for native Streamlit OIDC; root `requirements.txt` is reserved for AWS CDK).
- **Identity (Auth0 Free Plan + Native Streamlit OIDC)**: Uses `st.login()`, `st.user.is_logged_in`, `st.user`, and `st.logout()` configured via `[auth]` in Streamlit Secrets. Authorization uses protected `app_metadata.nexaquery_role` (no Auth0 Role Management required) mapped to `https://nexaquery.app/roles` with default-deny authorization.
- **Persistence (Neon PostgreSQL Free Tier)**: `PostgresSharedStore` (`sslmode=require`) persists shared sessions, feedback, approved examples, and hash-chained audit events across container sleeps/restarts.
- **Query & Verification Engine**: Built-in AWS EC2 sample dataset (`ec2_dg.zip` + `1,288`-row `us-east-1` pricing SQLite snapshot) + workspace uploads + `AthenaGuard` + `NexaQuery Verify`, powered by **Cloudflare Workers AI** (`@cf/meta/llama-3.2-3b-instruct`, Free Plan 10,000 neurons/day) when configured in `[llm]` Secrets (stops cleanly on quota exhaustion without paid upgrade).

## 2. Auth0 Free-Plan RBAC Setup (No Role Management Required)
1. Create a free **Auth0** Regular Web Application:
   - **Allowed Callback URLs**: `https://nexaquery-heitkpggbushmk9ezpypq4.streamlit.app/oauth2callback`
   - **Allowed Logout URLs**: `https://nexaquery-heitkpggbushmk9ezpypq4.streamlit.app/`
   - **Allowed Web Origins**: `https://nexaquery-heitkpggbushmk9ezpypq4.streamlit.app`
2. In **Auth0 Dashboard → Actions → Library → Create Action** (Trigger: **Login / Post Login**), paste [auth0_post_login_action.js](auth0_post_login_action.js):
   - Reads `event.user.app_metadata.nexaquery_role` (never `user_metadata`, `email`, `name`, or `event.authorization.roles`).
   - Emits `https://nexaquery.app/roles` as `[role]` only for `"admin"`, `"lecturer"`, or `"student"`.
   - Deploy the Action and attach it to the **Login** flow (**Actions → Flows → Login**).
3. **Assigning Roles Safely (Manual)**:
   - Go to **User Management → Users → Select User → Metadata → `app_metadata`** (never `user_metadata`).
   - Set one of:
     - `{"nexaquery_role": "admin"}`
     - `{"nexaquery_role": "lecturer"}`
     - `{"nexaquery_role": "student"}`
   - Save. When a user's role is changed or removed, the user must re-authenticate; any active server-side session with a mismatched or revoked role is immediately invalidated by the app.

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
