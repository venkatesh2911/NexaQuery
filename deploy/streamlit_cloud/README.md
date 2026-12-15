# NexaQuery — Streamlit Community Cloud Deployment Guide ($0/Month Target)

## 1. Architecture Summary
- **Runtime**: Streamlit Community Cloud (`Python 3.13`), entrypoint `code/streamlit-app/app.py`, single dependency manifest `code/streamlit-app/requirements.txt` (includes `Authlib==1.9.11` for native Streamlit OIDC; root `requirements.txt` is reserved for AWS CDK).
- **Identity (Native Streamlit OIDC + Auth0)**: Uses `st.login()`, `st.user.is_logged_in`, `st.user`, and `st.logout()` configured via `[auth]` in Streamlit Secrets, with explicit RBAC on `https://nexaquery.app/roles` and default-deny authorization.
- **Persistence (Neon PostgreSQL Free Tier)**: `PostgresSharedStore` (`sslmode=require`) persists shared sessions, feedback, approved examples, and hash-chained audit events across container sleeps/restarts.
- **Query & Verification Engine**: Grounded EC2 documentation (`assets/knowledgebase_data_source/ec2_dg.zip`) + in-memory SQLite over the static `us-east-1` snapshot (`ec2_pricing_refreshed.csv`, `1,288` rows) + `AthenaGuard` + deterministic `NexaQuery Verify` + safe `extractive` answers (zero Ollama/Bedrock/paid APIs; NLI degrades cleanly when disabled).

## 2. Deployment Steps (Manual)
1. Create a free **Neon** PostgreSQL database and copy its connection string (`?sslmode=require`).
2. Create a free **Auth0** Regular Web Application:
   - Set **Allowed Callback URLs** to `https://<your-app>.streamlit.app/oauth2callback`
   - Set **Allowed Logout URLs** to `https://<your-app>.streamlit.app`
   - Add an Auth0 Post-Login Action attaching the `https://nexaquery.app/roles` claim (`admin`, `lecturer`, `student`).
3. In **Streamlit Community Cloud**:
   - **Repository**: `venkatesh2911/NexaQuery`
   - **Branch**: `team/core-integration` (or merged `main`)
   - **Main file path**: `code/streamlit-app/app.py`
   - **Python version**: `3.13`
   - **Secrets**: Paste `.streamlit/secrets.toml.example` with your real `NEXAQUERY_SESSION_SECRET`, `NEXAQUERY_DATABASE_URL`, and `[auth]` values (`redirect_uri`, `cookie_secret`, `client_id`, `client_secret`, `server_metadata_url`).

## 3. Known Free-Tier Resource Limitations
- Streamlit Community Cloud free tier provides ~1 GB RAM and sleeps after inactivity; therefore heavy local models (`Ollama`, `onnxruntime` + `nli-deberta-v3-small`) are intentionally excluded and degrade safely to deterministic grounded extractive mode.
- EC2 pricing remains a static `us-east-1` snapshot (`544` missing Reserved prices shown as unavailable; Spot pricing excluded).
