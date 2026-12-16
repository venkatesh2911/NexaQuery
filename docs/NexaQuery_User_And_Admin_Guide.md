# NexaQuery: User and Administrator Guide

**Project Title:** NexaQuery: A Reliable AI-Powered Enterprise Chatbot for Hybrid Document Retrieval and Secure Database Querying

---

## 1. Quick Start (Local Mode)

1. Activate the project virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. Launch the Streamlit application in **LOCAL** mode:
   ```powershell
   $env:NEXAQUERY_EXECUTION_MODE = "LOCAL"
   $env:NEXAQUERY_AUTH_REQUIRED = "false"
   .\.venv\Scripts\python.exe -m streamlit run code\streamlit-app\app.py --server.port 8501 --server.address 127.0.0.1
   ```
3. For **Protected Local Mode** (authentication + RBAC enabled):
   ```powershell
   .\code\local_runtime\start_protected_local.ps1 -Port 8502
   ```

---

## 2. User Guide

### Workspaces & Persistent Conversations
- **Switch / Create Workspaces:** Use the left sidebar **Active Workspace** selector or **Manage Workspaces** expander to isolate documents, database connections, and chat history per project.
- **New Chat & Search:** Click **+ New Chat** to start a new thread, or use **Search conversations** to filter saved chats by title or message content.
- **Rename / Delete:** Open **Rename / Delete Chat** in the sidebar to organize or remove conversations.

### Knowledge Base (Document Upload)
1. Open the **Knowledge Base** tab.
2. Upload `.pdf`, `.docx`, `.txt`, `.md`, or `.csv` files (up to 10 MB per file).
3. Click **Ingest & Index Document**. Duplicate files (matched by SHA-256) are detected automatically without creating duplicate chunks.
4. Use **Re-index** or **Delete** on any uploaded document. The built-in EC2 Developer Guide sample knowledge base remains available.

### Databases (Read-Only External SQL QA)
1. Open the **Databases** tab.
2. Enter a connection name, select `sqlite` or `postgres`, provide the file path or DSN (stored encrypted with AES-256-GCM), and optionally specify comma-separated allowlisted tables.
3. Click **Validate & Connect**. The connector opens databases in strict read-only mode (`mode=ro` for SQLite; `default_transaction_read_only=on` + `statement_timeout=5000` for PostgreSQL).
4. Select your connected database under **Active SQL Target** in the sidebar to query it from the **Chat** tab.

### Model Preferences & Verification
- Open **Settings & Health** to choose between:
  - **Runtime Default / Extractive Only** (deterministic, zero external LLM dependency),
  - **Auto** (uses local Ollama if running, otherwise falls back to extractive), or
  - **Local Ollama LLM** (loopback-only `http://127.0.0.1:11434`, e.g., `qwen3.5:0.8b`).
- Every answer displays its **Verification Summary** (route, dataset provenance, deterministic claim citation checks, and optional ONNX NLI semantic entailment).

---

## 3. Administrator & Deployment Guide

### Role-Based Access Control (RBAC)
- **Roles:** `admin`, `lecturer`, `student`.
- **Feedback Review:** `lecturer` and `admin` users can inspect submitted user feedback and approve/reject examples (`reviewed_approved` / `reviewed_rejected`) into `approved_examples.jsonl` or PostgreSQL `shared_approved_examples`.
- **Operator Recovery:** Restricted to `admin` (`Permission.USER_ADMIN`) under **Settings & Health -> System Health & Recovery (Operator)**.

### Security & Guardrails
- **AthenaGuard:** Enforces single-statement `SELECT` queries only, rejects DML/DDL/comments/multi-statements, validates against table/column allowlists, and caps results at `LIMIT <= 100`.
- **Credential Protection:** Workspace DB DSNs are encrypted at rest with AES-256-GCM derived from `NEXAQUERY_SESSION_SECRET` and redacted in logs (`redact_db_dsn`).
- **Cloud Deployment Profiles:**
  - **Docker + Caddy TLS Staging:** `deploy/staging/docker-compose.yml` and `deploy/staging/Caddyfile` provide HTTPS termination, non-root execution (UID 1001), and mounted secrets.
  - **Streamlit Community Cloud + Neon PostgreSQL + Auth0 OIDC:** Configured via `.streamlit/secrets.toml` using native `st.login()`, `st.user`, `st.logout()`, and `PostgresSharedStore` schema v1 + v2 migrations.

