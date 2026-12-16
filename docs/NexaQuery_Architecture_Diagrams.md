# NexaQuery: A Reliable AI-Powered Enterprise Chatbot for Hybrid Document Retrieval and Secure Database Querying

## System Architecture & Data Flow Diagrams

### 1. High-Level Multi-User Platform Architecture

```mermaid
flowchart TB
    User["User Browser / Streamlit UI"] --> Auth["Authentication Gate<br/>(Auth0 OIDC / Local PBKDF2-scrypt RBAC)"]
    Auth --> UI["Streamlit Multi-Workspace UI<br/>(Chat | Knowledge Base | Databases | Settings & Health)"]

    UI --> WS["WorkspaceStore<br/>(SQLite .nexaquery_workspace.db or Neon PostgreSQL v2)"]
    UI --> Docs["WorkspaceDocumentManager<br/>(PDF, DOCX, TXT, MD, CSV Ingestion & BM25)"]
    UI --> WDB["WorkspaceDatabaseManager<br/>(Read-Only SQLite & PostgreSQL + Schema Allowlist)"]
    UI --> Engine["local_engine.py<br/>(Multi-Turn Context + Orchestration)"]

    Engine --> Flow["NexaQuery Flow Router<br/>(DOCUMENT | DATABASE | HYBRID | CLARIFICATION | UNSUPPORTED)"]
    Flow --> KB["EC2 Sample KB (ec2_dg.zip) + Workspace Chunks"]
    Flow --> SQL["AthenaGuard SQL Validator<br/>(SELECT-only, Allowlist, LIMIT <= 100)"]
    SQL --> PricingDB["EC2 Pricing SQLite (1,288 rows) / Workspace DB"]

    KB --> Fusion["Evidence Fusion Engine"]
    PricingDB --> Fusion
    Fusion --> Gen["Answer Generator<br/>(Extractive / Local Ollama qwen3.5:0.8b)"]
    Gen --> Verify["NexaQuery Verify<br/>(Claim Citations + Optional Local ONNX NLI)"]
    Verify --> UI
```

---

### 2. Multi-User Workspace & Persistence Entity-Relationship Diagram (Schema v2)

```mermaid
erDiagram
    workspaces ||--o{ conversations : contains
    workspaces ||--o{ workspace_documents : stores
    workspaces ||--o{ workspace_db_connections : configures
    conversations ||--o{ conversation_messages : records
    workspace_documents ||--o{ workspace_doc_chunks : splits_into

    workspaces {
        TEXT workspace_id PK
        TEXT owner_user_id
        TEXT name
        TEXT description
        TEXT created_at
        TEXT updated_at
    }

    conversations {
        TEXT conversation_id PK
        TEXT workspace_id FK
        TEXT owner_user_id
        TEXT title
        TEXT created_at
        TEXT updated_at
    }

    conversation_messages {
        TEXT message_id PK
        TEXT conversation_id FK
        TEXT workspace_id
        TEXT owner_user_id
        TEXT role
        TEXT content
        TEXT route
        JSONB citations_json
        TEXT sql_executed
        JSONB verification_json
        TEXT created_at
    }

    workspace_documents {
        TEXT doc_id PK
        TEXT workspace_id FK
        TEXT owner_user_id
        TEXT filename
        TEXT file_type
        TEXT sha256
        INTEGER size_bytes
        INTEGER chunk_count
        TEXT status
        TEXT raw_text
        TEXT created_at
    }

    workspace_doc_chunks {
        TEXT chunk_id PK
        TEXT doc_id FK
        TEXT workspace_id
        TEXT owner_user_id
        INTEGER chunk_index
        TEXT text
        JSONB metadata_json
    }

    workspace_db_connections {
        TEXT conn_id PK
        TEXT workspace_id FK
        TEXT owner_user_id
        TEXT name
        TEXT db_type
        TEXT encrypted_dsn
        JSONB allowed_tables_json
        JSONB allowed_columns_json
        TEXT created_at
    }

    user_settings {
        TEXT user_id PK
        JSONB settings_json
        TEXT updated_at
    }
```

---

### 3. Hybrid Query & Verification Sequence

```mermaid
sequenceDiagram
    participant U as User
    participant UI as Streamlit UI
    participant E as local_engine
    participant F as NexaQuery Flow
    participant G as AthenaGuard
    participant V as NexaQuery Verify

    U->>UI: Submit question (with conversation history)
    UI->>E: process_local_query(query, history, workspace_id, db_conn_id)
    E->>F: Classify intent + resolve follow-up context
    alt Destructive or Out-of-Scope
        F-->>UI: UNSUPPORTED (safe refusal, no SQL executed)
    else DOCUMENT / DATABASE / HYBRID
        E->>E: Retrieve workspace docs + EC2 KB chunks
        E->>G: Validate generated SQL (SELECT only, allowlist, LIMIT <= 100)
        G-->>E: Normalized safe SQL
        E->>V: Verify citations, URLs, Spot policy, and optional NLI entailment
        V-->>UI: Verified answer + provenance + diagnostics
        UI->>U: Render answer, citations, SQL, and verification summary
    end
```
