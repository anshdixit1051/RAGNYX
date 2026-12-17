# LangGraph + Streamlit Chatbot (Tools & Advanced RAG)

A progressive LangGraph + Streamlit chatbot powered by Google Gemini, SQLite conversation persistence, LangChain Tool Calling, and ChromaDB Retrieval-Augmented Generation (RAG).

---

## Architecture

### Entry Points
| Entry Point | Status | Capabilities |
|---|---|---|
| **`run_app.py` (ASGI Launcher + `st.App`)** | **Supported (ASGI Mode)** | Wraps `streamlit_frontend_database.py` in Starlette/Uvicorn with `HttpOnly; SameSite=Lax` HMAC-signed session cookies, SQLite session records (`ragnyx_sessions`), rotation, logout revocation, and startup secret validation |
| **`streamlit_frontend_database.py` + `langgraph_database_backend.py`** | **Supported (Dev mode via `streamlit run`; required via `run_app.py` in Production)** | Persistent SQLite threads with fail-closed session scoping, Tool Calling with deterministic runtime approval, Advanced RAG (ChromaDB + HuggingFace), Citations, Prompt-Injection & Markdown Exfiltration Guards |
| `langgraph_backend.py`, `streamlit_frontend.py`, `streamlit_frontend_streaming.py`, `streamlit_frontend_threading.py` | **Disabled (Archived Prototypes)** | Disabled to prevent exposure of shared SQLite history, unauthenticated thread listing, or unsanitized Markdown rendering |

> **Security Note on Session Isolation:** `RAGNYX` enforces fail-closed per-session isolation (`owner_id` + versioned, expirable HMAC-SHA256 tokens validated against SQLite `ragnyx_sessions` and delivered via `HttpOnly` cookies in ASGI mode). Session isolation is **not** multi-user login authentication; deploy behind HTTPS and external authentication if hosting for multiple untrusted users.

### LangGraph Workflow (`langgraph_database_backend.py`)

```mermaid
flowchart TD
    START([START]) --> QA[query_analysis]
    QA -->|needs_rag| RD[retrieve_docs]
    QA -->|needs_tools only| TC[tool_calling]
    QA -->|direct| RG[response_generation]
    RD --> VC[validate_context]
    VC -->|needs_tools| TC
    VC -->|rag only| RG
    TC -->|tools_condition & < max_tool_iterations| TN["tools (ToolNode)"]
    TN --> TC
    TC -->|max_tool_iterations reached| RG
    TC -->|final answer| END([END])
    RG --> END
```

- **Query Analysis Node (`query_analysis`)**: Classifies queries into `direct`, `tools`, `rag`, or `both`, avoiding unnecessary document retrieval or tool calls.
- **Document Retrieval Node (`retrieve_docs`)**: Performs top-K similarity search against ChromaDB with optional metadata filtering (`source` filename).
- **Context Validation Node (`validate_context`)**: Checks relevance thresholds, reranks results, sanitizes prompt-injection directives inside retrieved text, and prepares citations (document name + page number).
- **Tool Calling Node (`tool_calling` + `ToolNode`)**: Uses `tools_condition` and a `max_tool_iterations` guard against infinite loops.
- **Response Generation Node (`response_generation`)**: Generates grounded responses (or explicit missing-context refusals when uploaded docs lack the answer).

---

## Supporting Modules

- `config.py`: Centralized typed `Settings` dataclass loaded from `.env`.
- `chatbot_tools.py`: `@tool` functions with Pydantic `args_schema` validation:
  1. **`calculator`**: Safe AST-based math evaluator (`+`, `-`, `*`, `/`, `//`, `%`, `**`, `sqrt`, `sin`, `cos`, `tan`, `log`, `factorial`, `pi`, `e`). Rejects arbitrary code execution and division by zero.
  2. **`datetime_tool`**: Current date/time in any IANA timezone (`UTC`, `Asia/Kolkata`, `America/New_York`, `local`) plus `add_days`, `diff`, and `day_of_week` calculations.
  3. **`web_search`**: DuckDuckGo search (`ddgs`) returning titles, summaries, and source URLs with timeout and error handling.
  4. **`text_utility`**: Custom utility tool (`stats`, `upper`, `lower`, `title`, `reverse`, `validate_json`, `extract_emails`) with length/format validation.
- `rag_pipeline.py`: End-to-end RAG manager supporting `.pdf`, `.txt`, `.docx`, and `.md`/`.markdown` files via `PyPDFLoader`, `TextLoader`, and `python-docx`, `RecursiveCharacterTextSplitter`, `HuggingFaceEmbeddings`, persistent `Chroma`, SHA-256 duplicate detection, document deletion, hybrid lexical+vector reranking, prompt-injection sanitization, and source citations.
- `ragnyx_mcp/`: Modular Model Context Protocol (MCP) integration (`config.py`, `security.py`, `registry.py`, `client.py`, `manager.py`), named `ragnyx_mcp` to avoid shadowing the official `mcp` PyPI SDK package. Provides optional external MCP server discovery, schema validation, permission classification, isolated async session management, and untrusted output sanitization.

---

## Dependencies

Key packages (see `requirements.txt` for runtime dependencies and `requirements-dev.txt` for test tooling):
- `langgraph`, `langchain-core`, `langchain-google-genai`, `langgraph-checkpoint-sqlite`
- `streamlit`
- `ddgs` (web search)
- `chromadb`, `langchain-chroma`, `langchain-huggingface`, `sentence-transformers`
- `langchain-community`, `langchain-text-splitters`, `pypdf`, `python-docx`
- `mcp==2.3.0`, `mcp-types==2.3.0`, `sse-starlette` (official MCP Python SDK)
- `python-dotenv`, `pytest` (in `requirements-dev.txt`)

---

## Environment Variables

Copy `.env.example` to `.env` and fill in your credentials (never commit `.env` or expose API keys):

| Variable | Default | Description |
|---|---|---|
| `APP_ENV` | `development` (`production` via `run_app.py`) | Runtime environment (`production`, `development`, or `test`) |
| `GOOGLE_API_KEY` | *(required)* | Google Gemini API key |
| `SESSION_SIGNING_SECRET` | *(required in production)* | Secret (>= 32 chars) used for HMAC-SHA256 session cookies and approval grants |
| `SESSION_TTL_SECONDS` | `86400` | Server-side & cookie session lifetime in seconds (24 hours) |
| `SESSION_ROTATION_INTERVAL_SECONDS` | `43200` | Interval in seconds after which `GET /` rotates `session_id` while preserving `owner_id` |
| `SESSION_COOKIE_NAME` | `ragnyx_session` | Name of the `HttpOnly` session cookie |
| `SESSION_COOKIE_SECURE` | `auto` | `auto` (sets `Secure` on HTTPS), `true`, or `false` |
| `TRUST_PROXY_HEADERS` | `false` | Honor `X-Forwarded-Proto: https` when deployed behind an HTTPS reverse proxy |
| `MODEL_NAME` | `gemini-3.5-flash-lite` | Primary Gemini chat model |
| `FALLBACK_MODELS` | `gemini-3.1-flash-lite` | Comma-separated fallback models |
| `LLM_TIMEOUT` | `25` | Request timeout in seconds |
| `LLM_MAX_RETRIES` | `1` | Retry attempts per model |
| `MAX_TOOL_ITERATIONS` | `5` | Max tool loop hops per turn |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | HuggingFace embedding model |
| `CHROMA_PERSIST_DIR` | `chroma_db` | Directory for persistent ChromaDB + manifest |
| `CHUNK_SIZE` | `800` | Text splitter chunk size |
| `CHUNK_OVERLAP` | `150` | Text splitter chunk overlap |
| `RAG_TOP_K` | `4` | Max retrieved chunks per query |
| `RAG_MIN_RELEVANCE` | `0.25` | Minimum relevance score threshold |
| `RAG_RERANK_ENABLED` | `true` | Enable hybrid vector + lexical reranking |
| `SQLITE_DB_PATH` | `chatbot.db` | SQLite file for LangGraph thread persistence |
| `MCP_ENABLED` | `false` | Master toggle for optional MCP server connections (`false` preserves standalone local-only mode) |
| `MCP_CONFIG_PATH` | `mcp_servers.json` | Path to JSON file defining MCP servers (`stdio`, `streamable_http`, `sse`) |
| `MCP_CONNECT_TIMEOUT` | `10` | MCP server connection/discovery timeout in seconds |
| `MCP_CALL_TIMEOUT` | `15` | Per-invocation timeout for MCP tool calls in seconds |
| `MCP_ALLOWED_SERVERS` | *(empty)* | Comma-separated global allowlist of server IDs (falls back to JSON `"allowed_servers"` if empty) |
| `MCP_ALLOWED_COMMANDS` | `python,python3,python.exe,npx,npx.cmd,node,node.exe,uvx,uvx.exe,uv,uv.exe` | Allowed executables for local `stdio` MCP servers |
| `MCP_ALLOW_LOCALHOST_HTTP` | `true` | Permit plaintext `http://localhost` / `http://127.0.0.1` for local dev MCP servers; non-local URLs require `https://` |

---

## Installation

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements-dev.txt   # installs runtime requirements.txt + pytest
copy .env.example .env
# Edit .env and add your GOOGLE_API_KEY
```

---

## Running the Application

### Production Mode (Recommended — Persistent `HttpOnly` Cookie Sessions)

1. Generate and set a strong `SESSION_SIGNING_SECRET` (>= 32 characters) in `.env`:
   ```powershell
   python -c "import secrets; print(secrets.token_urlsafe(32))"
   ```
2. Start the Starlette/Uvicorn ASGI launcher (defaults to `APP_ENV=production`, fails fast if `SESSION_SIGNING_SECRET` is missing or weak):
   ```powershell
   python run_app.py --host 127.0.0.1 --port 8501
   ```
3. **HTTPS Requirements:** In production over a network, serve behind TLS (either via `--ssl-certfile` / `--ssl-keyfile` on `run_app.py` or an HTTPS reverse proxy with `TRUST_PROXY_HEADERS=true` and `SESSION_COOKIE_SECURE=auto` or `true`) so the `Secure` attribute is enabled on `ragnyx_session` cookies.

### Development Mode Only (`streamlit run`)

Running bare Streamlit directly does **not** issue `HttpOnly` cookies (sessions are kept in `st.session_state` and do not survive page refresh); use only in `APP_ENV=development`:

```powershell
# Development only (APP_ENV=production will fail closed without an ASGI cookie)
streamlit run streamlit_frontend_database.py
# Or run ASGI launcher in dev mode:
python run_app.py --dev
```

### Session Schema & Rollback

`SessionStore` automatically adds an idempotent `ragnyx_sessions` table to `SQLITE_DB_PATH` (`chatbot.db`) without altering LangGraph's `checkpoints` or `writes` tables. To roll back the session table without losing conversation checkpoints:

```sql
DROP TABLE IF EXISTS ragnyx_sessions;
```

Legacy prototype entry points (`streamlit_frontend.py`, `streamlit_frontend_streaming.py`, `streamlit_frontend_threading.py`, `langgraph_backend.py`) are intentionally disabled.

---

## How to Upload Documents (RAG)

1. Open the app in your browser (`http://localhost:8501`).
2. In the left sidebar under **Knowledge Base (RAG)**, click **Browse files** and select one or more `.pdf`, `.txt`, `.docx`, or `.md` files.
3. The app automatically extracts text, splits chunks, detects duplicates via SHA-256 hash, generates embeddings, and stores them in `chroma_db/`.
4. Use **Filter retrieval by document** to scope queries to a specific file, or leave it on **All uploaded documents**.
5. Ask questions about your files. Replies include **Sources** (filename & page number) and an expandable **Retrieved Context** section.
6. Click the trash button (`🗑️`) next to any document to remove its vectors from ChromaDB.

---

## How to Add New Tools

1. Open `chatbot_tools.py`.
2. Define a Pydantic input schema (`BaseModel`) for parameter validation.
3. Decorate your Python function with `@tool("my_tool", args_schema=MyToolInput)` and provide a clear docstring (used by the LLM to select the tool).
4. Add your function to the list returned by `get_all_tools()`.

---

## MCP (Model Context Protocol) Integration

RAGNYX optionally integrates external MCP servers through the official Python SDK (`mcp==2.3.0`) while keeping standalone local operation intact when `MCP_ENABLED=false`.

### MCP Architecture

```mermaid
flowchart LR
    LG[LangGraph tool_calling & execute_tools] -->|authorize_tool_call| SEC[MCP Security Policy]
    SEC -->|approved / read_only_auto| REG[MCPToolRegistry<br/>mcp__server__tool]
    REG -->|StructuredTool call + JSON Schema check| MGR[MCPManager]
    MGR -->|sync bridge| CLI[MCPClient<br/>dedicated asyncio loop thread]
    CLI -->|stdio / streamable_http / sse| SRV[(External MCP Server)]
    SRV -->|raw result| SAN[sanitize_mcp_tool_result<br/>redact secrets + taint check]
    SAN --> LG
```

- **`ragnyx_mcp/config.py`**: Loads server settings from `MCP_CONFIG_PATH` or `MCP_SERVERS_JSON`, expands `${ENV_VAR}` placeholders cleanly at runtime, excludes `env` and `headers` from `repr()`, and provides `to_safe_summary()`.
- **`ragnyx_mcp/client.py`**: Runs `stdio_client`, `streamable_http_client`, and `sse_client` (`ClientSession`) inside a dedicated background `asyncio` event loop thread (`ragnyx-mcp-loop`) with explicit `connect_timeout` / `call_timeout` enforcement and task-scoped `AsyncExitStack` cleanup.
- **`ragnyx_mcp/registry.py`**: Dynamically discovers server tools, rejects intra-server duplicate names and cross-server collisions, namespaces tools as `mcp__<server_id>__<remote_name>`, builds Pydantic input schemas from JSON Schema definitions, and wraps each allowed tool in a `StructuredTool`.
- **`ragnyx_mcp/security.py`**: Enforces server allowlisting, `stdio` command allowlisting, shell metacharacter blocking, HTTPS URL checks, tool permission classification (`allow`, `require_approval`, `deny`), `jsonschema` input validation, untrusted description/result wrapping (`<mcp_tool_result untrusted_data="true">`), secret redaction, and prompt-injection flagging.
- **`ragnyx_mcp/manager.py`**: Coordinates server connections, UI status reporting, and runtime enable/disable/refresh actions cleanly integrated with `langgraph_database_backend.rebuild_chatbot()`.

### Configuration & Server Setup

1. Copy the example server config:
   ```powershell
   copy mcp_servers.example.json mcp_servers.json
   ```
2. Configure `mcp_servers.json` using `${ENV_VAR}` references for credentials (never hardcode API keys in JSON or source files):
   - **`stdio` server**: Specify `"transport": "stdio"`, an allowlisted `"command"` (e.g., `"python"` or `"npx"`), `"args"`, optional `"env"`, `"permission_mode"` (`"strict"` or `"read_only_auto"`), and optional `"allowed_tools"`, `"blocked_tools"`, or `"require_approval_tools"`.
   - **`streamable_http` / `sse` server**: Specify `"transport": "streamable_http"` (or `"sse"`) and an `https://` `"url"` (`http://localhost` / `http://127.0.0.1` is permitted only when `MCP_ALLOW_LOCALHOST_HTTP=true`).
3. Add any referenced tokens (e.g., `YOUR_SERVICE_API_KEY`) to `.env` and enable MCP in `.env`:
   ```env
   MCP_ENABLED=true
   MCP_CONFIG_PATH=mcp_servers.json
   MCP_ALLOWED_SERVERS=local_notes
   ```

### MCP Security Model

- **Default Disabled & Explicit Allowlisting**: `MCP_ENABLED` defaults to `false`. Even when enabled, only servers listed in `MCP_ALLOWED_SERVERS` (or `"allowed_servers"` in JSON) and passing `stdio`/URL validation are connected.
- **Permission Policies**:
  - `"strict"` (safe default): every MCP tool invocation requires explicit user approval unless listed in `"allowed_tools"`.
  - `"read_only_auto"`: auto-allows tools only when MCP `ToolAnnotations` explicitly advertise `read_only_hint=True`, `destructive_hint` is not `True`, and `open_world_hint` is not `True`; destructive, write, or unannotated tools require explicit UI approval, and `"blocked_tools"` are excluded from LLM tool binding entirely.
- **Signed UI Approvals**: Approval-required MCP tools (`mcp__*`) pause execution and present the exact tool name, `server_id`, and arguments in the Streamlit approval banner. Clicking approve issues a single-use HMAC-signed grant bound to `tool_call_id`, `args_hash`, `owner_id`, and `thread_id`.
- **Untrusted Data & Taint Propagation**: MCP tool descriptions are redacted and delimited (`[UNTRUSTED MCP DESCRIPTION ...]`), and outputs are wrapped in `<mcp_tool_result ... untrusted_data="true">`. Prompt-injection directives or anomalies in MCP results activate session taint (`web_injection_detected`), blocking subsequent autonomous tool calls.

### Streamlit Management & Example Workflow

- In the Streamlit sidebar under **MCP Tools & Servers**, inspect overall MCP status, connected/blocked/disconnected servers, permission badges (`allow`, `approval`, `deny`), server errors, and secrets-free tool lists. Toggle servers on/off or click **Refresh MCP** to reconnect and rebuild the LangGraph workflow.
- **Example multi-tool + approval flow**: Ask *"Calculate 10+5, look up ticket TK-100, and delete TK-100"*. Safe `calculator` and read-only `mcp__helpdesk__lookup_ticket` run automatically, while destructive `mcp__helpdesk__delete_ticket` pauses for your explicit **Approve** / **Deny** click in the UI before executing and persisting cleanly to SQLite.

### MCP Limitations

- **OS Process Trust for `stdio`**: Local `stdio` MCP servers execute as child processes under the Streamlit/backend OS user; isolate sensitive servers externally (containers or dedicated low-privilege accounts) when connecting third-party code.
- **No Unconfigured Auto-Discovery**: Servers must be declared in `MCP_CONFIG_PATH` or `MCP_SERVERS_JSON` and allowlisted before tools are exposed.
- **Live External Servers Require Credentials/Network**: Deterministic test suites verify protocol round-trips over local `stdio` using the official MCP SDK, while remote HTTPS servers depend on external availability and network tokens.

---

## Running Tests

```powershell
# Deterministic suite (unit + security + RAG + session auth + MCP)
pytest -m "not live" -v

# Focused suites
pytest tests/test_mcp.py -v
pytest tests/test_security.py -v
pytest tests/test_session_auth.py -v
```

> **Verification Scope Note:** Deterministic tests run offline with mocked LLMs, DuckDuckGo stubs, temporary SQLite/ChromaDB directories, and local `stdio` MCP SDK round-trips. External live API/network checks (`pytest -m live -v`: Gemini API, DuckDuckGo web search, online HuggingFace downloads, and remote HTTPS MCP servers) require network access and valid API credentials before declaring full production deployment readiness.
