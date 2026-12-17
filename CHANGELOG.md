# Changelog

All notable changes to this project will be documented in this file phase by phase.

## [Phase 1] - Architecture Analysis & Planning
- Inspected repository layout, LangGraph graphs (`langgraph_backend.py`, `langgraph_database_backend.py`), Streamlit frontends (`streamlit_frontend*.py`), `.env`, and `requirements.txt`.
- Verified Python `3.13.3` compatibility with `langgraph==1.2.20`, `langchain-google-genai==4.5.0`, `ToolNode`, `tools_condition`, and dry-ran RAG/Tool/Test package resolution (`chromadb`, `langchain-chroma`, `langchain-huggingface`, `sentence-transformers`, `pypdf`, `python-docx`, `ddgs`, `pytest`).
- Identified model latency bottleneck (`gemini-3.5-flash` timeouts vs fast `gemini-3.5-flash-lite`) and latent `replied` `NameError` in `streamlit_frontend_database.py`.
- Produced the 8-phase implementation plan preserving existing stage entrypoints.

## [Phase 2] - Tools Integration
- Added `config.py` with environment-backed typed `Settings` for LLM, tools, RAG, and SQLite persistence.
- Added `chatbot_tools.py` implementing 4 `@tool` functions with Pydantic `args_schema` validation:
  - `calculator` (safe AST evaluator rejecting arbitrary code execution, division by zero, oversized exponents)
  - `datetime_tool` (`now`, `add_days`, `diff`, `day_of_week` with `zoneinfo` timezone support)
  - `web_search` (DuckDuckGo `ddgs` search with error/timeout handling and source URLs)
  - `text_utility` (custom utility tool with word/line stats, case formatting, JSON validation, email extraction)
- Added `pyproject.toml` and `tests/test_tools.py` (16 unit tests passing).

## [Phase 3 & 4] - RAG & Advanced RAG Pipeline
- Added `rag_pipeline.py` supporting `.pdf`, `.txt`, `.docx`, and `.md`/`.markdown` loaders (`PyPDFLoader`, `TextLoader`, `python-docx`).
- Implemented configurable `RecursiveCharacterTextSplitter`, cached `HuggingFaceEmbeddings`, persistent `Chroma` store (`chroma_db/`), SHA-256 duplicate detection, and document listing/deletion via `documents_registry.json`.
- Implemented metadata filtering, top-K retrieval, hybrid vector + lexical reranking, relevance thresholding, document/page source citations, missing-context detection, and prompt-injection sanitization.
- Added `tests/test_rag.py` covering loaders, chunking, duplicates, deletion, metadata filtering, citations, missing context, and prompt-injection sanitization.

## [Phase 5] - LangGraph Workflow Integration
- Extended `langgraph_database_backend.py` with `query_analysis`, `retrieve_docs`, `validate_context`, `tool_calling`, `tools` (`ToolNode`), and `response_generation` nodes.
- Added intent routing (`direct`, `tools`, `rag`, `both`) to prevent unnecessary retrieval/tool calls, `tools_condition` with `max_tool_iterations` loop protection, and empty-store grounding.
- Preserved `SqliteSaver` (`chatbot.db`), `retrieve_all_threads()`, `make_model()`, and existing `langgraph_backend.py` stage files.

## [Phase 6] - Streamlit Frontend Extension
- Extended `streamlit_frontend_database.py` with Knowledge Base sidebar (multi-file upload, indexing status, duplicate feedback, document filter, document list & delete), live tool execution indicators, source citations, and expandable Retrieved Context view.
- Fixed latent `replied` initialization bug when exceptions occur during streaming.

## [Phase 7 & 8] - Testing & Documentation
- Added `tests/conftest.py` and `tests/test_integration.py` covering tool calling, multi-tool calls, loop protection, RAG grounding, streaming, and SQLite persistence.
- Added `README.md`, `.env.example`, restored/updated `.gitignore`, and updated `requirements.txt` and `.env` (`MODEL_NAME=gemini-3.5-flash-lite`).

## [Audit Fixes] - Security, Reliability & Regression Remediation
- **Phase 1 — Chatbot Routing & Tool Loop Safety (`langgraph_database_backend.py`)**:
  - Fixed `C1`: narrowed document-intent patterns and removed eager non-tool RAG fallback so ordinary questions containing words like `file`, `report`, `policy`, or `notes` do not automatically trigger RAG.
  - Fixed `C2`: routed queries consistently through `tool_calling` with all tools bound so regex hints never block Gemini from choosing tools.
  - Fixed `H1`: cleaned up incomplete/dangling `AIMessage` tool calls in saved SQLite state via `RemoveMessage` and `_sanitize_message_history` when `max_tool_iterations` is reached, preserving valid multi-turn history.
- **Phase 2 — Calculator Bounds & RAG Concurrency (`chatbot_tools.py`, `rag_pipeline.py`)**:
  - Fixed `H2`: added AST depth/node budgets, numeric magnitude bounds (`10**308` / `1e308`), and pre-evaluation `log10` checks for exponentiation, multiplication, and division.
  - Fixed `H3`: added per-directory `RLock` + `FileLock` serialization, atomic temp-file + `os.fsync` + `os.replace` registry writes, and vector rollback on manifest persistence failure.
- **Phase 3 — RAG Quality & Prompt-Injection Isolation (`rag_pipeline.py`, `langgraph_database_backend.py`, `config.py`, `streamlit_frontend_database.py`)**:
  - Enforced vector similarity threshold (`sim_score >= threshold`), filtered stopwords from lexical overlap scoring, and normalized multi-key ChromaDB metadata filters using `$and`.
  - Restricted page citations (`page`, `page_count`) strictly to documents with genuine page metadata (PDFs), added robust text decoding (`UTF-8`, `UTF-16`, `charset_normalizer`, `CP1252`, `Latin-1`, binary rejection), upload size/chunk limits (`MAX_UPLOAD_SIZE_MB`, `MAX_CHUNKS_PER_DOCUMENT`), Unicode NFKC normalization, and filename sanitization.
  - Moved `<retrieved_context>` out of `SystemMessage` into a delimited untrusted `HumanMessage`, added tag-escape and tool-directive redaction, and blocked document-triggered unsafe tool calls when injections are flagged.
- **Phase 4 & 5 — App Formatting, Lazy Init, Dependencies & Test Suite (`ui_helpers.py`, `langgraph_database_backend.py`, `tests/`)**:
  - Extracted `ui_helpers.py` to separate tool-call prefaces from final answers during streaming and reload, and persisted per-turn RAG `citations`, `retrieved_chunks`, and `injection_detected` metadata in `AIMessage.additional_kwargs`.
  - Made backend model, RAG, and SQLite initialization lazy (via `get_*()` and `__getattr__`) so importing `langgraph_database_backend` does not require `GOOGLE_API_KEY` or open production files.
  - Isolated all tests to temporary SQLite/ChromaDB directories in `tests/conftest.py`, converted `requirements.txt` to UTF-8 runtime-only packages, separated dev dependencies into `requirements-dev.txt`, and added regression tests plus `@pytest.mark.live` integration tests in `tests/test_live.py`.

## [Session Security & ASGI Launcher] - Persistent Session Identity & Signing Secret Validation
- **Configuration & Secret Validation (`config.py`, `.env.example`)**:
  - Added `APP_ENV`, `SESSION_TTL_SECONDS`, `SESSION_ROTATION_INTERVAL_SECONDS`, `SESSION_COOKIE_NAME`, `SESSION_COOKIE_SECURE`, and `TRUST_PROXY_HEADERS` settings plus `validate_signing_secret()` / `validate_startup_config()`.
  - Enforced mandatory `SESSION_SIGNING_SECRET` (>= 32 chars, non-placeholder) in `APP_ENV=production` with actionable `ConfigurationError` messages; kept explicit dev/test behavior without silently generating production secrets.
- **SQLite Session Store & Versioned Tokens (`session_manager.py`, `langgraph_database_backend.py`)**:
  - Added `SessionStore` backed by an additive, idempotent `ragnyx_sessions` table in `SQLITE_DB_PATH` (preserving LangGraph `checkpoints` and `writes`).
  - Upgraded session tokens to versioned, expirable `v1.` HMAC-SHA256 tokens validated against both signature/expiry and SQLite session state, with atomic session rotation (`rotate_session`) and immediate revocation (`revoke_session` / `revoke_token`).
- **Thin ASGI Launcher & Streamlit Integration (`run_app.py`, `ui_helpers.py`, `streamlit_frontend_database.py`, `README.md`)**:
  - Added `run_app.py` wrapping Streamlit `1.67.0`'s `st.App` with `SessionCookieMiddleware` (issuing `HttpOnly; SameSite=Lax` cookies, `Secure` under HTTPS, WebSocket handshake validation, and `POST /auth/logout`).
  - Updated `streamlit_frontend_database.py` via `resolve_streamlit_session` / `logout_streamlit_session` to restore verified cookie sessions across page refreshes, fail closed in production without a valid cookie, and support sidebar logout.
  - Added `tests/test_session_auth.py` covering refresh persistence, token tampering/expiration, rotation/fixation, cross-user thread & document isolation, production secret failure, ASGI cookie/WebSocket/logout/lifespan, and SQLite backward compatibility.

## [Phase 5 Hardening & Remediation] - Routing, Tool Authorization & Output Safety
- **Output & Markdown Sanitization (`ui_helpers.py`, `streamlit_frontend_database.py`)**:
  - Updated streaming rendering (`_run_and_render_turn` + `stream_turn`) to stream incrementally via plain `.text()` and render Markdown only after full CommonMark AST sanitization (`sanitize_markdown_output`, `markdown-it-py`).
  - Hardened `_is_suspicious_url` and link serialization to reject unsafe delimiter characters (`< > " ' \` \\`), protocol-relative/unsafe schemes, reference-image exfiltration, and parenthesis breakouts (`%28`/`%29` encoding).
  - Rendered untrusted tool arguments/outputs inside `st.code` / `st.text`, disabled legacy prototype entry points (`langgraph_backend.py`, `streamlit_frontend*.py`) fail-closed, and added `"mcp error:"` tool-error parity.
- **Authorization, Taint & Ownership Isolation (`langgraph_database_backend.py`, `rag_pipeline.py`, `tests/test_security.py`)**:
  - Enforced mandatory fail-closed `owner_id` boundaries (removing shared `"default"` fallbacks) across `RAGManager` and LangGraph thread access (`can_access_thread`, `retrieve_all_threads`, `load_conversation`).
  - Added HMAC-signed single-use tool approval grants bound to `tool_name`, `tool_call_id`, `args_hash`, `owner_id`, mandatory `thread_id`, and `expires_at`, plus `R-01` single-grant consumption refactor before overlapping policy checks and web/MCP injection taint enforcement.
- **Empty-KB & Pasted-Text Routing (`langgraph_database_backend.py`, `tests/test_router.py`)**:
  - Separated `_PASTED_TEXT_RE`, `_GENERAL_TECH_OR_ADVICE_RE`, `_EXPLICIT_UPLOAD_MARKERS`, `_PERSONAL_UPLOAD_DOC_PATTERNS`, and `_DEMONSTRATIVE_DOC_PATTERNS` (`R-02`) so educational/format/programming/pasted-text queries reach the LLM cleanly on both empty and populated knowledge bases while explicit upload markers remain prioritized.

## [Optional MCP Integration (Pending Milestone 5 Git Review)] - Modular MCP Client, Security Policy & UI
- **MCP Client & Discovery (`ragnyx_mcp/`)**:
  - Implemented locally (`ragnyx_mcp/`: `config.py`, `client.py`, `registry.py`, `security.py`, `manager.py`), named to avoid shadowing the official `mcp==2.3.0` Python SDK, supporting `stdio`, `streamable_http`, and `sse` transports inside a dedicated background `asyncio` loop thread (`ragnyx-mcp-loop`) with timeouts and graceful disconnect cleanup. (`ragnyx_mcp/` remains held out of Git commits until separate Milestone 5 review approval; `langgraph_database_backend.py` falls back cleanly to a disabled stub when absent.)
  - Added `MCPToolRegistry` (`mcp__<server>__<tool>` namespacing with hash disambiguation, duplicate rejection, JSON Schema -> Pydantic conversion, and `jsonschema` input validation).
- **MCP Security, Configuration & Streamlit UI (`config.py`, `.env.example`, `mcp_servers.example.json`, `streamlit_frontend_database.py`, `tests/test_mcp.py`)**:
  - Kept MCP optional and disabled by default (`MCP_ENABLED=false`), added fail-closed server and `stdio` command allowlisting, HTTPS URL validation, `strict` vs `read_only_auto` permission policies, secret redaction (`repr=False`, `${ENV_VAR}` resolution), `<mcp_tool_result>` untrusted framing + taint propagation, sidebar MCP management controls, and 8 deterministic MCP tests (`tests/test_mcp.py`).
