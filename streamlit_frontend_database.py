import json
import re
import uuid
import streamlit as st

from config import ConfigurationError, get_settings, redact_secrets, validate_startup_config
from langgraph_database_backend import (
    create_tool_approval_grant,
    get_chatbot,
    get_mcp_manager,
    get_rag_manager,
    get_session_store,
    invalidate_tool_approval_grant,
    rebuild_chatbot,
    retrieve_all_threads,
)
from rag_pipeline import RegistryCorruptionError, RegistryLockTimeoutError
from ui_helpers import (
    TOOL_STATUS_ICONS,
    build_document_filter_options,
    delete_uploaded_document,
    extract_text,
    format_document_label,
    is_tool_error,
    join_response_parts,
    load_conversation,
    logout_streamlit_session,
    make_title,
    process_uploaded_files,
    resolve_streamlit_session,
    sanitize_markdown_output,
    stream_turn,
)

# **************************************** Utility Functions *************************


def generate_thread_id():
    return str(uuid.uuid4())


def add_thread(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].insert(0, thread_id)


def reset_chat():
    if not st.session_state["message_history"]:
        return
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []


def get_title(thread_id):
    cache = st.session_state["thread_titles"]
    if thread_id in cache:
        return cache[thread_id]
    owner_id = st.session_state.get("session_owner_id")
    try:
        msgs = load_conversation(thread_id, owner_id=owner_id)
    except PermissionError:
        return None
    for m in msgs:
        if m["role"] == "user":
            cache[thread_id] = make_title(m["content"])
            return cache[thread_id]
    return None


def render_tool_events(tool_events: list[dict]):
    """Render tool execution badges and expandable input/output details without raw Markdown."""
    if not tool_events:
        return
    with st.expander(f"Tools Used ({len(tool_events)})", expanded=False):
        for ev in tool_events:
            name = redact_secrets(str(ev.get("name", "tool")).replace("`", ""))
            status = str(ev.get("status", "pending")).replace("`", "")
            icon = TOOL_STATUS_ICONS.get(status, "⚠️")
            st.text(f"{icon} {name} — {status}")
            if ev.get("args"):
                try:
                    args_str = json.dumps(ev["args"], ensure_ascii=False, sort_keys=True)
                except TypeError:
                    args_str = str(ev["args"])
                st.code(redact_secrets(args_str), language="json")
            if ev.get("output"):
                safe_out = redact_secrets(str(ev["output"]))
                if status == "failed":
                    st.error(f"Tool '{name}' failed.")
                    st.code(safe_out, language="text")
                elif status == "blocked":
                    st.warning(f"Tool '{name}' was blocked by security or execution limits.")
                    st.code(safe_out, language="text")
                elif status == "succeeded":
                    st.code(safe_out, language="text")
                else:
                    st.info(f"Tool '{name}' status: {status}")
                    st.code(safe_out, language="text")


def render_rag_artifacts(
    citations: list[dict],
    retrieved_chunks: list[dict],
    injection_detected: bool = False,
):
    """Render source citations and an expandable retrieved-context section."""
    if citations:
        src_counts: dict[str, int] = {}
        for cite in citations:
            src_name = cite.get("source", "unknown")
            src_counts[src_name] = src_counts.get(src_name, 0) + 1
        formatted = []
        for cite in citations:
            src = str(cite.get("source", "unknown")).replace("`", "").replace("[", "").replace("]", "")
            page = cite.get("page")
            doc_id = cite.get("doc_id", "")
            id_tag = f" [id:{doc_id[:6]}]" if doc_id and src_counts.get(src, 0) > 1 else ""
            formatted.append(
                f"`{src}{id_tag}` (p. {page})" if page is not None else f"`{src}{id_tag}`"
            )
        st.caption("Sources: " + ", ".join(formatted))

    if injection_detected:
        st.warning(
            "Potential prompt-injection instructions detected inside retrieved document text were sanitized."
        )

    if retrieved_chunks:
        with st.expander(f"Retrieved Context ({len(retrieved_chunks)} chunks)", expanded=False):
            for idx, chunk in enumerate(retrieved_chunks, start=1):
                src = str(chunk.get("source", "unknown")).replace("`", "")
                page = chunk.get("page")
                score = chunk.get("rerank_score", chunk.get("score", 0.0))
                page_txt = f" | Page {page}" if page is not None else ""
                st.text(f"{idx}. {src}{page_txt} (relevance: {score:.2f})")
                if chunk.get("injection_flagged"):
                    st.caption("⚠️ Sanitized suspicious directive in this chunk.")
                st.text(chunk.get("content", ""))


# **************************************** Session Setup ******************************

try:
    _APP_SETTINGS = validate_startup_config(get_settings())
except ConfigurationError as cfg_exc:
    st.error(redact_secrets(str(cfg_exc)))
    st.stop()

session_store = get_session_store(_APP_SETTINGS)
_st_cookies = getattr(getattr(st, "context", None), "cookies", None)
_session_res = resolve_streamlit_session(
    st.session_state,
    _st_cookies,
    session_store,
    _APP_SETTINGS,
)
if not _session_res.authenticated:
    if _session_res.status == "logged_out":
        st.info(_session_res.message)
    else:
        st.error(_session_res.message)
    st.stop()

CURRENT_OWNER_ID = _session_res.owner_id

rag_manager = get_rag_manager()
mcp_manager = get_mcp_manager()
chatbot = get_chatbot()

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_titles" not in st.session_state:
    st.session_state["thread_titles"] = {}

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads(owner_id=CURRENT_OWNER_ID)

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "pending_tool_approval" not in st.session_state:
    st.session_state["pending_tool_approval"] = None

if "processed_uploads" not in st.session_state:
    st.session_state["processed_uploads"] = set()

if "suppressed_uploads" not in st.session_state:
    st.session_state["suppressed_uploads"] = set()

if "upload_keys_by_doc" not in st.session_state:
    st.session_state["upload_keys_by_doc"] = {}

if "uploader_version" not in st.session_state:
    st.session_state["uploader_version"] = 0

add_thread(st.session_state["thread_id"])


# **************************************** Sidebar UI *********************************

st.sidebar.title("LangGraph Chatbot")

if _session_res.is_dev_fallback and _APP_SETTINGS.app_env == "development":
    st.sidebar.caption(
        "Dev mode (`streamlit run`): session will not persist across refresh. "
        "Use `python run_app.py` for persistent HttpOnly cookie sessions."
    )

nav_col1, nav_col2 = st.sidebar.columns(2)
if nav_col1.button("New Chat", use_container_width=True):
    reset_chat()
    st.rerun()
if nav_col2.button("Log Out", key="logout_session_btn", use_container_width=True):
    logout_streamlit_session(st.session_state, _st_cookies, session_store, _APP_SETTINGS)
    st.rerun()

# ---------- RAG Document Management ----------
st.sidebar.divider()
st.sidebar.header("Knowledge Base (RAG)")

uploaded_files = st.sidebar.file_uploader(
    "Upload documents",
    type=["pdf", "txt", "docx", "md", "markdown"],
    accept_multiple_files=True,
    key=f"rag_uploader_{st.session_state['uploader_version']}",
    help="Upload PDF, TXT, DOCX, or Markdown files for grounded Q&A.",
)

for res in process_uploaded_files(
    uploaded_files, st.session_state, rag_manager, owner_id=CURRENT_OWNER_ID
):
    status = res["status"]
    msg = res["message"]
    if status == "ingested":
        st.sidebar.success(msg)
    elif status == "duplicate":
        st.sidebar.info(msg)
    else:
        st.sidebar.error(msg)

stored_docs = []
registry_error = None
try:
    stored_docs = rag_manager.list_documents(owner_id=CURRENT_OWNER_ID)
except (RegistryCorruptionError, RegistryLockTimeoutError, Exception) as exc:
    registry_error = redact_secrets(str(exc))
    registry_exc = exc
else:
    registry_exc = None

retrieval_filter = None

if registry_error is not None:
    st.sidebar.error(f"Knowledge Base error: {registry_error}")
    if isinstance(registry_exc, RegistryCorruptionError):
        if st.sidebar.button("Recover Registry from ChromaDB", use_container_width=True):
            try:
                summary = rag_manager.reconcile_registry(owner_id=CURRENT_OWNER_ID)
                st.sidebar.success(
                    f"Recovered {summary['recovered_count']} document(s) from ChromaDB."
                )
                st.rerun()
            except Exception as rec_exc:
                st.sidebar.error(f"Recovery failed: {redact_secrets(str(rec_exc))}")
elif stored_docs:
    filter_options = build_document_filter_options(stored_docs)
    option_labels = [label for label, _ in filter_options]
    selected_label = st.sidebar.selectbox("Filter retrieval by document", option_labels)
    retrieval_filter = dict(filter_options)[selected_label]

    st.sidebar.caption(f"Uploaded documents ({len(stored_docs)})")
    for doc in stored_docs:
        col1, col2 = st.sidebar.columns([4, 1])
        safe_fn = re.sub(r"[`\[\]\*_\r\n]", "", str(doc.get("filename", "")))
        safe_dir = re.sub(r"[`\[\]\*_\r\n]", "", str(doc.get("source_dir", "")))
        page_badge = f" · `{doc['page_count']} p.`" if doc.get("page_count", 0) > 0 else ""
        dir_badge = f" · `{safe_dir}`" if safe_dir else ""
        id_badge = f"`id:{doc['doc_id'][:8]}`" if doc.get("doc_id") else ""
        uploaded_short = (doc.get("uploaded_at") or "")[:19].replace("T", " ")
        time_badge = f" · `{uploaded_short}`" if uploaded_short else ""
        col1.markdown(
            f"**{safe_fn}**  \n"
            f"{id_badge}{dir_badge} · `{doc['chunk_count']} chunks`{page_badge}{time_badge}"
        )
        if col2.button("🗑️", key=f"del_{doc['doc_id']}", help=f"Delete {format_document_label(doc)}"):
            ok, msg = delete_uploaded_document(
                doc, st.session_state, rag_manager, owner_id=CURRENT_OWNER_ID
            )
            if ok:
                st.rerun()
            else:
                st.sidebar.error(msg)
else:
    st.sidebar.caption("No documents uploaded yet.")

# ---------- MCP Tools & Servers ----------
st.sidebar.divider()
with st.sidebar.expander("MCP Tools & Servers", expanded=False):
    mcp_summary = mcp_manager.get_status_summary()
    if mcp_summary.get("load_error"):
        st.error(f"MCP config error: {redact_secrets(str(mcp_summary['load_error']))}")

    mcp_toggle = st.checkbox(
        "Enable MCP Integration",
        value=bool(mcp_summary.get("enabled", False)),
        key="mcp_enabled_toggle",
    )
    if mcp_toggle != bool(mcp_summary.get("enabled", False)):
        mcp_manager.set_enabled(mcp_toggle, connect_now=mcp_toggle)
        chatbot = rebuild_chatbot()
        st.rerun()

    st.caption(
        f"Status: {'Enabled' if mcp_summary['enabled'] else 'Disabled'} · "
        f"{mcp_summary['connected_count']}/{mcp_summary['server_count']} server(s) connected · "
        f"{mcp_summary['eligible_tool_count']} tool(s)"
    )
    if mcp_summary["enabled"] and mcp_summary["server_count"] > 0:
        if st.button("Refresh MCP Tools", key="mcp_refresh_btn", use_container_width=True):
            mcp_manager.refresh_tools()
            chatbot = rebuild_chatbot()
            st.rerun()

    for srv in mcp_summary.get("servers", []):
        sid = str(srv.get("server_id", ""))
        srv_status = str(srv.get("status", "disconnected"))
        st.text(f"{sid} ({srv.get('transport', '')}) — {srv_status} [{srv.get('permission_mode', 'strict')}]")
        if srv.get("error"):
            st.error(redact_secrets(str(srv["error"])))
        if mcp_summary["enabled"]:
            srv_toggle = st.checkbox(
                f"Enable {sid}",
                value=bool(srv.get("enabled", False)),
                key=f"mcp_srv_toggle_{sid}",
            )
            if srv_toggle != bool(srv.get("enabled", False)):
                mcp_manager.set_server_enabled(sid, srv_toggle, connect_now=srv_toggle)
                chatbot = rebuild_chatbot()
                st.rerun()
        for tinfo in srv.get("tools", []):
            st.text(f"  • {tinfo.get('remote_name', '')} [{tinfo.get('permission', 'require_approval')}]")

    if not mcp_summary.get("servers"):
        st.caption("No external MCP servers configured (local tools remain active).")

# ---------- Conversations ----------
st.sidebar.divider()
st.sidebar.header("My Conversations")

for tid in list(st.session_state["chat_threads"]):
    title = get_title(tid)
    if title is None:
        continue
    is_current = tid == st.session_state["thread_id"]
    if st.sidebar.button(
        title,
        key=f"thread_{tid}",
        use_container_width=True,
        type="primary" if is_current else "secondary",
    ):
        cur = st.session_state["thread_id"]
        if (
            cur != tid
            and not st.session_state["message_history"]
            and cur in st.session_state["chat_threads"]
        ):
            st.session_state["chat_threads"].remove(cur)

        st.session_state["thread_id"] = tid
        try:
            st.session_state["message_history"] = load_conversation(tid, owner_id=CURRENT_OWNER_ID)
        except PermissionError as perm_exc:
            st.sidebar.error(redact_secrets(str(perm_exc)))
            st.session_state["message_history"] = []
        st.rerun()


# **************************************** Main UI ************************************

for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            render_tool_events(message.get("tool_events", []))
        st.markdown(sanitize_markdown_output(message["content"]))
        if message["role"] == "assistant":
            render_rag_artifacts(
                message.get("citations", []),
                message.get("retrieved_chunks", []),
                message.get("injection_detected", False),
            )

def _run_and_render_turn(
    user_query: str,
    config: dict,
    retrieval_filter: dict | None,
    *,
    tool_approval: dict | None = None,
    execute_approved_pending: bool = False,
) -> bool:
    """Execute one graph turn, stream safely as plain text, and render only sanitized Markdown."""
    replied = False
    with st.chat_message("assistant"):
        try:
            status_placeholder = st.empty()
            stream_placeholder = st.empty()
            turn_meta = {
                "tool_events": [],
                "citations": [],
                "retrieved_chunks": [],
                "rag_status": "not_needed",
                "injection_detected": False,
                "pending_tool_approval": None,
                "fallback_text": "",
            }
            streamed_parts: list[str] = []
            for chunk in stream_turn(
                user_query,
                config,
                retrieval_filter,
                status_placeholder,
                turn_meta,
                graph=chatbot,
                owner_id=CURRENT_OWNER_ID,
                tool_approval=tool_approval,
                execute_approved_pending=execute_approved_pending,
            ):
                streamed_parts.append(str(chunk))
                stream_placeholder.text(redact_secrets("".join(streamed_parts)))

            combined_raw = join_response_parts(
                ["".join(streamed_parts), str(turn_meta.get("fallback_text") or "")]
            )
            safe_ai_message = sanitize_markdown_output(combined_raw)
            if safe_ai_message:
                stream_placeholder.markdown(safe_ai_message)
            else:
                stream_placeholder.empty()

            st.session_state["pending_tool_approval"] = turn_meta.get("pending_tool_approval")

            render_tool_events(turn_meta["tool_events"])
            render_rag_artifacts(
                turn_meta["citations"],
                turn_meta["retrieved_chunks"],
                turn_meta["injection_detected"],
            )

            if safe_ai_message.strip():
                st.session_state["message_history"].append(
                    {
                        "role": "assistant",
                        "content": safe_ai_message,
                        "tool_events": turn_meta["tool_events"],
                        "citations": turn_meta["citations"],
                        "retrieved_chunks": turn_meta["retrieved_chunks"],
                        "injection_detected": turn_meta["injection_detected"],
                    }
                )
                replied = True
        except Exception as e:
            st.error(f"Something went wrong: {redact_secrets(str(e))}")
        finally:
            invalidate_tool_approval_grant(tool_approval)
    return replied


pending_req = st.session_state.get("pending_tool_approval")
if isinstance(pending_req, dict):
    pending_tool_name = str(pending_req.get("tool") or "web_search")
    pending_server = str(pending_req.get("server_id") or "")
    pending_query = redact_secrets(str(pending_req.get("query") or ""))
    pending_call_id = str(pending_req.get("tool_call_id") or "")
    pending_args = dict(pending_req.get("args") or {})
    if pending_tool_name == "web_search":
        st.info(
            "Web search requires explicit approval because document context is active. "
            "Review the exact search query below before approving this single tool call."
        )
        st.text(f"Pending Web Search Query: {pending_query}")
    else:
        server_note = f" on MCP server '{pending_server}'" if pending_server else ""
        st.info(
            f"External tool '{pending_tool_name}'{server_note} requires explicit approval. "
            "Review the exact arguments below before approving this single execution."
        )
        st.text(f"Pending Tool: {pending_tool_name}{server_note}")
        st.code(redact_secrets(json.dumps(pending_args, ensure_ascii=False, sort_keys=True)), language="json")
    st.text(f"Tool Call ID: {pending_call_id}")
    approve_col, dismiss_col = st.columns(2)
    btn_label = "Approve & Execute Web Search" if pending_tool_name == "web_search" else f"Approve & Execute {pending_tool_name}"
    if approve_col.button(btn_label, key="approve_web_search_btn"):
        grant = create_tool_approval_grant(
            tool_name=pending_tool_name,
            tool_call_id=pending_call_id,
            args=pending_args,
            owner_id=CURRENT_OWNER_ID,
            thread_id=st.session_state["thread_id"],
        )
        st.session_state["pending_tool_approval"] = None
        CONFIG = {
            "configurable": {"thread_id": st.session_state["thread_id"]},
            "metadata": {"thread_id": st.session_state["thread_id"]},
            "run_name": "approved_tool_turn",
        }
        if _run_and_render_turn(
            "",
            CONFIG,
            retrieval_filter,
            tool_approval=grant,
            execute_approved_pending=True,
        ):
            st.session_state["message_history"] = load_conversation(
                st.session_state["thread_id"],
                graph=chatbot,
                owner_id=CURRENT_OWNER_ID,
            )
            st.rerun()
    if dismiss_col.button("Dismiss Pending Tool", key="dismiss_web_search_btn"):
        st.session_state["pending_tool_approval"] = None
        st.rerun()

user_input = st.chat_input("Type here")

if user_input:
    # A new user turn supersedes any prior unapproved pending request
    st.session_state["pending_tool_approval"] = None
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(sanitize_markdown_output(user_input))

    if st.session_state["thread_id"] not in st.session_state["thread_titles"]:
        st.session_state["thread_titles"][st.session_state["thread_id"]] = make_title(user_input)

    CONFIG = {
        "configurable": {"thread_id": st.session_state["thread_id"]},
        "metadata": {"thread_id": st.session_state["thread_id"]},
        "run_name": "chat_turn",
    }
    if _run_and_render_turn(user_input, CONFIG, retrieval_filter):
        st.rerun()
