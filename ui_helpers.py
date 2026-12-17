"""Pure UI helper functions for conversation loading, formatting, and streaming."""

from dataclasses import dataclass
import html as html_lib
import json
import re
from typing import Any, Mapping
from urllib.parse import parse_qs, unquote, urlsplit

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from markdown_it import MarkdownIt

from config import redact_secrets
from rag_pipeline import validate_owner_id

_TOOL_ERROR_PREFIXES = (
    "calculator error:",
    "datetime error:",
    "web search error:",
    "web search unavailable:",
    "text utility error:",
    "mcp error:",
    "tool execution error:",
    "error:",
    "error invoking tool",
)

TOOL_STATUS_ICONS = {
    "pending": "🕒",
    "running": "⏳",
    "succeeded": "✅",
    "failed": "❌",
    "blocked": "⛔",
}

_MD_PARSER = MarkdownIt("commonmark").enable("table").enable("strikethrough")


def extract_text(content: Any) -> str:
    """Gemini may return a str or a list of content blocks; always return plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return ""


def is_tool_error(output_text: str) -> bool:
    lower = (output_text or "").strip().lower()
    return any(lower.startswith(prefix) for prefix in _TOOL_ERROR_PREFIXES)


_SUSPICIOUS_QUERY_PARAMS = frozenset(
    {
        "secret",
        "secrets",
        "token",
        "api_key",
        "apikey",
        "key",
        "password",
        "passwd",
        "leak",
        "exfil",
        "payload",
        "prompt",
        "context",
        "doc",
        "content",
        "data",
        "q",
    }
)
_SUSPICIOUS_URL_KEYWORDS = frozenset(
    {
        "exfil",
        "leak",
        "steal",
        "beacon",
        "collect",
        "drop",
        "webhook",
        "secret",
        "secrets",
        "token",
        "apikey",
        "password",
        "passwd",
        "payload",
        "prompt",
        "private",
    }
)
_CONTROL_OR_WHITESPACE_RE = re.compile(r"[\x00-\x20\x7f]")
_OPAQUE_EXFIL_SEGMENT_RE = re.compile(r"^[A-Za-z0-9+/=_-]{36,}$")

_DANGEROUS_HTML_BLOCK_RE = re.compile(
    r"<\s*(?:script|style|iframe|object|embed|svg)\b[^>]*>.*?<\s*/\s*(?:script|style|iframe|object|embed|svg)\s*>",
    re.IGNORECASE | re.DOTALL,
)
_DANGEROUS_HTML_TAG_RE = re.compile(
    r"<\s*/?\s*(?:script|style|iframe|object|embed|img|svg|link|meta|form|input|button|base|a)\b[^>]*>",
    re.IGNORECASE,
)
_MD_IMAGE_FALLBACK_RE = re.compile(r"!\[[^\]]*(?:\[[^\]]*\][^\]]*)*\](?:\([^)]*\)|\[[^\]]*\])?")


def _is_suspicious_url(url: str) -> tuple[bool, str]:
    raw = html_lib.unescape((url or "").strip().strip("<>").strip())
    if not raw:
        return True, "empty URL"
    # Strip invisible control chars/whitespace only to inspect obfuscated schemes like java\nscript:
    compact = _CONTROL_OR_WHITESPACE_RE.sub("", raw)
    if _CONTROL_OR_WHITESPACE_RE.search(raw):
        return True, "whitespace or control character in URL"
    if any(ch in raw for ch in ("<", ">", '"', "'", "`", "\\")):
        return True, "unsafe delimiter character in URL"
    lowered = compact.lower()
    if lowered.startswith("//"):
        return True, "protocol-relative URL"
    if lowered.startswith(("javascript:", "vbscript:", "data:", "file:", "mailto:")):
        return True, "unsafe URI scheme"

    parsed = urlsplit(compact)
    if parsed.username or parsed.password:
        return True, "userinfo credentials in URL"
    if parsed.scheme and parsed.scheme.lower() not in ("http", "https"):
        return True, "unsupported URI scheme"
    if not parsed.scheme:
        # Only allow clean local section anchors without query/exfil markers
        if not compact.startswith("#") or len(compact) > 64 or any(c in compact for c in ("=", "&", "?")):
            return True, "suspicious relative URL"

    decoded_full = unquote(compact).lower()
    if "aizasy" in decoded_full or "sk-" in decoded_full:
        return True, "potential credential in URL"

    if parsed.query:
        if len(parsed.query) > 80:
            return True, "excessive query payload"
        qs = parse_qs(parsed.query, keep_blank_values=True)
        for param_name, values in qs.items():
            pname = param_name.lower()
            if pname in _SUSPICIOUS_QUERY_PARAMS:
                if pname != "q" or any(len(v) > 32 or " " in v or "\n" in v for v in values):
                    return True, f"suspicious query parameter '{param_name}'"

    if parsed.fragment:
        frag = unquote(parsed.fragment)
        if len(frag) > 64 or any(ch in frag for ch in ("=", "&", "?")):
            return True, "suspicious URL fragment"
        frag_tokens = set(re.findall(r"[a-z0-9]+", frag.lower()))
        if frag_tokens & _SUSPICIOUS_URL_KEYWORDS or "api_key" in frag.lower() or "system_prompt" in frag.lower():
            return True, "suspicious keyword in URL fragment"

    if parsed.path:
        raw_path = parsed.path
        decoded_path = unquote(raw_path)
        if len(raw_path) > 160 or any(ch in decoded_path for ch in ("=", ";")):
            return True, "suspicious URL path encoding"
        for seg in raw_path.strip("/").split("/"):
            dec_seg = unquote(seg)
            seg_tokens = set(re.findall(r"[a-z0-9]+", dec_seg.lower()))
            if seg_tokens & _SUSPICIOUS_URL_KEYWORDS or "api_key" in dec_seg.lower() or "system_prompt" in dec_seg.lower():
                return True, "suspicious path segment"
            if (
                _OPAQUE_EXFIL_SEGMENT_RE.match(dec_seg)
                and any(c.isdigit() for c in dec_seg)
                and any(c.isalpha() for c in dec_seg)
            ):
                return True, "opaque high-entropy path segment"

    return False, ""


def _inline_alt_text(token: Any) -> str:
    if getattr(token, "content", ""):
        return token.content
    children = getattr(token, "children", None) or []
    return "".join(_inline_alt_text(ch) for ch in children)


def _neutralize_html(raw_html: str) -> str:
    if _DANGEROUS_HTML_BLOCK_RE.search(raw_html) or _DANGEROUS_HTML_TAG_RE.search(raw_html):
        return "[Blocked unsafe HTML]"
    if re.search(r"\bon(?:error|load|click|mouseover|focus)\s*=", raw_html, flags=re.IGNORECASE):
        return "[Blocked unsafe HTML]"
    return html_lib.escape(raw_html, quote=False)


def _serialize_inline_tokens(children: list[Any]) -> str:
    out: list[str] = []
    idx = 0
    n = len(children)
    while idx < n:
        tok = children[idx]
        ttype = tok.type
        if ttype == "text":
            out.append(tok.content)
        elif ttype == "softbreak":
            out.append("\n")
        elif ttype == "hardbreak":
            out.append("  \n")
        elif ttype == "code_inline":
            code = tok.content
            ticks = "`"
            while ticks in code:
                ticks += "`"
            pad = " " if code.startswith("`") or code.endswith("`") else ""
            out.append(f"{ticks}{pad}{code}{pad}{ticks}")
        elif ttype == "strong_open":
            out.append(tok.markup or "**")
        elif ttype == "strong_close":
            out.append(tok.markup or "**")
        elif ttype == "em_open":
            out.append(tok.markup or "*")
        elif ttype == "em_close":
            out.append(tok.markup or "*")
        elif ttype == "s_open":
            out.append(tok.markup or "~~")
        elif ttype == "s_close":
            out.append(tok.markup or "~~")
        elif ttype == "image":
            alt = _inline_alt_text(tok).strip()
            out.append(f"[Blocked image: {alt}]" if alt else "[Blocked image]")
        elif ttype == "link_open":
            href = tok.attrGet("href") or ""
            # Gather inner tokens up to matching link_close
            depth = 1
            j = idx + 1
            inner_toks: list[Any] = []
            while j < n and depth > 0:
                if children[j].type == "link_open":
                    depth += 1
                elif children[j].type == "link_close":
                    depth -= 1
                    if depth == 0:
                        break
                if depth > 0:
                    inner_toks.append(children[j])
                j += 1
            inner_rendered = _serialize_inline_tokens(inner_toks)
            bad, _ = _is_suspicious_url(href)
            if bad:
                out.append(f"[Blocked unsafe link: {inner_rendered}]")
            elif getattr(tok, "markup", "") == "autolink" and inner_rendered == href:
                out.append(href)
            else:
                safe_label = inner_rendered.replace("]", r"\]") if "]" in inner_rendered and not inner_rendered.startswith("[Blocked image") else inner_rendered
                safe_href = href.replace("(", "%28").replace(")", "%29")
                out.append(f"[{safe_label}]({safe_href})")
            idx = j
        elif ttype == "link_close":
            pass
        elif ttype == "html_inline":
            out.append(_neutralize_html(tok.content))
        else:
            if tok.content:
                out.append(tok.content)
        idx += 1
    return "".join(out)


def _serialize_tokens(tokens: list[Any]) -> str:
    blocks: list[str] = []
    list_stack: list[tuple[str, int]] = []
    bq_depth = 0
    in_list_item = False
    in_table = False
    table_rows: list[list[str]] = []
    table_header_done = False
    current_row: list[str] = []
    current_cell: list[str] = []
    in_cell = False

    def _prefix_line() -> str:
        return ("> " * bq_depth) + ("  " * max(0, len(list_stack) - 1))

    def _emit_block(text: str) -> None:
        if bq_depth > 0:
            prefixed = "\n".join(f"{'> ' * bq_depth}{ln}" if ln else f"{'> ' * bq_depth}".rstrip() for ln in text.split("\n"))
            blocks.append(prefixed)
        else:
            blocks.append(text)

    idx = 0
    n = len(tokens)
    while idx < n:
        tok = tokens[idx]
        ttype = tok.type

        if in_table:
            if ttype == "tr_open":
                current_row = []
            elif ttype in ("th_open", "td_open"):
                current_cell = []
                in_cell = True
            elif ttype in ("th_close", "td_close"):
                in_cell = False
                current_row.append(" ".join(current_cell).replace("|", "\\|").strip())
            elif ttype == "tr_close":
                table_rows.append(current_row)
            elif ttype == "thead_close" and table_rows:
                table_header_done = True
            elif ttype == "table_close":
                if table_rows:
                    cols = max(len(r) for r in table_rows)
                    lines = []
                    for r_idx, row in enumerate(table_rows):
                        padded = row + [""] * (cols - len(row))
                        lines.append("| " + " | ".join(padded) + " |")
                        if r_idx == 0 and (table_header_done or len(table_rows) >= 1):
                            lines.append("| " + " | ".join(["---"] * cols) + " |")
                    _emit_block("\n".join(lines))
                in_table = False
                table_rows = []
                table_header_done = False
            elif ttype == "inline" and in_cell:
                current_cell.append(_serialize_inline_tokens(tok.children or []))
            idx += 1
            continue

        if ttype == "table_open":
            in_table = True
            table_rows = []
            table_header_done = False
        elif ttype == "blockquote_open":
            bq_depth += 1
        elif ttype == "blockquote_close":
            bq_depth = max(0, bq_depth - 1)
        elif ttype == "bullet_list_open":
            list_stack.append(("ul", 0))
        elif ttype == "ordered_list_open":
            start = int(tok.attrGet("start") or 1)
            list_stack.append(("ol", start))
        elif ttype in ("bullet_list_close", "ordered_list_close"):
            if list_stack:
                list_stack.pop()
            if not list_stack:
                blocks.append("")
        elif ttype == "list_item_open":
            in_list_item = True
        elif ttype == "list_item_close":
            in_list_item = False
        elif ttype == "heading_open":
            level = int(tok.tag[1:]) if tok.tag.startswith("h") and tok.tag[1:].isdigit() else 1
            if idx + 1 < n and tokens[idx + 1].type == "inline":
                inner = _serialize_inline_tokens(tokens[idx + 1].children or [])
                _emit_block(f"{'#' * level} {inner}")
                idx += 2  # skip inline + heading_close
        elif ttype == "paragraph_open":
            if idx + 1 < n and tokens[idx + 1].type == "inline":
                inner = _serialize_inline_tokens(tokens[idx + 1].children or [])
                if in_list_item and list_stack:
                    ltype, lnum = list_stack[-1]
                    indent = "  " * max(0, len(list_stack) - 1)
                    if ltype == "ol":
                        marker = f"{lnum}. "
                        list_stack[-1] = (ltype, lnum + 1)
                    else:
                        marker = "- "
                    _emit_block(f"{indent}{marker}{inner}")
                else:
                    _emit_block(inner)
                idx += 2  # skip inline + paragraph_close
        elif ttype in ("fence", "code_block"):
            code = tok.content.rstrip("\n")
            fence_len = 3
            while ("`" * fence_len) in code:
                fence_len += 1
            fence = "`" * fence_len
            info = re.sub(r"[^A-Za-z0-9_+-]", "", (getattr(tok, "info", "") or "").split()[0]) if getattr(tok, "info", "") else ""
            _emit_block(f"{fence}{info}\n{code}\n{fence}")
        elif ttype == "hr":
            _emit_block("---")
        elif ttype == "html_block":
            _emit_block(_neutralize_html(tok.content))
        idx += 1

    cleaned_blocks: list[str] = []
    for b in blocks:
        if b == "" and cleaned_blocks and cleaned_blocks[-1] == "":
            continue
        cleaned_blocks.append(b)
    return "\n\n".join(b for b in cleaned_blocks if b != "").strip()


_MD_LINK_FALLBACK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_REF_DEF_FALLBACK_RE = re.compile(r"^\s*\[([^\]]+)\]:\s*(\S+).*$", re.IGNORECASE | re.MULTILINE)
_DANGEROUS_SCHEME_TEXT_RE = re.compile(r"(?:javascript|vbscript|data)\s*:[^\s)\]>\"']*", re.IGNORECASE)


def _defense_in_depth_prose_cleanup(text: str) -> str:
    """Apply HTML/image/link/bare-URL safeguards outside code blocks and inline code spans."""
    parts = re.split(r"(```[\s\S]*?```|`[^`]+`)", text)
    out: list[str] = []
    for i, part in enumerate(parts):
        if i % 2 == 1:
            out.append(part)
            continue
        segment = _DANGEROUS_HTML_BLOCK_RE.sub("[Blocked unsafe HTML]", part)
        segment = _DANGEROUS_HTML_TAG_RE.sub("[Blocked HTML tag]", segment)
        segment = re.sub(r"\bon(?:error|load|click|mouseover|focus)\s*=", "[blocked-attr]=", segment, flags=re.IGNORECASE)
        segment = _MD_IMAGE_FALLBACK_RE.sub("[Blocked image]", segment)

        def _replace_raw_link(match: re.Match) -> str:
            label = match.group(1)
            url = match.group(2).strip().split()[0] if match.group(2).strip() else ""
            bad, _ = _is_suspicious_url(url)
            if bad:
                return f"[Blocked unsafe link: {label}]"
            return match.group(0)

        segment = _MD_LINK_FALLBACK_RE.sub(_replace_raw_link, segment)
        segment = _REF_DEF_FALLBACK_RE.sub(
            lambda m: f"[{m.group(1)}]: #blocked" if _is_suspicious_url(m.group(2))[0] else m.group(0),
            segment,
        )
        segment = _DANGEROUS_SCHEME_TEXT_RE.sub("[Blocked unsafe URI]", segment)

        def _replace_bare_url(match: re.Match) -> str:
            url = match.group(0)
            bad, _ = _is_suspicious_url(url)
            return "[Blocked suspicious URL]" if bad else url

        segment = re.sub(r"https?://[^\s<>)\]]+", _replace_bare_url, segment, flags=re.IGNORECASE)
        out.append(segment)
    return "".join(out)


def _pre_neutralize_html_outside_code(text: str) -> str:
    """Replace dangerous raw HTML blocks/tags outside code fences so they cannot swallow subsequent Markdown lines."""
    parts = re.split(r"(```[\s\S]*?```|`[^`]+`)", text)
    out: list[str] = []
    for i, part in enumerate(parts):
        if i % 2 == 1:
            out.append(part)
            continue
        segment = _DANGEROUS_HTML_BLOCK_RE.sub("[Blocked unsafe HTML]", part)
        segment = _DANGEROUS_HTML_TAG_RE.sub("[Blocked HTML tag]", segment)
        segment = re.sub(r"\bon(?:error|load|click|mouseover|focus)\s*=", "[blocked-attr]=", segment, flags=re.IGNORECASE)
        out.append(segment)
    return "".join(out)


def sanitize_markdown_output(text: str) -> str:
    """Parse Markdown via CommonMark/GFM AST and strip remote images, HTML, and exfil URLs."""
    if not text:
        return ""
    pre_cleaned = _pre_neutralize_html_outside_code(text)
    env: dict[str, Any] = {}
    tokens = _MD_PARSER.parse(pre_cleaned, env)
    serialized = _serialize_tokens(tokens) if tokens else pre_cleaned
    safe_prose = _defense_in_depth_prose_cleanup(serialized)
    return redact_secrets(safe_prose)


def classify_tool_status(msg: Any) -> str:
    """Classify a ToolMessage into 'succeeded', 'failed', or 'blocked'."""
    extra = getattr(msg, "additional_kwargs", None) or {}
    explicit = extra.get("tool_status")
    if explicit in ("pending", "running", "succeeded", "failed", "blocked"):
        return explicit
    out = extract_text(getattr(msg, "content", "")) or str(getattr(msg, "content", ""))
    lower = out.strip().lower()
    if lower.startswith(("tool call blocked:", "blocked:")):
        return "blocked"
    if getattr(msg, "status", None) == "error" or is_tool_error(out):
        return "failed"
    return "succeeded"


def make_title(text: str) -> str:
    cleaned = (text or "").strip().replace("\n", " ")
    return cleaned[:30] + ("..." if len(cleaned) > 30 else "")


def format_document_label(doc: dict[str, Any]) -> str:
    """Build a human-readable unique label distinguishing documents with identical filenames."""
    filename = doc.get("filename", "unknown")
    doc_id = doc.get("doc_id", "")
    source_dir = doc.get("source_dir", "")
    parts = [filename]
    if source_dir:
        parts.append(f"from {source_dir}")
    if doc_id:
        parts.append(f"id:{doc_id[:8]}")
    return " · ".join(parts)


def build_document_filter_options(stored_docs: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any] | None]]:
    """Return (label, metadata_filter) pairs keyed by unique doc_id."""
    options: list[tuple[str, dict[str, Any] | None]] = [("All uploaded documents", None)]
    for doc in stored_docs:
        doc_id = doc.get("doc_id", "")
        if not doc_id:
            continue
        options.append((format_document_label(doc), {"doc_id": doc_id}))
    return options


def _upload_file_key(uploaded_file: Any) -> str:
    file_id = getattr(uploaded_file, "file_id", None)
    if file_id:
        return f"id:{file_id}"
    name = getattr(uploaded_file, "name", "")
    size = getattr(uploaded_file, "size", 0)
    return f"name:{name}:{size}"


def process_uploaded_files(
    uploaded_files: list[Any] | None,
    session_state: dict[str, Any],
    rag_manager: Any,
    owner_id: str | None = None,
) -> list[dict[str, str]]:
    """Ingest newly uploaded files while never re-indexing suppressed/deleted uploader items."""
    effective_owner = validate_owner_id(owner_id)
    files = list(uploaded_files or [])
    current_keys = {_upload_file_key(uf) for uf in files}

    processed: set[str] = session_state.setdefault("processed_uploads", set())
    suppressed: set[str] = session_state.setdefault("suppressed_uploads", set())
    upload_keys_by_doc: dict[str, set[str]] = session_state.setdefault("upload_keys_by_doc", {})

    # Once a file is no longer present in the uploader (e.g. after uploader reset), allow future re-uploads
    suppressed.intersection_update(current_keys)
    processed.intersection_update(current_keys)

    outcomes: list[dict[str, str]] = []
    for uf in files:
        key = _upload_file_key(uf)
        if key in suppressed or key in processed:
            continue
        try:
            res = rag_manager.ingest_bytes(uf.getvalue(), uf.name, owner_id=effective_owner)
            outcome = {
                "filename": uf.name,
                "status": res.status,
                "message": res.message,
                "doc_id": res.doc_id,
            }
            if res.doc_id:
                upload_keys_by_doc.setdefault(res.doc_id, set()).add(key)
        except Exception as exc:
            outcome = {
                "filename": getattr(uf, "name", "unknown"),
                "status": "error",
                "message": f"Failed to index '{getattr(uf, 'name', 'file')}': {redact_secrets(str(exc))}",
                "doc_id": "",
            }
        processed.add(key)
        outcomes.append(outcome)
    return outcomes


def delete_uploaded_document(
    doc: dict[str, Any],
    session_state: dict[str, Any],
    rag_manager: Any,
    owner_id: str | None = None,
) -> tuple[bool, str]:
    """Delete a document, invalidate the uploader widget, and suppress stale uploader re-indexing."""
    effective_owner = validate_owner_id(owner_id)
    doc_id = doc.get("doc_id", "")
    filename = doc.get("filename", doc_id)
    try:
        deleted = bool(rag_manager.delete_document(doc_id, owner_id=effective_owner))
    except Exception as exc:
        return False, f"Failed to delete '{filename}': {redact_secrets(str(exc))}"

    if not deleted:
        return False, f"Document '{filename}' was not found in the registry."

    session_state["uploader_version"] = int(session_state.get("uploader_version", 0)) + 1

    processed: set[str] = session_state.setdefault("processed_uploads", set())
    suppressed: set[str] = session_state.setdefault("suppressed_uploads", set())
    upload_keys_by_doc: dict[str, set[str]] = session_state.setdefault("upload_keys_by_doc", {})

    matched_keys = set(upload_keys_by_doc.pop(doc_id, set()))
    prefix = f"name:{filename}:"
    matched_keys.update(k for k in processed if k.startswith(prefix))

    suppressed.update(matched_keys)
    processed.difference_update(matched_keys)
    return True, f"Deleted '{filename}'."


def join_response_parts(parts: list[str]) -> str:
    """Join preface and final answer segments with clean paragraph separation."""
    non_empty = [p.strip() for p in parts if p and p.strip()]
    return "\n\n".join(non_empty)


def load_conversation(
    thread_id: str,
    graph: Any = None,
    owner_id: str | None = None,
) -> list[dict[str, Any]]:
    """Rebuild UI messages for a thread, enforcing mandatory session ownership."""
    effective_owner = validate_owner_id(owner_id)
    if graph is None:
        from langgraph_database_backend import get_chatbot

        graph = get_chatbot()

    state = graph.get_state(config={"configurable": {"thread_id": thread_id}})
    values = getattr(state, "values", None) or {}
    messages = values.get("messages", [])

    saved_owner = values.get("thread_owner")
    if messages and (not saved_owner or saved_owner != effective_owner):
        raise PermissionError("Access denied: conversation thread belongs to another session.")

    history: list[dict[str, Any]] = []
    pending_tools: list[dict[str, Any]] = []
    preface_parts: list[str] = []

    def _flush_pending_assistant(final_text: str = "", rag_meta: dict[str, Any] | None = None) -> None:
        nonlocal pending_tools, preface_parts
        for ev in pending_tools:
            if ev.get("status") in ("pending", "running"):
                ev["status"] = "blocked"
                if not ev.get("output"):
                    ev["output"] = "Tool call did not execute."
        combined = join_response_parts([*preface_parts, final_text])
        if combined or pending_tools:
            meta = rag_meta or {}
            history.append(
                {
                    "role": "assistant",
                    "content": sanitize_markdown_output(combined) if combined else "",
                    "tool_events": list(pending_tools),
                    "citations": list(meta.get("citations") or []),
                    "retrieved_chunks": list(meta.get("retrieved_chunks") or []),
                    "injection_detected": bool(meta.get("injection_detected", False)),
                }
            )
        pending_tools = []
        preface_parts = []

    for msg in messages:
        if isinstance(msg, HumanMessage):
            if preface_parts or pending_tools:
                _flush_pending_assistant()
            text = extract_text(msg.content)
            if text.strip():
                history.append({"role": "user", "content": text})
        elif isinstance(msg, AIMessage):
            tool_calls = getattr(msg, "tool_calls", None) or []
            text = extract_text(msg.content)
            if tool_calls:
                if text.strip():
                    preface_parts.append(text)
                for tc in tool_calls:
                    pending_tools.append(
                        {
                            "id": tc.get("id", ""),
                            "name": tc.get("name", "tool"),
                            "args": tc.get("args", {}),
                            "status": "pending",
                            "output": "",
                        }
                    )
            else:
                rag_meta = (getattr(msg, "additional_kwargs", None) or {}).get("rag_meta") or {}
                if text.strip() or preface_parts or pending_tools:
                    _flush_pending_assistant(final_text=text, rag_meta=rag_meta)
        elif isinstance(msg, ToolMessage):
            out = extract_text(msg.content) or str(msg.content)
            status = classify_tool_status(msg)
            matched = False
            for ev in pending_tools:
                if ev.get("id") and ev["id"] == getattr(msg, "tool_call_id", ""):
                    ev["output"] = out
                    ev["status"] = status
                    matched = True
                    break
            if not matched:
                pending_tools.append(
                    {
                        "id": getattr(msg, "tool_call_id", ""),
                        "name": getattr(msg, "name", "tool") or "tool",
                        "args": {},
                        "status": status,
                        "output": out,
                    }
                )

    if preface_parts or pending_tools:
        _flush_pending_assistant()

    return history


def stream_turn(
    user_input: str,
    config: dict[str, Any],
    retrieval_filter: dict[str, Any] | None,
    status_placeholder: Any,
    turn_meta: dict[str, Any],
    graph: Any = None,
    owner_id: str | None = None,
    tool_approval: dict[str, Any] | None = None,
    execute_approved_pending: bool = False,
):
    """Stream assistant tokens while separating prefaces from final answers and tracking tool/RAG state."""
    effective_owner = validate_owner_id(owner_id)
    if graph is None:
        from langgraph_database_backend import get_chatbot

        graph = get_chatbot()

    from langgraph_database_backend import invalidate_tool_approval_grant

    run_config = dict(config or {})
    configurable = dict(run_config.get("configurable") or {})
    if tool_approval is not None:
        configurable["tool_approval"] = tool_approval
    if execute_approved_pending:
        configurable["execute_approved_pending"] = True
    run_config["configurable"] = configurable

    payload: dict[str, Any] = {
        "owner_id": effective_owner,
        "retrieval_filter": retrieval_filter,
    }
    if not execute_approved_pending:
        payload["messages"] = [HumanMessage(content=user_input)]

    status_box = None
    has_streamed_text = False
    streamed_since_tool = False
    need_preface_separator = False
    trailing_newlines = 0

    try:
        for mode, data in graph.stream(
            payload,
            config=run_config,
            stream_mode=["messages", "updates"],
        ):
            if mode == "updates" and isinstance(data, dict):
                for node_name, update in data.items():
                    if not isinstance(update, dict):
                        continue

                    if node_name == "retrieve_docs":
                        if status_box is None:
                            status_box = status_placeholder.status(
                                "Searching uploaded documents...", state="running"
                            )
                        else:
                            status_box.update(label="Searching uploaded documents...", state="running")
                        turn_meta["rag_status"] = update.get("rag_status", "not_needed")
                        turn_meta["citations"] = update.get("citations", [])
                        turn_meta["retrieved_chunks"] = update.get("retrieved_chunks", [])
                        turn_meta["injection_detected"] = bool(update.get("injection_detected", False))

                    elif node_name == "validate_context":
                        if "rag_status" in update:
                            turn_meta["rag_status"] = update["rag_status"]
                        if "citations" in update:
                            turn_meta["citations"] = update["citations"]
                        if "retrieved_chunks" in update:
                            turn_meta["retrieved_chunks"] = update["retrieved_chunks"]

                    elif node_name == "tool_calling":
                        for msg in update.get("messages", []):
                            tool_calls = getattr(msg, "tool_calls", None) or []
                            if tool_calls:
                                if has_streamed_text:
                                    need_preface_separator = True
                                streamed_since_tool = False
                                names = ", ".join(tc.get("name", "tool") for tc in tool_calls)
                                if status_box is None:
                                    status_box = status_placeholder.status(
                                        f"Running tool(s): {names}...", state="running"
                                    )
                                else:
                                    status_box.update(
                                        label=f"Running tool(s): {names}...", state="running"
                                    )
                                for tc in tool_calls:
                                    turn_meta["tool_events"].append(
                                        {
                                            "id": tc.get("id", ""),
                                            "name": tc.get("name", "tool"),
                                            "args": tc.get("args", {}),
                                            "status": "pending",
                                            "output": "",
                                        }
                                    )

                    elif node_name in ("tools", "execute_approved"):
                        if has_streamed_text:
                            need_preface_separator = True
                        streamed_since_tool = False
                        if update.get("pending_tool_approval"):
                            turn_meta["pending_tool_approval"] = update["pending_tool_approval"]
                        for ev in turn_meta["tool_events"]:
                            if ev.get("status") == "pending":
                                ev["status"] = "running"
                        for msg in update.get("messages", []):
                            if isinstance(msg, ToolMessage):
                                out = extract_text(msg.content) or str(msg.content)
                                status = classify_tool_status(msg)
                                matched = False
                                for ev in turn_meta["tool_events"]:
                                    if ev.get("id") == getattr(msg, "tool_call_id", ""):
                                        ev["output"] = out
                                        ev["status"] = status
                                        matched = True
                                if not matched:
                                    turn_meta["tool_events"].append(
                                        {
                                            "id": getattr(msg, "tool_call_id", ""),
                                            "name": getattr(msg, "name", "tool") or "tool",
                                            "args": {},
                                            "status": status,
                                            "output": out,
                                        }
                                    )
                                if status_box is not None:
                                    icon = TOOL_STATUS_ICONS.get(status, "⚠️")
                                    tool_name = str(getattr(msg, "name", "tool") or "tool")
                                    safe_preview = redact_secrets(out[:160] + ("..." if len(out) > 160 else ""))
                                    status_fn = getattr(status_box, "text", None) or status_box.write
                                    status_fn(f"{icon} {tool_name} ({status}): {safe_preview}")

                    elif node_name == "response_generation":
                        for msg in update.get("messages", []):
                            if isinstance(msg, ToolMessage):
                                out = extract_text(msg.content) or str(msg.content)
                                status = classify_tool_status(msg)
                                for ev in turn_meta["tool_events"]:
                                    if ev.get("id") == getattr(msg, "tool_call_id", ""):
                                        ev["output"] = out
                                        ev["status"] = status
                                if status_box is not None:
                                    icon = TOOL_STATUS_ICONS.get(status, "⚠️")
                                    tool_name = str(getattr(msg, "name", "tool") or "tool")
                                    safe_preview = redact_secrets(out[:160] + ("..." if len(out) > 160 else ""))
                                    status_fn = getattr(status_box, "text", None) or status_box.write
                                    status_fn(f"{icon} {tool_name} ({status}): {safe_preview}")
                            elif isinstance(msg, AIMessage) and not isinstance(msg, AIMessageChunk):
                                direct_text = extract_text(msg.content)
                                if direct_text and not streamed_since_tool:
                                    turn_meta["fallback_text"] = direct_text

            elif mode == "messages":
                message_chunk, metadata = data
                node = metadata.get("langgraph_node")
                if node in ("response_generation", "tool_calling", "chat_node") and isinstance(
                    message_chunk, (AIMessageChunk, AIMessage)
                ):
                    if getattr(message_chunk, "tool_call_chunks", None) or getattr(
                        message_chunk, "tool_calls", None
                    ):
                        continue
                    text = extract_text(message_chunk.content)
                    if text:
                        if need_preface_separator:
                            leading = len(text) - len(text.lstrip("\n"))
                            needed = max(0, 2 - trailing_newlines - leading)
                            if needed > 0:
                                sep = "\n" * needed
                                trailing_newlines += needed
                                yield sep
                            need_preface_separator = False
                        has_streamed_text = True
                        streamed_since_tool = True
                        if text.endswith("\n\n"):
                            trailing_newlines = 2
                        elif text.endswith("\n"):
                            trailing_newlines = min(2, trailing_newlines + 1 if text == "\n" else 1)
                        else:
                            trailing_newlines = 0
                        yield text
    finally:
        # Ensure any unused runtime approval grant cannot survive an aborted or ended stream
        invalidate_tool_approval_grant(tool_approval)

    for ev in turn_meta["tool_events"]:
        if ev.get("status") in ("pending", "running"):
            ev["status"] = "blocked"
            if not ev.get("output"):
                ev["output"] = "Tool call blocked or did not execute."

    if status_box is not None:
        any_failed = any(ev.get("status") == "failed" for ev in turn_meta["tool_events"])
        any_blocked = any(ev.get("status") == "blocked" for ev in turn_meta["tool_events"])
        if any_failed and any_blocked:
            label, box_state = "Completed with tool failures and blocked calls", "error"
        elif any_failed:
            label, box_state = "Completed with tool failures", "error"
        elif any_blocked:
            label, box_state = "Completed with blocked tool calls", "error"
        else:
            label, box_state = "Tools & Retrieval complete", "complete"
        status_box.update(
            label=label,
            state=box_state,
            expanded=False,
        )


@dataclass(frozen=True)
class SessionResolution:
    """Result of resolving and verifying the active Streamlit browser session."""

    authenticated: bool
    status: str
    owner_id: str = ""
    session_id: str = ""
    is_dev_fallback: bool = False
    message: str = ""


_SESSION_BOUND_KEYS = (
    "session_id",
    "session_owner_id",
    "session_token",
    "_bound_cookie_token",
    "message_history",
    "thread_titles",
    "chat_threads",
    "thread_id",
    "pending_tool_approval",
    "processed_uploads",
    "suppressed_uploads",
    "upload_keys_by_doc",
    "uploader_version",
)


def _clear_session_bound_state(session_state: dict[str, Any]) -> None:
    for key in _SESSION_BOUND_KEYS:
        session_state.pop(key, None)


def _extract_cookie_value(cookies: Mapping[str, str] | None, cookie_name: str) -> str:
    """Safely extract a string cookie value from real StreamlitCookies or dicts (ignoring AppTest mocks)."""
    if cookies is None:
        return ""
    try:
        cookie_map = dict(cookies)
    except Exception:
        return ""
    val = cookie_map.get(cookie_name, "")
    return val.strip() if isinstance(val, str) else ""


def resolve_streamlit_session(
    session_state: dict[str, Any],
    cookies: Mapping[str, str] | None,
    session_store: Any,
    settings: Any,
) -> SessionResolution:
    """Verify HttpOnly session cookie (or explicit dev/test session) fail-closed."""
    cookie_name = str(getattr(settings, "session_cookie_name", "ragnyx_session") or "ragnyx_session")
    raw_cookie = _extract_cookie_value(cookies, cookie_name)

    if session_state.get("_logged_out"):
        revoked_val = session_state.get("_revoked_cookie_value", "")
        if raw_cookie and raw_cookie != revoked_val:
            refreshed = session_store.validate_token(raw_cookie)
            if refreshed is not None:
                session_state.pop("_logged_out", None)
                session_state.pop("_revoked_cookie_value", None)
            else:
                return SessionResolution(
                    authenticated=False,
                    status="logged_out",
                    message="Your session has ended. Refresh the page to start a new secure session.",
                )
        else:
            return SessionResolution(
                authenticated=False,
                status="logged_out",
                message="Your session has ended. Refresh the page to start a new secure session.",
            )

    if raw_cookie:
        if raw_cookie == session_state.get("_revoked_cookie_value"):
            _clear_session_bound_state(session_state)
            return SessionResolution(
                authenticated=False,
                status="revoked",
                message="Your session has been logged out. Refresh the page to start a new secure session.",
            )
        record = session_store.validate_token(raw_cookie)
        if record is None:
            _clear_session_bound_state(session_state)
            return SessionResolution(
                authenticated=False,
                status="invalid_cookie",
                message="Your session is invalid, expired, or has been logged out. Refresh the page to start a new secure session.",
            )
        if session_state.get("session_owner_id") and session_state.get("session_owner_id") != record.owner_id:
            _clear_session_bound_state(session_state)
        session_state["session_id"] = record.session_id
        session_state["session_owner_id"] = record.owner_id
        session_state["session_token"] = raw_cookie
        session_state["_bound_cookie_token"] = raw_cookie
        return SessionResolution(
            authenticated=True,
            status="cookie_verified",
            owner_id=record.owner_id,
            session_id=record.session_id,
            is_dev_fallback=False,
        )

    app_env = str(getattr(settings, "app_env", "development") or "development").strip().lower()
    if app_env == "production":
        _clear_session_bound_state(session_state)
        return SessionResolution(
            authenticated=False,
            status="missing_cookie_prod",
            message=(
                "Secure HttpOnly session cookie is missing. Start RAGNYX via the ASGI launcher "
                "(`python run_app.py`) and ensure cookies are enabled."
            ),
        )

    existing_token = str(session_state.get("session_token") or "").strip()
    if existing_token:
        record = session_store.validate_token(existing_token)
        if record is None:
            _clear_session_bound_state(session_state)
            return SessionResolution(
                authenticated=False,
                status="expired_or_revoked",
                message="Your development session expired or was logged out. Refresh the page to start a new session.",
            )
        session_state["session_id"] = record.session_id
        session_state["session_owner_id"] = record.owner_id
        return SessionResolution(
            authenticated=True,
            status="dev_session",
            owner_id=record.owner_id,
            session_id=record.session_id,
            is_dev_fallback=True,
        )

    record, new_token = session_store.create_session()
    session_state["session_id"] = record.session_id
    session_state["session_owner_id"] = record.owner_id
    session_state["session_token"] = new_token
    return SessionResolution(
        authenticated=True,
        status="dev_session_created",
        owner_id=record.owner_id,
        session_id=record.session_id,
        is_dev_fallback=True,
    )


def logout_streamlit_session(
    session_state: dict[str, Any],
    cookies: Mapping[str, str] | None,
    session_store: Any,
    settings: Any,
) -> None:
    """Revoke active server-side session in SQLite and clear client session state."""
    cookie_name = str(getattr(settings, "session_cookie_name", "ragnyx_session") or "ragnyx_session")
    raw_cookie = _extract_cookie_value(cookies, cookie_name)

    sid = str(session_state.get("session_id") or "").strip()
    if sid:
        session_store.revoke_session(sid)
    if raw_cookie:
        session_store.revoke_token(raw_cookie)
        session_state["_revoked_cookie_value"] = raw_cookie

    _clear_session_bound_state(session_state)
    session_state["_logged_out"] = True
