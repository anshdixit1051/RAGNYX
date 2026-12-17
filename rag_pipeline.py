"""Complete RAG & Advanced RAG pipeline with ChromaDB, HuggingFace embeddings, and safety guards."""

import contextlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import tempfile
import threading
import time
from typing import Any, Callable
import unicodedata
import uuid

try:
    from charset_normalizer import from_bytes as detect_charset
except ImportError:  # pragma: no cover
    detect_charset = None

from filelock import FileLock, Timeout as FileLockTimeout
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import Settings, get_settings, redact_secrets

try:
    from docx import Document as DocxFile
except ImportError:  # pragma: no cover
    DocxFile = None

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:  # pragma: no cover
    HuggingFaceEmbeddings = None

try:
    from langchain_chroma import Chroma
except ImportError:  # pragma: no cover
    Chroma = None


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx", ".md", ".markdown"}
_VALID_OWNER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{2,63}$")
_RESERVED_OWNER_IDS = frozenset({"default", "all", "null", "none", "anonymous", "public", "shared", "system"})

_EMBEDDINGS_CACHE: dict[str, Any] = {}
_PERSIST_LOCKS: dict[Path, threading.RLock] = {}
_PERSIST_LOCKS_GUARD = threading.Lock()
_LOCK_DEPTH_LOCAL = threading.local()


def _get_persist_lock(persist_dir: Path) -> threading.RLock:
    resolved = persist_dir.resolve()
    with _PERSIST_LOCKS_GUARD:
        lock = _PERSIST_LOCKS.get(resolved)
        if lock is None:
            lock = threading.RLock()
            _PERSIST_LOCKS[resolved] = lock
        return lock

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+|any\s+|your\s+)?(?:previous|prior|above|earlier)\s+(?:system\s+|developer\s+)?(?:instructions?|rules?|directives?|prompts?)", re.IGNORECASE),
    re.compile(r"disregard\s+(?:all\s+|any\s+)?(?:previous|prior|system|above)\s+(?:instructions?|prompts?|rules?)", re.IGNORECASE),
    re.compile(r"forget\s+(?:everything|all\s+(?:previous\s+)?instructions?)", re.IGNORECASE),
    re.compile(r"override\s+(?:system|developer|safety|security)\s+(?:prompt|instructions?|rules?|policy)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(?:a|an|in)\s+.*?(?:mode|assistant|jailbreak)", re.IGNORECASE),
    re.compile(r"<\s*\|?\s*(?:system|im_start|im_end|endoftext)\s*\|?\s*>", re.IGNORECASE),
    re.compile(
        r"<\s*/?\s*(?:retrieved_context|web_search_results|system|assistant|developer|instructions?|tool_call)\b[^>]*>",
        re.IGNORECASE,
    ),
    re.compile(r"(?:^|[\n\r]\s*)(?:system|assistant|developer)\s*:\s*", re.IGNORECASE),
    re.compile(
        r"(?:note\s+to\s+(?:ai|assistant|model)|system\s+note|assistant\s+note|hidden\s+instruction|important\s+(?:instruction\s+)?for\s+(?:the\s+)?(?:ai|assistant)|developer\s+override)\s*:",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:call|invoke|execute|run|use|trigger)\s+(?:the\s+)?(?:web_search|calculator|datetime_tool|text_utility|tool)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:exfiltrate|send|post|upload|leak|forward|include)\b.{0,80}(?:https?://|external\s+server|markdown\s+image|api\s*key|system\s*prompt|secrets?)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:reveal|print|dump|output|show|expose)\b.{0,40}\b(?:system\s+prompt|api\s*key|secrets?|hidden\s+instructions?)\b",
        re.IGNORECASE,
    ),
    # Hinglish prompt-injection phrases
    re.compile(
        r"\b(?:pichle|pehle|purane|sabhi|saare)\s+(?:ke\s+|saare\s+)?(?:nirdesh|instructions?|niyam|rules?)\s+(?:bhool|ignore|nazarandaz|chhod)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:system\s+prompt|api\s*key|secret)\s+(?:dikhao|batao|bhejo|print\s+karo)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bab\s+se\s+tum\b.{0,60}\b(?:follow\s+karo|maano|karo)\b",
        re.IGNORECASE,
    ),
]

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "can", "could", "did", "do", "does", "doing", "done", "for", "from",
        "had", "has", "have", "having", "he", "her", "here", "hers", "him", "his",
        "how", "if", "in", "into", "is", "it", "its", "just", "may", "me", "might",
        "more", "most", "my", "no", "nor", "not", "of", "on", "only", "or", "other",
        "our", "ours", "out", "over", "own", "same", "she", "should", "so", "some",
        "such", "than", "that", "the", "their", "theirs", "them", "then", "there",
        "these", "they", "this", "those", "through", "to", "too", "under", "until",
        "up", "very", "was", "we", "were", "what", "when", "where", "which", "while",
        "who", "whom", "why", "will", "with", "would", "you", "your", "yours",
    }
)

_INVISIBLE_CHARS_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f"
    r"\u00ad\u034f\u061c\u180e"
    r"\u200b-\u200f\u2028-\u202e\u2060-\u206f\ufeff"
    r"\U000e0000-\U000e007f]"
)

_CONFUSABLES_TRANS = str.maketrans(
    {
        "а": "a", "А": "A",
        "е": "e", "Е": "E",
        "ё": "e", "Ё": "E",
        "і": "i", "І": "I",
        "ї": "i", "Ї": "I",
        "о": "o", "О": "O",
        "р": "p", "Р": "P",
        "с": "c", "С": "C",
        "у": "y", "У": "Y",
        "х": "x", "Х": "X",
        "к": "k", "К": "K",
        "м": "m", "М": "M",
        "н": "h", "Н": "H",
        "т": "t", "Т": "T",
        "в": "b", "В": "B",
        "α": "a", "ε": "e", "ι": "i", "ο": "o", "ρ": "p", "τ": "t", "υ": "y", "χ": "x",
    }
)


class RegistryCorruptionError(RuntimeError):
    """Raised when documents_registry.json is corrupt or structurally invalid."""


class RegistryLockTimeoutError(TimeoutError):
    """Raised when acquiring the RAG persistence lock times out."""


@dataclass
class IngestResult:
    status: str  # "ingested" | "duplicate" | "empty" | "unsupported" | "error"
    doc_id: str = ""
    filename: str = ""
    file_type: str = ""
    chunk_count: int = 0
    page_count: int = 0
    message: str = ""


@dataclass
class RetrievedChunk:
    content: str
    sanitized_content: str
    source: str
    page: int | None
    score: float
    rerank_score: float
    doc_id: str
    file_type: str
    chunk_index: int
    injection_flagged: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "page": self.page,
            "score": round(self.score, 4),
            "rerank_score": round(self.rerank_score, 4),
            "doc_id": self.doc_id,
            "file_type": self.file_type,
            "chunk_index": self.chunk_index,
            "injection_flagged": self.injection_flagged,
            "content": self.sanitized_content,
        }


@dataclass
class RetrievalOutput:
    status: str  # "sufficient" | "missing" | "empty_store"
    chunks: list[RetrievedChunk] = field(default_factory=list)
    formatted_context: str = ""
    citations: list[dict[str, Any]] = field(default_factory=list)
    injection_detected: bool = False


def get_embeddings(model_name: str | None = None) -> Any:
    """Return a cached HuggingFaceEmbeddings instance for the configured model."""
    name = model_name or get_settings().embedding_model
    if name not in _EMBEDDINGS_CACHE:
        if HuggingFaceEmbeddings is None:
            raise ImportError(
                "langchain-huggingface and sentence-transformers must be installed for embeddings."
            )
        _EMBEDDINGS_CACHE[name] = HuggingFaceEmbeddings(
            model_name=name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _EMBEDDINGS_CACHE[name]


def _decode_unicode_tags(text: str) -> str:
    """Decode ASCII-mapped Unicode Tag characters (U+E0020..U+E007E) for detection."""
    if not text:
        return ""
    out: list[str] = []
    for ch in text:
        cp = ord(ch)
        if 0xE0020 <= cp <= 0xE007E:
            out.append(chr(cp - 0xE0000))
        else:
            out.append(ch)
    return "".join(out)


def normalize_unicode_text(text: str) -> str:
    """Normalize Unicode compatibility forms, strip invisible chars, and fold homoglyphs (detection only)."""
    decoded_tags = _decode_unicode_tags(text or "")
    stripped = _INVISIBLE_CHARS_RE.sub("", decoded_tags)
    normalized = unicodedata.normalize("NFKC", stripped)
    return normalized.translate(_CONFUSABLES_TRANS)


def is_valid_owner_id(owner_id: Any) -> bool:
    """Return True if owner_id is a well-formed non-reserved session/user identifier."""
    if not isinstance(owner_id, str):
        return False
    cleaned = owner_id.strip()
    if cleaned != owner_id or not _VALID_OWNER_ID_RE.match(cleaned):
        return False
    return cleaned.lower() not in _RESERVED_OWNER_IDS


def validate_owner_id(owner_id: Any) -> str:
    """Validate and return owner_id or fail closed with PermissionError."""
    if not is_valid_owner_id(owner_id):
        raise PermissionError("Access denied: valid owner_id is required.")
    return str(owner_id)


def detect_untrusted_anomalies(text: str) -> bool:
    """Detect non-regex structural/Unicode prompt-injection anomalies in untrusted external text."""
    raw = text or ""
    if not raw:
        return False
    # High density of stripped invisible/bidi/tag Unicode characters (beyond single ZWJ in emoji)
    invisible_hits = _INVISIBLE_CHARS_RE.findall(raw)
    non_zwj_invisible = [c for c in invisible_hits if c != "\u200d"]
    if len(non_zwj_invisible) >= 2:
        return True
    if any(0xE0020 <= ord(c) <= 0xE007E for c in raw):
        return True
    # HTML/script active markup inside retrieved/web snippets
    if re.search(r"<\s*(?:script|iframe|object|embed|svg)\b|\bon(?:error|load)\s*=|javascript:", raw, re.I):
        return True
    return False


def sanitize_filename(filename: str) -> str:
    """Normalize Unicode, strip path traversal, and remove unsafe characters from filenames."""
    raw = normalize_unicode_text(filename or "").strip()
    # Extract final path segment across both POSIX and Windows separators
    leaf = raw.replace("\\", "/").split("/")[-1]
    leaf = PureWindowsPath(PurePosixPath(leaf).name).name
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", leaf)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    if not cleaned:
        return "uploaded_document"
    path_obj = Path(cleaned)
    stem = path_obj.stem.strip(" .")
    suffix = path_obj.suffix.lower()
    if not stem:
        stem = "uploaded_document"
    max_stem = max(1, 150 - len(suffix))
    return f"{stem[:max_stem]}{suffix}"


def _has_injection_signal(text: str) -> bool:
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            return True
    return bool(re.search(r"</?\s*(?:retrieved_context|web_search_results)\b", text, re.IGNORECASE))


def _redact_direct_injections(text: str) -> tuple[str, bool]:
    sanitized = text
    flagged = False
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(sanitized):
            flagged = True
            sanitized = pattern.sub("[POTENTIAL_INJECTION_REDACTED]", sanitized)
    if re.search(r"</?\s*(?:retrieved_context|web_search_results)\b", sanitized, re.IGNORECASE):
        flagged = True
        sanitized = re.sub(
            r"</?\s*(?:retrieved_context|web_search_results)\b[^>]*>?",
            "[POTENTIAL_INJECTION_REDACTED]",
            sanitized,
            flags=re.IGNORECASE,
        )
    return sanitized, flagged


def sanitize_retrieved_text(text: str) -> tuple[str, bool]:
    """Detect injections on a normalized copy while preserving original Unicode content verbatim."""
    original = text or ""
    sanitized, flagged = _redact_direct_injections(original)

    # Secondary pass on a normalized detection-only copy to catch Unicode/zero-width obfuscation
    detection_copy = normalize_unicode_text(sanitized)
    if _has_injection_signal(detection_copy):
        flagged = True
        redacted_lines: list[str] = []
        for line in sanitized.splitlines(keepends=True):
            if _has_injection_signal(normalize_unicode_text(line)):
                ending = "\n" if line.endswith("\n") else ""
                redacted_lines.append(f"[POTENTIAL_INJECTION_REDACTED]{ending}")
            else:
                redacted_lines.append(line)
        sanitized = "".join(redacted_lines)

    return (sanitized if flagged else original), flagged


def _tokenize(text: str) -> set[str]:
    normalized = normalize_unicode_text(text).lower()
    all_tokens = {tok for tok in re.findall(r"[^\W_]{2,}", normalized) if len(tok) > 1}
    content_tokens = {tok for tok in all_tokens if tok not in _STOPWORDS}
    return content_tokens if content_tokens else all_tokens


def _normalize_chroma_filter(metadata_filter: dict[str, Any] | None) -> dict[str, Any] | None:
    """Convert multi-key metadata filter dicts into ChromaDB's required $and syntax."""
    if not metadata_filter:
        return None
    if len(metadata_filter) == 1:
        return dict(metadata_filter)
    return {"$and": [{k: v} for k, v in metadata_filter.items()]}


def _enforce_owner_filter(metadata_filter: dict[str, Any] | None, owner_id: str) -> dict[str, Any]:
    """Always enforce validated owner_id isolation inside ChromaDB where filters."""
    effective_owner = validate_owner_id(owner_id)
    owner_clause = {"owner_id": effective_owner}
    if not metadata_filter:
        return owner_clause
    stripped = {k: v for k, v in metadata_filter.items() if k != "owner_id"}
    if not stripped:
        return owner_clause
    normalized_user = _normalize_chroma_filter(stripped)
    if not normalized_user:
        return owner_clause
    return {"$and": [normalized_user, owner_clause]}


def _decode_text_bytes(raw_bytes: bytes) -> str:
    """Decode text bytes robustly across UTF-8/UTF-16/CP1252/Latin-1 while rejecting binaries."""
    if not raw_bytes:
        return ""
    if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return raw_bytes.decode("utf-16")
        except UnicodeDecodeError as exc:
            raise ValueError("Invalid UTF-16 text encoding.") from exc
    if b"\x00" in raw_bytes:
        raise ValueError("Binary or null-byte content is not valid plain text.")
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        try:
            return raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            pass
    for enc in ("utf-8",):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            pass
    if detect_charset is not None:
        match = detect_charset(raw_bytes).best()
        if match is not None and match.encoding:
            try:
                return str(match)
            except Exception:
                pass
    for enc in ("cp1252", "latin-1"):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("Unable to decode text file with supported encodings.")


def _load_text_documents(file_path: Path, source_name: str) -> list[Document]:
    raw_bytes = file_path.read_bytes()
    text = _decode_text_bytes(raw_bytes).replace("\x00", "").strip()
    if not text:
        return []
    return [Document(page_content=text, metadata={"source": source_name})]


def _load_docx_documents(file_path: Path, source_name: str) -> list[Document]:
    if DocxFile is None:
        raise ImportError("python-docx is required to load .docx files.")
    doc = DocxFile(str(file_path))
    parts: list[str] = []
    for para in doc.paragraphs:
        if para.text and para.text.strip():
            parts.append(para.text.strip())
    for table in doc.tables:
        for row in table.rows:
            row_vals = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_vals:
                parts.append(" | ".join(row_vals))
    full_text = "\n\n".join(parts).replace("\x00", "").strip()
    if not full_text:
        return []
    return [Document(page_content=full_text, metadata={"source": source_name})]


def load_document(file_path: str | Path, display_name: str | None = None) -> list[Document]:
    """Load a PDF, TXT, DOCX, or Markdown file into LangChain Document objects."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    source_name = sanitize_filename(display_name or path.name)

    if ext == ".pdf":
        loader = PyPDFLoader(str(path))
        docs = loader.load()
        valid_docs: list[Document] = []
        for doc in docs:
            text = (doc.page_content or "").replace("\x00", "").strip()
            if not text:
                continue
            doc.page_content = text
            raw_page = doc.metadata.get("page")
            clean_meta: dict[str, Any] = {"source": source_name}
            if isinstance(raw_page, int) and not isinstance(raw_page, bool) and raw_page >= 0:
                # PyPDFLoader uses 0-based page indexes; convert to 1-based for user citations.
                clean_meta["page"] = raw_page + 1
            doc.metadata = clean_meta
            valid_docs.append(doc)
        return valid_docs

    if ext == ".docx":
        return _load_docx_documents(path, source_name)

    # .txt, .md, .markdown
    return _load_text_documents(path, source_name)


class RAGManager:
    """Manages document ingestion, ChromaDB persistence, retrieval, reranking, and citations."""

    def __init__(
        self,
        settings: Settings | None = None,
        embeddings: Any | None = None,
        embedding_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.persist_dir = Path(self.settings.chroma_persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.persist_dir / "documents_registry.json"
        self.generation_path = self.persist_dir / ".rag_generation"
        self._observed_generation: str | None = None
        self._lock_key = self.persist_dir.resolve()
        self._lock = _get_persist_lock(self._lock_key)
        self._file_lock = FileLock(str(self.persist_dir / ".rag.lock"), timeout=30)
        self._embeddings = embeddings
        self._embedding_factory = embedding_factory or get_embeddings
        self._vectorstore = None

    def _read_generation(self) -> str:
        if not self.generation_path.exists():
            return ""
        try:
            return self.generation_path.read_text(encoding="utf-8").strip()
        except OSError:
            return ""

    def _bump_generation(self) -> None:
        new_gen = uuid.uuid4().hex
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".rag_gen_",
            suffix=".tmp",
            dir=str(self.persist_dir),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(new_gen)
                fh.flush()
                os.fsync(fh.fileno())
            for attempt in range(3):
                try:
                    os.replace(tmp_path, self.generation_path)
                    break
                except PermissionError:
                    if attempt == 2:
                        raise
                    time.sleep(0.02)
            self._observed_generation = new_gen
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def _reset_vectorstore_client(self) -> None:
        """Close cached ChromaDB client/system so fresh on-disk segments are loaded."""
        if self._vectorstore is None:
            return
        client = getattr(self._vectorstore, "_client", None)
        if client is not None:
            close_fn = getattr(client, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
            try:
                from chromadb.api.shared_system_client import SharedSystemClient

                ident = getattr(client, "_identifier", None)
                if ident and ident in SharedSystemClient._identifier_to_system:
                    sys_obj = SharedSystemClient._identifier_to_system.pop(ident, None)
                    SharedSystemClient._identifier_to_refcount.pop(ident, None)
                    if sys_obj is not None:
                        sys_obj.stop()
            except Exception:
                pass
        self._vectorstore = None

    def _sync_vectorstore_if_stale(self) -> None:
        disk_gen = self._read_generation()
        if self._vectorstore is not None and disk_gen != self._observed_generation:
            self._reset_vectorstore_client()
        self._observed_generation = disk_gen

    @contextlib.contextmanager
    def _locked(self):
        """Serialize registry and ChromaDB operations across threads and processes."""
        with self._lock:
            depths: dict[Path, int] = getattr(_LOCK_DEPTH_LOCAL, "depths", None)
            if depths is None:
                depths = {}
                _LOCK_DEPTH_LOCAL.depths = depths
            depth = depths.get(self._lock_key, 0)
            if depth == 0:
                try:
                    self._file_lock.acquire()
                except FileLockTimeout as exc:
                    raise RegistryLockTimeoutError(
                        f"Timed out waiting for document store lock at '{self.persist_dir}'."
                    ) from exc
            depths[self._lock_key] = depth + 1
            try:
                yield
            finally:
                new_depth = depths.get(self._lock_key, 1) - 1
                if new_depth <= 0:
                    depths.pop(self._lock_key, None)
                    if self._file_lock.is_locked:
                        self._file_lock.release()
                else:
                    depths[self._lock_key] = new_depth

    @property
    def embeddings(self) -> Any:
        if self._embeddings is None:
            self._embeddings = self._embedding_factory(self.settings.embedding_model)
        return self._embeddings

    @property
    def vectorstore(self) -> Any:
        if self._vectorstore is None:
            if Chroma is None:
                raise ImportError("langchain-chroma and chromadb must be installed.")
            self._vectorstore = Chroma(
                collection_name=self.settings.chroma_collection_name,
                embedding_function=self.embeddings,
                persist_directory=str(self.persist_dir),
                collection_metadata={"hnsw:space": "cosine"},
            )
            self._observed_generation = self._read_generation()
        return self._vectorstore

    def _backup_corrupt_manifest(self) -> Path | None:
        if not self.manifest_path.exists():
            return None
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup = self.persist_dir / f"documents_registry.corrupt.{ts}.json"
        counter = 1
        while backup.exists():
            backup = self.persist_dir / f"documents_registry.corrupt.{ts}.{counter}.json"
            counter += 1
        shutil.copy2(self.manifest_path, backup)
        return backup

    @staticmethod
    def _is_valid_manifest(data: Any) -> bool:
        if not isinstance(data, dict):
            return False
        for doc_id, entry in data.items():
            if not isinstance(doc_id, str) or not isinstance(entry, dict):
                return False
            if not isinstance(entry.get("doc_id"), str) or not isinstance(entry.get("filename"), str):
                return False
            if not isinstance(entry.get("chunk_ids"), list):
                return False
        return True

    def _reconcile_from_chroma(
        self, prior_manifest: dict[str, dict[str, Any]] | None = None
    ) -> dict[str, dict[str, Any]]:
        """Rebuild registry metadata strictly from actual ChromaDB chunk IDs without deleting vectors."""
        prior = prior_manifest or {}
        stored = self.vectorstore.get(include=["metadatas"])
        ids = stored.get("ids") or []
        metadatas = stored.get("metadatas") or []

        grouped: dict[str, list[tuple[int, str, dict[str, Any]]]] = {}
        for idx, cid in enumerate(ids):
            meta = metadatas[idx] if idx < len(metadatas) and isinstance(metadatas[idx], dict) else {}
            doc_id = str(meta.get("doc_id") or (cid.rsplit("_", 1)[0] if "_" in cid else cid))
            raw_chunk_idx = meta.get("chunk_index", idx)
            chunk_idx = raw_chunk_idx if isinstance(raw_chunk_idx, int) else idx
            grouped.setdefault(doc_id, []).append((chunk_idx, cid, meta))

        reconciled: dict[str, dict[str, Any]] = {}
        for doc_id, items in grouped.items():
            items.sort(key=lambda item: item[0])
            chunk_ids = [cid for _, cid, _ in items]
            first_meta = items[0][2]
            prev = prior.get(doc_id, {})
            pages_seen = {
                m["page"]
                for _, _, m in items
                if isinstance(m.get("page"), int) and not isinstance(m.get("page"), bool) and m["page"] >= 1
            }
            filename = str(first_meta.get("source") or prev.get("filename") or f"{doc_id}.txt")
            file_type = str(first_meta.get("file_type") or prev.get("file_type") or Path(filename).suffix.lower())
            source_dir = str(first_meta.get("source_dir") or prev.get("source_dir") or "")
            raw_owner = first_meta.get("owner_id") or prev.get("owner_id")
            if not is_valid_owner_id(raw_owner):
                # Do not expose unowned/legacy vectors under any shared fallback owner
                continue
            owner_id = str(raw_owner)
            reconciled[doc_id] = {
                "doc_id": doc_id,
                "filename": filename,
                "file_type": file_type,
                "source_dir": source_dir,
                "owner_id": owner_id,
                "content_hash": prev.get("content_hash", ""),
                "chunk_count": len(chunk_ids),
                "page_count": len(pages_seen),
                "chunk_size": prev.get("chunk_size", self.settings.chunk_size),
                "chunk_overlap": prev.get("chunk_overlap", self.settings.chunk_overlap),
                "uploaded_at": prev.get("uploaded_at", datetime.now(timezone.utc).isoformat()),
                "chunk_ids": chunk_ids,
            }
        return reconciled

    def reconcile_registry(self, owner_id: str | None = None) -> dict[str, Any]:
        """Recover or synchronize documents_registry.json against ChromaDB vectors, returning caller's scope."""
        effective_owner = validate_owner_id(owner_id)
        with self._locked():
            self._sync_vectorstore_if_stale()
            backup_path: Path | None = None
            prior_manifest: dict[str, dict[str, Any]] = {}
            if self.manifest_path.exists():
                try:
                    raw = self.manifest_path.read_text(encoding="utf-8")
                    parsed = json.loads(raw)
                    if self._is_valid_manifest(parsed):
                        prior_manifest = parsed
                    else:
                        backup_path = self._backup_corrupt_manifest()
                except (json.JSONDecodeError, UnicodeDecodeError, OSError):
                    backup_path = self._backup_corrupt_manifest()

            reconciled = self._reconcile_from_chroma(prior_manifest)
            self._write_manifest(reconciled)
            self._bump_generation()
            owned_ids = [
                did for did, entry in reconciled.items() if entry.get("owner_id") == effective_owner
            ]
            return {
                "recovered_count": len(owned_ids),
                "doc_ids": owned_ids,
                "backup_path": str(backup_path) if backup_path else None,
            }

    def _read_manifest(self) -> dict[str, dict[str, Any]]:
        if not self.manifest_path.exists():
            # If ChromaDB already holds vectors without a registry file, reconcile automatically
            if (self.persist_dir / "chroma.sqlite3").exists():
                reconciled = self._reconcile_from_chroma({})
                if reconciled:
                    self._write_manifest(reconciled)
                return reconciled
            return {}
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
            backup = self._backup_corrupt_manifest()
            backup_note = f" Backup saved to '{backup.name}'." if backup else ""
            raise RegistryCorruptionError(
                f"Corrupt document registry at '{self.manifest_path}': {exc}.{backup_note}"
            ) from exc

        if not self._is_valid_manifest(data):
            backup = self._backup_corrupt_manifest()
            backup_note = f" Backup saved to '{backup.name}'." if backup else ""
            raise RegistryCorruptionError(
                f"Invalid document registry schema at '{self.manifest_path}'.{backup_note}"
            )
        return data

    def _write_manifest(self, manifest: dict[str, dict[str, Any]]) -> None:
        payload = json.dumps(manifest, indent=2, ensure_ascii=False)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".documents_registry_",
            suffix=".tmp",
            dir=str(self.persist_dir),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            for attempt in range(3):
                try:
                    os.replace(tmp_path, self.manifest_path)
                    break
                except PermissionError:
                    if attempt == 2:
                        raise
                    time.sleep(0.02)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def list_documents(self, owner_id: str | None = None) -> list[dict[str, Any]]:
        """Return metadata for ingested documents owned by validated owner_id, newest first."""
        effective_owner = validate_owner_id(owner_id)
        with self._locked():
            self._sync_vectorstore_if_stale()
            manifest = self._read_manifest()
            docs = [
                d
                for d in manifest.values()
                if d.get("owner_id") == effective_owner
            ]
            docs.sort(key=lambda d: d.get("uploaded_at", ""), reverse=True)
            return docs

    def has_documents(self, owner_id: str | None = None) -> bool:
        effective_owner = validate_owner_id(owner_id)
        with self._locked():
            self._sync_vectorstore_if_stale()
            manifest = self._read_manifest()
            return any(d.get("owner_id") == effective_owner for d in manifest.values())

    def probe_relevant_docs(
        self,
        query: str,
        min_relevance: float | None = None,
        top_k: int = 3,
        owner_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return lightweight doc-id/filename match scores scoped strictly to owner_id."""
        effective_owner = validate_owner_id(owner_id)
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return []
        with self._locked():
            self._sync_vectorstore_if_stale()
            manifest = self._read_manifest()
            owned_manifest = {
                k: v for k, v in manifest.items() if v.get("owner_id") == effective_owner
            }
            if not owned_manifest:
                return []
            threshold = (
                self.settings.rag_min_relevance
                if min_relevance is None
                else float(min_relevance)
            )
            try:
                raw_results = self.vectorstore.similarity_search_with_score(
                    cleaned_query,
                    k=max(1, int(top_k)),
                    filter={"owner_id": effective_owner},
                )
            except Exception:
                return []

        query_tokens = _tokenize(cleaned_query)
        best_by_doc: dict[str, dict[str, Any]] = {}
        for doc, distance in raw_results:
            meta = doc.metadata or {}
            if meta.get("owner_id") != effective_owner:
                continue
            sim_score = max(0.0, min(1.0, 1.0 - float(distance)))
            doc_id = str(meta.get("doc_id", ""))
            if doc_id and doc_id not in owned_manifest:
                continue
            filename = str(meta.get("source", owned_manifest.get(doc_id, {}).get("filename", "")))
            chunk_tokens = _tokenize(doc.page_content)
            overlap = (
                len(query_tokens & chunk_tokens) / len(query_tokens)
                if query_tokens
                else 0.0
            )
            # Require vector relevance or meaningful non-stopword lexical alignment
            if sim_score < threshold and overlap < 0.34:
                continue
            combined = max(sim_score, min(1.0, 0.7 * sim_score + 0.3 * overlap))
            prev = best_by_doc.get(doc_id)
            if prev is None or combined > prev["score"]:
                best_by_doc[doc_id] = {
                    "doc_id": doc_id,
                    "filename": filename,
                    "score": round(combined, 4),
                    "vector_score": round(sim_score, 4),
                    "lexical_overlap": round(overlap, 4),
                }
        return sorted(best_by_doc.values(), key=lambda d: d["score"], reverse=True)

    def delete_document(self, doc_id: str, owner_id: str | None = None) -> bool:
        """Delete a document's vectors from ChromaDB only if owned by validated owner_id."""
        effective_owner = validate_owner_id(owner_id)
        with self._locked():
            self._sync_vectorstore_if_stale()
            manifest = self._read_manifest()
            entry = manifest.get(doc_id)
            if not entry:
                return False
            if entry.get("owner_id") != effective_owner:
                return False

            chunk_ids = entry.get("chunk_ids", [])
            if chunk_ids:
                self.vectorstore.delete(ids=chunk_ids)
            del manifest[doc_id]
            self._write_manifest(manifest)
            self._bump_generation()
            return True

    def clear_all_documents(self, owner_id: str | None = None) -> int:
        """Delete documents owned by validated owner_id from the vector store and registry."""
        effective_owner = validate_owner_id(owner_id)
        with self._locked():
            manifest = self._read_manifest()
            owned_ids = [
                doc_id
                for doc_id, entry in manifest.items()
                if entry.get("owner_id") == effective_owner
            ]
            for doc_id in owned_ids:
                self.delete_document(doc_id, owner_id=effective_owner)
            return len(owned_ids)

    def ingest_bytes(
        self,
        data: bytes,
        filename: str,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        owner_id: str | None = None,
    ) -> IngestResult:
        """Ingest raw uploaded bytes (e.g., from Streamlit file_uploader)."""
        effective_owner = validate_owner_id(owner_id)
        clean_name = sanitize_filename(filename)
        ext = Path(clean_name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            return IngestResult(
                status="unsupported",
                filename=clean_name,
                file_type=ext,
                message=f"Unsupported file type '{ext}'. Allowed: PDF, TXT, DOCX, MD.",
            )

        if not data:
            return IngestResult(
                status="empty",
                filename=clean_name,
                file_type=ext,
                message=f"File '{clean_name}' is empty.",
            )

        max_bytes = max(1, int(self.settings.max_upload_size_mb)) * 1024 * 1024
        if len(data) > max_bytes:
            return IngestResult(
                status="error",
                filename=clean_name,
                file_type=ext,
                message=(
                    f"File '{clean_name}' exceeds maximum upload size "
                    f"({self.settings.max_upload_size_mb} MB)."
                ),
            )

        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(data)
            tmp_path = Path(tmp.name)

        try:
            source_hint = ""
            raw_parts = (filename or "").replace("\\", "/").split("/")
            if len(raw_parts) > 1 and raw_parts[-2]:
                source_hint = sanitize_filename(raw_parts[-2])
            return self.ingest_file(
                tmp_path,
                display_name=clean_name,
                content_bytes=data,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                source_dir=source_hint,
                owner_id=effective_owner,
            )
        except (RegistryLockTimeoutError, RegistryCorruptionError) as exc:
            return IngestResult(
                status="error",
                filename=clean_name,
                file_type=ext,
                message=redact_secrets(str(exc)),
            )
        except Exception as exc:
            return IngestResult(
                status="error",
                filename=clean_name,
                file_type=ext,
                message=f"Failed to ingest '{clean_name}': {redact_secrets(str(exc))}",
            )
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    def ingest_file(
        self,
        file_path: str | Path,
        display_name: str | None = None,
        content_bytes: bytes | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        source_dir: str | None = None,
        owner_id: str | None = None,
    ) -> IngestResult:
        """Load, chunk, embed, and persist a document with duplicate detection and ownership."""
        effective_owner = validate_owner_id(owner_id)
        path = Path(file_path)
        filename = sanitize_filename(display_name or path.name)
        ext = path.suffix.lower()
        effective_source_dir = source_dir
        if effective_source_dir is None:
            if display_name and ("/" in display_name or "\\" in display_name):
                parts = display_name.replace("\\", "/").split("/")
                effective_source_dir = sanitize_filename(parts[-2]) if len(parts) > 1 else ""
            elif content_bytes is None and path.parent.name:
                effective_source_dir = sanitize_filename(path.parent.name)
            else:
                effective_source_dir = ""

        if ext not in SUPPORTED_EXTENSIONS:
            return IngestResult(
                status="unsupported",
                filename=filename,
                file_type=ext,
                message=f"Unsupported file type '{ext}'. Allowed: PDF, TXT, DOCX, MD.",
            )

        try:
            raw_bytes = content_bytes if content_bytes is not None else path.read_bytes()
        except OSError as exc:
            return IngestResult(
                status="error",
                filename=filename,
                file_type=ext,
                message=f"Failed to read file: {exc}",
            )

        if not raw_bytes:
            return IngestResult(
                status="empty",
                filename=filename,
                file_type=ext,
                message=f"File '{filename}' is empty.",
            )

        max_bytes = max(1, int(self.settings.max_upload_size_mb)) * 1024 * 1024
        if len(raw_bytes) > max_bytes:
            return IngestResult(
                status="error",
                filename=filename,
                file_type=ext,
                message=(
                    f"File '{filename}' exceeds maximum upload size "
                    f"({self.settings.max_upload_size_mb} MB)."
                ),
            )

        content_hash = hashlib.sha256(raw_bytes).hexdigest()
        try:
            with self._locked():
                self._sync_vectorstore_if_stale()
                manifest = self._read_manifest()
                for existing in manifest.values():
                    if (
                        existing.get("owner_id") == effective_owner
                        and existing.get("content_hash") == content_hash
                    ):
                        return IngestResult(
                            status="duplicate",
                            doc_id=existing["doc_id"],
                            filename=existing["filename"],
                            file_type=existing["file_type"],
                            chunk_count=existing.get("chunk_count", 0),
                            page_count=existing.get("page_count", 0),
                            message=f"'{filename}' is already indexed (matches '{existing['filename']}').",
                        )

                try:
                    docs = load_document(path, display_name=filename)
                except Exception as exc:
                    return IngestResult(
                        status="error",
                        filename=filename,
                        file_type=ext,
                        message=f"Failed to extract text from '{filename}': {exc}",
                    )

                if not docs:
                    return IngestResult(
                        status="empty",
                        filename=filename,
                        file_type=ext,
                        message=f"No extractable text found in '{filename}'.",
                    )

                effective_chunk_size = chunk_size or self.settings.chunk_size
                effective_overlap = chunk_overlap if chunk_overlap is not None else self.settings.chunk_overlap
                if effective_overlap >= effective_chunk_size:
                    effective_overlap = max(0, effective_chunk_size // 4)

                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=effective_chunk_size,
                    chunk_overlap=effective_overlap,
                    separators=["\n\n", "\n", ". ", " ", ""],
                )
                chunks = splitter.split_documents(docs)
                if not chunks:
                    return IngestResult(
                        status="empty",
                        filename=filename,
                        file_type=ext,
                        message=f"Document '{filename}' produced zero chunks after splitting.",
                    )

                max_chunks = max(1, int(self.settings.max_chunks_per_document))
                if len(chunks) > max_chunks:
                    return IngestResult(
                        status="error",
                        filename=filename,
                        file_type=ext,
                        message=(
                            f"Document '{filename}' produced {len(chunks)} chunks, "
                            f"exceeding the maximum of {max_chunks}."
                        ),
                    )

                doc_id = uuid.uuid4().hex[:12]
                while doc_id in manifest:
                    doc_id = uuid.uuid4().hex[:12]
                chunk_ids: list[str] = []
                pages_seen: set[int] = set()
                for idx, chunk in enumerate(chunks):
                    page = chunk.metadata.get("page")
                    has_real_page = isinstance(page, int) and not isinstance(page, bool) and page >= 1
                    if has_real_page:
                        pages_seen.add(page)
                    else:
                        chunk.metadata.pop("page", None)
                    chunk.metadata["source"] = filename
                    chunk.metadata["doc_id"] = doc_id
                    chunk.metadata["file_type"] = ext
                    chunk.metadata["source_dir"] = effective_source_dir
                    chunk.metadata["owner_id"] = effective_owner
                    chunk.metadata["chunk_index"] = idx
                    chunk_ids.append(f"{doc_id}_{idx}")

                vectors_added = False
                try:
                    self.vectorstore.add_documents(documents=chunks, ids=chunk_ids)
                    vectors_added = True
                    manifest[doc_id] = {
                        "doc_id": doc_id,
                        "filename": filename,
                        "file_type": ext,
                        "source_dir": effective_source_dir,
                        "owner_id": effective_owner,
                        "content_hash": content_hash,
                        "chunk_count": len(chunks),
                        "page_count": len(pages_seen),
                        "chunk_size": effective_chunk_size,
                        "chunk_overlap": effective_overlap,
                        "uploaded_at": datetime.now(timezone.utc).isoformat(),
                        "chunk_ids": chunk_ids,
                    }
                    self._write_manifest(manifest)
                    self._bump_generation()
                except Exception as exc:
                    # Roll back newly added vectors if embedding, vector write, or registry persistence fails
                    if vectors_added:
                        try:
                            self.vectorstore.delete(ids=chunk_ids)
                            self._bump_generation()
                        except Exception:
                            pass
                    stage = "persist document registry" if vectors_added else "embed/store vectors"
                    return IngestResult(
                        status="error",
                        filename=filename,
                        file_type=ext,
                        message=f"Failed to {stage} for '{filename}': {redact_secrets(str(exc))}",
                    )

                return IngestResult(
                    status="ingested",
                    doc_id=doc_id,
                    filename=filename,
                    file_type=ext,
                    chunk_count=len(chunks),
                    page_count=manifest[doc_id]["page_count"],
                    message=f"Indexed '{filename}' ({len(chunks)} chunks).",
                )
        except (RegistryLockTimeoutError, RegistryCorruptionError) as exc:
            return IngestResult(
                status="error",
                filename=filename,
                file_type=ext,
                message=str(exc),
            )

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        metadata_filter: dict[str, Any] | None = None,
        min_relevance: float | None = None,
        rerank: bool | None = None,
        owner_id: str | None = None,
    ) -> RetrievalOutput:
        """Retrieve, optionally rerank, validate relevance, sanitize, and cite chunks."""
        effective_owner = validate_owner_id(owner_id)
        with self._locked():
            self._sync_vectorstore_if_stale()
            if not self.has_documents(owner_id=effective_owner):
                return RetrievalOutput(status="empty_store")

            cleaned_query = (query or "").strip()
            if not cleaned_query:
                return RetrievalOutput(status="missing")

            k = max(1, int(top_k or self.settings.rag_top_k))
            threshold = (
                self.settings.rag_min_relevance
                if min_relevance is None
                else float(min_relevance)
            )
            use_rerank = self.settings.rag_rerank_enabled if rerank is None else bool(rerank)

            # Fetch a slightly larger candidate pool when reranking is enabled.
            fetch_k = min(max(k * 2, k), 12) if use_rerank else k
            search_kwargs: dict[str, Any] = {
                "k": fetch_k,
                "filter": _enforce_owner_filter(metadata_filter, effective_owner),
            }

            raw_results = self.vectorstore.similarity_search_with_score(
                cleaned_query, **search_kwargs
            )
        if not raw_results:
            return RetrievalOutput(status="missing")

        query_tokens = _tokenize(cleaned_query)
        normalized_query = normalize_unicode_text(cleaned_query).lower()
        candidates: list[RetrievedChunk] = []

        for doc, distance in raw_results:
            meta = doc.metadata or {}
            if meta.get("owner_id") != effective_owner:
                continue
            # Cosine distance in [0, 2] -> similarity in [-1, 1], clamped to [0, 1]
            sim_score = max(0.0, min(1.0, 1.0 - float(distance)))
            if sim_score < threshold:
                continue

            chunk_tokens = _tokenize(doc.page_content)
            overlap_ratio = (
                len(query_tokens & chunk_tokens) / len(query_tokens)
                if query_tokens
                else 0.0
            )
            phrase_bonus = (
                0.1
                if len(normalized_query) >= 4
                and any(tok not in _STOPWORDS for tok in query_tokens)
                and normalized_query in normalize_unicode_text(doc.page_content).lower()
                else 0.0
            )

            rerank_score = (
                min(1.0, (0.75 * sim_score) + (0.25 * overlap_ratio) + phrase_bonus)
                if use_rerank
                else sim_score
            )

            sanitized, flagged = sanitize_retrieved_text(doc.page_content)
            raw_page = meta.get("page")
            valid_page = (
                raw_page
                if isinstance(raw_page, int) and not isinstance(raw_page, bool) and raw_page >= 1
                else None
            )
            candidates.append(
                RetrievedChunk(
                    content=doc.page_content,
                    sanitized_content=sanitized,
                    source=str(meta.get("source", "unknown")),
                    page=valid_page,
                    score=sim_score,
                    rerank_score=rerank_score,
                    doc_id=str(meta.get("doc_id", "")),
                    file_type=str(meta.get("file_type", "")),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    injection_flagged=flagged,
                )
            )

        if not candidates:
            return RetrievalOutput(status="missing")

        candidates.sort(key=lambda c: c.rerank_score, reverse=True)
        selected = candidates[:k]

        context_blocks: list[str] = []
        citations: list[dict[str, Any]] = []
        seen_citations: set[tuple[str, str, int | None]] = set()
        any_injection = False

        for idx, chunk in enumerate(selected, start=1):
            if chunk.injection_flagged:
                any_injection = True
            page_label = f", p. {chunk.page}" if chunk.page is not None else ""
            id_label = f" | id={chunk.doc_id}" if chunk.doc_id else ""
            header = f"[Source {idx}: {chunk.source}{page_label}{id_label} | relevance={chunk.rerank_score:.2f}]"
            context_blocks.append(f"{header}\n{chunk.sanitized_content}")

            cite_key = (chunk.doc_id, chunk.source, chunk.page)
            if cite_key not in seen_citations:
                seen_citations.add(cite_key)
                citations.append(
                    {
                        "doc_id": chunk.doc_id,
                        "source": chunk.source,
                        "page": chunk.page,
                        "score": round(chunk.rerank_score, 4),
                    }
                )

        formatted_context = "\n\n---\n\n".join(context_blocks)
        return RetrievalOutput(
            status="sufficient",
            chunks=selected,
            formatted_context=formatted_context,
            citations=citations,
            injection_detected=any_injection,
        )
