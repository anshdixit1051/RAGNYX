"""Tests for Phase 4 & 5: lazy initialization, UI formatting, citation persistence, and dependencies."""

import os
from pathlib import Path
import sqlite3
import subprocess
import sys

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from chatbot_tools import get_all_tools
from config import Settings
from langgraph_database_backend import build_graph
from rag_pipeline import RAGManager
from tests.test_integration import ScriptedToolLLM, _make_temp_graph
from tests.test_rag import DeterministicKeywordEmbeddings, _create_minimal_pdf
from ui_helpers import (
    delete_uploaded_document,
    load_conversation,
    process_uploaded_files,
    stream_turn,
)


def test_lazy_backend_import_without_api_key(tmp_path: Path):
    """Importing langgraph_database_backend must not require GOOGLE_API_KEY or open prod DBs."""
    env = os.environ.copy()
    env["GOOGLE_API_KEY"] = ""
    env["SQLITE_DB_PATH"] = str(tmp_path / "lazy.db")
    env["CHROMA_PERSIST_DIR"] = str(tmp_path / "lazy_chroma")

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import langgraph_database_backend as b; assert hasattr(b, 'build_graph'); print('IMPORT_OK')",
        ],
        cwd=str(Path(__file__).resolve().parent.parent),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "IMPORT_OK" in proc.stdout
    assert not (tmp_path / "lazy.db").exists()


def test_normal_conversation_and_no_tool_invocation(tmp_path: Path):
    scripted = [AIMessage(content="Photosynthesis converts light energy into chemical energy.")]
    graph, _, llm, conn = _make_temp_graph(tmp_path, scripted)
    try:
        out = graph.invoke(
            {"messages": [HumanMessage(content="Explain photosynthesis briefly.")], "owner_id": "test_owner"},
            config={"configurable": {"thread_id": "t_no_tools"}},
        )
        assert "chemical energy" in out["messages"][-1].content
        assert [m for m in out["messages"] if isinstance(m, ToolMessage)] == []
        assert len(llm.calls) == 1
    finally:
        conn.close()


def test_citation_persistence_after_thread_reload(tmp_path: Path):
    scripted = [
        AIMessage(content="The warranty allows 30 days for returns (warranty.pdf, p. 1)."),
    ]
    graph, rag, _, conn = _make_temp_graph(tmp_path, scripted)
    try:
        pdf_path = tmp_path / "warranty.pdf"
        _create_minimal_pdf(pdf_path, "Warranty refund policy allows 30 days return.")
        assert rag.ingest_file(pdf_path, owner_id="test_owner").status == "ingested"

        tid = "thread-citations-reload"
        cfg = {"configurable": {"thread_id": tid}}
        graph.invoke(
            {"messages": [HumanMessage(content="According to the uploaded pdf, what is the warranty?")], "owner_id": "test_owner"},
            config=cfg,
        )

        # Reload conversation from SQLite checkpointer and verify citations & chunks persist
        reloaded = load_conversation(tid, graph=graph, owner_id="test_owner")
        assert len(reloaded) == 2
        assistant_msg = reloaded[1]
        assert assistant_msg["role"] == "assistant"
        assert assistant_msg["citations"]
        assert assistant_msg["citations"][0]["source"] == "warranty.pdf"
        assert assistant_msg["citations"][0]["page"] == 1
        assert assistant_msg["retrieved_chunks"]
    finally:
        conn.close()


def test_preface_and_final_answer_separated_on_reload_and_stream(tmp_path: Path):
    # 1. Reload path: preface in tool-call AIMessage + final AIMessage
    scripted = [
        AIMessage(
            content="Let me calculate that for you.",
            tool_calls=[{"name": "calculator", "args": {"expression": "15 * 4"}, "id": "sep_1"}],
        ),
        AIMessage(content="The result is 60."),
    ]
    graph, _, _, conn = _make_temp_graph(tmp_path, scripted)
    try:
        tid = "thread-preface-sep"
        graph.invoke(
            {"messages": [HumanMessage(content="Calculate 15 * 4")], "owner_id": "test_owner"},
            config={"configurable": {"thread_id": tid}},
        )
        reloaded = load_conversation(tid, graph=graph, owner_id="test_owner")
        assert len(reloaded) == 2
        assert reloaded[1]["content"] == "Let me calculate that for you.\n\nThe result is 60."
        assert len(reloaded[1]["tool_events"]) == 1
        assert "60" in reloaded[1]["tool_events"][0]["output"]
    finally:
        conn.close()

    # 2. Streaming path: preface chunk followed by tool update followed by final answer chunk
    class FakeStatus:
        def update(self, **kwargs):
            pass

        def write(self, msg):
            pass

    class FakePlaceholder:
        def status(self, *args, **kwargs):
            return FakeStatus()

    class FakeStreamGraph:
        def stream(self, payload, config=None, stream_mode=None):
            yield ("messages", (AIMessageChunk(content="Checking that now."), {"langgraph_node": "tool_calling"}))
            yield (
                "updates",
                {
                    "tool_calling": {
                        "messages": [
                            AIMessage(
                                content="Checking that now.",
                                tool_calls=[{"name": "calculator", "args": {"expression": "2+2"}, "id": "s1"}],
                            )
                        ]
                    }
                },
            )
            yield (
                "updates",
                {"tools": {"messages": [ToolMessage(content="2+2 = 4", tool_call_id="s1", name="calculator")]}},
            )
            yield ("messages", (AIMessageChunk(content="The answer is 4."), {"langgraph_node": "tool_calling"}))

    turn_meta = {
        "tool_events": [],
        "citations": [],
        "retrieved_chunks": [],
        "rag_status": "not_needed",
        "injection_detected": False,
        "fallback_text": "",
    }
    streamed = "".join(
        stream_turn(
            "2+2",
            {"configurable": {"thread_id": "s"}},
            None,
            FakePlaceholder(),
            turn_meta,
            graph=FakeStreamGraph(),
            owner_id="test_owner",
        )
    )
    assert streamed == "Checking that now.\n\nThe answer is 4."


def test_requirements_utf8_and_separated_dev_deps():
    root = Path(__file__).resolve().parent.parent
    req_bytes = (root / "requirements.txt").read_bytes()
    dev_bytes = (root / "requirements-dev.txt").read_bytes()
    assert not req_bytes.startswith((b"\xff\xfe", b"\xfe\xff", b"\xef\xbb\xbf"))
    req_text = req_bytes.decode("utf-8")
    dev_text = dev_bytes.decode("utf-8")
    assert "pytest==" not in req_text
    assert "-r requirements.txt" in dev_text
    assert "pytest==" in dev_text


def test_n1_delete_does_not_reindex_while_file_in_uploader_and_allows_reupload(tmp_path: Path):
    class FakeUploadedFile:
        def __init__(self, name: str, data: bytes, file_id: str | None = None):
            self.name = name
            self._data = data
            self.size = len(data)
            if file_id is not None:
                self.file_id = file_id

        def getvalue(self) -> bytes:
            return self._data

    rag = RAGManager(
        settings=Settings(chroma_persist_dir=str(tmp_path / "n1_chroma"), rag_min_relevance=0.1),
        embeddings=DeterministicKeywordEmbeddings(),
    )
    session_state: dict = {"uploader_version": 0}
    fake_file = FakeUploadedFile("notes.txt", b"LangGraph RAG notes.", file_id="fid_1")

    # 1. Initial upload indexes the document
    outcomes = process_uploaded_files([fake_file], session_state, rag, owner_id="test_owner")
    assert len(outcomes) == 1 and outcomes[0]["status"] == "ingested"
    docs = rag.list_documents(owner_id="test_owner")
    assert len(docs) == 1

    # 2. Delete document; uploader widget version must bump
    ok, _ = delete_uploaded_document(docs[0], session_state, rag, owner_id="test_owner")
    assert ok is True
    assert session_state["uploader_version"] == 1
    assert rag.list_documents(owner_id="test_owner") == []

    # 3. Simulate a Streamlit rerun where the stale file still remains in uploader state
    rerun_outcomes = process_uploaded_files([fake_file], session_state, rag, owner_id="test_owner")
    assert rerun_outcomes == []
    assert rag.list_documents(owner_id="test_owner") == []

    # 4. Simulate uploader reset (empty list) followed by explicit user re-upload
    assert process_uploaded_files([], session_state, rag, owner_id="test_owner") == []
    reupload_file = FakeUploadedFile("notes.txt", b"LangGraph RAG notes.", file_id="fid_2")
    reupload_outcomes = process_uploaded_files([reupload_file], session_state, rag, owner_id="test_owner")
    assert len(reupload_outcomes) == 1 and reupload_outcomes[0]["status"] == "ingested"
    assert len(rag.list_documents(owner_id="test_owner")) == 1


def test_n7_ui_upload_helper_handles_ingestion_exceptions(tmp_path: Path):
    class BrokenFile:
        name = "broken.txt"
        size = 10

        def getvalue(self) -> bytes:
            return b"some bytes"

    class BrokenRAG:
        def ingest_bytes(self, data: bytes, filename: str, owner_id: str | None = None):
            raise RuntimeError("Simulated embedding crash")

    session_state: dict = {}
    outcomes = process_uploaded_files([BrokenFile()], session_state, BrokenRAG(), owner_id="test_owner")
    assert len(outcomes) == 1
    assert outcomes[0]["status"] == "error"
    assert "Simulated embedding crash" in outcomes[0]["message"]
