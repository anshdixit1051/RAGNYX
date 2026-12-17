"""Locally runnable live integration tests (excluded unless running with `-m live`)."""

from pathlib import Path
import sqlite3

from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
import pytest

from chatbot_tools import get_all_tools, web_search
from config import get_settings
from langgraph_database_backend import build_graph
from rag_pipeline import RAGManager


@pytest.mark.live
def test_live_gemini_tool_calling(tmp_path: Path):
    cfg = get_settings()
    if not cfg.google_api_key:
        pytest.skip("GOOGLE_API_KEY is not configured.")

    rag = RAGManager(
        settings=cfg.__class__(
            google_api_key=cfg.google_api_key,
            model_name=cfg.model_name,
            fallback_models=cfg.fallback_models,
            chroma_persist_dir=str(tmp_path / "live_chroma"),
            sqlite_db_path=str(tmp_path / "live.db"),
        )
    )
    conn = sqlite3.connect(database=str(tmp_path / "live.db"), check_same_thread=False)
    try:
        graph = build_graph(
            rag_manager=rag,
            tools=get_all_tools(),
            checkpointer=SqliteSaver(conn=conn),
            settings=rag.settings,
        )
        out = graph.invoke(
            {"messages": [HumanMessage(content="Use the calculator tool to compute 37 * 43.")], "owner_id": "live_owner"},
            config={"configurable": {"thread_id": "live-tool-test"}},
        )
        tool_msgs = [m for m in out["messages"] if isinstance(m, ToolMessage)]
        assert any("1591" in str(m.content) for m in tool_msgs)
        assert "1591" in str(out["messages"][-1].content)
    finally:
        conn.close()


@pytest.mark.live
def test_live_duckduckgo_search():
    res = web_search.invoke({"query": "Python programming language official site", "max_results": 2})
    if res.startswith("Web search unavailable:"):
        pytest.skip(f"Network/DuckDuckGo unavailable in this environment: {res}")
    assert "http" in res.lower()


@pytest.mark.live
def test_live_huggingface_embeddings_and_chromadb(tmp_path: Path):
    cfg = get_settings()
    live_settings = cfg.__class__(
        chroma_persist_dir=str(tmp_path / "live_hf_chroma"),
        chroma_collection_name="live_hf_test",
        rag_top_k=2,
        rag_min_relevance=0.2,
    )
    rag = RAGManager(settings=live_settings)
    ingest = rag.ingest_bytes(
        b"LangGraph supports stateful multi-actor agent workflows with persistent SQLite checkpoints.",
        "langgraph_notes.txt",
        owner_id="live_owner",
    )
    assert ingest.status == "ingested"
    out = rag.retrieve("How does LangGraph persist agent state?", owner_id="live_owner")
    assert out.status == "sufficient"
    assert any("SQLite" in c.sanitized_content for c in out.chunks)
