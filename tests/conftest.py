"""Pytest configuration disabling remote telemetry and isolating DB/Chroma paths per test."""

import os
from pathlib import Path

import pytest

os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["ANONYMIZED_TELEMETRY"] = "False"


@pytest.fixture(autouse=True)
def isolate_test_storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest):
    """Ensure no test ever reads or writes the production chatbot.db or chroma_db directory."""
    from langgraph_database_backend import reset_runtime_cache

    reset_runtime_cache()
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "test_chatbot.db"))
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "test_chroma_db"))

    # Non-live tests must run cleanly without needing a real GOOGLE_API_KEY
    if not request.node.get_closest_marker("live"):
        monkeypatch.setenv("GOOGLE_API_KEY", "")

    yield

    reset_runtime_cache()
