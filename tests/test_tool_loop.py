"""Phase 3 regression tests for Tool Loop Correctness (N2, N3, N4)."""

from pathlib import Path
import sqlite3
import time

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver

from config import Settings
from langgraph_database_backend import build_graph
from rag_pipeline import RAGManager
from tests.test_integration import ScriptedToolLLM
from tests.test_rag import DeterministicKeywordEmbeddings
from ui_helpers import (
    TOOL_STATUS_ICONS,
    classify_tool_status,
    load_conversation,
    stream_turn,
)


def _assert_valid_message_pairing(messages: list) -> None:
    """Verify conversation history is non-empty and every AIMessage(tool_calls) is paired 1:1 with ToolMessages."""
    assert any(isinstance(m, HumanMessage) for m in messages), "Conversation history lost HumanMessage"
    idx = 0
    while idx < len(messages):
        msg = messages[idx]
        assert not isinstance(msg, ToolMessage), f"Orphaned ToolMessage at index {idx}"
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            expected_ids = [tc["id"] for tc in msg.tool_calls]
            seen_ids = []
            j = idx + 1
            while j < len(messages) and isinstance(messages[j], ToolMessage):
                seen_ids.append(messages[j].tool_call_id)
                j += 1
            assert seen_ids == expected_ids, f"Mismatched ToolMessages: {seen_ids} != {expected_ids}"
            idx = j
            continue
        idx += 1


def _make_counting_tools():
    counts = {"fast": 0, "other": 0, "fail": 0, "slow": 0}

    @tool("fast_tool")
    def fast_tool(val: str) -> str:
        """Return val quickly."""
        counts["fast"] += 1
        return f"fast:{val}"

    @tool("other_tool")
    def other_tool(val: str) -> str:
        """Return other val quickly."""
        counts["other"] += 1
        return f"other:{val}"

    @tool("failing_tool")
    def failing_tool(val: str) -> str:
        """Always raise an error."""
        counts["fail"] += 1
        raise RuntimeError(f"boom:{val}")

    @tool("slow_tool")
    def slow_tool(val: str) -> str:
        """Sleep longer than short test timeout."""
        counts["slow"] += 1
        time.sleep(1.5)
        return f"slow:{val}"

    return [fast_tool, other_tool, failing_tool, slow_tool], counts


def _make_loop_graph(
    tmp_path: Path,
    responses: list[AIMessage],
    max_tool_iterations: int = 5,
    max_parallel_tool_calls: int = 5,
    tool_timeout_seconds: float = 15.0,
):
    tools, counts = _make_counting_tools()
    settings = Settings(
        google_api_key="test-key",
        chroma_persist_dir=str(tmp_path / "chroma"),
        chroma_collection_name="tool_loop_docs",
        max_tool_iterations=max_tool_iterations,
        max_parallel_tool_calls=max_parallel_tool_calls,
        tool_timeout_seconds=tool_timeout_seconds,
    )
    rag = RAGManager(settings=settings, embeddings=DeterministicKeywordEmbeddings())
    llm = ScriptedToolLLM(responses)
    conn = sqlite3.connect(database=str(tmp_path / "loop.db"), check_same_thread=False)
    graph = build_graph(
        rag_manager=rag,
        llm=llm,
        llm_with_tools=llm,
        tools=tools,
        checkpointer=SqliteSaver(conn=conn),
        settings=settings,
    )
    return graph, llm, counts, conn


def test_n2_limit_1_permits_exactly_one_tool_round(tmp_path: Path):
    scripted = [
        AIMessage(content="", tool_calls=[{"name": "fast_tool", "args": {"val": "r1"}, "id": "id_1"}]),
        AIMessage(content="", tool_calls=[{"name": "fast_tool", "args": {"val": "r2"}, "id": "id_2"}]),
        AIMessage(content="Completed after 1 tool round."),
    ]
    graph, llm, counts, conn = _make_loop_graph(tmp_path, scripted, max_tool_iterations=1)
    try:
        cfg = {"configurable": {"thread_id": "t_n2_1"}}
        out = graph.invoke({"messages": [HumanMessage(content="run tool")], "owner_id": "test_owner"}, config=cfg)
        assert counts["fast"] == 1
        assert out["tool_iterations"] == 1
        assert "Completed after 1 tool round" in out["messages"][-1].content

        # Inspect messages passed to final LLM summary call and saved state
        _assert_valid_message_pairing(llm.calls[-1][1:])
        _assert_valid_message_pairing(graph.get_state(config=cfg).values["messages"])

        tool_msgs = [m for m in out["messages"] if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 2
        assert tool_msgs[0].additional_kwargs["tool_status"] == "succeeded"
        assert tool_msgs[1].additional_kwargs["tool_status"] == "blocked"
    finally:
        conn.close()


def test_n2_limit_5_permits_exactly_five_tool_rounds(tmp_path: Path):
    scripted = [
        AIMessage(content="", tool_calls=[{"name": "fast_tool", "args": {"val": f"r{i}"}, "id": f"id_{i}"}])
        for i in range(1, 7)
    ] + [AIMessage(content="Done after 5 rounds.")]

    graph, llm, counts, conn = _make_loop_graph(tmp_path, scripted, max_tool_iterations=5)
    try:
        cfg = {"configurable": {"thread_id": "t_n2_5"}}
        out = graph.invoke({"messages": [HumanMessage(content="run 6 rounds")], "owner_id": "test_owner"}, config=cfg)
        assert counts["fast"] == 5
        assert out["tool_iterations"] == 5
        assert "Done after 5 rounds" in out["messages"][-1].content
        _assert_valid_message_pairing(llm.calls[-1][1:])
        _assert_valid_message_pairing(graph.get_state(config=cfg).values["messages"])
    finally:
        conn.close()


def test_n2_multiple_tools_in_one_round_count_as_one_iteration(tmp_path: Path):
    scripted = [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "fast_tool", "args": {"val": "a"}, "id": "m1"},
                {"name": "other_tool", "args": {"val": "b"}, "id": "m2"},
            ],
        ),
        AIMessage(content="Both tools ran in 1 round."),
    ]
    graph, _, counts, conn = _make_loop_graph(
        tmp_path, scripted, max_tool_iterations=1, max_parallel_tool_calls=5
    )
    try:
        out = graph.invoke(
            {"messages": [HumanMessage(content="run both")], "owner_id": "test_owner"},
            config={"configurable": {"thread_id": "t_multi_1"}},
        )
        assert counts["fast"] == 1
        assert counts["other"] == 1
        assert out["tool_iterations"] == 1
    finally:
        conn.close()


def test_n3_excessive_parallel_calls_blocked_preserving_valid_history(tmp_path: Path):
    # First reply asks for 4 parallel calls when max_parallel_tool_calls=2;
    # second reply retries safely with 1 call; third reply finishes.
    scripted = [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "fast_tool", "args": {"val": str(i)}, "id": f"p_{i}"} for i in range(4)
            ],
        ),
        AIMessage(
            content="",
            tool_calls=[{"name": "fast_tool", "args": {"val": "ok"}, "id": "p_retry"}],
        ),
        AIMessage(content="Recovered after parallel limit."),
    ]
    graph, llm, counts, conn = _make_loop_graph(
        tmp_path, scripted, max_tool_iterations=5, max_parallel_tool_calls=2
    )
    try:
        cfg = {"configurable": {"thread_id": "t_parallel_limit"}}
        out = graph.invoke(
            {"messages": [HumanMessage(content="run many tools")], "owner_id": "test_owner"},
            config=cfg,
        )
        # Only the 1 retry call actually executed; the 4-call batch had 0 executions
        assert counts["fast"] == 1
        assert "Recovered after parallel limit" in out["messages"][-1].content

        # Next LLM call after the blocked batch received full valid paired history (never only SystemMessage)
        second_llm_call = llm.calls[1]
        assert isinstance(second_llm_call[0], SystemMessage)
        assert len(second_llm_call) > 1
        _assert_valid_message_pairing(second_llm_call[1:])
        blocked_msgs = [m for m in second_llm_call if isinstance(m, ToolMessage)]
        assert len(blocked_msgs) == 4
        assert all("parallel tool call limit exceeded" in str(m.content).lower() for m in blocked_msgs)
        assert all(m.additional_kwargs.get("tool_status") == "blocked" for m in blocked_msgs)

        _assert_valid_message_pairing(graph.get_state(config=cfg).values["messages"])
    finally:
        conn.close()


def test_n4_tool_failure_and_timeout_statuses(tmp_path: Path):
    scripted = [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "failing_tool", "args": {"val": "x"}, "id": "f_1"},
                {"name": "slow_tool", "args": {"val": "y"}, "id": "s_1"},
            ],
        ),
        AIMessage(content="Handled failure and timeout."),
    ]
    graph, _, counts, conn = _make_loop_graph(
        tmp_path,
        scripted,
        max_tool_iterations=3,
        max_parallel_tool_calls=5,
        tool_timeout_seconds=0.15,
    )
    try:
        cfg = {"configurable": {"thread_id": "t_fail_timeout"}}
        out = graph.invoke({"messages": [HumanMessage(content="run fail and slow")], "owner_id": "test_owner"}, config=cfg)
        assert counts["fail"] == 1
        assert counts["slow"] == 1

        tool_msgs = [m for m in out["messages"] if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 2
        by_id = {m.tool_call_id: m for m in tool_msgs}
        assert classify_tool_status(by_id["f_1"]) == "failed"
        assert classify_tool_status(by_id["s_1"]) == "failed"
        assert "timed out" in str(by_id["s_1"].content).lower()

        reloaded = load_conversation("t_fail_timeout", graph=graph, owner_id="test_owner")
        events = reloaded[1]["tool_events"]
        assert all(ev["status"] == "failed" for ev in events)
    finally:
        conn.close()


def test_n2_n3_n4_subsequent_turn_and_ui_blocked_failed_statuses(tmp_path: Path):
    scripted = [
        AIMessage(
            content="Starting first call.",
            tool_calls=[{"name": "fast_tool", "args": {"val": "1"}, "id": "t1"}],
        ),
        AIMessage(
            content="",
            tool_calls=[{"name": "fast_tool", "args": {"val": "2"}, "id": "t2"}],
        ),
        AIMessage(content="Hit iteration limit after round 1."),
        AIMessage(content="Turn 2 succeeded cleanly."),
    ]
    graph, llm, counts, conn = _make_loop_graph(tmp_path, scripted, max_tool_iterations=1)
    try:
        cfg = {"configurable": {"thread_id": "t_subsequent"}}

        class FakeStatus:
            def __init__(self):
                self.writes: list[str] = []
                self.final_state = None
                self.final_label = None

            def write(self, msg):
                self.writes.append(msg)

            def update(self, label=None, state=None, expanded=None):
                self.final_label = label
                self.final_state = state

        class FakePlaceholder:
            def __init__(self):
                self.box = FakeStatus()

            def status(self, *args, **kwargs):
                return self.box

        turn_meta = {
            "tool_events": [],
            "citations": [],
            "retrieved_chunks": [],
            "rag_status": "not_needed",
            "injection_detected": False,
            "fallback_text": "",
        }
        placeholder = FakePlaceholder()
        list(
            stream_turn(
                "run twice",
                cfg,
                None,
                placeholder,
                turn_meta,
                graph=graph,
                owner_id="test_owner",
            )
        )
        assert counts["fast"] == 1
        assert turn_meta["tool_events"][0]["status"] == "succeeded"
        assert turn_meta["tool_events"][1]["status"] == "blocked"
        assert placeholder.box.final_state == "error"
        assert TOOL_STATUS_ICONS["blocked"] != "✅"
        assert TOOL_STATUS_ICONS["failed"] != "✅"

        # Reload check preserves exact succeeded vs blocked statuses
        reloaded = load_conversation("t_subsequent", graph=graph, owner_id="test_owner")
        assert [ev["status"] for ev in reloaded[1]["tool_events"]] == ["succeeded", "blocked"]

        # Subsequent turn receives valid paired history (never only SystemMessage)
        out2 = graph.invoke({"messages": [HumanMessage(content="Next question")], "owner_id": "test_owner"}, config=cfg)
        assert "Turn 2 succeeded" in out2["messages"][-1].content
        assert len(llm.calls[-1]) > 2
        _assert_valid_message_pairing(llm.calls[-1][1:])
    finally:
        conn.close()
