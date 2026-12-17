"""Unit tests for Phase 2 LangChain tools."""

from unittest.mock import MagicMock, patch

import pytest

from chatbot_tools import (
    calculator,
    datetime_tool,
    get_all_tools,
    text_utility,
    web_search,
)


class TestCalculatorTool:
    def test_basic_arithmetic_and_functions(self):
        assert "144" in calculator.invoke({"expression": "12 * 12"})
        assert "= 14" in calculator.invoke({"expression": "sqrt(196)"})
        assert "= 8" in calculator.invoke({"expression": "2^3"})

    def test_division_by_zero(self):
        res = calculator.invoke({"expression": "10 / 0"})
        assert "division by zero" in res.lower()

    def test_unsafe_code_rejected(self):
        res = calculator.invoke({"expression": "__import__('os').system('echo hi')"})
        assert "calculator error" in res.lower()

    def test_empty_expression(self):
        res = calculator.invoke({"expression": "   "})
        assert "cannot be empty" in res.lower()

    def test_h2_rejects_huge_and_deep_expressions(self):
        # Nested exponentiation bypasses simple right-hand exponent check unless pre-checked
        res1 = calculator.invoke({"expression": "(10**200)**200"})
        assert "calculator error" in res1.lower()

        # Huge literal integer
        res2 = calculator.invoke({"expression": "9" * 350})
        assert "calculator error" in res2.lower()

        # Large exponentiation via pow()
        res3 = calculator.invoke({"expression": "pow(10, 500)"})
        assert "calculator error" in res3.lower()

        # Multiplication overflow via large intermediate values
        res4 = calculator.invoke({"expression": "(10**200) * (10**200)"})
        assert "calculator error" in res4.lower()

        # Deeply nested expressions
        deep_expr = "1+(" * 45 + "1" + ")" * 45
        res5 = calculator.invoke({"expression": deep_expr})
        assert "calculator error" in res5.lower()

        # Negative base with fractional exponent (complex)
        res6 = calculator.invoke({"expression": "(-1)**0.5"})
        assert "calculator error" in res6.lower()

        # Factorial upper bound still works up to 170 and rejects >170
        res_ok = calculator.invoke({"expression": "factorial(170)"})
        assert "calculator error" not in res_ok.lower()
        res_bad = calculator.invoke({"expression": "factorial(171)"})
        assert "calculator error" in res_bad.lower()

    def test_h2_mandatory_dos_and_decimal_edge_cases(self):
        # Normal, decimal, and moderate exponentiation continue working accurately
        assert "= 58" in calculator.invoke({"expression": "45 + 13"})
        assert "2.9985" in calculator.invoke({"expression": "round(19.99 * 0.15, 4)"})
        assert "1048576" in calculator.invoke({"expression": "2 ** 20"})

        # Exact audit DoS payload + deep nested + tiny base negative exponent + attribute injection
        for expr in (
            "((9**999)**999)**999",
            "2**(2**(2**20))",
            "9**9**9**9",
            "0.001 ** -999",
            "(1).__class__.__mro__",
            "__import__('subprocess')",
        ):
            res = calculator.invoke({"expression": expr})
            assert "calculator error" in res.lower(), f"Expected rejection for {expr}: {res}"


class TestDateTimeTool:
    def test_now_utc_and_timezone(self):
        res = datetime_tool.invoke({"operation": "now", "timezone": "Asia/Kolkata"})
        assert "Asia/Kolkata" in res

    def test_invalid_timezone(self):
        res = datetime_tool.invoke({"operation": "now", "timezone": "Mars/Olympus"})
        assert "unknown timezone" in res.lower()

    def test_add_days_and_diff(self):
        added = datetime_tool.invoke(
            {"operation": "add_days", "date_str": "2026-01-01", "days": 10}
        )
        assert "2026-01-11" in added

        diff = datetime_tool.invoke(
            {
                "operation": "diff",
                "date_str": "2026-01-01",
                "target_date_str": "2026-01-15",
            }
        )
        assert "14 days" in diff

    def test_day_of_week(self):
        res = datetime_tool.invoke(
            {"operation": "day_of_week", "date_str": "2026-12-15"}
        )
        assert "Tuesday" in res

    def test_n9_extreme_offsets_and_validation(self):
        # Huge positive and negative offsets must return structured errors (never OverflowError)
        huge_pos = datetime_tool.invoke(
            {"operation": "add_days", "date_str": "2026-01-01", "days": 10**12}
        )
        assert "datetime error:" in huge_pos.lower()

        huge_neg = datetime_tool.invoke(
            {"operation": "add_days", "date_str": "2026-01-01", "days": -10**12}
        )
        assert "datetime error:" in huge_neg.lower()

        # Boundary overflow near datetime.max / datetime.min
        max_boundary = datetime_tool.invoke(
            {"operation": "add_days", "date_str": "9999-12-30", "days": 5}
        )
        assert "datetime error:" in max_boundary.lower()

        min_boundary = datetime_tool.invoke(
            {"operation": "add_days", "date_str": "0001-01-02", "days": -5}
        )
        assert "datetime error:" in min_boundary.lower()

        # Valid boundary within range works cleanly
        valid = datetime_tool.invoke(
            {"operation": "add_days", "date_str": "9999-12-30", "days": 1}
        )
        assert "9999-12-31" in valid

        # Invalid timezone and malformed date strings
        assert "datetime error:" in datetime_tool.invoke(
            {"operation": "now", "timezone": "   "}
        ).lower()
        assert "datetime error:" in datetime_tool.invoke(
            {"operation": "now", "timezone": "Invalid/Zone"}
        ).lower()
        assert "datetime error:" in datetime_tool.invoke(
            {"operation": "day_of_week", "date_str": "2026-99-99"}
        ).lower()


class TestWebSearchTool:
    def test_empty_query(self):
        res = web_search.invoke({"query": "   "})
        assert "cannot be empty" in res.lower()

    @patch("chatbot_tools.DDGS")
    def test_mocked_search_results(self, mock_ddgs_cls):
        mock_instance = MagicMock()
        mock_instance.text.return_value = [
            {
                "title": "LangGraph Docs",
                "body": "Build stateful multi-actor applications.",
                "href": "https://langchain-ai.github.io/langgraph/",
            }
        ]
        mock_ddgs_cls.return_value.__enter__.return_value = mock_instance

        res = web_search.invoke({"query": "LangGraph", "max_results": 3})
        assert "LangGraph Docs" in res
        assert "https://langchain-ai.github.io/langgraph/" in res

    @patch("chatbot_tools.DDGS")
    def test_search_failure_handled(self, mock_ddgs_cls):
        mock_ddgs_cls.return_value.__enter__.side_effect = RuntimeError("Network down")
        res = web_search.invoke({"query": "latest news"})
        assert "web search unavailable" in res.lower()


class TestTextUtilityTool:
    def test_stats_and_case(self):
        stats = text_utility.invoke({"action": "stats", "text": "Hello world\nLine two"})
        assert "words: 4" in stats
        assert "lines: 2" in stats
        assert text_utility.invoke({"action": "upper", "text": "abc"}) == "ABC"

    def test_json_validation(self):
        valid = text_utility.invoke({"action": "validate_json", "text": '{"a": 1}'})
        assert "Valid JSON" in valid
        invalid = text_utility.invoke({"action": "validate_json", "text": "{bad}"})
        assert "Invalid JSON" in invalid

    def test_extract_emails(self):
        res = text_utility.invoke(
            {"action": "extract_emails", "text": "Contact a@example.com or b@test.org."}
        )
        assert "a@example.com" in res and "b@test.org" in res

    def test_empty_text_rejected(self):
        res = text_utility.invoke({"action": "stats", "text": "  "})
        assert "cannot be empty" in res.lower()


def test_tool_registry_contains_four_tools():
    names = {t.name for t in get_all_tools()}
    assert names == {"calculator", "datetime_tool", "web_search", "text_utility"}
