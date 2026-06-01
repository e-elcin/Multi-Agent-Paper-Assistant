"""Tests for the tracing helper: timing capture, the logged_node decorator, and
the timing table."""
from src.utils import tracing


def test_logged_node_records_timing_and_returns_result():
    tracing.setup_logging(verbose=False)  # also clears STAGE_TIMINGS

    @tracing.logged_node("STAGE", "doing work", lambda r: f"{r['v']} items")
    def node(state):
        return {"v": 5}

    assert node({}) == {"v": 5}
    assert tracing.STAGE_TIMINGS[-1][0] == "STAGE"
    assert isinstance(tracing.STAGE_TIMINGS[-1][1], float)


def test_logged_node_detail_exception_is_swallowed():
    tracing.setup_logging(verbose=False)

    @tracing.logged_node("Y", "d", lambda r: r["missing_key"])  # will KeyError
    def node(state):
        return {}

    assert node({}) == {}  # detail failure must not break the node


def test_format_timing_table_contents():
    tracing.setup_logging(verbose=False)

    @tracing.logged_node("ALPHA", "a")
    def a(state):
        return {}

    a({})
    table = tracing.format_timing_table()
    assert "ALPHA" in table
    assert "TOTAL" in table


def test_format_timing_table_empty():
    tracing.setup_logging(verbose=False)  # clears timings
    assert tracing.format_timing_table() == ""
