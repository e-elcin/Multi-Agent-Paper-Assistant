"""Verbose per-agent tracing for the LangGraph pipeline.

Configured once from main.py via setup_logging(verbose). Each graph node is
wrapped with @logged_node(...), which emits a start line, times the call, and
emits a finish line with elapsed seconds plus a short "what it produced" detail.

Stage timings are also collected in STAGE_TIMINGS so main.py can print a table
at the end of a verbose run — useful benchmark data for the report's results.
"""
import logging
import sys
import threading
import time
from functools import wraps
from typing import Callable, Optional

logger = logging.getLogger("paper_assistant")

# (display_name, elapsed_seconds) for every node that ran, in execution order.
STAGE_TIMINGS: list[tuple[str, float]] = []

# Width the stage name is padded to so start/finish lines align in the terminal.
_NAME_WIDTH = 12

# Thread-local storage so client.py can read which agent is currently running
# without needing to pass the name through every call stack.
_current_stage: threading.local = threading.local()


def get_current_stage() -> str:
    """Return the name of the currently-executing agent stage, or 'UNKNOWN'."""
    return getattr(_current_stage, "name", "UNKNOWN")


def setup_logging(verbose: bool = False, debug: bool = False) -> None:
    """Configure the package logger once at startup.

    Three tiers, each a superset of the one before:
      default        WARNING — quiet; only main.py's high-level prints appear.
      verbose=True   INFO    — adds the per-agent trace (start/finish + timing).
      debug=True     DEBUG   — also dumps each agent's full prompt and response
                               (logged by src/llm/client.py).
    Child loggers (e.g. "paper_assistant.llm") propagate up to this handler.
    """
    STAGE_TIMINGS.clear()
    # Reset CoT traces so re-runs in the same process don't accumulate.
    # Import here to avoid a circular import (client imports tracing).
    from src.llm.client import clear_thinking_traces
    clear_thinking_traces()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.handlers.clear()
    logger.addHandler(handler)
    if debug:
        logger.setLevel(logging.DEBUG)
    elif verbose:
        logger.setLevel(logging.INFO)
    else:
        logger.setLevel(logging.WARNING)
    logger.propagate = False


def logged_node(
    name: str,
    action: str,
    detail: Optional[Callable[[dict], str]] = None,
) -> Callable:
    """Decorate a graph node so it logs start + finish (with timing & detail).

    `name`   short, scannable stage label (e.g. "SUMMARIZER").
    `action` what it is about to do, shown on the start line.
    `detail` optional fn mapping the node's return dict to a one-line summary of
             what it produced (char counts, figures processed, ...).
    """
    def decorator(fn: Callable[[dict], dict]) -> Callable[[dict], dict]:
        @wraps(fn)
        def wrapper(state: dict) -> dict:
            _current_stage.name = name  # publish stage name for client.py
            logger.info("[%s] start  %s", name.ljust(_NAME_WIDTH), action)
            t0 = time.perf_counter()
            result = fn(state)
            elapsed = time.perf_counter() - t0
            STAGE_TIMINGS.append((name, elapsed))

            extra = ""
            if detail is not None:
                try:
                    extra = f"  ({detail(result)})"
                except Exception:  # detail is diagnostic only; never break a run
                    extra = ""
            logger.info("[%s] done  %5.1fs%s", name.ljust(_NAME_WIDTH), elapsed, extra)
            return result

        return wrapper

    return decorator


def format_timing_table() -> str:
    """Render collected stage timings as a simple aligned table for the report."""
    if not STAGE_TIMINGS:
        return ""
    width = max(_NAME_WIDTH, max(len(name) for name, _ in STAGE_TIMINGS))
    total = sum(t for _, t in STAGE_TIMINGS)
    lines = [
        "",
        "Per-stage timings",
        f"  {'stage'.ljust(width)}   elapsed",
        f"  {'-' * width}   -------",
    ]
    lines += [f"  {name.ljust(width)}   {t:6.1f}s" for name, t in STAGE_TIMINGS]
    lines.append(f"  {'TOTAL'.ljust(width)}   {total:6.1f}s")
    return "\n".join(lines)
