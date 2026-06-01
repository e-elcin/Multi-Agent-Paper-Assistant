import logging
import re

import ollama

from src.utils.tracing import get_current_stage

# Every agent funnels through this client, so logging the prompt + response here
# once gives reasoning visibility for all six agents (Level 2). Emitted at DEBUG
# (the --debug tier); the INFO trace from src/utils/tracing.py is unaffected.
logger = logging.getLogger("paper_assistant.llm")

# Prompts lead with the full paper text, which is identical across agents and
# huge (tens of KB); dumping it whole on every call buries the terminal. We log
# the head + tail so you still see the paper opening *and* the agent-specific
# instruction (which sits at the end of the prompt), with the middle elided.
# Set to 0 to log prompts in full. Responses are always logged whole — they are
# the reasoning you actually want to read.
_MAX_PROMPT_LOG_CHARS = 1600

# qwen3 supports native <think>...</think> CoT reasoning.
# gemma3 is kept for vision — it does not emit thinking tags.
TEXT_MODEL = "qwen2.5:3b"
VISION_MODEL = "gemma3:4b"

# qwen3:4b supports up to 32K context; gemma3:4b vision path only needs 8K.
_TEXT_NUM_CTX = 32768
_VISION_NUM_CTX = 8192

# Regex to extract <think>...</think> blocks emitted by qwen3.
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)

# Only these agents use thinking mode — the others disable it via think=False
# to avoid massive token overhead on simple extraction/summarization tasks.
_THINKING_STAGES = {"CRITIC", "REVIEWER"}

# Accumulated CoT traces: {stage_name: [thinking_block, ...]}
# Populated automatically on every text_call(); read by main.py after the run.
_thinking_traces: dict[str, list[str]] = {}


def get_thinking_traces() -> dict[str, list[str]]:
    """Return all CoT traces collected during this pipeline run."""
    return dict(_thinking_traces)


def clear_thinking_traces() -> None:
    """Reset traces — called by setup_logging so each run starts clean."""
    _thinking_traces.clear()


def _parse_thinking(text: str) -> tuple[str, str]:
    """Split model output into (reasoning, answer).

    Looks for a REASONING: / ANSWER: delimiter pattern injected by the CRITIC
    and REVIEWER instructions. If the model followed the format, the reasoning
    block is captured for thinking.md and the answer is returned clean to the
    pipeline. Falls back gracefully: if no ANSWER: marker is found, the full
    text is used as the answer and reasoning is empty.
    """
    upper = text.upper()
    answer_idx = upper.find("\nANSWER:")
    if answer_idx == -1:
        # Model didn't follow the format — return full text as answer
        return "", text.strip()

    reasoning_idx = upper.find("REASONING:")
    if reasoning_idx != -1:
        reasoning = text[reasoning_idx + len("REASONING:"):answer_idx].strip()
    else:
        reasoning = ""

    answer = text[answer_idx + len("\nANSWER:"):].strip()
    return reasoning, answer


def _preview(text: str) -> str:
    """Return text whole, or head + tail with the middle elided if it's long."""
    if _MAX_PROMPT_LOG_CHARS <= 0 or len(text) <= _MAX_PROMPT_LOG_CHARS:
        return text
    head = _MAX_PROMPT_LOG_CHARS // 3
    tail = _MAX_PROMPT_LOG_CHARS - head
    omitted = len(text) - head - tail
    return f"{text[:head]}\n... [{omitted:,} chars omitted] ...\n{text[-tail:]}"


def _log_call(model: str, prompt: str, response: str, image_path: str = None) -> None:
    """Log a model call's prompt and full response at DEBUG."""
    if not logger.isEnabledFor(logging.DEBUG):
        return
    img = f"\nIMAGE: {image_path}" if image_path else ""
    logger.debug(
        "\n--- %s call ---%s\nPROMPT:\n%s\nRESPONSE (%d chars):\n%s\n--- end ---",
        model, img, _preview(prompt), len(response), response,
    )


def text_call(prompt: str) -> str:
    """Call the text model and return the answer with <think> blocks stripped.

    Thinking mode (CoT) is enabled only for stages in _THINKING_STAGES.
    All other agents pass think=False to avoid the token overhead of reasoning
    on straightforward extraction tasks (summarize, methodology, planner, etc.).
    The chain-of-thought content is saved to _thinking_traces keyed by stage.
    """
    stage = get_current_stage()
    response = ollama.chat(
        model=TEXT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"num_ctx": _TEXT_NUM_CTX},
    )
    raw = response.message.content
    thinking, answer = _parse_thinking(raw)

    if thinking:
        _thinking_traces.setdefault(stage, []).append(thinking)

    _log_call(TEXT_MODEL, prompt, raw)
    return answer


def image_call(prompt: str, image_path: str) -> str:
    response = ollama.chat(
        model=VISION_MODEL,
        messages=[{
            "role": "user",
            "content": prompt,
            "images": [image_path],
        }],
        options={"num_ctx": _VISION_NUM_CTX},
    )
    content = response.message.content
    _log_call(VISION_MODEL, prompt, content, image_path=image_path)
    return content
