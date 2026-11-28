"""Talking to the course model: every question is a fresh, short conversation.

The starter agent kept one long chat and resent all of it on every step, so the budget went on
re-reading files. Here each question is sent on its own (a system and a user message, at most one
follow-up), and every phase has its own token cap.
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path

from minisweagent.exceptions import FormatError, LimitsExceeded

HEREDOC = re.compile(r"cat\s*>+\s*([^\s<]+)\s*<<-?\s*['\"]?(\w+)['\"]?[ \t]*\n(.*?)\n\2[ \t]*(?:\n|$)", re.S)
FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)

_unbilled_lock = threading.Lock()
_unbilled = [0]


def unbilled_tokens() -> int:
    """Tokens of replies the budget wrapper never counted (the reply had no tool call).

    We spend them anyway, so every phase plans as if they were billed.
    """
    with _unbilled_lock:
        return _unbilled[0]


def _add_unbilled(response: dict) -> None:
    usage = (response or {}).get("usage") or {}
    tokens = int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0)
    with _unbilled_lock:
        _unbilled[0] += tokens


class Budget:
    """Token cap of one phase, measured on the course model's own counter."""

    def __init__(self, model, cap: int, reserve: int = 12000):
        self.model = model
        self.cap = cap
        self.reserve = reserve
        self._start = model.total_tokens + unbilled_tokens()

    def used(self) -> int:
        return self.model.total_tokens + unbilled_tokens() - self._start

    def left(self) -> int:
        return min(self.cap - self.used(), self.model.tokens_left - unbilled_tokens())

    def can_query(self) -> bool:
        return self.left() > self.reserve


class Log:
    """Events and every prompt/response of one phase, saved next to the run's results."""

    def __init__(self, folder: Path | None, name: str):
        self.path = Path(folder) / f"{name}_log.json" if folder else None
        self.events: list[dict] = []
        self.calls: list[dict] = []
        self.lock = threading.Lock()

    def note(self, **event) -> None:
        event["t"] = round(time.time(), 1)
        with self.lock:
            self.events.append(event)

    def call(self, purpose: str, messages: list[dict], reply: str) -> None:
        with self.lock:
            self.calls.append({"purpose": purpose, "prompt": messages[-1]["content"], "reply": reply})

    def save(self, summary: dict) -> None:
        if not self.path:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.lock:
                data = {"summary": summary, "events": self.events, "calls": self.calls}
            self.path.write_text(json.dumps(data, indent=1, default=str))
        except OSError:
            pass


def ask(model, budget: Budget, messages: list[dict], log: Log | None = None, purpose: str = "",
        max_tokens: int | None = None) -> str | None:
    """One model call. Returns the reply text (bash commands, then any prose), or None.

    Raises LimitsExceeded when the project's budget is used up.
    """
    if not budget.can_query():
        return None
    # Deterministic replies make repeated evaluations much less dependent on sampling luck.
    kwargs = {"temperature": 0}
    if max_tokens:
        kwargs["max_tokens"] = max_tokens
    try:
        message = model.query(messages, **kwargs)
        commands = [a.get("command", "") for a in message.get("extra", {}).get("actions", [])]
        content = message.get("content") or ""
    except FormatError as error:
        extra = (error.messages[0].get("extra") if getattr(error, "messages", None) else {}) or {}
        response = extra.get("response") or {}
        _add_unbilled(response)
        try:
            content = response["choices"][0]["message"].get("content") or ""
        except (KeyError, IndexError, TypeError):
            content = ""
        commands = []
    except LimitsExceeded:
        raise
    except Exception as error:  # network or provider error after retries: skip this question
        if log:
            log.note(event="model_error", purpose=purpose, error=repr(error)[:300])
        return None
    reply = "\n".join(commands) + ("\n" + content if content else "")
    if log:
        log.call(purpose, messages, reply)
    return reply


def extract_file(reply: str | None) -> str | None:
    """The Python file in a reply: a `cat > x.py <<'EOF'` heredoc, or the longest code fence."""
    if not reply:
        return None
    for match in reversed(list(HEREDOC.finditer(reply + "\n"))):
        if match.group(1).endswith(".py"):
            return match.group(3) + "\n"
    blocks = FENCE.findall(reply)
    return max(blocks, key=len) if blocks else None


ANSWER = re.compile(r"ANSWER\s*[:=]\s*['\"]?([A-Za-z]+)")


def extract_answer(reply: str | None) -> str | None:
    """The letter in `ANSWER: B` (the last one if the model wrote several), or None."""
    if not reply:
        return None
    found = ANSWER.findall(reply)
    if not found:
        return None
    answer = found[-1].upper()
    return answer if answer == "NONE" or len(answer) == 1 else None


EVIDENCE = re.compile(r"EVIDENCE\s*[:=]\s*(.+)")
WORDS = re.compile(r"[a-z0-9]+")


def words(text: str) -> str:
    """Lower-case words joined by single spaces, so quotes survive markup and line breaks."""
    return " ".join(WORDS.findall(text.lower()))


def extract_evidence(reply: str | None) -> str:
    found = EVIDENCE.findall(reply or "")
    return found[-1].strip().strip("'\"`") if found else ""


def quote_found(quote: str, corpus: str, min_words: int = 5) -> bool:
    """Is the quote (pieces split at '...') really in the corpus, with enough words in all?"""
    pieces = [words(p) for p in re.split(r"\.\.\.|\u2026", quote)]
    pieces = [p for p in pieces if p]
    if sum(len(p.split()) for p in pieces) < min_words:
        return False
    text = f" {words(corpus)} "
    return all(f" {p} " in text for p in pieces if len(p.split()) >= 2) and \
        any(len(p.split()) >= 3 for p in pieces)
