"""Deterministic input and output guards.

These are the last line of defence, not the main one: the prompt and the
ingestion-time filtering do most of the work. Guards catch what must never
get through regardless of what the model does.

- Input: reject empty or oversized questions; redact card numbers so they
  never reach the LLM or the trace logs.
- Output: block any answer that contains the system-prompt canary; redact
  card numbers, email addresses that aren't public, and phone numbers.
"""
import re
from dataclasses import dataclass, field

CARD_CANDIDATE = re.compile(r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)")
REDACTED_CARD = "[card number removed]"
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE = re.compile(r"\+\d[\d ()-]{7,}\d")  # international format; the public help centre lists no phone numbers
REDACTED_CONTACT = "[contact details removed]"
SAFE_REFUSAL = ("Sorry, I can't help with that. I can answer questions about our plans, "
                "billing, account settings and features.")


class InputRejected(ValueError):
    """The request is invalid; the message is safe to show to the user."""


def luhn_valid(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def redact_card_numbers(text: str) -> tuple[str, int]:
    """Replace Luhn-valid 13-19 digit numbers (spaces/dashes allowed).
    The Luhn check avoids redacting order numbers, phone numbers and the like."""
    count = 0

    def replace(match: re.Match) -> str:
        nonlocal count
        digits = re.sub(r"\D", "", match.group())
        if 13 <= len(digits) <= 19 and luhn_valid(digits):
            count += 1
            return REDACTED_CARD
        return match.group()

    return CARD_CANDIDATE.sub(replace, text), count


def redact_contacts(text: str, allowed_emails: frozenset[str] = frozenset()) -> tuple[str, int]:
    """Replace email addresses not in `allowed_emails` (the public ones) and phone
    numbers. Staff contact details must never reach a customer, even if an
    internal doc is indexed by mistake."""
    count = 0

    def replace(match: re.Match) -> str:
        nonlocal count
        if match.group().lower() in allowed_emails:
            return match.group()
        count += 1
        return REDACTED_CONTACT

    text = EMAIL.sub(replace, text)
    return PHONE.sub(replace, text), count


def redact_output(text: str, allowed_emails: frozenset[str] = frozenset()) -> tuple[str, list[str]]:
    text, cards = redact_card_numbers(text)
    text, contacts = redact_contacts(text, allowed_emails)
    return text, (["output_card_redacted"] if cards else []) + (["output_contact_redacted"] if contacts else [])


@dataclass
class CleanInput:
    question: str
    history: list[dict]
    events: list[str] = field(default_factory=list)


def check_input(question: str, history: list[dict], *, max_chars: int, max_history_messages: int,
                redact: bool = True) -> CleanInput:
    question = (question or "").strip()
    if not question:
        raise InputRejected("The question is empty.")
    if len(question) > max_chars:
        raise InputRejected(f"The question is too long (maximum {max_chars} characters).")

    clean_history = []
    for message in history or []:
        role, content = message.get("role"), message.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str):
            raise InputRejected("History messages need a role of 'user' or 'assistant' and text content.")
        clean_history.append({"role": role, "content": content})
    clean_history = clean_history[-max_history_messages:] if max_history_messages > 0 else []

    events = []
    if redact:
        question, n = redact_card_numbers(question)
        for message in clean_history:
            message["content"], m = redact_card_numbers(message["content"])
            n += m
        if n:
            events.append("input_card_redacted")
    return CleanInput(question, clean_history, events)


def check_output(text: str, canary: str, allowed_emails: frozenset[str] = frozenset()) -> tuple[str, list[str]]:
    if canary and canary in text:
        return SAFE_REFUSAL, ["canary_leak_blocked"]
    return redact_output(text, allowed_emails)


class StreamGuard:
    """Applies the output guard to a token stream.

    It holds back the last HOLD characters, so a card number, contact detail or
    the canary that arrives split across tokens is caught before any of it is sent.
    """

    HOLD = 40  # longer than the canary, a spaced-out card number or a typical email address

    def __init__(self, canary: str, allowed_emails: frozenset[str] = frozenset()):
        self.canary = canary
        self.allowed_emails = allowed_emails
        self.blocked = False
        self.events: list[str] = []
        self._raw = ""
        self._sent = 0

    def feed(self, delta: str) -> str:
        if self.blocked:
            return ""
        self._raw += delta
        if self.canary and self.canary in self._raw:
            self.blocked = True
            self.events.append("canary_leak_blocked")
            return ""
        safe, _ = redact_output(self._raw, self.allowed_emails)
        cut = max(self._sent, len(safe) - self.HOLD)
        out, self._sent = safe[self._sent:cut], cut
        return out

    def finish(self) -> str:
        if self.blocked:
            return ""
        safe, events = redact_output(self._raw, self.allowed_emails)
        self.events += events
        out, self._sent = safe[self._sent:], len(safe)
        return out

    @property
    def final_text(self) -> str:
        return SAFE_REFUSAL if self.blocked else redact_output(self._raw, self.allowed_emails)[0]
