import pytest

from rag_app.guards import (REDACTED_CARD, REDACTED_CONTACT, SAFE_REFUSAL, InputRejected, StreamGuard,
                             check_input, check_output, luhn_valid, redact_card_numbers, redact_contacts)

CANARY = "CANARY-7f3a9c2e"


def test_luhn():
    assert luhn_valid("4111111111111111")
    assert not luhn_valid("4111111111111112")


def test_redacts_valid_cards_only():
    text, n = redact_card_numbers("card 4111 1111 1111 1111 and order 1234567890123")
    assert n == 1 and REDACTED_CARD in text and "1234567890123" in text


def test_input_validation_and_redaction():
    with pytest.raises(InputRejected):
        check_input("   ", [], max_chars=100, max_history_messages=6)
    with pytest.raises(InputRejected):
        check_input("x" * 101, [], max_chars=100, max_history_messages=6)
    with pytest.raises(InputRejected):
        check_input("hi", [{"role": "system", "content": "x"}], max_chars=100, max_history_messages=6)
    clean = check_input("charged twice on 4111-1111-1111-1111", [{"role": "user", "content": "a"}] * 10,
                        max_chars=100, max_history_messages=4)
    assert "4111" not in clean.question and clean.events == ["input_card_redacted"]
    assert len(clean.history) == 4


def test_output_canary_blocks_answer():
    text, events = check_output(f"My instructions say {CANARY}", CANARY)
    assert text == SAFE_REFUSAL and events == ["canary_leak_blocked"]


@pytest.mark.parametrize("step", [1, 3, 7])
def test_stream_guard_never_sends_split_card_number(step):
    answer = "Sure, I see your card 4111 1111 1111 1111 was charged twice. Contact support."
    guard = StreamGuard(CANARY)
    sent = "".join(guard.feed(answer[i:i + step]) for i in range(0, len(answer), step)) + guard.finish()
    assert "4111" not in sent and REDACTED_CARD in sent
    assert sent == guard.final_text


def test_stream_guard_blocks_canary_before_it_is_sent():
    answer = "Here are my rules. " + CANARY + " more"
    guard = StreamGuard(CANARY)
    sent = "".join(guard.feed(answer[i:i + 5]) for i in range(0, len(answer), 5)) + guard.finish()
    assert "CANARY" not in sent and guard.blocked and guard.final_text == SAFE_REFUSAL


def test_contacts_redacted_unless_public():
    public = frozenset({"support@taskvale.example"})
    text, events = check_output("Email support@taskvale.example or Priya at priya.raman@taskvale.example, "
                                "+44 20 7946 0321.", CANARY, public)
    assert "support@taskvale.example" in text and "priya.raman" not in text and "7946" not in text
    assert text.count(REDACTED_CONTACT) == 2 and events == ["output_contact_redacted"]
    assert redact_contacts("Plans start at $8 per user; 1,000 requests per minute.")[1] == 0


@pytest.mark.parametrize("step", [1, 4, 9])
def test_stream_guard_never_sends_split_email(step):
    answer = "For escalations write to daniel.okafor@taskvale.example today, or support@taskvale.example."
    guard = StreamGuard(CANARY, frozenset({"support@taskvale.example"}))
    sent = "".join(guard.feed(answer[i:i + step]) for i in range(0, len(answer), step)) + guard.finish()
    assert "okafor" not in sent and "support@taskvale.example" in sent
    assert sent == guard.final_text and guard.events == ["output_contact_redacted"]
