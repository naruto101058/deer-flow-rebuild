from copy import deepcopy

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from deerflow.models import assistant_payload_replay as replay


def test_copy_preserves_empty_string_and_skips_missing_fields():
    ai = AIMessage(
        content="ok",
        additional_kwargs={"x": "", "y": None},
    )
    row = {"role": "assistant", "y": "keep"}

    for key in ("x", "y", "z"):
        replay.restore_additional_kwargs_field(row, ai, key)

    assert row == {"role": "assistant", "x": "", "y": "keep"}


def test_restore_reasoning_content():
    ai = AIMessage(
        content="ok",
        additional_kwargs={"reasoning_content": "A", "other": "skip"},
    )
    row = {"role": "assistant", "content": "ok"}

    replay.restore_reasoning_content(row, ai)

    assert row == {"role": "assistant", "content": "ok", "reasoning_content": "A"}

def _ai(content, marker, *, call_id=None):
    calls = []
    if call_id is not None:
        calls.append({"id": call_id, "name": "lookup", "args": {}})
    return AIMessage(
        content=content,
        additional_kwargs={"reasoning_content": marker},
        tool_calls=calls,
    )


def test_only_assistant_gets_the_callback():
    original = [
        HumanMessage(content="查一下"),
        _ai("", "A", call_id="c1"),
        ToolMessage(content="5", tool_call_id="c1"),
    ]
    rows = [
        {"role": "user", "content": "查一下"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
        {"role": "tool", "content": "5", "tool_call_id": "c1"},
    ]
    before = deepcopy(original)
    expected = deepcopy(rows)
    expected[1]["label"] = "A"
    calls = []

    def mark(row, ai):
        calls.append(row["role"])
        row["label"] = ai.additional_kwargs["reasoning_content"]

    replay.restore_assistant_payloads(rows, original, mark)

    assert calls == ["assistant"]
    assert rows == expected
    assert original == before


def test_repeated_text_uses_each_original_once():
    original = [_ai("好", "A"), _ai("好", "B")]
    rows = [{"role": "assistant", "content": "好"} for _ in range(2)]

    replay.restore_assistant_payloads(rows, original, replay.restore_reasoning_content)

    assert [row["reasoning_content"] for row in rows] == ["A", "B"]

def test_missing_first_assistant_gets_the_second_marker():
    original = [_ai("第一条", "A"), _ai("第二条", "B")]
    rows = [{"role": "assistant", "content": "第二条"}]

    replay.restore_assistant_payloads(rows, original, replay.restore_reasoning_content)

    assert rows[0]["reasoning_content"] == "B"


def test_tool_ids_distinguish_empty_messages():
    original = [_ai("", "A", call_id="c1"), _ai("", "B", call_id="c2")]
    rows = [{"role": "assistant", "content": "", "tool_calls": [{"id": "c2"}]}]

    replay.restore_assistant_payloads(rows, original, replay.restore_reasoning_content)

    assert rows[0]["reasoning_content"] == "B"


def test_structured_content_ignores_dictionary_key_order():
    original = [
        _ai([{"type": "text", "text": "one"}], "A"),
        _ai([{"type": "text", "text": "two"}], "B"),
    ]
    rows = [{"role": "assistant", "content": [{"text": "two", "type": "text"}]}]

    replay.restore_assistant_payloads(rows, original, replay.restore_reasoning_content)

    assert rows[0]["reasoning_content"] == "B"


@pytest.mark.parametrize("has_tail", [True, False])
def test_fallback_scans_forward_without_wrapping(has_tail):
    original = [_ai("", "A"), _ai("唯一", "B")]
    if has_tail:
        original.append(_ai("", "C"))
    rows = [
        {"role": "assistant", "content": "唯一"},
        {"role": "assistant", "content": ""},
    ]

    replay.restore_assistant_payloads(rows, original, replay.restore_reasoning_content)

    assert rows[0]["reasoning_content"] == "B"
    if has_tail:
        assert rows[1]["reasoning_content"] == "C"
    else:
        assert "reasoning_content" not in rows[1]


def test_reordered_unique_messages_can_match_an_earlier_index():
    original = [_ai("第一条", "A"), _ai("第二条", "B")]
    rows = [
        {"role": "assistant", "content": "第二条"},
        {"role": "assistant", "content": "第一条"},
    ]

    replay.restore_assistant_payloads(rows, original, replay.restore_reasoning_content)

    assert [row["reasoning_content"] for row in rows] == ["B", "A"]