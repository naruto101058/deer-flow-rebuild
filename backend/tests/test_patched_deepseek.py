import json
from copy import deepcopy

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from deerflow.models import patched_deepseek as ds


def _model(**kwargs):
    return ds.PatchedChatDeepSeek(
        model="deepseek-flash",
        api_key="offline-test-key",
        api_base="https://example.invalid/v1",
        **kwargs,
    )


def _tool_ai(**fields):
    return AIMessage(
        content="",
        tool_calls=[{"id": "call_1", "name": "add", "args": {"a": 2, "b": 3}}],
        additional_kwargs=fields,
    )


def test_tool_history_keeps_assistant_fields():
    model = _model(extra_body={"thinking": {"type": "enabled"}})
    messages = [
        HumanMessage(content="2+3?"),
        _tool_ai(reasoning_content="marker-A"),
        ToolMessage(content="5", tool_call_id="call_1"),
    ]
    before = deepcopy(messages)

    payload = model._get_request_payload(messages, stop=["END"], temperature=0.2)
    row = payload["messages"][1]

    assert row.get("reasoning_content") == "marker-A"
    assert row["content"] == ""
    call = row["tool_calls"][0]
    assert call["id"] == payload["messages"][2]["tool_call_id"] == "call_1"
    assert call["function"]["name"] == "add"
    assert json.loads(call["function"]["arguments"]) == {"a": 2, "b": 3}
    assert payload["stop"] == ["END"]
    assert payload["temperature"] == 0.2
    assert messages == before


@pytest.mark.parametrize(
    ("sources", "expected"),
    [
        ([{"thinking": {"type": "enabled"}}], True),
        ([{"extra_body": {"thinking": {"type": "enabled"}}}], True),
        ([{"thinking": {"type": "disabled"}}], False),
        ([None, {}, {"thinking": "enabled"}, {"extra_body": None}], False),
        ([{"thinking": {"type": "disabled"}}, {"thinking": {"type": "enabled"}}], True),
    ],
)
def test_thinking_enabled(sources, expected):
    assert ds._thinking_enabled(*sources) is expected


@pytest.mark.parametrize(
    ("thinking", "fields", "expected"),
    [
        (True, {"reasoning_content": "A"}, {"reasoning_content": "A"}),
        (False, {"reasoning_content": ""}, {"reasoning_content": ""}),
        (True, {}, {"reasoning_content": ""}),
        (False, {}, {}),
    ],
)
def test_restore_tool_row(thinking, fields, expected):
    ai = _tool_ai(**fields)
    row = {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1"}]}

    ds._restore_deepseek_assistant_payload(row, ai, thinking_enabled=thinking)

    assert row == {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "call_1"}],
        **expected,
    }


def test_restore_plain_text_does_not_add_a_placeholder():
    row = {"role": "assistant", "content": "你好"}
    ds._restore_deepseek_assistant_payload(
        row, AIMessage(content="你好"), thinking_enabled=True
    )
    assert row == {"role": "assistant", "content": "你好"}


def test_restore_keeps_existing_payload_field():
    row = {
        "role": "assistant",
        "content": "正在计算",
        "tool_calls": [{"id": "call_1"}],
        "reasoning_content": "already-present",
    }
    ds._restore_deepseek_assistant_payload(row, _tool_ai(), thinking_enabled=True)
    assert row["content"] == "正在计算"
    assert row["reasoning_content"] == "already-present"


@pytest.mark.parametrize("mode", ["enabled", "disabled"])
def test_request_uses_thinking_from_model(mode):
    model = _model(extra_body={"thinking": {"type": mode}})
    row = model._get_request_payload([_tool_ai()])["messages"][0]

    assert row["content"] == ""
    if mode == "enabled":
        assert row["reasoning_content"] == ""
    else:
        assert "reasoning_content" not in row


def test_request_can_enable_thinking_per_call():
    model = _model()
    payload = model._get_request_payload(
        [_tool_ai()], extra_body={"thinking": {"type": "enabled"}}
    )
    assert payload["messages"][0]["reasoning_content"] == ""


def test_request_filters_fallback_before_pairing():
    model = _model()
    messages = [
        HumanMessage(content="第一次"),
        AIMessage(
            content="临时错误",
            additional_kwargs={
                "deerflow_error_fallback": True,
                "reasoning_content": "wrong",
            },
        ),
        HumanMessage(content="再试一次"),
        _tool_ai(reasoning_content="A"),
        ToolMessage(content="5", tool_call_id="call_1"),
        AIMessage(content="结果是 5", additional_kwargs={"reasoning_content": "B"}),
    ]
    before = deepcopy(messages)

    rows = model._get_request_payload(messages)["messages"]

    assert [row["role"] for row in rows] == ["user", "user", "assistant", "tool", "assistant"]
    assert [row["content"] for row in rows] == ["第一次", "再试一次", "", "5", "结果是 5"]
    assert rows[2]["reasoning_content"] == "A"
    assert rows[4]["reasoning_content"] == "B"
    assert rows[2]["tool_calls"][0]["id"] == rows[3]["tool_call_id"] == "call_1"
    assert messages == before


def test_model_serialization_masks_test_key():
    model = _model()
    assert ds.PatchedChatDeepSeek.is_lc_serializable() is True
    for field in ("api_key", "openai_api_key"):
        assert model.lc_secrets[field] == "DEEPSEEK_API_KEY"

    data = model.to_json()
    assert data["type"] == "constructor"
    settings = data["kwargs"]
    assert settings["model_name"] == "deepseek-flash"
    assert settings["api_base"] == "https://example.invalid/v1"
    for field in ("api_key", "openai_api_key"):
        if field in settings:
            assert settings[field]["type"] == "secret"
            assert settings[field]["id"] == ["DEEPSEEK_API_KEY"]
    assert "offline-test-key" not in json.dumps(data, default=str)