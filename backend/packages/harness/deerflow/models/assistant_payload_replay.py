import json
from collections.abc import Callable,Sequence
from typing import Any
from langchain_core.messages import AIMessage, BaseMessage

def restore_additional_kwargs_field(
    payload_msg: dict[str, Any], orig_msg: AIMessage, field_name: str
) -> None:
    value = orig_msg.additional_kwargs.get(field_name)
    if value is not None:
        payload_msg[field_name] = value


def restore_reasoning_content(
    payload_msg: dict[str, Any], orig_msg: AIMessage
) -> None:
    restore_additional_kwargs_field(payload_msg, orig_msg, "reasoning_content")

AssistantPayloadRestorer = Callable[[dict[str, Any], AIMessage], None]


def restore_assistant_payloads(
    payload_messages: Sequence[dict[str, Any]],
    original_messages: Sequence[BaseMessage],
    restore: AssistantPayloadRestorer,
) -> None:
    ai_messages = [m for m in original_messages if isinstance(m, AIMessage)]
    assistant_payloads = [m for m in payload_messages if m.get("role") == "assistant"]
    used_ai_indexes: set[int] = set()

    for ordinal, row in enumerate(assistant_payloads):
        ai = _match_ai_message(row, ai_messages, used_ai_indexes, ordinal)
        if ai is not None:
            restore(row, ai)


def _next_unused_index_at_or_after(
    count: int, used_ai_indexes: set[int], start: int
) -> int | None:
    for index in range(start, count):
        if index not in used_ai_indexes:
            return index
    return None


def _match_ai_message(
    payload_msg: dict[str, Any],
    ai_messages: Sequence[AIMessage],
    used_ai_indexes: set[int],
    fallback_ordinal: int,
) -> AIMessage | None:
    key = _assistant_signature(payload_msg)
    if key is not None:
        matches = []
        for index, ai in enumerate(ai_messages):
            if index not in used_ai_indexes and _ai_signature(ai) == key:
                matches.append(index)

        if len(matches) == 1:
            index = matches[0]
            used_ai_indexes.add(index)
            return ai_messages[index]

    index = _next_unused_index_at_or_after(
        len(ai_messages), used_ai_indexes, fallback_ordinal
    )
    if index is None:
        return None
    used_ai_indexes.add(index)
    return ai_messages[index]

def _tool_call_ids(tool_calls: Sequence[Any]) -> tuple[str, ...]:
    ids = []
    for call in tool_calls:
        if isinstance(call, dict):
            call_id = call.get("id")
            if isinstance(call_id, str) and call_id:
                ids.append(call_id)
    return tuple(ids)


def _stable_repr(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    except TypeError:
        return repr(value)


def _signature(content: Any, tool_call_ids: tuple[str, ...]) -> tuple[str, str] | None:
    if content in (None, "") and not tool_call_ids:
        return None
    return (_stable_repr(content), "|".join(tool_call_ids))


def _assistant_signature(payload_msg: dict[str, Any]) -> tuple[str, str] | None:
    calls = payload_msg.get("tool_calls") or []
    return _signature(payload_msg.get("content"), _tool_call_ids(calls))


def _ai_signature(message: AIMessage) -> tuple[str, str] | None:
    calls = message.tool_calls or message.additional_kwargs.get("tool_calls") or []
    return _signature(message.content, _tool_call_ids(calls))