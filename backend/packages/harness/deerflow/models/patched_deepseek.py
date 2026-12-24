from typing import Any

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage
from langchain_deepseek import ChatDeepSeek

from deerflow.models.assistant_payload_replay import (
    restore_assistant_payloads,
    restore_reasoning_content,
)


def _thinking_enabled(*sources: Any) -> bool:
    for source in sources:
        if not isinstance(source, dict):
            continue

        thinking = source.get("thinking")
        if isinstance(thinking, dict) and thinking.get("type") == "enabled":
            return True

        extra_body = source.get("extra_body")
        if isinstance(extra_body, dict):
            nested = extra_body.get("thinking")
            if isinstance(nested, dict) and nested.get("type") == "enabled":
                return True

    return False


def _restore_deepseek_assistant_payload(
    payload_msg: dict[str, Any],
    orig_msg: AIMessage,
    *,
    thinking_enabled: bool,
) -> None:
    restore_reasoning_content(payload_msg, orig_msg)
    has_tool_calls = bool(payload_msg.get("tool_calls"))

    if has_tool_calls and payload_msg.get("content") is None:
        payload_msg["content"] = ""

    if thinking_enabled and has_tool_calls and "reasoning_content" not in payload_msg:
        payload_msg["reasoning_content"] = ""


class PatchedChatDeepSeek(ChatDeepSeek):
    def _get_request_payload(
        self,
        input_: LanguageModelInput,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        original_messages = self._convert_input(input_).to_messages()
        request_messages = []
        for message in original_messages:
            if isinstance(message, AIMessage) and (
                message.additional_kwargs or {}
            ).get("deerflow_error_fallback"):
                continue
            request_messages.append(message)

        payload = super()._get_request_payload(request_messages, stop=stop, **kwargs)

        enabled = _thinking_enabled(
            payload,
            kwargs,
            {"extra_body": getattr(self, "extra_body", None)},
        )

        def restore(row: dict[str, Any], ai: AIMessage) -> None:
            _restore_deepseek_assistant_payload(row, ai, thinking_enabled=enabled)

        restore_assistant_payloads(
            payload.get("messages", []),
            request_messages,
            restore,
        )
        return payload

    @classmethod
    def is_lc_serializable(cls) -> bool:
        return True

    @property
    def lc_secrets(self) -> dict[str, str]:
        return {
            "api_key": "DEEPSEEK_API_KEY",
            "openai_api_key": "DEEPSEEK_API_KEY",
        }