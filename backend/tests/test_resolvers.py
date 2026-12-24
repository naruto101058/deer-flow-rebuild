import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_deepseek import ChatDeepSeek

from deerflow.reflection.resolvers import resolve_class


def test_resolve_class_returns_chat_model_class():
    result = resolve_class("langchain_deepseek:ChatDeepSeek", BaseChatModel)
    assert result is ChatDeepSeek


def test_resolve_class_without_base_class():
    assert resolve_class("builtins:dict") is dict


def test_resolve_class_rejects_invalid_paths():
    invalid_paths = [
        "langchain_deepseek.ChatDeepSeek",
        ":ChatDeepSeek",
        "langchain_deepseek:",
        "langchain_deepseek:ChatDeepSeek:extra",
        ".langchain_deepseek:ChatDeepSeek",
        "langchain_deepseek :ChatDeepSeek",
    ]

    for class_path in invalid_paths:
        with pytest.raises(ImportError, match="Invalid class path"):
            resolve_class(class_path)


def test_resolve_class_rejects_missing_module():
    with pytest.raises(ImportError, match="Cannot import module") as exc_info:
        resolve_class("deerflow_missing_module_for_test:SomeClass")

    assert isinstance(exc_info.value.__cause__, ModuleNotFoundError)


def test_resolve_class_rejects_missing_attribute():
    with pytest.raises(ImportError, match="NoSuchClass"):
        resolve_class("json:NoSuchClass")


def test_resolve_class_rejects_non_class():
    with pytest.raises(ValueError, match="not a class"):
        resolve_class("json:loads")


def test_resolve_class_rejects_wrong_base_class():
    with pytest.raises(ValueError, match="not a subclass"):
        resolve_class("builtins:dict", BaseChatModel)