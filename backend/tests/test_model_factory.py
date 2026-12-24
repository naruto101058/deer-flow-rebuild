import pytest
from langchain_deepseek import ChatDeepSeek
from pathlib import Path
from deerflow.config.app_config import AppConfig
from deerflow.models.factory import create_chat_model
from deerflow.models.patched_deepseek import PatchedChatDeepSeek

@pytest.fixture
def app_config(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "unit-test-key")

    return AppConfig.model_validate({
        "models": [
            {
                "name": "deepseek-main",
                "use": "langchain_deepseek:ChatDeepSeek",
                "model": "deepseek-flash",
                "api_base": "https://api.deepseek.com",
                "timeout": 30,
                "max_retries": 0,
                "extra_body": {"thinking": {"type": "disabled"}},
            },
            {
                "name": "deepseek-secondary",
                "use": "langchain_deepseek:ChatDeepSeek",
                "model": "deepseek-v4-pro",
                "timeout": 45,
            },
        ],
    })


def test_factory_uses_first_model_by_default(app_config):
    model = create_chat_model(app_config=app_config)

    assert isinstance(model, ChatDeepSeek)
    assert model.model_name == "deepseek-flash"


def test_factory_selects_model_by_name(app_config):
    model = create_chat_model("deepseek-secondary", app_config=app_config)

    assert isinstance(model, ChatDeepSeek)
    assert model.model_name == "deepseek-v4-pro"
    assert model.request_timeout == 45


def test_factory_rejects_unknown_name(app_config):
    for name in ["not-exist", ""]:
        with pytest.raises(ValueError, match="not found in config") as exc_info:
            create_chat_model(name, app_config=app_config)

        assert repr(name) in str(exc_info.value)


def test_factory_passes_provider_parameters(app_config):
    model = create_chat_model("deepseek-main", app_config=app_config)

    assert model.api_base == "https://api.deepseek.com"
    assert model.request_timeout == 30
    assert model.max_retries == 0
    assert model.extra_body == {"thinking": {"type": "disabled"}}


def test_factory_does_not_pass_config_metadata(app_config):
    model = create_chat_model("deepseek-main", app_config=app_config)

    assert model.name is None
    assert "name" not in model.model_kwargs
    assert "use" not in model.model_kwargs


def test_factory_does_not_modify_config(app_config):
    before = app_config.model_dump()

    create_chat_model("deepseek-main", app_config=app_config)

    assert app_config.model_dump() == before

def test_example_config_selects_patched_deepseek(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "unit-test-key")

    config_path = Path(__file__).resolve().parents[2] / "config.example.yaml"
    config = AppConfig.from_file(config_path)
    model = create_chat_model("deepseek-main", app_config=config)

    assert type(model) is PatchedChatDeepSeek
