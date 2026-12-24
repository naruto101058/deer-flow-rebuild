import pytest
from pydantic import ValidationError

from deerflow.config.app_config import AppConfig
from deerflow.config.model_config import ModelConfig


VALID_YAML = """
models:
  - name: deepseek-main
    use: langchain_deepseek:ChatDeepSeek
    model: deepseek-flash
  - name: deepseek-secondary
    use: langchain_deepseek:ChatDeepSeek
    model: deepseek-flash
    timeout: 30
"""


def test_app_config_loads_file_and_finds_model(tmp_path):
    # 准备：在临时目录写入配置文件
    config_path = tmp_path / "config.yaml"
    config_path.write_text(VALID_YAML, encoding="utf-8")

    # 执行：读取配置，并查询第二个模型
    config = AppConfig.from_file(config_path)
    selected = config.get_model_config("deepseek-secondary")

    # 检查：读取成功，且查到了正确的配置对象
    assert len(config.models) == 2
    assert isinstance(selected, ModelConfig)
    assert selected.name == "deepseek-secondary"
    assert selected.model == "deepseek-flash"
    assert selected.timeout == 30


def test_app_config_returns_none_for_unknown_name():
    config = AppConfig.model_validate({
        "models": [{
            "name": "deepseek-main",
            "use": "langchain_deepseek:ChatDeepSeek",
            "model": "deepseek-flash",
        }],
    })

    assert config.get_model_config("not-exist") is None


def test_app_config_rejects_empty_models():
    with pytest.raises(ValidationError) as exc_info:
        AppConfig.model_validate({"models": []})

    error = exc_info.value.errors()[0]
    assert error["loc"] == ("models",)
    assert error["type"] == "too_short"