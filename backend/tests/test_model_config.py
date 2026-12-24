import pytest
from pydantic import ValidationError
from deerflow.config.model_config import ModelConfig
def test_model_config_accepts_vaild_data():
    data = {
        "name": "deepseek-main",
        "use": "langchain_deepseek:ChatDeepSeek",
        "model": "deepseek-flash",
        "timeout": 30,
    }

    # 执行：把字典转换为配置对象
    config = ModelConfig.model_validate(data)

    # 断言：字段保留，显式设置的参数生效
    assert config.name == "deepseek-main"
    assert config.use == "langchain_deepseek:ChatDeepSeek"
    assert config.model == "deepseek-flash"
    assert config.timeout == 30

def test_model_config_requires_model():
    data = {
        "name": "deepseek-main",
        "use": "langchain_deepseek:ChatDeepSeek",
    }

    with pytest.raises(ValidationError) as exc_info:
        ModelConfig.model_validate(data)

    # 确认错误确实来自model缺失
    error = exc_info.value.errors()[0]
    assert error["loc"] == ("model",)
    assert error["type"] == "missing"

def test_model_config_uses_defaults():
    # 只传必填字段，省略四个可选字段
    data = {
        "name": "deepseek-main",
        "use": "langchain_deepseek:ChatDeepSeek",
        "model": "deepseek-flash",
    }

    config = ModelConfig.model_validate(data)

    assert config.api_base is None
    assert config.timeout == 60
    assert config.max_retries == 0
    assert config.extra_body is None