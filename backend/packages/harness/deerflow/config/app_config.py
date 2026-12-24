from pathlib import Path
import yaml
from pydantic import BaseModel,Field
from deerflow.config.model_config import ModelConfig
# 读取 YAML 文件 → 生成 AppConfig → 按名称找到 ModelConfig
class AppConfig(BaseModel):
    models: list[ModelConfig] = Field(min_length=1)

    @classmethod
    def from_file(cls,path: str | Path) -> "AppConfig":
        content = Path(path).read_text(encoding="utf-8")
        data = yaml.safe_load(content)
        return cls.model_validate(data)

    def get_model_config(self,name:str) -> ModelConfig | None:
        for model_config in self.models:
            if model_config.name == name:
                return model_config
        return None
