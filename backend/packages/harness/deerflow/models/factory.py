from langchain_core.language_models.chat_models import BaseChatModel
from deerflow.config.app_config import AppConfig
from deerflow.reflection.resolvers import resolve_class
#模型名称 → 找到配置 → 找到类 → 提取参数 → 创建实例 → 返回实例
def create_chat_model(name: str | None = None, *, app_config: AppConfig) -> BaseChatModel:
    # 1. 未指定名称时，选择第一项
    if name is None:
        name = app_config.models[0].name
    # 2. 查找对应配置
    model_config = app_config.get_model_config(name)
    if model_config is None:
        raise ValueError(f"Model {name!r} not found in config")
    # 3. 根据配置找到模型类
    model_class = resolve_class(model_config.use, BaseChatModel)
    # 4. 提取真正的构造参数
    settings = model_config.model_dump(
            exclude = {'name','use'},
            exclude_none = True,
        )
    # 5. 创建并返回模型实例
    model_instance = model_class(**settings)
    return model_instance
