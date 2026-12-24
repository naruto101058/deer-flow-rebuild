from importlib import import_module

def resolve_class(class_path: str, base_class: type | None = None) -> type:
    format_hint = (f"Invalid class path {class_path!r}; expected module:ClassName")
    if class_path.count(":") != 1:
        raise ImportError(format_hint)
    module_path, class_name = class_path.split(":",1)
    if (
        not module_path
        or not class_name
        or module_path.startswith(".")
        or module_path.endswith(".")
        or any(char.isspace() for char in class_path)
    ):
        raise ImportError(format_hint)
    try:
        module = import_module(module_path)
    except ImportError as exc:
        raise ImportError(f"Cannot import module {module_path!r}") from exc
    try:
        obj = getattr(module, class_name)
    except AttributeError as exc:
        raise ImportError(
            f"Module {module_path!r} has no attribute {class_name!r}"
        ) from exc

    # 4. 检查是不是类
    if not isinstance(obj, type):
        raise ValueError(f"{class_path!r} is not a class")

    # 5. 检查继承关系
    if base_class is not None and not issubclass(obj, base_class):
        raise ValueError(
            f"{class_path!r} is not a subclass of {base_class.__name__}"
        )

    # 6. 返回类对象
    return obj