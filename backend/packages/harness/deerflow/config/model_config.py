from pydantic import BaseModel

class ModelConfig(BaseModel):
    name: str
    use: str
    model: str
    api_base: str | None = None
    timeout: float = 60
    max_retries: int = 0
    extra_body: dict | None = None