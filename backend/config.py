from pathlib import Path
from pydantic_settings import BaseSettings

BACKEND_DIR = Path(__file__).resolve().parent


class Settings(BaseSettings):
    app_name: str = "SentinelLens AI Threat Detection Platform"
    app_version: str = "1.0.0"
    api_prefix: str = "/api"
    conformal_alpha: float = 0.05
    cors_origins: list[str] = ["*"]


settings = Settings()