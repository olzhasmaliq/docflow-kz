from __future__ import annotations

from decimal import Decimal
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "sqlite+aiosqlite:///./docflow_local.db"
    llm_provider: Literal["mock", "openai", "ollama"] = "mock"
    llm_model: str = "gpt-4o-mini"
    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "qwen2.5:7b-instruct"
    default_vat_rate: Decimal = Decimal("0.12")
    max_upload_bytes: int = 10 * 1024 * 1024  # 10 MiB upload limit
    max_pdf_pages: int = 50  # Fail-closed guard against PDF page bombs
    api_auth_token: str = ""  # Required unless DOCFLOW_DEV_MODE=1
    api_reviewer_tokens: str = ""  # Optional server-side mapping: "alice:tok1,bob:tok2" or JSON
    docflow_dev_mode: bool = False  # Must be explicitly set (=1) to run without API_AUTH_TOKEN
    llm_timeout_seconds: float = 20.0
    telegram_bot_token: str = ""
    telegram_reviewer_chat_id: str = ""  # Comma-separated chat IDs; required unless dev mode
    api_base_url: str = "http://localhost:8000"


settings = Settings()
