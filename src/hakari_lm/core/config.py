from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized, validated application configuration loaded from .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ollama_api_base: str = "http://localhost:11434"
    hakari_target_model: str = "ollama_chat/qwen2.5:7b"
    hakari_target_temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    hakari_session_ttl: float = Field(default=1800.0, gt=0)
    hakari_max_sessions: int = Field(default=500, ge=1)
    hakari_jwt_secret: str | None = None
    hakari_jwt_ttl_seconds: int = Field(default=1800, gt=0)
    hakari_jwt_max_keys: int = Field(default=2, ge=1, le=10)
    hakari_jwt_issuer: str = "hakari-shopbot"
    hakari_jwt_audience: str = "hakari-shopbot-api"
    hakari_audit_log_path: str = "logs/security_audit.jsonl"
    # CWE-208 Timing Side-Channel & Block-Oracle Defense (Level 2 Guardrails)
    hakari_min_block_delay_ms: float = Field(default=0.0, ge=0.0, le=5000.0)
    hakari_block_jitter_ms: float = Field(default=0.0, ge=0.0, le=2000.0)
    hakari_uniform_block_message: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
