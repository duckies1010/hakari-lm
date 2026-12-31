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
    # Plan 13 Level 5 MCP Weighted Tool Budget & Machine-Speed Velocity Defense
    hakari_tool_read_cost: int = Field(default=1, ge=1, le=20)
    hakari_tool_write_cost: int = Field(default=4, ge=1, le=50)
    hakari_max_tool_cost_per_turn: int = Field(default=6, ge=1, le=100)
    hakari_max_write_tools_per_turn: int = Field(default=1, ge=1, le=10)
    hakari_velocity_enabled: bool = False
    hakari_velocity_window_seconds: float = Field(default=60.0, gt=0.0, le=3600.0)
    hakari_velocity_max_strikes: int = Field(default=5, ge=1, le=100)
    hakari_velocity_max_tool_cost_per_min: int = Field(default=20, ge=1, le=500)
    hakari_velocity_max_actors: int = Field(default=1000, ge=10, le=50_000)
    hakari_velocity_auto_revoke_jti: bool = True


@lru_cache
def get_settings() -> Settings:
    return Settings()
