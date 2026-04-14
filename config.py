"""
Central configuration — loaded once at startup.
All secrets come from environment variables / .env file.

Default provider: Groq (free, fast, OpenAI-compatible API)
"""

from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ── LLM ──────────────────────────────────────────────────────────
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")

    # Primary provider: "groq" | "openai" | "anthropic"
    llm_provider: str = Field(default="groq", alias="LLM_PROVIDER")

    # Default model per provider:
    #   groq     → llama-3.3-70b-versatile  (free)
    #   openai   → gpt-4o-mini
    #   anthropic→ claude-sonnet-4-6
    llm_model: str = Field(default="llama-3.3-70b-versatile", alias="LLM_MODEL")
    llm_temperature: float = Field(default=0.2, alias="LLM_TEMPERATURE")
    llm_max_tokens: int = Field(default=4096, alias="LLM_MAX_TOKENS")

    # Groq base URL — OpenAI-compatible, no other code changes needed
    groq_base_url: str = Field(
        default="https://api.groq.com/openai/v1", alias="GROQ_BASE_URL"
    )

    # ── Memory ───────────────────────────────────────────────────────
    chroma_path: str = Field(default="./data/chroma", alias="CHROMA_PATH")
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2", alias="EMBEDDING_MODEL"
    )

    # ── Tools ────────────────────────────────────────────────────────
    search_max_results: int = Field(default=5, alias="SEARCH_MAX_RESULTS")
    search_timeout: int = Field(default=15, alias="SEARCH_TIMEOUT")

    # ── API ──────────────────────────────────────────────────────────
    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    api_reload: bool = Field(default=False, alias="API_RELOAD")
    api_log_level: str = Field(default="info", alias="API_LOG_LEVEL")
    cors_origins: list[str] = Field(
        default=["http://localhost:3000"], alias="CORS_ORIGINS"
    )

    # ── Orchestrator ─────────────────────────────────────────────────
    max_agent_retries: int = Field(default=3, alias="MAX_AGENT_RETRIES")
    agent_timeout: int = Field(default=120, alias="AGENT_TIMEOUT")

    @field_validator("llm_provider")
    @classmethod
    def validate_provider(cls, v: str) -> str:
        allowed = {"groq", "openai", "anthropic"}
        if v not in allowed:
            raise ValueError(f"llm_provider must be one of {allowed}")
        return v

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "populate_by_name": True,
    }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()