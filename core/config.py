"""Runtime settings, read from environment variables or a local .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM
    gemini_api_key: str | None = None
    # "-latest" aliases keep working as Google retires model versions. Pin exact
    # versions (e.g. gemini-2.5-flash) when you need reproducible evaluation runs.
    gemini_model_flash: str = "gemini-flash-latest"
    gemini_model_lite: str = "gemini-flash-lite-latest"
    llm_min_interval_s: float = 4.0  # spacing between calls, keeps us under free-tier RPM
    llm_max_retries: int = 4
    # Paid-tier USD prices per 1M tokens. Used only to report the cost a run *would*
    # have on the paid tier; on the free tier the real cost is zero.
    price_flash_in: float = 0.30
    price_flash_out: float = 2.50
    price_lite_in: float = 0.10
    price_lite_out: float = 0.40

    # Database
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db: str = "saydo"

    # Ingestion
    companies_file: Path = Path("companies.yaml")
    pdf_cache_dir: Path = Path("data/pdfs")
    http_user_agent: str = "SayDo/0.1 (earnings-call research project)"
    http_min_interval_s: float = 3.0
    ingest_lookback_days: int = 730

    # A page with less text than this is probably scanned; send the PDF itself to the LLM.
    min_chars_per_page: int = 200


@lru_cache
def get_settings() -> Settings:
    return Settings()
