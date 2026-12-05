from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_base_url: str = "http://10.101.11.145:8000/v1"
    llm_api_key: str = "EMPTY"
    llm_model: str = "qwen4"
    embed_model: str = "embedder"
    embed_dim: int = 2560
    reasoning_effort: str = "low"
    llm_timeout: float = 300.0

    top_k: int = 6
    chunking: Literal["fixed", "structural"] = "structural"
    fixed_chunk_size: int = 1000
    fixed_chunk_overlap: int = 200
    max_section_chars: int = 5000
    object_descriptions: bool = True
    context_budget_chars: int = 6000

    agent_max_tool_calls: int = 8
    tool_result_max_chars: int = 3000
    grep_max_results: int = 30
    read_file_max_chars: int = 4000

    data_dir: Path = BASE_DIR / "data"
    corpus_dir: Path = BASE_DIR / "corpus"
    index_dir: Path = BASE_DIR / "index_store"
    results_dir: Path = BASE_DIR / "results"
    questions_file: Path = BASE_DIR / "questions.json"


@lru_cache
def get_settings() -> Settings:
    return Settings()