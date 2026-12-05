from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class Chunk(BaseModel):
    id: str
    scheme: Literal["fixed", "structural"]
    rel_path: str
    line_start: int
    line_end: int
    heading: str = ""
    text: str
    embed_text: str = ""
    title: str = ""
    url: str = ""
    source_type: str = "docs"


class RetrievedChunk(Chunk):
    score: float = 0.0


class Answer(BaseModel):
    answer: str = Field(description="Текст ответа на русском языке")
    status: Literal["answered", "partial", "insufficient_context"]
    source_ids: list[str] = Field(default_factory=list, description="ID фрагментов-источников")
    missing_info: str = Field(default="", description="Каких сведений не хватает для полного ответа")

    @model_validator(mode="after")
    def require_source(self) -> "Answer":
        if self.status in ("answered", "partial") and not self.source_ids:
            raise ValueError("Для статусов answered/partial требуется хотя бы одна ссылка на источник")
        return self


class SourceRef(BaseModel):
    id: str
    url: str = ""
    rel_path: str
    line_start: int
    line_end: int
    title: str = ""


class RunRecord(BaseModel):
    question_id: str = ""
    question: str
    mode: Literal["baseline", "agent"]
    scheme: str
    status: str
    answer: str
    missing_info: str = ""
    source_ids: list[str] = Field(default_factory=list)
    sources: list[SourceRef] = Field(default_factory=list)
    retrieved_ids: list[str] = Field(default_factory=list)
    context_ids: list[str] = Field(default_factory=list)
    validation: dict = Field(default_factory=dict)
    elapsed_s: float = 0.0
    llm_calls: int = 0
    tool_calls: dict = Field(default_factory=dict)
    stop_reason: str = ""
    error_stage: str = ""
    error: str = ""


class ManualReview(BaseModel):
    question_id: str
    mode: Literal["baseline", "agent"]
    grade: Literal["full", "partial", "incorrect", "unreviewed"] = "unreviewed"
    citations_support_all_facts: bool | None = None
    correct_insufficient: bool | None = None
    notes: str = ""
