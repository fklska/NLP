from __future__ import annotations

from langchain_openai import ChatOpenAI

from src.utils.config import Settings


def get_llm(settings: Settings) -> ChatOpenAI:
    kwargs = {}
    if settings.reasoning_effort:
        kwargs["extra_body"] = {"reasoning_effort": settings.reasoning_effort}
    return ChatOpenAI(
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        temperature=0,
        timeout=settings.llm_timeout,
        **kwargs,
    )