from __future__ import annotations

from src.utils.config import Settings
from src.llm.embeddings import embed_texts
from src.utils.schemas import RetrievedChunk
from src.db.vector_index import get_client
from src.db.vector_index import vector_search as qdrant_search


def vector_search(settings: Settings, question: str, k: int | None = None, scheme: str | None = None) -> list[RetrievedChunk]:
    k = k or settings.top_k
    scheme = scheme or settings.chunking
    vec = embed_texts(settings, [question])[0]
    return qdrant_search(get_client(settings), scheme, vec, k)