from __future__ import annotations

import hashlib

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.utils.config import Settings
from src.utils.schemas import Chunk, RetrievedChunk


def get_client(settings: Settings) -> QdrantClient:
    return QdrantClient(path=str(settings.index_dir / "qdrant"))


def collection_name(scheme: str) -> str:
    return f"chunks_{scheme}"


def _point_id(chunk_id: str) -> int:
    return int(hashlib.sha256(chunk_id.encode("utf-8")).hexdigest()[:15], 16)


def ensure_collection(client: QdrantClient, scheme: str, dimension: int) -> None:
    if dimension <= 0:
        raise ValueError("Размерность вектора должна быть положительной")
    name = collection_name(scheme)
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        collection_name=name,
        vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
    )


def upsert_chunks(client: QdrantClient, scheme: str, chunks: list[Chunk], vectors: list[list[float]]) -> None:
    if len(chunks) != len(vectors):
        raise ValueError("Число фрагментов и векторов не совпадает")
    points = [
        PointStruct(id=_point_id(c.id), vector=v, payload=c.model_dump())
        for c, v in zip(chunks, vectors)
    ]
    for start in range(0, len(points), 64):
        client.upsert(collection_name=collection_name(scheme), points=points[start:start + 64])


def vector_search(client: QdrantClient, scheme: str, vector: list[float], k: int) -> list[RetrievedChunk]:
    hits = client.query_points(collection_name=collection_name(scheme), query=vector, limit=k).points
    return [RetrievedChunk.model_validate({**h.payload, "score": h.score}) for h in hits]
