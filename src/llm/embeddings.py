from __future__ import annotations

import hashlib
import struct
from functools import lru_cache
from pathlib import Path

import requests

from src.utils.config import Settings


def _model_key(settings: Settings) -> str:
    if settings.embed_backend == "local":
        return f"local|{settings.local_embed_model}|{settings.local_embed_device}"
    return f"remote|{settings.llm_base_url}|{settings.embed_model}"


def _cache_file(settings: Settings, text: str) -> Path:
    key = hashlib.sha256(f"{_model_key(settings)}|{text}".encode("utf-8")).hexdigest()
    return settings.index_dir / "embed_cache" / f"{key}.f32"


def _write_cached(path: Path, vec: list[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack(f"{len(vec)}f", *vec))


def _read_cached(path: Path) -> list[float]:
    raw = path.read_bytes()
    if len(raw) % 4:
        raise ValueError(f"Повреждён кеш эмбеддинга: {path}")
    return list(struct.unpack(f"{len(raw) // 4}f", raw))


@lru_cache(maxsize=4)
def _load_local_model(model_name: str, device: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Для локального эмбеддера установите requirements-local-embeddings.txt"
        ) from exc
    return SentenceTransformer(model_name, device=device)


def _encode_remote(settings: Settings, texts: list[str]) -> list[list[float]]:
    resp = requests.post(
        settings.llm_base_url.rstrip("/") + "/embeddings",
        headers={"Authorization": f"Bearer {settings.llm_api_key}"},
        json={"model": settings.embed_model, "input": texts},
        timeout=settings.embed_timeout,
    )
    resp.raise_for_status()
    data = sorted(resp.json()["data"], key=lambda d: d["index"])
    if len(data) != len(texts):
        raise ValueError("Сервер вернул неверное число эмбеддингов")
    return [list(map(float, item["embedding"])) for item in data]


def _encode_local(settings: Settings, texts: list[str]) -> list[list[float]]:
    model = _load_local_model(settings.local_embed_model, settings.local_embed_device)
    vectors = model.encode(
        texts,
        batch_size=settings.embed_batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return [list(map(float, vector)) for vector in vectors]


def _encode_batch(settings: Settings, texts: list[str]) -> list[list[float]]:
    if settings.embed_backend == "local":
        return _encode_local(settings, texts)
    return _encode_remote(settings, texts)


def embed_texts(settings: Settings, texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    vectors: list[list[float] | None] = [None] * len(texts)
    missing: list[tuple[int, str]] = []
    for i, text in enumerate(texts):
        cache = _cache_file(settings, text)
        if cache.exists():
            vectors[i] = _read_cached(cache)
        else:
            missing.append((i, text))
    batch_size = max(settings.embed_batch_size, 1)
    for start in range(0, len(missing), batch_size):
        batch = missing[start:start + batch_size]
        encoded = _encode_batch(settings, [text for _, text in batch])
        if len(encoded) != len(batch):
            raise ValueError("Энкодер вернул неверное число векторов")
        for (i, text), vector in zip(batch, encoded):
            if not vector:
                raise ValueError("Энкодер вернул пустой вектор")
            vectors[i] = vector
            _write_cached(_cache_file(settings, text), vector)
    if any(vector is None for vector in vectors):
        raise RuntimeError("Не удалось получить все эмбеддинги")
    dimensions = {len(vector) for vector in vectors if vector is not None}
    if len(dimensions) != 1:
        raise ValueError("Размерности эмбеддингов не совпадают")
    return [vector for vector in vectors if vector is not None]
