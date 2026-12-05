from __future__ import annotations

import hashlib
import struct
from pathlib import Path

import requests

from src.utils.config import Settings

BATCH = 16


def _cache_file(index_dir: Path, text: str) -> Path:
    key = hashlib.md5(text.encode("utf-8")).hexdigest()
    return index_dir / "embed_cache" / f"{key}.f32"


def _write_cached(path: Path, vec: list[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack(f"{len(vec)}f", *vec))


def _read_cached(path: Path, dim: int) -> list[float]:
    return list(struct.unpack(f"{dim}f", path.read_bytes()))


def embed_texts(settings: Settings, texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    vectors: list[list[float] | None] = [None] * len(texts)
    missing: list[tuple[int, str]] = []
    for i, t in enumerate(texts):
        cf = _cache_file(settings.index_dir, t)
        if cf.exists():
            vectors[i] = _read_cached(cf, settings.embed_dim)
        else:
            missing.append((i, t))
    for start in range(0, len(missing), BATCH):
        batch = missing[start:start + BATCH]
        resp = requests.post(
            settings.llm_base_url.rstrip("/") + "/embeddings",
            headers={"Authorization": f"Bearer {settings.llm_api_key}"},
            json={"model": settings.embed_model, "input": [t for _, t in batch]},
            timeout=120,
        )
        resp.raise_for_status()
        data = sorted(resp.json()["data"], key=lambda d: d["index"])
        for (i, t), item in zip(batch, data):
            vec = item["embedding"]
            vectors[i] = vec
            _write_cached(_cache_file(settings.index_dir, t), vec)
    return [v for v in vectors if v is not None]