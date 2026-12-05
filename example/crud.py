from __future__ import annotations

import argparse
import uuid

from pydantic import BaseModel, ConfigDict
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from llm.qdrant.chunking import chunk_markdown


class SearchHit(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    score: float
    text: str
    doc_id: str
    payload: dict


class StoredDocument(BaseModel):
    model_config = ConfigDict(frozen=True)

    doc_id: str
    text: str
    meta: dict


def _doc_filter(doc_id: str) -> Filter:
    return Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))])


class QdrantCrud:
    def __init__(self, url: str, embedder, llm=None) -> None:
        self._client = QdrantClient(url=url)
        self._embedder = embedder
        self._llm = llm

    def ensure_collection(self, collection: str, dimension: int) -> None:
        existing = {item.name for item in self._client.get_collections().collections}
        if collection not in existing:
            self._client.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
            )

    def _collection_exists(self, collection: str) -> bool:
        return collection in {item.name for item in self._client.get_collections().collections}

    def add_document(
        self,
        collection: str,
        doc_id: str | None,
        text: str,
        meta: dict | None = None,
        structured_content: dict | None = None,
        check_duplicates: bool = False,
        duplicate_threshold: float = 0.95,
    ) -> str:
        doc_id = doc_id or str(uuid.uuid4())
        chunks = chunk_markdown(
            text,
            structured_content=structured_content,
            llm=self._llm,
            name=(meta or {}).get("name"),
        )
        if not chunks:
            raise ValueError("Документ пуст: чанки не получены")
        text_vectors = {
            chunk.index: self._embedder.embed_query(chunk.to_embed())
            for chunk in chunks
            if chunk.kind == "text"
        }
        if check_duplicates and text_vectors:
            self._check_duplicates(collection, doc_id, text_vectors, duplicate_threshold)
        points = []
        for chunk in chunks:
            vector = text_vectors.get(chunk.index) or self._embedder.embed_query(chunk.to_embed())
            payload = {
                "kind": chunk.kind,
                **(meta or {}),
                "text": chunk.to_llm(),
                "doc_id": doc_id,
                "chunk_index": chunk.index,
            }
            if chunk.meta:
                payload["meta"] = chunk.meta
            points.append(
                PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:{chunk.index}")),
                    vector=vector,
                    payload=payload,
                )
            )
        self._client.upsert(collection_name=collection, points=points)
        return doc_id

    def _check_duplicates(
        self,
        collection: str,
        doc_id: str,
        text_vectors: dict[int, list[float]],
        threshold: float,
    ) -> None:
        if not self._collection_exists(collection):
            return
        text_filter = Filter(
            must=[FieldCondition(key="kind", match=MatchValue(value="text"))],
            must_not=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))],
        )
        total = len(text_vectors)
        matched = 0
        by_doc: dict[str, dict] = {}
        for vector in text_vectors.values():
            response = self._client.query_points(
                collection_name=collection,
                query=vector,
                limit=1,
                with_payload=True,
                query_filter=text_filter,
            )
            hit = response.points[0] if response.points else None
            if hit is None or (hit.score or 0.0) < threshold:
                continue
            hit_doc_id = str((hit.payload or {}).get("doc_id") or "")
            if not hit_doc_id:
                continue
            matched += 1
            entry = by_doc.setdefault(
                hit_doc_id,
                {
                    "doc_id": hit_doc_id,
                    "name": (hit.payload or {}).get("name") or hit_doc_id,
                    "max_score": 0.0,
                },
            )
            entry["max_score"] = max(entry["max_score"], float(hit.score))
        if matched == 0 or matched * 2 <= total:
            return
        best = sorted(by_doc.values(), key=lambda item: item["max_score"], reverse=True)
        similar = " и ".join(f"«{item['name']}» ({item['doc_id']})" for item in best[:3])
        raise ValueError(
            f"Не добавлено: дубликат — {matched} из {total} текстовых чанков совпадают с {similar}"
        )

    def delete_document(self, collection: str, doc_id: str) -> int:
        doc_filter = _doc_filter(doc_id)
        removed = self._client.count(collection_name=collection, count_filter=doc_filter, exact=True).count
        if removed:
            self._client.delete(collection_name=collection, points_selector=doc_filter)
        return removed

    def get_document(self, collection: str, doc_id: str) -> StoredDocument | None:
        if not self._collection_exists(collection):
            return None
        points, _ = self._client.scroll(
            collection_name=collection,
            scroll_filter=_doc_filter(doc_id),
            limit=1000,
            with_payload=True,
            with_vectors=False,
        )
        if not points:
            return None
        ordered = sorted(points, key=lambda point: (point.payload or {}).get("chunk_index", 0))
        first_payload = ordered[0].payload or {}
        text = "\n\n".join((point.payload or {}).get("text", "") for point in ordered)
        meta = {key: value for key, value in first_payload.items() if key not in ("text", "doc_id", "chunk_index", "meta")}
        return StoredDocument(doc_id=doc_id, text=text, meta=meta)

    def document_chunks(self, collection: str, doc_id: str) -> list[dict[str, Any]] | None:
        if not self._collection_exists(collection):
            return None
        points, _ = self._client.scroll(
            collection_name=collection,
            scroll_filter=_doc_filter(doc_id),
            limit=1000,
            with_payload=True,
            with_vectors=False,
        )
        if not points:
            return None
        ordered = sorted(points, key=lambda point: (point.payload or {}).get("chunk_index", 0))
        chunks = []
        for point in ordered:
            payload = point.payload or {}
            chunk = {
                "index": payload.get("chunk_index", 0),
                "kind": payload.get("kind"),
                "text": payload.get("text", ""),
            }
            if payload.get("meta"):
                chunk["meta"] = payload["meta"]
            chunks.append(chunk)
        return chunks

    def list_documents(self, collection: str) -> list[dict]:
        points, _ = self._client.scroll(
            collection_name=collection, limit=10_000, with_payload=True, with_vectors=False
        )
        names: dict[str, str] = {}
        for point in points:
            payload = point.payload or {}
            doc_id = payload.get("doc_id")
            if not doc_id:
                continue
            names.setdefault(doc_id, payload.get("name") or doc_id)
        return [{"doc_id": doc_id, "name": names[doc_id]} for doc_id in sorted(names)]

    def search(self, collection: str, vector: list[float], top_k: int) -> list[SearchHit]:
        if not self._collection_exists(collection):
            return []
        response = self._client.query_points(
            collection_name=collection, query=vector, limit=top_k, with_payload=True
        )
        return [
            SearchHit(
                id=str(point.id),
                score=float(point.score or 0.0),
                text=(point.payload or {}).get("text", ""),
                doc_id=(point.payload or {}).get("doc_id", ""),
                payload=point.payload or {},
            )
            for point in response.points
        ]

    def close(self) -> None:
        self._client.close()


def main() -> None:
    from llm.clients import get_embedder, get_llm
    from llm.config import DOC_TYPES, load_settings

    parser = argparse.ArgumentParser(description="Qdrant CRUD: добавление/удаление документов (с чанкингом)")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("add", "delete", "list"):
        sub = subparsers.add_parser(name)
        sub.add_argument("--doc-type", choices=sorted(DOC_TYPES), default="contract")
    subparsers.choices["add"].add_argument("file", help="Путь к markdown-файлу документа")
    subparsers.choices["add"].add_argument("--id", help="Идентификатор документа (иначе генерируется)")
    subparsers.choices["delete"].add_argument("--id", required=True, help="Идентификатор документа")
    args = parser.parse_args()

    settings = load_settings()
    embedder = get_embedder(settings)
    llm = get_llm(settings)
    crud = QdrantCrud(settings.qdrant_url, embedder, llm)
    collection = DOC_TYPES[args.doc_type].collection
    try:
        if args.command == "add":
            with open(args.file, encoding="utf-8") as handle:
                text = handle.read()
            crud.ensure_collection(collection, len(embedder.embed_query("dimension probe")))
            doc_id = crud.add_document(collection, args.id, text)
            print(f"Добавлено: {collection} / {doc_id}")
        elif args.command == "delete":
            removed = crud.delete_document(collection, args.id)
            print(f"Удалено чанков: {removed} ({collection} / {args.id})")
        else:
            for document in crud.list_documents(collection):
                print(f"{document['name']} ({document['doc_id']})")
    finally:
        crud.close()


if __name__ == "__main__":
    main()
