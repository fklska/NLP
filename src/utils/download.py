from __future__ import annotations

import json
from datetime import datetime, timezone

import requests

from src.utils.config import Settings
from src.utils.ingest import load_sources


def download_corpus(settings: Settings, overwrite: bool = False) -> dict:
    raw_dir = settings.data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = settings.data_dir / "download_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"files": {}}
    downloaded: list[str] = []
    skipped: list[str] = []
    with requests.Session() as session:
        session.headers["User-Agent"] = "NLP-lab02-corpus/1.0"
        for filename, entry in load_sources(settings).items():
            url = entry.get("url", "")
            if not url:
                raise ValueError(f"Не указан URL для {filename}")
            target = raw_dir / filename
            if target.exists() and not overwrite:
                skipped.append(filename)
                continue
            response = session.get(url, timeout=settings.embed_timeout)
            response.raise_for_status()
            target.write_bytes(response.content)
            fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            manifest["files"][filename] = {
                "url": url,
                "fetched_at": fetched_at,
                "bytes": len(response.content),
            }
            downloaded.append(filename)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"downloaded": downloaded, "skipped": skipped, "manifest": str(manifest_path)}
