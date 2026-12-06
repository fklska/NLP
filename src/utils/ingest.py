from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from bs4 import BeautifulSoup

from src.utils.config import Settings

SKIP_TAGS = {"script", "style", "nav", "footer", "header", "form", "button", "iframe", "noscript"}


def _text(el) -> str:
    return re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip()


def _table_md(table) -> str:
    rows = [[_text(cell) for cell in row.find_all(["th", "td"])] for row in table.find_all("tr")]
    rows = [row for row in rows if any(row)]
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    rows = [row + [""] * (width - len(row)) for row in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(row) + " |" for row in rows[1:]]
    return "\n".join(lines)


def _list_md(element, depth: int = 0) -> str:
    output = []
    for item in element.find_all("li", recursive=False):
        copied = BeautifulSoup(str(item), "lxml").find("li")
        for nested in copied.find_all(["ul", "ol"]):
            nested.decompose()
        output.append(f"{'  ' * depth}- {_text(copied)}")
        nested = item.find(["ul", "ol"])
        if nested:
            output.append(_list_md(nested, depth + 1))
    return "\n".join(output)


def _heading_anchor(heading) -> str:
    if heading.get("id"):
        return heading["id"]
    link = heading.find("a", href=re.compile(r"^#"))
    if link:
        return link.get("href", "")[1:]
    anchor = heading.find("a", id=True)
    if anchor:
        return anchor.get("id", "")
    parent_id = heading.parent.get("id", "") if heading.parent else ""
    return "" if parent_id == "docContent" else parent_id


def _heading_text(heading) -> str:
    copied = BeautifulSoup(str(heading), "lxml").find(heading.name)
    for link in copied.find_all("a", class_="self_link"):
        link.decompose()
    return _text(copied).removesuffix("#").strip()


def html_to_md(html: str, base_url: str = "") -> str:
    soup = BeautifulSoup(html, "lxml")
    root = soup.select_one("#docContent") or soup.select_one("div.document") or soup.body or soup
    lines: list[str] = []
    if soup.title:
        lines.append(f"# {_text(soup.title)}")
    lines.append("")

    def walk(element) -> None:
        for child in element.children:
            name = getattr(child, "name", None)
            if name is None or name in SKIP_TAGS:
                continue
            if re.fullmatch(r"h[1-6]", name):
                anchor = _heading_anchor(child)
                suffix = f" {{#{anchor}}}" if anchor else ""
                lines.extend(["", "#" * int(name[1]) + " " + _heading_text(child) + suffix, ""])
            elif name == "p":
                lines.extend([_text(child), ""])
            elif name == "pre":
                classes = " ".join(child.get("class", []))
                lang = "sql" if "programlisting" in classes or "sql" in classes else ""
                lines.append(f"```{lang}")
                lines.extend(child.get_text().rstrip("\n").split("\n"))
                lines.extend(["```", ""])
            elif name == "table":
                is_navigation = "nav" in child.get("class", []) or child.get("summary", "").startswith("Navigation")
                if not is_navigation:
                    lines.extend([_table_md(child), ""])
            elif name in ("ul", "ol"):
                lines.extend([_list_md(child), ""])
            elif name == "a":
                href = child.get("href", "")
                if base_url and href.startswith("/docs/"):
                    href = "https://www.postgresql.org" + href
                lines.append(f"[{_text(child)}]({href})" if href else _text(child))
            elif name != "img":
                walk(child)

    walk(root)
    markdown = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    return markdown.strip() + "\n"


def target_rel(filename: str, entry: dict) -> str:
    if entry.get("target"):
        return entry["target"]
    stem = Path(filename).stem
    if stem.startswith("using-explain"):
        return f"docs/query-plans/{stem}.md"
    if stem.startswith("indexes"):
        return f"docs/indexes/{stem}.md"
    return f"extra/{stem}.md"


def load_sources(settings: Settings) -> dict[str, dict]:
    path = settings.data_dir / "sources.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {page["file"]: page for page in data.get("pages", []) if page.get("file")}


def _download_dates(settings: Settings) -> dict[str, str]:
    path = settings.data_dir / "download_manifest.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {name: item.get("fetched_at", "") for name, item in data.get("files", {}).items()}


def ingest(settings: Settings, raw_dir: Path | None = None) -> dict:
    raw_dir = raw_dir or settings.data_dir / "raw"
    corpus = settings.corpus_dir
    corpus.mkdir(parents=True, exist_ok=True)
    sources = load_sources(settings)
    download_dates = _download_dates(settings)
    if raw_dir == settings.data_dir / "raw":
        missing = [name for name, entry in sources.items() if entry.get("url") and not (raw_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Не скачаны источники: {', '.join(missing)}")
    manifest_path = corpus / "corpus_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"files": {}}
    written: list[str] = []
    skipped: list[str] = []
    files = sorted(path for path in raw_dir.iterdir() if path.is_file() and not path.name.startswith(".")) if raw_dir.exists() else []
    for file in files:
        entry = sources.get(file.name, {})
        suffix = file.suffix.lower()
        if suffix in (".html", ".htm"):
            text = html_to_md(file.read_text(encoding="utf-8", errors="strict"), entry.get("url", ""))
        elif suffix in (".md", ".markdown", ".txt"):
            text = file.read_text(encoding="utf-8", errors="strict")
        else:
            skipped.append(file.name)
            continue
        rel = target_rel(file.name, entry)
        output = corpus / rel
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
        fetched_at = download_dates.get(file.name) or entry.get("fetched_at")
        if not fetched_at:
            fetched_at = datetime.fromtimestamp(file.stat().st_mtime).astimezone().isoformat(timespec="seconds")
        manifest["files"][rel] = {
            "source_url": entry.get("url", ""),
            "fetched_at": fetched_at,
            "title": entry.get("title", ""),
            "raw_file": file.name,
            "source_type": "docs",
        }
        written.append(rel)
    manifest["generated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"written": written, "skipped": skipped, "manifest": str(manifest_path)}


def load_manifest(settings: Settings) -> dict[str, dict]:
    path = settings.corpus_dir / "corpus_manifest.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("files", {})
