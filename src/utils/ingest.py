from __future__ import annotations

import json
import re
from datetime import date, datetime
from pathlib import Path

from bs4 import BeautifulSoup

from src.utils.config import Settings

SKIP_TAGS = {"script", "style", "nav", "footer", "header", "form", "button", "iframe", "noscript"}


def _text(el) -> str:
    return re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip()


def _table_md(tbl) -> str:
    rows = [[_text(td) for td in tr.find_all(["th", "td"])] for tr in tbl.find_all("tr")]
    rows = [r for r in rows if any(r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def _list_md(el, depth: int = 0) -> str:
    out = []
    for li in el.find_all("li", recursive=False):
        out.append(f"{'  ' * depth}- {_text(li)}")
        nested = li.find(["ul", "ol"])
        if nested:
            out.append(_list_md(nested, depth + 1))
    return "\n".join(out)


def html_to_md(html: str, base_url: str = "") -> str:
    soup = BeautifulSoup(html, "lxml")
    root = soup.select_one("#docContent") or soup.select_one("div.document") or soup.body or soup
    lines: list[str] = []
    if soup.title:
        lines.append(f"# {_text(soup.title)}")
    lines.append("")

    def walk(el) -> None:
        for child in el.children:
            name = getattr(child, "name", None)
            if name is None or name in SKIP_TAGS:
                continue
            if re.fullmatch(r"h[1-6]", name):
                lines.append("")
                lines.append("#" * int(name[1]) + " " + _text(child))
                lines.append("")
            elif name == "p":
                lines.append(_text(child))
                lines.append("")
            elif name == "pre":
                classes = " ".join(child.get("class", []))
                lang = "sql" if ("programlisting" in classes or "sql" in classes) else ""
                code = child.get_text().rstrip("\n")
                lines.append(f"```{lang}")
                lines.extend(code.split("\n"))
                lines.append("```")
                lines.append("")
            elif name == "table":
                lines.append(_table_md(child))
                lines.append("")
            elif name in ("ul", "ol"):
                lines.append(_list_md(child))
                lines.append("")
            elif name == "a":
                href = child.get("href", "")
                if base_url and href.startswith("/docs/"):
                    href = "https://www.postgresql.org" + href
                lines.append(f"[{_text(child)}]({href})" if href else _text(child))
            elif name != "img":
                walk(child)

    walk(root)
    md = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    return md.strip() + "\n"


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
    return {p["file"]: p for p in data.get("pages", []) if p.get("file")}


def ingest(settings: Settings, raw_dir: Path | None = None) -> dict:
    raw_dir = raw_dir or settings.data_dir / "raw"
    corpus = settings.corpus_dir
    corpus.mkdir(parents=True, exist_ok=True)
    sources = load_sources(settings)
    manifest_path = corpus / "corpus_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"files": {}}
    written: list[str] = []
    skipped: list[str] = []
    files = sorted(p for p in raw_dir.iterdir() if p.is_file() and not p.name.startswith(".")) if raw_dir.exists() else []
    for f in files:
        entry = sources.get(f.name, {})
        suffix = f.suffix.lower()
        if suffix in (".html", ".htm"):
            text = html_to_md(f.read_text(encoding="utf-8", errors="ignore"), entry.get("url", ""))
        elif suffix in (".md", ".markdown", ".txt"):
            text = f.read_text(encoding="utf-8", errors="ignore")
        else:
            skipped.append(f.name)
            continue
        rel = target_rel(f.name, entry)
        out = corpus / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        manifest["files"][rel] = {
            "source_url": entry.get("url", ""),
            "fetched_at": entry.get("fetched_at") or date.today().isoformat(),
            "title": entry.get("title", ""),
            "raw_file": f.name,
        }
        written.append(rel)
    manifest["generated_at"] = datetime.now().isoformat(timespec="seconds")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"written": written, "skipped": skipped, "manifest": str(manifest_path)}


def load_manifest(settings: Settings) -> dict[str, dict]:
    path = settings.corpus_dir / "corpus_manifest.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("files", {})