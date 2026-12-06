"""Read a client pack. Copied in spirit from Project 1, kept standalone."""
from __future__ import annotations
from pathlib import Path

def read_docs(pack_dir: str | Path) -> dict[str, str]:
    pack = Path(pack_dir)
    docs_dir = pack / "docs"
    files = sorted(docs_dir.glob("*")) if docs_dir.is_dir() else sorted(pack.glob("*.md"))
    out = {}
    for path in files:
        if path.suffix in {".md", ".txt"}:
            out[path.name] = path.read_text(encoding="utf-8", errors="ignore")
    return out
