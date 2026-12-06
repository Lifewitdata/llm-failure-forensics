"""Lookup tool over the client's CSV, plus a spelling fix for the fixer.

Same lookup as Project 1: exact match first, then substring, then a
clear 'No match' note. Never a crash. The fixer uses difflib to suggest
the closest real value when the query was misspelled.
"""
from __future__ import annotations
import csv, difflib
from pathlib import Path

def _read_csv(path: Path):
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        return reader.fieldnames or [], list(reader)

def _search(columns, rows, query):
    query = query.strip().lower()
    if not query:
        return []
    text_cols = [c for c in columns if c in {"name", "city", "country", "iata", "title", "authors", "original_title"}]
    if not text_cols:
        text_cols = columns[:3]
    exact = [r for r in rows if any((r.get(c) or "").strip().lower() == query for c in text_cols)]
    if exact:
        return exact[:5]
    return [r for r in rows if any(query in (r.get(c) or "").lower() for c in text_cols)][:5]

def lookup_table(pack_dir, query, table=None):
    pack = Path(pack_dir)
    csv_files = sorted((pack / "tables").glob("*.csv")) if (pack / "tables").is_dir() else []
    if table:
        csv_files = [p for p in csv_files if p.stem == table]
    if not csv_files:
        return {"ok": False, "matches": [], "note": "No structured table found."}
    columns, rows = _read_csv(csv_files[0])
    matches = _search(columns, rows, query)
    if not matches:
        return {"ok": True, "table": csv_files[0].stem, "matches": [],
                "note": f"No match for '{query}' in {csv_files[0].stem}. Check the spelling and try again."}
    return {"ok": True, "table": csv_files[0].stem, "matches": matches}

def suggest_fix(query, pack_dir):
    """Return the closest real value to a misspelled query, or ''."""
    pack = Path(pack_dir)
    csv_files = sorted((pack / "tables").glob("*.csv")) if (pack / "tables").is_dir() else []
    if not csv_files:
        return ""
    columns, rows = _read_csv(csv_files[0])
    text_cols = [c for c in columns if c in {"iata", "title", "name"}]
    values = []
    for r in rows:
        for c in text_cols:
            if r.get(c):
                values.append(r[c].strip())
    # IATA codes are short: try stripping a trailing wrong letter first
    q = query.strip()
    if len(q) == 4 and q[:3].upper() in [v.upper() for v in values]:
        return q[:3].upper()
    # Word-level fix: correct each misspelled word against the words
    # that actually appear in the table, then find the value that
    # contains the corrected words. This stops "Hunger Ganes" matching
    # "Hunger (Gone, #2)" instead of "The Hunger Games".
    vocab = sorted({w for v in values for w in v.replace("(", " ").replace(")", " ").split()})
    # Try every close correction of each word, and keep the first
    # correction whose words all appear in one real table value.
    # This stops "Hunger Ganes" matching "Hunger (Gone, #2)": only
    # "Hunger Games" has a real title behind it.
    words = q.split()
    options = []
    for word in words:
        close = difflib.get_close_matches(word, vocab, n=3, cutoff=0.6)
        options.append(close if close else [word])
    import itertools
    for combo in itertools.product(*options):
        for v in values:
            if all(w.lower().strip(",.:") in v.lower() for w in combo):
                return v
    return ""
