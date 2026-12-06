"""Re-download the two demo client packs from their real public sources.

This is the same script as Project 1, kept standalone. It fetches the
4 GOV.UK docs + OpenFlights airports for Bluebird Travel, and the
4 Wikipedia docs + Goodbooks-10k books for Harbour Library.
Run: python scripts/fetch_packs.py
"""
from __future__ import annotations
import csv, json, re, urllib.request
from pathlib import Path

ROOT = Path(__file__).parent.parent

def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "llm-failure-forensics/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()

def _clean_html(html):
    text = re.sub(r"<[^>]+>", " ", html)
    return re.sub(r"\s+", " ", text).strip()

def fetch_govuk(slug, out):
    data = json.loads(_get(f"https://www.gov.uk/api/content/{slug}"))
    title = data.get("title", slug)
    body = _clean_html(data.get("details", {}).get("body", "") or data.get("description", ""))
    out.write_text(f"Source: https://www.gov.uk/{slug}\nTitle: {title}\n\n{body}\n", encoding="utf-8")

def fetch_wiki(title, out):
    data = json.loads(_get(f"https://en.wikipedia.org/api/rest_v1/page/summary/{title.replace(' ', '_')}"))
    extract = data.get("extract", "")
    out.write_text(f"Source: https://en.wikipedia.org/wiki/{title.replace(' ', '%20')}\nTitle: {data.get('title', title)}\n\n{extract}\n", encoding="utf-8")

def main():
    blue = ROOT / "data" / "bluebird-travel"
    (blue / "docs").mkdir(parents=True, exist_ok=True)
    (blue / "tables").mkdir(parents=True, exist_ok=True)
    for i, slug in enumerate(["guidance/passenger-travel-to-the-eu-by-air-rail-or-sea",
                              "guidance/passenger-consumer-rights-when-travelling-to-the-eu",
                              "guidance/foreign-travel-insurance",
                              "guidance/driving-in-the-eu"], 1):
        fetch_govuk(slug, blue / "docs" / f"0{i}-{slug.split('/')[-1]}.md")
    airports = _get("https://raw.githubusercontent.com/jpatokal/openflights/master/data/airports.dat")
    (blue / "tables" / "airports.csv").write_bytes(airports)
    harb = ROOT / "data" / "harbour-library"
    (harb / "docs").mkdir(parents=True, exist_ok=True)
    (harb / "tables").mkdir(parents=True, exist_ok=True)
    for i, title in enumerate(["Public library", "Interlibrary loan", "Bookmobile", "Lending library"], 1):
        fetch_wiki(title, harb / "docs" / f"0{i}-{title.lower().replace(' ', '-')}.md")
    books = _get("https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/books.csv")
    (harb / "tables" / "books.csv").write_bytes(books)
    print("Packs re-downloaded. Check data/*/SOURCES.md for the URLs.")

if __name__ == "__main__":
    main()
