"""
STAGE 2 — scrape the curated supporting sources (BeautifulSoup + pypdf).

No LLM is involved. The sources are a fixed, vetted list in config/sources.json
(Smithsonian Folkways, Library of Congress, peer-reviewed articles, etc.). For
each one we:
  1. fetch the page and pull its title, author (for credit), and text with
     BeautifulSoup -- or, for PDF documents, with pypdf;
  2. check which of our civic songs (from data/songs.csv) the source mentions.

That per-song mention count is the signal Stage 3 correlates against. Pages we
can't reach (paywalls, bot blocks) are recorded as scraped=False and skipped.

Run:  python src/sources.py
"""
import json
import re
import time
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CONFIG = ROOT / "config"
# Full browser-like headers get past simple bot filters (not Cloudflare/Akamai).
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                   "AppleWebKit/537.36 (KHTML, like Gecko) "
                   "Chrome/124.0.0.0 Safari/537.36"),
    "Accept": ("text/html,application/xhtml+xml,application/xml;q=0.9,"
               "image/avif,image/webp,*/*;q=0.8"),
    "Accept-Language": "en-US,en;q=0.9",
    "Upgrade-Insecure-Requests": "1",
}

# Single-word titles too common/ambiguous to match reliably in prose.
STOP_TITLES = {"free", "change", "people", "power", "peace", "war", "rise",
               "stand", "freedom", "rights", "vote", "strong", "believe"}


def _norm(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace -- for fair matching."""
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def _wayback(url: str) -> str | None:
    """If a page is blocked, try its Internet Archive snapshot (scrape-friendly,
    archival -- good for a research project). Returns a snapshot URL or None."""
    try:
        r = requests.get("https://archive.org/wayback/available",
                         params={"url": url}, timeout=12)
        snap = r.json().get("archived_snapshots", {}).get("closest", {})
        return snap.get("url") if snap.get("available") else None
    except (requests.RequestException, ValueError):
        return None


def fetch(url: str) -> dict:
    """Return {scraped, title, author, text} for a web page or PDF.
    Direct request first; if blocked, fall back to the Wayback Machine."""
    out = {"scraped": False, "title": "", "author": "", "text": "", "via": "direct"}
    try:
        resp = requests.get(url, headers=HEADERS, timeout=25)
    except requests.RequestException:
        resp = None

    if resp is None or resp.status_code != 200:
        snap = _wayback(url)
        if not snap:
            return out
        try:
            resp = requests.get(snap, headers=HEADERS, timeout=30)
            out["via"] = "wayback"
        except requests.RequestException:
            return out
        if resp.status_code != 200:
            return out

    ctype = resp.headers.get("Content-Type", "").lower()
    if url.lower().endswith(".pdf") or "application/pdf" in ctype:
        pdf = _read_pdf(resp.content)
        pdf["via"] = out["via"]
        return pdf

    soup = BeautifulSoup(resp.text, "lxml")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        tag.decompose()
    out["scraped"] = True
    if soup.title:
        out["title"] = soup.title.get_text(strip=True)[:200]
    meta = soup.find("meta", attrs={"name": "author"})
    if meta and meta.get("content"):
        out["author"] = meta["content"].strip()[:160]
    out["text"] = soup.get_text(separator=" ")
    return out


def _read_pdf(content: bytes) -> dict:
    out = {"scraped": False, "title": "", "author": "", "text": ""}
    try:
        from pypdf import PdfReader
    except ImportError:
        print("    ! PDF source skipped (run: pip install pypdf)")
        return out
    try:
        reader = PdfReader(BytesIO(content))
        out["text"] = "\n".join(p.extract_text() or "" for p in reader.pages)
        meta = reader.metadata or {}
        out["title"] = (meta.get("/Title") or "")[:200]
        out["author"] = (meta.get("/Author") or "")[:160]
        out["scraped"] = True
    except Exception:                                  # noqa: BLE001
        pass
    return out


def mentioned_songs(text: str, titles: list[str]) -> list[str]:
    """Which song titles appear in this source text (whole-phrase, guarded)."""
    haystack = f" {_norm(text)} "
    found = []
    for title in titles:
        nt = _norm(title)
        if len(nt) < 5 or nt in STOP_TITLES:
            continue
        if f" {nt} " in haystack:
            found.append(title)
    return found


def main() -> None:
    DATA.mkdir(exist_ok=True)
    sources = json.loads((CONFIG / "sources.json").read_text())["sources"]
    songs = pd.read_csv(DATA / "songs.csv")
    titles = songs["title"].dropna().astype(str).tolist()

    print(f"Scraping {len(sources)} sources, matching against "
          f"{len(titles)} civic songs ...\n")

    records, reachable = [], 0
    for s in sources:
        page = fetch(s["url"])
        hits = mentioned_songs(page["text"], titles) if page["scraped"] else []
        reachable += page["scraped"]
        via = f" via {page['via']}" if page["scraped"] and page.get("via") == "wayback" else ""
        print(f"[{'ok ' if page['scraped'] else 'XXX'}] {s['publisher'][:28]:28} "
              f"{len(hits)} song mention(s){via}")
        records.append({
            "publisher": s["publisher"], "category": s["category"], "url": s["url"],
            "scraped": page["scraped"], "via": page.get("via", "direct"),
            "page_title": page["title"] or s.get("note", ""),
            "author": page["author"],
            "songs_mentioned": hits,
        })
        time.sleep(1)

    (DATA / "sources.json").write_text(json.dumps(records, indent=2, ensure_ascii=False))
    total_mentions = sum(len(r["songs_mentioned"]) for r in records)
    print(f"\n{reachable}/{len(sources)} sources reachable; "
          f"{total_mentions} song-mentions total -> data/sources.json")


if __name__ == "__main__":
    main()
