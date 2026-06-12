"""
STAGE 2 — find supporting sources and scrape them (Groq + BeautifulSoup).

For each civic song we:
  1. Ask Groq for real supporting sources -- Library of Congress, magazines,
     archives -- about the civic EVENTS around that song (protests, marches),
     returning {publisher, url, event, event_year}.
  2. Scrape each source page with BeautifulSoup to pull its title, author
     (for credit), and text, and check whether the page actually mentions the
     song.

This is the ONLY place BeautifulSoup is used -- it scrapes web pages, which is
what it's for.

Run:  python src/sources.py
"""
import json
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

import llm

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
HEADERS = {"User-Agent": "Mozilla/5.0 (research project; educational use)"}

PROMPT = """\
The protest/freedom song "{title}" by {artist} ({year}).
List 2 real, reputable online sources that discuss the civic EVENTS connected
to this song (protests, marches, legislation) -- prefer the Library of Congress
(loc.gov), Wikipedia, or established magazines.

Return ONLY a JSON array. Each item:
{{"publisher": "<name>", "url": "<full working https url>",
  "event": "<the protest/march/event it covers>", "event_year": <int>}}
No prose, JSON only.
"""


def find_sources(title: str, artist: str, year) -> list[dict]:
    try:
        items = llm.ask_json(PROMPT.format(title=title, artist=artist, year=year))
    except Exception as exc:                       # noqa: BLE001
        print(f"    ! Groq failed: {exc}")
        return []
    return items if isinstance(items, list) else items.get("sources", [])


def scrape(url: str, song_title: str) -> dict:
    """BeautifulSoup-scrape a source page: title, author (credit), and whether
    it mentions the song."""
    out = {"scraped": False, "page_title": "", "author": "", "mentions_song": False}
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        if resp.status_code != 200:
            return out
    except requests.RequestException:
        return out

    soup = BeautifulSoup(resp.text, "lxml")
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()

    out["scraped"] = True
    if soup.title:
        out["page_title"] = soup.title.get_text(strip=True)[:160]
    # Author for credit: <meta name="author"> or an article byline.
    meta = soup.find("meta", attrs={"name": "author"})
    if meta and meta.get("content"):
        out["author"] = meta["content"].strip()[:120]
    text = soup.get_text(separator=" ").lower()
    out["mentions_song"] = song_title.lower() in text
    return out


def main(limit: int = 8) -> None:
    songs = pd.read_csv(DATA / "songs.csv")
    songs = songs.sort_values("civic_power", ascending=False).head(limit)
    print(f"Finding + scraping sources for the top {len(songs)} songs ...\n")

    records = []
    for _, s in songs.iterrows():
        print(f"[{s['title']}] ({s['artist']}, {s['year']})")
        for src in find_sources(s["title"], s["artist"], s["year"]):
            url = str(src.get("url", "")).strip()
            if not url.startswith("http"):
                continue
            scraped = scrape(url, s["title"])
            print(f"    - {src.get('publisher', '?')}: "
                  f"{'scraped' if scraped['scraped'] else 'unreachable'}"
                  f"{', mentions song' if scraped['mentions_song'] else ''}")
            records.append({
                "song": s["title"], "artist": s["artist"], "song_year": int(s["year"]),
                "civic_power": float(s["civic_power"]),
                "publisher": src.get("publisher", ""), "url": url,
                "event": src.get("event", ""),
                "event_year": src.get("event_year"),
                **scraped,
            })
            time.sleep(1)

    (DATA / "sources.json").write_text(json.dumps(records, indent=2, ensure_ascii=False))
    n_mentions = sum(r["mentions_song"] for r in records)
    print(f"\nCollected {len(records)} sources "
          f"({n_mentions} mention their song) -> data/sources.json")


if __name__ == "__main__":
    main()
