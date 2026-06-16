"""
STAGE 1 — load songs about democracy & civics from the music dataset.

Source: "Music Dataset: Lyrics and Metadata 1950-2019" (tcc_ceds_music.csv),
mirrored on Kaggle and Mendeley. It ALREADY contains lyrics, so there is
nothing to scrape here -- a CSV is data, so we read it with pandas. (Beautiful
Soup is used later, in sources.py, to scrape the supporting web pages.)

Download the CSV and save it as  data/music.csv  (see README). If it's missing
we fall back to the tiny sample in sample_data/ so the pipeline still runs.

We score each song's "civic power" = how strongly its lyrics use the language
of freedom/rights/struggle, and keep the strongest ones.

Run:  python src/songs.py
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CSV_CANDIDATES = [DATA / "music.csv", ROOT / "sample_data" / "sample_music.csv"]

# The language of democracy & civic struggle. Edit freely.
CIVIC_TERMS = [
    "freedom", "free", "liberty", "rights", "vote", "voting", "justice",
    "equal", "equality", "stand", "fight", "march", "protest", "overcome",
    "power", "oppress", "chains", "revolution", "democracy", "unite", "united",
    "brother", "sister", "peace", "strong", "rise", "rising", "people",
    "struggle", "change", "believe", "victory", "war", "slave", "change"
]
TERM_RE = re.compile(r"\b(" + "|".join(CIVIC_TERMS) + r")\b", re.I)

KEEP_TOP = 25   # keep the strongest civic songs; keeps the corpus focused


def _find_csv() -> Path:
    for p in CSV_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError(
        "No dataset found. Download tcc_ceds_music.csv -> data/music.csv "
        "(see README), or keep sample_data/sample_music.csv.")


def _column(df: pd.DataFrame, *names: str) -> str:
    """Find a column by any of several possible names (case-insensitive)."""
    lower = {c.lower(): c for c in df.columns}
    for n in names:
        if n in lower:
            return lower[n]
    raise KeyError(f"none of {names} in columns {list(df.columns)}")


def civic_power(lyrics: str) -> float:
    """Civic-term matches per 100 words -- the song's 'power' to rally."""
    words = re.findall(r"[a-z']+", str(lyrics).lower())
    if not words:
        return 0.0
    return round(100.0 * len(TERM_RE.findall(str(lyrics))) / len(words), 2)


def load_relevant() -> pd.DataFrame:
    path = _find_csv()
    df = pd.read_csv(path)
    print(f"Loaded {len(df):,} songs from {path.relative_to(ROOT)}")

    artist = _column(df, "artist_name", "artist")
    track = _column(df, "track_name", "track", "song", "title")
    year = _column(df, "release_date", "year")
    lyrics = _column(df, "lyrics")
    try:
        genre = _column(df, "genre")
    except KeyError:
        df["genre"] = "unknown"
        genre = "genre"

    out = df[[artist, track, year, genre, lyrics]].copy()
    out.columns = ["artist", "title", "year", "genre", "lyrics"]
    out["year"] = pd.to_numeric(out["year"], errors="coerce").astype("Int64")
    out["decade"] = (out["year"] // 10 * 10).astype("Int64")
    out["civic_power"] = out["lyrics"].apply(civic_power)

    relevant = (out[out["civic_power"] > 0]
                .sort_values("civic_power", ascending=False)
                .head(KEEP_TOP)
                .sort_values("year")
                .reset_index(drop=True))
    return relevant


def main() -> None:
    DATA.mkdir(exist_ok=True)
    rel = load_relevant()
    rel.to_csv(DATA / "songs.csv", index=False)
    print(f"\nKept {len(rel)} civic songs -> data/songs.csv")
    print(rel[["year", "genre", "artist", "title", "civic_power"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
