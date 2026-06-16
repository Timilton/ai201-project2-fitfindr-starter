"""
STAGE 3 — statistical analysis with numpy.

Question: do songs with more lyrical "civic power" get discussed more by the
vetted supporting sources (Smithsonian, Library of Congress, scholars, press)?

We count, per song, how many sources mention it, then:
  * Pearson correlation (numpy) of civic_power vs. source-mentions;
  * a per-song correlation score (power x discussion), ranked;
  * a timeline of mentioned songs by year.

Run:  python src/analyze.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"


def pearson(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def main() -> None:
    OUT.mkdir(exist_ok=True)
    songs = pd.read_csv(DATA / "songs.csv")
    sources = json.loads((DATA / "sources.json").read_text())

    # Count, per song title, how many sources mention it + who.
    mention_count, mention_pubs = {}, {}
    for src in sources:
        for title in src["songs_mentioned"]:
            mention_count[title] = mention_count.get(title, 0) + 1
            mention_pubs.setdefault(title, []).append(src["publisher"])

    songs["n_mentions"] = songs["title"].map(mention_count).fillna(0).astype(int)
    songs["mentioned_by"] = songs["title"].map(
        lambda t: ", ".join(sorted(set(mention_pubs.get(t, [])))))

    # Headline numpy statistic.
    r = pearson(songs["civic_power"], songs["n_mentions"])

    # Per-song correlation score = normalized(power) x normalized(mentions).
    def norm(col):
        v = songs[col].to_numpy(float)
        return (v - v.min()) / (np.ptp(v) or 1)
    songs["correlation_score"] = (norm("civic_power") * norm("n_mentions")).round(3)

    ranked = songs.sort_values(["correlation_score", "civic_power"],
                               ascending=False)
    ranked.to_csv(OUT / "song_stats.csv", index=False)

    # Timeline: songs that sources actually discuss, by year.
    timeline = (songs[songs["n_mentions"] > 0]
                .sort_values("year")[["year", "artist", "title",
                                      "n_mentions", "mentioned_by"]])
    timeline.to_csv(OUT / "timeline.csv", index=False)

    n_reach = sum(s["scraped"] for s in sources)
    lines = ["# Songs & Civic Sources — Correlation Report\n"]
    lines.append(f"Scraped **{n_reach}/{len(sources)} sources**; analyzed "
                 f"**{len(songs)} civic songs**; "
                 f"**{int(songs['n_mentions'].sum())}** total song-mentions.\n")
    lines.append("## numpy correlation\n")
    lines.append(f"civic-power vs. source-mentions: **r = {r:.3f}**\n")
    lines.append("Positive r = more powerful lyrics tend to be discussed more "
                 "by archival/scholarly sources -- evidence song and civic "
                 "attention move together (correlation, not causation).\n")
    lines.append("## Songs most discussed by sources\n```")
    shown = ranked[ranked["n_mentions"] > 0][
        ["year", "artist", "title", "civic_power", "n_mentions", "mentioned_by"]]
    lines.append((shown if not shown.empty else
                  pd.DataFrame({"note": ["no song matched any scraped source"]}))
                 .to_string(index=False))
    lines.append("```")
    (OUT / "report.md").write_text("\n".join(lines))

    print(f"civic-power vs source-mentions:  r = {r:.3f}\n")
    print(ranked[["year", "title", "civic_power", "n_mentions"]]
          .head(15).to_string(index=False))
    print(f"\nWrote song_stats.csv, timeline.csv, report.md -> output/")


if __name__ == "__main__":
    main()
