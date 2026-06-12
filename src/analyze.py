"""
STAGE 3 — statistical analysis with numpy.

Questions:
  * Do songs with more "civic power" (rallying language) get discussed more by
    supporting sources?  -> Pearson correlation (numpy).
  * Which songs correlate most strongly with civic events?  -> a per-song score.
  * Timeline of events, ordered by how strongly they correlate with their song.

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
    srcs = pd.DataFrame(json.loads((DATA / "sources.json").read_text()))
    if srcs.empty:
        print("No sources collected; run src/sources.py first.")
        return

    # Per-song aggregates.
    per_song = srcs.groupby(["song", "artist", "song_year", "civic_power"]).agg(
        n_sources=("url", "count"),
        n_mentions=("mentions_song", "sum"),
        n_events=("event", "nunique"),
    ).reset_index()

    # Correlation score: a song's lyric power x how much sources actually
    # discuss it. Normalize each to 0-1 so the product is comparable.
    def norm(c):
        v = per_song[c].to_numpy(float)
        return (v - v.min()) / (np.ptp(v) or 1)
    per_song["correlation_score"] = (norm("civic_power") * norm("n_mentions")).round(3)

    # The headline numpy statistics.
    r_power_mentions = pearson(per_song["civic_power"], per_song["n_mentions"])
    r_power_sources = pearson(per_song["civic_power"], per_song["n_sources"])

    per_song = per_song.sort_values("correlation_score", ascending=False)
    per_song.to_csv(OUT / "song_stats.csv", index=False)

    # Timeline of events, ordered by correlation strength.
    timeline = srcs.dropna(subset=["event_year"]).copy()
    timeline = timeline.merge(
        per_song[["song", "correlation_score"]], on="song", how="left")
    timeline = (timeline.sort_values("correlation_score", ascending=False)
                [["event_year", "event", "song", "publisher", "correlation_score"]])
    timeline.to_csv(OUT / "timeline.csv", index=False)

    # Report.
    lines = ["# Songs & Civic Events — Correlation Report\n"]
    lines.append(f"Analyzed **{len(per_song)} songs** and "
                 f"**{len(srcs)} supporting sources**.\n")
    lines.append("## numpy correlations\n")
    lines.append(f"- civic-power vs. times sources mention the song: "
                 f"**r = {r_power_mentions:.3f}**")
    lines.append(f"- civic-power vs. number of sources found: "
                 f"**r = {r_power_sources:.3f}**\n")
    lines.append("Positive r = more powerful lyrics tend to draw more civic "
                 "discussion -- evidence the song and the events move together.\n")
    lines.append("## Songs ranked by song-event correlation\n```")
    lines.append(per_song[["song", "artist", "song_year", "civic_power",
                           "n_sources", "n_mentions", "correlation_score"]]
                 .to_string(index=False))
    lines.append("```\n## Event timeline (strongest correlation first)\n```")
    lines.append(timeline.to_string(index=False))
    lines.append("```")
    (OUT / "report.md").write_text("\n".join(lines))

    print(f"civic-power vs source-mentions:  r = {r_power_mentions:.3f}")
    print(f"civic-power vs source-count:     r = {r_power_sources:.3f}\n")
    print(per_song[["song", "civic_power", "n_sources", "n_mentions",
                    "correlation_score"]].to_string(index=False))
    print(f"\nWrote song_stats.csv, timeline.csv, report.md -> output/")


if __name__ == "__main__":
    main()
