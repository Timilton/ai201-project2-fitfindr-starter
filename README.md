# Songs of Democracy — do freedom songs correlate with civic events?

Takes songs about freedom/civics (1950–2019), finds the protests, marches, and
legislation around them, and measures statistically whether a song's rallying
power lines up with how much it's discussed in civic sources.

## The 3 stages

```
1. SONGS    pandas              load the music dataset, keep civic songs,
                                score each song's "civic power" from its lyrics
2. SOURCES  Groq + BeautifulSoup  Groq names supporting sources (Library of
                                  Congress, magazines); BeautifulSoup scrapes
                                  each page for its text, author, song mentions
3. ANALYZE  numpy               correlate civic power vs. source discussion;
                                rank songs; build an event timeline
```

Which tool does what:
- **pandas** reads the dataset CSV (a CSV is data, not a web page).
- **BeautifulSoup** scrapes the *supporting web pages* in stage 2 — that's what it's for.
- **Groq** suggests which reputable sources to look at.
- **numpy** does the correlation statistics.

## Setup

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

Put your Groq key in `.env` (already there): `GROQ_API_KEY=gsk_...`
Get one at https://console.groq.com/keys

## Get the dataset

Download `tcc_ceds_music.csv` from either mirror and save it as **`data/music.csv`**:
- Mendeley: https://data.mendeley.com/datasets/3t9vbwxgr5/2
- Kaggle: https://www.kaggle.com/datasets/saurabhshahane/music-dataset-1950-to-2019

If it's missing, the pipeline uses the tiny `sample_data/sample_music.csv` so it still runs.

## Run

```bash
python src/run.py          # all three stages
# or individually:
python src/songs.py
python src/sources.py
python src/analyze.py
```

## Outputs (`output/`)
- `song_stats.csv` — per-song civic power, source counts, correlation score
- `timeline.csv` — events ordered by how strongly they correlate with their song
- `report.md` — the numpy correlations in plain language

## Files
```
src/llm.py        ~55 lines   Groq client
src/songs.py      stage 1     pandas load + civic filter
src/sources.py    stage 2     Groq + BeautifulSoup
src/analyze.py    stage 3     numpy stats
src/run.py        runner
```
