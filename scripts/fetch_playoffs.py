"""
scripts/fetch_playoffs.py

Rebuilds data/reference/bbref_playoffs_advanced.csv: every player's playoff
advanced line (games, minutes, PER, win shares, BPM, VORP) for every BAA, NBA
and ABA postseason, from Basketball-Reference's /playoffs/<LG>_<YEAR>_advanced
pages.  The Kaggle/GitHub dataset the rest of the pipeline uses has regular
seasons only.

About 90 requests, paced at one every 3.6 seconds to stay under the site's
rate limit (20 requests a minute).  Pages are cached in data/raw/playoffs/.

    python scripts/fetch_playoffs.py
"""

import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
from lxml import html as LH

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import RAW_DIR, REF_DIR, LAST_COMPLETE_SEASON  # noqa: E402

CACHE = RAW_DIR / "playoffs"
LEAGUES = [("BAA", 1947, 1949), ("NBA", 1950, LAST_COMPLETE_SEASON), ("ABA", 1968, 1976)]
COLUMNS = {"player": "name", "team_id": "team", "age": "age", "g": "g", "mp": "mp", "per": "per",
           "ws": "ws", "ws_per_48": "ws_per_48", "bpm": "bpm", "vorp": "vorp"}


def fetch(lg: str, year: int) -> Path:
    path = CACHE / f"{lg}_{year}_advanced.html"
    if path.exists() and path.stat().st_size > 50_000:
        return path
    url = f"https://www.basketball-reference.com/playoffs/{lg}_{year}_advanced.html"
    for attempt in range(4):
        r = subprocess.run(["curl", "-s", "-A", "Mozilla/5.0", "-w", "%{http_code}", "-o", str(path), url],
                           capture_output=True, text=True)
        time.sleep(3.6)
        if r.stdout == "200":
            return path
        time.sleep(30 * (attempt + 1))
    raise RuntimeError(f"could not fetch {url} (last status {r.stdout})")


def parse(path: Path, lg: str, year: int) -> pd.DataFrame:
    doc = LH.fromstring(path.read_text())
    rows = []
    for tr in doc.xpath('//table//tbody/tr[not(contains(@class,"thead"))]'):
        pid = tr.xpath('./td[@data-stat="name_display" or @data-stat="player"]/@data-append-csv')
        if not pid:
            continue
        cells = {td.get("data-stat"): td.text_content() for td in tr.xpath("./td|./th")}
        rows.append({"player_id": pid[0], "season": year, "lg": lg,
                     **{new: cells.get(old) for old, new in COLUMNS.items()}})
    return pd.DataFrame(rows)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    frames = []
    for lg, first, last in LEAGUES:
        for year in range(first, last + 1):
            frames.append(parse(fetch(lg, year), lg, year))
            print(f"{lg} {year}: {len(frames[-1])} players", flush=True)
    out = pd.concat(frames, ignore_index=True)
    for c in ["age", "g", "mp", "per", "ws", "ws_per_48", "bpm", "vorp"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out[["player_id", "name", "season", "lg", "team", "age", "g", "mp", "per", "ws", "ws_per_48", "bpm", "vorp"]]
    out.to_csv(REF_DIR / "bbref_playoffs_advanced.csv", index=False)
    print(f"wrote {len(out)} rows")


if __name__ == "__main__":
    main()
