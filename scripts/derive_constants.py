"""
scripts/derive_constants.py

Re-derives, from the data, every numeric constant in src/value.py that is not
fitted automatically on each run.  Run it after refreshing the data; if a
printed value drifts from the one in value.py, update value.py.

    python scripts/derive_constants.py      (after ingest.py and value.py)

Constants checked
-----------------
WS_PER_VORP_EARLY  VORP for 1947-51 seasons (no minutes, so no BPM) is WS / this.
                   Through-origin slope of WS on VORP in seasons with both
                   (20+ games).  The fit is dominated by big seasons, which is
                   the right population: the WS/VORP ratio in WS >= 9 seasons
                   is also ~2.4, and the 1947-51 players who matter (Mikan,
                   Pollard, Fulks) are star-level.  Printed alongside.
VORP constant k    VORP = k (BPM + 2) MP / (48 * 82).  value.py refits this
                   every run; printed here for the record.
ABA_FACTOR         How much an ABA season is worth relative to an NBA season.
                   Difference-in-differences on players who played 800+
                   minutes in the ABA in season t and 800+ in the NBA in t+1:
                   their change in per-48 value minus the average t -> t+1
                   change of NBA-to-NBA players of the same age (removes aging),
                   expressed as a share of their ABA per-48 value.  A ratio-of-
                   ratios version is noisier (small denominators) and lands
                   near 0.87 +/- 0.09, inside the same interval.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import DB_PATH                        # noqa: E402
from value import VORP_TO_WINS, ABA_FACTOR, WS_PER_VORP_EARLY, fit_vorp_constant  # noqa: E402

MIN_MP = 800


def ws_per_vorp(s: pd.DataFrame) -> tuple[float, float]:
    m = s[s["vorp"].notna() & s["ws"].notna() & (s["g"] >= 20)]
    slope = float((m["vorp"] * m["ws"]).sum() / (m["vorp"] ** 2).sum())
    big = m[m["ws"] >= 9]
    return slope, float(big["ws"].sum() / big["vorp"].sum())


def aba_factor(s: pd.DataFrame) -> tuple[float, int, float]:
    s = s[s["mp_total"] >= MIN_MP].copy()
    # Per-48 value before the ABA discount and schedule scaling.
    raw = 0.5 * s["vorp_full"] * VORP_TO_WINS + 0.5 * s["ws"]
    s["v48"] = raw / s["mp_total"] * 48
    cur = s[["player_id", "season", "lg", "age", "v48"]]
    nxt = cur.assign(season=cur["season"] - 1)[["player_id", "season", "lg", "v48"]]
    pairs = cur.merge(nxt, on=["player_id", "season"], suffixes=("", "_next"))

    nba = pairs[(pairs["lg"] == "NBA") & (pairs["lg_next"] == "NBA") & (pairs["season"] >= 1968)]
    aging = (nba["v48_next"] - nba["v48"]).groupby(nba["age"]).mean()

    movers = pairs[(pairs["lg"] == "ABA") & (pairs["lg_next"] == "NBA")].copy()
    movers["excess"] = movers["v48_next"] - movers["v48"] - movers["age"].map(aging)
    movers = movers.dropna(subset=["excess"])

    def est(m):
        return 1 + m["excess"].mean() / m["v48"].mean()

    rng = np.random.default_rng(0)
    boots = [est(movers.sample(len(movers), replace=True, random_state=rng)) for _ in range(2000)]
    return float(est(movers)), len(movers), float(np.std(boots))


def main():
    engine = create_engine(f"sqlite:///{DB_PATH}")
    s = pd.read_sql("SELECT * FROM seasons", engine)
    if "vorp_full" not in s.columns:
        sys.exit("Run src/value.py first.")

    k = fit_vorp_constant(s)
    w, w_big = ws_per_vorp(s)
    f, n, se = aba_factor(s)
    print(f"VORP constant k     derived {k:.3f}   (refit automatically each run)")
    print(f"WS_PER_VORP_EARLY   derived {w:.2f}    in value.py {WS_PER_VORP_EARLY}   (WS>=9 seasons: {w_big:.2f})")
    print(f"ABA_FACTOR          derived {f:.2f} +/- {se:.2f} (n={n} ABA->NBA movers)   in value.py {ABA_FACTOR}")


if __name__ == "__main__":
    main()
