"""
scripts/derive_constants.py

Derives the three data-driven constants used in classifier.py directly from
the season-level data in hof.db.  Run this to verify or recalibrate whenever
the underlying dataset changes.

Usage:
    python scripts/derive_constants.py

Outputs suggested values for:
    WS_PER_VORP        — src/constants.py
    DEFAULT_VORP_DELTA — src/constants.py
    HOF_THRESHOLD      — src/classifier.py
"""

import sqlite3
import textwrap

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

DB_PATH = "data/hof.db"

# ---------------------------------------------------------------------------
# WS_PER_VORP
# Fit ws ~ vorp through the origin on all qualified player-seasons.
# Through-origin is appropriate because the constant is used multiplicatively
# (proj_ws = vorp * WS_PER_VORP) with no intercept term.
# ---------------------------------------------------------------------------
def derive_ws_per_vorp(conn: sqlite3.Connection) -> float:
    df = pd.read_sql("""
        SELECT vorp, ws FROM seasons
        WHERE vorp IS NOT NULL AND ws IS NOT NULL AND g >= 20
    """, conn)

    reg = LinearRegression(fit_intercept=False).fit(df[["vorp"]], df["ws"])
    slope = round(reg.coef_[0], 2)
    r2    = round(reg.score(df[["vorp"]], df["ws"]), 3)

    print(f"\n[WS_PER_VORP]")
    print(f"  n = {len(df):,}  |  slope = {reg.coef_[0]:.4f}  |  R² = {r2}")
    print(f"  → suggested value: {slope}")
    return slope


# ---------------------------------------------------------------------------
# DEFAULT_VORP_DELTA
# Mean year-over-year VORP change for players aged 30+.
# The fallback is only reached for extreme ages (40+) where the aging curve
# has fewer than ~15 data points.  Using the 30+ mean rather than the
# all-ages mean avoids inflating the default with early-career improvements.
# A conservative (slightly more negative) value is appropriate because
# projection errors at extreme ages compound over multiple seasons.
# ---------------------------------------------------------------------------
def derive_default_vorp_delta(conn: sqlite3.Connection) -> float:
    df = pd.read_sql("""
        SELECT player_id, season, age, vorp
        FROM seasons
        WHERE vorp IS NOT NULL AND g >= 20
        ORDER BY player_id, season
    """, conn)

    df["vorp_prev"]   = df.groupby("player_id")["vorp"].shift(1)
    df["season_prev"] = df.groupby("player_id")["season"].shift(1)
    df["delta"]       = df["vorp"] - df["vorp_prev"]

    consec = df[(df["season"] - df["season_prev"]) == 1].dropna(subset=["delta", "age"])

    # Age-30+ transitions only
    post_peak = consec[consec["age"] >= 30]
    mean_delta = post_peak["delta"].mean()

    # Show age-specific context so the chosen value is auditable
    age_means = consec.groupby("age")["delta"].agg(["mean", "count"])
    age_means.columns = ["mean_delta", "n"]
    sparse_ages = consec[consec["age"] >= 38].groupby("age")["delta"].agg(["mean", "count"])

    print(f"\n[DEFAULT_VORP_DELTA]")
    print(f"  Age-30+ mean delta: {mean_delta:.4f}  (n={len(post_peak):,})")
    print(f"  Age-38+ detail (where fallback is most often needed):")
    print(textwrap.indent(sparse_ages.rename(columns={"mean": "mean_delta", "count": "n"}).to_string(), "    "))
    # The fallback fires only for ages 40+ (< 15 data points per age).
    # Ages 40+ are too sparse (n<30) for reliable estimates, so we anchor on the
    # trend at the last well-sampled age: ages 35-39, where data is still meaningful.
    well_sampled = age_means[(age_means["n"] >= 30) & (age_means.index >= 35)]
    anchor = well_sampled["mean_delta"].mean() if not well_sampled.empty else mean_delta
    suggested = round(anchor - 0.05, 2)   # 5pp below the 35-39 trend as a conservative floor
    print(f"  Age-35-39 mean delta (last well-sampled window): {anchor:.4f}")
    print(f"  → suggested value: {suggested}  (5pp conservative below 35-39 anchor; "
          f"ages 40+ too sparse n<15 for reliable estimates)")
    return suggested


# ---------------------------------------------------------------------------
# HOF_THRESHOLD
# The composite score separates unambiguous HOFers (who receive a model
# probability floor of 0.80) from the rest of the population.
# Derived as the value that lies in the valley between the HOF and non-HOF
# composite distributions — concretely, the 5th percentile of confirmed HOF
# player composites (i.e., 95% of HOF players exceed the threshold).
#
# Composite formula mirrors compute_scores() in classifier.py:
#   peak7_vorp_sum * 1.0 + career_vorp * 0.3 + all_stars * 1.5 +
#   all_nba_1 * 4.0 + career_minutes * 0.001
# ---------------------------------------------------------------------------
def derive_hof_threshold(conn: sqlite3.Connection) -> float:
    players = pd.read_sql("SELECT player_id, hof_inducted FROM players", conn)

    career = pd.read_sql("""
        SELECT player_id,
               SUM(vorp)           AS career_vorp,
               SUM(g * 30)         AS career_minutes
        FROM seasons WHERE g >= 20
        GROUP BY player_id
    """, conn)

    # peak7 vorp: best 7 consecutive VORP — approximate here with top-7 sum
    # (close enough for threshold calibration; full logic lives in features.py)
    peak7 = pd.read_sql("""
        SELECT player_id, SUM(vorp) AS peak7_vorp_sum
        FROM (
            SELECT player_id, vorp,
                   ROW_NUMBER() OVER (PARTITION BY player_id ORDER BY vorp DESC) AS rn
            FROM seasons WHERE vorp IS NOT NULL AND g >= 20
        )
        WHERE rn <= 7
        GROUP BY player_id
    """, conn)

    awards = pd.read_sql("""
        SELECT player_id,
               SUM(CASE WHEN award = 'All_Star'  THEN 1 ELSE 0 END) AS all_stars,
               SUM(CASE WHEN award = 'All_NBA_1' THEN 1 ELSE 0 END) AS all_nba_1
        FROM awards
        GROUP BY player_id
    """, conn)

    df = (players
          .merge(career,  on="player_id", how="left")
          .merge(peak7,   on="player_id", how="left")
          .merge(awards,  on="player_id", how="left")
          .fillna(0))

    df["composite"] = (
        df["peak7_vorp_sum"] * 1.0 +
        df["career_vorp"]    * 0.3 +
        df["all_stars"]      * 1.5 +
        df["all_nba_1"]      * 4.0 +
        df["career_minutes"] * 0.001
    )

    hof     = df[df["hof_inducted"] == 1]["composite"]
    non_hof = df[df["hof_inducted"] == 0]["composite"]

    p5_hof     = hof.quantile(0.05)
    p95_nonhof = non_hof.quantile(0.95)

    # HOF_THRESHOLD purpose: floor display probability at 0.80 for unambiguous HOFers.
    # Derivation: set at the 75th percentile of confirmed HOF composite scores.
    # This floors the top quartile of HOFers (the all-time greats), while the
    # calibrated model handles borderline cases via its own probabilities.
    p75_hof      = hof.quantile(0.75)
    p99_non_hof  = non_hof.quantile(0.99)
    hof_coverage = (hof > p75_hof).mean()

    print(f"\n[HOF_THRESHOLD]")
    print(f"  HOF composite — median: {hof.median():.1f}  |  p75: {p75_hof:.1f}")
    print(f"  Non-HOF composite — p99: {p99_non_hof:.1f}")
    print(f"  At p75 threshold: {hof_coverage*100:.0f}% of HOF players floored, "
          f"{(non_hof > p75_hof).mean()*100:.1f}% non-HOF false positives")
    suggested = round(p75_hof, 1)
    print(f"  → suggested value: {suggested}  (75th pct of HOF composite scores)")
    return suggested


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    conn = sqlite3.connect(DB_PATH)

    ws_per_vorp    = derive_ws_per_vorp(conn)
    vorp_delta     = derive_default_vorp_delta(conn)
    hof_threshold  = derive_hof_threshold(conn)

    conn.close()

    print(f"""
{'='*55}
  Paste these into src/constants.py / src/classifier.py:

  WS_PER_VORP        = {ws_per_vorp}
  DEFAULT_VORP_DELTA = {vorp_delta}
  HOF_THRESHOLD      = {hof_threshold}
{'='*55}
""")
