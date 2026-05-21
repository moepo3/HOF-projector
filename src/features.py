"""
features.py

Builds the full feature vector for every player in the database.
These features feed directly into the archetype clustering and HOF classifier.

Feature groups:
    1. Peak 3-year window  — absolute ceiling (best consecutive 3 seasons)
    2. Peak 7-year window  — sustained prime (best consecutive 7 seasons)
    3. Career averages     — longevity and total contribution
    4. Efficiency metrics  — era-adjusted TS%, scoring quality
    5. Award score         — weighted accolades
    6. Championship score  — VORP-share of championships
    7. Three-point profile — era-adjusted, only for post-1980 seasons
    8. Defensive profile   — position-aware blocks/steals vs DBPM

Usage:
    python src/features.py
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

sys.path.insert(0, "src")
from constants import NBA_CHAMPIONS, FINALS_MVP

DB_PATH = "data/hof.db"
Path("data/processed").mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
)
log = logging.getLogger(__name__)

# Award weights used to build a single composite accolade score per player.
# Weights reflect approximate HOF relevance — MVP and Finals MVP are most
# predictive; All-Star is common enough to need lower weight.
AWARD_WEIGHTS = {
    "MVP":          10.0,
    "Finals_MVP":    7.0,
    "DPOY":          5.0,
    "Scoring_Champ": 3.0,
    "ROY":           2.0,
    "All_NBA_1":     5.0,
    "All_NBA_2":     3.0,
    "All_NBA_3":     1.5,
    "All_Defense_1": 3.0,
    "All_Defense_2": 1.5,
    "All_Star":      1.0,
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_data(db_path: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    engine  = create_engine(f"sqlite:///{db_path}")
    players = pd.read_sql("SELECT * FROM players", engine)
    seasons = pd.read_sql("SELECT * FROM seasons", engine)
    awards  = pd.read_sql("SELECT * FROM awards",  engine)
    log.info(f"Loaded {len(players)} players, {len(seasons)} seasons, {len(awards)} awards")
    return players, seasons, awards


# ---------------------------------------------------------------------------
# Era-adjusted league averages
# Used to normalize stats relative to the league in a given season.
# Without this, a 25 PPG scorer in the 1960s looks the same as one in 2020
# even though league scoring rates differed significantly.
# ---------------------------------------------------------------------------
def compute_era_averages(seasons: pd.DataFrame) -> pd.DataFrame:
    # Only NBA/BAA seasons with meaningful playing time
    nba = seasons[seasons["lg"].isin(["NBA", "BAA"]) | seasons["lg"].isna()]
    nba = nba[nba["g"] >= 20]

    era_cols = ["pts_per75", "ast_per75", "trb_per75", "stl_per75",
                "blk_per75", "ts_pct", "fg3a", "fg3"]

    era_avgs = (
        nba.groupby("season")[era_cols]
        .mean()
        .reset_index()
        .rename(columns={c: f"lg_{c}" for c in era_cols})
    )

    # Track league-average 3-point attempt rate for era adjustment
    if "lg_fg3a" in era_avgs.columns:
        era_avgs["lg_3p_rate"] = era_avgs["lg_fg3a"]

    return era_avgs


# ---------------------------------------------------------------------------
# Peak window calculation
# Core of the feature set — find best N consecutive seasons by VORP.
# Consecutive means no calendar gap > 1 year (allows for lockout seasons).
# Using VORP as the ranking column naturally weights seasons where the player
# actually impacted winning, not just seasons with high counting stats.
# ---------------------------------------------------------------------------
def best_consecutive_window(
    player_seasons: pd.DataFrame,
    n: int,
    value_col: str = "vorp"
) -> pd.DataFrame:
    df = player_seasons.sort_values("season").reset_index(drop=True)
    df = df[df[value_col].notna()]

    if len(df) == 0:
        return pd.DataFrame()

    # If fewer seasons than the window size, use all available
    if len(df) <= n:
        return df

    best_sum   = -np.inf
    best_start = 0

    for i in range(len(df) - n + 1):
        window = df.iloc[i:i + n]

        # Skip windows with a gap > 1 year (injury, retirement, etc.)
        season_diffs = window["season"].diff().dropna()
        if (season_diffs > 2).any():
            continue

        window_sum = window[value_col].sum()
        if window_sum > best_sum:
            best_sum   = window_sum
            best_start = i

    return df.iloc[best_start:best_start + n]


# ---------------------------------------------------------------------------
# Per-75 averages for a window of seasons
# Weighted by games played so a 70-game season counts more than a 20-game one.
# ---------------------------------------------------------------------------
def window_averages(window: pd.DataFrame) -> dict:
    if window.empty:
        return {}

    g       = window["g"].fillna(0)
    total_g = g.sum()
    if total_g == 0:
        return {}

    stats = ["pts_per75", "ast_per75", "trb_per75", "stl_per75", "blk_per75",
             "bpm", "obpm", "dbpm", "ws_per_48", "ts_pct", "usg_pct", "per",
             "fg3a", "fg3", "fg3_pct"]

    result = {}
    for stat in stats:
        if stat in window.columns and window[stat].notna().any():
            result[stat] = np.average(window[stat].fillna(0), weights=g)

    result["vorp_sum"]  = window["vorp"].sum() if "vorp" in window.columns else np.nan
    result["ws_sum"]    = window["ws"].sum()   if "ws"   in window.columns else np.nan
    result["seasons_n"] = len(window)

    return result


# ---------------------------------------------------------------------------
# Three-point era adjustment
# Puts 1990s shooters and 2020s shooters on the same scale by expressing
# each player's 3-point volume as a z-score relative to league average.
# Pre-1980 seasons are NaN since the 3-point line didn't exist.
# ---------------------------------------------------------------------------
def compute_3p_era_adjusted(
    seasons: pd.DataFrame,
    era_avgs: pd.DataFrame
) -> pd.DataFrame:
    s = seasons.merge(era_avgs[["season", "lg_fg3a"]], on="season", how="left")

    # League standard deviation of 3PA by season
    nba    = seasons[seasons["g"] >= 20]
    lg_std = (
        nba.groupby("season")["fg3a"]
        .std()
        .reset_index()
        .rename(columns={"fg3a": "lg_fg3a_std"})
    )
    s = s.merge(lg_std, on="season", how="left")

    mask = s["season"] >= 1980
    s.loc[mask, "fg3a_era_adj"] = (
        (s.loc[mask, "fg3a"].fillna(0) - s.loc[mask, "lg_fg3a"].fillna(0)) /
        s.loc[mask, "lg_fg3a_std"].replace(0, np.nan)
    )
    s.loc[~mask, "fg3a_era_adj"] = np.nan

    s.loc[mask, "fg3_era_adj"] = (
        (s.loc[mask, "fg3"].fillna(0) - s.loc[mask, "lg_fg3"].fillna(0))
        if "lg_fg3" in s.columns
        else s.loc[mask, "fg3a_era_adj"] * s.loc[mask, "fg3_pct"].fillna(0.35)
    )

    return s


# ---------------------------------------------------------------------------
# Award score
# Sums weighted accolades from the awards table and adds Finals MVP
# from the hardcoded reference (the Kaggle dataset doesn't include it).
# ---------------------------------------------------------------------------
def compute_award_score(player_id: str, awards: pd.DataFrame) -> float:
    player_awards  = awards[awards["player_id"] == player_id]
    base_score     = player_awards["award_weight"].sum() if not player_awards.empty else 0.0

    finals_mvp_count = sum(1 for pid in FINALS_MVP.values() if pid == player_id)
    finals_mvp_score = finals_mvp_count * AWARD_WEIGHTS["Finals_MVP"]

    return base_score + finals_mvp_score


# ---------------------------------------------------------------------------
# Championship score
# For each ring a player won, computes their VORP share of their team's
# total VORP that season. Summed across all rings.
#
# This rewards players who were the primary reason their team won,
# not players who happened to be on a great team (low VORP share).
# ---------------------------------------------------------------------------
def compute_championship_scores(seasons: pd.DataFrame) -> pd.DataFrame:
    champ_records = []

    for season, team_abbrev in NBA_CHAMPIONS.items():
        team_season = seasons[
            (seasons["season"] == season) &
            (seasons["team"] == team_abbrev) &
            (seasons["vorp"].notna())
        ]

        if team_season.empty:
            continue

        # Minimum of 0.1 prevents division by zero on teams with all-negative VORP
        team_vorp_total = max(team_season["vorp"].sum(), 0.1)

        for _, row in team_season.iterrows():
            player_vorp = max(row["vorp"], 0)   # negative VORP gets 0 share
            vorp_share  = player_vorp / team_vorp_total
            champ_records.append({
                "player_id":       row["player_id"],
                "season":          season,
                "ring_vorp_share": vorp_share,
                "ring_vorp":       player_vorp,
                "champion_team":   team_abbrev,
            })

    champ_df = pd.DataFrame(champ_records)
    if champ_df.empty:
        return pd.DataFrame(columns=["player_id", "championship_score", "rings"])

    return (
        champ_df.groupby("player_id")
        .agg(
            championship_score=("ring_vorp_share", "sum"),
            rings=("season", "count"),
        )
        .reset_index()
    )


# ---------------------------------------------------------------------------
# Defensive profile score
# Avoids rewarding "gambling" defenders who rack up steals but hurt the team.
# Blocks and steals only count positively if DBPM is also positive —
# meaning the player's overall defensive impact validates the counting stats.
# ---------------------------------------------------------------------------
def compute_defensive_score(peak_window: pd.DataFrame) -> float:
    if peak_window.empty:
        return 0.0

    avg  = peak_window.mean(numeric_only=True)
    dbpm = avg.get("dbpm",      0.0) or 0.0
    blk  = avg.get("blk_per75", 0.0) or 0.0
    stl  = avg.get("stl_per75", 0.0) or 0.0

    # Positive DBPM amplifies blocks/steals; negative DBPM discounts them
    dbpm_multiplier = max(0.5 + dbpm * 0.2, 0.1)

    return round(dbpm * 2.0 + blk * dbpm_multiplier + stl * dbpm_multiplier, 4)


# ---------------------------------------------------------------------------
# Main feature builder
# Iterates over every player, computes all feature groups, and assembles
# a single row per player. Saves to player_features.csv.
# ---------------------------------------------------------------------------
def build_features(db_path: str = DB_PATH) -> pd.DataFrame:
    players, seasons, awards = load_data(db_path)

    # Restrict to NBA/BAA only — exclude ABA seasons
    seasons = seasons[seasons["lg"].isin(["NBA", "BAA"]) | seasons["lg"].isna()]

    # Drop seasons with too few games to be meaningful
    seasons = seasons[seasons["g"] >= 20]

    # Compute era averages once, reuse for every player
    era_avgs = compute_era_averages(seasons)

    # Add era-adjusted 3-point columns to the seasons table
    seasons  = compute_3p_era_adjusted(seasons, era_avgs)

    # Championship VORP shares — computed once across all seasons
    log.info("Computing championship scores...")
    champ_scores = compute_championship_scores(seasons)

    # Era-average TS% per season — used to express individual efficiency
    # relative to the league that year, not in absolute terms
    era_ts = era_avgs[["season", "lg_ts_pct"]].copy() if "lg_ts_pct" in era_avgs.columns else None

    feature_rows = []
    log.info(f"Building features for {len(players)} players...")

    for i, player in players.iterrows():
        pid = player["player_id"]

        # Get this player's seasons sorted by year
        ps = seasons[seasons["player_id"] == pid].sort_values("season")

        if ps.empty:
            continue

        # Rank seasons by VORP if available; fall back to pts_per75 for pre-1974
        # players who predate VORP tracking
        rank_col     = "vorp" if ps["vorp"].notna().any() else "pts_per75"
        peak3_window = best_consecutive_window(ps, 3, rank_col)
        peak7_window = best_consecutive_window(ps, 7, rank_col)

        peak3_avgs  = window_averages(peak3_window)
        peak7_avgs  = window_averages(peak7_window)
        career_avgs = window_averages(ps)

        award_score = compute_award_score(pid, awards)

        # Championship score and ring count from pre-computed table
        champ_row   = champ_scores[champ_scores["player_id"] == pid]
        champ_score = float(champ_row["championship_score"].values[0]) if not champ_row.empty else 0.0
        rings       = int(champ_row["rings"].values[0])                 if not champ_row.empty else 0

        # Defensive score uses the peak 7-year window — best sustained defense
        def_score   = compute_defensive_score(peak7_window)

        # Average difference from league-mean TS% over the player's career
        # Positive = more efficient than average for their era
        ts_vs_era = np.nan
        if "ts_pct" in ps.columns and era_ts is not None:
            ps_ts = ps[ps["ts_pct"].notna()].merge(era_ts, on="season", how="left")
            if not ps_ts.empty:
                ts_vs_era = (ps_ts["ts_pct"] - ps_ts["lg_ts_pct"]).mean()

        # Assemble the feature row for this player
        row = {
            "player_id":          pid,
            "name":               player.get("name"),
            "hof_inducted":       int(player.get("hof_inducted", 0) or 0),
            "retired":            int(player.get("retired", 1) or 1),
            "seasons_played":     len(ps),
            "games_played":       ps["g"].sum(),
            # career_minutes discounts end-of-career bench stints better than games_played
            "career_minutes":     (ps["g"] * ps["mp_per_game"]).sum() if "mp_per_game" in ps.columns else ps["g"].sum() * 30,
            "award_score":        award_score,
            "championship_score": champ_score,
            "rings":              rings,
            "defensive_score":    def_score,
            "ts_vs_era_avg":      ts_vs_era,
            "career_vorp":        ps["vorp"].sum() if "vorp" in ps.columns else np.nan,
            "career_ws":          ps["ws"].sum()   if "ws"   in ps.columns else np.nan,
        }

        # Flatten peak3, peak7, and career averages into prefixed columns
        for prefix, avgs in [("peak3", peak3_avgs), ("peak7", peak7_avgs), ("career", career_avgs)]:
            for stat, val in avgs.items():
                row[f"{prefix}_{stat}"] = val

        feature_rows.append(row)

    features = pd.DataFrame(feature_rows)
    log.info(f"Features built: {len(features)} players")

    out_path = "data/processed/player_features.csv"
    features.to_csv(out_path, index=False)
    log.info(f"Saved to {out_path}")

    # Sanity check — HOF averages should be meaningfully higher across the board
    hof     = features[features["hof_inducted"] == 1]
    non_hof = features[features["hof_inducted"] == 0]
    check_cols = [c for c in ["peak7_vorp_sum", "peak7_pts_per75", "award_score",
                               "championship_score", "rings", "career_vorp"]
                  if c in features.columns]
    log.info(f"\n=== HOF Player Averages (sanity check) ===\n{hof[check_cols].mean().round(2).to_string()}")
    log.info(f"\n=== Non-HOF Player Averages ===\n{non_hof[check_cols].mean().round(2).to_string()}")

    return features


if __name__ == "__main__":
    build_features()
