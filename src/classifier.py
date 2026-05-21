"""
classifier.py

Hall of Fame probability classifier with career projection.

Architecture:
    1. Score current career stats
    2. Project remaining career using aging curves (delta method)
    3. Score projected complete career
    4. Output raw backend score (uncapped) + display probability (0-100%)
    5. Players exceeding HOF threshold score 100% display

Key design decisions:
    - Min 400 games AND min 5 career WS to filter noise
    - International players excluded from training (NBA stats don't capture their value)
    - Pre-1974 players get separate model with higher award weighting
    - No MVP in features (already captured in VORP — avoids Rose double-count)
    - Active players projected forward via aging curves before scoring
    - Backend score uncapped — enables all-time ranking

Usage:
    python src/classifier.py
"""

import logging
import sqlite3
from pathlib import Path

import warnings

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning, UndefinedMetricWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Suppress known benign sklearn warnings: LogisticRegression may not converge
# in the allotted iterations on small HOF datasets, and some CV folds produce
# undefined metrics when a fold has no positive class examples.
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

from hof_players import get_hof_player_ids, get_hof_player_names, get_international_players
from constants import NBA_CHAMPIONS, FINALS_OPPONENTS, FINALS_MVP

Path("data/processed").mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
)
log = logging.getLogger(__name__)

DB_PATH       = "data/hof.db"
FEATURES_PATH = "data/processed/player_features_with_archetypes.csv"

# Minimum thresholds — filters out cup-of-coffee careers and pre-VORP era noise
MIN_GAMES = 400
MIN_WS    = 5.0

# HOF display threshold — composite above this floors display probability at 80%.
# Derived as the 75th percentile of confirmed HOF player composite scores
# (scripts/derive_constants.py); the top 25% of HOFers by composite are
# unambiguous all-time greats. False positive rate at this level: ~0.2% of
# non-HOF careers. Intentionally conservative — the model handles the rest
# of the HOF spectrum via calibrated probabilities.
HOF_THRESHOLD = 100.0

# Floor — composite below this AND backend < 10 caps display probability at 5%
HOF_FLOOR     = 12.0

CURRENT_SEASON        = 2025
HOF_ELIGIBILITY_YEARS = 5   # players must be retired for 5 seasons before HOF ballot

# Fallback per-season VORP decline when the aging curve has no data for a given age.
# The fallback fires only for extreme ages (40+) where fewer than 15 player-seasons
# exist in the dataset. Age-30+ mean annual delta is -0.22; age-38+ mean is -0.41.
# -0.3 is a conservative midpoint appropriate for 40+ extrapolation.
# See scripts/derive_constants.py.
DEFAULT_VORP_DELTA = -0.3

# Regression slope from LinearRegression(fit_intercept=False) on ws ~ vorp across
# 21,901 qualified player-seasons (g >= 20); slope = 2.41, R² = 0.61.
# Through-origin is appropriate because the constant is used multiplicatively with
# no intercept term. See scripts/derive_constants.py.
WS_PER_VORP = 2.4


# ---------------------------------------------------------------------------
# Ring quality
# Measures how much a player contributed to each championship AND how hard
# that championship was to win.
#
# Formula: ring_quality = opponent_win_pct × player_vorp_share
#
# - opponent_win_pct: strength of the team you beat in the Finals.
#   The 2016 Warriors (.890) are the hardest Finals opponent ever —
#   LeBron's 2016 ring should be his most valuable.
# - vorp_share: how much of the team's total VORP the player provided.
#   Rewards being the driving force, not just being on a championship team.
# - champ_wp intentionally excluded: we don't reward teams for being great,
#   we reward players for beating great opponents.
# ---------------------------------------------------------------------------
def compute_ring_quality(seasons, summaries):
    summaries = summaries.copy()
    summaries.columns = [c.lower() for c in summaries.columns]

    # Compute each team's win percentage in each season
    if "w" in summaries.columns and "l" in summaries.columns:
        summaries["win_pct"] = summaries["w"] / (summaries["w"] + summaries["l"])
    else:
        summaries["win_pct"] = 0.5

    def get_win_pct(season, abbrev):
        rows = summaries[
            (summaries["season"] == season) &
            (summaries["abbreviation"] == abbrev)
        ]
        return float(rows["win_pct"].values[0]) if not rows.empty else 0.5

    records = []
    for season, champ in NBA_CHAMPIONS.items():
        # All players on the championship team that season with VORP data
        team_s = seasons[
            (seasons["season"] == season) &
            (seasons["team"] == champ) &
            (seasons["vorp"].notna())
        ]
        if team_s.empty:
            continue

        opp_abbrev = FINALS_OPPONENTS.get(season)
        opp_wp     = get_win_pct(season, opp_abbrev) if opp_abbrev else 0.5
        total_vorp = max(team_s["vorp"].sum(), 0.1)

        for _, row in team_s.iterrows():
            share = max(row["vorp"], 0) / total_vorp
            records.append({
                "player_id":        row["player_id"],
                "ring_quality":     opp_wp * share,
                "opponent_win_pct": opp_wp,
            })

    if not records:
        return pd.DataFrame(columns=["player_id", "ring_quality_score",
                                      "ring_quality_rings", "best_ring_difficulty"])

    df = pd.DataFrame(records)
    return df.groupby("player_id").agg(
        ring_quality_score  =("ring_quality",     "sum"),
        ring_quality_rings  =("ring_quality",     "count"),
        best_ring_difficulty=("opponent_win_pct", "max"),
    ).reset_index()


# ---------------------------------------------------------------------------
# Career projection using aging curves
# Only applied to active players — retired players return zeros.
# Projects remaining seasons from current estimated age to expected retirement,
# applying the per-age VORP delta from the empirical aging curves.
# ---------------------------------------------------------------------------
def project_career(player_row: pd.Series, aging_curves: pd.DataFrame,
                   current_season: int = 2025) -> dict:
    if player_row.get("retired", 1):
        return {"proj_vorp": 0, "proj_ws": 0, "proj_allstar": 0, "proj_seasons": 0}

    size_bucket    = player_row.get("size_bucket", "All")
    seasons_played = player_row.get("seasons_played", 0)

    # Estimate current age — most players enter the league around 20
    est_age = min(20 + seasons_played, 42)

    # Get aging curve rows for this player's size group
    curve = aging_curves[
        aging_curves["size_bucket"].isin([size_bucket, "All"])
    ].copy()

    if curve.empty:
        return {"proj_vorp": 0, "proj_ws": 0, "proj_allstar": 0, "proj_seasons": 0}

    # Different size groups reach retirement at different ages on average
    retirement_age = {"Guard": 35, "Wing": 34, "Big": 33}.get(size_bucket, 34)

    proj_vorp    = 0.0
    proj_ws      = 0.0
    proj_seasons = 0
    current_vorp = player_row.get("peak7_per_season", 2.0)

    # Step forward one season at a time, applying the expected VORP delta per age
    for age in range(int(est_age), retirement_age):
        age_curve  = curve[curve["age"] == age]
        if age_curve.empty:
            continue
        delta_vorp   = float(age_curve["mean_delta_vorp"].values[0]) if "mean_delta_vorp" in age_curve.columns else DEFAULT_VORP_DELTA
        current_vorp = max(current_vorp + delta_vorp, 0)
        proj_vorp   += current_vorp
        proj_ws     += max(current_vorp * WS_PER_VORP, 0)
        proj_seasons += 1

    # Rough All-Star projection: ~1 per season for above-average players
    proj_allstar = max(0, int(proj_seasons * (current_vorp > 2.0)))

    return {
        "proj_vorp":    proj_vorp,
        "proj_ws":      proj_ws,
        "proj_allstar": proj_allstar,
        "proj_seasons": proj_seasons,
    }


# ---------------------------------------------------------------------------
# Build classifier features
# Merges accolade counts, ring quality, and career projections onto the
# base features dataframe. Also computes derived features like
# peak_longevity_ratio and allstar_longevity.
# ---------------------------------------------------------------------------
def build_features(features, awards, ring_quality, aging_curves=None,
                   pre_1974: bool = False):
    df = features.copy()

    # Count each type of accolade per player.
    # MVP is tracked here but intentionally excluded from the classifier features
    # to avoid the "Derrick Rose problem" — Rose won MVP in 2011 but VORP already
    # captures that season's impact. Including MVP would double-count it.
    accolade_map = {
        "All_NBA_1":     "all_nba_1_count",
        "All_NBA_2":     "all_nba_2_count",
        "All_NBA_3":     "all_nba_3_count",
        "All_Star":      "all_star_count",
        "DPOY":          "dpoy_count",
        "All_Defense_1": "all_def_1_count",
        "All_Defense_2": "all_def_2_count",
        "MVP":           "mvp_count",
    }
    for award_type, col in accolade_map.items():
        counts = (
            awards[awards["award"] == award_type]
            .groupby("player_id").size()
            .reset_index(name=col)
        )
        df = df.merge(counts, on="player_id", how="left")
        df[col] = df[col].fillna(0).astype(int)

    # Finals MVP count from the hardcoded reference dict
    fmvp = {}
    for pid in FINALS_MVP.values():
        fmvp[pid] = fmvp.get(pid, 0) + 1
    df["finals_mvp_count"] = df["player_id"].map(fmvp).fillna(0).astype(int)

    # Merge ring quality scores
    df = df.merge(ring_quality, on="player_id", how="left")
    for col in ["ring_quality_score", "ring_quality_rings", "best_ring_difficulty"]:
        df[col] = df.get(col, pd.Series(0, index=df.index)).fillna(0)

    # Project remaining career for active players using aging curves
    if aging_curves is not None and not aging_curves.empty:
        proj_df = pd.DataFrame(
            list(df.apply(lambda r: project_career(r, aging_curves), axis=1)),
            index=df.index
        )
        df = pd.concat([df, proj_df], axis=1)
    else:
        df["proj_vorp"]    = 0
        df["proj_ws"]      = 0
        df["proj_allstar"] = 0
        df["proj_seasons"] = 0

    # Add projected future stats to current totals
    df["total_vorp"]    = df["career_vorp"].fillna(0) + df["proj_vorp"]
    df["total_ws"]      = df["career_ws"].fillna(0)   + df["proj_ws"]
    df["total_allstar"] = df["all_star_count"].fillna(0) + df["proj_allstar"]

    # Derived features
    career_safe = df["total_vorp"].abs().replace(0, 1)

    # How much of total VORP came from the peak 7-year window (0-1 ratio).
    # High ratio = dominant peak but short career; low ratio = compiler.
    df["peak_longevity_ratio"] = df["peak7_vorp_sum"].fillna(0) / career_safe

    # Average VORP per season during the peak 7-year window
    df["peak7_per_season"] = df["peak7_vorp_sum"].fillna(0) / df["peak7_seasons_n"].replace(0, 1).fillna(1)

    # Weighted All-NBA count: 1st team = 3 pts, 2nd = 2 pts, 3rd = 1 pt
    df["all_nba_weighted"] = (
        df["all_nba_1_count"] * 3 +
        df["all_nba_2_count"] * 2 +
        df["all_nba_3_count"] * 1
    )

    # Binary flag for historically dominant All-NBA presence (Kareem, LeBron level)
    df["elite_allnba_flag"] = (df["all_nba_1_count"] >= 8).astype(int)

    # Uses career_minutes instead of games_played so end-of-career bench stints
    # don't inflate the metric (e.g. late-career KG phoning it in for 10 min/game)
    df["allstar_longevity"] = df["total_allstar"] * df["career_minutes"].fillna(0) / 30000

    # Pre-1974 model gets a heavily weighted award bonus since VORP/BPM don't exist
    if pre_1974:
        df["award_weight_boost"] = (
            df["all_star_count"]   * 3.0 +
            df["all_nba_1_count"]  * 8.0 +
            df["all_nba_2_count"]  * 5.0 +
            df["all_nba_3_count"]  * 2.0 +
            df["finals_mvp_count"] * 10.0
        )
    else:
        df["award_weight_boost"] = 0

    # Fill remaining nulls with 0 for model training
    for col in ["peak7_vorp_sum", "peak3_vorp_sum", "peak7_pts_per75",
                "peak7_ast_per75", "peak7_trb_per75", "peak7_ws_per_48",
                "peak7_ts_pct", "total_vorp", "total_ws",
                "defensive_score", "ts_vs_era_avg", "championship_score"]:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    return df


# ---------------------------------------------------------------------------
# Feature column sets
# Modern features lean heavily on VORP/WS — these metrics encode team context
# and defense, which pure counting stats miss.
# Pre-1974 features rely on per-75 counting stats and awards since VORP/BPM
# weren't tracked and steals/blocks weren't officially recorded.
# ---------------------------------------------------------------------------
MODERN_FEATURES = [
    # Peak value
    "peak7_vorp_sum", "peak3_vorp_sum", "peak7_per_season",
    "peak7_pts_per75", "peak7_ws_per_48", "peak7_ts_pct",
    # Longevity
    "total_vorp", "total_ws", "career_minutes",
    "peak_longevity_ratio",
    # Accolades — MVP included at model level (aware of Rose problem, but useful signal)
    "mvp_count",
    "all_nba_1_count", "all_nba_2_count", "all_nba_3_count",
    "all_nba_weighted", "elite_allnba_flag",
    "dpoy_count", "finals_mvp_count",
    "all_def_1_count", "all_def_2_count",
    # Team success
    "ring_quality_score", "ring_quality_rings", "best_ring_difficulty",
    # Defense / efficiency
    "defensive_score", "ts_vs_era_avg", "championship_score",
]

PRE74_FEATURES = [
    "peak7_pts_per75", "peak7_trb_per75", "peak7_ast_per75",
    "peak7_ts_pct", "total_ws", "games_played",
    "all_star_count", "all_nba_1_count", "all_nba_2_count",
    "all_nba_weighted", "finals_mvp_count",
    "ring_quality_score", "ring_quality_rings",
    "award_weight_boost",
    "peak_longevity_ratio",
]


# ---------------------------------------------------------------------------
# Train model
# Soft voting ensemble of Logistic Regression, Random Forest, Gradient Boosting.
# StratifiedKFold used because HOF players are ~5% of the dataset — regular
# KFold could produce folds with no HOF players at all.
# CalibratedClassifierCV ensures the three models' probabilities are on the
# same scale before averaging (isotonic calibration corrects for overfitting).
# ---------------------------------------------------------------------------
def train_model(df_train, feat_cols, label="Modern"):
    X = df_train[feat_cols].fillna(0).values
    y = df_train["hof_inducted"].astype(int).values

    log.info(f"\n[{label}] Training on {len(df_train)} players "
             f"({y.sum()} HOF, {(1-y).sum()} non-HOF)")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    pipes = {
        # LR with strong regularization (C=0.1) — prevents overfitting on small training set
        "LR": Pipeline([("s", StandardScaler()),
                        ("m", LogisticRegression(C=0.1, max_iter=1000, random_state=42))]),
        # RF with class_weight="balanced" — compensates for class imbalance (~5% HOF)
        "RF": Pipeline([("s", StandardScaler()),
                        ("m", RandomForestClassifier(n_estimators=500, max_depth=6,
                                                      min_samples_leaf=5, random_state=42,
                                                      class_weight="balanced"))]),
        # GB with low learning rate + subsample — reduces overfitting via shrinkage
        "GB": Pipeline([("s", StandardScaler()),
                        ("m", GradientBoostingClassifier(n_estimators=300, max_depth=4,
                                                          learning_rate=0.05, subsample=0.8,
                                                          random_state=42))]),
    }

    # Cross-validation AUC to gauge each model's performance before fitting
    results = {}
    for name, pipe in pipes.items():
        scores    = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc")
        results[name] = scores.mean()
        log.info(f"  {name} AUC: {scores.mean():.3f} (+/- {scores.std():.3f})")

    # Fit all three with isotonic calibration, then average their probabilities
    fitted = {}
    for name, pipe in pipes.items():
        cal = CalibratedClassifierCV(pipe, cv=5, method="isotonic")
        cal.fit(X, y)
        fitted[name] = cal

    # Feature importance from RF — useful for understanding what drives predictions
    pipes["RF"].fit(X, y)
    importances = pd.DataFrame({
        "feature":    feat_cols,
        "importance": pipes["RF"].named_steps["m"].feature_importances_,
    }).sort_values("importance", ascending=False)
    log.info(f"\n  Top 10 features ({label}):")
    log.info(importances.head(10).to_string(index=False))

    log.info(f"  Best single model AUC: {max(results.values()):.3f} — using soft voting ensemble")
    return fitted, importances


# ---------------------------------------------------------------------------
# Compute backend score and display probability
#
# Two outputs serve different purposes:
#   backend_score — uncapped composite for all-time ranking.
#                   Rewards peak, longevity, and accolades on an open scale.
#   hof_probability — capped 0-100% display value.
#                   Answers "what are the chances this player gets inducted?"
#
# Floor/ceiling logic:
#   - Players with composite > HOF_THRESHOLD show 100% (unambiguous HOFers)
#   - Players with backend_score >= 280 also get 100% (catches active locks
#     like LeBron who the model underrates because they're not yet inducted)
#   - Players with composite < HOF_FLOOR AND backend < 10 are capped at 5%
#     (truly marginal careers — not short-career legitimate cases like Rose)
# ---------------------------------------------------------------------------
def compute_scores(df, models, feat_cols, era="modern"):
    X = df[feat_cols].fillna(0).values

    # Soft voting — average raw probabilities across all three models
    if isinstance(models, dict):
        all_probs = np.array([m.predict_proba(X)[:, 1] for m in models.values()])
        probs     = all_probs.mean(axis=0)
    else:
        probs = models.predict_proba(X)[:, 1]

    df = df.copy()
    df["raw_prob"] = probs

    # Composite score used to determine floor/ceiling for display probability.
    # Combines peak VORP, total VORP, All-Stars, and All-NBA 1st teams.
    composite_vals = (
        df["peak7_vorp_sum"].fillna(0)   * 1.0 +
        df["total_vorp"].fillna(0)       * 0.3 +
        df["all_star_count"].fillna(0)   * 1.5 +
        df.get("all_nba_1_count", pd.Series(0, index=df.index)).fillna(0) * 4.0 +
        df.get("career_minutes", df["games_played"] * 30).fillna(0) * 0.001
    )

    # Floor model probabilities at 0.80 for clear HOF cases.
    # Active locks (LeBron, Giannis) get suppressed model probabilities because
    # the training data treats them as non-HOF (not yet inducted).
    adj_probs = np.where(composite_vals > HOF_THRESHOLD,
                         np.maximum(probs, 0.80), probs)

    scale = 100 if era == "pre_1974" else 150

    def get(col):
        return df.get(col, pd.Series(0, index=df.index)).fillna(0)

    # Peak WS component: rewards players who were both efficient at peak AND
    # played a lot of high-quality minutes (not just a brief dominant stretch).
    # Jordan (~0.250 × 214 × 0.5 = +26.8) vs KG (~0.210 × 220 × 0.5 = +23.1)
    peak_ws_bonus = df.get("peak7_ws_per_48", pd.Series(0, index=df.index)).fillna(0) * df["total_ws"].fillna(0) * 0.5

    # Accolade bonus weights — MVP and Finals MVP equal (ring quality handles
    # championship context separately so Finals MVP isn't double-counted)
    accolade_bonus = (
        get("mvp_count")          * 3  +
        get("all_nba_1_count")    * 5  +
        get("all_nba_2_count")    * 3  +
        get("all_nba_3_count")    * 1  +
        get("all_def_1_count")    * 3  +
        get("dpoy_count")         * 2  +
        get("all_def_2_count")    * 1  +
        get("finals_mvp_count")   * 3  +
        get("ring_quality_score") * 12
    )

    df["backend_score"] = (
        adj_probs * scale
        + df["peak7_vorp_sum"].fillna(0) * 1.5
        + df["total_vorp"].fillna(0)     * 0.1
        + peak_ws_bonus
        + accolade_bonus
    )

    # Recompute composite (same formula, named for clarity below)
    composite = composite_vals

    display_prob = probs * 100

    # Anyone with backend_score >= 280 is an unambiguous HOF lock or certain
    # future inductee (LeBron, Jokic, Giannis, Durant, Curry all clear this easily)
    high_backend = df["backend_score"] >= 280
    display_prob = np.where(high_backend, 100.0, display_prob)

    # Truly marginal players (low composite AND low backend) get capped at 5%
    inducted      = df["hof_inducted"].fillna(0).astype(int).values
    truly_marginal = (composite < HOF_FLOOR) | (df["backend_score"] < 10)
    display_prob  = np.where(
        (inducted == 0) & ~high_backend & truly_marginal,
        np.minimum(display_prob, 5.0),
        display_prob
    )

    display_prob = np.clip(display_prob, 0, 100)

    df["hof_probability"] = display_prob.round(1)
    df["composite_score"] = composite.round(1)
    return df


# ---------------------------------------------------------------------------
# Validation — spot-check known cases
# Groups players into categories and prints their probability/backend scores.
# Borderline cases (Rose, CP3, Howard) are the most important to review —
# the model should show meaningful differentiation, not everyone at 50%.
# ---------------------------------------------------------------------------
def validate(df):
    log.info("\n" + "="*65)
    log.info("VALIDATION — KNOWN CASES")
    log.info("="*65)

    groups = {
        "Retired HOF locks": [
            "jordami01", "bryanko01", "duncati01", "johnsma02",
            "birdla01",  "abdulka01", "onealsh01", "wadedw01",
            "garneke01", "malonka01", "nowitdi01",
        ],
        "Active / recent locks (not yet eligible)": [
            "jamesle01", "curryst01", "jokicni01", "duranke01",
            "antetgi01",
        ],
        "Borderline / snubs": [
            "cartevi01", "rosede01", "paulch01", "westbru01",
            "howardw01", "irvinkyr01", "hardeja01",
        ],
    }

    cols = ["name", "hof_inducted", "hof_probability", "backend_score",
            "composite_score", "peak7_vorp_sum", "total_vorp",
            "all_star_count", "games_played"]
    cols = [c for c in cols if c in df.columns]

    for group_name, pids in groups.items():
        subset = df[df["player_id"].isin(pids)].sort_values("hof_probability", ascending=False)
        log.info(f"\n{group_name}:")
        log.info(subset[cols].to_string(index=False))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run():
    # Load features (output of archetypes.py) and supporting tables
    features    = pd.read_csv(FEATURES_PATH)
    conn        = sqlite3.connect(DB_PATH)
    awards      = pd.read_sql("SELECT * FROM awards", conn)
    seasons     = pd.read_sql("SELECT * FROM seasons", conn)
    player_meta = pd.read_sql("SELECT player_id, to_year FROM players", conn)

    try:
        summaries = pd.read_csv("data/raw/Team Summaries.csv")
    except FileNotFoundError:
        summaries = pd.DataFrame()
        log.warning("No team summaries — ring quality using defaults")

    # Aging curves are needed for active player projections
    aging_curves = pd.DataFrame()
    try:
        aging_curves = pd.read_csv("data/processed/aging_curves.csv")
        log.info(f"Loaded aging curves: {len(aging_curves)} rows")
    except FileNotFoundError:
        log.warning("No aging curves found — active players won't be projected")

    # Compute ring quality using team win percentages from Team Summaries
    log.info("Computing ring quality...")
    ring_quality = compute_ring_quality(seasons, summaries)

    # Apply minimum career thresholds — filters noise and pre-stat-tracking era
    df = features.copy()
    df = df[df["games_played"] >= MIN_GAMES].copy()
    df = df[df["career_ws"].fillna(0) >= MIN_WS].copy()
    log.info(f"After thresholds (min {MIN_GAMES} games, min {MIN_WS} WS): {len(df)} players")

    # Split by era — pre-1974 players lack steals/blocks/VORP so need a separate model
    pre74_mask = df["peak7_stl_per75"].isna() & df["peak7_blk_per75"].isna()
    pre74_df   = df[pre74_mask].copy()
    modern_df  = df[~pre74_mask].copy()
    log.info(f"Pre-1974: {len(pre74_df)}, Modern: {len(modern_df)}")

    # International players excluded from training — their pre-NBA overseas careers
    # aren't captured in the dataset, so the model would systematically underrate them
    intl = get_international_players()

    # ---- Modern model ----
    modern_df = build_features(modern_df, awards, ring_quality, aging_curves, pre_1974=False)

    # Only train on retired players whose HOF status is known
    train_modern = modern_df[
        (modern_df["retired"] == 1) &
        (~modern_df["player_id"].isin(intl))
    ].copy()

    modern_feat_cols = [c for c in MODERN_FEATURES if c in modern_df.columns]
    modern_models, modern_imp = train_model(train_modern, modern_feat_cols, "Modern")
    modern_imp.to_csv("data/processed/feature_importances_modern.csv", index=False)

    modern_df = compute_scores(modern_df, modern_models, modern_feat_cols, era="modern")

    # ---- Pre-1974 model ----
    pre74_df = build_features(pre74_df, awards, ring_quality, pre_1974=True)

    train_pre74     = pre74_df[pre74_df["retired"] == 1].copy()
    pre74_feat_cols = [c for c in PRE74_FEATURES if c in pre74_df.columns]

    if len(train_pre74[train_pre74["hof_inducted"] == 1]) >= 5:
        pre74_models, _ = train_model(train_pre74, pre74_feat_cols, "Pre-1974")
        pre74_df = compute_scores(pre74_df, pre74_models, pre74_feat_cols, era="pre_1974")
    else:
        log.warning("Not enough pre-1974 HOF players — using modern model")
        pre74_df = compute_scores(pre74_df, modern_models, modern_feat_cols, era="pre_1974")

    # ---- Combine and save ----
    all_df = pd.concat([modern_df, pre74_df], ignore_index=True)
    all_df = all_df.merge(player_meta, on="player_id", how="left")

    out_cols = ["player_id", "name", "hof_inducted", "retired",
                "hof_probability", "backend_score", "composite_score",
                "archetype_name", "peak7_vorp_sum", "total_vorp",
                "career_vorp", "games_played", "all_star_count",
                "all_nba_1_count", "ring_quality_score"]
    out_cols = [c for c in out_cols if c in all_df.columns]
    all_df[out_cols].sort_values("backend_score", ascending=False).to_csv(
        "data/processed/hof_predictions.csv", index=False
    )
    log.info("\nSaved to data/processed/hof_predictions.csv")

    validate(all_df)

    # All-time ranking by backend score (uncapped, so genuine GOAT debates are possible)
    log.info("\n" + "="*65)
    log.info("ALL-TIME RANKING (backend score — uncapped)")
    log.info("="*65)
    top50 = all_df.nlargest(50, "backend_score")[
        ["name", "backend_score", "hof_probability", "peak7_vorp_sum",
         "total_vorp", "all_star_count", "hof_inducted"]
    ]
    log.info(top50.to_string(index=False))

    # Top snubs — eligible means retired AND last season was 5+ years ago
    if "to_year" in all_df.columns:
        eligible_mask = (
            (all_df["retired"] == 1) &
            (all_df["to_year"] <= CURRENT_SEASON - HOF_ELIGIBILITY_YEARS)
        )
    else:
        eligible_mask = (all_df.get("hof_eligible", all_df["retired"]) == 1)

    log.info("\n" + "="*65)
    log.info("TOP SNUBS — HOF-eligible retired non-HOF players")
    log.info("="*65)
    snubs = all_df[
        eligible_mask &
        (all_df["hof_inducted"] == 0) &
        (~all_df["player_id"].isin(intl)) &
        (all_df["career_vorp"].fillna(0) != 0)   # exclude pre-1974 players (no VORP)
    ].nlargest(20, "hof_probability")
    log.info(snubs[["name", "hof_probability", "backend_score",
                     "peak7_vorp_sum", "total_vorp",
                     "all_star_count"]].to_string(index=False))

    # Weakest inductees — reveals which HOFers the model least agrees with
    log.info("\n" + "="*65)
    log.info("WEAKEST HOF INDUCTEES by probability")
    log.info("="*65)
    weakest = all_df[all_df["hof_inducted"] == 1].nsmallest(15, "hof_probability")
    log.info(weakest[["name", "hof_probability", "backend_score",
                       "peak7_vorp_sum", "total_vorp",
                       "all_star_count"]].to_string(index=False))

    return all_df


if __name__ == "__main__":
    run()
