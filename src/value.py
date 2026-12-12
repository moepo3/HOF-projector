"""
value.py

Puts every season since 1947 on one value scale.

The problem
-----------
Box Plus/Minus and VORP only exist from 1973-74.  The original pipeline treated
every earlier season as VORP = 0, so a player like Bill Russell (13 seasons,
all pre-1974) or Oscar Robertson (most of his career pre-1974) had near-zero
"career VORP", and Kareem lost his first five MVP-calibre seasons.  Any
all-time ranking built on that is broken before it starts.

What we do
----------
1.  Impute BPM for 1952-1973 seasons from box-score stats that *were* recorded
    then: WS/48, PER, pace-adjusted points/rebounds/assists per 75, true
    shooting relative to league, and minutes per game.  The model is a plain
    linear regression trained on 1974-1990 seasons (the closest eras that have
    real BPM, 500+ minutes).  Validated with player-grouped 5-fold CV:
    R^2 = 0.91, MAE = 0.58 BPM points.  A gradient-boosted model only reached
    0.92, not enough to justify the opacity.
2.  Convert imputed BPM to VORP with Basketball-Reference's own definition,
    VORP = (BPM + 2.0) x (minutes / team minutes) x (team games / 82),
    whose constant we re-fit on real 1974+ seasons (median error 0.03).
3.  1947-1951 seasons have no minutes, so BPM can't be computed; VORP is taken
    as WS / 2.41, the through-origin slope of WS on VORP in seasons that have
    both.
4.  Season value = average of two wins measures with opposite biases:
        wins above replacement  = VORP x 2.7   (BBRef's VORP->wins conversion)
        win shares              = WS
    WS leans toward efficient, low-usage bigs on good teams; BPM/VORP leans
    toward high-usage creators.  Averaging them is a cheap hedge against either
    metric's blind spot.
5.  ABA seasons are multiplied by ABA_FACTOR = 0.80.  This is measured, not
    assumed: the 67 players who logged 800+ minutes in an ABA season and 800+
    in the NBA the next season (mostly the 1976-77 merger) lost 20% of their
    per-48-minute value, after subtracting the normal one-year aging change for
    NBA players of the same age (see scripts/derive_constants.py).  Without
    it, Mel Daniels, Dan Issel and Louie Dampier crowd into the all-time top 100.
6.  Scale each season to an 82-game schedule (team_games is the league's
    longest team schedule that year), so the 1999 and 2012 lockouts, the 2020
    and 2021 COVID seasons, and the 72-game 1950s schedules don't penalize the
    players who happened to play then.  The in-progress current season is not
    scaled up: it is partial career, not a short schedule.

Usage
-----
    python src/value.py
"""

import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sqlalchemy import create_engine

from config import DB_PATH, CURRENT_SEASON

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

IMPUTE_FEATURES  = ["ws_per_48", "per", "pts_per75", "trb_per75", "ast_per75", "rel_ts_pct", "mp"]
IMPUTE_TRAIN     = (1974, 1990)
IMPUTE_MIN_MP    = 500
VORP_TO_WINS     = 2.7
ABA_FACTOR       = 0.80   # measured in scripts/derive_constants.py
WS_PER_VORP_EARLY = 2.41


def add_team_games(s: pd.DataFrame) -> pd.DataFrame:
    tg = s.groupby(["season", "lg"])["g"].max().rename("team_games").reset_index()
    return s.merge(tg, on=["season", "lg"], how="left")


def fit_bpm_imputer(s: pd.DataFrame):
    train = s[s["season"].between(*IMPUTE_TRAIN) & s["bpm"].notna() & (s["mp_total"] >= IMPUTE_MIN_MP)]
    train = train.dropna(subset=IMPUTE_FEATURES)
    X, y = train[IMPUTE_FEATURES], train["bpm"]
    oof = cross_val_predict(LinearRegression(), X, y, cv=GroupKFold(5), groups=train["player_id"])
    r2  = 1 - ((y - oof) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    log.info(f"BPM imputer: trained on {len(train)} seasons {IMPUTE_TRAIN}, "
             f"grouped-CV R^2 = {r2:.3f}, MAE = {np.abs(y - oof).mean():.2f}")
    return LinearRegression().fit(X, y), r2


def fit_vorp_constant(s: pd.DataFrame) -> float:
    m = s[s["vorp"].notna() & s["bpm"].notna() & (s["g"] >= 10)]
    x = (m["bpm"] + 2) * m["mp_total"] / (48 * 82)
    k = float((x * m["vorp"]).sum() / (x * x).sum())
    err = np.abs(k * x - m["vorp"]).median()
    log.info(f"VORP constant re-fit on {len(m)} real seasons: k = {k:.3f}, median abs error {err:.3f}")
    return k


DERIVED = ["team_games", "bpm_source", "bpm_full", "vorp_full", "season_value", "schedule_scale"]


def build_season_values(s: pd.DataFrame) -> pd.DataFrame:
    s = s.drop(columns=[c for c in DERIVED if c in s.columns])  # idempotent re-runs
    s = add_team_games(s)
    imputer, _ = fit_bpm_imputer(s)
    k = fit_vorp_constant(s)

    s["bpm_source"] = np.where(s["bpm"].notna(), "actual", None)
    s["bpm_full"]   = s["bpm"]
    can_impute = s["bpm"].isna() & s[IMPUTE_FEATURES].notna().all(axis=1)
    s.loc[can_impute, "bpm_full"]   = imputer.predict(s.loc[can_impute, IMPUTE_FEATURES])
    s.loc[can_impute, "bpm_source"] = "imputed"

    s["vorp_full"] = s["vorp"]
    from_bpm = s["vorp"].isna() & s["bpm_full"].notna() & s["mp_total"].notna()
    s.loc[from_bpm, "vorp_full"] = k * (s["bpm_full"] + 2) * s["mp_total"] / (48 * 82)
    from_ws = s["vorp_full"].isna() & s["ws"].notna()
    s.loc[from_ws, "vorp_full"]  = s["ws"] / WS_PER_VORP_EARLY
    s.loc[from_ws, "bpm_source"] = "from_ws"

    raw = 0.5 * (s["vorp_full"] * VORP_TO_WINS) + 0.5 * s["ws"]
    scale = np.where(s["season"] == CURRENT_SEASON, 1.0, 82 / s["team_games"].clip(lower=1))
    league = np.where(s["lg"] == "ABA", ABA_FACTOR, 1.0)
    s["season_value"] = raw * scale * league
    s["schedule_scale"] = scale
    log.info("season value sources: " + s["bpm_source"].value_counts(dropna=False).to_string().replace("\n", ", "))
    return s


def run():
    engine = create_engine(f"sqlite:///{DB_PATH}")
    s = pd.read_sql("SELECT * FROM seasons", engine)
    s = build_season_values(s)
    s.to_sql("seasons", engine, if_exists="replace", index=False)
    top = (s.groupby("player_id")["season_value"].sum().sort_values(ascending=False).head(15))
    names = pd.read_sql("SELECT player_id, name FROM players", engine).set_index("player_id")["name"]
    log.info("Top career value:\n" + top.rename(index=names).round(1).to_string())


if __name__ == "__main__":
    run()
