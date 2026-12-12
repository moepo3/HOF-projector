"""
classifier.py

Hall of Fame probability model.

Model
-----
Logistic regression on five standardized career features:

    career_value, all_star, all_league_score, ring_equity, league_teams

MVP voting share was in the first version and was removed after the ablation
test in scripts/sensitivity.py: dropping it improved out-of-fold recall
(0.894 -> 0.908), precision (0.920 -> 0.921) and Brier (0.009 -> 0.008).
MVP-level careers are Hall of Fame locks on every other feature, so the
feature only added noise among borderline players.  (It stays in the
all-time ranking, where removing it costs the most of any component.)

Logistic regression was chosen over the original LR + random forest +
gradient boosting soft-voting ensemble because, measured out-of-fold on the
same players, it is as accurate (gradient boosting: recall 0.89 / precision
0.91 / Brier 0.011; LR: 0.91 / 0.92 / 0.008) and it is calibrated by
construction: its probabilities sum to the actual number of inductees, so
"35%" means something.  It is also explainable: every prediction is a weighted
sum of five numbers whose weights are printed below.  The original ensemble
then layered hand-set floors and ceilings on top ("composite > 100 shows at
least 80%", "backend >= 280 shows 100%", "marginal careers capped at 5%"),
which overrode the model wherever it disagreed with the author.  Those are gone.

Training set
------------
Players whose case is decided: retired at least 7 seasons (config.py) or
already inducted, with 100+ games.  Positive label = NBA-merit Hall of Famer.
Inductees whose induction rests on non-NBA careers (ingest.NON_NBA_MERIT_HOF)
are left out of training and scoring, as agreed: no box score can see why
they are in.  Recently retired players (not yet decided) are scored, not
trained on, so a "not yet inducted" is never treated as a "no".

The original pipeline trained on every retired player, so Dwyane Wade or
Dirk Nowitzki in their first years of retirement were labelled non-Hall of
Famers.  It also reported in-sample probabilities for the players it trained
on, which is a memory test.  Here every decided player's reported
probability (hof_prob_oof) comes from a model that did not see him.

Active players
--------------
Scored by averaging the model's probability over 1,000 simulated completions
of their careers (projection.py).

Usage
-----
    python src/classifier.py
"""

import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy import create_engine

from config import DB_PATH, PROCESSED_DIR, LAST_COMPLETE_SEASON
from features import compute_features, load_tables, ring_equity_by_season
from projection import ProjectionModel, starting_states

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

FEATURES  = ["career_value", "all_star", "all_league_score", "ring_equity", "league_teams"]
MIN_GAMES = 100
C_REG     = 1.0
SEED      = 0


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_REG, max_iter=5000))


def training_set(f: pd.DataFrame) -> pd.DataFrame:
    keep = (f["decided"] == 1) & (f["games"] >= MIN_GAMES) & (f["active"] == 0)
    keep &= ~((f["hof_inducted"] == 1) & (f["nba_merit_hof"] == 0))
    return f[keep]


def project_actives(model, t: dict, f_now: pd.DataFrame) -> pd.DataFrame:
    """P(HOF) for active players, averaged over simulated career completions."""
    active_ids = f_now.loc[f_now["active"] == 1, "player_id"].tolist()
    base = compute_features(t["players"], t["seasons"], t["team_seasons"], t["awards"], t["finals"],
                            through_season=LAST_COMPLETE_SEASON).set_index("player_id")
    rings = ring_equity_by_season(t["team_seasons"], t["seasons"], t["finals"])
    pm = ProjectionModel(t["seasons"], t["awards"], rings)
    start = starting_states(t["seasons"], active_ids)
    sims = pm.simulate(start)

    P, S = sims["career_value"].shape
    rows = []
    for i, pid in enumerate(start["player_id"]):
        b = base.loc[pid] if pid in base.index else None
        def basev(c):
            return float(b[c]) if b is not None and pd.notna(b[c]) else 0.0
        base_seasons = basev("seasons")
        X = pd.DataFrame({
            "career_value":     basev("career_value") + sims["career_value"][i],
            "all_star":         basev("all_star") + sims["all_star"][i],
            "all_league_score": basev("all_league_score") + sims["all_league_score"][i],
            "mvp_share":        basev("mvp_share") + sims["mvp_share"][i],
            "ring_equity":      basev("ring_equity") + sims["ring_equity"][i],
            # future seasons are played in a 30-team league
            "league_teams":     (basev("league_teams") * base_seasons + 30 * sims["seasons"][i])
                                / np.maximum(base_seasons + sims["seasons"][i], 1),
        })
        p = model.predict_proba(X[FEATURES])[:, 1]
        rows.append({
            "player_id": pid,
            "hof_prob": float(p.mean()),
            "proj_career_value_p10": float(np.percentile(X["career_value"], 10)),
            "proj_career_value_p50": float(np.percentile(X["career_value"], 50)),
            "proj_career_value_p90": float(np.percentile(X["career_value"], 90)),
            "proj_all_star": float(X["all_star"].mean()),
            "proj_all_league_score": float(X["all_league_score"].mean()),
            "proj_mvp_share": float(X["mvp_share"].mean()),
            "proj_seasons_left": float(sims["seasons"][i].mean()),
            "seeded_from_partial_season": bool(start["seed_from_partial"].iloc[i]),
        })
    return pd.DataFrame(rows)


def run() -> pd.DataFrame:
    engine = create_engine(f"sqlite:///{DB_PATH}")
    t = load_tables(engine)
    f = pd.read_sql("SELECT * FROM features", engine)

    train = training_set(f)
    X, y = train[FEATURES], train["nba_merit_hof"].values
    log.info(f"training on {len(train)} decided players ({y.sum()} NBA-merit Hall of Famers)")

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(make_model(), X, y, cv=cv, method="predict_proba")[:, 1]
    called = oof >= 0.5
    log.info(f"out-of-fold: recall {called[y == 1].mean():.3f}, precision {y[called].mean():.3f}, "
             f"Brier {((oof - y) ** 2).mean():.4f}, expected inductees {oof.sum():.1f} vs actual {y.sum()}")

    model = make_model().fit(X, y)
    coefs = model.named_steps["logisticregression"].coef_[0]
    scaler = model.named_steps["standardscaler"]
    pd.DataFrame({"feature": FEATURES, "coef_per_sd": coefs, "mean": scaler.mean_, "sd": scaler.scale_}) \
      .to_csv(PROCESSED_DIR / "hof_model_coefficients.csv", index=False)
    log.info("HOF model coefficients (log-odds per standard deviation):\n" +
             "\n".join(f"   {c:<18}{v:6.2f}" for c, v in zip(FEATURES, coefs)) +
             f"\n   {'intercept':<18}{model.named_steps['logisticregression'].intercept_[0]:6.2f}")

    # Scores: decided players get their out-of-fold probability; everyone
    # retired is also scored by the final model on his actual career.
    f["hof_prob_oof"] = np.nan
    f.loc[train.index, "hof_prob_oof"] = oof
    f["hof_prob"] = model.predict_proba(f[FEATURES])[:, 1]
    f["hof_prob_basis"] = np.where(f["active"] == 1, "projected", "actual career")

    log.info("projecting active careers ...")
    proj = project_actives(model, t, f)
    f = f.merge(proj, on="player_id", how="left", suffixes=("", "_proj"))
    has_proj = f["hof_prob_proj"].notna()
    f.loc[has_proj, "hof_prob"] = f.loc[has_proj, "hof_prob_proj"]
    f = f.drop(columns=["hof_prob_proj"])

    g = pd.read_sql("SELECT player_id, greatness_score, alltime_rank FROM greatness", engine)
    f = f.merge(g, on="player_id", how="left")

    cols = ["player_id", "name", "alltime_rank", "greatness_score", "hof_prob", "hof_prob_oof", "hof_prob_basis",
            "hof_inducted", "nba_merit_hof", "non_nba_merit_reason", "active", "decided",
            "first_season", "last_season", "games", "career_value", "peak5_value", "all_star",
            "all_league_1", "all_league_2", "all_league_3", "all_league_score", "mvp", "mvp_share",
            "finals_mvp", "rings", "ring_equity", "league_teams",
            "proj_career_value_p10", "proj_career_value_p50", "proj_career_value_p90",
            "proj_all_star", "proj_all_league_score", "proj_mvp_share", "proj_seasons_left",
            "seeded_from_partial_season"]
    out = f[cols].sort_values("alltime_rank")
    out.to_csv(PROCESSED_DIR / "hof_predictions.csv", index=False)
    log.info(f"saved {PROCESSED_DIR / 'hof_predictions.csv'}")
    return out


if __name__ == "__main__":
    run()
