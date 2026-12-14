"""
classifier.py

Hall of Fame probability model.

Model
-----
Logistic regression on eight standardized career features:

    career_value, all_star, all_league_score, all_def_score, rings,
    ring_equity, finals_mvp, mvp_any

rings          Title count.  Added in round 3.  ring_equity (his share of
               team value per title) is right for the ranking, where the
               lists credit the best player on a champion, but Hall voters
               also credit being a core piece of a dynasty: of the modern
               retirees with 5+ All-Star games and 2+ titles, every one is
               in.  ring_equity alone gave Klay Thompson 0.36 for four
               titles.  Adding the plain count was the best variant (measured
               with the era term still in) on both scoring rules over ten repeated CV splits (log loss 0.0294 ->
               0.0285, Brier 0.0076 -> 0.0073); Klay 45% -> 57%, while bench
               ring collectors stay out (Robert Horry, 7 titles, 45% OOF;
               Horace Grant 75% OOF is the cost).  Tried and rejected for the
               same purpose: titles as a top-3 player by playoff minutes,
               all-time leaderboard position at retirement, and a 5+
               All-Star threshold (see scripts/sensitivity.py).

all_def_score  All-Defensive teams (1st 1, 2nd 0.5; selections began 1969).
               Added in round 2: best out-of-fold Brier of any variant
               (0.0076 -> 0.0073), precision 0.935 -> 0.949, and it is the
               one thing that sees Dennis Rodman (0.61 -> 0.91), while
               lowering Robert Horry (0.56 -> 0.37) and Shawn Marion.
finals_mvp     Finals MVPs (official from 1969; 0.6 credit for a retroactive
               one before that, see ingest.retro_finals_mvp).
mvp_any        1 if he ever won MVP.  All 33 MVP winners whose careers are
               decided (NBA and ABA) are in the Hall.  A count or vote-share
               version doesn't capture "one MVP is a ticket in"; the flag
               does, and it ties the version without it on out-of-fold
               metrics (Brier 0.0076 vs 0.0077) while fixing Bill Walton
               (0.62 -> 0.97).  Derrick Rose comes out at ~51%: the MVP
               record against the thinnest other numbers of any MVP.  (He
               was ~16% while the era term was in, which marked down every
               modern player.)

No era term (removed in round 4).  Rounds 2-3 had a negative weight on
mid-career year, read as "Hall voters were more generous to early eras".
That reading confused generosity with time.  Inductees from the 1950s-90s
often got in 20-40 years after retiring (median wait 13 years for 1970s
retirees, a third of 1970s-80s inductees after 30+ years); 2010s retirees
have had at most 16 years.  On a fixed clock the effect disappears: refit
on "inducted within K years of retiring" (only players retired K+ years
ago), the era weight is +0.37 at 10 years, +0.29 at 15, +0.11 at 20 and
-0.11 at 25.  Given the same time, early players were not inducted more
often; modern borderline players are actually inducted faster.  Dropping
the term costs out-of-fold Brier against today's labels (0.0069 -> 0.0079),
but those labels are the problem: a recent retiree who is not in yet is
scored as a "no".  The backtest, which is the independent check, goes from
7-10% short to nearly exact (1995: 23.2 -> 25.0 vs 25 inducted; 2000: 28.0
-> 30.8 vs 31; 2005: 26.1 -> 29.9 vs 28).  era_cap / add_era are kept for
that comparison (scripts/sensitivity.py, test_era_fixed_horizon).

MVP vote share was removed after an ablation (it made the model worse once
the other accolades were in).  Playoff statistics were
tested and left out.  po_ws_excess adds nothing.  Total playoff win shares
(po_ws) improves the fit (10-split log loss 0.0309 -> 0.0296) but with a
negative weight: with titles and accolades fixed, more playoff production
lowers the odds, i.e. it docks role players on many deep runs (Robert
Horry 59% -> 38%).  A proxy with no defensible reading, so it stays out.  See scripts/sensitivity.py.

Logistic regression was chosen over the original LR + random forest +
gradient boosting soft-voting ensemble because, measured out-of-fold on the
same players, it is as accurate (gradient boosting: recall 0.89 / precision
0.91 / Brier 0.011; LR: 0.91 / 0.92 / 0.008) and it is calibrated by
construction: its probabilities sum to the actual number of inductees, so
"35%" means something.  It is also explainable: every prediction is a weighted
sum of eight numbers whose weights are printed below.  The original ensemble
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

from config import DB_PATH, PROCESSED_DIR, LAST_COMPLETE_SEASON, CURRENT_SEASON
from features import compute_features, load_tables, ring_equity_by_season
from projection import ProjectionModel, starting_states

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

FEATURES  = ["career_value", "all_star", "all_league_score", "all_def_score", "rings", "ring_equity",
             "finals_mvp", "mvp_any"]
MIN_GAMES = 100
C_REG     = 1.0
SEED      = 0


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_REG, max_iter=5000))


def training_set(f: pd.DataFrame) -> pd.DataFrame:
    keep = (f["decided"] == 1) & (f["games"] >= MIN_GAMES) & (f["active"] == 0)
    keep &= ~((f["hof_inducted"] == 1) & (f["nba_merit_hof"] == 0))
    return f[keep]


def era_cap(f: pd.DataFrame) -> float:
    """Latest mid-career year among inducted training players: the era
    variable is held there so the trend is never extrapolated."""
    tr = training_set(f)
    return float(tr.loc[tr["nba_merit_hof"] == 1, "mid_career_year"].max())


def add_era(f: pd.DataFrame, cap: float) -> pd.DataFrame:
    return f.assign(era=f["mid_career_year"].clip(upper=cap))


def simulated_features(b, sims: dict, i: int, first_season: float, sim_start: int, cap: float) -> pd.DataFrame:
    """Career features for every simulated completion of player i's career.
    b: his actual features so far (Series) or None for a rookie."""
    def base(c):
        return float(b[c]) if b is not None and pd.notna(b.get(c)) else 0.0
    seasons_left = sims["seasons"][i]
    last = np.where(seasons_left > 0, sim_start - 1 + seasons_left, base("last_season") or sim_start)
    X = pd.DataFrame({c: base(c) + sims[c][i] for c in
                      ("career_value", "all_star", "all_league_score", "all_def_score", "mvp_share", "mvp",
                       "rings", "ring_equity", "finals_mvp")})
    X["mvp_any"] = (X["mvp"] > 0).astype(float)
    X["mid_career_year"] = (first_season + last) / 2
    return add_era(X, cap)


def hof_score_points(model, X: pd.DataFrame) -> pd.DataFrame:
    """The model's log-odds rescaled to a readable Hall of Fame score.

    0 is an empty career (every feature at zero) and 100 is a coin flip
    (P = 50%).  Because the model is linear in log-odds, the score is a sum
    of points per category: pts_k = 100 * (coef_k / sd_k) * x_k / unit,
    where unit = -(log-odds of an empty career).  So every All-Star game,
    title or Finals MVP is worth a fixed number of points for everyone, and
    the points add up to the score.  Negative career value earns 0 points
    rather than negative, so no score goes below 0 (it only matters for
    players far from the Hall).  For a finished career the score maps
    one-to-one to the probability: P = 1 / (1 + exp(-unit * (score/100 - 1))).
    """
    lr, sc = model.named_steps["logisticregression"], model.named_steps["standardscaler"]
    w = lr.coef_[0] / sc.scale_
    unit = -(lr.intercept_[0] - (w * sc.mean_).sum())
    x = X[FEATURES].clip(lower=0).values
    pts = pd.DataFrame(100 * x * w / unit, columns=[f"pts_{c}" for c in FEATURES], index=X.index)
    pts["hof_score"] = pts.sum(axis=1)
    return pts


def project_actives(model, t: dict, f_now: pd.DataFrame, cap: float) -> pd.DataFrame:
    """P(HOF) for active players, averaged over simulated career completions."""
    active_ids = f_now.loc[f_now["active"] == 1, "player_id"].tolist()
    base = compute_features(t["players"], t["seasons"], t["team_seasons"], t["awards"], t["finals"], t["playoff_seasons"],
                            through_season=LAST_COMPLETE_SEASON).set_index("player_id")
    rings = ring_equity_by_season(t["team_seasons"], t["seasons"], t["finals"])
    pm = ProjectionModel(t["seasons"], t["awards"], rings)
    start = starting_states(t["seasons"], active_ids)
    sims = pm.simulate(start)

    first = f_now.set_index("player_id")["first_season"]
    rows = []
    for i, pid in enumerate(start["player_id"]):
        b = base.loc[pid] if pid in base.index else None
        X = simulated_features(b, sims, i, float(first.get(pid, CURRENT_SEASON)), CURRENT_SEASON, cap)
        p = model.predict_proba(X[FEATURES])[:, 1]
        rows.append({
            "player_id": pid,
            "hof_prob": float(p.mean()),
            # expected final score; for an active player 100 is not exactly
            # 50%, because his probability also reflects how uncertain the
            # rest of his career is
            "proj_hof_score": float(hof_score_points(model, X)["hof_score"].mean()),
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
    cap = era_cap(f)
    f = add_era(f, cap)
    log.info(f"era variable capped at mid-career year {cap}")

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
    f = f.join(hof_score_points(model, f))

    log.info("projecting active careers ...")
    proj = project_actives(model, t, f, cap)
    f = f.merge(proj, on="player_id", how="left", suffixes=("", "_proj"))
    has_proj = f["hof_prob_proj"].notna()
    f.loc[has_proj, "hof_prob"] = f.loc[has_proj, "hof_prob_proj"]
    f = f.drop(columns=["hof_prob_proj"])

    g = pd.read_sql("SELECT player_id, greatness_score, alltime_rank FROM greatness", engine)
    f = f.merge(g, on="player_id", how="left")

    cols = ["player_id", "name", "alltime_rank", "greatness_score", "hof_score", "proj_hof_score",
            "hof_prob", "hof_prob_oof", "hof_prob_basis",
            "hof_inducted", "nba_merit_hof", "non_nba_merit_reason", "active", "decided",
            "first_season", "last_season", "games", "career_value", "peak5_value", "all_star",
            "all_league_1", "all_league_2", "all_league_3", "all_league_score", "mvp", "mvp_share",
            "finals_mvp", "rings", "ring_equity", "era", "po_games", "po_ws", "po_ws_excess",
            "proj_career_value_p10", "proj_career_value_p50", "proj_career_value_p90",
            "proj_all_star", "proj_all_league_score", "proj_mvp_share", "proj_seasons_left",
            "seeded_from_partial_season"] + [f"pts_{c}" for c in FEATURES]
    out = f[cols].sort_values("alltime_rank")
    out.to_csv(PROCESSED_DIR / "hof_predictions.csv", index=False)
    log.info(f"saved {PROCESSED_DIR / 'hof_predictions.csv'}")
    return out


if __name__ == "__main__":
    run()
