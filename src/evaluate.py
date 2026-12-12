"""
evaluate.py

The yardstick every model change is measured against.  It answers the three
questions the project has to get right:

1. Does the all-time ranking look like expert consensus?
     - Spearman rank correlation between our rank and the consensus rank, over
       the consensus top 100
     - overlap of our top 10 / 25 / 50 / 100 with the consensus top 10 / 25 /
       50 / 100
     - how many of the NBA 75th Anniversary Team land in our top 100
2. Does the Hall of Fame model recognise actual Hall of Famers?
     - recall: share of NBA-merit inductees with P(HOF) >= 0.5, using
       out-of-fold probabilities (each player scored by a model that never saw
       him), so the number is an honest estimate rather than a memory test
     - precision: share of decided players with P >= 0.5 who are inducted
     - Brier score of the out-of-fold probabilities
3. Is the number of active players projected as Hall of Famers reasonable?
     - expected number of future inductees among active players (sum of P)
     - compared with (a) how many eventual inductees were active in past
       seasons whose careers are now decided and (b) Basketball-Reference's
       own active-player HOF probability model.

Usage
-----
    python src/evaluate.py            # evaluates data/processed/hof_predictions.csv
"""

import json
import logging
import unicodedata

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sqlalchemy import create_engine

from config import DB_PATH, PROCESSED_DIR, REF_DIR

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)


ALIASES = {"nate archibald": "tiny archibald"}


def norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    s = s.lower().replace(".", "").replace("'", "").replace("*", "").strip()
    return ALIASES.get(s, s)


def map_names(names: pd.Series, players: pd.DataFrame) -> pd.Series:
    """Map display names to BBRef ids.  Ambiguous names go to the more accomplished player."""
    p = players.assign(key=players["name"].map(norm)).sort_values("career_value", ascending=False)
    lookup = p.drop_duplicates("key").set_index("key")["player_id"]
    ids = names.map(norm).map(lookup)
    missing = names[ids.isna()].tolist()
    if missing:
        log.warning(f"unmatched names: {missing}")
    return ids


# ---------------------------------------------------------------------------
# 1. Ranking
# ---------------------------------------------------------------------------
def ranking_metrics(pred: pd.DataFrame, players: pd.DataFrame, score_col="greatness_score") -> dict:
    cons = pd.read_csv(REF_DIR / "consensus_top100.csv")
    cons["player_id"] = map_names(cons["name"], players)
    ranked = pred.sort_values(score_col, ascending=False).reset_index(drop=True)
    ranked["model_rank"] = np.arange(1, len(ranked) + 1)
    m = cons.merge(ranked[["player_id", "model_rank"]], on="player_id", how="left")
    m["model_rank"] = m["model_rank"].fillna(len(ranked))

    out = {"spearman_top100": spearmanr(m["consensus_rank"], m["model_rank"]).statistic}
    for k in (10, 25, 50, 100):
        ours = set(ranked.head(k)["player_id"])
        theirs = set(cons.head(k)["player_id"])
        out[f"overlap_top{k}"] = len(ours & theirs) / k
    n75 = pd.read_csv(REF_DIR / "nba75_team.csv")
    n75_ids = set(map_names(n75["name"], players).dropna())
    out["nba75_in_top100"] = len(n75_ids & set(ranked.head(100)["player_id"])) / len(n75_ids)
    out["median_abs_rank_error"] = float((m["model_rank"] - m["consensus_rank"]).abs().median())

    m["error"] = m["model_rank"] - m["consensus_rank"]
    out["_biggest_underrated"] = m.nlargest(8, "error")[["name", "consensus_rank", "model_rank"]].values.tolist()
    out["_biggest_overrated"]  = m.nsmallest(8, "error")[["name", "consensus_rank", "model_rank"]].values.tolist()
    outsiders = ranked.head(100)[~ranked.head(100)["player_id"].isin(cons["player_id"])]
    out["_in_our_top100_not_consensus"] = outsiders[["name", "model_rank"]].values.tolist()
    return out


# ---------------------------------------------------------------------------
# 2. Hall of Fame recognition
# ---------------------------------------------------------------------------
def hof_metrics(pred: pd.DataFrame, prob_col="hof_prob_oof") -> dict:
    d = pred[(pred["decided"] == 1) & (pred["hof_inducted"].eq(0) | pred["nba_merit_hof"].eq(1))].copy()
    d = d[d[prob_col].notna()]
    y, p = d["nba_merit_hof"], d[prob_col]
    called = p >= 0.5
    out = {
        "hof_recall":    float(called[y == 1].mean()),
        "hof_precision": float(y[called].mean()) if called.any() else float("nan"),
        "hof_brier":     float(((p - y) ** 2).mean()),
        "n_nba_merit_hof_scored": int(y.sum()),
        "expected_vs_actual_inductees": [round(float(p.sum()), 1), int(y.sum())],
    }
    out["_missed_hofers"] = d[(y == 1) & ~called].nsmallest(15, prob_col)[["name", prob_col]].round(3).values.tolist()
    out["_false_positives"] = d[(y == 0) & called].nlargest(15, prob_col)[["name", prob_col]].round(3).values.tolist()
    return out


# ---------------------------------------------------------------------------
# 3. Active players
# ---------------------------------------------------------------------------
def historical_active_hofers(engine) -> pd.DataFrame:
    """How many eventual NBA-merit inductees were active in each past season?"""
    q = """
        SELECT s.season, COUNT(DISTINCT s.player_id) AS hofers
        FROM seasons s JOIN players p ON s.player_id = p.player_id
        WHERE p.nba_merit_hof = 1 AND s.lg = 'NBA'
        GROUP BY s.season
    """
    h = pd.read_sql(q, engine)
    teams = pd.read_sql("SELECT season, n_teams FROM league_seasons WHERE lg='NBA'", engine)
    h = h.merge(teams, on="season")
    h["per_team"] = h["hofers"] / h["n_teams"]
    return h


def active_metrics(pred: pd.DataFrame, engine, prob_col="hof_prob") -> dict:
    act = pred[pred["active"] == 1]
    hist = historical_active_hofers(engine)
    # Seasons 1985-2000: careers that overlap them are now essentially all decided.
    ref = hist[hist["season"].between(1985, 2000)]
    bbref = pd.read_csv(REF_DIR / "bbref_hof_prob_active.csv")
    out = {
        "active_expected_hofers": round(float(act[prob_col].sum()), 1),
        "active_p50_count":       int((act[prob_col] >= 0.5).sum()),
        "historical_hofers_active_per_season_1985_2000": round(float(ref["hofers"].mean()), 1),
        "historical_per_team_x30": round(float(ref["per_team"].mean() * 30), 1),
        "bbref_active_expected": round(float(bbref["HoF Prob"].sum()), 1),
        "bbref_active_p50_count": int((bbref["HoF Prob"] >= 0.5).sum()),
    }
    out["_top_active"] = act.nlargest(40, prob_col)[["name", prob_col]].round(3).values.tolist()
    return out


def evaluate(pred: pd.DataFrame = None, verbose=True) -> dict:
    engine = create_engine(f"sqlite:///{DB_PATH}")
    if pred is None:
        pred = pd.read_csv(PROCESSED_DIR / "hof_predictions.csv")
    feats = pd.read_sql("SELECT player_id, career_value FROM features", engine)
    players = pd.read_sql("SELECT player_id, name FROM players", engine).merge(feats, on="player_id", how="left").fillna(0)

    res = {}
    if "greatness_score" in pred:
        res.update(ranking_metrics(pred, players))
    if "hof_prob_oof" in pred:
        res.update(hof_metrics(pred))
    if "hof_prob" in pred:
        res.update(active_metrics(pred, engine))

    if verbose:
        headline = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if not k.startswith("_")}
        log.info(json.dumps(headline, indent=2))
        for k, v in res.items():
            if k.startswith("_"):
                log.info(f"\n{k[1:]}:")
                for row in v:
                    log.info(f"   {row}")
    return res


if __name__ == "__main__":
    r = evaluate()
    with open(PROCESSED_DIR / "evaluation.json", "w") as fh:
        json.dump(r, fh, indent=2, default=str)
