"""
greatness.py

All-time ranking score.  Answers "how great was this player's career?" (career
to date for active players; projections are not used here, because a list of
the greatest players ever is a list of what has happened).

Model
-----
greatness_score = w . z(features), a weighted sum of eight standardized
components:

    career_value      total production (value.py), the longevity term
    all_star          how often he was one of the league's ~24 best
    all_league_score  how often he was one of the best ~15 (1st team = 1,
                      2nd = 0.5, 3rd = 0.25)
    mvp_share         how often, and how strongly, he was in the MVP race
    ring_equity       how much of his teams' production he supplied in the
                      seasons they won the title
    finals_mvp        how often he was the best player on the biggest stage
    po_ws_excess      how much better (or worse) he played in the playoffs
                      than in the regular season, in wins (features.py)
    po_ws             total playoff win shares (ABA x0.8): how much he did
                      in the postseason, over how many deep runs

Finals MVP and playoff performance were added after the first version
showed long-career "compilers" (Karl Malone 11th vs a consensus 24th) and
short-peak champions (Bill Walton) were misplaced: the original inputs were
all regular-season.  Adding them raised out-of-fold Spearman from 0.909 to
0.928 and moved Walton 172nd -> ~125th and Malone 11th -> ~14th.

Tested and rejected (scripts/sensitivity.py, docs/CHANGELOG.md):
  * an "expected titles" penalty (team strength x his share of the team) for
    stars who didn't win: its weight went to zero once playoff performance
    was in.  What lists punish is playing worse in the playoffs, not losing.
  * era-weighting All-Star / All-NBA selections by league size: lowered the
    fit (0.928 -> 0.920) and pushed modern compilers up.
  * rebounding dominance (Rodman): lifted Andre Drummond into the top 160
    and Dwight Howard to 35th, and lowered the fit.
  * diminishing returns on career value (sqrt, log): lowered the fit.

Peak-production measures (best 3/5 seasons) were tested and dropped: once
All-League and MVP voting are in, peak production adds nothing out of sample
and its fitted weight went to zero or negative.  Accolades are, in effect, the
peak measure contemporaries voted on.

Round 5: the target became a real average of published lists
(scripts/build_consensus.py) and the SportsEdTV "Peak Supremacy" model's
categories were tested as features against it (peak dominance, dominance
relative to contemporaries, longevity, analytics profile, opportunity-
adjusted titles).  Only its postseason-dominance piece helped: total
playoff win shares, better on 12 of 12 fold splits (Spearman 0.848 ->
0.859), with top-25 and top-100 overlap unchanged.  Its weight comes
largely out of career_value's, so playoff production now carries part of
what regular-season longevity used to.  Career BPM (its analytics piece)
added a further 0.009 of Spearman but cost 3 places of top-25 overlap, and
the model is trained to get the top right, so it was left out.  Peak
production, top-1/3/5/10-in-league seasons and seasons at a good level all
got negative weights once MVP voting and All-NBA were in: voting already is
the peak measure.

How the weights are chosen
--------------------------
The weights are learned from expert opinion instead of being hand-set: a
pairwise logistic regression ("RankNet" with a linear scorer) on the
consensus top-100 list.  Every pair (A, B) where the consensus ranks A above
B becomes a training example "z(A) - z(B) -> A wins".  Pairs are weighted
the way NDCG / LambdaRank weights them, by 1/log2(1 + rank A) - 1/log2(1 +
rank B): getting #1 vs #5 right matters more than #81 vs #85, which is how
people read these lists.  (Unweighted: Spearman 0.926; weighted: 0.928.)  Players outside the
list form one tied group below it, so the model also learns who should not
be in the top 100.  The candidate pool is every player with 40+ career value
or a consensus rank (roughly 480 players).

Learning from the list we are graded on invites overfitting, so the reported
metrics are out-of-fold: players are split into 5 folds, and each fold is
ranked by weights learned without it.  The final weights (fit on everyone)
are reported in data/processed/greatness_weights.csv.  With only eight
weights for ~480 players and ~30,000 pairs, there is little room to overfit;
out-of-fold and in-sample Spearman differ by about 0.01.

Usage
-----
    python src/greatness.py
"""

import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sqlalchemy import create_engine

from config import DB_PATH, PROCESSED_DIR, REF_DIR
from evaluate import map_names, ranking_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

FEATURES  = ["career_value", "all_star", "all_league_score", "mvp_share", "ring_equity",
             "finals_mvp", "po_ws_excess", "po_ws"]
POOL_MIN_VALUE = 40      # ~ the 85th percentile of 400+ game careers
UNLISTED_RANK  = 150     # tied group below the consensus list
N_FOLDS        = 5
SEED           = 0


def pair_weight(rank_a: np.ndarray, rank_b: np.ndarray) -> np.ndarray:
    """NDCG-style importance of ordering a pair correctly."""
    gain = lambda r: 1 / np.log2(1 + r)
    return gain(rank_a) - gain(rank_b)


def make_pairs(Z: np.ndarray, rank: np.ndarray, idx: np.ndarray, rng):
    a, b = np.meshgrid(idx, idx, indexing="ij")
    a, b = a.ravel(), b.ravel()
    keep = (rank[a] < rank[b]) & ~((rank[a] == UNLISTED_RANK) & (rank[b] == UNLISTED_RANK))
    a, b = a[keep], b[keep]
    D = Z[a] - Z[b]
    y = np.ones(len(a))
    w = pair_weight(rank[a], rank[b])
    w = w / w.mean()
    flip = rng.rand(len(a)) < 0.5        # balance classes; no intercept needed
    D[flip] *= -1
    y[flip] = 0
    return D, y, w


def fit_weights(D, y, w=None) -> np.ndarray:
    m = LogisticRegression(fit_intercept=False, max_iter=5000)
    return m.fit(D, y, sample_weight=w).coef_[0]


def attach_consensus(f: pd.DataFrame) -> pd.DataFrame:
    cons = pd.read_csv(REF_DIR / "consensus_top100.csv")
    cons["player_id"] = map_names(cons["name"], f)
    return f.assign(consensus_rank=f["player_id"].map(cons.set_index("player_id")["consensus_rank"]))


def fit(f: pd.DataFrame, features=FEATURES, seed=SEED):
    """
    Fit on the candidate pool.  Returns (pool, out-of-fold scores, final
    weights, feature means, feature sds).  f must carry consensus_rank.
    """
    pool = f[(f["career_value"] >= POOL_MIN_VALUE) | f["consensus_rank"].notna()].reset_index(drop=True)
    mu, sd = pool[features].mean(), pool[features].std()
    Z = ((pool[features] - mu) / sd).values
    rank = pool["consensus_rank"].fillna(UNLISTED_RANK).values

    rng  = np.random.RandomState(seed)
    fold = rng.randint(0, N_FOLDS, len(pool))
    oof  = np.zeros(len(pool))
    for k in range(N_FOLDS):
        D, y, w = make_pairs(Z, rank, np.where(fold != k)[0], rng)
        oof[fold == k] = Z[fold == k] @ fit_weights(D, y, w)

    D, y, w = make_pairs(Z, rank, np.arange(len(pool)), rng)
    return pool, oof, fit_weights(D, y, w), mu, sd


def run() -> pd.DataFrame:
    engine = create_engine(f"sqlite:///{DB_PATH}")
    f = attach_consensus(pd.read_sql("SELECT * FROM features", engine))
    pool, oof, w, mu, sd = fit(f)
    pd.DataFrame({"feature": FEATURES, "weight_per_sd": w, "pool_mean": mu.values, "pool_sd": sd.values}) \
      .to_csv(PROCESSED_DIR / "greatness_weights.csv", index=False)
    log.info("greatness weights (per standard deviation):\n" +
             "\n".join(f"   {c:<18}{v:6.2f}" for c, v in zip(FEATURES, w)))

    # Score every player (not just the pool) with the final weights.
    Z_all = ((f[FEATURES] - mu) / sd).values
    f["greatness_score"] = Z_all @ w
    f["greatness_score_oof"] = np.nan
    f.loc[f["player_id"].isin(pool["player_id"]), "greatness_score_oof"] = \
        pd.Series(oof, index=pool["player_id"]).reindex(f.loc[f["player_id"].isin(pool["player_id"]), "player_id"]).values
    f["alltime_rank"] = f["greatness_score"].rank(ascending=False, method="first").astype(int)

    players = f[["player_id", "name", "career_value"]]
    oof_metrics = ranking_metrics(pool.assign(greatness_score=oof), players)
    ins_metrics = ranking_metrics(f, players)
    log.info(f"Out-of-fold: Spearman {oof_metrics['spearman_top100']:.3f}, top-100 overlap "
             f"{oof_metrics['overlap_top100']:.2f}  |  in-sample: Spearman {ins_metrics['spearman_top100']:.3f}, "
             f"overlap {ins_metrics['overlap_top100']:.2f}")

    out = f[["player_id", "name", "alltime_rank", "greatness_score", "greatness_score_oof", "consensus_rank"]]
    out.sort_values("alltime_rank").to_csv(PROCESSED_DIR / "alltime_ranking.csv", index=False)
    f[["player_id", "greatness_score", "greatness_score_oof", "alltime_rank"]].to_sql(
        "greatness", engine, if_exists="replace", index=False)
    return f


if __name__ == "__main__":
    run()
