"""
scripts/sensitivity.py

Stress tests.  A model that only works with exactly these choices doesn't
stand up to scrutiny, so each test changes one thing and reports what moves.

1. Ranking ablation        drop one component at a time from the greatness
                           model; out-of-fold Spearman / top-100 overlap.
2. Consensus-noise test    the target list is an approximate consensus.  Add
                           random noise (sd = 8 ranks) to it 20 times, refit,
                           and measure (a) how much our top 100 changes and
                           (b) how well each refit still matches the
                           *original* list.  If the model were memorizing the
                           list, noise would wreck it.
3. HOF ablation            drop one feature at a time from the HOF model;
                           out-of-fold recall / precision / Brier.
4. ABA-factor sensitivity  rebuild values with ABA_FACTOR in {0.7 .. 1.0}.
5. Monte Carlo stability   active-player expected HOF count over 5 seeds.

Results are written to data/processed/sensitivity_*.csv and printed.

Usage
-----
    python scripts/sensitivity.py
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sqlalchemy import create_engine

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
warnings.filterwarnings("ignore")

import classifier as C           # noqa: E402
import features as F             # noqa: E402
import greatness as G            # noqa: E402
import value as V                # noqa: E402
from config import DB_PATH, PROCESSED_DIR   # noqa: E402
from evaluate import ranking_metrics        # noqa: E402

engine = create_engine(f"sqlite:///{DB_PATH}")


def greatness_oof(f, feats, seed=G.SEED):
    pool, oof, w, *_ = G.fit(f, feats, seed)
    m = ranking_metrics(pool.assign(greatness_score=oof), f[["player_id", "name", "career_value"]])
    return m, pool, oof, w


def hof_oof(f, feats):
    tr = C.training_set(f)
    X, y = tr[feats], tr["nba_merit_hof"].values
    cv = StratifiedKFold(5, shuffle=True, random_state=C.SEED)
    p = cross_val_predict(C.make_model(), X, y, cv=cv, method="predict_proba")[:, 1]
    called = p >= 0.5
    return {"recall": called[y == 1].mean(), "precision": y[called].mean(), "brier": ((p - y) ** 2).mean()}


def test_ranking_ablation(f):
    rows = []
    for drop in [None] + G.FEATURES:
        feats = [c for c in G.FEATURES if c != drop]
        m, *_ = greatness_oof(f, feats)
        rows.append({"dropped": drop or "(none)", "spearman_oof": m["spearman_top100"],
                     "overlap_top100": m["overlap_top100"], "overlap_top25": m["overlap_top25"]})
    for add in ["peak3_value", "peak5_value", "finals_mvp", "all_def_score"]:
        m, *_ = greatness_oof(f, G.FEATURES + [add])
        rows.append({"dropped": f"(+{add})", "spearman_oof": m["spearman_top100"],
                     "overlap_top100": m["overlap_top100"], "overlap_top25": m["overlap_top25"]})
    return pd.DataFrame(rows)


def test_consensus_noise(f, n=20, sd=8.0):
    base_pool, _, w0, mu, sdv = G.fit(f)
    base_score = ((f[G.FEATURES] - mu) / sdv).values @ w0
    base_top = set(f.assign(s=base_score).nlargest(100, "s")["player_id"])
    rng = np.random.default_rng(1)
    rows = []
    for i in range(n):
        g = f.copy()
        listed = g["consensus_rank"].notna()
        noisy = g.loc[listed, "consensus_rank"] + rng.normal(0, sd, listed.sum())
        g.loc[listed, "consensus_rank"] = noisy.rank().values
        _, _, w, mu_i, sd_i = G.fit(g)
        score = ((f[G.FEATURES] - mu_i) / sd_i).values @ w
        top = set(f.assign(s=score).nlargest(100, "s")["player_id"])
        orig = ranking_metrics(f.assign(greatness_score=score), f[["player_id", "name", "career_value"]])
        rows.append({"run": i, "top100_unchanged": len(top & base_top) / 100,
                     "spearman_vs_original_list": orig["spearman_top100"],
                     "rank_corr_with_unperturbed_model": spearmanr(score, base_score).statistic})
    return pd.DataFrame(rows)


def test_hof_ablation(f):
    rows = []
    for drop in [None] + C.FEATURES:
        feats = [c for c in C.FEATURES if c != drop]
        r = hof_oof(f, feats)
        rows.append({"dropped": drop or "(none)", **r})
    for add in ["mvp_share", "peak5_value", "all_def_score", "finals_mvp"]:
        rows.append({"dropped": f"(+{add})", **hof_oof(f, C.FEATURES + [add])})
    return pd.DataFrame(rows)


def test_aba_factor(f_base):
    t = F.load_tables(engine)
    rows = []
    for factor in [0.7, 0.8, 0.9, 1.0]:
        V.ABA_FACTOR = factor
        F.ABA_FACTOR = factor
        s = V.build_season_values(t["seasons"])
        f = F.compute_features(t["players"], s, t["team_seasons"], t["awards"], t["finals"])
        f = G.attach_consensus(f)
        m, *_ = greatness_oof(f, G.FEATURES)
        h = hof_oof(f, C.FEATURES)
        rows.append({"aba_factor": factor, "spearman_oof": m["spearman_top100"],
                     "overlap_top100": m["overlap_top100"], "hof_recall": h["recall"],
                     "hof_precision": h["precision"], "hof_brier": h["brier"]})
    V.ABA_FACTOR = F.ABA_FACTOR = 0.80
    return pd.DataFrame(rows)


def test_mc_stability(f):
    t = F.load_tables(engine)
    tr = C.training_set(f)
    model = C.make_model().fit(tr[C.FEATURES], tr["nba_merit_hof"])
    import projection as P
    rows = []
    for seed in range(5):
        P.SEED = seed
        orig = P.ProjectionModel.simulate
        P.ProjectionModel.simulate = lambda self, start, n_sims=P.N_SIMS, seed=seed: orig(self, start, n_sims, seed)
        proj = C.project_actives(model, t, f)
        P.ProjectionModel.simulate = orig
        rows.append({"seed": seed, "active_expected_hofers": proj["hof_prob"].sum(),
                     "p50_count": (proj["hof_prob"] >= 0.5).sum()})
    return pd.DataFrame(rows)


def main():
    f = G.attach_consensus(pd.read_sql("SELECT * FROM features", engine))
    pd.set_option("display.width", 140)
    for name, fn in [("ranking_ablation", test_ranking_ablation),
                     ("consensus_noise", test_consensus_noise),
                     ("hof_ablation", test_hof_ablation),
                     ("aba_factor", test_aba_factor),
                     ("mc_stability", test_mc_stability)]:
        out = fn(f)
        out.to_csv(PROCESSED_DIR / f"sensitivity_{name}.csv", index=False)
        print(f"\n=== {name} ===")
        print(out.round(3).to_string(index=False))
        if name == "consensus_noise":
            print("mean:", out.drop(columns="run").mean().round(3).to_dict())


if __name__ == "__main__":
    main()
