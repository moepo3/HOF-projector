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
3. Rejected ideas          features tried for the ranking and not adopted
                           (expected-title penalty, rebounding dominance,
                           era-weighted All-Stars, sqrt career value, and
                           round 5's SportsEdTV-style peak, dominance-vs-
                           contemporaries, longevity and BPM measures), with
                           the fit and where key players land under each.
4. HOF ablation            drop one feature at a time from the HOF model;
                           out-of-fold recall / precision / Brier.  Also the
                           candidate features that were tried and rejected,
                           including round 3's dynasty-role-player ideas
                           (core rings, all-time leaderboard, 5+ All-Stars).
5. Era, fixed horizon     the era term refit on "inducted within K years"
                           labels, so every era gets the same clock.
6. ABA-factor sensitivity  rebuild values with ABA_FACTOR in {0.7 .. 1.0}.
7. Monte Carlo stability   active-player expected HOF count over 5 seeds.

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
from config import DB_PATH, PROCESSED_DIR, RAW_DIR, LAST_COMPLETE_SEASON   # noqa: E402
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
    # Klay is still active, so he is not in the training set: report his
    # career-to-date probability under each variant for reference
    klay = C.make_model().fit(X, y).predict_proba(f.loc[f["player_id"] == "thompkl01", feats])[:, 1]
    return {"recall": called[y == 1].mean(), "precision": y[called].mean(), "brier": ((p - y) ** 2).mean(),
            "klay_to_date": klay[0] if len(klay) else np.nan}


def test_ranking_ablation(f):
    rows = []
    for drop in [None] + G.FEATURES:
        feats = [c for c in G.FEATURES if c != drop]
        m, *_ = greatness_oof(f, feats)
        rows.append({"dropped": drop or "(none)", "spearman_oof": m["spearman_top100"],
                     "overlap_top100": m["overlap_top100"], "overlap_top25": m["overlap_top25"]})
    for add in ["peak3_value", "peak5_value", "all_def_score", "dpoy_share", "po_ws"]:
        m, *_ = greatness_oof(f, G.FEATURES + [add])
        rows.append({"dropped": f"(+{add})", "spearman_oof": m["spearman_top100"],
                     "overlap_top100": m["overlap_top100"], "overlap_top25": m["overlap_top25"]})
    return pd.DataFrame(rows)


def test_consensus_noise(f, n=20, sd=8.0):
    base_pool, _, w0, mu, sdv = G.fit(f)
    base_score = ((f[G.FEATURES] - mu) / sdv).values @ w0
    base_top = set(f.assign(s=base_score).nlargest(100, "s")["player_id"])
    # rank agreement is measured on the ranked pool (~480 players with 40+
    # career value or a consensus rank), not the ~5,000 fringe players whose
    # order is noise either way
    inpool = f["player_id"].isin(base_pool["player_id"]).values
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
                     "rank_corr_with_unperturbed_model": spearmanr(score[inpool], base_score[inpool]).statistic,
                     "career_value_weight": w[0], "po_ws_weight": w[-1]})
    return pd.DataFrame(rows)


def test_hof_ablation(f):
    rows = []
    for drop in [None] + C.FEATURES:
        feats = [c for c in C.FEATURES if c != drop]
        r = hof_oof(f, feats)
        rows.append({"dropped": drop or "(none)", **r})
    for add in ["mvp_share", "peak5_value", "dpoy_share", "po_ws", "po_ws_excess"]:
        rows.append({"dropped": f"(+{add})", **hof_oof(f, C.FEATURES + [add])})
    # the original era proxy: league size instead of (capped) mid-career year
    rows.append({"dropped": "(+league_teams)", **hof_oof(f, C.FEATURES + ["league_teams"])})
    # round 4: the era term, removed because it mostly measured how long each
    # era has had to be inducted (see test_era_fixed_horizon)
    rows.append({"dropped": "(+era)", **hof_oof(f, C.FEATURES + ["era"])})
    # round 3: ideas tried to capture role players on dynasties (Klay Thompson)
    t = F.load_tables(engine)
    g = f.set_index("player_id")
    g["core_rings"] = core_rings(t).reindex(g.index).fillna(0)
    g["leaderboard"] = leaderboard_at_retirement(t).reindex(g.index).fillna(0)
    g["as5"] = (g["all_star"] >= 5).astype(float)
    g = g.reset_index()
    for add in ["core_rings", "leaderboard", "as5"]:
        rows.append({"dropped": f"(+{add})", **hof_oof(g, C.FEATURES + [add])})
    return pd.DataFrame(rows)


def core_rings(t) -> pd.Series:
    """Titles won as one of the champion's top-3 players by playoff minutes."""
    po = t["playoff_seasons"][["player_id", "season", "lg", "team", "mp"]]
    c = po.merge(t["finals"][["season", "lg", "champ"]], left_on=["season", "lg", "team"],
                 right_on=["season", "lg", "champ"])
    c = c[c.groupby(["season", "lg"])["mp"].rank(ascending=False, method="min") <= 3]
    return c.groupby("player_id").size()


def leaderboard_at_retirement(t, n=20) -> pd.Series:
    """Sum over pts/trb/ast/stl/blk/3PM of (n + 1 - all-time rank) / n, ranks
    taken the season the player retired (top-n only)."""
    stats = ["pts", "trb", "ast", "stl", "blk", "fg3"]
    s = t["seasons"][["player_id", "season", "g"] + stats].copy()
    for k in stats:
        s[k] = s[k].fillna(0) * s["g"].fillna(0)
    cum = s.groupby(["player_id", "season"])[stats].sum().reset_index().sort_values("season")
    last = cum.groupby("player_id")["season"].max()
    cum[stats] = cum.groupby("player_id")[stats].cumsum()
    out = []
    for yr in sorted(cum["season"].unique()):
        ranks = cum[cum["season"] <= yr].groupby("player_id")[stats].last().rank(ascending=False, method="min")
        out.append(ranks.loc[ranks.index.intersection(last[last == yr].index)])
    rk = pd.concat(out)
    return ((n + 1 - rk).clip(lower=0) / n).sum(axis=1)


def test_era_fixed_horizon(f):
    """Is the old-era 'leniency' real, or just time?  Refit the HOF model
    with an era term on a fixed-horizon label (inducted within K years of
    retiring, using only players retired at least K years ago), so every era
    gets the same clock.  Also: share of inductees in by K years, by
    retirement decade."""
    d = C.training_set(f)
    rows = []
    for k in (None, 10, 15, 20, 25):
        sub = d if k is None else d[d["last_season"] <= LAST_COMPLETE_SEASON - k]
        y = sub["nba_merit_hof"] if k is None else \
            ((sub["nba_merit_hof"] == 1) & (sub["hof_year"] - sub["last_season"] <= k)).astype(int)
        m = C.make_model().fit(sub[C.FEATURES + ["era"]], y)
        rows.append({"label": "eventual (as of today)" if k is None else f"inducted within {k}y",
                     "players": len(sub), "inductees": int(y.sum()), "era_coef_per_sd": m[-1].coef_[0][-1]})
    out = pd.DataFrame(rows)
    h = d[d["nba_merit_hof"] == 1].assign(wait=lambda x: x["hof_year"] - x["last_season"],
                                          decade=lambda x: (x["last_season"] // 10 * 10).clip(lower=1950))
    waits = h.groupby("decade")["wait"].agg(inductees="size", median_wait="median",
                                            share_after_20y=lambda w: (w > 20).mean()).reset_index()
    print("\nwait from retirement to induction, by retirement decade:\n", waits.round(2).to_string(index=False))
    return out


def test_aba_factor(f_base):
    t = F.load_tables(engine)
    rows = []
    for factor in [0.7, 0.8, 0.9, 1.0]:
        V.ABA_FACTOR = factor
        F.ABA_FACTOR = factor
        s = V.build_season_values(t["seasons"])
        f = F.compute_features(t["players"], s, t["team_seasons"], t["awards"], t["finals"], t["playoff_seasons"])
        f = G.attach_consensus(f)
        f = C.add_era(f, C.era_cap(f))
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
        proj = C.project_actives(model, t, f, C.era_cap(f))
        P.ProjectionModel.simulate = orig
        rows.append({"seed": seed, "active_expected_hofers": proj["hof_prob"].sum(),
                     "p50_count": (proj["hof_prob"] >= 0.5).sum()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Ideas tested and rejected for the ranking.  Each builds its candidate
# feature here so the evidence can be re-run.
# ---------------------------------------------------------------------------
def expected_title_equity(t) -> pd.Series:
    """Sum over seasons of (his share of team value) x P(title | team SRS):
    the titles a player 'should' have won given how good his teams were."""
    from sklearn.linear_model import LogisticRegression
    ts = pd.read_csv(RAW_DIR / "Team Summaries.csv")
    ts = ts[ts["team"] != "League Average"].drop(columns="team").rename(columns={"abbreviation": "team"})
    ts["n_teams"] = ts.groupby(["season", "lg"])["team"].transform("count")
    champs = t["finals"][["season", "lg", "champ"]].rename(columns={"champ": "team"}).assign(title=1)
    ts = ts.merge(champs, how="left").fillna({"title": 0})
    hist = ts[(ts["season"] <= LAST_COMPLETE_SEASON) & ts["srs"].notna()]
    X = lambda d: np.c_[d["srs"], np.log(d["n_teams"])]
    m = LogisticRegression().fit(X(hist), hist["title"])
    hist = hist.assign(p_title=m.predict_proba(X(hist))[:, 1])
    s = t["seasons"][["player_id", "season", "lg", "season_value", "mp_total", "g"]]
    x = t["team_seasons"].merge(s.rename(columns={"season_value": "sv", "mp_total": "mps", "g": "gs"}),
                                on=["player_id", "season", "lg"], how="left")
    frac = np.where(x["mps"].fillna(0) > 0, x["mp_total"] / x["mps"], x["g"] / x["gs"])
    x["tv"] = (x["sv"] * np.nan_to_num(frac, nan=1.0)).clip(lower=0)
    x["share"] = x["tv"] / x.groupby(["season", "lg", "team"])["tv"].transform("sum")
    x = x.merge(hist[["season", "lg", "team", "p_title"]], how="inner")
    lw = np.where(x["lg"] == "ABA", V.ABA_FACTOR, 1.0)
    return (lw * x["share"] * x["p_title"]).groupby(x["player_id"]).sum()


def rebound_dominance(t) -> pd.Series:
    """Seasons of rebounding far above the league norm: sum of
    max(0, rebounds per 75 / league median - 1.6) over 1000+ minute seasons."""
    s = t["seasons"]
    r = s[(s["mp_total"] >= 1000) & s["trb_per75"].notna()].copy()
    r["rel"] = r["trb_per75"] / r.groupby(["season", "lg"])["trb_per75"].transform("median")
    return (r["rel"] - 1.6).clip(lower=0).groupby(r["player_id"]).sum()


def era_weighted_accolades(t, alpha=0.5) -> pd.DataFrame:
    """All-Star and All-League counts with each selection weighted by
    (teams in league / 30)^alpha: a 1960 All-Star was a top-27% rotation
    player, a 2020 one top-7%."""
    a = t["awards"].merge(pd.read_sql("SELECT season, lg, n_teams FROM league_seasons", engine),
                          on=["season", "lg"], how="left")
    w = (a["n_teams"].fillna(a["n_teams"].median()) / 30) ** alpha * np.where(a["lg"] == "ABA", V.ABA_FACTOR, 1.0)
    a = a.assign(w=w)
    cnt = a.pivot_table(index="player_id", columns="award", values="w", aggfunc="sum", fill_value=0)
    return pd.DataFrame({"as_era": cnt.get("All_Star", 0),
                         "al_era": cnt.get("All_League_1", 0) + 0.5 * cnt.get("All_League_2", 0)
                                   + 0.25 * cnt.get("All_League_3", 0)})


def contemporaries_and_analytics(t) -> pd.DataFrame:
    """SportsEdTV-style candidates (round 5): seasons as a top-1/top-5 player
    in his league by season value (dominance relative to contemporaries),
    seasons at a top-50 level (longevity of quality), and career BPM shrunk
    toward replacement (-2) by 5,000 minutes (analytics profile)."""
    s = t["seasons"][["player_id", "season", "lg", "season_value", "mp_total", "bpm_full"]]
    ss = s.groupby(["player_id", "season", "lg"], as_index=False)["season_value"].sum()
    ss["lgrank"] = ss.groupby(["season", "lg"])["season_value"].rank(ascending=False, method="min")
    w = np.where(ss["lg"] == "ABA", V.ABA_FACTOR, 1.0)
    out = pd.DataFrame({"top1_seasons": pd.Series(w * (ss["lgrank"] == 1)).groupby(ss["player_id"]).sum(),
                        "top5_seasons": pd.Series(w * (ss["lgrank"] <= 5)).groupby(ss["player_id"]).sum()})
    cut = ss.groupby("season")["season_value"].transform(lambda v: v.nlargest(50).min())
    out["good_seasons"] = (ss["season_value"] >= cut).groupby(ss["player_id"]).sum()
    b = s.dropna(subset=["bpm_full", "mp_total"])
    agg = b.assign(w=b["bpm_full"] * b["mp_total"]).groupby("player_id")[["w", "mp_total"]].sum()
    out["career_bpm_shrunk"] = (agg["w"] - 2.0 * 5000) / (agg["mp_total"] + 5000)
    return out


def test_rejected_ideas(f):
    t = F.load_tables(engine)
    f = f.set_index("player_id")
    f = f.join(contemporaries_and_analytics(t))
    f[["top1_seasons", "top5_seasons", "good_seasons"]] = f[["top1_seasons", "top5_seasons", "good_seasons"]].fillna(0)
    f["career_bpm_shrunk"] = f["career_bpm_shrunk"].fillna(-2.0)
    f["exp_title_equity"] = expected_title_equity(t).reindex(f.index).fillna(0)
    f["reb_dom"] = rebound_dominance(t).reindex(f.index).fillna(0)
    f = f.join(era_weighted_accolades(t)).fillna({"as_era": 0, "al_era": 0})
    f["sqrt_career_value"] = np.sqrt(f["career_value"].clip(lower=0))
    f = f.reset_index()
    swap = lambda old, new: [new if c == old else c for c in G.FEATURES]
    variants = {
        "(current model)": G.FEATURES,
        "+ expected-title penalty": G.FEATURES + ["exp_title_equity"],
        "+ rebound dominance": G.FEATURES + ["reb_dom"],
        "era-weighted All-Star/All-League": [c for c in G.FEATURES if c not in ("all_star", "all_league_score")]
                                             + ["as_era", "al_era"],
        "sqrt(career value)": swap("career_value", "sqrt_career_value"),
        "- finals_mvp, - po_ws_excess, - po_ws (round 1 model)": [c for c in G.FEATURES if c not in ("finals_mvp", "po_ws_excess", "po_ws")],
        "- po_ws (round 2-4 model)": [c for c in G.FEATURES if c != "po_ws"],
        "+ peak 5 seasons": G.FEATURES + ["peak5_value"],
        "+ seasons as league's top-1 player": G.FEATURES + ["top1_seasons"],
        "+ seasons as a top-5 player": G.FEATURES + ["top5_seasons"],
        "+ seasons at a top-50 level": G.FEATURES + ["good_seasons"],
        "+ career BPM (shrunk)": G.FEATURES + ["career_bpm_shrunk"],
    }
    watch = {"malonka01": "Malone", "waltobi01": "Walton", "rodmade01": "Rodman", "drumman01": "Drummond",
             "schaydo01": "Schayes", "jordami01": "Jordan"}
    rows = []
    for name, feats in variants.items():
        m, pool, oof, w = greatness_oof(f, feats)
        _, _, _, mu, sdv = G.fit(f, feats)
        rank = pd.Series(((f[feats] - mu) / sdv).values @ w, index=f["player_id"]).rank(ascending=False)
        rows.append({"variant": name, "spearman_oof": m["spearman_top100"], "overlap_top25": m["overlap_top25"],
                     "overlap_top100": m["overlap_top100"],
                     **{v: int(rank[k]) for k, v in watch.items()}, "weight_of_new_feature": w[-1]})
    return pd.DataFrame(rows)


def main():
    f = G.attach_consensus(pd.read_sql("SELECT * FROM features", engine))
    f = C.add_era(f, C.era_cap(f))
    pd.set_option("display.width", 140)
    for name, fn in [("ranking_ablation", test_ranking_ablation),
                     ("consensus_noise", test_consensus_noise),
                     ("rejected_ideas", test_rejected_ideas),
                     ("hof_ablation", test_hof_ablation),
                     ("era_fixed_horizon", test_era_fixed_horizon),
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
