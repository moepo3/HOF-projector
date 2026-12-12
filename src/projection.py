"""
projection.py

Monte Carlo projection of active players' remaining careers.

Why simulate
------------
The Hall of Fame is decided on a finished career.  For a 24-year-old, "what
will his finished career look like?" has a wide range of answers, and the HOF
probability should average over that range rather than plug in one guess.
The original projection stepped a single VORP number down an aging curve,
estimated age as 20 + seasons played (ignoring the real age in the data), and
assigned one All-Star per projected season to anyone above 2 VORP.

Components (all learned from NBA seasons, 1980-2026)
----------------------------------------------------
1. Next-season value.  OLS:  v[t+1] = b1*v[t] + b2*v[t-1] + age effect + e
   (age as dummies 19..38, i.e. a free-form aging curve conditioned on the
   player's current level).  Grouped-CV R^2 ~ 0.64.  e is resampled from the
   empirical residuals of seasons with a similar age band and value band, so
   good players get proportionally larger swings (injury years included).
2. Retirement.  Logistic regression on age-band and value-band indicators
   (an additive-logit smoothing of the empirical retirement table).  Trained
   on 1980-2021 seasons, whose "did he play again?" is known.  Using bands
   rather than a linear value term matters: a linear term extrapolated to
   "a good 38-year-old never retires".
3. Accolades given a season's value, trained on 2000-2026 (the 29-30 team
   league active players play in):
       All-Star          logistic on value
       All-League tier   multinomial logistic on value (none / 3rd / 2nd / 1st)
       MVP share         mean share in value bins (isotonic)
       All-Defense       expected score (1st 1, 2nd 0.5) given value
                         (isotonic).  Defense is only loosely tied to
                         value, so this undershoots specialists; their
                         selections to date are counted in full.
       MVP win           P(MVP) given season value (isotonic), drawn
       Finals MVP        P(Finals MVP) given season value (isotonic)
       title             P(on the champion | season value) (isotonic), drawn
       ring equity       if a title is drawn, his expected share of it given
                         his value (isotonic, fit on title seasons)
Accolades are drawn season by season, then added to the player's actual
totals, so a simulated career is scored by the same Hall of Fame model as a
real one.

Starting point
--------------
Actual career through 2025-26 (the last complete season).  The partial
2026-27 season is not used for veterans (a few weeks of games is noise next
to a full season).  For players whose first season is 2026-27, the partial
season is the only evidence there is: its pace, scaled to 82 games and
shrunk halfway toward the rookie-season average, seeds the simulation, which
then simulates 2026-27 itself.  Players already on a 2026-27 roster are not
allowed to retire before that season.

Usage
-----
    from projection import ProjectionModel
"""

import logging

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression, LogisticRegression

from config import LAST_COMPLETE_SEASON, CURRENT_SEASON

log = logging.getLogger(__name__)

AGE_MIN, AGE_MAX = 19, 38       # age dummies; older ages share the 38 effect
MAX_AGE          = 43           # nobody is simulated past this
AGE_BANDS   = [0, 24, 28, 31, 33, 35, 37, 99]
VALUE_BANDS = [-99, 1, 3, 6, 10, 999]
N_SIMS      = 1000
SEED        = 7


def _age_dummies(age: np.ndarray) -> np.ndarray:
    a = np.clip(np.asarray(age, dtype=int), AGE_MIN, AGE_MAX)
    return (a[:, None] == np.arange(AGE_MIN, AGE_MAX + 1)[None, :]).astype(float)


def _band(x, edges) -> np.ndarray:
    return np.clip(np.digitize(x, edges[1:-1]), 0, len(edges) - 2)


def _band_dummies(age, value) -> np.ndarray:
    ab = _band(age, AGE_BANDS)
    vb = _band(value, VALUE_BANDS)
    A = (ab[:, None] == np.arange(len(AGE_BANDS) - 1)).astype(float)
    V = (vb[:, None] == np.arange(len(VALUE_BANDS) - 1)).astype(float)
    return np.c_[A[:, 1:], V[:, 1:]]


class ProjectionModel:
    def __init__(self, seasons: pd.DataFrame, awards: pd.DataFrame, ring_by_season: pd.DataFrame):
        s = seasons[(seasons["lg"] == "NBA") & (seasons["season"] <= LAST_COMPLETE_SEASON)]
        s = s[["player_id", "season", "age", "season_value"]].dropna().sort_values(["player_id", "season"])
        g = s.groupby("player_id")
        s["next_season"] = g["season"].shift(-1)
        s["v_next"]      = g["season_value"].shift(-1)
        s["v_prev"]      = np.where(g["season"].shift(1) == s["season"] - 1, g["season_value"].shift(1), 0.0)
        self._fit_transition(s)
        self._fit_retirement(s)
        self._fit_accolades(s, awards, ring_by_season)

    # -- 1. value transition -------------------------------------------------
    def _fit_transition(self, s):
        t = s[s["season"].between(1980, LAST_COMPLETE_SEASON - 1) & (s["next_season"] == s["season"] + 1)]
        X = np.c_[t["season_value"], t["v_prev"], _age_dummies(t["age"])]
        self.trans = LinearRegression().fit(X, t["v_next"])
        resid = t["v_next"].values - self.trans.predict(X)
        self.res_pool = {}
        ab, vb = _band(t["age"].values, AGE_BANDS), _band(t["season_value"].values, VALUE_BANDS)
        for i in range(len(AGE_BANDS) - 1):
            for j in range(len(VALUE_BANDS) - 1):
                r = resid[(ab == i) & (vb == j)]
                if len(r) < 30:    # pool sparse cells with the whole value band
                    r = resid[vb == j]
                self.res_pool[(i, j)] = r
        log.info(f"transition: R^2 {self.trans.score(X, t['v_next']):.3f}, "
                 f"b(v_t) {self.trans.coef_[0]:.2f}, b(v_t-1) {self.trans.coef_[1]:.2f}, n={len(t)}")

    # -- 2. retirement -------------------------------------------------------
    def _fit_retirement(self, s):
        r = s[s["season"].between(1980, 2021)]
        X = _band_dummies(r["age"].values, r["season_value"].values)
        y = r["next_season"].isna().values
        self.retire = LogisticRegression(max_iter=5000).fit(X, y)
        log.info(f"retirement: trained on {len(r)} seasons, base rate {y.mean():.3f}")

    # -- 3. accolades given value -------------------------------------------
    def _fit_accolades(self, s, awards, ring_by_season):
        m = s[s["season"].between(2000, LAST_COMPLETE_SEASON)][["player_id", "season", "season_value"]].copy()
        a = awards[awards["lg"] == "NBA"]
        def flag(name):
            k = a[a["award"] == name][["player_id", "season"]].assign(**{name: 1})
            return m.merge(k, on=["player_id", "season"], how="left")[name].fillna(0).values
        v = m["season_value"].values.reshape(-1, 1)
        self.p_allstar = LogisticRegression(max_iter=5000).fit(v, flag("All_Star"))
        tier = np.zeros(len(m), dtype=int)
        for k, name in ((1, "All_League_3"), (2, "All_League_2"), (3, "All_League_1")):
            tier[flag(name) == 1] = k
        self.p_tier = LogisticRegression(max_iter=5000).fit(v, tier)
        self.tier_value = np.array([0, 0.25, 0.5, 1.0])[self.p_tier.classes_]
        mvp = a[a["award"] == "MVP_Share"][["player_id", "season", "share"]]
        ms = m.merge(mvp, on=["player_id", "season"], how="left")["share"].fillna(0).values
        self.e_mvp = IsotonicRegression(out_of_bounds="clip", y_min=0).fit(m["season_value"], ms)
        rb = m.merge(ring_by_season, on=["player_id", "season"], how="left")
        champ = rb["equity"].notna().values.astype(float)
        self.p_title = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(m["season_value"], champ)
        won = champ == 1
        self.e_ring = IsotonicRegression(out_of_bounds="clip", y_min=0).fit(
            m["season_value"].values[won], rb["equity"].values[won])
        adef = flag("All_Defense_1") + 0.5 * flag("All_Defense_2")
        self.e_alldef = IsotonicRegression(out_of_bounds="clip", y_min=0).fit(m["season_value"], adef)
        self.p_mvp = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(m["season_value"], flag("MVP"))
        self.e_fmvp = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(m["season_value"], flag("Finals_MVP"))
        log.info(f"accolade models trained on {len(m)} seasons (2000-{LAST_COMPLETE_SEASON})")

    # -- simulation ----------------------------------------------------------
    def simulate(self, start: pd.DataFrame, n_sims: int = N_SIMS, seed: int = SEED) -> dict:
        """
        start: one row per player with columns
            age (age in the first simulated season), v_t, v_prev
        Returns arrays of shape (players, sims) with the *future* totals.
        """
        rng = np.random.default_rng(seed)
        P = len(start)
        age   = np.repeat(start["age"].values[:, None], n_sims, 1).astype(float)
        v_t   = np.repeat(start["v_t"].values[:, None], n_sims, 1).astype(float)
        v_pr  = np.repeat(start["v_prev"].values[:, None], n_sims, 1).astype(float)
        alive = np.ones((P, n_sims), dtype=bool)
        # Anyone already playing in 2026-27 cannot "retire" before it.
        on_roster = np.repeat(start["on_current_roster"].values[:, None], n_sims, 1)
        first = True
        tot = {k: np.zeros((P, n_sims)) for k in
               ("career_value", "all_star", "all_league_score", "all_def_score", "mvp_share", "mvp",
                "rings", "ring_equity", "finals_mvp", "seasons")}

        coef, icpt = self.trans.coef_, self.trans.intercept_
        age_coef = coef[2:]
        for _ in range(MAX_AGE - AGE_MIN):
            # does he play this season?  (retirement decided on last season)
            flat = lambda x: x.ravel()
            p_ret = self.retire.predict_proba(_band_dummies(flat(age - 1), flat(v_t)))[:, 1].reshape(P, n_sims)
            retire_now = rng.random((P, n_sims)) < p_ret
            if first:
                retire_now &= ~on_roster
                first = False
            alive &= ~retire_now & (age <= MAX_AGE)
            if not alive.any():
                break
            # this season's value
            ai = np.clip(age.astype(int), AGE_MIN, AGE_MAX) - AGE_MIN
            mean = icpt + coef[0] * v_t + coef[1] * v_pr + age_coef[ai]
            ab, vb = _band(flat(age), AGE_BANDS), _band(flat(v_t), VALUE_BANDS)
            noise = np.empty(P * n_sims)
            for key in set(zip(ab, vb)):
                idx = np.where((ab == key[0]) & (vb == key[1]))[0]
                pool = self.res_pool[key]
                noise[idx] = pool[rng.integers(0, len(pool), len(idx))]
            v_new = np.maximum(mean + noise.reshape(P, n_sims), 0.0)
            v_new = np.where(alive, v_new, 0.0)

            vf = v_new.reshape(-1, 1)
            p_as  = self.p_allstar.predict_proba(vf)[:, 1].reshape(P, n_sims)
            p_tr  = self.p_tier.predict_proba(vf)
            u = rng.random(P * n_sims)[:, None]
            tier = (u > np.cumsum(p_tr, axis=1)).sum(axis=1).clip(max=p_tr.shape[1] - 1)
            tot["all_star"]         += alive * (rng.random((P, n_sims)) < p_as)
            tot["all_league_score"] += alive * self.tier_value[tier].reshape(P, n_sims)
            tot["mvp_share"]        += alive * self.e_mvp.predict(vf.ravel()).reshape(P, n_sims)
            title = alive & (rng.random((P, n_sims)) < self.p_title.predict(vf.ravel()).reshape(P, n_sims))
            tot["rings"]            += title
            tot["ring_equity"]      += title * self.e_ring.predict(vf.ravel()).reshape(P, n_sims)
            tot["all_def_score"]    += alive * self.e_alldef.predict(vf.ravel()).reshape(P, n_sims)
            p_mvp = self.p_mvp.predict(vf.ravel()).reshape(P, n_sims)
            tot["mvp"]              += alive * (rng.random((P, n_sims)) < p_mvp)
            tot["finals_mvp"]       += alive * self.e_fmvp.predict(vf.ravel()).reshape(P, n_sims)
            tot["career_value"]     += v_new
            tot["seasons"]          += alive

            v_pr, v_t = v_t, np.where(alive, v_new, v_t)
            age += 1
        return tot


def starting_states(seasons: pd.DataFrame, active_ids) -> pd.DataFrame:
    """State entering the first simulated season for each active player."""
    s = seasons[seasons["player_id"].isin(active_ids)].sort_values(["player_id", "season"])
    hist = s[s["season"] <= LAST_COMPLETE_SEASON]
    cur  = s[s["season"] == CURRENT_SEASON]
    rows = []
    rookie_mean = hist.groupby("player_id").head(1)
    rookie_mean = rookie_mean.loc[rookie_mean["season"] >= 2015, "season_value"].mean()
    team_games_cur = cur["g"].max() if len(cur) else 0
    for pid in active_ids:
        h = hist[hist["player_id"] == pid]
        if len(h):
            last = h.iloc[-1]
            prev = h[h["season"] == last["season"] - 1]["season_value"]
            gap  = LAST_COMPLETE_SEASON - last["season"]          # seasons fully missed since
            rows.append({"player_id": pid, "first_sim_season": LAST_COMPLETE_SEASON + 1,
                         "age": last["age"] + 1 + gap,
                         "v_t": last["season_value"] if gap == 0 else 0.5 * last["season_value"],
                         "v_prev": prev.iloc[0] if len(prev) else 0.0,
                         "seed_from_partial": False})
        else:
            c = cur[cur["player_id"] == pid]
            if c.empty or team_games_cur == 0:
                continue
            c = c.iloc[0]
            pace = c["season_value"] * 82 / team_games_cur
            # Shrink a few weeks of games halfway to the typical rookie season.
            v = 0.5 * pace + 0.5 * rookie_mean
            # The simulation starts with 2026-27 itself, seeded as if the shrunk
            # pace were the previous season.
            rows.append({"player_id": pid, "first_sim_season": CURRENT_SEASON,
                         "age": c["age"], "v_t": v, "v_prev": 0.0, "seed_from_partial": True})
    out = pd.DataFrame(rows)
    out["on_current_roster"] = out["player_id"].isin(cur["player_id"])
    return out
