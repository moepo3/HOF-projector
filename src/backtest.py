"""
backtest.py

Does the active-player projection produce the right *number* of Hall of
Famers?  Pretend it is the end of an earlier season, project every player who
was active then from what was known at that point, and compare the expected
number of future inductees with how many of those players actually got in.

Only careers active in seasons whose players are now (nearly) all decided make
a fair test, so we use 1995, 2000 and 2005.  Players from those seasons who
are not yet decided (a few still-recent retirees) are counted separately so
the comparison isn't biased by them.

What is and isn't held out
--------------------------
Career stats, accolades and ring equity are truncated at the as-of season.
The component models (aging/transition, retirement, accolades-given-value,
and the HOF classifier) are fitted on the full history, so this backtest
tests the projection *mechanics* (how careers are completed and how
uncertainty is propagated), not a fully out-of-time forecast.  A clean
out-of-time version would need the HOF classifier refit without the players
being tested, which leaves too few decided modern inductees to train on.

Usage
-----
    python src/backtest.py
"""

import logging

import numpy as np
import pandas as pd
from sqlalchemy import create_engine

import classifier as C
from config import DB_PATH, PROCESSED_DIR
from features import compute_features, load_tables, ring_equity_by_season
from projection import ProjectionModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

AS_OF = [1995, 2000, 2005]


def states_as_of(seasons: pd.DataFrame, as_of: int) -> pd.DataFrame:
    s = seasons[(seasons["season"] <= as_of) & (seasons["lg"] == "NBA")].sort_values(["player_id", "season"])
    act = s[s["season"] == as_of]["player_id"].unique()
    s = s[s["player_id"].isin(act)]
    last = s.groupby("player_id").tail(1).set_index("player_id")
    prev = s[s["season"] == as_of - 1].set_index("player_id")["season_value"]
    return pd.DataFrame({
        "player_id": last.index,
        "age": last["age"].values + 1,
        "v_t": last["season_value"].values,
        "v_prev": prev.reindex(last.index).fillna(0).values,
        "on_current_roster": False,
    })


def run():
    engine = create_engine(f"sqlite:///{DB_PATH}")
    t = load_tables(engine)
    f = pd.read_sql("SELECT * FROM features", engine)
    train = C.training_set(f)
    model = C.make_model().fit(train[C.FEATURES], train["nba_merit_hof"])
    rings = ring_equity_by_season(t["team_seasons"], t["seasons"], t["finals"])
    pm = ProjectionModel(t["seasons"], t["awards"], rings)
    players = t["players"].set_index("player_id")

    rows = []
    for as_of in AS_OF:
        start = states_as_of(t["seasons"], as_of)
        base = compute_features(t["players"], t["seasons"], t["team_seasons"], t["awards"], t["finals"],
                                through_season=as_of).set_index("player_id").reindex(start["player_id"]).fillna(0)
        sims = pm.simulate(start)
        probs = []
        for i, pid in enumerate(start["player_id"]):
            b = base.loc[pid]
            X = pd.DataFrame({
                "career_value": b["career_value"] + sims["career_value"][i],
                "all_star": b["all_star"] + sims["all_star"][i],
                "all_league_score": b["all_league_score"] + sims["all_league_score"][i],
                "mvp_share": b["mvp_share"] + sims["mvp_share"][i],
                "ring_equity": b["ring_equity"] + sims["ring_equity"][i],
                "league_teams": (b["league_teams"] * b["seasons"] + 29 * sims["seasons"][i]) /
                                np.maximum(b["seasons"] + sims["seasons"][i], 1),
            })
            probs.append(model.predict_proba(X[C.FEATURES])[:, 1].mean())
        start["p"] = probs
        start = start.join(players[["name", "nba_merit_hof", "decided", "hof_inducted"]], on="player_id")
        start = start[~((start["hof_inducted"] == 1) & (start["nba_merit_hof"] == 0))]
        dec = start[start["decided"] == 1]
        rows.append({"as_of": as_of, "active_players": len(start),
                     "expected_hofers": round(start["p"].sum(), 1),
                     "expected_among_decided": round(dec["p"].sum(), 1),
                     "actual_among_decided": int(dec["nba_merit_hof"].sum()),
                     "undecided_players": int((start["decided"] == 0).sum()),
                     "p50_count": int((start["p"] >= 0.5).sum())})
        young = start[start["age"] <= 24]
        log.info(f"{as_of}: expected {start['p'].sum():.1f} | decided: expected {dec['p'].sum():.1f} vs "
                 f"actual {dec['nba_merit_hof'].sum()} | age<=24: expected {young['p'].sum():.1f} vs actual "
                 f"{young.loc[young['decided'] == 1, 'nba_merit_hof'].sum()}")
    out = pd.DataFrame(rows)
    out.to_csv(PROCESSED_DIR / "backtest_active_projection.csv", index=False)
    log.info("\n" + out.to_string(index=False))
    return out


if __name__ == "__main__":
    run()
