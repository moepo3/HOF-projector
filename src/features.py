"""
features.py

One row per player who appeared in the NBA, ABA or BAA, with the features the
ranking and Hall of Fame models use.  Every feature answers a question an
expert or a Hall of Fame voter actually asks:

Production (season_value, see value.py)
    career_value    How much did he produce over his whole career?
    peak1_value     How good was his single best season?
    peak3_value     How good was he at his best (top 3 seasons, any order)?
    peak5_value     How good was his prime (top 5 seasons)?
    peak10_value    How long was his prime (top 10 seasons)?
    Top-N seasons are used rather than "best N consecutive" seasons: a
    mid-prime injury year shouldn't erase the seasons around it, and voters
    remember a player's best years, not his best contiguous block.

Recognition at the time (accolades)
    all_star, all_league_1/2/3, all_def_1/2, mvp, mvp_share, dpoy, roy,
    finals_mvp.  All-League includes All-ABA and All-BAA teams.  ABA honours
    (and ABA titles in ring_equity) are weighted by value.ABA_FACTOR = 0.8, the
    same measured discount applied to ABA production.
    mvp_share is the sum of MVP voting shares across seasons: it rewards
    finishing 2nd-5th, which raw MVP counts throw away (e.g. Jerry West,
    0 MVPs, 4 runner-up finishes).  NBA voting began in 1956.
    all_league_score = 1st-team + 0.5 x 2nd-team + 0.25 x 3rd-team: the
    voting points system ranks 1st > 2nd > 3rd, and halving per tier keeps the
    feature dominated by the selections that signal "best at his position".

Winning
    rings           Championships won while on the roster (team rows, not TOT).
    ring_equity     For each title, the player's share of his team's total
                    season value that year, summed.  Being the best player on a
                    champion (~0.25-0.35) counts far more than being the 9th man
                    (~0.02).  This replaces the original "VORP share x Finals
                    opponent win%" ring_quality, which (a) depended on VORP and
                    so was undefined before 1974 and (b) multiplied in the
                    opponent's record, which says nothing about the player.

Context
    first_season, last_season, seasons, games, minutes, aba_share (fraction
    of career value earned in the ABA), birth_year, size_bucket.
    league_teams    average number of teams in his league, weighted by his
                    season value.  The Hall inducts roughly as many players a
                    year now as when the league had 8-14 teams, so the bar for a
                    given set of accolades has risen; this lets the HOF model see
                    that.  It is bounded (actives sit at 30, like every player
                    since 2005), so it cannot extrapolate.

Usage
-----
    python src/features.py
"""

import logging

import numpy as np
import pandas as pd
from sqlalchemy import create_engine

from config import DB_PATH, PROCESSED_DIR
from value import ABA_FACTOR

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)


def top_n_sum(values: pd.Series, n: int) -> float:
    return float(np.sort(values.fillna(0).values)[::-1][:n].sum())


def production_features(s: pd.DataFrame) -> pd.DataFrame:
    g = s.groupby("player_id")
    out = pd.DataFrame({
        "career_value": g["season_value"].sum(),
        "peak1_value":  g["season_value"].max(),
        "peak3_value":  g["season_value"].apply(top_n_sum, n=3),
        "peak5_value":  g["season_value"].apply(top_n_sum, n=5),
        "peak10_value": g["season_value"].apply(top_n_sum, n=10),
        "career_ws":    g["ws"].sum(),
        "career_vorp":  g["vorp_full"].sum(),
        "seasons":      g["season"].nunique(),
        "games":        g["g"].sum(),
        "minutes":      g["mp_total"].sum(min_count=1),
        "first_season": g["season"].min(),
        "last_season":  g["season"].max(),
        "career_pts":   (s["pts"] * s["g"]).groupby(s["player_id"]).sum(),
    })
    aba = s[s["lg"] == "ABA"].groupby("player_id")["season_value"].sum()
    out["aba_share"] = (aba / out["career_value"].where(out["career_value"] > 0)).reindex(out.index).fillna(0).clip(0, 1)
    # Size of the league he competed in, weighted toward his productive seasons.
    w = s["season_value"].clip(lower=0.1).fillna(0.1)
    nt = s["n_teams"].fillna(s["n_teams"].median())
    out["league_teams"] = (nt * w).groupby(s["player_id"]).sum() / w.groupby(s["player_id"]).sum()
    return out


def style_profile(s: pd.DataFrame) -> pd.DataFrame:
    """
    How a player played at his best: minutes-weighted per-75 rates over his
    five highest-value seasons.  Used only by archetypes.py (descriptive);
    the ranking and HOF models don't see style.
    """
    stats = ["pts_per75", "ast_per75", "trb_per75", "stl_per75", "blk_per75", "ts_pct", "usg_pct", "fg3a"]
    top = s.sort_values("season_value", ascending=False).groupby("player_id").head(5)
    w = top["mp_total"].fillna(top["g"] * 30)
    out = {}
    for c in stats:
        ok = top[c].notna()
        num = (top.loc[ok, c] * w[ok]).groupby(top.loc[ok, "player_id"]).sum()
        den = w[ok].groupby(top.loc[ok, "player_id"]).sum()
        out[f"prime_{c}"] = num / den.replace(0, np.nan)
    return pd.DataFrame(out)


def accolade_features(a: pd.DataFrame) -> pd.DataFrame:
    # ABA honours carry the same measured discount as ABA production
    # (value.ABA_FACTOR): an All-ABA team was chosen from a weaker league.
    a = a.assign(w=np.where(a["lg"] == "ABA", ABA_FACTOR, 1.0))
    a = a.assign(wshare=a["share"] * a["w"])
    counts = a[~a["award"].str.endswith("_Share")].pivot_table(
        index="player_id", columns="award", values="w", aggfunc="sum", fill_value=0)
    rename = {"All_Star": "all_star", "All_League_1": "all_league_1", "All_League_2": "all_league_2",
              "All_League_3": "all_league_3", "All_Defense_1": "all_def_1", "All_Defense_2": "all_def_2",
              "MVP": "mvp", "DPOY": "dpoy", "ROY": "roy", "Finals_MVP": "finals_mvp"}
    counts = counts.rename(columns=rename).reindex(columns=list(rename.values()), fill_value=0)
    shares = a[a["award"] == "MVP_Share"].groupby("player_id")["wshare"].sum().rename("mvp_share")
    dshare = a[a["award"] == "DPOY_Share"].groupby("player_id")["wshare"].sum().rename("dpoy_share")
    out = counts.join([shares, dshare], how="outer").fillna(0)
    out["all_league_score"] = out["all_league_1"] + 0.5 * out["all_league_2"] + 0.25 * out["all_league_3"]
    out["all_def_score"]    = out["all_def_1"] + 0.5 * out["all_def_2"]
    return out


def ring_equity_by_season(team_rows: pd.DataFrame, s: pd.DataFrame, finals: pd.DataFrame) -> pd.DataFrame:
    """One row per (player, championship season) with his equity in that title."""
    # Value per team-row: scale the player's season value by the share of his
    # season minutes played for that team (traded players).
    tot = s[["player_id", "season", "lg", "season_value", "mp_total", "g"]].rename(
        columns={"season_value": "sv", "mp_total": "mp_season", "g": "g_season"})
    t = team_rows.merge(tot, on=["player_id", "season", "lg"], how="left")
    frac = np.where(t["mp_season"].fillna(0) > 0, t["mp_total"] / t["mp_season"], t["g"] / t["g_season"])
    t["team_value"] = t["sv"] * np.nan_to_num(frac, nan=1.0)

    champs = finals[["season", "lg", "champ"]].rename(columns={"champ": "team"})
    c = t.merge(champs, on=["season", "lg", "team"], how="inner")
    c["team_total"] = c.groupby(["season", "lg"])["team_value"].transform(lambda v: v.clip(lower=0).sum())
    league = np.where(c["lg"] == "ABA", ABA_FACTOR, 1.0)
    c["equity"] = league * c["team_value"].clip(lower=0) / c["team_total"].where(c["team_total"] > 0)
    return c.groupby(["player_id", "season", "lg"], as_index=False)["equity"].sum()


def ring_features(team_rows: pd.DataFrame, s: pd.DataFrame, finals: pd.DataFrame) -> pd.DataFrame:
    c = ring_equity_by_season(team_rows, s, finals)
    return c.groupby("player_id").agg(rings=("season", "nunique"), ring_equity=("equity", "sum"))


def compute_features(players, s, teams, awards, finals, through_season=None) -> pd.DataFrame:
    """Feature table, optionally using only seasons/awards up to through_season."""
    if through_season is not None:
        s      = s[s["season"] <= through_season]
        teams  = teams[teams["season"] <= through_season]
        awards = awards[awards["season"] <= through_season]
        finals = finals[finals["season"] <= through_season]
    f = production_features(s)
    f = f.join(accolade_features(awards), how="left")
    f = f.join(ring_features(teams, s, finals), how="left")
    f = f.fillna({c: 0 for c in f.columns if c not in ("minutes",)})
    f = f.join(style_profile(s), how="left")
    return players.set_index("player_id").join(f, how="inner").reset_index()


def load_tables(engine):
    return {name: pd.read_sql(f"SELECT * FROM {name}", engine)
            for name in ("players", "seasons", "team_seasons", "awards", "finals")}


def build_features() -> pd.DataFrame:
    engine = create_engine(f"sqlite:///{DB_PATH}")
    t = load_tables(engine)
    f = compute_features(t["players"], t["seasons"], t["team_seasons"], t["awards"], t["finals"])

    out = PROCESSED_DIR / "player_features.csv"
    f.to_csv(out, index=False)
    f.to_sql("features", engine, if_exists="replace", index=False)
    log.info(f"features: {len(f)} players -> {out}")
    hof = f[f["nba_merit_hof"] == 1]
    log.info("Median NBA-merit HOFer vs. median 400+ game non-HOFer:\n" + pd.DataFrame({
        "HOF":     hof[["career_value", "peak5_value", "all_star", "all_league_score", "mvp_share", "ring_equity"]].median(),
        "non-HOF": f[(f["hof_inducted"] == 0) & (f["games"] >= 400)][["career_value", "peak5_value", "all_star", "all_league_score", "mvp_share", "ring_equity"]].median(),
    }).round(2).to_string())
    return f


if __name__ == "__main__":
    build_features()
