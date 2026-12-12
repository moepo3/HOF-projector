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
    finals_mvp, mvp_any (won at least one MVP: all 33 decided MVP winners,
    NBA and ABA, are in the Hall).  Finals MVP is official from 1969 (NBA)
    and 1968 (ABA Playoffs MVP); earlier titles get a retroactive one worth
    0.6 (ingest.retro_finals_mvp).  All-League includes All-ABA and All-BAA teams.  ABA honours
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

Playoffs (data/reference/bbref_playoffs_advanced.csv)
    po_games, po_minutes, po_ws   playoff games, minutes, win shares
    po_ws_excess    Did he play better or worse in the playoffs than in the
                    regular season?  For each postseason: (playoff WS/48 minus
                    his regular-season WS/48, minus that postseason's average
                    change) x playoff minutes / 48, summed.  It's measured in
                    wins, so it rewards both rising in the playoffs and doing
                    it over many deep runs.  Karl Malone is the most negative
                    in history (-6.6), LeBron the most positive (+6.9).
                    Pre-1952 postseasons have no minutes and contribute 0.

Context
    mid_career_year (first_season + last_season) / 2.  The HOF model uses it
                    (capped) to capture how the Hall's bar moved across eras.
    first_season, last_season, seasons, games, minutes, aba_share (fraction
    of career value earned in the ABA), birth_year, size_bucket.
    league_teams    average number of teams in his league, weighted by his
                    season value.  Used by the first version of the HOF model
                    as its era variable; replaced by mid_career_year (see
                    classifier.py).  Kept for the sensitivity comparison.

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


def playoff_features(s: pd.DataFrame, po: pd.DataFrame) -> pd.DataFrame:
    p = po.groupby(["player_id", "season", "lg"], as_index=False)[["g", "mp", "ws"]].sum(min_count=1)
    m = p.merge(s[["player_id", "season", "lg", "ws", "mp_total"]], on=["player_id", "season", "lg"],
                how="left", suffixes=("", "_rs"))
    ok = (m["mp"] > 0) & (m["mp_total"] > 0) & m["ws_rs"].notna()
    m["d_ws48"] = np.where(ok, m["ws"] / m["mp"] * 48 - m["ws_rs"] / m["mp_total"] * 48, np.nan)
    avg = (m[ok].assign(wd=m["d_ws48"] * m["mp"])
                .groupby(["season", "lg"]).apply(lambda d: d["wd"].sum() / d["mp"].sum(), include_groups=False)
                .rename("avg_d").reset_index())
    m = m.merge(avg, on=["season", "lg"], how="left")
    league = np.where(m["lg"] == "ABA", ABA_FACTOR, 1.0)
    m["excess"] = np.where(ok, (m["d_ws48"] - m["avg_d"]) * m["mp"] / 48, 0.0) * league
    m["ws_w"] = m["ws"].fillna(0) * league
    g = m.groupby("player_id")
    return pd.DataFrame({"po_games": g["g"].sum(), "po_minutes": g["mp"].sum(),
                         "po_ws": g["ws_w"].sum(), "po_ws_excess": g["excess"].sum()})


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
    # Retroactive (pre-1969) Finals MVPs carry partial credit in `share`.
    retro = (a["award"] == "Finals_MVP") & a["share"].notna()
    a.loc[retro, "w"] *= a.loc[retro, "share"]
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


def compute_features(players, s, teams, awards, finals, playoffs, through_season=None) -> pd.DataFrame:
    """Feature table, optionally using only seasons/awards up to through_season."""
    if through_season is not None:
        s        = s[s["season"] <= through_season]
        teams    = teams[teams["season"] <= through_season]
        awards   = awards[awards["season"] <= through_season]
        finals   = finals[finals["season"] <= through_season]
        playoffs = playoffs[playoffs["season"] <= through_season]
    f = production_features(s)
    f["mid_career_year"] = (f["first_season"] + f["last_season"]) / 2
    f = f.join(accolade_features(awards), how="left")
    f = f.join(ring_features(teams, s, finals), how="left")
    f = f.join(playoff_features(s, playoffs), how="left")
    f = f.fillna({c: 0 for c in f.columns if c not in ("minutes",)})
    f["mvp_any"] = (f["mvp"] > 0).astype(float)
    f = f.join(style_profile(s), how="left")
    return players.set_index("player_id").join(f, how="inner").reset_index()


def load_tables(engine):
    return {name: pd.read_sql(f"SELECT * FROM {name}", engine)
            for name in ("players", "seasons", "team_seasons", "awards", "finals", "playoff_seasons")}


def build_features() -> pd.DataFrame:
    engine = create_engine(f"sqlite:///{DB_PATH}")
    t = load_tables(engine)
    f = compute_features(t["players"], t["seasons"], t["team_seasons"], t["awards"], t["finals"],
                         t["playoff_seasons"])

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
