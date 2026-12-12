"""
ingest.py

Loads the Basketball-Reference CSVs (sumitrodatta's NBA/ABA/BAA dataset) and the
verified reference files into the local SQLite database.

Tables written
--------------
players         one row per player: bio, size bucket, HOF label, NBA-merit flag
seasons         one row per player-season-league (the traded-player TOT row is
                used, never TOT *plus* the per-team rows)
team_seasons    per-team rows, used only to credit championships to the players
                who were on the winning roster
awards          one row per award instance (All-Star, All-League teams, MVP,
                DPOY, ROY, Finals MVP), plus MVP/DPOY voting shares
finals          champion / runner-up / Finals MVP per season (NBA, ABA, BAA)
league_seasons  league-average pace and true shooting per season and league

Design decisions
----------------
* ABA seasons are kept.  Julius Erving, Artis Gilmore, George Gervin, Rick
  Barry, Moses Malone and others built a large share of their careers (and
  their Hall of Fame cases) there; dropping them made those careers look
  short.  ABA play is treated as major-league play, which is how the Hall of
  Fame and Basketball-Reference treat it.
* Hall of Fame labels come from Basketball-Reference's inductee table
  (data/reference/bbref_hof_inductees.csv, Player category), which carries
  player ids.  The hand-maintained dict in hof_players.py had drifted (only
  126 of the 162 player inductees with NBA/ABA careers were matched).
* Finals results and Finals MVPs come from Basketball-Reference's playoff index
  (data/reference/bbref_finals.csv).  The hardcoded table in constants.py
  credited the 2024 Finals MVP to Jayson Tatum (it was Jaylen Brown) and
  stopped at 2024.
* The raw dataset's award files end at 2025 for All-League teams and voting
  shares.  2025 and 2026 award results were pulled from Basketball-Reference's
  awards pages (data/reference/supplement_*.csv) and are merged in, with the
  raw file winning wherever both exist.

Usage
-----
    python src/ingest.py
"""

import logging

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

from config import DB_PATH, RAW_DIR, REF_DIR, CURRENT_SEASON, LAST_DECIDED_RETIREMENT

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

TOT_PATTERN = r"^(\dTM|TOT)$"


# ---------------------------------------------------------------------------
# Hall of Fame labels
# ---------------------------------------------------------------------------
# Player-category inductees whose induction rests mainly on something other
# than their NBA/ABA playing career.  They are still inducted (and are reported
# separately), but they are not used to train or score the model, because no
# NBA box score can see why they are in.  Each one has a reason; the rule is
# "the Hall's own write-up / the player's induction class makes the non-NBA
# basis explicit", not "the model can't fit him".
NON_NBA_MERIT_HOF = {
    "radjadi01": "Dino Radja: inducted for his European/Croatian career (224 NBA games)",
    "petrodr01": "Drazen Petrovic: inducted largely for his European career and Olympic play",
    "sabonar01": "Arvydas Sabonis: peak years in the USSR and Spain; NBA debut at 31",
    "marcisa01": "Sarunas Marciulionis: inducted for his Soviet/Lithuanian international career",
    "mingya01":  "Yao Ming: inducted with a short NBA career on international impact",
    "sampsra01": "Ralph Sampson: induction driven by his college career (3x national POY)",
    "coopech01": "Chuck Cooper: inducted as a pioneer (first Black player drafted by an NBA team)",
    "cliftna01": "Nat Clifton: inducted as a pioneer and for his Harlem Globetrotters career",
    "jeannbu01": "Buddy Jeannette: career mostly in the NBL/ABL before the BAA existed",
    "cervial01": "Al Cervi: career mostly in the NBL; 202 NBA games",
    "houbrbo01": "Bob Houbregs: inducted for his college career at Washington",
    "stokema01": "Maurice Stokes: 202 games; career ended by brain injury, inducted in 2004 partly for his story",
    "divacvl01": "Vlade Divac: elected in 2019 through the Hall's International committee (Yugoslav national team career)",
    "kukocto01": "Toni Kukoc: elected in 2021 through the Hall's International committee (European/Yugoslav career)",
}


def load_hof_labels() -> pd.DataFrame:
    """Return {player_id, hof_year} for Player-category inductees with NBA/ABA ids."""
    path = REF_DIR / "bbref_hof_inductees.csv"
    h = pd.read_csv(path)
    h = h[(h["category"] == "Player") & h["player_id"].notna()]
    # BBRef suffixes WNBA ids with "w"; those players have no NBA/ABA stats.
    h = h[~h["player_id"].str.endswith("w")]
    # A few players appear twice (e.g. inducted as player and again as coach).
    h = h.sort_values("year").drop_duplicates("player_id")
    return h[["player_id", "year"]].rename(columns={"year": "hof_year"})


# ---------------------------------------------------------------------------
# Players
# ---------------------------------------------------------------------------
def size_bucket(height_inches) -> str:
    """Guard <= 6'5", Wing 6'6"-6'9", Big >= 6'10".  Used to stratify aging curves."""
    if pd.isna(height_inches):
        return "Unknown"
    h = float(height_inches)
    if h <= 77:
        return "Guard"
    if h <= 81:
        return "Wing"
    return "Big"


def ingest_players(engine) -> pd.DataFrame:
    log.info("--- players ---")
    df = pd.read_csv(RAW_DIR / "Player Career Info.csv")
    df = df.rename(columns={"player": "name", "ht_in_in": "height_inches", "wt": "weight_lbs",
                            "from": "from_year", "to": "to_year"})
    df["birth_year"]    = pd.to_datetime(df["birth_date"], errors="coerce", utc=True).dt.year
    df["height_inches"] = pd.to_numeric(df["height_inches"], errors="coerce")
    df["size_bucket"]   = df["height_inches"].apply(size_bucket)

    hof = load_hof_labels()
    df = df.drop(columns=["hof"], errors="ignore").merge(hof, on="player_id", how="left")
    df["hof_inducted"] = df["hof_year"].notna().astype(int)
    df["nba_merit_hof"] = (df["hof_inducted"].eq(1) & ~df["player_id"].isin(NON_NBA_MERIT_HOF)).astype(int)
    df["non_nba_merit_reason"] = df["player_id"].map(NON_NBA_MERIT_HOF)

    # Active = on a 2026-27 roster.  Players whose last season was 2025-26 and
    # who have not appeared this season (Chris Paul retired; others unsigned or
    # injured) are scored on their actual careers rather than projected.
    df["active"]  = (df["to_year"] >= CURRENT_SEASON).astype(int)
    df["retired"] = 1 - df["active"]
    # "Decided" = retired long enough that a "not inducted" label is trustworthy.
    df["decided"] = ((df["to_year"] <= LAST_DECIDED_RETIREMENT) | (df["hof_inducted"] == 1)).astype(int)

    keep = ["player_id", "name", "birth_year", "height_inches", "weight_lbs", "size_bucket",
            "from_year", "to_year", "active", "retired", "decided",
            "hof_inducted", "hof_year", "nba_merit_hof", "non_nba_merit_reason"]
    df = df[keep].drop_duplicates("player_id")
    df.to_sql("players", engine, if_exists="replace", index=False)

    matched = df["hof_inducted"].sum()
    log.info(f"players: {len(df)}  |  HOF player inductees matched: {matched} "
             f"(NBA-merit: {df['nba_merit_hof'].sum()})")
    return df


# ---------------------------------------------------------------------------
# League context
# ---------------------------------------------------------------------------
def ingest_league(engine) -> pd.DataFrame:
    log.info("--- league_seasons ---")
    ts = pd.read_csv(RAW_DIR / "Team Summaries.csv")
    lg = ts[ts["team"] == "League Average"][["season", "lg", "pace", "ts_percent"]].copy()
    lg = lg.rename(columns={"pace": "lg_pace", "ts_percent": "lg_ts_pct"})
    # Number of teams in the league that season: the size of the talent pool an
    # All-League selection or a top-N finish is drawn from.
    nteams = ts[ts["team"] != "League Average"].groupby(["season", "lg"]).size().rename("n_teams")
    lg = lg.merge(nteams.reset_index(), on=["season", "lg"], how="outer")
    lg.to_sql("league_seasons", engine, if_exists="replace", index=False)
    log.info(f"league_seasons: {len(lg)} rows")
    return lg


# ---------------------------------------------------------------------------
# Seasons
# ---------------------------------------------------------------------------
def ingest_seasons(engine, league: pd.DataFrame) -> None:
    log.info("--- seasons ---")
    pg  = pd.read_csv(RAW_DIR / "Player Per Game.csv")
    adv = pd.read_csv(RAW_DIR / "Advanced.csv")

    key = ["player_id", "season", "lg", "team"]
    adv = adv.rename(columns={"mp": "mp_total"})
    adv_cols = key + ["mp_total", "per", "ts_percent", "usg_percent", "ows", "dws", "ws", "ws_48",
                      "obpm", "dbpm", "bpm", "vorp", "trb_percent", "ast_percent"]
    df = pg.merge(adv[adv_cols], on=key, how="left")

    rename = {
        "mp_per_game": "mp", "pts_per_game": "pts", "ast_per_game": "ast", "trb_per_game": "trb",
        "orb_per_game": "orb", "drb_per_game": "drb", "stl_per_game": "stl", "blk_per_game": "blk",
        "tov_per_game": "tov", "pf_per_game": "pf", "fg_per_game": "fg", "fga_per_game": "fga",
        "fg_percent": "fg_pct", "x3p_per_game": "fg3", "x3pa_per_game": "fg3a",
        "x3p_percent": "fg3_pct", "ft_per_game": "ft", "fta_per_game": "fta",
        "ft_percent": "ft_pct", "ts_percent": "ts_pct", "usg_percent": "usg_pct",
        "ws_48": "ws_per_48",
    }
    df = df.rename(columns=rename)

    # Per-team rows are kept separately for championship crediting.
    df["is_total_row"] = df["team"].str.match(TOT_PATTERN)
    team_rows = df[~df["is_total_row"]][["player_id", "season", "lg", "team", "g", "mp_total", "ws", "vorp"]]
    team_rows.to_sql("team_seasons", engine, if_exists="replace", index=False)

    # One row per player-season-league: the TOT row when the player was traded,
    # otherwise the single team row.  The original pipeline summed TOT *and* the
    # per-team rows, double counting every traded player's season.
    n_teams = df[~df["is_total_row"]].groupby(["player_id", "season", "lg"])["team"].nunique()
    df = df.sort_values("is_total_row", ascending=False).drop_duplicates(["player_id", "season", "lg"])
    df = df.merge(n_teams.rename("teams_played_for").reset_index(), on=["player_id", "season", "lg"], how="left")
    df = df.drop(columns=["is_total_row"])

    # Pace-adjusted per-75-possession rates.  Possessions a player was on the
    # floor for ~ league pace * minutes / 48.  League-average pace (not team
    # pace) is used so a player isn't penalized for his own team's tempo choice
    # differently from his peers; this is the standard Basketball-Reference
    # "per 100 possessions" approach scaled to 75.
    df = df.merge(league[["season", "lg", "lg_pace", "lg_ts_pct", "n_teams"]], on=["season", "lg"], how="left")
    poss = df["lg_pace"] * df["mp"].replace(0, np.nan) / 48
    for stat in ["pts", "ast", "trb", "stl", "blk", "tov"]:
        df[f"{stat}_per75"] = df[stat] / poss * 75
    df["rel_ts_pct"] = df["ts_pct"] - df["lg_ts_pct"]

    df.to_sql("seasons", engine, if_exists="replace", index=False)
    log.info(f"seasons: {len(df)} player-season rows (NBA {int((df.lg=='NBA').sum())}, "
             f"ABA {int((df.lg=='ABA').sum())}, BAA {int((df.lg=='BAA').sum())})")


# ---------------------------------------------------------------------------
# Finals
# ---------------------------------------------------------------------------
def ingest_finals(engine) -> pd.DataFrame:
    log.info("--- finals ---")
    f = pd.read_csv(REF_DIR / "bbref_finals.csv")
    f.to_sql("finals", engine, if_exists="replace", index=False)
    log.info(f"finals: {len(f)} seasons ({f['season'].min()}-{f['season'].max()})")
    return f


def ingest_playoffs(engine) -> pd.DataFrame:
    """
    Playoff advanced lines from Basketball-Reference (scripts/fetch_playoffs.py).
    The regular-season dataset has no playoff stats, and without them the
    models can't tell a player who rose in the playoffs from one who shrank.
    """
    log.info("--- playoffs ---")
    p = pd.read_csv(REF_DIR / "bbref_playoffs_advanced.csv")
    p.to_sql("playoff_seasons", engine, if_exists="replace", index=False)
    log.info(f"playoffs: {len(p)} player-postseasons ({p['season'].min()}-{p['season'].max()})")
    return p


# ---------------------------------------------------------------------------
# Awards
# ---------------------------------------------------------------------------
RETRO_FMVP_CREDIT = 0.6   # measured agreement of the rule with the official award, 1969-2026


def retro_finals_mvp(finals: pd.DataFrame, playoffs: pd.DataFrame) -> pd.DataFrame:
    champs = finals[finals["finals_mvp"].isna()][["season", "lg", "champ"]]
    c = playoffs.merge(champs, left_on=["season", "lg", "team"], right_on=["season", "lg", "champ"])
    top = c.sort_values("ws", ascending=False).groupby(["season", "lg"]).head(1)
    log.info(f"retroactive Finals MVPs for {len(top)} pre-1969 titles: "
             f"{top['player_id'].value_counts().head(4).to_dict()}")
    return pd.DataFrame({"player_id": top["player_id"], "season": top["season"], "lg": top["lg"],
                         "award": "Finals_MVP", "share": RETRO_FMVP_CREDIT})


def ingest_awards(engine, finals: pd.DataFrame, playoffs: pd.DataFrame) -> None:
    log.info("--- awards ---")
    recs = []

    # All-Star (NBA and ABA).  Injury replacements count: they were selected.
    asg = pd.read_csv(RAW_DIR / "All-Star Selections.csv")
    recs.append(asg.assign(award="All_Star", share=np.nan)[["player_id", "season", "lg", "award", "share"]])

    # All-League and All-Defense teams.
    eost = pd.read_csv(RAW_DIR / "End of Season Teams.csv")
    sup  = pd.read_csv(REF_DIR / "supplement_end_of_season_teams.csv")
    have = set(zip(eost["season"], eost["type"]))
    sup  = sup[[(s, t) not in have for s, t in zip(sup["season"], sup["type"])]]
    eost = pd.concat([eost, sup], ignore_index=True)
    league_team = eost["type"].isin(["All-NBA", "All-ABA", "All-BAA"])
    defense     = eost["type"].eq("All-Defense")
    num = eost["number_tm"].str[0]
    eost.loc[league_team, "award"] = "All_League_" + num[league_team]
    eost.loc[defense, "award"]     = "All_Defense_" + num[defense]
    eost = eost[eost["award"].notna()]
    recs.append(eost.assign(share=np.nan)[["player_id", "season", "lg", "award", "share"]])

    # Voting awards: keep every vote-getter's share (MVP share is the best
    # single measure of how a season was perceived at the time), and mark the
    # winner as a separate award row.
    shares = pd.read_csv(RAW_DIR / "Player Award Shares.csv")
    sup_sh = pd.read_csv(REF_DIR / "supplement_award_shares.csv")
    sup_sh = sup_sh[~sup_sh["season"].isin(shares["season"].unique())]
    shares = pd.concat([shares, sup_sh], ignore_index=True)
    shares["lg"] = shares["award"].str.split().str[0].str.upper()
    label = shares["award"].str.split().str[1].map({"mvp": "MVP", "dpoy": "DPOY", "roy": "ROY"})
    shares = shares.assign(label=label)[label.notna()]
    shares["winner"] = shares["winner"].astype(str).str.lower().isin(["true", "1"])
    recs.append(shares.assign(award=shares["label"] + "_Share")[["player_id", "season", "lg", "award", "share"]])
    recs.append(shares[shares["winner"]].assign(award=shares["label"], share=np.nan)[["player_id", "season", "lg", "award", "share"]])

    # Finals MVP.  Official: NBA from 1969, ABA Playoffs MVP 1968-76.
    fm = finals[finals["finals_mvp"].notna()]
    recs.append(pd.DataFrame({"player_id": fm["finals_mvp"], "season": fm["season"], "lg": fm["lg"],
                              "award": "Finals_MVP", "share": np.nan}))
    # Retroactive for the 22 BAA/NBA titles before 1969: the champion's player
    # with the most playoff win shares.  Without this, Bill Russell's 11 titles
    # and Mikan's 5 would earn no Finals MVPs only because the award didn't
    # exist yet.  On 1969-2026, where the official award exists, this rule
    # picks the official winner 60% of the time; the misses are mostly a
    # teammate with a strong claim (Bird for Maxwell in 1981, Duncan for
    # Leonard in 2014), since the award judges the Finals alone.  So each
    # retroactive award counts as RETRO_FMVP_CREDIT = 0.6 of one (stored in
    # `share`; features.accolade_features applies it).
    recs.append(retro_finals_mvp(finals, playoffs))

    awards = pd.concat(recs, ignore_index=True).dropna(subset=["player_id"])
    awards = awards.drop_duplicates(["player_id", "season", "lg", "award"])
    awards.to_sql("awards", engine, if_exists="replace", index=False)
    log.info(f"awards: {len(awards)} rows\n{awards['award'].value_counts().to_string()}")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate(engine) -> None:
    with engine.connect() as conn:
        dupes = conn.execute(text(
            "SELECT COUNT(*) FROM (SELECT player_id, season, lg, COUNT(*) c FROM seasons "
            "GROUP BY 1,2,3 HAVING c > 1)")).scalar()
        assert dupes == 0, f"{dupes} duplicated player-seasons"
        jordan = conn.execute(text(
            "SELECT COUNT(*), SUM(g) FROM seasons WHERE player_id='jordami01'")).fetchone()
        assert jordan == (15, 1072), f"Jordan sanity check failed: {jordan}"
        harden = conn.execute(text(
            "SELECT SUM(g) FROM seasons WHERE player_id='hardeja01' AND season=2021")).scalar()
        assert harden == 44, f"Harden 2021 (traded) should be one 44-game row, got {harden}"
    log.info("validation passed: no duplicated seasons; Jordan 15 seasons / 1072 games; traded seasons collapsed")


def run():
    engine = create_engine(f"sqlite:///{DB_PATH}")
    ingest_players(engine)
    league = ingest_league(engine)
    ingest_seasons(engine, league)
    finals = ingest_finals(engine)
    playoffs = ingest_playoffs(engine)
    ingest_awards(engine, finals, playoffs)
    validate(engine)
    log.info(f"Ingestion complete -> {DB_PATH}")


if __name__ == "__main__":
    run()
