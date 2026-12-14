"""
scripts/build_consensus.py

Builds data/reference/consensus_top100.csv, the ranking model's target, by
averaging published all-time lists kept in data/reference/lists/.

Sources
-------
reconstruction_2025.csv   Stand-in for the mainstream 2020s lists (ESPN,
                          Bleacher Report 2025, SLAM, The Athletic), which
                          block automated requests.  Anchored to Bleacher
                          Report 2025's top 20 and the NBA 75 roster; ranks
                          21-100 are typical placements.  See
                          data/reference/README.md.
simmons_pyramid_2010.csv  Bill Simmons, The Book of Basketball (2009-10),
                          96 players, from Basketball-Reference.
sportsedtv_2026.csv       SportsEdTV "Peak Supremacy Model" (2026), a
                          formula over editor-scored categories.

Method
------
Every list gets one equal vote.  A player's consensus position is his mean
rank over the lists that could have judged him:

* A player a list could judge but left off gets rank (list length + 15):
  below its end, not infinitely far.
* Simmons wrote in 2010, so he only votes on players whose careers were
  essentially over by then (last season <= SIMMONS_CUTOFF).  His ranks are
  also on a pool without today's modern players, so they are re-based: the
  modern players are slotted in at the mean rank the other lists give them,
  and Simmons' players fill the remaining positions in his order.  A 2010
  rank of 40 becomes roughly today's 50.
* Ties in mean rank are broken by the number of lists that rank him (more
  is better), then by best single rank.

Usage
-----
    python scripts/build_consensus.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import DB_PATH, REF_DIR   # noqa: E402
from evaluate import map_names        # noqa: E402

LISTS = REF_DIR / "lists"
OFF_LIST = 15            # an omitted player sits this far past the list's end
SIMMONS_CUTOFF = 2012    # Simmons only votes on careers finished by then


def load(players):
    recon = pd.read_csv(LISTS / "reconstruction_2025.csv").rename(columns={"consensus_rank": "rank", "name": "player"})
    sims = pd.read_csv(LISTS / "simmons_pyramid_2010.csv")
    sed = pd.read_csv(LISTS / "sportsedtv_2026.csv")
    for df in (recon, sed):
        df["player_id"] = map_names(df["player"], players)
    return {"reconstruction_2025": recon, "simmons_2010": sims, "sportsedtv_2026": sed}


def ranks_for(lst, pool_ids, eligible=None):
    """Rank of every eligible pool player on this list; off-list = length + OFF_LIST."""
    r = pd.Series(len(lst) + OFF_LIST, index=pool_ids, dtype=float)
    on = lst.dropna(subset=["player_id"]).set_index("player_id")["rank"]
    r.update(on[on.index.isin(pool_ids)].astype(float))
    if eligible is not None:
        r[~r.index.isin(eligible)] = np.nan
    return r


def rebase_simmons(sims, modern_rank, old_ids):
    """Simmons' order of old players, with modern players slotted in where
    the other lists put them.  Returns re-based ranks for old players."""
    slots = {}
    taken = set()
    for pid, rk in modern_rank.sort_values().items():
        pos = int(round(rk))
        while pos in taken:
            pos += 1
        taken.add(pos)
    order = sims[sims["player_id"].isin(old_ids)].sort_values("rank")["player_id"].tolist()
    pos = 1
    for pid in order:
        while pos in taken:
            pos += 1
        slots[pid] = pos
        pos += 1
    return pd.Series(slots, dtype=float), pos - 1


def build():
    engine = create_engine(f"sqlite:///{DB_PATH}")
    players = pd.read_sql("SELECT player_id, name, career_value, last_season FROM features", engine)
    lists = load(players)
    pool = sorted(set().union(*[set(l["player_id"].dropna()) for l in lists.values()]))
    last = players.set_index("player_id")["last_season"]
    old = [p for p in pool if last.get(p, 9999) <= SIMMONS_CUTOFF]

    R = pd.DataFrame(index=pool)
    R["reconstruction_2025"] = ranks_for(lists["reconstruction_2025"], pool)
    R["sportsedtv_2026"] = ranks_for(lists["sportsedtv_2026"], pool)
    modern = R.loc[~R.index.isin(old), ["reconstruction_2025", "sportsedtv_2026"]].mean(axis=1)
    modern = modern[modern <= 100 + OFF_LIST]
    simmons, length = rebase_simmons(lists["simmons_2010"], modern, old)
    R["simmons_2010"] = np.where(R.index.isin(old), simmons.reindex(R.index).fillna(length + OFF_LIST), np.nan)

    R["mean_rank"] = R[["reconstruction_2025", "simmons_2010", "sportsedtv_2026"]].mean(axis=1)
    R["lists_ranking_him"] = sum((R[c].notna() & (R[c] <= lim)) for c, lim in
                                 [("reconstruction_2025", 100), ("sportsedtv_2026", 100), ("simmons_2010", length)])
    R["best_rank"] = R[["reconstruction_2025", "simmons_2010", "sportsedtv_2026"]].min(axis=1)
    R = R.sort_values(["mean_rank", "lists_ranking_him", "best_rank"], ascending=[True, False, True])
    R["consensus_rank"] = np.arange(1, len(R) + 1)
    R["name"] = R.index.map(players.set_index("player_id")["name"])
    out = R.head(100).reset_index(names="player_id")
    cols = ["consensus_rank", "name", "player_id", "mean_rank", "lists_ranking_him",
            "reconstruction_2025", "simmons_2010", "sportsedtv_2026"]
    out[cols].round(1).to_csv(REF_DIR / "consensus_top100.csv", index=False)
    return out[cols], R


if __name__ == "__main__":
    out, R = build()
    pd.set_option("display.width", 160)
    print(out.round(1).to_string(index=False))
