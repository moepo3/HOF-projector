"""
scripts/export_results.py

Copies the outputs worth reading into results/ (tracked in git), trimmed to
a readable size.  data/processed/ stays gitignored because it is regenerated.

    python scripts/export_results.py
"""

import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import ROOT, PROCESSED_DIR  # noqa: E402

OUT = ROOT / "results"
COPY = ["evaluation.json", "greatness_weights.csv", "hof_model_coefficients.csv",
        "backtest_active_projection.csv"] + [p.name for p in PROCESSED_DIR.glob("sensitivity_*.csv")]


def main():
    OUT.mkdir(exist_ok=True)
    for name in COPY:
        if (PROCESSED_DIR / name).exists():
            shutil.copy(PROCESSED_DIR / name, OUT / name)

    r = pd.read_csv(PROCESSED_DIR / "alltime_ranking.csv")
    r.head(250).round(3).to_csv(OUT / "alltime_ranking_top250.csv", index=False)

    p = pd.read_csv(PROCESSED_DIR / "hof_predictions.csv")
    pts = [c for c in p.columns if c.startswith("pts_")]
    cols = ["player_id", "name", "alltime_rank", "hof_score", "hof_prob", "hof_prob_oof", "hof_prob_basis",
            "hof_inducted", "nba_merit_hof", "non_nba_merit_reason", "first_season", "last_season",
            "games", "career_value", "all_star", "all_league_score", "mvp", "rings", "ring_equity"] + pts
    act_cols = cols[:4] + ["proj_hof_score"] + cols[4:] + ["proj_career_value_p10", "proj_career_value_p50", "proj_career_value_p90",
                       "proj_all_star", "proj_all_league_score", "proj_seasons_left"]
    active = p[p["active"] == 1].sort_values("hof_prob", ascending=False)
    active[act_cols].round(3).to_csv(OUT / "hof_active_players.csv", index=False)
    past = p[(p["active"] == 0) & ((p["hof_prob"] >= 0.05) | (p["hof_inducted"] == 1))]
    past.sort_values("hof_prob", ascending=False)[cols].round(3).to_csv(OUT / "hof_retired_players.csv", index=False)
    print(f"wrote {len(list(OUT.iterdir()))} files to {OUT}")


if __name__ == "__main__":
    main()
