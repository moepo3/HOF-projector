# NBA Hall of Fame Projector

A data-driven system for evaluating NBA players and estimating Hall of Fame probability. Combines historical performance data, empirical aging curves, archetype clustering, and an ensemble classifier to capture both peak value and long-term career trajectories.

The goal is not just to classify past players — it's to provide a framework for evaluating **active players whose careers are still unfolding**.

---

## Pipeline

Run scripts in this order from the project root:

```bash
python3 src/ingest.py        # Load Kaggle CSVs into SQLite
python3 src/aging_curve.py   # Build empirical aging curves via delta method
python3 src/features.py      # Engineer per-player feature vectors
python3 src/archetypes.py    # Cluster players into style archetypes
python3 src/classifier.py    # Train ensemble model, output HOF probabilities
```

**Requirements:** Python 3.10+, dependencies in `requirements.txt`.

```bash
pip3 install -r requirements.txt
```

---

## Data

**Source:** [NBA/ABA/BAA Stats by sumitrodatta](https://www.kaggle.com/datasets/sumitrodatta/nba-aba-baa-stats) on Kaggle.

Place these CSVs in `data/raw/` before running the pipeline:

- `Player Per Game.csv`
- `Advanced.csv`
- `Player Career Info.csv`
- `End of Season Teams.csv`
- `All-Star Selections.csv`
- `Player Award Shares.csv`
- `Team Summaries.csv`

Season stats are stored in a SQLite database at `data/hof.db`. Counting stats are normalized to **per-75 possessions** to allow cross-era comparison — a point in 1965 equals a point in 2015 regardless of pace era.

---

## Aging Curves

Built using the **delta method**: for every player with consecutive seasons at age N and N+1, compute the year-over-year change in each stat. Averaging these deltas across all players at each age produces an empirical estimate of how performance evolves with age.

**Why delta method instead of cross-sectional averages?** Survivorship bias — age-38 averages only include players durable enough to still be playing, which inflates those buckets. The delta method measures change *within* each player, so selection effects cancel out.

Curves are stratified by **size group (Guard / Wing / Big)** because larger players peak earlier and decline faster. Stats covered: pts, ast, trb, stl, blk (all per-75), VORP, BPM, WS/48, TS%.

---

## Feature Engineering

Every player gets a feature vector built from:

| Group | Features | Why |
|---|---|---|
| Peak 3-year window | Best consecutive 3 seasons by VORP | Absolute ceiling — how dominant at peak? |
| Peak 7-year window | Best consecutive 7 seasons by VORP | Sustained prime — filters both injury flukes and compilers |
| Career totals | VORP, WS, minutes, games | Longevity and total contribution |
| Era-adjusted efficiency | TS% vs league average | Efficiency relative to the era, not in absolute terms |
| Award score | Weighted accolades | MVP, Finals MVP, All-NBA, All-Star, DPOY |
| Championship score | VORP share of championship seasons | Rewards being the *reason* the team won, not just being on a great team |
| Defensive profile | DBPM × blocks/steals | Only counts blocks/steals positively if DBPM is also positive — avoids rewarding gambling defenders |

**Why peak 7 and not career totals?** Career totals reward players who hung around for 18 seasons. The HOF asks: *how good were you when you were good?*

**Why VORP over PER?** PER doesn't account for defense, team context, or pace era. VORP is already context-adjusted.

**Why per-75 possessions instead of per-36 minutes?** Per-36 doesn't account for pace — a 1960s game at 120 possessions inflates all counting stats compared to a 2000s game at 90. Per-75 normalizes by possessions.

---

## Archetypes

Players are clustered into style archetypes using **KMeans** on style-only features — no BPM anywhere. BPM collapses *how* a player plays into a single number; two players can have identical BPM through completely different means (scorer vs. playmaker).

**Key derived feature:** `playmaker_score = (ast × 2.5) − pts`

Separates scorers from facilitators without needing position labels. Magic Johnson: `(12×2.5)−19 = +11`. Michael Jordan: `(5×2.5)−30 = −17.5`. The 2.5 weight reflects that each assist generates roughly one made shot — more impact than 1 point scored.

Pre-1974 players are clustered separately on a limited feature set (pts/ast/trb/TS%) since steals, blocks, and VORP weren't tracked. The optimal number of clusters is selected using **silhouette scoring** across a range of k values.

---

## Classifier

A **soft voting ensemble** of three models:

- **Logistic Regression** (C=0.1) — strong regularization prevents overfitting on the small training set
- **Random Forest** (n=500, balanced class weight) — compensates for class imbalance (~5% HOF)
- **Gradient Boosting** (lr=0.05, subsample=0.8) — captures non-linear interactions

All three are calibrated with `CalibratedClassifierCV` (isotonic) before averaging, so their probabilities are on the same scale. **StratifiedKFold** is used because HOF players are ~5% of the dataset — regular KFold could produce folds with no HOF players.

**Key design decisions:**
- **No MVP in features** — VORP already captures that season's impact. Including MVP separately would double-count it and inflate borderline one-peak players (the Derrick Rose problem).
- **International players excluded from training** — players like Ginobili and Parker had significant pre-NBA careers in Europe. The model only sees NBA stats and would systematically undercount their total value.
- **Pre-1974 players get a separate model** — steals/blocks/VORP weren't tracked before 1974.
- **Active players projected forward** via aging curves before scoring.

---

## Outputs

Two scores per player:

**`hof_probability` (0–100%)** — "What are the chances this player gets inducted?" Floor/ceiling logic applied: clear locks show 100%, truly marginal careers cap at 5%.

**`backend_score` (uncapped)** — "How great was this player all-time?" Used for ranking. Rewards peak VORP, career WS, and accolades on an open scale so Jordan can separate from LeBron from Kareem.

Output files saved to `data/processed/`:
- `hof_predictions.csv` — HOF probability and backend score for every player
- `player_features.csv` — full feature vector per player
- `player_features_with_archetypes.csv` — features merged with archetype labels
- `aging_curves.csv` — empirical per-age deltas by size group
- `feature_importances_modern.csv` — RF feature importances for the modern model

---

## Ring Quality

Rings are not equal. `ring_quality = opponent_win_pct × player_vorp_share`

- **Opponent win%** — strength of the team you beat in the Finals. LeBron beating the 73-win Warriors in 2016 counts more than winning against an average opponent.
- **VORP share** — how much of the team's total VORP the player provided. Rewards being the *driving force*, not just being on a ring team (the Pippen problem).

---

## Limitations

- Aging curves rely on historical averages and don't explicitly model injuries
- Earlier eras have less complete data (no steals/blocks/VORP before 1974)
- International pre-NBA careers are not captured
- Role and usage changes are only partially captured through clustering
