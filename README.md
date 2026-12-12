# NBA Hall of Fame Projector

Two models built on every NBA, ABA and BAA season since 1947:

1. **An all-time ranking** that answers "how great was this career?"
2. **A Hall of Fame probability** for every player, retired or active. For active players it averages over 1,000 simulated finishes to their careers.

Every number in the pipeline is either measured from the data or learned from an outside benchmark, and every choice below comes with the test that justified it. `docs/AUDIT.md` lists what was wrong with the previous version and what replaced it.

---

## Results

Scored by `src/evaluate.py`. All Hall of Fame numbers are **out-of-fold**: each player is scored by a model that never saw him.

| Question | Metric | Original | Now |
|---|---|---|---|
| Does the ranking look like expert consensus? | Spearman vs consensus top 100 | 0.742 | **0.912** (0.909 out-of-fold) |
| | Top 10 / 25 / 50 / 100 overlap | 6 / 18 / 42 / 82 | **10 / 23 / 46 / 85** |
| | NBA 75 team inside our top 100 | 86.8% | **90.8%** |
| | Median absolute rank error | 15 | **6.5** |
| Does it recognise Hall of Famers? | Recall (NBA-merit inductees at P >= 50%) | 75.2% (in-sample) | **90.8%** |
| | Precision | 97.2% (in-sample) | **92.1%** |
| | Expected vs actual inductees | 116 vs 141 | **142.3 vs 142** |
| | Brier score | 0.024 | **0.008** |
| Is the active-player count reasonable? | Expected future HOFers among active players | 13.6 | **33.7** |
| | Active players at P >= 50% | 11 | **22** |

**The target for active players** comes from history: in 1985-2000, a season whose players' careers are all decided, an average of **29.4** eventual (NBA-merit) Hall of Famers were active. Scaled per team to today's 30 teams, that is **33.6**. Basketball-Reference's own model gives 20.4, but it explicitly doesn't project careers forward, so it undercounts young players by design.

**Backtest of the projection:** freeze the data at the end of a past season, project everyone active, and compare with what actually happened.

| As of | Expected HOFers among actives | Actually inducted |
|---|---|---|
| 1995 | 22.8 | 25 |
| 2000 | 28.0 | 31 |
| 2005 | 26.4 (decided players only) | 28 |

It runs slightly conservative, by about 10%, so today's 33.7 is more likely low than high.

Curated outputs are in `results/`: `alltime_ranking_top250.csv`, `hof_active_players.csv`, `hof_retired_players.csv`, `evaluation.json`, model weights, the backtest and the sensitivity tables.

---

## How it works

```
data/raw (Basketball-Reference CSVs) + data/reference (verified HOF, finals, award tables)
  -> ingest.py      one clean row per player-season-league, labels, awards
  -> value.py       one value scale for every season since 1947
  -> features.py    career production, accolades, ring equity
  -> greatness.py   all-time ranking (weights learned from expert consensus)
  -> projection.py  Monte Carlo career simulation for active players
  -> classifier.py  HOF probability (logistic regression)
  -> evaluate.py    scorecard against the benchmarks above
```

### 1. One value scale for 80 years (`value.py`)

Box Plus/Minus and VORP start in 1973-74. The original code set everything earlier to zero, which ranked Bill Russell 71st.

- **1952-73:** BPM is imputed from stats recorded then (WS/48, PER, pace-adjusted points/rebounds/assists, relative true shooting, minutes). It's a linear regression trained on 1974-90. Player-grouped 5-fold CV gives R^2 = 0.91, MAE 0.58. Gradient boosting reached 0.92, too small a gain to justify the opacity.
- **VORP** from BPM uses BBRef's definition, with its constant refit on real seasons (k = 0.993).
- **1947-51** (no minutes recorded): VORP = WS / 2.41, the through-origin slope of WS on VORP. In star-level seasons (WS >= 9) the ratio is 2.38, the same thing, and stars are the 1947-51 players whose value matters.
- **Season value** = average of wins above replacement (VORP x 2.7) and win shares. The two metrics have opposite biases: WS favours efficient bigs on good teams, BPM favours high-usage creators. Averaging them hedges both.
- **ABA seasons x 0.80.** This is measured, not assumed. The 67 players who logged 800+ minutes in the ABA and 800+ in the NBA the next season lost 21% of their per-48 value after removing normal aging (difference-in-differences, +/- 0.08). See `scripts/derive_constants.py`. The sensitivity sweep agrees: 0.8 beats 0.7, 0.9 and 1.0 on both models.
- **Schedule scaling** to 82 games, so lockout, COVID and 1950s seasons aren't penalized. The in-progress season isn't scaled.

### 2. Features (`features.py`)

Each feature answers a question voters and list-makers actually ask:

| Feature | Question |
|---|---|
| `career_value` | How much did he produce, in total? |
| `all_star` | How often was he one of the ~24 best players? |
| `all_league_score` | How often was he one of the ~15 best? (1st team 1, 2nd 0.5, 3rd 0.25) |
| `mvp_share` | How often, and how strongly, was he in the MVP race? (Rewards Jerry West's four runner-up finishes, which MVP counts ignore.) |
| `ring_equity` | Per title, his share of his team's value that season, summed. The best player on a champion gets ~0.3; the 9th man gets ~0.02. |
| `league_teams` | How big was the league he starred in? The Hall inducts about as many players a year as it did when there were 8 teams, so the bar for the same accolades has risen. |

ABA honours carry the same 0.8 discount as ABA production.

### 3. All-time ranking (`greatness.py`)

`score = w . z(career_value, all_star, all_league_score, mvp_share, ring_equity)`

The weights are **learned from expert opinion**, not hand-set: a pairwise logistic regression (RankNet with a linear scorer) on the consensus top 100. Every pair "A ranked above B" is one training example, and players off the list form a tied group below it, so the model also learns who doesn't belong. Reported metrics are 5-fold out-of-fold, and with five weights for ~30,000 pairs there's little room to overfit (out-of-fold vs in-sample Spearman: 0.909 vs 0.912).

| Component | Weight per SD | Ablation: Spearman without it |
|---|---|---|
| all_star | 1.83 | 0.911 |
| mvp_share | 1.80 | 0.872 |
| career_value | 0.99 | 0.877 |
| ring_equity | 0.93 | 0.881 |
| all_league_score | 0.41 | 0.907 |

Peak-season measures (best 3 or 5 seasons) were tested and add nothing once All-League and MVP voting are in, because accolades are the peak measure contemporaries voted on. Finals MVP count would lift out-of-fold Spearman to 0.922. It was **not** adopted: it double-counts ring equity and would have been chosen by peeking at the test metric.

Active players are ranked on their career so far. A list of the greatest ever is a list of what has happened.

### 4. Hall of Fame probability (`classifier.py`)

A logistic regression on `career_value, all_star, all_league_score, ring_equity, league_teams`.

- **Labels:** inductees from Basketball-Reference's HOF table through the Class of 2026. Fourteen inductees whose induction rests mainly on non-NBA careers (international, college, or contributor credentials: Sabonis, Petrovic, Yao, Marciulionis, Divac, Kukoc, Sampson, Cooper, Clifton and others, each with a reason in `ingest.NON_NBA_MERIT_HOF`) are left out of training and scoring, because no box score can see why they're in. Their probabilities are still reported.
- **Training set:** players whose case is decided, meaning retired 2019 or earlier (seven seasons of runway) or already inducted, with 100+ games. The original trained on Dwyane Wade as a "non-Hall of Famer."
- **Why logistic regression:** out-of-fold, it matches gradient boosting on recall and beats it on precision and Brier (0.008 vs 0.011), and it is calibrated by construction. Its probabilities sum to 142.3 against 142 actual inductees, and calibration holds by era (players retired 2012-19: 17.1 expected, 16 actual).
- **Why no MVP share:** an ablation showed dropping it raised recall (0.894 to 0.908) with no loss elsewhere. An MVP-level career is a lock on the other features already, so MVP share only added noise among borderline cases.
- **`league_teams` has a negative weight (-0.73):** the same All-Star count meant more when there were 9 teams and 18 All-Stars than it does with 30 teams. Every active player sits at 30, so it can't extrapolate.

| Feature | Coefficient per SD |
|---|---|
| all_star | 1.85 |
| ring_equity | 1.37 |
| career_value | 1.21 |
| all_league_score | 1.04 |
| league_teams | -0.73 |

### 5. Projecting active careers (`projection.py`)

Each active player's career is finished 1,000 times, and his HOF probability is the average model probability over those careers.

- **Next season's value:** OLS on this season, last season and age dummies (a free-form aging curve conditioned on current level), grouped-CV R^2 0.645. Residuals are bootstrapped within age and value bands, so injury seasons and breakouts happen at realistic rates.
- **Retirement:** logistic regression on age-band and value-band indicators. Bands, not a linear term, because a linear value term extrapolates to "a great 38-year-old never retires."
- **Accolades per simulated season:** All-Star (logistic), All-League tier (multinomial), MVP share and ring equity (isotonic in value). All of these are trained on 2000-2026, the 29-30 team league active players play in.
- **Rookies** (first season 2026-27) are seeded from their current pace, scaled to 82 games and shrunk 50% toward the average rookie season.
- **Active** means on a 2026-27 roster. Players whose last season was 2025-26 are scored on their actual career.

Monte Carlo noise is negligible: five seeds give 33.5-33.7 expected HOFers.

---

## Benchmarks and their limits

- **Consensus top 100** (`data/reference/consensus_top100.csv`). ESPN, Bleacher Report, SLAM and the other outlets that publish these lists block automated requests from the environment this was built in. The file is a reconstruction anchored to what could be verified, Bleacher Report's 2025 top 20 and the NBA 75 roster, with ranks 21-100 at their typical placement across the major lists. That's why evaluation leans on rank correlation and tier overlap rather than exact ranks. A sensitivity test perturbs every consensus rank with noise (SD 8 ranks): 98% of our top 100 is unchanged, so the model isn't fitting the list's fine detail. To use a strict average of downloaded lists, replace the CSV with the same two columns. See `data/reference/README.md`.
- **HOF inductees, finals, Finals MVPs, 2025-26 awards:** taken from Basketball-Reference, December 2026.

## Known blind spots

These are what the data can't see, not tuning failures:

- **No playoff statistics.** Ring equity credits championships, but playoff runs without a title don't count. That's why Robert Horry (68%) and Horace Grant (94%) are overrated, while Bill Walton (ranked 172nd vs 57th; 28% HOF) and Dennis Rodman are underrated.
- **Narrative and peak-only careers:** Pete Maravich, Earl Monroe, Bernard King. Their case is aesthetic or injury-shortened, which box scores undervalue.
- **The 1950s:** Dolph Schayes (32nd vs 77th), Paul Arizin and Larry Foust (99% HOF, not inducted) look better in an 8-team league than lists rate them. `league_teams` corrects the HOF model only partly.
- **Non-playing credentials:** Bill Bradley, Calvin Murphy, Dick Barnett and K.C. Jones were inducted partly on college, Olympic or coaching records.
- **MVP winners:** without MVP share, a one-MVP player with a short peak (Embiid, 94%) gets a little less than the historical "MVPs always get in" rule suggests.

## Running it

```bash
pip install -r requirements.txt
```

```bash
scripts/fetch_data.sh
```

```bash
./run_pipeline.sh
```

```bash
python scripts/sensitivity.py
```

```bash
pytest
```

- `scripts/fetch_data.sh` downloads sumitrodatta's Basketball-Reference dataset (the same files as the Kaggle "NBA/ABA/BAA Stats" set) from its GitHub mirror into `data/raw/`.
- `run_pipeline.sh` builds everything in under a minute and refreshes `results/`.
- `scripts/sensitivity.py` runs ablations, the consensus-noise test, the ABA-factor sweep and Monte Carlo stability.
- `scripts/derive_constants.py` re-derives the hand-entered constants (ABA factor, 1947-51 VORP conversion) and flags drift.
- Season constants (current season, eligibility gaps) live in `src/config.py`. Update `CURRENT_SEASON` each fall.

`src/aging_curve.py` and `src/archetypes.py` produce descriptive output (aging curves by size, style clusters) and don't feed either model.
