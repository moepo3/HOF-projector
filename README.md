# NBA Hall of Fame Projector

Two models built on every NBA, ABA and BAA season since 1947, regular season and playoffs:

1. **An all-time ranking** that answers "how great was this career?"
2. **A Hall of Fame probability** for every player, retired or active. For active players it averages over 1,000 simulated finishes to their careers.

Every number in the pipeline is either measured from the data or learned from an outside benchmark, and every choice below comes with the test that justified it. `docs/AUDIT.md` lists what was wrong with the original version. `docs/CHANGELOG.md` records each round of changes, including the ideas that were tested and rejected.

---

## Results

Scored by `src/evaluate.py`. All Hall of Fame numbers are **out-of-fold**: each player is scored by a model that never saw him.

| Question | Metric | Original | Round 1 | Now |
|---|---|---|---|---|
| Does the ranking look like expert consensus? | Spearman vs consensus top 100 (out-of-fold) | 0.742 | 0.909 | **0.922** |
| | Top 10 / 25 / 50 / 100 overlap | 6 / 18 / 42 / 82 | 10 / 23 / 46 / 85 | **10 / 23 / 44 / 83** |
| | NBA 75 team inside our top 100 | 86.8% | 90.8% | **89.5%** |
| | Median absolute rank error | 15 | 6.5 | **6** |
| Does it recognise Hall of Famers? | Recall (NBA-merit inductees at P >= 50%) | 75.2% (in-sample) | 90.8% | **91.5%** |
| | Precision | 97.2% (in-sample) | 92.1% | **92.9%** |
| | Brier score | 0.024 | 0.0083 | **0.0069** |
| | Expected vs actual inductees | 116 vs 141 | 142.3 vs 142 | **142.1 vs 142** |
| Is the active-player count reasonable? | Expected future HOFers among active players | 13.6 | 33.7 | **32.9** |
| | Active players at P >= 50% | 11 | 22 | **25** |

**The target for active players** comes from history. In 1985-2000, seasons whose players' careers are all decided, an average of **29.4** eventual (NBA-merit) Hall of Famers were active. Scaled per team to today's 30 teams, that's **33.6**. Basketball-Reference's own model gives 20.4, but it doesn't project careers forward, so it undercounts young players by design.

**Backtest of the projection:** freeze the data at the end of a past season, project everyone active, and compare with what happened.

| As of | Expected HOFers among actives | Actually inducted |
|---|---|---|
| 1995 | 23.2 | 25 |
| 2000 | 28.0 | 31 |
| 2005 | 26.1 (decided players only) | 28 |

It runs 5-10% conservative, so today's 32.9 is more likely low than high.

Curated outputs are in `results/`: `alltime_ranking_top250.csv`, `hof_active_players.csv`, `hof_retired_players.csv`, `evaluation.json`, model weights, the backtest and the sensitivity tables.

---

## How it works

```
data/raw        Basketball-Reference regular-season CSVs (scripts/fetch_data.sh)
data/reference  verified HOF, finals, playoff and award tables (scripts/fetch_playoffs.py)
  -> ingest.py      one clean row per player-season-league, labels, awards, playoffs
  -> value.py       one value scale for every season since 1947
  -> features.py    career production, accolades, ring equity, playoff performance
  -> greatness.py   all-time ranking (weights learned from expert consensus)
  -> projection.py  Monte Carlo career simulation for active players
  -> classifier.py  HOF probability (logistic regression)
  -> evaluate.py    scorecard against the benchmarks above
```

### 1. One value scale for 80 years (`value.py`)

Box Plus/Minus and VORP start in 1973-74. The original code set everything earlier to zero, which ranked Bill Russell 71st.

- **1952-73:** BPM is imputed from stats recorded then (WS/48, PER, pace-adjusted points/rebounds/assists, relative true shooting, minutes). It's a linear regression trained on 1974-90. Player-grouped 5-fold CV gives R^2 = 0.91, MAE 0.58.
- **VORP** from BPM uses BBRef's definition, with its constant refit on real seasons (k = 0.993).
- **1947-51** (no minutes recorded): VORP = WS / 2.41, the through-origin slope of WS on VORP. Star-level seasons (WS >= 9) give 2.38, the same thing.
- **Season value** = average of wins above replacement (VORP x 2.7) and win shares. WS favours efficient bigs on good teams; BPM favours high-usage creators. Averaging hedges both.
- **ABA seasons x 0.80**, measured: the 67 players who logged 800+ minutes in the ABA and 800+ in the NBA the next season lost 21% of their per-48 value after removing normal aging (difference-in-differences, +/- 0.08, `scripts/derive_constants.py`). The sensitivity sweep agrees: 0.8 beats 0.7, 0.9 and 1.0 on the ranking.
- **Schedule scaling** to 82 games, so lockout, COVID and 1950s seasons aren't penalized.

### 2. Features (`features.py`)

| Feature | Question |
|---|---|
| `career_value` | How much did he produce, in total? |
| `all_star` | How often was he one of the ~24 best players? |
| `all_league_score` | How often was he one of the ~15 best? (1st team 1, 2nd 0.5, 3rd 0.25) |
| `all_def_score` | How often was he one of the best defenders? (1st team 1, 2nd 0.5; from 1969) |
| `mvp_share` | How often, and how strongly, was he in the MVP race? |
| `mvp_any` | Did he ever win MVP? |
| `ring_equity` | Per title, his share of his team's value that season, summed. The best player on a champion gets ~0.3; the 9th man gets ~0.02. |
| `finals_mvp` | Finals MVPs. Official from 1969 (NBA) and 1968 (ABA Playoffs MVP). Earlier titles get a retroactive one worth 0.6 (see below). |
| `po_ws_excess` | Did he play better or worse in the playoffs than in the regular season? Measured in wins (details below). |
| `era` | Mid-career year, capped. Used only by the HOF model to describe how the Hall's bar moved. |

ABA honours carry the same 0.8 discount as ABA production.

**Playoff performance.** The regular-season dataset has no playoff stats, so `scripts/fetch_playoffs.py` pulls every playoff advanced line (1947-2026, 12,448 player-postseasons) from Basketball-Reference. For each postseason: playoff WS/48 minus his regular-season WS/48, minus that postseason's average change, times playoff minutes / 48. Summed over a career, it rewards rising in the playoffs and doing it across many deep runs. Karl Malone is the most negative in history (-6.6 wins), LeBron James the most positive (+6.9).

**Retroactive Finals MVPs.** The award began in 1969, which would leave Bill Russell's 11 titles and George Mikan's 5 with none. For the 22 BAA/NBA titles before 1969, the champion's player with the most playoff win shares gets one. Where the official award exists (1969-2026), that rule picks the real winner 60% of the time (the misses are usually a teammate with a fair claim, like Bird over Cedric Maxwell in 1981). So each retroactive award counts as 0.6. Russell gets 6, Mikan 5.

### 3. All-time ranking (`greatness.py`)

`score = w . z(career_value, all_star, all_league_score, mvp_share, ring_equity, finals_mvp, po_ws_excess)`

The weights are **learned from expert opinion**, not hand-set. It's a pairwise logistic regression (RankNet with a linear scorer) on the consensus top 100: every pair "A ranked above B" is one training example, and players off the list form a tied group below it. Pairs are weighted the way NDCG weights them, so getting #1 vs #5 right counts more than #81 vs #85, which is how people read these lists. Reported metrics are 5-fold out-of-fold.

| Component | Weight per SD | Worth, in All-Star selections | Spearman without it |
|---|---|---|---|
| mvp_share | 2.11 | 1.0 share = 4.2 | 0.88 |
| all_star | 1.93 | 1 selection = 1.0 | 0.92 |
| career_value | 1.29 | 1 win = 0.06 (~17 wins = 1) | 0.88 |
| ring_equity | 0.89 | 0.3 (best player on a champ) = 1.8 | 0.91 |
| finals_mvp | 0.48 | 1 Finals MVP = 1.7 | 0.92 |
| all_league_score | 0.41 | 1st team = 0.33 | 0.92 |
| po_ws_excess | 0.29 | 1 win of playoff rise = 0.42 | 0.92 |

A title won as Finals MVP is worth about 3.5 All-Star selections in total (the Finals MVP itself plus the ring equity that comes with being the best player on a champion). One Finals MVP as a role player adds about 1.7, which is why Andre Iguodala moves from 195th to ~146th and not into the top 100.

**Tested and rejected** (numbers re-runnable in `scripts/sensitivity.py`, table `results/sensitivity_rejected_ideas.csv`):
- **An "expected titles" penalty** for stars on good teams that didn't win (team strength x his share of the team). Once playoff performance is in, its weight goes to about zero and Malone doesn't move. The lists punish playing worse in the playoffs, not losing.
- **Era-weighting All-Star / All-NBA selections by league size.** A 1960 All-Star was a top-27% rotation player, a 2020 one a top-7%. Weighting by that pushes Dolph Schayes down (32nd to 43rd) but lifts modern compilers and lowers the fit (0.922 to 0.913).
- **Rebounding dominance** (rebounds relative to each season's league norm). It doesn't blow up the 1960s (Russell and Wilt are ~2.2x the median), but it lifts Rodman by also lifting Andre Drummond (311th to 155th) and Dwight Howard, and it lowers the fit.
- **Peak seasons** (best 1/3/5 seasons of production). Given accolades, the fitted weight is zero or negative; All-NBA and MVP voting already are the peak measure.
- **Diminishing returns on career value** (square root, log). Lowers the fit.

Active players are ranked on their career so far.

### 4. Hall of Fame probability (`classifier.py`)

A logistic regression on `career_value, all_star, all_league_score, all_def_score, rings, ring_equity, finals_mvp, mvp_any, era`.

| Feature | Coefficient per SD |
|---|---|
| all_star | 1.97 |
| career_value | 1.30 |
| all_league_score | 1.08 |
| era | -0.92 |
| rings | 0.58 |
| ring_equity | 0.49 |
| mvp_any | 0.41 |
| finals_mvp | 0.39 |
| all_def_score | 0.31 |

- **Labels:** inductees from Basketball-Reference's HOF table through the Class of 2026. Fourteen inductees whose induction rests mainly on non-NBA careers (international, college or contributor credentials: Sabonis, Petrovic, Yao, Marciulionis, Divac, Kukoc, Sampson, Cooper, Clifton and others, each with a reason in `ingest.NON_NBA_MERIT_HOF`) are left out of training and scoring.
- **Training set:** players whose case is decided, meaning retired 2019 or earlier or already inducted, with 100+ games.
- **Why logistic regression:** out-of-fold, it matches gradient boosting on recall and beats it on precision and Brier, and it's calibrated by construction (142.1 expected vs 142 actual inductees).
- **`rings` (title count) next to `ring_equity`:** the ranking credits the best player on a champion, which is what `ring_equity` measures. Hall voters also credit being a core piece of a dynasty: every modern retiree with 5+ All-Star games and 2+ titles is in. With `ring_equity` alone, Klay Thompson's four titles counted for 0.36. Adding the plain count is the best variant on both scoring rules averaged over ten CV splits (Brier 0.0076 to 0.0073, log loss 0.0294 to 0.0285). Klay goes from 45% to 57%. Bench ring collectors stay out (Robert Horry, 7 titles: 45% out-of-fold). The cost is Horace Grant (75% out-of-fold, not inducted).
- **`era`, and why it's negative.** For the same accolades, players from early eras were inducted far more often. Players with 3-4 All-Star games were inducted 55% of the time if they retired by 1970, and 6% if they retired 2001-19. That's despite a 1960 All-Star being a far less exclusive honour. So the coefficient describes Hall voters, who were more generous to the early eras, not the value of a modern All-Star. Active players face today's voters, so the variable is capped at the latest era with inducted players (mid-career 2013.5) and never extrapolated. Round 1 used league size for this, with the wrong explanation; mid-career year fits better and says what's actually happening.
- **`mvp_any`:** all 33 MVP winners whose careers are decided are in the Hall. A yes/no flag captures "one MVP is a ticket in"; vote share doesn't. Honest note: on the out-of-fold metrics it's a wash (without it, recall is 0.930 instead of 0.908, Brier the same). It's kept because the 33-for-33 record is the strongest regularity in the data and the flag is what lets the model see it (Bill Walton 68% to 99%).
- **`all_def_score`:** the best Brier of any variant, and the one feature that sees Dennis Rodman (61% to 93%) while lowering Robert Horry (56% to under 40%) and Shawn Marion.
- **Finals MVP** is neutral on the metrics in this model (dropping it changes nothing at three decimals). It's kept for consistency with the ranking and because a Finals MVP is, on its face, a Hall-level honour.
- **Playoff box scores** add nothing here. Voters reward titles, Finals MVPs and All-Defensive teams, which are already in.

### 5. Projecting active careers (`projection.py`)

Each active player's career is finished 1,000 times, and his HOF probability is the average model probability over those careers.

- **Next season's value:** OLS on this season, last season and age dummies, grouped-CV R^2 0.645. Residuals are bootstrapped within age and value bands.
- **Retirement:** logistic regression on age-band and value-band indicators.
- **Accolades per simulated season** (trained on 2000-2026): All-Star (logistic), All-League tier (multinomial), MVP win (isotonic, drawn), title (isotonic, drawn, with its ring equity), MVP share, Finals MVP and All-Defense (isotonic in value).
- **Rookies** (first season 2026-27) are seeded from their current pace, scaled to 82 games and shrunk 50% toward the average rookie season.

Monte Carlo noise is negligible: five seeds give 32.7-32.9 expected HOFers.

---

## Benchmarks and their limits

- **Consensus top 100** (`data/reference/consensus_top100.csv`). The outlets that publish these lists block automated requests from the environment this was built in, so the file is a reconstruction anchored to what could be verified: Bleacher Report's 2025 top 20 and the NBA 75 roster, with ranks 21-100 at their typical placement across the major lists. A sensitivity test perturbs every consensus rank (SD 8 ranks) 20 times: on average 94% of our top 100 is unchanged. To use a strict average of downloaded lists, replace the CSV with the same two columns.
- **HOF inductees, finals, Finals MVPs, ABA Playoffs MVPs, playoff stats, 2025-26 awards:** Basketball-Reference, December 2026.

## Known blind spots

- **LeBron vs Jordan.** LeBron is #1, but Jordan is far closer to him (45.6 vs 39.3) than to Kareem at #3 (33.2). LeBron's edge is 22 All-Star games and the largest playoff resume ever. Jordan's per-season dominance (scoring titles, the perfect Finals record) is only partly visible through MVP share and Finals MVPs.
- **Karl Malone** (13th vs a consensus 24th) is the biggest playoff underperformer in the data, but the lists hold that against him harder than any measurable feature does.
- **Narrative and peak-only careers:** Bill Walton (151st in the ranking, though 99% for the Hall), Pete Maravich, Earl Monroe, Bernard King.
- **Defense in the ranking:** Rodman (176th). All-Defensive teams and DPOY voting lower the ranking fit, so they're in the HOF model only.
- **The 1950s and ABA** still sit high in the ranking (Schayes 32nd vs 77th, plus Mel Daniels, Connie Hawkins and others who aren't on the consensus list).
- **Derrick Rose** comes out at ~16% for the Hall despite the 33-for-33 MVP record: he has the thinnest résumé of any MVP. If he isn't inducted, the model is right where the MVP record alone would be wrong. The MVP flag stays heavy because every other MVP is in.
- **Klay Thompson** (57%) is the clearest case of a player the box score underrates: a lower-usage third option and a defender on a dynasty. Every attempt to capture that directly (titles as a top-3 player, all-time three-point rank, a 5+ All-Star threshold) failed to improve the fit, so the model stops at the evidence. See the changelog.
- **Early-era inductees with thin résumés** (Calvin Murphy, Dick Barnett, K.C. Jones and others) are misses on purpose: the model scores careers, and voters of that era were more lenient than its own numbers support.
- **Karl Malone** is a compiler. His statistical case overstates how he's viewed, and that's accepted in a model built on production.
- **Non-playing credentials:** Bill Bradley.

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

- `scripts/fetch_data.sh` downloads sumitrodatta's Basketball-Reference dataset from its GitHub mirror into `data/raw/`.
- `scripts/fetch_playoffs.py` rebuilds the playoff table (~90 requests, ~6 minutes, cached). Its output is committed, so you only need it to refresh the data.
- `run_pipeline.sh` builds everything in under a minute and refreshes `results/`.
- `scripts/sensitivity.py` runs the ablations, the rejected ideas, the consensus-noise test, the ABA-factor sweep and Monte Carlo stability.
- `scripts/derive_constants.py` re-derives the hand-entered constants (ABA factor, 1947-51 VORP conversion) and flags drift.
- Season constants live in `src/config.py`. Update `CURRENT_SEASON` each fall.
