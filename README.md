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
| | Precision | 97.2% (in-sample) | 92.1% | **91.5%** |
| | Brier score | 0.024 | 0.0083 | **0.0079** |
| | Expected vs actual inductees | 116 vs 141 | 142.3 vs 142 | **142.1 vs 142** |
| Is the active-player count reasonable? | Expected future HOFers among active players | 13.6 | 33.7 | **39.7** |
| | Active players at P >= 50% | 11 | 22 | **27** |

**The target for active players** comes from history. In 1985-2000, seasons whose players' careers are all decided, an average of **29.4** eventual (NBA-merit) Hall of Famers were active. Scaled per team to today's 30 teams, that's **33.6**. That's a floor: the 1985-2000 cohort is still collecting late inductions (Michael Cooper, retired 1990, got in in 2024). Basketball-Reference's own model gives 20.4, but it doesn't project careers forward, so it undercounts young players by design.

**Backtest of the projection:** freeze the data at the end of a past season, project everyone active, and compare with what happened.

| As of | Expected HOFers among actives | Actually inducted |
|---|---|---|
| 1995 | 25.0 | 25 |
| 2000 | 30.8 | 31 |
| 2005 | 29.9 (decided players only) | 28 |

Rounds 2-3, with the era term, ran 7-10% short on all three. Without it the backtest is within about 2 of the truth each time.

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

A logistic regression on `career_value, all_star, all_league_score, all_def_score, rings, ring_equity, finals_mvp, mvp_any`.

| Feature | Coefficient per SD |
|---|---|
| all_star | 2.22 |
| all_league_score | 1.07 |
| career_value | 0.89 |
| rings | 0.64 |
| finals_mvp | 0.50 |
| ring_equity | 0.48 |
| mvp_any | 0.40 |
| all_def_score | 0.28 |

**The Hall of Fame score.** The model's output is also given as a score where an empty career is 0 and **100 is a coin flip**. It's the model's log-odds rescaled, so it's a straight sum of points per accolade, the same for every player:

| Accolade | Points |
|---|---|
| MVP (ever won one) | 38.6 |
| Finals MVP | 23.3 |
| All-Star game | 12.1 |
| Best player on a champion (ring equity 0.3) | 11.7 |
| 1st-team All-NBA (2nd = half, 3rd = quarter) | 10.6 |
| Title | 7.6 |
| 1st-team All-Defense (2nd = half) | 3.6 |
| 10 wins of career value | 3.1 |

| Score | 50 | 80 | 90 | 100 | 110 | 120 | 130 | 150 |
|---|---|---|---|---|---|---|---|---|
| P(HOF), finished career | 1% | 15% | 30% | 50% | 70% | 85% | 93% | 99% |

For example, Derrick Rose: 38.6 (MVP) + 36.2 (3 All-Star games) + 15.1 (career value) + 10.6 (All-NBA) = 100.4. The scale has no ceiling (LeBron is around 780), because it's a sum, not a percentage. For active players, `hof_score` is the career so far and `proj_hof_score` is the expected final score. Their probability also reflects how uncertain the rest of the career is, so a projected 100 isn't exactly 50%. Negative career value earns 0 points, not negative, so no score drops below 0. The `pts_*` columns in the outputs hold each player's points by category.

- **Labels:** inductees from Basketball-Reference's HOF table through the Class of 2026. Fourteen inductees whose induction rests mainly on non-NBA careers (international, college or contributor credentials: Sabonis, Petrovic, Yao, Marciulionis, Divac, Kukoc, Sampson, Cooper, Clifton and others, each with a reason in `ingest.NON_NBA_MERIT_HOF`) are left out of training and scoring.
- **Training set:** players whose case is decided, meaning retired 2019 or earlier or already inducted, with 100+ games.
- **Why logistic regression:** out-of-fold, it matches gradient boosting on recall and beats it on precision and Brier, and it's calibrated by construction (142.1 expected vs 142 actual inductees).
- **`rings` (title count) next to `ring_equity`:** the ranking credits the best player on a champion, which is what `ring_equity` measures. Hall voters also credit being a core piece of a dynasty: every modern retiree with 5+ All-Star games and 2+ titles is in. With `ring_equity` alone, Klay Thompson's four titles counted for 0.36. Adding the plain count is the best variant on both scoring rules averaged over ten CV splits (Brier 0.0076 to 0.0073, log loss 0.0294 to 0.0285, measured in round 3 with the era term in).
- **No era term, and why.** Rounds 2-3 had a negative weight on mid-career year, explained as voters being more generous to early eras. That mixed up generosity with time. Inductees who retired in the 1950s-90s often got in 20-40 years later (a third of 1970s-80s inductees waited 30+ years). 2010s retirees have had at most 16 years, so the model was reading "not in yet" as "no". Given every era the same clock (inducted within 10/15/20/25 years of retiring), the era weight is +0.37 / +0.29 / +0.11 / -0.11: no early-era leniency, and modern borderline players actually get in faster. Without the term, the model is calibrated decade by decade (it expects about 6 more inductions from 2000s-2010s retirees, mostly Marion, Kemp and Jermaine O'Neal types). The backtest goes from 7-10% short to nearly exact. Out-of-fold Brier against today's labels gets worse (0.0069 to 0.0079), because today's labels count every pending case as a miss.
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

Monte Carlo noise is negligible: five seeds give 39.4-39.7 expected HOFers.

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
- **Derrick Rose** comes out at 51%: the 33-for-33 MVP record against the thinnest résumé of any MVP. A coin flip is the honest number. With the era term he was 16%, but only because the term marked down every modern player.
- **Borderline modern players moved up** once the era penalty went: Klay Thompson 92%, Jaylen Brown 92%, Kevin Love 80%, Andre Iguodala 78%, Al Horford 79%. Those are the model's honest reading of how earlier eras' voters treated the same résumés. If today's voters turn out to be stricter, these are the numbers that will be too high.
- **Early-era inductees with thin résumés** (Calvin Murphy, Dick Barnett, K.C. Jones and others) are misses on purpose: the model scores careers, and a few inductions from the 1950s-60s were more lenient than the numbers support (those decades run 1-2 inductees above the model).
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
