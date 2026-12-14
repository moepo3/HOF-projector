# Changelog

Each round lists what changed, why, and what it did to the scorecard. All metrics are out-of-fold unless noted. Rejected ideas are listed with their numbers, so nobody has to re-test them blind.

## Round 5: a real averaged target, and SportsEdTV's model as a source of features (December 2026)

### The target

The ranking's target was a single reconstructed list (the mainstream outlets block automated requests). It is now the average of three lists (`scripts/build_consensus.py`, `data/reference/lists/`):

- **Bill Simmons' pyramid** (2009-10, 96 players), from Basketball-Reference.
- **SportsEdTV's Peak Supremacy Model** (2026).
- **The round 1-4 reconstruction**, as the stand-in for ESPN / Bleacher Report / SLAM / The Athletic.

Each list gets one vote; a player's position is his mean rank over the lists that could judge him, with a left-off player counted 15 places past the list's end. Simmons votes only on careers finished by 2012, and modern players are slotted into his order where the other lists put them.

**How much the lists agree:** each matches the average of the other two at 0.777 (SportsEdTV), 0.816 (reconstruction) and 0.869 (Simmons). That's the realistic ceiling for any model.

### SportsEdTV's categories, tested as features

Their formula scores peak dominance (45%), all-around/analytics (25%), opportunity-adjusted titles (15%), longevity (10%) and cultural impact (5%) by editor judgment. Each measurable piece was built from the data and tested against the new target (12 paired fold splits where noted):

| Their idea | Our measure | Result |
|---|---|---|
| Postseason dominance (part of "peak") | Total playoff win shares (`po_ws`) | **Adopted.** Spearman 0.848 to 0.859, better on 12 of 12 splits; top-25 and top-100 overlap unchanged. |
| All-around / analytics profile | Career BPM, shrunk toward replacement for short careers | Rejected. +0.009 more Spearman, but top-25 overlap 0.90 to 0.87 on 12 of 12 splits. |
| Peak dominance | Best 1/3/5 seasons of production | Rejected. Negative weight once MVP voting and All-NBA are in. |
| Dominance relative to contemporaries | Seasons as his league's top-1 / top-5 / top-10 player by value | Rejected. Negative weights; MVP share already is this. |
| Longevity of quality | Seasons at a top-50 level | Rejected. Negative weight, fit down. |
| Opportunity-adjusted titles | Ring equity (already in) plus the expected-titles penalty | Penalty still rejected: weight now -0.29 (right direction), but +0.001 Spearman is noise. |
| Cultural impact | none | Not measurable from this data. |

### Also tested

- **Playoff win shares in the HOF model:** better fit (10-split log loss 0.0309 to 0.0296) but a *negative* weight, docking role players on many deep runs. Rejected as an indefensible proxy.
- **Era-weighted All-Stars** against the new target: Spearman 0.873 (better) but top-25 overlap 0.84 (worse). Still rejected.

### Effect

| | Round 4 (old target) | Round 5 (averaged target) |
|---|---|---|
| Spearman, out-of-fold | 0.922 (vs old target) | 0.865 |
| Top 10 / 25 / 50 / 100 overlap | 10 / 23 / 44 / 83 | 9 / 23 / 46 / 88 |
| NBA 75 in our top 100 | 89.5% | 88.2% |
| Consensus-noise test, top 100 unchanged | 94% | 96% |

The Spearman numbers aren't comparable across targets: the new one is three lists that disagree with each other. Against it, the round 4 model scores about 0.85. Players who moved: Walton 151st to 124th, Rodman 176th to 154th, Malone stays 13th, Harden up to 21st (consensus 40th), Finals MVP now worth 3.4 All-Star selections (was 1.7).

The noise test's whole-list rank correlation was measured over ~5,000 players, most of them fringe players whose order is noise. It now uses the ~480-player ranked pool (0.98+ in every run). The career-value weight is the one that moves between refits, because playoff win shares carry much of the same information.

## Round 4b: a readable Hall of Fame score (December 2026)

Added `hof_score`, `proj_hof_score` and `pts_*` columns: the HOF model's log-odds rescaled so an empty career is 0 and a coin flip is 100. Nothing about the model changed. The scale is linear in log-odds, so every accolade is worth fixed points for everyone and the points add up to the score (MVP 38.6, Finals MVP 23.3, All-Star game 12.1, title 7.6; full table in the README). For a finished career the score maps one-to-one to the probability.

## Round 4: the era term was measuring time, not voters (December 2026)

Prompted by a question: old players have had decades for their cases to close, while recent retirees haven't. Is the "lenient early voters" effect just that?

### What the data says

- **Late inductions are common for every era that's had time for them.** Share of inductees who got in 20+ years after retiring: 1950s 64%, 1960s 44%, 1970s 37%, 1980s 35%, 1990s 26%. 2000s and 2010s retirees haven't had 20 years yet, so their share is 0 by construction.
- **On a fixed clock, the early-era advantage disappears.** Refit with the label "inducted within K years of retiring" (only players retired K+ years ago):

| Label | Era weight per SD |
|---|---|
| Eventually inducted, as of today | -0.92 |
| Within 10 years | +0.37 |
| Within 15 years | +0.29 |
| Within 20 years | +0.11 |
| Within 25 years | -0.11 |

  Given the same amount of time, early players weren't inducted more often. Modern borderline players get in faster. (One caveat in the other direction: the Hall only opened in 1959, which mechanically lengthens 1950s waits.)
- **Without the term, the model is calibrated decade by decade.** Expected vs actual inductees by retirement decade (5x repeated out-of-fold): 1970s 27.8 vs 30, 1980s 24.2 vs 26, 1990s 19.6 vs 19, 2000s 20.6 vs 17, 2010s 22.1 vs 20. The roughly 6 "extra" for 2000s-2010s retirees are pending cases (Shawn Marion, Shawn Kemp, Jermaine O'Neal, Horace Grant). The 1950s-60s run 1-2 above the model, a small real early-era bump.
- **Flattening the era term after an early cutoff (1965-1985) instead of removing it** changes almost nothing for active players (37.6-39.3 expected). The penalty on modern players came from carrying the slope to the present.

### Changed

| Change | Effect |
|---|---|
| `era` removed from the HOF model (`era_cap` / `add_era` kept for the comparison in `scripts/sensitivity.py`, `test_era_fixed_horizon`) | Backtest: 1995 23.2 to 25.0 (actual 25), 2000 28.0 to 30.8 (31), 2005 26.1 to 29.9 (28). Active expected HOFers 32.9 to 39.7. Out-of-fold Brier against today's labels 0.0069 to 0.0079, and precision 0.929 to 0.915: those labels score every pending case as a miss, which is the bias being removed. |

### Players who moved

Klay Thompson 57% to 92%, Jaylen Brown 56% to 92%, DeMar DeRozan 54% to 83%, Kevin Love 47% to 80%, Andre Iguodala 44% to 78%, Derrick Rose 16% to 51%. Robert Horry 45% to 70% out-of-fold, Horace Grant 75% to 81%.

Rose and Iguodala are the uncomfortable ones. The model has no era term to hold them down now, so their numbers say how earlier voters treated an MVP with a thin résumé, and a Finals MVP with four titles. If modern voters really are stricter, these are where it will show, and the model can't know that yet: no modern borderline case has had 25 years to close.

Also tried and not adopted: weighting recent not-yet-inducted retirees as partly pending, using the 1975-95 wait distribution. It's more principled on paper but assumes future committees catch up at the old rate. It pushed Horry to 73% and Grant to 88%, and active expected to 41.9.

### Scorecard

| | Round 3 | Round 4 |
|---|---|---|
| HOF recall / precision (vs today's labels) | 0.915 / 0.929 | 0.915 / 0.915 |
| HOF Brier (vs today's labels) | 0.0069 | 0.0079 |
| Backtest 1995 / 2000 / 2005 (expected vs actual) | 23.2/25, 28.0/31, 26.1/28 | 25.0/25, 30.8/31, 29.9/28 |
| Active expected HOFers (at >= 50%) | 32.9 (25) | 39.7 (27) |

## Round 3: titles as a core piece (December 2026)

Prompted by Klay Thompson at 45%: four titles as a core piece of a dynasty, five All-Star games, third in career threes, and a defender whose box score is held down by playing next to Curry and Durant.

### What the data says about him

- Modern retirees with 5+ All-Star games: 14 of 16 inducted. With 5+ All-Star games **and** 2+ titles: all of them.
- Klay's career value (53) is the lowest of that group. That's the sacrifice showing up in the stats.
- Four titles gave him a `ring_equity` of only 0.36, because it pays per title by his share of team value, which was small next to Curry and Durant.

### Added

| Change | Why | Effect |
|---|---|---|
| `rings` (title count) in the HOF model, next to `ring_equity` | Voters credit being part of a dynasty, not just being its best player. `ring_equity` stays for the best-player credit, and stays in the ranking, which doesn't change. | Best variant on both scoring rules averaged over ten repeated CV splits: log loss 0.0294 to 0.0285, Brier 0.0076 to 0.0073. Single split: recall 0.908 to 0.915, precision 0.949 to 0.929 (Brier equal at three decimals). Klay 45% to 57%. Robert Horry (7 titles) 45% out-of-fold, Iguodala 44%, Horace Grant 75% (a new false positive). |
| Titles drawn in the career simulation | So simulated careers carry a title count, not just ring equity. | Active expected HOFers 32.2 to 32.9 (historical 29-34). |

### Tested and rejected

All in `scripts/sensitivity.py` (`results/sensitivity_hof_ablation.csv`, with Klay's career-to-date probability under each variant).

| Idea | Result | Why it was rejected |
|---|---|---|
| Core rings: titles as one of the champion's top 3 by playoff minutes (Klay: 4) | No gain; weight near zero; Klay goes down. | Once the title count is in, the minutes split adds nothing voters seem to use. |
| All-time leaderboard position at retirement (pts, reb, ast, stl, blk, 3PM top-20) | No gain in Brier; Klay goes down. | Leaderboard compilers who aren't in (and early players high on short lists) offset Klay's 3PM rank. |
| 5+ All-Star threshold flag | Klay to 67%, but worse than title count alone over ten CV splits (log loss 0.0288 vs 0.0285). | It reads well for Klay but doesn't generalize better. Adopting it would be tuning for one player. |
| Square-root career value | No gain. | |

### Accepted as known misses

- **Derrick Rose** (~16%). The MVP flag stays heavy because every other MVP is in. If he isn't inducted, the model is right where the flag alone would be wrong.
- **Early-era inductees with thin résumés** (Calvin Murphy, Dick Barnett, Guy Rodgers, K.C. Jones). The era term already says voters of that time were lenient; the model doesn't chase those picks.
- **Karl Malone** ranks above his reputation as a compiler. Production models reward that.

### Scorecard

| | Round 2 | Round 3 |
|---|---|---|
| Ranking | unchanged | unchanged |
| HOF recall / precision | 0.908 / 0.949 | 0.915 / 0.929 |
| HOF Brier (single split / 10-split mean) | 0.0073 / 0.0076 | 0.0069 / 0.0073 |
| HOF false positives (P >= 50%, not inducted) | 7 | 10 |
| Active expected HOFers | 32.2 | 32.9 |
| Backtest 1995 / 2000 / 2005 (expected vs actual) | 23.4/25, 27.9/31, 25.8/28 | 23.2/25, 28.0/31, 27.5/28 |

## Round 2: playoffs, Finals MVP, era (December 2026)

Prompted by four problems with round 1's output:
- long-career "compilers" ranked high (Karl Malone 11th vs a consensus 24th)
- LeBron far ahead of Jordan
- Bill Walton and Dennis Rodman far too low
- a wrong explanation for the HOF model's era term

### Added

| Change | Why | Effect |
|---|---|---|
| Playoff stats for every postseason 1947-2026 (`scripts/fetch_playoffs.py`, `data/reference/bbref_playoffs_advanced.csv`) | The original data is regular season only, so the models couldn't tell a player who rose in the playoffs from one who shrank. | Enables `po_ws_excess` (below). |
| `po_ws_excess` in the ranking | Playoff WS/48 vs his own regular-season rate, centred on each postseason, times minutes. Measured in wins. | Spearman +0.005 on its own. Malone is the most negative in history (-6.6), LeBron the most positive (+6.9). |
| `finals_mvp` in the ranking and HOF model | It's one of the most important individual honours, and it's the only direct measure of playoff peak. | Ranking Spearman +0.005 on its own. Walton 172nd to 151st; Iguodala 195th to ~146th (not top 100, not a Hall of Famer). Neutral in the HOF model. |
| Official ABA Playoffs MVPs 1968-76 (added to `bbref_finals.csv`) | The ABA's equivalent of Finals MVP. | Erving, Gilmore, McGinnis, Hawkins and others get credit, at the 0.8 ABA discount. |
| Retroactive Finals MVPs for the 22 titles before 1969, at 0.6 credit | Otherwise Russell's 11 titles and Mikan's 5 earn none because the award didn't exist yet. The rule (the champion's top player by playoff win shares) matches the official award 60% of the time in 1969-2026, so it gets 0.6 of a vote. | Without it, adding Finals MVP dropped Russell from 4th to 8th. With full credit (1.0), Frank Ramsey-type picks diluted the signal. 0, 0.4, 0.6 and 1.0 were all within 0.005 Spearman; 0.6 was chosen because it's the measured accuracy, not because it scored best. |
| NDCG pair weighting in the ranking fit | Lists are read from the top; ordering #1 vs #5 matters more than #81 vs #85. | Spearman 0.926 to 0.928 at the time it was added. Jordan sits much closer to LeBron (score 39.3 vs 45.6) than to Kareem at #3 (33.2). The consensus-noise test got a bit more sensitive (94% of the top 100 unchanged, from 98%), as expected when the top ranks carry more weight. |
| `era` (capped mid-career year) replaces `league_teams` in the HOF model | Round 1's explanation ("All-Stars are worth less in a bigger league") was backwards: a 1960 All-Star was a top-27% rotation player, a 2020 one top-7%. The real effect is that Hall voters were more generous to early eras: with 3-4 All-Star games, 55% of pre-1970 retirees were inducted vs 6% of 2001-19 retirees. Mid-career year is the honest variable, capped at the latest era with inducted players so it never extrapolates. | Precision 0.942 to 0.949, Brier 0.008 to 0.007 vs the league-size version. |
| `mvp_any` in the HOF model | All 33 decided MVP winners are in the Hall. | A wash on metrics (recall 0.930 without it, 0.908 with it; precision and Brier the same). Kept on that 33-for-33 record. Walton 68% to 99%, Derrick Rose 1% to ~20% (still a known miss). |
| `all_def_score` in the HOF model | All-Defensive teams are how voters see defense. | Best Brier of any variant (0.0076 to 0.0073), precision 0.935 to 0.949. Rodman 61% to 93%; Robert Horry and Shawn Marion drop below 50%. |
| MVP wins, Finals MVP and All-Defense in the career simulation | So active players' projected careers have the same features as the model. | Active expected HOFers 33.7 to 32.2 (historical range 29-34). |

### Tested and rejected

All of these are re-runnable in `scripts/sensitivity.py` (`results/sensitivity_rejected_ideas.csv`, `sensitivity_ranking_ablation.csv`, `sensitivity_hof_ablation.csv`).

| Idea | Result | Why it was rejected |
|---|---|---|
| Expected-titles penalty: sum of (his share of team value) x P(title given team SRS). Dings stars on strong teams that didn't win. | Learned weight about zero once playoff performance is in; Spearman 0.922 to 0.921. Malone stays 13th. | His Jazz were rarely title favourites by SRS (0.42 expected titles), so the penalty is small. The lists punish playing worse in the playoffs, which `po_ws_excess` already measures. |
| Era-weighted All-Star / All-NBA in the ranking ((teams/30)^alpha per selection) | Spearman 0.922 to 0.913 (alpha 0.5). Schayes 32nd to 43rd, but Malone and Chris Paul move up. | The consensus doesn't discount early All-Star selections as much as their selectivity suggests. |
| Rebounding dominance (rebounds per 75 relative to each season's league median) | Rodman 176th to 118th, but Andre Drummond 311th to 155th and Dwight Howard into the top 35; Spearman to 0.915. | Doesn't distort the 1960s (Russell and Wilt ~2.2x the median); the problem is modern rebounding specialists. |
| All-Defense / DPOY share in the ranking | Spearman down (0.917 / 0.906). | The lists don't reward defensive honours broadly. Kept in the HOF model, where they help. |
| Peak seasons (best 1/3/5 seasons) | Fitted weight zero or negative given accolades. | All-NBA and MVP voting already are the peak measure. |
| Square-root or log career value | Spearman down slightly. | The lists don't discount longevity; they discount specific players' playoff records. |
| Playoff stats in the HOF model (`po_ws`, `po_ws_excess`) | No gain. | Voters reward titles and Finals MVPs, which are already in. |

### Scorecard

| | Round 1 | Round 2 |
|---|---|---|
| Ranking Spearman (out-of-fold) | 0.909 | 0.922 |
| Top 10 / 25 / 50 / 100 overlap (in-sample) | 10 / 23 / 46 / 85 | 10 / 23 / 44 / 83 |
| NBA 75 in our top 100 | 90.8% | 89.5% |
| Median absolute rank error | 6.5 | 6 |
| HOF recall / precision | 0.908 / 0.921 | 0.908 / 0.949 |
| HOF Brier | 0.0083 | 0.0073 |
| HOF false positives (P >= 50%, not inducted) | 11 | 7 |
| Active expected HOFers | 33.7 | 32.2 |

The ranking's top-100 overlap went down by two. Rank correlation over the whole list improved, but four non-consensus players moved into the bottom of the top 100 on playoff MVP credit (Zelmo Beaty, Roger Brown, Cliff Hagan, Joe Dumars). Scores in the 90-110 range are nearly tied, so that edge of the list is noisy.

## Round 1: overhaul of the original model

See `docs/AUDIT.md`.
