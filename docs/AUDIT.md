# Audit of the original model

This lists what was wrong with the pre-overhaul code (the `main` branch as of December 2026), why each problem mattered, and what replaced it. Items are ordered roughly by how much they distorted the output.

## Data errors

| # | Problem | Effect | Fix |
|---|---|---|---|
| 1 | Traded players had their `TOT` row **and** each per-team row loaded, so their stats were counted twice or three times. | Journeymen with mid-season trades had inflated career totals. | `ingest.py` keeps exactly one row per player-season-league (the `TOT`/`2TM`/`3TM` row when there is one). `validate()` asserts no duplicates. |
| 2 | Everything before 1973-74 had VORP = 0, because BPM didn't exist yet. | Bill Russell ranked #71. Wilt, Oscar, West, Pettit and early Kareem lost most or all of their value. | `value.py` imputes BPM for 1952-73 from box-score stats that were recorded then (grouped-CV R^2 = 0.91), then converts it to VORP with BBRef's own formula. 1947-51 (no minutes) uses WS / 2.41. |
| 3 | ABA seasons were excluded entirely. | Erving, Gilmore, Issel, Hawkins, Barry lost years of their careers. | ABA seasons are kept, discounted by a measured 0.80 (`scripts/derive_constants.py`). |
| 4 | HOF labels were matched by name with hand-typed ids, and several were wrong: `sabonni01` is Domantas Sabonis, not Arvydas; Petrovic, Marciulionis and Yao had mismatched ids. Only 126 inductees were matched. | Wrong positives and missing positives in the training labels. | Labels come from Basketball-Reference's HOF page with its own player ids (`data/reference/bbref_hof_inductees.csv`), through the Class of 2026. |
| 5 | The 2024 Finals MVP was listed as Jayson Tatum. | Wrong accolade. | Finals MVPs come from BBRef's finals table. A test pins the 2024 award to Jaylen Brown. |
| 6 | The champions/finals dictionary was hand-typed and stopped at 2024. | 2025 and 2026 champions had no rings. | Loaded from `data/reference/bbref_finals.csv` (BAA, NBA and ABA). |
| 7 | Code referenced a nonexistent `mp_per_game` column, so minutes-based logic silently fell back to defaults. | Minutes weighting didn't work. | Column names are checked against the data. |
| 8 | Player age was estimated as `20 + seasons played`. | Projections for anyone who entered the league at 19 or 22 used the wrong aging curve. | Real ages from the data. |
| 9 | `CURRENT_SEASON` was hard-coded to 2025. | The 2025-26 season and current rosters were invisible. | `config.py`: `CURRENT_SEASON = 2027` (the 2026-27 season in progress). |

## Methodology errors

| # | Problem | Effect | Fix |
|---|---|---|---|
| 10 | Training labels included players who retired too recently to have been considered for induction. | Recently retired future Hall of Famers were taught as "not HOF", which pulled every probability down (13.6 expected active HOFers, half the historical rate). | Training uses players whose last season was 2019 or earlier (seven years of eligibility runway) or who are already inducted. |
| 11 | Reported accuracy came from in-sample predictions. | 97% precision overstated how well the model generalises. | Every reported HOF metric uses 5-fold out-of-fold probabilities. |
| 12 | Hand-set thresholds and overrides: a `HOF_THRESHOLD` of 100, "backend score >= 280 means 100%", a 5% probability cap, and floors/ceilings picked by the helper scripts `find_thresholds.py`, `check_accolades.py` and `test_ring_quality.py`. | Output was partly hand-tuned and couldn't be defended. | Removed. Probabilities come straight from a logistic regression, and the helper scripts are deleted. |
| 13 | The README said the model used "no MVP", but MVP was a feature. | Documentation didn't match the code. | Rewritten README. The final HOF model doesn't use MVP share, the ranking model does, and both choices are explained there. |
| 14 | Active players were projected deterministically: start from their peak-7 VORP average, add the mean aging delta each year until a fixed retirement age (33/34/35 by size), and award one All-Star per projected season if final VORP > 2. | No uncertainty, everyone got the average path, retirement age was hand-picked, and the All-Star rule was arbitrary. | A Monte Carlo career projection (`projection.py`) with fitted value transitions, fitted retirement and fitted accolade models, backtested against the 1995, 2000 and 2005 active pools. |
| 15 | There was no benchmark for the all-time ranking. | There was no way to tell whether a change helped. | `evaluate.py` scores the ranking against a consensus top 100 and the NBA 75 team, and HOF output against the actual inductee count. |

## Removed files

- `check_accolades.py`, `find_thresholds.py`, `test_ring_quality.py`: tuned the hand-set thresholds in item 12.
- `src/scraper.py`, `src/player_index.py`: scraped sites that block automated requests. Not needed, because the dataset ships with ids.
- `src/constants.py`, `src/hof_players.py`: hand-typed champions, Finals MVPs and HOF ids (items 4-6), replaced by reference files.
- `src/schema.py`: superseded by `ingest.py`.
- A committed `__pycache__/*.pyc`, `*.egg-info`, `data/scrape.log`, and generated plots.

## Before / after

Round 1 numbers. For the current model see the README; for what changed since, `docs/CHANGELOG.md`.

| Metric | Original | Overhaul (round 1) |
|---|---|---|
| Spearman vs consensus top 100 | 0.742 | 0.912 |
| Top-10 overlap | 6 / 10 | 10 / 10 |
| Top-100 overlap | 82 | 85 |
| NBA 75 team inside our top 100 | 86.8% | 90.8% |
| Median absolute rank error | 15 | 6.5 |
| HOF recall (NBA-merit inductees) | 75.2% (in-sample) | 90.8% (out-of-fold) |
| HOF precision | 97.2% (in-sample) | 92.1% (out-of-fold) |
| Expected vs actual inductees | 116 vs 141 | 142.3 vs 142 |
| Expected HOFers among active players | 13.6 | 33.7 (history says ~29-34) |
| Bill Russell all-time rank | 71 | 4 |
