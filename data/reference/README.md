# Reference data

Benchmarks used by `src/evaluate.py`. Model inputs: `bbref_hof_inductees.csv` (HOF labels), `bbref_finals.csv` (titles and Finals MVPs; its ABA rows carry the official ABA Playoffs MVP, from each /playoffs/ABA_<YEAR>.html page), `bbref_playoffs_advanced.csv`, and the two `supplement_*` award files. The rest are benchmarks.

| File | Source | How it was obtained |
|---|---|---|
| `bbref_hof_inductees.csv` | Basketball-Reference, /awards/hof.html | Downloaded Dec 2026. Every inductee through the Class of 2026, with category and BBRef player id. |
| `bbref_hof_prob_active.csv` | Basketball-Reference, /leaders/hof_prob.html | Downloaded Dec 2026. BBRef's own HOF-probability model for active players. Used only as an outside sanity check on how many active players a model should call likely Hall of Famers. |
| `bbref_hof_prob_alltime.csv` | same page | Same, all-time table. |
| `bbref_playoffs_advanced.csv` | Basketball-Reference, /playoffs/<LG>_<YEAR>_advanced.html | Downloaded Dec 2026 by `scripts/fetch_playoffs.py`. Every playoff advanced line (games, minutes, PER, WS, BPM, VORP), BAA 1947-49, NBA 1950-2026, ABA 1968-76. Model input. |
| `nba75_team.csv` | Wikipedia, NBA 75th Anniversary Team | Downloaded Dec 2026. The 76 players named by the league's 2021 media/player/executive panel. Unranked. |
| `consensus_top100.csv` | Average of the three lists in `lists/`, built by `scripts/build_consensus.py` (columns: each list's rank, the mean, and how many lists rank him) | Generated; don't edit by hand. Method in the script's docstring and the main README. |
| `lists/simmons_pyramid_2010.csv` | Bill Simmons, *The Book of Basketball* (2009-10), via basketball-reference.com/awards/simmons_pyramid.html | 96 players, with BBRef ids. Votes only on careers finished by 2012; re-based for modern players. |
| `lists/sportsedtv_2026.csv` | SportsEdTV, "100 Greatest NBA Players of All Time" (Peak Supremacy Model, 2026) | Rank, name and the published 0-10 score. |
| `lists/reconstruction_2025.csv` | Stand-in for the mainstream 2020s lists (ESPN, Bleacher Report 2025, SLAM, The Athletic) | **Caveat:** those sites block automated requests, so this is a reconstruction, not a download. Anchored to Bleacher Report 2025's top 20 (confirmed via search) and the NBA 75 roster; ranks 21-100 are typical placements. It was the whole target in rounds 1-4. |

Because ranks below the top 20 are approximate, the evaluation leans on rank correlation and tier overlap (top 10 / 25 / 50 / 100), not exact rank matches.
