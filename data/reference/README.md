# Reference data

Benchmarks used by `src/evaluate.py`. Model inputs: `bbref_hof_inductees.csv` (HOF labels), `bbref_finals.csv` (titles and Finals MVPs; its ABA rows carry the official ABA Playoffs MVP, from each /playoffs/ABA_<YEAR>.html page), `bbref_playoffs_advanced.csv`, and the two `supplement_*` award files. The rest are benchmarks.

| File | Source | How it was obtained |
|---|---|---|
| `bbref_hof_inductees.csv` | Basketball-Reference, /awards/hof.html | Downloaded Dec 2026. Every inductee through the Class of 2026, with category and BBRef player id. |
| `bbref_hof_prob_active.csv` | Basketball-Reference, /leaders/hof_prob.html | Downloaded Dec 2026. BBRef's own HOF-probability model for active players. Used only as an outside sanity check on how many active players a model should call likely Hall of Famers. |
| `bbref_hof_prob_alltime.csv` | same page | Same, all-time table. |
| `bbref_playoffs_advanced.csv` | Basketball-Reference, /playoffs/<LG>_<YEAR>_advanced.html | Downloaded Dec 2026 by `scripts/fetch_playoffs.py`. Every playoff advanced line (games, minutes, PER, WS, BPM, VORP), BAA 1947-49, NBA 1950-2026, ABA 1968-76. Model input. |
| `nba75_team.csv` | Wikipedia, NBA 75th Anniversary Team | Downloaded Dec 2026. The 76 players named by the league's 2021 media/player/executive panel. Unranked. |
| `consensus_top100.csv` | Composite of published all-time top 100 lists (ESPN All-Time #NBArank, Bleacher Report 2025, SLAM, ESPN/Athletic NBA 75 rankings) | **Read this caveat.** The outlets' own pages could not be reached from the environment this was built in, so this list was assembled as a consensus reconstruction rather than a mechanical average of downloaded lists. It is anchored to things that were verified: Bleacher Report 2025's top 20 (confirmed via search) and the NBA 75 roster. Ranks 21-100 reflect the typical placement across those lists and are approximate. To replace it with a strict average, drop in a CSV with the same two columns; nothing else needs to change. |

Because ranks below the top 20 are approximate, the evaluation leans on rank correlation and tier overlap (top 10 / 25 / 50 / 100), not exact rank matches.
