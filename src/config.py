"""
config.py

Single source of truth for paths and season bookkeeping.

Season convention: a season is named by the year it ends (2026 = 2025-26),
matching Basketball-Reference and the raw CSVs.
"""

from pathlib import Path

ROOT          = Path(__file__).resolve().parent.parent
DATA_DIR      = ROOT / "data"
RAW_DIR       = DATA_DIR / "raw"
REF_DIR       = DATA_DIR / "reference"
PROCESSED_DIR = DATA_DIR / "processed"
DB_PATH       = DATA_DIR / "hof.db"

# The raw data was pulled in December 2026, a few weeks into the 2026-27 season.
# 2027 is therefore a partial season: its stats are real but incomplete and no
# end-of-season awards exist for it yet. Everything that needs a complete season
# (labels, accolades, projections' starting point) keys off LAST_COMPLETE_SEASON.
CURRENT_SEASON       = 2027
LAST_COMPLETE_SEASON = 2026

# A player is "active" if he has appeared in the current (2026-27) season.

# Naismith rules: a player becomes eligible once he has been retired for
# four full seasons.  For *training labels* we require more than bare
# eligibility: a player retired in 2021 has had exactly one ballot, and
# treating him as a confirmed "no" would mislabel anyone the committee simply
# hasn't got to yet.  Requiring 7 seasons since retirement gives every
# training player at least three ballots (classes 2024-2026 for a 2019
# retiree), which is when most eventual NBA-career inductees get in.  The cost
# is that the last few retirement classes only appear as out-of-sample
# predictions, which is fine.
HOF_ELIGIBILITY_GAP  = 4
TRAINING_DECIDED_GAP = 7

# Last season whose retirees are treated as "decided" for training.
LAST_DECIDED_RETIREMENT = LAST_COMPLETE_SEASON - TRAINING_DECIDED_GAP  # 2019

for d in (RAW_DIR, REF_DIR, PROCESSED_DIR):
    d.mkdir(parents=True, exist_ok=True)
