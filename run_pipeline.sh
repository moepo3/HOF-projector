#!/usr/bin/env bash
# Full pipeline, in dependency order. Run from the project root.
set -euo pipefail
export PYTHONWARNINGS=ignore
python3 src/ingest.py        # raw CSVs + reference files -> data/hof.db
python3 src/value.py         # one value scale for every season since 1947
python3 src/features.py      # per-player career features
python3 src/aging_curve.py   # descriptive aging curves (plots)
python3 src/archetypes.py    # descriptive style archetypes
python3 scripts/build_consensus.py > /dev/null   # average the published lists -> ranking target
python3 src/greatness.py     # all-time ranking
python3 src/classifier.py    # HOF probabilities (+ projections for actives)
python3 src/backtest.py      # does the projection produce the right number of HOFers?
python3 src/evaluate.py      # scorecard -> data/processed/evaluation.json
python3 scripts/export_results.py   # curated copies -> results/ (tracked)
