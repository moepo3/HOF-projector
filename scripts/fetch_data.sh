#!/usr/bin/env bash
# Downloads the raw CSVs into data/raw/.
#
# The data is sumitrodatta's Basketball-Reference dataset, the same files
# published on Kaggle as "NBA/ABA/BAA Stats".  The author also publishes them
# on GitHub, which needs no Kaggle account or API key, so that is what this
# script uses.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
git clone --depth 1 https://github.com/sumitrodatta/bball-reference-datasets "$tmp/src"
mkdir -p data/raw
cp "$tmp/src/Data/"*.csv data/raw/
git -C "$tmp/src" log -1 --format="Fetched data snapshot from %cd (commit %h)"
rm -rf "$tmp"
