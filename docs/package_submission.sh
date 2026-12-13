#!/usr/bin/env bash
# Copy the code base (without virtualenvs, node_modules, build caches) into the Phase 2 and Phase 3 folders.
set -euo pipefail
cd "$(dirname "$0")/.."
for phase in "Phase 2 - Implementation" "Phase 3 - Final System"; do
  rm -rf "$phase/source_code"
  mkdir -p "$phase/source_code"
  rsync -a --exclude '.venv' --exclude 'node_modules' --exclude '.next' --exclude '__pycache__' \
        --exclude 'results/logs' code/ "$phase/source_code/"
  rm -rf "$phase/results" && cp -r code/results "$phase/results" && rm -rf "$phase/results/logs"
done
echo "source_code/ and results/ refreshed in the Phase 2 and Phase 3 folders"
