#!/usr/bin/env bash
# Fitted model, runout, locations and future scenarios. Run ../run.sh first. Needs about 8 GB of memory.
set -euo pipefail
cd "$(dirname "$0")/../work"; mkdir -p ../site_out
for s in 1_physics 2_geology 3_multilevel 4_runout_fit 5_locations 6_glaciers 7_future 8_audit 9_page_data; do echo "== $s"; python3 ../v2/$s.py; done
echo "Copy model/site_out/*.png, *.json, *.js and terrain/ into assets/, and downloads/ into downloads/"
