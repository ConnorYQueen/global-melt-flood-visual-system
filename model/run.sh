#!/usr/bin/env bash
# Rebuild every layer after 0_download.sh. Needs about 8 GB of memory.
set -euo pipefail
cd "$(dirname "$0")/work"
for s in 1_terrain 2_climate 3_index_and_routing 4_weights_and_ranges 5_validation 6_corridors 7_textures; do echo "== $s"; python3 ../$s.py; done
