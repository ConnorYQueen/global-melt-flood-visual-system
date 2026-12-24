#!/usr/bin/env bash
# Extra inputs for the fitted model. Run ../0_download.sh first. Work happens in model/work.
set -euo pipefail
cd "$(dirname "$0")/../work"; mkdir -p geo dem10 og val
# GeoNames (CC BY 4.0): peaks, glaciers and settlements
curl -L -o geo/all.zip https://download.geonames.org/export/dump/allCountries.zip
unzip -p geo/all.zip allCountries.txt | awk -F'\t' '($7=="T"&&($8=="MT"||$8=="PK"||$8=="MTS"||$8=="VLC"))||($7=="H"&&$8=="GLCR")||($7=="P")' | cut -f2,3,5,6,7,8,9,15,16,17 > geo/gn.tsv
# GEM active faults
curl -L -o geo/faults.geojson https://raw.githubusercontent.com/GEMScienceTools/gem-global-active-faults/master/geojson/gem_active_faults_harmonized.geojson
# OGGM regional glacier area, CMIP6
C=https://cluster.klima.uni-bremen.de/~oggm/oggm-standard-projections/oggm-standard-projections-csv-files/1.6.1/common_running_2100
for r in $(seq -w 1 19); do for s in ssp126 ssp245 ssp585; do curl -s -o og/${r}_$s.csv $C/area/CMIP6/2100/RGI$r/$s.csv; done; done
cat <<'T'
Place these by hand, from the sources in CITATIONS.md:
  geo/glim (GLiM geodatabase), geo/eq.csv (USGS catalogue, M5.8+), geo/rgi/<region>/ (RGI 6.2 outlines),
  val/GF_glacier_breakoff_database.xlsx, val/hma.xlsx, val/glba/ (failure inventories)
Zoom-10 elevation tiles are fetched as needed by lib.py; 1_physics.py uses the zoom-7 set.
T
