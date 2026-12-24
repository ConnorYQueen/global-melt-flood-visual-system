#!/usr/bin/env bash
# Fetch inputs (about 3 GB) into model/work. Run from anywhere: bash model/0_download.sh
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p work && cd work; mkdir -p oggm wc be lss pop val gem riv dem out
g(){ [ -s "$1" ] || curl -fL --retry 3 -o "$1" "$2"; }
O=https://cluster.klima.uni-bremen.de/~oggm
g oggm/hug.hdf $O/geodetic_ref_mb/hugonnet_2021_ds_rgi60_pergla_rates_10_20_worldwide_filled.hdf
g oggm/rgi.h5 $O/rgi/rgi62_stats.h5
for v in bio elev tavg prec; do g wc/$v.zip https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_5m_$v.zip; mkdir -p wc/$v; unzip -qo wc/$v.zip -d wc/$v; done
g be/be.nc https://berkeley-earth-temperature.s3.us-west-1.amazonaws.com/Global/Gridded/Land_and_Ocean_LatLong1.nc
g lss/lss.tif https://gpm.nasa.gov/sites/default/files/downloads/global-landslide-susceptibility-map-2-27-23.tif
g pop/wp.tif https://data.worldpop.org/GIS/Population/Global_2000_2020/2020/0_Mosaicked/ppp_2020_1km_Aggregated.tif
Z=https://zenodo.org/api/records
g gem/pga.zip $Z/8409647/files/GEM-GSHM_PGA-475y-rock_v2023.zip/content; mkdir -p gem/pga; unzip -qo gem/pga.zip -d gem/pga
g val/hma.xlsx "$Z/10458200/files/Paper1_Rock_ice%20avalanches%20inventory%20in%20HMA.xlsx/content"
g val/glba.zip $Z/6510034/files/GLBA_RAinventory_1984-2020.zip/content; mkdir -p val/glba; unzip -qo val/glba.zip -d val/glba
g val/glofs.rds $Z/14547989/files/all_glofs_tibble.RDS/content
g val/GF_glacier_breakoff_database.xlsx $Z/19477908/files/glacier_breakoff_database.xlsx/content
for r in as si eu na ar sa au af; do g riv/$r.zip https://data.hydrosheds.org/file/HydroRIVERS/HydroRIVERS_v10_${r}_shp.zip; mkdir -p riv/$r; unzip -qoj riv/$r.zip '*.shp' '*.shx' '*.dbf' '*.prj' -d riv/$r; done
python3 ../0_prepare.py
