#!/usr/bin/env bash
# Build the ERA5 input file used by all ERA5-driven experiments of the paper.
#
# Inputs are ECMWF ERA5 analysis fields for 2024-01-01 00 UTC on 137 model
# levels: temperature and logarithm of surface pressure as spectral fields
# (T639), specific humidity, ozone, cloud fraction, liquid and ice cloud water
# content on the reduced Gaussian grid N320, and the land-sea mask.
#
# The fields are put on a regular latitude-longitude grid of 0.25 degree in
# latitude and 1 degree in longitude (360 x 720 = 259 200 points) with
# nearest-neighbour remapping.  Spectral fields are first transformed to the
# linear Gaussian grid (sp2gpl).
#
# Usage:  bash prepare_era5.sh <ERA5_GRIB_DIR> <output_dir>
# The GRIB directory must contain
#   ml_spec_00_YYYYMMDD.grib   (t, lnsp; spectral, one time step)
#   ml_grid_YYYYMMDD.grib      (q, o3, cc, clwc, ciwc; reduced Gaussian)
#   sl_00_YYYYMMDD.grib        (lsm)
# as obtained from the Copernicus Climate Data Store.
set -euo pipefail

SRC=${1:?ERA5 GRIB directory}
OUT=${2:?output directory}
mkdir -p "$OUT"
cd "$OUT"

cdo -f nc4 remapnn,r360x720 -sp2gpl -seltimestep,1 -selname,t,lnsp  "$SRC/ml_spec_00_20240101.grib" T_lnsp_r360x720.nc
cdo -f nc4 remapnn,r360x720 -seltimestep,1 -selname,q,o3,cc,clwc,ciwc "$SRC/ml_grid_20240101.grib" QG_r360x720.nc
cdo -f nc4 remapnn,r360x720 -selname,lsm "$SRC/sl_00_20240101.grib" LSM_r360x720.nc
cdo -O -f nc4 merge T_lnsp_r360x720.nc QG_r360x720.nc LSM_r360x720.nc era5_20240101_00_r360x720.nc
rm -f T_lnsp_r360x720.nc QG_r360x720.nc LSM_r360x720.nc
cdo infon era5_20240101_00_r360x720.nc
