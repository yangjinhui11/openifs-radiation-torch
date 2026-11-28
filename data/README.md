# Data: the ERA5 input

The experiments of the paper are driven by one ERA5 analysis field: 1 January 2024, 00 UTC, on the 137 model levels of ERA5. The input file is not part of the repository (the raw GRIB fields are several GB). It is built in two steps.

## 1. Download

From the Copernicus Climate Data Store (Hersbach et al., 2020), for 2024-01-01 00 UTC:

| CDS request | Variables | Representation | File name used below |
| --- | --- | --- | --- |
| model-level fields, instantaneous | temperature, logarithm of surface pressure | spectral (T639) | `ml_spec_00_20240101.grib` |
| model-level fields, instantaneous | specific humidity, ozone mass mixing ratio, total cloud cover, specific cloud liquid water content, specific cloud ice water content | reduced Gaussian grid (N320) | `ml_grid_20240101.grib` |
| single fields, instantaneous | land-sea mask | regular | `sl_00_20240101.grib` |

## 2. Regrid

```bash
bash experiments/e02_era5_fluxes/prepare_era5.sh <directory with the GRIB files> <output directory>
```

The script needs CDO. It puts the fields on a regular grid of 0.25° in latitude and 1° in longitude (720 by 360 points, 259,200 columns) with nearest-neighbour remapping; spectral fields are first transformed to the linear Gaussian grid. The result is

```
era5_20240101_00_r360x720.nc
```

with `t`, `lnsp`, `q`, `o3`, `cc`, `clwc`, `ciwc` on the 137 levels and `lsm`. Half-level pressures are computed from `lnsp` and the hybrid coefficients of the ERA5 product by `experiments/era5_common.py` (`load_era5`), which also computes the cosine of the solar zenith angle of every grid point and the saturation specific humidity.

## 3. Path

`experiments/era5_common.py` reads the file named in `ERA5_NC_DEFAULT`; set it to the location of your copy. The experiment scripts accept the path as their first argument where noted.

The scripts `gen_data.py`, `global_sw.npz` and `era5_real.npz` described in earlier versions of this file belong to the first submission and are no longer used.
