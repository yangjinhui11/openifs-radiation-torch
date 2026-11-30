#!/usr/bin/env bash
# run_all_v2.sh -- regenerate every result of the revised manuscript on the server.
#
# Three independent chains run in the background on three GPUs; each step logs
# to $RAD_OUT/chain_<name>_v2.log.  Run after uploading the experiment scripts:
#   bash run_all_v2.sh                 # all chains
#   bash run_all_v2.sh profiles clouds # only the named chains
# When all three have finished:  cd $W && python3 plot_all_v2.py
set -u
PKG=/home/qixiang/yangjinhui/openifs/physics_callpar/openifs_radiation_pytorch
W=/data/yangjinhui/era5_rad_cache/paper_work/experiments
R=/data/yangjinhui/era5_rad_cache/results
export RAD_ROOT=$PKG RAD_OUT=$R LD_LIBRARY_PATH=$PKG/offline_ref
mkdir -p "$R"

want() {                                   # no argument: all chains; else only the named ones
  local c; [[ $# -eq 0 ]] && return 0
  for c in "$@"; do [[ "$c" == "$NAME" ]] && return 0; done
  return 1
}
chain() {                                   # chain <name> <gpu> <shell commands>
  local name=$1 gpu=$2; shift 2
  ( setsid nohup bash -c "cd $W; export CUDA_VISIBLE_DEVICES=$gpu; $*" > "$R/chain_${name}_v2.log" 2>&1 < /dev/null & )
  echo "launched chain $name on GPU $gpu -> $R/chain_${name}_v2.log"
}

NAME=profiles; if want "$@"; then
chain profiles 4 "(cd $W/e02_era5_fluxes && python3 -u gen_fig1_profiles.py) \
  && (cd $W/e02_era5_fluxes && python3 -u gen_fig2_verification.py) \
  && (cd $W/e02_era5_fluxes && python3 -u gen_global_sw.py) \
  && (cd $W/e03_gradient_sensitivity && python3 -u gen_gradient_data_v2.py) \
  && (cd $W/e03_gradient_sensitivity && python3 -u gen_lw_verification_v2.py) \
  && (cd $W/calibration && python3 -u run_calibration_v2.py 1) \
  && (cd $W/calibration && python3 -u run_calibration_v2.py 2)"
fi
NAME=gradients; if want "$@"; then
# the benchmark goes first, while GPU 5 (an A100 of 80 GB) carries nothing else;
# the global gradients run in batches of 8192 columns (about 50 GB), the default 4096 fits a 40 GB card
chain gradients 5 "(cd $W/perf_benchmark && python3 -u benchmark_perf_v2.py) \
  && (cd $W/e03_gradient_sensitivity && GRAD_BATCH=8192 python3 -u gen_global_gradients_v2.py) \
  && (cd $W/calibration && python3 -u run_calibration_v2.py 3)"
fi
NAME=clouds; if want "$@"; then
chain clouds 6 "(cd $W/fig4_global_gradients && python3 -u gen_cloudy_global.py) \
  && (cd $W/e01_bitexact_verification && python3 -u validate_sw_bands_era5.py) \
  && (cd $W/e01_bitexact_verification && python3 -u validate_sw_global.py) \
  && (cd $W/e01_bitexact_verification && python3 -u validate_lw_era5.py)"
fi
