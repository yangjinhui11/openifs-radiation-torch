#!/bin/bash
# Run the shortwave kernel tests with their printed differences and summarise
# the largest |delta| per test file.  Usage: bash run_kernel_tests.sh out.log
PKG=/home/qixiang/yangjinhui/openifs/physics_callpar/openifs_radiation_pytorch
OUT=${1:-/tmp/kernel_tests.log}
cd "$PKG" || exit 1
export LD_LIBRARY_PATH="$PKG/offline_ref:${LD_LIBRARY_PATH}"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export OMP_NUM_THREADS=1
python3 -m pytest -p no:cacheprovider -q -s \
  tests/test_sw_ref_bitexact.py tests/test_swu_ref.py tests/test_swuvo3_ref.py \
  tests/test_swclr_ref.py tests/test_swr_ref.py tests/test_sw1s_ref.py tests/test_swni_ref.py \
  > "$OUT" 2>&1
echo "pytest exit=$?" >> "$OUT"
