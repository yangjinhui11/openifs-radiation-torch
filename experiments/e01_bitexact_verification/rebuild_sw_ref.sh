#!/usr/bin/env bash
# rebuild_sw_ref.sh -- rebuild libsw_ref.so in the OpenIFS 48r1 default
# configuration.
#
# Two settings of the offline reference harness (offline_ref/fortran/) differed
# from the model, and both made solver-level comparisons look worse than the
# port is:
#
#  1. LRAYL was .FALSE. in sw_yoerad.F90 and sw_ref.F90, so SUSWN loaded the
#     constant Rayleigh coefficients ZRBY6 into RRAY.  suecrad.F90 sets
#     LRAYL = .TRUE. ("New Rayleigh formulation", no namelist override), which
#     loads the six-term polynomials ZRAY6; the torch port ships these
#     (sw_rray.npy).  Effect: clear-sky band fluxes differed by up to 2 %.
#  2. The YOERDU security constants (REPSC, REPSCQ, REPLOG, ...) and
#     YRERDI%REPCLC are plain module variables that suecrad.F90 and surdi.F90
#     set at run time; the harness never set them, so they stayed 0.  With
#     REPLOG = 0 the inverse Laplace step takes LOG(0) at the top boundary and
#     SWNI returned NaN there.
#
# The library shipped on 2026-07-13 is kept as libsw_ref_lrayl_false.so.
#
# Usage:  bash rebuild_sw_ref.sh   (on the server, from anywhere)
set -euo pipefail

SCRIPT_DIR=/home/qixiang/yangjinhui/openifs/physics_callpar/openifs_radiation_pytorch/offline_ref
FORTRAN_DIR="${SCRIPT_DIR}/fortran"
SW_BUILD="${FORTRAN_DIR}/sw_build"
BRIDGE_DIR=/home/qixiang/yangjinhui/nhpy_torch/build/openifs_ecrad_ref
SW_INCL=/home/qixiang/yangjinhui/openifs/build_sp/arpifs/interfaces/include
SW_OUT="${SCRIPT_DIR}/libsw_ref.so"
F="${FORTRAN_DIR}/sw_ref.F90"

cd "${SCRIPT_DIR}"
if [[ ! -f libsw_ref_lrayl_false.so ]]; then
  cp libsw_ref.so libsw_ref_lrayl_false.so
  echo "[rebuild] previous library saved as libsw_ref_lrayl_false.so"
fi
sed -i 's/LOGICAL :: LRAYL = \.FALSE\./LOGICAL :: LRAYL = .TRUE./' "${FORTRAN_DIR}/sw_yoerad.F90"
sed -i 's/LRAYL   = \.FALSE\./LRAYL   = .TRUE./' "$F"
if ! grep -q "REPLOG  = 1.0E-12" "$F"; then
  sed -i 's/^USE YOECLD   ,ONLY : TECLD$/USE YOECLD   ,ONLY : TECLD\nUSE YOERDU   ,ONLY : REPLOG, REPSC, REPSCA, REPSCO, REPSCQ, REPSCT, REPSCW/' "$F"
  sed -i 's|^      CALL SUSWN(YREF_SW, YREF_ML%YRERAD, 6, 6)$|      ! Radiation security constants as suecrad.F90 (lines 956-961) and\n      ! surdi.F90 (REPCLC) set them; YOERDU leaves them undefined.\n      REPSC  = 1.0E-04_JPRB\n      REPSCA = 1.0E-10_JPRB\n      REPSCO = 1.0E-12_JPRB\n      REPSCQ = 1.0E-12_JPRB\n      REPSCT = 1.0E-12_JPRB\n      REPSCW = 1.0E-12_JPRB\n      REPLOG = 1.0E-12_JPRB\n      YREF_ML%YRERDI%REPCLC = 1.0E-12_JPRB\n      CALL SUSWN(YREF_SW, YREF_ML%YRERAD, 6, 6)|' "$F"
fi
grep -n "LRAYL *=\|REPSC\|REPLOG\|REPCLC\|USE YOERDU" "$F" "${FORTRAN_DIR}/sw_yoerad.F90"

FF="-fPIC -J${SW_BUILD} -I${SW_BUILD} -I${BRIDGE_DIR} -I${BRIDGE_DIR}/intfb -I${SW_INCL} -cpp -DLITTLE_ENDIAN -fallow-argument-mismatch -fallow-invalid-boz -ffree-line-length-none -O2 -w -std=gnu"
gfortran ${FF} -c "${FORTRAN_DIR}/sw_yoerad.F90" -o "${SW_BUILD}/yoerad.o"
gfortran ${FF} -c "${FORTRAN_DIR}/sw_model_physics_radiation_mod.F90" -o "${SW_BUILD}/model_physics_radiation_mod.o"
gfortran ${FF} -c "$F" -o "${SW_BUILD}/sw_ref.o"
gfortran -shared -fPIC -o "${SW_OUT}" "${SW_BUILD}"/*.o -L"${SCRIPT_DIR}" -l:librad_ref.so -lgfortran
echo "[rebuild] linked ${SW_OUT}: $(nm -D "${SW_OUT}" | grep -c ' T rad_ref_sw') rad_ref_sw symbols"
