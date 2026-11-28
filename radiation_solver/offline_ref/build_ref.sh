#!/usr/bin/env bash
# build_ref.sh -- compile the standalone OpenIFS radiation reference harness.
#
# Produces ``librad_ref.so`` next to this script. The library is a BIND(C)
# wrapper around the verbatim OpenIFS ``phys_radi/`` RRTMG-LW kernels. We
# reuse the already-built object files from the EcRad bridge
# (nhpy_torch/build/openifs_ecrad_ref/) which compile the full upstream
# kernel chain with the required stubs.
#
# Usage
# -----
#   ./build_ref.sh                 # release build, ./librad_ref.so
#   ./build_ref.sh debug           # -O0 -g -fcheck=all -fbacktrace
#   ./build_ref.sh clean           # remove build artefacts
#   FC=gfortran-13 ./build_ref.sh  # pick a different compiler

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FORTRAN_DIR="${SCRIPT_DIR}/fortran"
SRC="${FORTRAN_DIR}/rad_ref.F90"
OUT="${SCRIPT_DIR}/librad_ref.so"
BRIDGE_DIR="/home/qixiang/yangjinhui/nhpy_torch/build/openifs_ecrad_ref"
# Upstream OpenIFS source tree (allow override; default is the checked-out 48r1 tree).
OIFS_SRC_DEFAULT="$(cd "${SCRIPT_DIR}/../../.." && pwd)/openifs-48r1/ifs-source"
OIFS_SRC="${OIFS_SRC:-${OIFS_SRC_DEFAULT}}"
ECRT_SRC="${OIFS_SRC}/arpifs/phys_radi/rrtm_ecrt_140gp.F90"
ECRT_OBJ="${FORTRAN_DIR}/rrtm_ecrt_140gp.o"
GASABS_SRC="${OIFS_SRC}/arpifs/phys_radi/rrtm_gasabs1a_140gp.F90"
GASABS_OBJ="${FORTRAN_DIR}/rrtm_gasabs1a_140gp.o"
RTRN1A_SRC="${OIFS_SRC}/arpifs/phys_radi/rrtm_rtrn1a_140gp.F90"
RTRN1A_OBJ="${FORTRAN_DIR}/rrtm_rtrn1a_140gp.o"

: "${FC:=gfortran}"
FFLAGS_COMMON="-fPIC -shared -std=gnu -fno-align-commons -J${FORTRAN_DIR} -I${FORTRAN_DIR} -I${BRIDGE_DIR} -I${BRIDGE_DIR}/intfb -cpp -DLITTLE_ENDIAN -fallow-argument-mismatch -fallow-invalid-boz -I/usr/include -ffree-line-length-none"
FFLAGS_RELEASE="${FFLAGS_COMMON} -O2"
FFLAGS_DEBUG="${FFLAGS_COMMON} -O0 -g -fcheck=all -fbacktrace -Wall -Wextra -ffree-line-length-none"
# Bridge links against NetCDF for its own radiation_setup code; the kernels
# we use do not require it, but keeping the libs prevents unresolved externals
# from bridge objects that pull in radiation_setup.
LIBS="-lnetcdff -lnetcdf"

mode="${1:-release}"
case "${mode}" in
  release) FFLAGS="${FFLAGS_RELEASE}" ;;
  debug)   FFLAGS="${FFLAGS_DEBUG}" ;;
  clean)
    echo "[build_ref] removing build artefacts"
    rm -f "${OUT}" "${FORTRAN_DIR}"/*.mod "${FORTRAN_DIR}"/*.o
    exit 0
    ;;
  *)
    echo "usage: $0 [release|debug|clean]" >&2
    exit 2
    ;;
esac

if [[ ! -f "${SRC}" ]]; then
  echo "[build_ref] error: source not found at ${SRC}" >&2
  exit 1
fi

if [[ ! -d "${BRIDGE_DIR}" ]]; then
  echo "[build_ref] error: bridge object directory not found at ${BRIDGE_DIR}" >&2
  exit 1
fi

if [[ ! -f "${ECRT_SRC}" ]]; then
  echo "[build_ref] error: upstream ECRT source not found at ${ECRT_SRC}" >&2
  exit 1
fi

if [[ ! -f "${GASABS_SRC}" ]]; then
  echo "[build_ref] error: upstream GASABS source not found at ${GASABS_SRC}" >&2
  exit 1
fi

if [[ ! -f "${RTRN1A_SRC}" ]]; then
  echo "[build_ref] error: upstream RTRN1A source not found at ${RTRN1A_SRC}" >&2
  exit 1
fi

TAUMOL1_SRC="${OIFS_SRC}/arpifs/phys_radi/rrtm_taumol1.F90"
TAUMOL1_OBJ="${FORTRAN_DIR}/rrtm_taumol1.o"
TAUMOL1_DBG_SRC="${FORTRAN_DIR}/rrtm_taumol1_debug.F90"
TAUMOL1_DBG_OBJ="${FORTRAN_DIR}/rrtm_taumol1_debug.o"

	# Collect bridge objects, BUT remove ALL pre-compiled TAUMOL, INIT, KGB,
	# and CMBGB routines that conflict with our IFS-compiled versions.
	BRIDGE_OBJS=$(ls ${BRIDGE_DIR}/*.o | grep -v "rrtm_taumol" | grep -v "rrtm_init" | grep -v "rrtm_kgb" | grep -v "rrtm_cmbgb" | grep -v "surrtftr")

	# ---- Rebuild table modules from IFS source FIRST ----
	# These MUST be compiled before any code that USEs them (TAUMOL, init, etc.)
	# so the IFS .mod files are found before the BRIDGE ones.
	IFS_MOD_DIR="${OIFS_SRC}/arpifs/module"
	echo "[build_ref] compiling table modules from IFS source (first)..."
	IFS_TABLE_OBJS=""
	for mod_src in \
	  "parkind1.F90" "yomhook.F90" "yomdimv.F90" "parrrtm.F90" "yoerrtm.F90" \
	  "yoerrtab.F90" "yoerrtwn.F90" "yoerrtrf.F90" "yoerrtftr.F90" \
	  "yoerrtrwt.F90" "yoerrtbg2.F90"; do
	  src="${IFS_MOD_DIR}/${mod_src}"
	  obj="${FORTRAN_DIR}/$(basename ${mod_src} .F90).o"
	  if [[ -f "${src}" ]]; then
	    "${FC}" ${FFLAGS} -c "${src}" -o "${obj}"
	    IFS_TABLE_OBJS="${IFS_TABLE_OBJS} ${obj}"
	  fi
	done
	# YOERRTA1..16 and YOERRTO1..16
	for n in $(seq 1 16); do
	  for prefix in yoerrta yoerrto; do
	    src="${IFS_MOD_DIR}/${prefix}${n}.F90"
	    obj="${FORTRAN_DIR}/${prefix}${n}.o"
	    if [[ -f "${src}" ]]; then
	      "${FC}" ${FFLAGS} -c "${src}" -o "${obj}"
	      IFS_TABLE_OBJS="${IFS_TABLE_OBJS} ${obj}"
	    fi
	  done
	done

	echo "[build_ref] ${FC} ${FFLAGS} -c ${ECRT_SRC}"
"${FC}" ${FFLAGS} -c "${ECRT_SRC}" -o "${ECRT_OBJ}"

echo "[build_ref] ${FC} ${FFLAGS} -c ${GASABS_SRC}"
"${FC}" ${FFLAGS} -c "${GASABS_SRC}" -o "${GASABS_OBJ}"

echo "[build_ref] ${FC} ${FFLAGS} -c ${RTRN1A_SRC}"
"${FC}" ${FFLAGS} -c "${RTRN1A_SRC}" -o "${RTRN1A_OBJ}"

echo "[build_ref] ${FC} ${FFLAGS} -c ${TAUMOL1_SRC}"
"${FC}" ${FFLAGS} -c "${TAUMOL1_SRC}" -o "${TAUMOL1_OBJ}"

# Compile TAUMOL2-16 from IFS source (must match YOERRTA* layout)
IFS_TAUMOL_OBJS="${TAUMOL1_OBJ}"
for n in $(seq 2 16); do
  taumol_src="${OIFS_SRC}/arpifs/phys_radi/rrtm_taumol${n}.F90"
  taumol_obj="${FORTRAN_DIR}/rrtm_taumol${n}.o"
  if [[ -f "${taumol_src}" ]]; then
    echo "[build_ref] ${FC} ${FFLAGS} -c ${taumol_src}"
    "${FC}" ${FFLAGS} -c "${taumol_src}" -o "${taumol_obj}"
    IFS_TAUMOL_OBJS="${IFS_TAUMOL_OBJS} ${taumol_obj}"
  fi
done

echo "[build_ref] ${FC} ${FFLAGS} -c ${TAUMOL1_DBG_SRC}"
"${FC}" ${FFLAGS} -c "${TAUMOL1_DBG_SRC}" -o "${TAUMOL1_DBG_OBJ}"

# ---- Compile rrtm_init_140gp and rrtm_kgb* from IFS source ----
# These MUST be compiled with the same gfortran as the table modules,
# otherwise EQUIVALENCE layouts won't match and rrtm_init will write
# RADRRTM data to wrong BSS offsets.
echo "[build_ref] compiling rrtm_init_140gp + rrtm_kgb* from IFS source..."
IFS_INIT_OBJS=""
INIT_SRC="${OIFS_SRC}/arpifs/phys_radi/rrtm_init_140gp.F90"
INIT_OBJ="${FORTRAN_DIR}/rrtm_init_140gp.o"
"${FC}" ${FFLAGS} -c "${INIT_SRC}" -o "${INIT_OBJ}"
IFS_INIT_OBJS="${IFS_INIT_OBJS} ${INIT_OBJ}"

for n in $(seq 1 16); do
  kgb_src="${OIFS_SRC}/arpifs/phys_radi/rrtm_kgb${n}.F90"
  kgb_obj="${FORTRAN_DIR}/rrtm_kgb${n}.o"
  if [[ -f "${kgb_src}" ]]; then
    "${FC}" ${FFLAGS} -c "${kgb_src}" -o "${kgb_obj}"
    IFS_INIT_OBJS="${IFS_INIT_OBJS} ${kgb_obj}"
  fi
done

# Also compile rrtm_cmbgb* and surrtftr (called by rrtm_init_140gp)
SURRTFTR_SRC="${OIFS_SRC}/arpifs/phys_radi/surrtftr.F90"
SURRTFTR_OBJ="${FORTRAN_DIR}/surrtftr.o"
"${FC}" ${FFLAGS} -c "${SURRTFTR_SRC}" -o "${SURRTFTR_OBJ}"
IFS_INIT_OBJS="${IFS_INIT_OBJS} ${SURRTFTR_OBJ}"

for n in $(seq 1 16); do
  cmbgb_src="${OIFS_SRC}/arpifs/phys_radi/rrtm_cmbgb${n}.F90"
  cmbgb_obj="${FORTRAN_DIR}/rrtm_cmbgb${n}.o"
  if [[ -f "${cmbgb_src}" ]]; then
    "${FC}" ${FFLAGS} -c "${cmbgb_src}" -o "${cmbgb_obj}"
    IFS_INIT_OBJS="${IFS_INIT_OBJS} ${cmbgb_obj}"
  fi
done

echo "[build_ref] ${FC} ${FFLAGS} -c ${SRC}"
"${FC}" ${FFLAGS} -c "${SRC}" -o "${FORTRAN_DIR}/rad_ref.o"

echo "[build_ref] linking ${OUT} with IFS table+init+taumol+SW objects + kernel objects"
	"${FC}" -shared ${FFLAGS} \
	  -Wl,--allow-multiple-definition \
	  "${FORTRAN_DIR}/rad_ref.o" \
	  "${ECRT_OBJ}" \
	  "${GASABS_OBJ}" \
	  "${RTRN1A_OBJ}" \
	  ${IFS_TAUMOL_OBJS} \
	  "${TAUMOL1_DBG_OBJ}" \
	  \
	  \
	  ${IFS_TABLE_OBJS} \
	  ${IFS_INIT_OBJS} \
	  ${BRIDGE_OBJS} ${LIBS} -o "${OUT}"

if [[ ! -f "${OUT}" ]]; then
  echo "[build_ref] error: build did not produce ${OUT}" >&2
  exit 1
fi

# Sanity-check that the BIND(C) symbols are exported.
if command -v nm >/dev/null 2>&1; then
  n_syms=$(nm "${OUT}" 2>/dev/null | grep -E " (rad_ref_|rrtm_setcoef_140gp_|rrtm_init_140gp_|rrtm_ecrt_140gp_)" | wc -l)
  if [ "${n_syms}" -lt 5 ]; then
    echo "[build_ref] error: expected at least 5 exported rad_ref_* symbols, found ${n_syms}" >&2
    exit 1
  fi
  echo "[build_ref] OK -- ${n_syms} target symbols exported"
fi

# ----------------------------------------------------------------------
# Shortwave classic 6-band reference (libsw_ref.so)
# ----------------------------------------------------------------------
# The classic IFS SW kernels (swtt/swde/swu/swr/swclr/sw1s/sw) depend on the
# MODEL_PHYSICS_RADIATION_TYPE (carrying YRERAD/YRESWRT/YREOVLP/YRERDI/YRPHNC).
# The bridge ships an empty stub for that type; we provide an extended stub
# (in fortran/) with the sub-components the SW kernels actually access, plus
# an extended YOERAD stub adding the LONEWSW/LRAYL/NTSW fields suswn needs.
# All other SW modules (yoesw/yoeovlp/yophnc/yoecld/yoerdu/yoerdi/yoephli/
# yomjfh) are compiled verbatim from the IFS source.
SW_OUT="${SCRIPT_DIR}/libsw_ref.so"
SW_BUILD="${FORTRAN_DIR}/sw_build"
# Interface headers (.intfb.h) live in the full OpenIFS build tree's
# interfaces/include directory. Resolve relative to the repo root, not
# OIFS_SRC (which points inside ifs-source/).
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
SW_INCL_DEFAULT="${REPO_ROOT}/build_sp/arpifs/interfaces/include"
SW_INCL="${SW_INCL:-${SW_INCL_DEFAULT}}"
mkdir -p "${SW_BUILD}"

SW_FFLAGS="-fPIC -J${SW_BUILD} -I${SW_BUILD} -I${BRIDGE_DIR} -I${BRIDGE_DIR}/intfb -I${SW_INCL} -cpp -DLITTLE_ENDIAN -fallow-argument-mismatch -fallow-invalid-boz -ffree-line-length-none -O2 -w -std=gnu"

echo "[build_ref] compiling SW module chain..."
# 1. Extended stubs (yoerad with SW fields, model_physics_radiation_mod with
#    sub-components, yomct0 minimal for swni). These are committed under fortran/.
"${FC}" ${SW_FFLAGS} -c "${IFS_MOD_DIR}/yoerdi.F90"    -o "${SW_BUILD}/yoerdi.o"
"${FC}" ${SW_FFLAGS} -c "${IFS_MOD_DIR}/yoerdu.F90"   -o "${SW_BUILD}/yoerdu.o"
"${FC}" ${SW_FFLAGS} -c "${FORTRAN_DIR}/sw_yomct0.F90" -o "${SW_BUILD}/yomct0.o"
"${FC}" ${SW_FFLAGS} -c "${FORTRAN_DIR}/sw_yoerad.F90" -o "${SW_BUILD}/yoerad.o"
for mod_src in yomjfh yoephli yophnc yoecld yoeovlp yoesw; do
  "${FC}" ${SW_FFLAGS} -c "${IFS_MOD_DIR}/${mod_src}.F90" -o "${SW_BUILD}/${mod_src}.o"
done
"${FC}" ${SW_FFLAGS} -c "${FORTRAN_DIR}/sw_model_physics_radiation_mod.F90" -o "${SW_BUILD}/model_physics_radiation_mod.o"

echo "[build_ref] compiling SW kernels..."
SW_OBJS=""
for sw_src in suswn suaersn swtt swtt1 swde swuvo3 swu swr swclr sw1s swni sw; do
  "${FC}" ${SW_FFLAGS} -c "${OIFS_SRC}/arpifs/phys_radi/${sw_src}.F90" -o "${SW_BUILD}/${sw_src}.o"
  SW_OBJS="${SW_OBJS} ${SW_BUILD}/${sw_src}.o"
done

echo "[build_ref] compiling SW BIND(C) wrapper..."
"${FC}" ${SW_FFLAGS} -c "${FORTRAN_DIR}/sw_ref.F90" -o "${SW_BUILD}/sw_ref.o"

# Vectorised-exp stub (swde.F90 calls VEXP, not provided by the LW lib).
"${FC}" ${SW_FFLAGS} -c "${FORTRAN_DIR}/sw_vexp.F90" -o "${SW_BUILD}/sw_vexp.o"

echo "[build_ref] linking ${SW_OUT}"
"${FC}" -shared -fPIC -o "${SW_OUT}" \
  ${SW_BUILD}/*.o \
  -L"${SCRIPT_DIR}" -l:librad_ref.so -lgfortran

if command -v nm >/dev/null 2>&1; then
  n_sw=$(nm -D "${SW_OUT}" 2>/dev/null | grep -E " T (swtt_|swde_|sw1s_|swr_|swclr_|swu_|sw_|suswn_|rad_ref_sw)" | wc -l)
  echo "[build_ref] SW OK -- ${n_sw} SW symbols exported"
fi

echo "[build_ref] done."
