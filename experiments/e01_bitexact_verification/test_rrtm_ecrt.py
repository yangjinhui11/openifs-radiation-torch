"""M2-M3 bridge: validation of the RRTM_ECRT_140GP torch scaffold.

The scaffold converts top-down ``RadLSWInputs`` into the bottom-up RRTM solver
profile. These tests exercise shape, orientation, unit conversion, and the
column-amount formulas against hand-derived expectations, then run the full
SETCOEF chain to prove the outputs are usable by the next milestone.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_HERE = Path(__file__).resolve().parent
# the directory that holds openifs_radiation and offline_ref: $RAD_ROOT, the parent of this file
# (package layout) or radiation_solver/ of the repository
_PKG_ROOT = next(p for p in (os.environ.get("RAD_ROOT"), _HERE.parent, _HERE.parent.parent / "radiation_solver")
                 if p and (Path(p) / "openifs_radiation").is_dir())
sys.path[:0] = [str(_PKG_ROOT / "offline_ref"), str(_PKG_ROOT)]

from openifs_radiation import config
from openifs_radiation.constants import (
    AVOGADRO,
    GRAVITY_CGS,
    MOL_WEIGHT_DRY_AIR,
    MOL_WEIGHT_H2O,
    MOL_WEIGHT_CO2,
    MOL_WEIGHT_O3,
    MOL_WEIGHT_N2O,
    MOL_WEIGHT_CH4,
    MOL_WEIGHT_CCL4,
    MOL_WEIGHT_CFC11,
    MOL_WEIGHT_CFC12,
    MOL_WEIGHT_CFC22,
    OVERLAP_DEFAULT,
    VMR_O2,
)
from openifs_radiation.radlsw_inputs import RadLSWInputs, assemble_radlsw_inputs
from openifs_radiation.rrtm_lw.ecrt import (
    JPBAND,
    JPXSEC,
    prepare_rrtm_profile,
    rrtm_setcoef_from_inputs,
)
from openifs_radiation.rrtm_lw.setcoef import JPINPX

from rad_ref import RadRef  # noqa: E402


def _synthetic_state(nlon=3, nlev=10, dtype=torch.float64, seed=0):
    """Return a synthetic top-down state suitable for ``assemble_radlsw_inputs``."""
    g = torch.Generator().manual_seed(seed)
    # Top-down: index 0 = TOA (low pressure), index -1 = surface (high pressure).
    p_half = torch.linspace(100.0, 1.0e5, nlev + 1, dtype=dtype)
    p_full = 0.5 * (p_half[:-1] + p_half[1:])
    dp = (p_half[1:] - p_half[:-1]).clamp(min=1.0)
    T = 220.0 + 68.0 * torch.linspace(0.0, 1.0, nlev, dtype=dtype)
    T_half = 220.0 + 68.0 * torch.linspace(0.0, 1.0, nlev + 1, dtype=dtype)
    q = 1.0e-6 + 1.0e-5 * torch.rand(nlev, dtype=dtype, generator=g)
    oz = 1.0e-8 + 1.0e-7 * torch.rand(nlev, dtype=dtype, generator=g)

    def lev(t): return t.unsqueeze(-1).expand(nlev, nlon).clone()
    def levh(t): return t.unsqueeze(-1).expand(nlev + 1, nlon).clone()

    nsw = 6
    albd = 0.1 + 0.2 * torch.rand(nlon, nsw, dtype=dtype, generator=g)
    albp = 0.1 + 0.2 * torch.rand(nlon, nsw, dtype=dtype, generator=g)
    emis = 0.98 + 0.01 * torch.rand(nlon, dtype=dtype, generator=g)
    emiw = 0.98 + 0.01 * torch.rand(nlon, dtype=dtype, generator=g)
    ts = 280.0 + 10.0 * torch.rand(nlon, dtype=dtype, generator=g)
    tau_lw = torch.rand(nlev, nlon, 16, dtype=dtype, generator=g)

    return dict(
        surface_emis=emis, surface_emiw=emiw,
        surface_albd=albd, surface_albp=albp, surface_temperature=ts,
        cloud_fraction=lev(0.3 + 0.3 * torch.rand(nlev, dtype=dtype, generator=g)),
        pressure_full=lev(p_full), pressure_half=levh(p_half), dp=lev(dp),
        temperature=lev(T), temperature_half=levh(T_half),
        specific_humidity=lev(q), ozone_mmr_dp=lev(oz),
        tau_lw=tau_lw,
    )


def _radlsw_inputs(nlon=3, nlev=10, dtype=torch.float64, seed=0) -> RadLSWInputs:
    return assemble_radlsw_inputs(**_synthetic_state(nlon=nlon, nlev=nlev, dtype=dtype, seed=seed))


def test_profile_shapes():
    """All RRTMProfile fields have the expected shapes and orientations."""
    for nlon, nlev in [(1, 5), (4, 10)]:
        inputs = _radlsw_inputs(nlon=nlon, nlev=nlev)
        prof = prepare_rrtm_profile(inputs)

        assert prof.pavel.shape == (nlev, nlon)
        assert prof.tavel.shape == (nlev, nlon)
        assert prof.pz.shape == (nlev + 1, nlon)
        assert prof.tz.shape == (nlev + 1, nlon)
        assert prof.tbound.shape == (nlon,)
        assert prof.nlayers.shape == (nlon,)
        assert prof.coldry.shape == (nlev, nlon)
        assert prof.wbrodl.shape == (nlev, nlon)
        assert prof.wkl.shape == (nlev, nlon, JPINPX)
        assert prof.wx.shape == (nlev, nlon, JPXSEC)
        assert prof.tauaer.shape == (nlev, nlon, JPBAND)
        assert prof.cldfrac.shape == (nlev, nlon)
        assert prof.taucld.shape == (nlev, nlon, JPBAND)
        assert prof.ptclear.shape == (nlon,)
        assert prof.semiss.shape == (nlon, JPBAND)
        assert prof.semislw.shape == (nlon,)


def test_vertical_orientation_is_bottom_up():
    """Reversed fields have the surface at index 0 and TOA at index -1."""
    inputs = _radlsw_inputs(nlon=2, nlev=10)
    prof = prepare_rrtm_profile(inputs)

    # Surface pressure is larger than TOA pressure; after reversal index 0 wins.
    assert (prof.pavel[0] > prof.pavel[-1]).all()
    assert (prof.pz[0] > prof.pz[-1]).all()
    assert torch.allclose(prof.pz[0], inputs.paph[-1] / 100.0)
    assert torch.allclose(prof.pz[-1], inputs.paph[0] / 100.0)
    assert torch.allclose(prof.pavel[0], inputs.pap[-1] / 100.0)
    assert torch.allclose(prof.tavel[0], inputs.pt[-1])
    assert torch.allclose(prof.tz[0], inputs.pth[-1])


def test_pressure_unit_conversion():
    """ECRT converts Pa inputs to hPa for the RRTM kernels."""
    inputs = _radlsw_inputs(nlon=1, nlev=5)
    prof = prepare_rrtm_profile(inputs)
    assert torch.allclose(prof.pavel, torch.flip(inputs.pap, dims=[0]) / 100.0)
    assert torch.allclose(prof.pz, torch.flip(inputs.paph, dims=[0]) / 100.0)


def test_coldry_matches_hand_calculation():
    """Dry-air column formula matches the explicit Fortran expression."""
    inputs = _radlsw_inputs(nlon=2, nlev=10)
    prof = prepare_rrtm_profile(inputs)

    # Reproduce the calculation in the bottom-up orientation.
    pq_b = torch.flip(inputs.pq, dims=[0])
    vmr_h2o = pq_b * (MOL_WEIGHT_DRY_AIR / MOL_WEIGHT_H2O)
    amm = (1.0 - vmr_h2o) * MOL_WEIGHT_DRY_AIR + vmr_h2o * MOL_WEIGHT_H2O
    dp_hpa = prof.pz[:-1] - prof.pz[1:]
    expected_coldry = dp_hpa * 1.0e3 * AVOGADRO / (GRAVITY_CGS * amm * (1.0 + vmr_h2o))
    assert torch.allclose(prof.coldry, expected_coldry, rtol=1e-14, atol=1e-15)


def test_trace_gas_columns_and_broadening():
    """WKL/WX columns are COLDRY*VMR and WBRODL is the residual broadener."""
    inputs = _radlsw_inputs(nlon=2, nlev=10)
    prof = prepare_rrtm_profile(inputs)

    # H2O
    pq_b = torch.flip(inputs.pq, dims=[0])
    vmr_h2o = pq_b * (MOL_WEIGHT_DRY_AIR / MOL_WEIGHT_H2O)
    assert torch.allclose(prof.wkl[..., 0], prof.coldry * vmr_h2o, rtol=1e-14, atol=1e-15)

    # CO2
    co2_b = torch.flip(inputs.co2, dims=[0])
    vmr_co2 = co2_b * (MOL_WEIGHT_DRY_AIR / MOL_WEIGHT_CO2)
    assert torch.allclose(prof.wkl[..., 1], prof.coldry * vmr_co2, rtol=1e-14, atol=1e-15)

    # O3
    o3_b = torch.flip(inputs.o3_mmr, dims=[0])
    vmr_o3 = o3_b * (MOL_WEIGHT_DRY_AIR / MOL_WEIGHT_O3)
    assert torch.allclose(prof.wkl[..., 2], prof.coldry * vmr_o3, rtol=1e-14, atol=1e-15)

    # N2O
    n2o_b = torch.flip(inputs.n2o, dims=[0])
    vmr_n2o = n2o_b * (MOL_WEIGHT_DRY_AIR / MOL_WEIGHT_N2O)
    assert torch.allclose(prof.wkl[..., 3], prof.coldry * vmr_n2o, rtol=1e-14, atol=1e-15)

    # CH4
    ch4_b = torch.flip(inputs.ch4, dims=[0])
    vmr_ch4 = ch4_b * (MOL_WEIGHT_DRY_AIR / MOL_WEIGHT_CH4)
    assert torch.allclose(prof.wkl[..., 5], prof.coldry * vmr_ch4, rtol=1e-14, atol=1e-15)

    # O2 is constant VMR
    assert torch.allclose(prof.wkl[..., 6], prof.coldry * VMR_O2, rtol=1e-14, atol=1e-15)

    # Cross-section gases use the 1.E-20 scaling from the Fortran source.
    for idx, gas, mw in [
        (0, inputs.ccl4, MOL_WEIGHT_CCL4),
        (1, inputs.cfc11, MOL_WEIGHT_CFC11),
        (2, inputs.cfc12, MOL_WEIGHT_CFC12),
        (3, inputs.cfc22, MOL_WEIGHT_CFC22),
    ]:
        gas_b = torch.flip(gas, dims=[0])
        vmr = gas_b * (MOL_WEIGHT_DRY_AIR / mw)
        expected_wx = prof.coldry.unsqueeze(-1) * vmr.unsqueeze(-1) * 1.0e-20
        assert torch.allclose(prof.wx[..., idx], expected_wx.squeeze(-1), rtol=1e-14, atol=1e-15)

    # Broadening column: dry air minus non-H2O trace gases including O2
    # (Fortran loop IMOL=2..7 in rrtm_ecrt_140gp.F90 includes O2 at index 7).
    zsummol = (prof.wkl[..., 1] + prof.wkl[..., 2] + prof.wkl[..., 3]
               + prof.wkl[..., 5] + prof.wkl[..., 6])
    expected_wbrodl = prof.coldry * (1.0 - zsummol / prof.coldry)
    assert torch.allclose(prof.wbrodl, expected_wbrodl, rtol=1e-14, atol=1e-15)


def test_surface_emissivity_band_assignment():
    """Bands 1-5/9-16 use emis; bands 6-8 use emiw."""
    inputs = _radlsw_inputs(nlon=4, nlev=5)
    prof = prepare_rrtm_profile(inputs)
    assert torch.allclose(prof.semiss[:, 0:5], inputs.emis.unsqueeze(-1))
    assert torch.allclose(prof.semiss[:, 5:8], inputs.emiw.unsqueeze(-1))
    assert torch.allclose(prof.semiss[:, 8:16], inputs.emis.unsqueeze(-1))
    assert torch.allclose(prof.semislw, inputs.emis)


def test_setcoef_from_inputs_runs_and_is_finite():
    """The full M1 -> ECRT -> M2 chain runs and produces finite SETCOEF outputs."""
    inputs = _radlsw_inputs(nlon=3, nlev=50)
    out = rrtm_setcoef_from_inputs(inputs)
    for key, value in out.items():
        assert torch.isfinite(value).all(), f"{key} contains non-finite values"
        if value.dim() == 2:
            assert value.shape[0] == inputs.pap.shape[0]
            assert value.shape[1] == inputs.pap.shape[1]


def test_cloud_overlap_default_is_clear_sky_for_no_clouds():
    """With zero cloud fraction the default overlap gives ptclear = 1."""
    state = _synthetic_state(nlon=3, nlev=10)
    state["cloud_fraction"] = torch.zeros_like(state["cloud_fraction"])
    inputs = assemble_radlsw_inputs(**state)
    prof = prepare_rrtm_profile(inputs)
    assert torch.allclose(prof.ptclear, torch.ones_like(prof.ptclear))
    assert torch.allclose(prof.cldfrac, torch.zeros_like(prof.cldfrac))
    assert torch.allclose(prof.taucld, torch.zeros_like(prof.taucld))


@pytest.fixture
def reference():
    """Loaded Fortran reference harness (no init needed for ECRT)."""
    if not RadRef.is_available():
        pytest.skip("librad_ref.so not built -- run offline_ref/build_ref.sh")
    return RadRef()


def _to_ref_2d(t: torch.Tensor) -> np.ndarray:
    """Return a top-down (1, nlev) view of a (nlev, 1) tensor for the wrapper."""
    return t.cpu().numpy()


def test_ecrt_bitexact_against_fortran_clear_sky(reference):
    """Torch ECRT matches the Fortran reference column for column (no clouds)."""
    nlev = 20
    state = _synthetic_state(nlon=1, nlev=nlev)
    state["cloud_fraction"] = torch.zeros_like(state["cloud_fraction"])
    state["tau_lw"] = torch.zeros_like(state["tau_lw"])
    inputs = assemble_radlsw_inputs(**state)

    prof = prepare_rrtm_profile(inputs, novlp=OVERLAP_DEFAULT)

    def f2d(name: str, t: torch.Tensor) -> np.ndarray:
        arr = np.asarray(t.cpu().numpy(), dtype=np.float64)
        if arr.ndim == 1 and arr.shape[0] == nlev:
            return arr.reshape(1, nlev)
        if arr.ndim == 2 and arr.shape == (nlev, 1):
            return arr.reshape(1, nlev)
        if arr.ndim == 2 and arr.shape == (nlev + 1, 1):
            return arr.reshape(1, nlev + 1)
        return arr

    def f3d(t: torch.Tensor) -> np.ndarray:
        arr = np.asarray(t.cpu().numpy(), dtype=np.float64)
        if arr.shape == (nlev, 1, 16):
            return arr.reshape(1, nlev, 16)
        raise ValueError(f"unexpected shape {arr.shape}")

    out = reference.ecrt(
        nlev=nlev,
        novlp=OVERLAP_DEFAULT,
        paph=f2d("paph", inputs.paph),
        pap=f2d("pap", inputs.pap),
        pth=f2d("pth", inputs.pth),
        pt=f2d("pt", inputs.pt),
        pts=inputs.pts.cpu().numpy(),
        pemis=inputs.emis.cpu().numpy(),
        pemiw=inputs.emiw.cpu().numpy(),
        pq=f2d("pq", inputs.pq),
        pco2=f2d("co2", inputs.co2),
        pch4=f2d("ch4", inputs.ch4),
        pn2o=f2d("n2o", inputs.n2o),
        pno2=f2d("no2", inputs.no2),
        pc11=f2d("cfc11", inputs.cfc11),
        pc12=f2d("cfc12", inputs.cfc12),
        pc22=f2d("cfc22", inputs.cfc22),
        pcl4=f2d("ccl4", inputs.ccl4),
        pozn=f2d("o3_mmr", inputs.o3_mmr),
        pcldf=f2d("cloud_fraction", inputs.cloud_fraction),
        ptaucld=f3d(inputs.tau_lw),
        praer=np.zeros((6, 6), dtype=np.float64),
    )

    # Compare the profile fields that are consumed by later kernels.
    np.testing.assert_allclose(
        out["pavel"], prof.pavel[:, 0].cpu().numpy(), rtol=1.0e-14, atol=1.0e-15,
        err_msg="pavel mismatch",
    )
    np.testing.assert_allclose(
        out["tavel"], prof.tavel[:, 0].cpu().numpy(), rtol=1.0e-14, atol=1.0e-15,
        err_msg="tavel mismatch",
    )
    np.testing.assert_allclose(
        out["pz"], prof.pz[:, 0].cpu().numpy(), rtol=1.0e-14, atol=1.0e-15,
        err_msg="pz mismatch",
    )
    np.testing.assert_allclose(
        out["tz"], prof.tz[:, 0].cpu().numpy(), rtol=1.0e-14, atol=1.0e-15,
        err_msg="tz mismatch",
    )
    assert out["tbound"] == pytest.approx(float(prof.tbound[0].item()), abs=1.0e-15)
    assert out["nlayers"] == int(prof.nlayers[0].item())
    np.testing.assert_allclose(
        out["coldry"], prof.coldry[:, 0].cpu().numpy(), rtol=1.0e-14, atol=1.0e-15,
        err_msg="coldry mismatch",
    )
    np.testing.assert_allclose(
        out["wbrodl"], prof.wbrodl[:, 0].cpu().numpy(), rtol=1.0e-14, atol=1.0e-15,
        err_msg="wbrodl mismatch",
    )
    np.testing.assert_allclose(
        out["wkl"], prof.wkl[:, 0, :].cpu().numpy().T,
        rtol=1.0e-14, atol=1.0e-15, err_msg="wkl mismatch",
    )
    np.testing.assert_allclose(
        out["wx"], prof.wx[:, 0, :].cpu().numpy().T,
        rtol=1.0e-14, atol=1.0e-15, err_msg="wx mismatch",
    )
    np.testing.assert_allclose(
        out["tauaer"], prof.tauaer[:, 0, :].cpu().numpy(),
        rtol=1.0e-14, atol=1.0e-15, err_msg="tauaer mismatch",
    )
    np.testing.assert_allclose(
        out["cldfrac"], prof.cldfrac[:, 0].cpu().numpy(),
        rtol=1.0e-14, atol=1.0e-15, err_msg="cldfrac mismatch",
    )
    np.testing.assert_allclose(
        out["taucld"], prof.taucld[:, 0, :].cpu().numpy(),
        rtol=1.0e-14, atol=1.0e-15, err_msg="taucld mismatch",
    )
    assert out["ptclear"] == pytest.approx(float(prof.ptclear[0].item()), abs=1.0e-15)
    np.testing.assert_allclose(
        out["semiss"], prof.semiss[0, :].cpu().numpy(),
        rtol=1.0e-14, atol=1.0e-15, err_msg="semiss mismatch",
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
