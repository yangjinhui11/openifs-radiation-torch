! rad_ref.F90
! BIND(C) reference harness for the OpenIFS radiation torch port.
!
! This module wraps the production OpenIFS RRTMG-LW kernels (the callpar
! code path: RADLSW -> RRTM_RRTM_140GP) so the torch port can validate each
! kernel bit-exact against the upstream arithmetic with no Python code in
! common.
!
! The bridge at nhpy_torch/build/openifs_ecrad_ref/ already compiles the
! verbatim phys_radi kernels (rrtm_init_140gp, rrtm_setcoef_140gp, the 16
! taumol files, rrtm_rtrn1a_140gp, rrtm_ecrt_140gp, etc.) together with the
! required stubs. We reuse those compiled objects by linking them into
! librad_ref.so and add a thin BIND(C) layer on top.
!
! M0: smoke-test kernels (rad_ref_ping, rad_ref_version)
! M0-deferred: RRTM_INIT_140GP + SETCOEF_140GP reference
! M2-M3 bridge: RRTM_ECRT_140GP reference

module rad_ref
  use, intrinsic :: iso_c_binding
  use yomdimv, only : tdimv
  use yoerad, only : terad
  implicit none
  private
  public :: rad_ref_ping, rad_ref_version, rad_ref_init, rad_ref_setcoef, &
            rad_ref_ecrt, rad_ref_gasabs, rad_ref_rtrn1a, rad_ref_taumol1

  ! Module constants matching the upstream RRTM spec.
  integer(c_int), parameter :: JPINPX = 35  ! max active trace gases (PARRRTM)
  integer(c_int), parameter :: JPXSEC = 4   ! cross-section molecules (PARRRTM)
  integer(c_int), parameter :: JPBAND = 16  ! longwave bands (PARRRTM)
  integer(c_int), parameter :: NSW = 6

contains

  ! ---------------------------------------------------------------------
  ! Build a minimal TDIMV instance used by both SETCOEF and ECRT.
  ! ---------------------------------------------------------------------
  subroutine build_tdimv(yddimv, nlev)
    type(tdimv), intent(out) :: yddimv
    integer, intent(in) :: nlev
    yddimv%nflevg = nlev
    yddimv%nflevl = nlev
    yddimv%nflevlmx = nlev
    yddimv%nflsur = 0
    yddimv%nflsul = 0
    yddimv%nflsa = 1
    yddimv%nflen = nlev + 1
    yddimv%niolevg = nlev
  end subroutine build_tdimv

  ! ---------------------------------------------------------------------
  ! M0: smoke-test kernels
  ! ---------------------------------------------------------------------
  subroutine rad_ref_ping(n, pa_in, pscale, pa_out) bind(C, name="rad_ref_ping")
    integer(c_int), value, intent(in) :: n
    real(c_double), intent(in)        :: pa_in(n)
    real(c_double), value, intent(in) :: pscale
    real(c_double), intent(out)       :: pa_out(n)
    integer :: i
    do i = 1, n
      pa_out(i) = pa_in(i) * pscale
    end do
  end subroutine rad_ref_ping

  function rad_ref_version() bind(C, name="rad_ref_version") result(iver)
    integer(c_int) :: iver
    iver = 20260707   ! M3b: adds TAUMOL1 debug reference
  end function rad_ref_version

  ! ---------------------------------------------------------------------
  ! M1: RRTM initialization (populates YOERRTRF reference profiles)
  ! ---------------------------------------------------------------------
  function rad_ref_init() bind(C, name="rad_ref_init") result(istat)
    integer(c_int) :: istat
    ! rrtm_init_140gp has no arguments in the bridge version.
    call surrtrf()
    call surrtpk()
    call surrtab()
    call rrtm_init_140gp()
    ! rrtm_init_140gp only calls rrtm_kgb* (which read RADRRTM into
    ! YOERRTO*).  The temperature-adjusted tables YOERRTA* are built by
    ! rrtm_cmbgb*, which must be called explicitly.
    call rrtm_cmbgb1()
    call rrtm_cmbgb2()
    call rrtm_cmbgb3()
    call rrtm_cmbgb4()
    call rrtm_cmbgb5()
    call rrtm_cmbgb6()
    call rrtm_cmbgb7()
    call rrtm_cmbgb8()
    call rrtm_cmbgb9()
    call rrtm_cmbgb10()
    call rrtm_cmbgb11()
    call rrtm_cmbgb12()
    call rrtm_cmbgb13()
    call rrtm_cmbgb14()
    call rrtm_cmbgb15()
    call rrtm_cmbgb16()
    istat = 0
  end function rad_ref_init

  ! ---------------------------------------------------------------------
  ! M1: SETCOEF_140GP reference.
  !
  ! The wrapper exposes only the arrays; scalar bookkeeping (KIDIA/KFDIA)
  ! is hidden inside. We process one column at a time: KIDIA=1, KFDIA=1,
  ! so all C arrays are flat and length nlev.
  ! ---------------------------------------------------------------------
  subroutine rad_ref_setcoef( &
      nlev, &
      coldry, wbrodl, wkl, &
      pavel, tavel, &
      colbrd, &
      fac00, fac01, fac10, fac11, &
      forfac, forfrac, indfor, jp, jt, jt1, &
      colh2o, colco2, colo3, coln2o, colch4, colo2, co2mult, &
      laytrop, layswtch, laylow, &
      selffac, selffrac, indself, &
      indminor, scaleminor, scaleminorn2, minorfrac, &
      rat_h2oco2, rat_h2oco2_1, rat_h2oo3, rat_h2oo3_1, &
      rat_h2on2o, rat_h2on2o_1, rat_h2och4, rat_h2och4_1, &
      rat_n2oco2, rat_n2oco2_1, rat_o3co2, rat_o3co2_1) &
      bind(C, name="rad_ref_setcoef")
    integer(c_int), value, intent(in) :: nlev
    real(c_double), intent(in) :: coldry(nlev)
    real(c_double), intent(in) :: wbrodl(nlev)
    real(c_double), intent(in) :: wkl(1, JPINPX, nlev)
    real(c_double), intent(in) :: pavel(nlev)
    real(c_double), intent(in) :: tavel(nlev)
    real(c_double), intent(out) :: colbrd(nlev)
    real(c_double), intent(out) :: fac00(nlev)
    real(c_double), intent(out) :: fac01(nlev)
    real(c_double), intent(out) :: fac10(nlev)
    real(c_double), intent(out) :: fac11(nlev)
    real(c_double), intent(out) :: forfac(nlev)
    real(c_double), intent(out) :: forfrac(nlev)
    integer(c_int), intent(out) :: indfor(nlev)
    integer(c_int), intent(out) :: jp(nlev)
    integer(c_int), intent(out) :: jt(nlev)
    integer(c_int), intent(out) :: jt1(nlev)
    real(c_double), intent(out) :: colh2o(nlev)
    real(c_double), intent(out) :: colco2(nlev)
    real(c_double), intent(out) :: colo3(nlev)
    real(c_double), intent(out) :: coln2o(nlev)
    real(c_double), intent(out) :: colch4(nlev)
    real(c_double), intent(out) :: colo2(nlev)
    real(c_double), intent(out) :: co2mult(nlev)
    integer(c_int), intent(out) :: laytrop
    integer(c_int), intent(out) :: layswtch
    integer(c_int), intent(out) :: laylow
    real(c_double), intent(out) :: selffac(nlev)
    real(c_double), intent(out) :: selffrac(nlev)
    integer(c_int), intent(out) :: indself(nlev)
    integer(c_int), intent(out) :: indminor(nlev)
    real(c_double), intent(out) :: scaleminor(nlev)
    real(c_double), intent(out) :: scaleminorn2(nlev)
    real(c_double), intent(out) :: minorfrac(nlev)
    real(c_double), intent(out) :: rat_h2oco2(nlev)
    real(c_double), intent(out) :: rat_h2oco2_1(nlev)
    real(c_double), intent(out) :: rat_h2oo3(nlev)
    real(c_double), intent(out) :: rat_h2oo3_1(nlev)
    real(c_double), intent(out) :: rat_h2on2o(nlev)
    real(c_double), intent(out) :: rat_h2on2o_1(nlev)
    real(c_double), intent(out) :: rat_h2och4(nlev)
    real(c_double), intent(out) :: rat_h2och4_1(nlev)
    real(c_double), intent(out) :: rat_n2oco2(nlev)
    real(c_double), intent(out) :: rat_n2oco2_1(nlev)
    real(c_double), intent(out) :: rat_o3co2(nlev)
    real(c_double), intent(out) :: rat_o3co2_1(nlev)

    type(tdimv) :: yddimv
    integer :: kidia, kfdia

    kidia = 1
    kfdia = 1
    call build_tdimv(yddimv, nlev)

    call rrtm_setcoef_140gp( &
      yddimv, kidia, kfdia, nlev, &
      coldry(1:nlev), wbrodl(1:nlev), wkl(1:1, 1:JPINPX, 1:nlev), &
      fac00(1:nlev), fac01(1:nlev), fac10(1:nlev), fac11(1:nlev), &
      forfac(1:nlev), forfrac(1:nlev), indfor(1:nlev), &
      jp(1:nlev), jt(1:nlev), jt1(1:nlev), &
      colh2o(1:nlev), colco2(1:nlev), colo3(1:nlev), coln2o(1:nlev), &
      colch4(1:nlev), colo2(1:nlev), co2mult(1:nlev), colbrd(1:nlev), &
      laytrop, layswtch, laylow, pavel(1:nlev), tavel(1:nlev), &
      selffac(1:nlev), selffrac(1:nlev), indself(1:nlev), &
      indminor(1:nlev), scaleminor(1:nlev), scaleminorn2(1:nlev), minorfrac(1:nlev), &
      rat_h2oco2(1:nlev), rat_h2oco2_1(1:nlev), &
      rat_h2oo3(1:nlev), rat_h2oo3_1(1:nlev), &
      rat_h2on2o(1:nlev), rat_h2on2o_1(1:nlev), &
      rat_h2och4(1:nlev), rat_h2och4_1(1:nlev), &
      rat_n2oco2(1:nlev), rat_n2oco2_1(1:nlev), &
      rat_o3co2(1:nlev), rat_o3co2_1(1:nlev) )
  end subroutine rad_ref_setcoef

  ! ---------------------------------------------------------------------
  ! M2-M3 bridge: RRTM_ECRT_140GP reference.
  !
  ! Single-column wrapper around the OpenIFS profile-packing routine. It
  ! converts the top-down ECMWF arrays into the bottom-up RRTM profile
  ! (pressures, temperatures, dry-air/broadening columns, trace-gas and
  ! cross-section columns, aerosols, cloud fraction and surface emissivity).
  ! ---------------------------------------------------------------------
  subroutine rad_ref_ecrt( &
      nlev, novlp, &
      paph, pap, pth, pt, pts, pemis, pemiw, &
      pq, pco2, pch4, pn2o, pno2, pc11, pc12, pc22, pcl4, pozn, &
      pcldf, ptaucld, praer, &
      ptclear, p_cldfrac, p_taucld, p_coldry, p_wbrodl, p_wkl, p_wx, &
      p_tauaerl, p_pavel, p_tavel, p_pz, p_tz, p_tbound, &
      k_nlayers, p_semiss) &
      bind(C, name="rad_ref_ecrt")
    integer(c_int), value, intent(in) :: nlev
    integer(c_int), value, intent(in) :: novlp
    real(c_double), intent(in) :: paph(1, nlev + 1)
    real(c_double), intent(in) :: pap(1, nlev)
    real(c_double), intent(in) :: pth(1, nlev + 1)
    real(c_double), intent(in) :: pt(1, nlev)
    real(c_double), intent(in) :: pts(1)
    real(c_double), intent(in) :: pemis(1)
    real(c_double), intent(in) :: pemiw(1)
    real(c_double), intent(in) :: pq(1, nlev)
    real(c_double), intent(in) :: pco2(1, nlev)
    real(c_double), intent(in) :: pch4(1, nlev)
    real(c_double), intent(in) :: pn2o(1, nlev)
    real(c_double), intent(in) :: pno2(1, nlev)
    real(c_double), intent(in) :: pc11(1, nlev)
    real(c_double), intent(in) :: pc12(1, nlev)
    real(c_double), intent(in) :: pc22(1, nlev)
    real(c_double), intent(in) :: pcl4(1, nlev)
    real(c_double), intent(in) :: pozn(1, nlev)
    real(c_double), intent(in) :: pcldf(1, nlev)
    real(c_double), intent(in) :: ptaucld(1, nlev, JPBAND)
    real(c_double), intent(in) :: praer(6, 6)
    real(c_double), intent(out) :: ptclear(1)
    real(c_double), intent(out) :: p_cldfrac(1, nlev)
    real(c_double), intent(out) :: p_taucld(1, nlev, JPBAND)
    real(c_double), intent(out) :: p_coldry(1, nlev)
    real(c_double), intent(out) :: p_wbrodl(1, nlev)
    real(c_double), intent(out) :: p_wkl(1, JPINPX, nlev)
    real(c_double), intent(out) :: p_wx(1, JPXSEC, nlev)
    real(c_double), intent(out) :: p_tauaerl(1, nlev, JPBAND)
    real(c_double), intent(out) :: p_pavel(1, nlev)
    real(c_double), intent(out) :: p_tavel(1, nlev)
    real(c_double), intent(out) :: p_pz(1, 0:nlev)
    real(c_double), intent(out) :: p_tz(1, 0:nlev)
    real(c_double), intent(out) :: p_tbound(1)
    integer(c_int), intent(out) :: k_nlayers(1)
    real(c_double), intent(out) :: p_semiss(1, JPBAND)

    type(tdimv) :: yddimv
    type(terad) :: yderad
    integer :: kidia, kfdia, klon
    integer :: icld(1)
    real(c_double) :: paer(1, 6, nlev)

    kidia = 1
    kfdia = 1
    klon = 1
    call build_tdimv(yddimv, nlev)
    yderad%NOVLP = novlp

    icld(1) = 0
    paer = 0.0_c_double

    call rrtm_ecrt_140gp( &
      yddimv, yderad, klon, kidia, kfdia, nlev, icld, &
      praer, paer, paph, pap, &
      pts, pth, pt, &
      pemis, pemiw, &
      pq, pco2, pch4, pn2o, pno2, pc11, pc12, pc22, pcl4, pozn, &
      pcldf, ptaucld, ptclear, &
      p_cldfrac, p_taucld, p_coldry, p_wbrodl, p_wkl, p_wx, &
      p_tauaerl, p_pavel, p_tavel, p_pz, p_tz, p_tbound, &
      k_nlayers, p_semiss)
  end subroutine rad_ref_ecrt

  ! ---------------------------------------------------------------------
  ! M3b: RRTM_TAUMOL1 reference (single band 1, for debug comparison).
  !
  ! Exposes the per-layer per-g-point optical depth (TAU) and Planck
  ! fraction (PFRAC) for band 1 only, matching the torch taumol1 output.
  ! ---------------------------------------------------------------------
  subroutine rad_ref_taumol1( &
      nlev, &
      pavel, tauaer, fac00, fac01, fac10, fac11, &
      forfac, forfrac, indfor, jp, jt, jt1, &
      colh2o, laytrop, selffac, selffrac, indself, &
      minorfrac, indminor, scaleminorn2, colbrd, &
      p_tau_flat, p_frac_flat) &
      bind(C, name="rad_ref_taumol1")
    use yoerrtm, only: JPGPT
    use parrrtm, only: JPBAND
    integer(c_int), value, intent(in) :: nlev
    real(c_double), intent(in) :: pavel(nlev)
    real(c_double), intent(in) :: tauaer(1, nlev, JPBAND)
    real(c_double), intent(in) :: fac00(nlev), fac01(nlev), fac10(nlev), fac11(nlev)
    real(c_double), intent(in) :: forfac(nlev), forfrac(nlev)
    integer(c_int), intent(in) :: indfor(nlev)
    integer(c_int), intent(in) :: jp(nlev), jt(nlev), jt1(nlev)
    real(c_double), intent(in) :: colh2o(nlev)
    integer(c_int), intent(in) :: laytrop(1)
    real(c_double), intent(in) :: selffac(nlev), selffrac(nlev)
    integer(c_int), intent(in) :: indself(nlev)
    real(c_double), intent(in) :: minorfrac(nlev)
    integer(c_int), intent(in) :: indminor(nlev)
    real(c_double), intent(in) :: scaleminorn2(nlev), colbrd(nlev)
    real(c_double), intent(out) :: p_tau_flat(10*nlev)
    real(c_double), intent(out) :: p_frac_flat(10*nlev)

    type(tdimv) :: yddimv
    integer :: kidia, kfdia
    real(c_double) :: z_tau(1, JPGPT, nlev), z_frac(1, JPGPT, nlev)
    real(c_double) :: ztauaer(1, nlev, JPBAND)
    integer :: ig, jl, idx

    kidia = 1; kfdia = 1
    call build_tdimv(yddimv, nlev)
    ztauaer = 0.0_c_double
    z_tau = 0.0_c_double
    z_frac = 0.0_c_double

    call rrtm_taumol1(yddimv, kidia, kfdia, nlev, &
      z_tau, pavel, ztauaer, fac00, fac01, fac10, fac11, &
      forfac, forfrac, indfor, jp, jt, jt1, &
      colh2o, laytrop, selffac, selffrac, indself, &
      z_frac, minorfrac, indminor, scaleminorn2, colbrd)

    ! Copy band 1 g-points (1:10 of JPGPT=140) to flat output
    idx = 0
    do jl = 1, nlev
      do ig = 1, 10
        idx = idx + 1
        p_tau_flat(idx) = z_tau(1, ig, jl)
        p_frac_flat(idx) = z_frac(1, ig, jl)
      end do
    end do
  end subroutine rad_ref_taumol1

  ! ---------------------------------------------------------------------
  ! M3: RRTM_GASABS1A_140GP reference (single column).
  !
  ! Calls the full gas-optics chain for all 16 bands and returns the
  ! per-g-point optical depths, absorption, and transmission fractions.
  ! ---------------------------------------------------------------------
  subroutine rad_ref_gasabs( &
      nlev, &
      pavel, coldry, colbrd, wx, &
      tauaer, fac00, fac01, fac10, fac11, &
      forfac, forfrac, indfor, &
      jp, jt, jt1, oneminus, &
      colh2o, colco2, colo3, coln2o, colch4, colo2, co2mult, &
      laytrop, layswtch, laylow, &
      selffac, selffrac, indself, &
      minorfrac, indminor, scaleminor, scaleminorn2, &
      rat_h2oco2, rat_h2oco2_1, rat_h2oo3, rat_h2oo3_1, &
      rat_h2on2o, rat_h2on2o_1, rat_h2och4, rat_h2och4_1, &
      rat_n2oco2, rat_n2oco2_1, rat_o3co2, rat_o3co2_1, &
      pfrac, paer, patr1, pod, ptf1) &
      bind(C, name="rad_ref_gasabs")
    use yoerrtm, only: JPGPT
    use parrrtm, only: JPBAND
    integer(c_int), value, intent(in) :: nlev
    real(c_double), intent(in) :: pavel(nlev)
    real(c_double), intent(in) :: coldry(nlev)
    real(c_double), intent(in) :: colbrd(nlev)
    real(c_double), intent(in) :: wx(1, 4, nlev)
    real(c_double), intent(in) :: tauaer(1, nlev, JPBAND)
    real(c_double), intent(in) :: fac00(nlev), fac01(nlev), fac10(nlev), fac11(nlev)
    real(c_double), intent(in) :: forfac(nlev), forfrac(nlev)
    integer(c_int), intent(in) :: indfor(nlev)
    integer(c_int), intent(in) :: jp(nlev), jt(nlev), jt1(nlev)
    real(c_double), value, intent(in) :: oneminus
    real(c_double), intent(in) :: colh2o(nlev), colco2(nlev), colo3(nlev)
    real(c_double), intent(in) :: coln2o(nlev), colch4(nlev), colo2(nlev)
    real(c_double), intent(in) :: co2mult(nlev)
    integer(c_int), value, intent(in) :: laytrop, layswtch, laylow
    real(c_double), intent(in) :: selffac(nlev), selffrac(nlev)
    integer(c_int), intent(in) :: indself(nlev)
    real(c_double), intent(in) :: minorfrac(nlev)
    integer(c_int), intent(in) :: indminor(nlev)
    real(c_double), intent(in) :: scaleminor(nlev), scaleminorn2(nlev)
    real(c_double), intent(in) :: rat_h2oco2(nlev), rat_h2oco2_1(nlev)
    real(c_double), intent(in) :: rat_h2oo3(nlev), rat_h2oo3_1(nlev)
    real(c_double), intent(in) :: rat_h2on2o(nlev), rat_h2on2o_1(nlev)
    real(c_double), intent(in) :: rat_h2och4(nlev), rat_h2och4_1(nlev)
    real(c_double), intent(in) :: rat_n2oco2(nlev), rat_n2oco2_1(nlev)
    real(c_double), intent(in) :: rat_o3co2(nlev), rat_o3co2_1(nlev)
    real(c_double), intent(out) :: pfrac(1, JPGPT, nlev)
    real(c_double), intent(out) :: paer(1, JPGPT, nlev)
    real(c_double), intent(out) :: patr1(1, JPGPT, nlev)
    real(c_double), intent(out) :: pod(1, JPGPT, nlev)
    real(c_double), intent(out) :: ptf1(1, JPGPT, nlev)

    type(tdimv) :: yddimv
    integer :: kidia, kfdia, klon
    real(c_double) :: ztauaer(1, nlev, JPBAND)
    integer :: jl

    kidia = 1
    kfdia = 1
    call build_tdimv(yddimv, nlev)

    ! Copy tauaer with shape expected by the kernel
    ztauaer(1, 1:nlev, 1:JPBAND) = tauaer(1, 1:nlev, 1:JPBAND)

    call rrtm_gasabs1a_140gp( &
      yddimv, kidia, kfdia, nlev, paer, pod, ptf1, pavel, coldry, colbrd, wx, &
      ztauaer, fac00, fac01, fac10, fac11, &
      forfac, forfrac, indfor, jp, jt, jt1, oneminus, &
      colh2o, colco2, colo3, coln2o, colch4, colo2, co2mult, &
      laytrop, layswtch, laylow, &
      selffac, selffrac, indself, pfrac, &
      indminor, scaleminor, scaleminorn2, minorfrac, &
      rat_h2oco2, rat_h2oco2_1, rat_h2oo3, rat_h2oo3_1, &
      rat_h2on2o, rat_h2on2o_1, rat_h2och4, rat_h2och4_1, &
      rat_n2oco2, rat_n2oco2_1, rat_o3co2, rat_o3co2_1 )
    ! The kernel writes into paer (mapped to PATR1); replicate to patr1 for the BIND(C) output.
    patr1(1, 1:JPGPT, 1:nlev) = paer(1, 1:JPGPT, 1:nlev)
  end subroutine rad_ref_gasabs

  ! ---------------------------------------------------------------------
  ! M4: RRTM_RTRN1A_140GP reference (single column).
  ! ---------------------------------------------------------------------
  subroutine rad_ref_rtrn1a( &
      nlev, &
      istart, iend, icldlyr, cldfrac, taucld, &
      atr1, od, tf1, &
      totdfluc, totdflux, totufluc, totuflux, &
      tavel, tz, tbound, pfrac, semiss, semislw, dbg) &
      bind(C, name="rad_ref_rtrn1a")
    use yoerrtm, only: JPGPT
    use parrrtm, only: JPBAND
    use yoerrtwn, only: TOTPLNK, DELWAVE
    use yoerrtftr, only: NGB
    integer(c_int), value, intent(in) :: nlev
    integer(c_int), value, intent(in) :: istart, iend
    integer(c_int), intent(in) :: icldlyr(nlev)
    real(c_double), intent(in) :: cldfrac(nlev)
    real(c_double), intent(in) :: taucld(1, nlev, JPBAND)
    real(c_double), intent(in) :: atr1(1, JPGPT, nlev)
    real(c_double), intent(in) :: od(1, JPGPT, nlev)
    real(c_double), intent(in) :: tf1(1, JPGPT, nlev)
    real(c_double), intent(out) :: totdfluc(0:nlev)
    real(c_double), intent(out) :: totdflux(0:nlev)
    real(c_double), intent(out) :: totufluc(0:nlev)
    real(c_double), intent(out) :: totuflux(0:nlev)
    real(c_double), intent(in) :: tavel(nlev)
    real(c_double), intent(in) :: tz(0:nlev)
    real(c_double), value, intent(in) :: tbound
    real(c_double), intent(in) :: pfrac(1, JPGPT, nlev)
    real(c_double), intent(in) :: semiss(1, JPBAND)
    real(c_double), intent(out) :: semislw
    real(c_double), intent(out) :: dbg(20)   ! debug diagnostics

    type(tdimv) :: yddimv
    integer :: kidia, kfdia
    integer(c_int) :: zicldlyr(1, nlev)
    real(c_double) :: zcldfrac(1, nlev)
    real(c_double) :: ztotdfluc(1, 0:nlev), ztotdflux(1, 0:nlev)
    real(c_double) :: ztotufluc(1, 0:nlev), ztotuflux(1, 0:nlev)
    real(c_double) :: zsemislw(1)
    integer :: jl

    kidia = 1
    kfdia = 1
    call build_tdimv(yddimv, nlev)

    ! Reshape 1D C arrays → 2D Fortran arrays
    do jl = 1, nlev
      zicldlyr(1, jl) = icldlyr(jl)
      zcldfrac(1, jl) = cldfrac(jl)
    end do

    call rrtm_rtrn1a_140gp( &
      yddimv, kidia, kfdia, nlev, istart, iend, zicldlyr, zcldfrac, taucld, &
      atr1, od, tf1, &
      ztotdfluc, ztotdflux, ztotufluc, ztotuflux, &
      tavel, tz, tbound, pfrac, semiss, zsemislw )

    ! -------------------------------------------------------------------
    ! Structured diagnostics into the dbg() array (no stderr spam).
    ! Set RAD_REF_DEBUG=1 in the environment to also print to stderr.
    ! -------------------------------------------------------------------
    block
      integer :: jk_dbg, ji
      real(c_double) :: z_tbn, z_tbnfr, z_plankbnd_sum, z_plnkemit_sum
      real(c_double) :: z_raduemit_sum, z_indbound
      real(c_double) :: z_pfrac_l1_sum, z_pfrac_lK_sum
      real(c_double) :: z_play_sum_sfc, z_play_sum_top, z_plvl_sum_sfc0, z_plvl_sum_top
      integer :: verbose

      verbose = 0
      call get_environment_variable('RAD_REF_DEBUG', length=ji)
      if (ji > 0) verbose = 1

      ! Surface Planck (matches rtrn1a lines 478-489)
      z_tbn = tbound
      if (z_tbn < 339.0_c_double .and. z_tbn >= 160.0_c_double) then
        z_indbound = int(z_tbn - 159.0_c_double)
        z_tbnfr = z_tbn - int(z_tbn)
      elseif (z_tbn >= 339.0_c_double) then
        z_indbound = 180
        z_tbnfr = z_tbn - 339.0_c_double
      else
        z_indbound = 1
        z_tbnfr = z_tbn - 160.0_c_double
      endif
      z_plankbnd_sum = 0.0_c_double
      z_plnkemit_sum = 0.0_c_double
      do jk_dbg = 1, 16
        block
          real(c_double) :: dbdt
          dbdt = TOTPLNK(int(z_indbound)+1, jk_dbg) - TOTPLNK(int(z_indbound), jk_dbg)
          z_plankbnd_sum = z_plankbnd_sum + DELWAVE(jk_dbg) * &
            (TOTPLNK(int(z_indbound), jk_dbg) + z_tbnfr * dbdt)
          z_plnkemit_sum = z_plnkemit_sum + semiss(1, jk_dbg) * DELWAVE(jk_dbg) * &
            (TOTPLNK(int(z_indbound), jk_dbg) + z_tbnfr * dbdt)
        end block
      end do

      ! sum_g PFRAC(b,1) = 1 per band, so sum RADUEMIT = sum_b PLNKEMIT(b)
      z_raduemit_sum = z_plnkemit_sum
      z_pfrac_l1_sum = sum(pfrac(1, :, 1))
      z_pfrac_lK_sum = sum(pfrac(1, :, nlev))

      dbg(1) = z_indbound
      dbg(2) = z_tbnfr
      dbg(3) = z_plankbnd_sum
      dbg(4) = z_plnkemit_sum
      dbg(5) = z_pfrac_l1_sum
      dbg(6) = z_pfrac_lK_sum
      dbg(7) = z_raduemit_sum
      dbg(8) = ztotufluc(1, 0)       ! surface upward flux (clear)
      dbg(9) = ztotdfluc(1, 0)       ! surface downward flux (clear)
      dbg(10) = ztotuflux(1, nlev)   ! TOA upward flux (clear = total since clear sky)
      dbg(11) = 2.0_c_double * ztotufluc(1, 0)   ! expected URADCL1 = 2*TOTUFLUC(0)

      ! Independent recompute of play/plvl sums at sfc and top for cross-check
      z_play_sum_sfc = 0.0_c_double
      z_play_sum_top = 0.0_c_double
      z_plvl_sum_sfc0 = 0.0_c_double
      z_plvl_sum_top = 0.0_c_double
      do jk_dbg = 1, 16
        block
          real(c_double) :: i_lay, f_lay, i_lev_sfc, f_lev_sfc, i_lev_top, f_lev_top
          real(c_double) :: dbd
          if (tavel(1) < 339.0 .and. tavel(1) >= 160.0) then
            i_lay = int(tavel(1) - 159.0); f_lay = tavel(1) - int(tavel(1))
          elseif (tavel(1) >= 339.0) then
            i_lay = 180; f_lay = tavel(1) - 339.0
          else
            i_lay = 1; f_lay = tavel(1) - 160.0
          endif
          dbd = TOTPLNK(int(i_lay)+1, jk_dbg) - TOTPLNK(int(i_lay), jk_dbg)
          z_play_sum_sfc = z_play_sum_sfc + DELWAVE(jk_dbg) * (TOTPLNK(int(i_lay), jk_dbg) + f_lay * dbd)
          if (tavel(nlev) < 339.0 .and. tavel(nlev) >= 160.0) then
            i_lay = int(tavel(nlev) - 159.0); f_lay = tavel(nlev) - int(tavel(nlev))
          elseif (tavel(nlev) >= 339.0) then
            i_lay = 180; f_lay = tavel(nlev) - 339.0
          else
            i_lay = 1; f_lay = tavel(nlev) - 160.0
          endif
          dbd = TOTPLNK(int(i_lay)+1, jk_dbg) - TOTPLNK(int(i_lay), jk_dbg)
          z_play_sum_top = z_play_sum_top + DELWAVE(jk_dbg) * (TOTPLNK(int(i_lay), jk_dbg) + f_lay * dbd)
          if (tz(0) < 339.0 .and. tz(0) >= 160.0) then
            i_lev_sfc = int(tz(0) - 159.0); f_lev_sfc = tz(0) - int(tz(0))
          elseif (tz(0) >= 339.0) then
            i_lev_sfc = 180; f_lev_sfc = tz(0) - 339.0
          else
            i_lev_sfc = 1; f_lev_sfc = tz(0) - 160.0
          endif
          dbd = TOTPLNK(int(i_lev_sfc)+1, jk_dbg) - TOTPLNK(int(i_lev_sfc), jk_dbg)
          z_plvl_sum_sfc0 = z_plvl_sum_sfc0 + DELWAVE(jk_dbg) * (TOTPLNK(int(i_lev_sfc), jk_dbg) + f_lev_sfc * dbd)
          if (tz(nlev) < 339.0 .and. tz(nlev) >= 160.0) then
            i_lev_top = int(tz(nlev) - 159.0); f_lev_top = tz(nlev) - int(tz(nlev))
          elseif (tz(nlev) >= 339.0) then
            i_lev_top = 180; f_lev_top = tz(nlev) - 339.0
          else
            i_lev_top = 1; f_lev_top = tz(nlev) - 160.0
          endif
          dbd = TOTPLNK(int(i_lev_top)+1, jk_dbg) - TOTPLNK(int(i_lev_top), jk_dbg)
          z_plvl_sum_top = z_plvl_sum_top + DELWAVE(jk_dbg) * (TOTPLNK(int(i_lev_top), jk_dbg) + f_lev_top * dbd)
        end block
      end do
      dbg(12) = z_play_sum_sfc
      dbg(13) = z_play_sum_top
      dbg(14) = z_plvl_sum_sfc0
      dbg(15) = z_plvl_sum_top
      dbg(16:20) = 0.0_c_double

      if (verbose == 1) then
        write(0,'(A,6F12.4)') 'DBG_RTRN1A: tbound=', tbound
        write(0,'(A,6F12.4)') 'DBG_RTRN1A: tavel=', (tavel(jk_dbg), jk_dbg=1,min(nlev,5))
        write(0,'(A,6F16.8)') 'DBG_RTRN1A: totufluc=', (ztotufluc(1,jk_dbg), jk_dbg=0,min(nlev,5))
        write(0,'(A,2E20.12)') 'DBG_RTRN1A: plankbnd/plnkemit=', z_plankbnd_sum, z_plnkemit_sum
        write(0,'(A,3E20.12)') 'DBG_RTRN1A: raduemit/pfracL1/pfracLK=', z_raduemit_sum, z_pfrac_l1_sum, z_pfrac_lK_sum
        write(0,'(A,4E20.12)') 'DBG_RTRN1A: play_sfc/top plvl_sfc/top=', z_play_sum_sfc, z_play_sum_top, z_plvl_sum_sfc0, z_plvl_sum_top
      end if
    end block

    totdfluc(0:nlev) = ztotdfluc(1, 0:nlev)
    totdflux(0:nlev) = ztotdflux(1, 0:nlev)
    totufluc(0:nlev) = ztotufluc(1, 0:nlev)
    totuflux(0:nlev) = ztotuflux(1, 0:nlev)
    semislw = zsemislw(1)
  end subroutine rad_ref_rtrn1a

end module rad_ref
