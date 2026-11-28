! sw_ref.F90 -- BIND(C) wrappers around the classic IFS shortwave kernels.
!
! The classic SW kernels (swtt/swtt1/swde/swu/swclr/sw1s/sw) are compiled
! verbatim into libsw_ref.so from the OpenIFS phys_radi/ source. This file
! provides BIND(C) entry points that:
!   * initialise the SW lookup tables once (via suswn) into a module-level
!     TESWRT/MODEL_PHYSICS_RADIATION_TYPE, and
!   * expose simple per-kernel calls with C-interoperable argument lists.
!
! Tables are initialised from suswn.F90 (RSUN, RRAY, APAD, BPAD, REXPO3, ...)
! exactly as the operational IFS does, so any torch port of the SW kernels
! can be validated bit-exact against this reference.

MODULE SW_REF_MOD
USE PARKIND1 ,ONLY : JPIM, JPRB
USE YOESW    ,ONLY : TESWRT
USE YOERAD   ,ONLY : TERAD
USE YOECLD   ,ONLY : TECLD
USE YOERDU   ,ONLY : REPLOG, REPSC, REPSCA, REPSCO, REPSCQ, REPSCT, REPSCW
USE MODEL_PHYSICS_RADIATION_MOD, ONLY : MODEL_PHYSICS_RADIATION_TYPE
IMPLICIT NONE
SAVE
TYPE(TESWRT)                      :: YREF_SW
TYPE(MODEL_PHYSICS_RADIATION_TYPE):: YREF_ML
TYPE(TECLD)                       :: YREF_CLD
LOGICAL                           :: LINIT = .FALSE.
CONTAINS

  SUBROUTINE SW_REF_ENSURE_INIT
    IF (.NOT. LINIT) THEN
      ! Initialise SW tables directly into BOTH YREF_SW (used by the simple
      ! swtt/swde wrappers) AND YREF_ML%YRESWRT (used by swu/sw1s via
      ! ASSOCIATE). A derived-type copy YRESWRT=YREF_SW can mismatch if the
      ! module layout differs across the bridge stub, so call suswn twice to
      ! populate each independently.
      ! Radiation security constants as suecrad.F90 (lines 956-961) and
      ! surdi.F90 (REPCLC) set them; YOERDU leaves them undefined.
      REPSC  = 1.0E-04_JPRB
      REPSCA = 1.0E-10_JPRB
      REPSCO = 1.0E-12_JPRB
      REPSCQ = 1.0E-12_JPRB
      REPSCT = 1.0E-12_JPRB
      REPSCW = 1.0E-12_JPRB
      REPLOG = 1.0E-12_JPRB
      YREF_ML%YRERDI%REPCLC = 1.0E-12_JPRB
      CALL SUSWN(YREF_SW, YREF_ML%YRERAD, 6, 6)
      CALL SUSWN(YREF_ML%YRESWRT, YREF_ML%YRERAD, 6, 6)
      YREF_ML%YRERAD%NSW   = 6
      YREF_ML%YRERAD%NTSW  = 6
      YREF_ML%YRERAD%NOVLP = 1
      YREF_ML%YRERAD%LONEWSW = .TRUE.
      YREF_ML%YRERAD%LRAYL   = .TRUE.
      ALLOCATE(YREF_ML%YREOVLP%RA1OVLP(YREF_ML%YRERAD%NFLEVG+1))
      YREF_ML%YREOVLP%RA1OVLP = 1.0_JPRB
      ! Initialise the Tegen aerosol optical-property tables (RTAUA/RPIZA/RCGA)
      ! into both copies — suswn leaves them at 0; suaersn fills them per NSW.
      CALL SUAERSN(YREF_SW, 6, 6)
      CALL SUAERSN(YREF_ML%YRESWRT, 6, 6)
      LINIT = .TRUE.
    END IF
  END SUBROUTINE SW_REF_ENSURE_INIT

END MODULE SW_REF_MOD


! ----------------------------------------------------------------------
! BIND(C) entry points
! ----------------------------------------------------------------------
SUBROUTINE rad_ref_sw_init() BIND(C, NAME="rad_ref_sw_init")
  USE, INTRINSIC :: ISO_C_BINDING
  USE SW_REF_MOD
  CALL SW_REF_ENSURE_INIT()
END SUBROUTINE rad_ref_sw_init


! Export the scalar SW table values that the torch _swu port needs to match
! (RPDU1/RPDH1/RPNU/RPNH exponents, RTDH2O/RTUMG/RTH2O/RTDUMG coefficients).
SUBROUTINE rad_ref_sw_swu_params(rpdu1, rpdh1, rpnu, rpnh, rtdh2o, rtumg, &
                                 rth2o, rtdumg) BIND(C, NAME="rad_ref_sw_swu_params")
  USE, INTRINSIC :: ISO_C_BINDING
  USE SW_REF_MOD
  REAL(C_DOUBLE), INTENT(OUT) :: rpdu1, rpdh1, rpnu, rpnh, rtdh2o, rtumg, rth2o, rtdumg
  CALL SW_REF_ENSURE_INIT()
  rpdu1  = YREF_SW%RPDU1
  rpdh1  = YREF_SW%RPDH1
  rpnu   = YREF_SW%RPNU
  rpnh   = YREF_SW%RPNH
  rtdh2o = YREF_SW%RTDH2O
  rtumg  = YREF_SW%RTUMG
  rth2o  = YREF_SW%RTH2O
  rtdumg = YREF_SW%RTDUMG
END SUBROUTINE rad_ref_sw_swu_params


! SWU wrapper: absorber amounts + geometry. The SWU→SWTT1 call is sensitive
! to optimisation/ABI, so the SW library is built conservatively (see
! build_ref.sh flags) for this wrapper.
SUBROUTINE rad_ref_swu(klon, klev, psct, pcardi, ppmb, ppsol, prmu0, &
                        ptave, pwv, paki, pdsig, prmu, psec, pud) &
    BIND(C, NAME="rad_ref_swu")
  USE, INTRINSIC :: ISO_C_BINDING
  USE PARKIND1 ,ONLY : JPIM
  USE SW_REF_MOD
  INTEGER(C_INT), VALUE      :: klon, klev
  REAL(C_DOUBLE), VALUE      :: psct, pcardi
  REAL(C_DOUBLE), INTENT(IN) :: ppmb(klon, klev+1), ppsol(klon), prmu0(klon)
  REAL(C_DOUBLE), INTENT(IN) :: ptave(klon, klev), pwv(klon, klev)
  REAL(C_DOUBLE), INTENT(OUT):: paki(klon, 2, 6)
  REAL(C_DOUBLE), INTENT(OUT):: pdsig(klon, klev), prmu(klon), psec(klon)
  REAL(C_DOUBLE), INTENT(OUT):: pud(klon, 5, klev+1)
  REAL(C_DOUBLE) :: pcldsw(klon, klev)
  REAL(C_DOUBLE) :: pcld(klon, klev), pclear(klon), pfact(klon)
  CALL SW_REF_ENSURE_INIT()
  pcldsw = 0.0_C_DOUBLE
  YREF_CLD%REPSEC = 1.0E-12_JPRB
  CALL SWU(YREF_ML, YREF_CLD, 1, klon, klon, klev, &
           psct, pcardi, pcldsw, ppmb, ppsol, prmu0, ptave, pwv, &
           paki, pcld, pclear, pdsig, pfact, prmu, psec, pud)
END SUBROUTINE rad_ref_swu


! SWTT: gas transmission function for one spectral interval (KNU) and one
! absorber type (KA). PU(KLON) absorber amounts -> PTR(KLON) transmission.
SUBROUTINE rad_ref_swtt(klon, knu, ka, pu, ptr) BIND(C, NAME="rad_ref_swtt")
  USE, INTRINSIC :: ISO_C_BINDING
  USE PARKIND1 ,ONLY : JPRB
  USE SW_REF_MOD
  INTEGER(C_INT), VALUE      :: klon, knu, ka
  REAL(C_DOUBLE), INTENT(IN) :: pu(klon)
  REAL(C_DOUBLE), INTENT(OUT):: ptr(klon)
  CALL SW_REF_ENSURE_INIT()
  CALL SWTT(YREF_SW, 1, klon, klon, INT(knu, KIND=8), INT(ka, KIND=8), pu, ptr)
END SUBROUTINE rad_ref_swtt


! SWTT1: multi-absorber gas transmission.
!   KABS = number of absorbers, KKIND(KABS) = 1-based absorber indices (1-3),
!   PU(KLON,KABS) absorber amounts -> PTR(KLON,KABS) transmissions.
SUBROUTINE rad_ref_swtt1(klon, kabs, knu, kkind, pu, ptr) &
    BIND(C, NAME="rad_ref_swtt1")
  USE, INTRINSIC :: ISO_C_BINDING
  USE PARKIND1 ,ONLY : JPIM
  USE SW_REF_MOD
  INTEGER(C_INT), VALUE      :: klon, kabs, knu
  INTEGER(C_INT), INTENT(IN) :: kkind(kabs)
  REAL(C_DOUBLE), INTENT(IN) :: pu(klon, kabs)
  REAL(C_DOUBLE), INTENT(OUT):: ptr(klon, kabs)
  INTEGER(KIND=JPIM) :: ikind(kabs)
  INTEGER :: J
  CALL SW_REF_ENSURE_INIT()
  FORALL (J=1:kabs) ikind(J) = INT(kkind(J), KIND=8)
  CALL SWTT1(YREF_SW, 1, klon, klon, INT(knu, KIND=8), INT(kabs, KIND=8), &
             ikind, pu, ptr)
END SUBROUTINE rad_ref_swtt1


! SWDE: delta-Eddington layer reflectivity/transmissivity.
!   PGG  asymmetry factor, PREF underlying reflectivity, PRMUZ cos(sza),
!   PTO1 optical thickness, PW single-scattering albedo.
!   Outputs PRE1/PTR1 (no underlying reflection), PRE2/PTR2 (with reflection).
! NOTE: the Fortran SWDE parameter list order is PRE1, PRE2, PTR1, PTR2
! (the INTENT declarations are in a different order — do not be fooled).
SUBROUTINE rad_ref_swde(klon, pgg, pref, prmuz, pto1, pw, &
                         pre1, ptr1, pre2, ptr2) BIND(C, NAME="rad_ref_swde")
  USE, INTRINSIC :: ISO_C_BINDING
  USE SW_REF_MOD
  INTEGER(C_INT), VALUE      :: klon
  REAL(C_DOUBLE), INTENT(IN) :: pgg(klon), pref(klon), prmuz(klon)
  REAL(C_DOUBLE), INTENT(IN) :: pto1(klon), pw(klon)
  REAL(C_DOUBLE), INTENT(OUT):: pre1(klon), ptr1(klon), pre2(klon), ptr2(klon)
  CALL SW_REF_ENSURE_INIT()
  CALL SWDE(YREF_ML%YRERAD, 1, klon, klon, pgg, pref, prmuz, pto1, pw, &
            pre1, pre2, ptr1, ptr2)
END SUBROUTINE rad_ref_swde


! Export the O3 transmission table (NEXPO3 + REXPO3) initialised by suswn.
! swuvo3 sums PEXPO3(KNU,1,jx)*exp(-PEXPO3(KNU,2,jx)*PU) over jx=1..NEXPO3(KNU).
SUBROUTINE rad_ref_sw_expo3(nexpo3, rexpo3) BIND(C, NAME="rad_ref_sw_expo3")
  USE, INTRINSIC :: ISO_C_BINDING
  USE SW_REF_MOD
  INTEGER(C_INT), INTENT(OUT) :: nexpo3(6)
  REAL(C_DOUBLE), INTENT(OUT):: rexpo3(6, 2, 7)
  CALL SW_REF_ENSURE_INIT()
  nexpo3 = INT(YREF_SW%NEXPO3(:), KIND=C_INT)
  rexpo3 = REAL(YREF_SW%REXPO3(:,:,:), KIND=C_DOUBLE)
END SUBROUTINE rad_ref_sw_expo3


! SWUVO3 wrapper: O3 transmission for spectral interval KNU.
!   KABS = number of absorber columns, PU(KLON,KABS) amounts -> PTR(KLON,KABS).
SUBROUTINE rad_ref_swuvo3(klon, kabs, knu, pu, ptr) BIND(C, NAME="rad_ref_swuvo3")
  USE, INTRINSIC :: ISO_C_BINDING
  USE PARKIND1 ,ONLY : JPIM
  USE SW_REF_MOD
  INTEGER(C_INT), VALUE      :: klon, kabs, knu
  REAL(C_DOUBLE), INTENT(IN) :: pu(klon, kabs)
  REAL(C_DOUBLE), INTENT(OUT):: ptr(klon, kabs)
  CALL SW_REF_ENSURE_INIT()
  CALL SWUVO3(1, klon, klon, INT(knu, KIND=8), INT(kabs, KIND=8), &
              YREF_SW%NEXPO3, YREF_SW%REXPO3, pu, ptr)
END SUBROUTINE rad_ref_swuvo3


! Export the Tegen aerosol optical-property tables (RTAUA/RPIZA/RCGA, all 6x6)
! initialised by suswn. swclr folds these with the per-layer aerosol mass
! amounts PAER(klon,6,klev) into the layer optical thickness / SSA / g.
SUBROUTINE rad_ref_sw_aeroprop(rtaua, rpiza, rcga) BIND(C, NAME="rad_ref_sw_aeroprop")
  USE, INTRINSIC :: ISO_C_BINDING
  USE SW_REF_MOD
  REAL(C_DOUBLE), INTENT(OUT):: rtaua(6, 6), rpiza(6, 6), rcga(6, 6)
  CALL SW_REF_ENSURE_INIT()
  rtaua = REAL(YREF_SW%RTAUA(:,:), KIND=C_DOUBLE)
  rpiza = REAL(YREF_SW%RPIZA(:,:), KIND=C_DOUBLE)
  rcga  = REAL(YREF_SW%RCGA(:,:),  KIND=C_DOUBLE)
END SUBROUTINE rad_ref_sw_aeroprop


! Export the H2O continuum absorption coefficients RSWCE/RSWCP (length 6).
! swni uses these for the e-type and p-type H2O continuum in the NIR bands.
! Read from YREF_ML%YRESWRT (the copy swclr/swr/swni actually use via ASSOCIATE).
SUBROUTINE rad_ref_sw_cont(rswce, rswcp) BIND(C, NAME="rad_ref_sw_cont")
  USE, INTRINSIC :: ISO_C_BINDING
  USE SW_REF_MOD
  REAL(C_DOUBLE), INTENT(OUT):: rswce(6), rswcp(6)
  CALL SW_REF_ENSURE_INIT()
  rswce = REAL(YREF_ML%YRESWRT%RSWCE(:), KIND=C_DOUBLE)
  rswcp = REAL(YREF_ML%YRESWRT%RSWCP(:), KIND=C_DOUBLE)
END SUBROUTINE rad_ref_sw_cont


! SWCLR wrapper: clear-sky reflectivity/transmissivity adding.
!   Inputs:
!     paer   (klon, 6, klev)  Tegen aerosol optical thickness, TOP-DOWN
!     palbp  (klon, nsw)      surface albedo (full array; swclr uses KNU col)
!     pdsig  (klon, klev)     sigma-layer thickness, top-down
!     prayl  (klon)           Rayleigh scattering coefficient (precomputed)
!     psec   (klon)           secant = 1/mu0
!   Outputs (top-down):
!     pcgaz/ppizaz/ptauaz (klon,klev) layer g/SSA/tau after delta-transform
!     pray1/pray2/prefz/ptra1/ptra2 (klon,klev+1) adding layer R/T
!     prj/prk (klon,6,klev+1)         adding matrix
!     prmu0   (klon,klev+1)           equivalent zenith angle
!     ptrclr  (klon)                  clear-sky column transmissivity
! NOVLP=1 (maximum-random) production path only.
SUBROUTINE rad_ref_swclr(klon, klev, knu, kaer, paer, palbp, pdsig, prayl, &
                          psec, pcgaz, ppizaz, ptauz, pray1, pray2, prefz, &
                          ptra1, ptra2, prj, prk, prmu0, ptrclr) &
    BIND(C, NAME="rad_ref_swclr")
  USE, INTRINSIC :: ISO_C_BINDING
  USE PARKIND1 ,ONLY : JPIM, JPRB
  USE SW_REF_MOD
  USE YOECLD   ,ONLY : TECLD
  INTEGER(C_INT), VALUE     :: klon, klev, knu, kaer
  REAL(C_DOUBLE), INTENT(IN):: paer(klon,6,klev), palbp(klon,6)
  REAL(C_DOUBLE), INTENT(IN):: pdsig(klon,klev), prayl(klon), psec(klon)
  REAL(C_DOUBLE), INTENT(OUT):: pcgaz(klon,klev), ppizaz(klon,klev), ptauz(klon,klev)
  REAL(C_DOUBLE), INTENT(OUT):: pray1(klon,klev+1), pray2(klon,klev+1)
  REAL(C_DOUBLE), INTENT(OUT):: prefz(klon,2,klev+1)
  REAL(C_DOUBLE), INTENT(OUT):: ptra1(klon,klev+1), ptra2(klon,klev+1)
  REAL(C_DOUBLE), INTENT(OUT):: prj(klon,6,klev+1), prk(klon,6,klev+1)
  REAL(C_DOUBLE), INTENT(OUT):: prmu0(klon,klev+1), ptrclr(klon)
  ! Dust inputs unused (LDDUST=.FALSE.); pass neutral defaults.
  REAL(C_DOUBLE) :: ppiza_dst(klon,klev), pcga_dst(klon,klev), ptaurel_dst(klon,klev)
  CALL SW_REF_ENSURE_INIT()
  ppiza_dst = 0.0_C_DOUBLE; pcga_dst = 0.0_C_DOUBLE; ptaurel_dst = 0.0_C_DOUBLE
  YREF_CLD%REPSEC = 1.0E-12_JPRB
  ! NOTE: SWCLR argument order (swclr.F90 header):
  !   SWCLR(YDML, KIDIA,KFDIA,KLON,KLEV,KAER,KNU,
  !         PAER, PALBP, PDSIG, PRAYL, PSEC,
  !         PCGAZ, PPIZAZ, PRAY1, PRAY2, PREFZ, PRJ, PRK, PRMU0,
  !         PTAUAZ, PTRA1, PTRA2, PTRCLR,
  !         LDDUST, PPIZA_DST, PCGA_DST, PTAUREL_DST)
  CALL SWCLR(YREF_ML, 1, klon, klon, klev, kaer, INT(knu,KIND=8), &
             paer, palbp, pdsig, prayl, psec, &
             pcgaz, ppizaz, pray1, pray2, prefz, prj, prk, prmu0, &
             ptauz, ptra1, ptra2, ptrclr, &
             .FALSE., ppiza_dst, pcga_dst, ptaurel_dst)
END SUBROUTINE rad_ref_swclr


! SWR wrapper: cloudy-sky reflectivity/transmissivity adding (swr.F90).
!   Inputs (caller assembles — same convention as swclr):
!     palbp  (klon, 6)   surface SW albedo
!     pcg    (klon,6,klev) cloud asymmetry factor (PCG(:,:,KNU))
!     pcld   (klon,klev)  effective cloud fraction (from swu, bottom-up)
!     pomega (klon,6,klev) cloud single-scattering albedo (POMEGA(:,:,KNU))
!     psec   (klon)       secant = 1/mu0
!     ptau   (klon,6,klev) cloud optical thickness (PTAU(:,:,KNU))
!     pcgaz/ppizaz/ptauaz (klon,klev) clear-sky layer props FROM SWCLR (bottom-up)
!   Outputs (Fortran-indexed, PREFZ(:,:,1)=surface):
!     pray1/pray2/prefz/ptra1/ptra2/prj/prk/prmue/ptrcld — cloud adding matrix.
!   Adjoint outputs (pre1/pre2/ptr1/ptr2) are discarded (LWSOPT path).
SUBROUTINE rad_ref_swr(klon, klev, knu, palbp, pcg, pcld, pomega, psec, &
                        ptau, pcgaz, ppizaz, ptauz, &
                        pray1, pray2, prefz, prj, prk, prmue, &
                        ptra1, ptra2, ptrcld) BIND(C, NAME="rad_ref_swr")
  USE, INTRINSIC :: ISO_C_BINDING
  USE PARKIND1 ,ONLY : JPIM, JPRB
  USE SW_REF_MOD
  INTEGER(C_INT), VALUE     :: klon, klev, knu
  REAL(C_DOUBLE), INTENT(IN):: palbp(klon,6), pcg(klon,6,klev)
  REAL(C_DOUBLE), INTENT(IN):: pcld(klon,klev), pomega(klon,6,klev), psec(klon)
  REAL(C_DOUBLE), INTENT(IN):: ptau(klon,6,klev)
  REAL(C_DOUBLE), INTENT(IN):: pcgaz(klon,klev), ppizaz(klon,klev), ptauz(klon,klev)
  REAL(C_DOUBLE), INTENT(OUT):: pray1(klon,klev+1), pray2(klon,klev+1)
  REAL(C_DOUBLE), INTENT(OUT):: prefz(klon,2,klev+1)
  REAL(C_DOUBLE), INTENT(OUT):: prj(klon,6,klev+1), prk(klon,6,klev+1)
  REAL(C_DOUBLE), INTENT(OUT):: prmue(klon,klev+1)
  REAL(C_DOUBLE), INTENT(OUT):: ptra1(klon,klev+1), ptra2(klon,klev+1)
  REAL(C_DOUBLE), INTENT(OUT):: ptrcld(klon)
  ! Adjoint outputs (not exposed to Python; SWR writes them when LWSOPT).
  REAL(C_DOUBLE) :: pre1(klon,klev), pre2(klon,klev)
  REAL(C_DOUBLE) :: ptr1(klon,klev), ptr2(klon,klev)
  CALL SW_REF_ENSURE_INIT()
  CALL SWR(YREF_ML%YREOVLP, YREF_ML%YRERAD, YREF_ML%YRPHNC, YREF_CLD, &
           1, klon, klon, klev, INT(knu,KIND=8), &
           palbp, pcg, pcld, pomega, psec, ptau, &
           pcgaz, ppizaz, pray1, pray2, prefz, prj, prk, prmue, &
           ptauz, ptra1, ptra2, ptrcld, &
           pre1, pre2, ptr1, ptr2)
END SUBROUTINE rad_ref_swr


! SW1S wrapper: UV+visible solver for spectral band KNU (1..3, NSW=6).
!   Inputs (Fortran convention: POZ/PUD/PDSIG/PCLD bottom-up, PAER top-down):
!     paer(klon,6,klev)  aerosol (top-down), palbd/palbp(klon,6),
!     pcg/pomega/ptau(klon,6,klev) cloud optics,
!     pcld(klon,klev) effective cloud fraction (bottom-up),
!     pclear(klon), pdsig(klon,klev) bottom-up,
!     poz(klon,klev) O3 bottom-up, prmu(klon), psec(klon),
!     pud(klon,5,klev+1) bottom-up (index KLEV+1=TOA boundary=0).
!   Outputs: pfd/pfu/pcd/pcu(klon,klev+1), psudu1/pdiffs/pdirfs(klon).
SUBROUTINE rad_ref_sw1s(klon, klev, knu, kaer, paer, palbd, palbp, &
                         pcg, pcld, pclear, pdsig, pomega, poz, prmu, psec, &
                         ptau, pud, pfd, pfu, pcd, pcu, psudu1) &
    BIND(C, NAME="rad_ref_sw1s")
  USE, INTRINSIC :: ISO_C_BINDING
  USE PARKIND1 ,ONLY : JPIM, JPRB
  USE SW_REF_MOD
  INTEGER(C_INT), VALUE     :: klon, klev, knu, kaer
  REAL(C_DOUBLE), INTENT(IN):: paer(klon,6,klev), palbd(klon,6), palbp(klon,6)
  REAL(C_DOUBLE), INTENT(IN):: pcg(klon,6,klev), pcld(klon,klev), pclear(klon)
  REAL(C_DOUBLE), INTENT(IN):: pdsig(klon,klev), pomega(klon,6,klev)
  REAL(C_DOUBLE), INTENT(IN):: poz(klon,klev), prmu(klon), psec(klon)
  REAL(C_DOUBLE), INTENT(IN):: ptau(klon,6,klev), pud(klon,5,klev+1)
  REAL(C_DOUBLE), INTENT(OUT):: pfd(klon,klev+1), pfu(klon,klev+1)
  REAL(C_DOUBLE), INTENT(OUT):: pcd(klon,klev+1), pcu(klon,klev+1)
  REAL(C_DOUBLE), INTENT(OUT):: psudu1(klon)
  REAL(C_DOUBLE) :: pdiffs(klon), pdirfs(klon)
  REAL(C_DOUBLE) :: ppiza_dst(klon,klev), pcga_dst(klon,klev), ptaurel_dst(klon,klev)
  CALL SW_REF_ENSURE_INIT()
  ppiza_dst = 0.0_C_DOUBLE; pcga_dst = 0.0_C_DOUBLE; ptaurel_dst = 0.0_C_DOUBLE
  YREF_CLD%REPSEC = 1.0E-12_JPRB
  CALL SW1S(YREF_ML, YREF_ML%YRPHNC, YREF_CLD, 1, klon, klon, klev, kaer, &
            INT(knu,KIND=8), paer, palbd, palbp, pcg, pcld, pclear, &
            pdsig, pomega, poz, prmu, psec, ptau, pud, &
            pfd, pfu, pcd, pcu, psudu1, pdiffs, pdirfs, &
            .FALSE., ppiza_dst, pcga_dst, ptaurel_dst)
END SUBROUTINE rad_ref_sw1s


! SWNI wrapper: near-IR solver for spectral band KNU (4..6, NSW=6).
!   Extra inputs vs sw1s: paki(klon,2,6) grey absorption coeffs (from swu),
!     pwv(klon,klev) water vapour (top-down, same as swu PWV convention),
!     pqs(klon,klev) saturation specific humidity (top-down).
SUBROUTINE rad_ref_swni(klon, klev, knu, kaer, paer, paki, palbd, palbp, &
                         pcg, pcld, pclear, pdsig, pomega, poz, prmu, psec, &
                         ptau, pud, pwv, pqs, &
                         pfdown, pfup, pcdown, pcup, psudu2) &
    BIND(C, NAME="rad_ref_swni")
  USE, INTRINSIC :: ISO_C_BINDING
  USE PARKIND1 ,ONLY : JPIM, JPRB
  USE SW_REF_MOD
  INTEGER(C_INT), VALUE     :: klon, klev, knu, kaer
  REAL(C_DOUBLE), INTENT(IN):: paer(klon,6,klev), paki(klon,2,6)
  REAL(C_DOUBLE), INTENT(IN):: palbd(klon,6), palbp(klon,6)
  REAL(C_DOUBLE), INTENT(IN):: pcg(klon,6,klev), pcld(klon,klev), pclear(klon)
  REAL(C_DOUBLE), INTENT(IN):: pdsig(klon,klev), pomega(klon,6,klev)
  REAL(C_DOUBLE), INTENT(IN):: poz(klon,klev), prmu(klon), psec(klon)
  REAL(C_DOUBLE), INTENT(IN):: ptau(klon,6,klev), pud(klon,5,klev+1)
  REAL(C_DOUBLE), INTENT(IN):: pwv(klon,klev), pqs(klon,klev)
  REAL(C_DOUBLE), INTENT(OUT):: pfdown(klon,klev+1), pfup(klon,klev+1)
  REAL(C_DOUBLE), INTENT(OUT):: pcdown(klon,klev+1), pcup(klon,klev+1)
  REAL(C_DOUBLE), INTENT(OUT):: psudu2(klon)
  REAL(C_DOUBLE) :: pdiffs(klon), pdirfs(klon)
  REAL(C_DOUBLE) :: ppiza_dst(klon,klev), pcga_dst(klon,klev), ptaurel_dst(klon,klev)
  CALL SW_REF_ENSURE_INIT()
  ppiza_dst = 0.0_C_DOUBLE; pcga_dst = 0.0_C_DOUBLE; ptaurel_dst = 0.0_C_DOUBLE
  YREF_CLD%REPSEC = 1.0E-12_JPRB
  CALL SWNI(YREF_ML, YREF_ML%YRPHNC, YREF_CLD, 1, klon, klon, klev, kaer, &
            INT(knu,KIND=8), paer, paki, palbd, palbp, pcg, pcld, pclear, &
            pdsig, pomega, poz, prmu, psec, ptau, pud, pwv, pqs, &
            pfdown, pfup, pcdown, pcup, psudu2, pdiffs, pdirfs, &
            .FALSE., ppiza_dst, pcga_dst, ptaurel_dst)
END SUBROUTINE rad_ref_swni
