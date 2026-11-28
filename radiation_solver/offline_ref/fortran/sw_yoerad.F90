! Extended YOERAD stub for the classic-SW reference build.
!
! The ecRad bridge ships a minimal YOERAD (NOVLP/NSW/...). The classic IFS SW
! kernels (suswn/sw1s/swclr/sw/swu) additionally access, via YDERAD%:
!   LONEWSW, LRAYL, NTSW
! This file re-declares YOERAD with those fields so the SW kernels compile
! without pulling in the full MODEL machinery. Field defaults match the
! 48r1 LECMWF production configuration.
MODULE YOERAD
USE PARKIND1 ,ONLY : JPIM, JPRB
USE YOERDI   ,ONLY : TERDI
IMPLICIT NONE
SAVE
TYPE :: TERAD
  INTEGER(KIND=JPIM) :: NOVLP = 1
  INTEGER(KIND=JPIM) :: NSW = 6
  INTEGER(KIND=JPIM) :: NAER = 1
  INTEGER(KIND=JPIM) :: NAERMACC = 1
  INTEGER(KIND=JPIM) :: NREDGLW = 1
  INTEGER(KIND=JPIM), DIMENSION(16) :: NSPMAPL = 1
  LOGICAL :: LAERADCLI = .FALSE.
  LOGICAL :: LAPPROXSWUPDATE = .TRUE.
  LOGICAL :: LAPPROXLWUPDATE = .TRUE.
  INTEGER(KIND=JPIM) :: NFLEVG = 137
  ! SW-specific fields accessed by suswn/sw1s/swclr/sw/swu
  INTEGER(KIND=JPIM) :: NTSW = 6
  LOGICAL :: LONEWSW = .TRUE.
  LOGICAL :: LRAYL = .TRUE.
  TYPE(TERDI) :: YRERDI
END TYPE TERAD
TYPE(TERAD) :: YRERAD
END MODULE YOERAD
