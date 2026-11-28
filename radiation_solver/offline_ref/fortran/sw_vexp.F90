! Minimal VEXP stub — elementwise exp() for a real(KIND=JPRB) array.
! The classic IFS SW kernels call VEXP (an ECMWF vectorised intrinsic stub)
! from swde.F90; this provides a plain gfortran implementation.
SUBROUTINE VEXP(PY, PX, K)
  USE PARKIND1 ,ONLY : JPIM, JPRB
  IMPLICIT NONE
  INTEGER(KIND=JPIM), INTENT(IN) :: K
  REAL(KIND=JPRB), INTENT(IN)  :: PX(K)
  REAL(KIND=JPRB), INTENT(OUT) :: PY(K)
  INTEGER(KIND=JPIM) :: J
  DO J = 1, K
    PY(J) = EXP(X=PX(J))
  END DO
END SUBROUTINE VEXP
