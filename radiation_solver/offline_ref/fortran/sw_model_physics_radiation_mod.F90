! Extended MODEL_PHYSICS_RADIATION_MOD stub for the classic-SW reference build.
!
! The classic IFS SW kernels (sw1s/swr/swclr/sw/swu) take a
! MODEL_PHYSICS_RADIATION_TYPE argument and access its sub-components
! YRERAD, YRESWRT, YREOVLP, YRERDI, YRPHNC. The ecRad bridge ships an empty
! stub; this file re-declares the type with exactly those sub-components so
! the SW kernels link. All sub-component types come from the real IFS module
! files (yoerad/yoesw/yoeovlp/yoerdi/yophnc).
MODULE MODEL_PHYSICS_RADIATION_MOD
USE PARKIND1 ,ONLY : JPIM, JPRB
USE YOERAD   ,ONLY : TERAD
USE YOESW    ,ONLY : TESWRT
USE YOEOVLP  ,ONLY : TEOVLP
USE YOERDI   ,ONLY : TERDI
USE YOPHNC   ,ONLY : TPHNC
IMPLICIT NONE
SAVE
TYPE :: MODEL_PHYSICS_RADIATION_TYPE
  TYPE(TERAD)  :: YRERAD
  TYPE(TESWRT) :: YRESWRT
  TYPE(TEOVLP) :: YREOVLP
  TYPE(TERDI)  :: YRERDI
  TYPE(TPHNC)  :: YRPHNC
END TYPE MODEL_PHYSICS_RADIATION_TYPE
END MODULE MODEL_PHYSICS_RADIATION_MOD
