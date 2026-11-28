! Minimal YOMCT0 stub for the classic-SW reference build.
! Only provides the symbols swni.F90 references (LECMWF). The full YOMCT0
! module in 48r1 carries hundreds of control flags we do not need here.
MODULE YOMCT0
USE PARKIND1 ,ONLY : JPRB
IMPLICIT NONE
SAVE
LOGICAL :: LECMWF = .TRUE.
END MODULE YOMCT0
