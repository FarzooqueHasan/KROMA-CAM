; Registers / unregisters the virtual camera source (needs admin: the installer is per-machine).
; Sysnative = the real 64-bit regsvr32 when this 32-bit installer runs on 64-bit Windows.
!macro customInstall
  nsExec::ExecToLog '"$WINDIR\Sysnative\regsvr32.exe" /s "$INSTDIR\resources\native\VCamSampleSource.dll"'
!macroend
!macro customUnInstall
  nsExec::ExecToLog '"$WINDIR\Sysnative\regsvr32.exe" /u /s "$INSTDIR\resources\native\VCamSampleSource.dll"'
!macroend
