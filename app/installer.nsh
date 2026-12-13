; KROMA CAM Installer Script — Published by TheWhales India
; Prompts user trust confirmation and registers/unregisters the Windows 11 virtual camera source.

!macro customInit
  MessageBox MB_YESNO|MB_ICONQUESTION "Do you trust FHasan (TWIN) with this installation?$\r$\n$\r$\nPublisher: TheWhales India$\r$\nApplication: KROMA CAM (Windows 11 Virtual Camera)" IDYES trust_confirmed
  Abort "Installation cancelled."
trust_confirmed:
!macroend

; Sysnative = the real 64-bit regsvr32 when this 32-bit installer runs on 64-bit Windows.
!macro customInstall
  WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\${UNINSTALL_APP_KEY}" "Publisher" "TheWhales India"
  nsExec::ExecToLog '"$WINDIR\Sysnative\regsvr32.exe" /s "$INSTDIR\resources\native\VCamSampleSource.dll"'
!macroend

!macro customUnInstall
  nsExec::ExecToLog '"$WINDIR\Sysnative\regsvr32.exe" /u /s "$INSTDIR\resources\native\VCamSampleSource.dll"'
!macroend
