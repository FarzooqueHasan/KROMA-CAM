!include "MUI2.nsh"

Name "KROMA CAM v2.2 (Rust Native)"
OutFile "KROMA-CAM-Rust-Setup-v2.2-TheWhalesIndia.exe"
InstallDir "$PROGRAMFILES64\KROMA CAM"
RequestExecutionLevel admin

!define UNINST_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\KromaCamRust"

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

Function .onInit
  MessageBox MB_YESNO|MB_ICONQUESTION "Do you trust FHasan (TWIN) with this installation?$\r$\n$\r$\nPublisher: TheWhales India$\r$\nVersion: v2.2$\r$\nInstalls KROMA CAM (Rust 60 FPS Zero-Copy wgpu + MediaPipe ONNX Hand AI) and registers the KROMA Camera virtual webcam on Windows 11." IDYES +2
  Abort
FunctionEnd

Section "Install"
  SetOutPath "$INSTDIR"
  File "target\release\kroma-app.exe"
  File /nonfatal "target\release\*.dll"

  SetOutPath "$INSTDIR\models"
  File "models\palm_detection_mediapipe_2023feb.onnx"
  File "models\handpose_estimation_mediapipe_2023feb.onnx"

  SetOutPath "$INSTDIR\native"
  File "native\out\kromacam_host.exe"
  File "native\out\VCamSampleSource.dll"

  ; Register Windows 11 Virtual Camera COM DLL (64-bit regsvr32)
  ExecWait '"$WINDIR\Sysnative\regsvr32.exe" /s "$INSTDIR\native\VCamSampleSource.dll"'

  WriteUninstaller "$INSTDIR\Uninstall.exe"
  CreateDirectory "$SMPROGRAMS\KROMA CAM"
  CreateShortcut "$SMPROGRAMS\KROMA CAM\KROMA CAM.lnk" "$INSTDIR\kroma-app.exe"
  CreateShortcut "$DESKTOP\KROMA CAM.lnk" "$INSTDIR\kroma-app.exe"

  WriteRegStr HKLM "${UNINST_KEY}" "DisplayName" "KROMA CAM v2.2 (TheWhales India)"
  WriteRegStr HKLM "${UNINST_KEY}" "Publisher" "TheWhales India"
  WriteRegStr HKLM "${UNINST_KEY}" "DisplayVersion" "2.2"
  WriteRegStr HKLM "${UNINST_KEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
SectionEnd

Section "Uninstall"
  ExecWait '"$WINDIR\Sysnative\regsvr32.exe" /u /s "$INSTDIR\native\VCamSampleSource.dll"'
  Delete "$DESKTOP\KROMA CAM.lnk"
  Delete "$SMPROGRAMS\KROMA CAM\KROMA CAM.lnk"
  RMDir "$SMPROGRAMS\KROMA CAM"
  Delete "$INSTDIR\models\palm_detection_mediapipe_2023feb.onnx"
  Delete "$INSTDIR\models\handpose_estimation_mediapipe_2023feb.onnx"
  RMDir "$INSTDIR\models"
  Delete "$INSTDIR\native\VCamSampleSource.dll"
  Delete "$INSTDIR\native\kromacam_host.exe"
  RMDir "$INSTDIR\native"
  Delete "$INSTDIR\*.dll"
  Delete "$INSTDIR\kroma-app.exe"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"
  DeleteRegKey HKLM "${UNINST_KEY}"
SectionEnd
