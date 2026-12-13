# KROMA CAM with built-in Windows 11 virtual camera

Installs one app. It adds a camera called **KROMA Camera** that Chrome, Google Meet, Zoom,
WhatsApp Desktop and the Windows Camera app can select. No OBS needed.

How it works: the app (Electron) renders your filtered video and sends each frame to
`kromacam_host.exe`, which registers the camera with Windows (MFCreateVirtualCamera) and puts the
frames in shared memory. `VCamSampleSource.dll` (a Media Foundation source loaded by Windows'
Frame Server, based on Simon Mourier's MIT-licensed VCamSample) reads them and serves them to apps.

## Build the installer (pick one)

**A. GitHub Actions (nothing to install locally).** Push this folder to a GitHub repo,
open Actions > build-kroma-cam > Run workflow, then download the `KromaCam-Setup` artifact.

**B. Locally.** Install Visual Studio 2022 Build Tools (workload "Desktop development with C++"
and a Windows 11 SDK) and Node.js 20+. Open "x64 Native Tools Command Prompt for VS 2022", then:

    build_native.bat
    build_installer.bat

(With Visual Studio 2026 use `build_native.bat v145`.) Result: `app\dist\KROMA CAM Setup 1.0.0.exe`.

## Install and use
1. Run the setup (approve the admin prompt: it registers the camera source once).
2. Start **KROMA CAM**. The top bar shows `VCam ON: choose "KROMA Camera"`; the webcam starts automatically.
3. In Meet / Zoom / WhatsApp / Chrome / Camera, pick **KROMA Camera** as the camera.
4. Keep KROMA CAM running (minimizing is fine). Closing it removes the camera.

Test order if something is off: Windows Camera app, then Chrome (webcamtests.com), then Meet, Zoom, WhatsApp.

## Troubleshooting
- Top bar says `VCam error ... 0x80070005`: the DLL is not readable by Windows' Frame Server. Install to
  Program Files (the installer does) and do not run a copy from your user folder.
- `create-camera` error: not Windows 11, or `regsvr32` did not run (reinstall as admin).
- Black or "Open the KROMA CAM app" picture in a call app: close and reopen the camera in that app.
- Debug traces: ETW provider GUID 964d4572-adb9-4f3a-8170-fcbecec27467 (view with TraceSpy).

## Limits
- Output is 960x540 upscaled to 1280x720.
- The upstream sample documents a case where Microsoft Teams shows the camera locally but the other
  side does not receive it. Not tested here with Zoom/Meet/WhatsApp.
- Webcam audio is not handled (your microphone stays whatever the call app uses).
- Licenses: native/source/LICENSE-VCamSample.txt (MIT).
