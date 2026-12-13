# KROMA CAM — Smart Virtual Camera Studio

**Publisher:** TheWhales India  
**Version:** 1.0.4  
**Platform:** Windows 11 (x64)

KROMA CAM installs as a single desktop application and registers a native Windows 11 virtual camera named **KROMA Camera**. Google Meet, Zoom, Chrome, WhatsApp Desktop, and the Windows Camera app can select it directly—no OBS required.

---

## 1. Installation & First-Time Walkthrough

1. Download and run **`KROMA-CAM-Setup-1.0.4-TheWhalesIndia.exe`**.
2. When prompted:
   > **"Do you trust FHasan (TWIN) with this installation?"**
   Click **Yes** to continue (or **No** to cancel).
3. Approve the Windows Administrator prompt so `VCamSampleSource.dll` registers once in Program Files.
4. Launch **KROMA CAM**. On first open, an **on-screen guided tour** automatically walks you through:
   - Selecting **KROMA Camera** in your call apps
   - Picking filters & moving/resizing the Portal Ring
   - **Auto-Capturing your empty background (5s)** for Cloak View (saved automatically across restarts until you capture it again)
   - Using the collision-free hand gestures (enabled by default)

---

## 2. Defaults & Performance

- **Mirror:** ON by default (toggleable anytime from the bottom bar).
- **Hand Gestures:** ON by default.
- **Hardware Acceleration:** GPU rasterization, WebGL, and accelerated video decoding are enabled by default in Electron to keep frame rates at **24+ FPS**.
- **Low-FPS Protection:** If your system drops below **24 FPS**, KROMA CAM automatically engages adaptive Turbo scaling; if FPS drops below **10 FPS** for several seconds, an on-screen prompt lets you switch to Turbo Mode or pause hand tracking with one click.

---

## 3. Collision-Free Hand Gestures

| Gesture | Action |
| :--- | :--- |
| **Pinch & Drag (`🤏`)** | Resize the Portal Ring (1 hand or 2 hands) |
| **Rock-On (`🤘`)** | Toggle Filter Effect On / Off |
| **Peace Sign (`✌️`)** | Switch to the Next Filter (14 modes) |
| **Thumbs Up (`👍`)** | Toggle **Cloak View** On (instant) and Off (**3000 ms / 3-second delay** so you can step back in smoothly) |

*Note: The circular Portal Ring automatically hides whenever Cloak View is active or when the filter is turned off.*

---

## 4. Building the Installer

### Option A — GitHub Actions (No local tools needed)
Push this `KromaCam` folder to GitHub, open **Actions → build-kroma-cam → Run workflow**, and download the **`KromaCam-Setup`** artifact.

### Option B — Build Locally on Windows
Install **Visual Studio 2022 Build Tools** (*Desktop development with C++* + Windows 11 SDK) and **Node.js 20+**. In **x64 Native Tools Command Prompt for VS 2022**, run:
```bat
build_native.bat
build_installer.bat
```
Result: `app\dist\KROMA-CAM-Setup-1.0.4-TheWhalesIndia.exe`.

---

## Troubleshooting
- **Test order if a call app shows a black feed:** Windows Camera app → Chrome (`webcamtests.com`) → Google Meet → Zoom → WhatsApp Desktop.
- **Keep KROMA CAM minimized** during calls; closing it removes `KROMA Camera`.
- **`VCam error 0x80070005`**: Run the installed copy from `Program Files`, not a copied user folder.
- **License:** Virtual camera source derived from Simon Mourier's MIT-licensed `VCamSample` (`native/source/LICENSE-VCamSample.txt`).

## Auto-Release on Commit (GitHub Actions)
- Pushing any commit to `main` automatically builds the native virtual camera (`kromacam_host.exe` + `VCamSampleSource.dll`) and the Windows installer, moves/creates the `v1.0.4` tag, and creates or updates the **KROMA CAM v1.0.4** GitHub Release with the latest `.exe` attached.
- To publish a new version later, bump `"version"` in `app/package.json` and push to `main`.
