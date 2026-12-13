# KROMA CAM on Mac (no Apple Developer account needed)

## Why there is no downloadable Mac app
- macOS only runs a downloaded app without a warning if it is signed with an Apple Developer ID and
  notarized. That needs the paid Apple Developer Program (US$99/year). The framework (Electron, Swift,
  anything) makes no difference; Gatekeeper checks signature + notarization + the download flag.
- A Mac virtual camera must be a CoreMediaIO camera *system extension*. Installing one needs the
  restricted entitlement `com.apple.developer.system-extension.install`, which only works with a
  provisioning profile from a paid developer account. Free Apple IDs cannot get it.

So without an account the zero-warning options are: a website, or software that is already
signed and notarized by someone else (OBS).

## Option 1: use KROMA CAM as a website (no install, no Gatekeeper)
0. Replace `app/kroma_cam.html` in your repo with the one in this folder (adds the Live Out pill for browsers; the Windows app is unchanged).
1. Push this repo to GitHub (public repo on a free account), add `.github/workflows/pages.yml`,
   and set Settings > Pages > Source to "GitHub Actions". Run the "publish-web" workflow.
2. Open the page it prints (https://<user>.github.io/<repo>/) in Safari or Chrome and allow the camera.
   The browser camera prompt is the only permission involved.

## Option 2: use it as a webcam in Meet / Zoom / WhatsApp / FaceTime (via OBS)
OBS Studio is signed and notarized by the OBS Project, so it installs without the warnings an unsigned
app gets (at most macOS's standard "downloaded from the internet, Open?" confirmation).
1. Download OBS from obsproject.com and drag it into **/Applications** (it must live there).
2. In KROMA CAM (the website), click the **Live Out for OBS** pill in the top bar (it appears on screens wider than a tablet). A window titled
   "KROMA LIVE OUT" opens. Keep the main KROMA tab in its own visible window (a hidden tab pauses rendering).
3. In OBS: Sources + > **macOS Screen Capture** > Method: **Window Capture** > pick "KROMA LIVE OUT".
   Allow Screen Recording for OBS when macOS asks, then restart OBS.
4. Click **Start Virtual Camera**. Approve the camera extension once:
   - macOS 15 Sequoia: System Settings > General > Login Items & Extensions > Camera Extensions > OBS
   - macOS 26 Tahoe: System Settings > Privacy & Security > Extensions > OBS > Media Extension
5. In your call app choose **OBS Virtual Camera**.

## If you later get an Apple Developer account
A native SwiftUI + CMIOExtension app (no OBS) becomes possible: Developer ID certificate, provisioning
profiles for the app and the extension, App Group, hardened runtime, `notarytool`, `stapler`. Ask and I will
scaffold it. Do not turn off SIP or Gatekeeper to get around this; it weakens your whole Mac.
