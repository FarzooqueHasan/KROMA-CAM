# KROMA CAM (Rust + wgpu Native Edition)

**Publisher:** TheWhales India | **Version:** 1.0.5

A lightweight native Rust virtual camera studio built with `wgpu` (Metal on macOS, DirectX 12 on Windows), `egui` (`eframe`), and `nokhwa` camera capture. Designed to hold **60 FPS** with **~35-60 MB RAM** even when Chrome, Meet, Zoom, or WhatsApp is in the foreground.

## Architecture
- `crates/kroma-core`: Pre-allocated GPU filter pipeline (`wgpu` WGSL fragment shader), realistic **LWIR/FLIR Thermal** (YCbCr skin-warmth model + Ironbow, White-Hot, Arctic, Lava), **Night Vision**, **Retro VHS**, **8-Bit**, **Duotone**, **CRT**, **Blueprint**, **Halftone**, **Glitch**, **Neon Edge**, **Kaleidoscope**, **Pop-Art**, **Sketch**, **Comic**, and Cloak background subtraction.
- `crates/kroma-app`: Dedicated camera capture thread (`nokhwa`), Warm Bone / Botanical Pine / Signal Vermilion `egui` studio UI, mirror-on default, portal ring (auto-hidden when Cloak or Clean is active), and zero-copy pipe to `kromacam_host.exe` on Windows.

## Build Locally
```bash
# Requires Rust 1.80+ (rustup.rs)
cargo build --release
cargo run --release -p kroma-app
```

## Windows Virtual Camera Bridge
Place `kromacam_host.exe` and `VCamSampleSource.dll` (from the Windows installer package) in a `native/` folder beside `kroma-app.exe`. `kroma-app` spawns `kromacam_host.exe` automatically and streams 960x540 RGBA frames on a dedicated writer thread with non-blocking frame-drop backpressure.

## macOS Note
- Runs natively on Apple Silicon & Intel via Metal (`wgpu`).
- For zero-warning web distribution on macOS, sign with an Apple Developer ID certificate and notarize via `xcrun notarytool` + `xcrun stapler`.
