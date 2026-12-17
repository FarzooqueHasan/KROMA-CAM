mod vcam_pipe;

use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use eframe::egui;
use kroma_core::{FilterKind, FilterUniforms, GpuFilterPipeline, ThermalPalette, FRAME_BYTES, FRAME_H, FRAME_W};
use nokhwa::pixel_format::RgbAFormat;
use nokhwa::utils::{CameraIndex, RequestedFormat, RequestedFormatType};
use nokhwa::Camera;
use vcam_pipe::VCamPipe;

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 760.0])
            .with_title("KROMA CAM (Rust Native) — TheWhales India"),
        ..Default::default()
    };
    eframe::run_native(
        "KROMA CAM",
        options,
        Box::new(|cc| Ok(Box::new(KromaStudioApp::new(cc)))),
    )
}

struct KromaStudioApp {
    gpu: Option<GpuFilterPipeline>,
    vcam: VCamPipe,
    latest_cam: Arc<Mutex<Vec<u8>>>,
    out_rgba: Vec<u8>,
    texture: Option<egui::TextureHandle>,
    uniforms: FilterUniforms,
    filter: FilterKind,
    palette: ThermalPalette,
    started_at: Instant,
    fps: f32,
    frames_in_window: u32,
    fps_tick: Instant,
}

impl KromaStudioApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        // Editorial Warm Bone + Botanical Pine + Signal Vermilion theme
        let mut visuals = egui::Visuals::light();
        visuals.panel_fill = egui::Color32::from_rgb(242, 237, 228);
        visuals.window_fill = egui::Color32::from_rgb(250, 247, 242);
        visuals.selection.bg_fill = egui::Color32::from_rgb(255, 75, 34);
        cc.egui_ctx.set_visuals(visuals);

        let latest_cam = Arc::new(Mutex::new(vec![24u8; FRAME_BYTES]));
        let cam_buf = Arc::clone(&latest_cam);

        // Dedicated OS capture thread — never throttled by window focus or UI
        thread::spawn(move || {
            let fmt = RequestedFormat::new::<RgbAFormat>(RequestedFormatType::AbsoluteHighestFrameRate);
            if let Ok(mut camera) = Camera::new(CameraIndex::Index(0), fmt) {
                let _ = camera.open_stream();
                loop {
                    if let Ok(frame) = camera.frame() {
                        if let Ok(decoded) = frame.decode_image::<RgbAFormat>() {
                            let (sw, sh) = (decoded.width() as usize, decoded.height() as usize);
                            let raw = decoded.as_raw();
                            if let Ok(mut guard) = cam_buf.lock() {
                                for y in 0..(FRAME_H as usize) {
                                    let sy = (y * sh) / (FRAME_H as usize);
                                    for x in 0..(FRAME_W as usize) {
                                        let sx = (x * sw) / (FRAME_W as usize);
                                        let si = (sy * sw + sx) * 4;
                                        let di = (y * (FRAME_W as usize) + x) * 4;
                                        guard[di..di + 4].copy_from_slice(&raw[si..si + 4]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        });

        Self {
            gpu: GpuFilterPipeline::new().ok(),
            vcam: VCamPipe::start(),
            latest_cam,
            out_rgba: vec![24u8; FRAME_BYTES],
            texture: None,
            uniforms: FilterUniforms::default(),
            filter: FilterKind::ThermalIr,
            palette: ThermalPalette::Ironbow,
            started_at: Instant::now(),
            fps: 60.0,
            frames_in_window: 0,
            fps_tick: Instant::now(),
        }
    }
}

impl eframe::App for KromaStudioApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.uniforms.time = self.started_at.elapsed().as_secs_f32();
        self.uniforms.filter_id = self.filter as u32;
        self.uniforms.thermal_palette = self.palette as u32;

        if let (Some(gpu), Ok(src)) = (&self.gpu, self.latest_cam.lock()) {
            gpu.process_rgba(&src, &self.uniforms, &mut self.out_rgba);
            self.vcam.try_send(&self.out_rgba);
        }

        self.frames_in_window += 1;
        let dt = self.fps_tick.elapsed().as_secs_f32();
        if dt >= 0.5 {
            self.fps = self.frames_in_window as f32 / dt;
            self.frames_in_window = 0;
            self.fps_tick = Instant::now();
        }

        let img = egui::ColorImage::from_rgba_unmultiplied([FRAME_W as usize, FRAME_H as usize], &self.out_rgba);
        match &mut self.texture {
            Some(tex) => tex.set(img, egui::TextureOptions::LINEAR),
            None => self.texture = Some(ctx.load_texture("kroma_live", img, egui::TextureOptions::LINEAR)),
        }

        egui::TopBottomPanel::top("header").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("KROMA CAM");
                ui.label("TheWhales India • Rust + wgpu");
                ui.separator();
                ui.label(&self.vcam.status);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.monospace(format!("{:.0} FPS", self.fps));
                });
            });
        });

        egui::SidePanel::right("controls").min_width(280.0).show(ctx, |ui| {
            ui.heading("01 / Filter Deck");
            ui.add_space(6.0);
            for &fk in FilterKind::ALL {
                if ui.selectable_label(self.filter == fk, fk.label()).clicked() {
                    self.filter = fk;
                }
            }
            ui.separator();
            let mut fx_on = self.uniforms.fx_enabled == 1;
            if ui.checkbox(&mut fx_on, "Effect On").changed() {
                self.uniforms.fx_enabled = u32::from(fx_on);
            }
            let mut mirror = self.uniforms.mirror == 1;
            if ui.checkbox(&mut mirror, "Mirror Camera").changed() {
                self.uniforms.mirror = u32::from(mirror);
            }
            let mut full = self.uniforms.region_mode == 1;
            if ui.checkbox(&mut full, "Full Frame Mode").changed() {
                self.uniforms.region_mode = u32::from(full);
            }
            ui.add(egui::Slider::new(&mut self.uniforms.portal_radius, 0.18..=0.50).text("Portal Size"));

            if self.filter == FilterKind::ThermalIr {
                ui.separator();
                ui.heading("LWIR Thermal Controls");
                ui.add(egui::Slider::new(&mut self.uniforms.thermal_gain, 0.7..=2.2).text("IR Sensitivity"));
                ui.add(egui::Slider::new(&mut self.uniforms.thermal_skin, 0.0..=1.0).text("Skin Heat Boost"));
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut self.palette, ThermalPalette::Ironbow, "Ironbow");
                    ui.selectable_value(&mut self.palette, ThermalPalette::WhiteHot, "WhiteHot");
                    ui.selectable_value(&mut self.palette, ThermalPalette::Arctic, "Arctic");
                    ui.selectable_value(&mut self.palette, ThermalPalette::Lava, "Lava");
                });
            }
        });

        egui::CentralPanel::default().show(ctx, |ui| {
            if let Some(tex) = &self.texture {
                let avail = ui.available_size();
                let aspect = FRAME_W as f32 / FRAME_H as f32;
                let w = avail.x.min(avail.y * aspect);
                let h = w / aspect;
                ui.centered_and_justified(|ui| {
                    ui.image((tex.id(), egui::vec2(w, h)));
                });
            }
        });

        ctx.request_repaint();
    }
}
