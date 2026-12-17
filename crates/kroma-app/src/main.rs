mod gestures;
mod vcam_pipe;

use gestures::{GestureAction, GestureConfig, GestureTelemetry, GestureWorker, HAND_CONNECTIONS};

use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use eframe::egui::{self, Color32, Rounding, Margin, RichText, Stroke, Vec2};
use kroma_core::{
    BgMode, FilterKind, FilterUniforms, GpuFilterPipeline, ThermalPalette, FRAME_BYTES, FRAME_H, FRAME_W,
};
use nokhwa::pixel_format::RgbAFormat;
use nokhwa::utils::{CameraIndex, RequestedFormat, RequestedFormatType};
use nokhwa::Camera;
use vcam_pipe::VCamPipe;

const PAPER: Color32 = Color32::from_rgb(242, 237, 228);
const CARD: Color32 = Color32::from_rgb(250, 247, 242);
const SAND: Color32 = Color32::from_rgb(230, 223, 211);
const INK: Color32 = Color32::from_rgb(20, 20, 18);
const INK_SOFT: Color32 = Color32::from_rgb(87, 83, 74);
const PINE: Color32 = Color32::from_rgb(22, 36, 29);
const VERMILION: Color32 = Color32::from_rgb(255, 75, 34);
const OXBLOOD: Color32 = Color32::from_rgb(125, 17, 17);
const MARIGOLD: Color32 = Color32::from_rgb(242, 183, 5);

#[derive(Clone, Copy, PartialEq, Eq)]
enum StudioTab {
    Filters,
    Room,
    Controls,
}

fn data_dir() -> PathBuf {
    let base = std::env::var_os("APPDATA")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
        .unwrap_or_else(|| PathBuf::from("."));
    let dir = base.join("KromaCam");
    let _ = fs::create_dir_all(&dir);
    dir
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1380.0, 820.0])
            .with_min_inner_size([980.0, 620.0])
            .with_title("KROMA CAM v2.2 — TheWhales India"),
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
    bg_mode: BgMode,
    has_clean_plate: bool,
    tab: StudioTab,
    // 5s Auto-Capture countdown
    capture_end: Option<Instant>,
    // 3s Cloak-Off reappear delay
    cloak_off_at: Option<Instant>,
    // Asynchronous MediaPipe 21-keypoint neural hand gesture worker (ON by default)
    gesture_worker: GestureWorker,
    gesture_cfg: GestureConfig,
    gesture_tel: GestureTelemetry,
    // First-time guided tour
    show_tour: bool,
    tour_step: usize,
    // Telemetry & Toast
    started_at: Instant,
    fps: f32,
    frames_in_window: u32,
    fps_tick: Instant,
    low_fps_since: Option<Instant>,
    show_low_fps_alert: bool,
    toast: Option<(String, Instant)>,
}

impl KromaStudioApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        Self::apply_editorial_theme(&cc.egui_ctx);

        let latest_cam = Arc::new(Mutex::new(vec![24u8; FRAME_BYTES]));
        let cam_buf = Arc::clone(&latest_cam);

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

        let gpu = GpuFilterPipeline::new().ok();
        let mut uniforms = FilterUniforms::default();
        let mut has_clean_plate = false;

        // Auto-load persisted empty room plate from disk
        let plate_path = data_dir().join("clean_plate.rgba");
        if let Ok(bytes) = fs::read(&plate_path) {
            if bytes.len() == FRAME_BYTES {
                if let Some(g) = &gpu {
                    g.upload_clean_plate(&bytes);
                }
                has_clean_plate = true;
                uniforms.has_clean_plate = 1;
            }
        }

        let onboard_flag = data_dir().join("onboarded_v22.flag");
        let show_tour = !onboard_flag.exists();
        let gesture_worker = GestureWorker::spawn(Arc::clone(&latest_cam));

        Self {
            gpu,
            vcam: VCamPipe::start(),
            latest_cam,
            out_rgba: vec![24u8; FRAME_BYTES],
            texture: None,
            uniforms,
            filter: FilterKind::ThermalIr,
            palette: ThermalPalette::Ironbow,
            bg_mode: BgMode::Normal,
            has_clean_plate,
            tab: StudioTab::Filters,
            capture_end: None,
            cloak_off_at: None,
            gesture_worker,
            gesture_cfg: GestureConfig::default(),
            gesture_tel: GestureTelemetry { status: "Loading MediaPipe Hand AI...".into(), ..Default::default() },
            show_tour,
            tour_step: 0,
            started_at: Instant::now(),
            fps: 60.0,
            frames_in_window: 0,
            fps_tick: Instant::now(),
            low_fps_since: None,
            show_low_fps_alert: false,
            toast: None,
        }
    }

    fn apply_editorial_theme(ctx: &egui::Context) {
        let mut visuals = egui::Visuals::light();
        visuals.panel_fill = PAPER;
        visuals.window_fill = CARD;
        visuals.extreme_bg_color = PINE;
        visuals.faint_bg_color = SAND;
        visuals.override_text_color = Some(INK);
        visuals.selection.bg_fill = VERMILION;
        visuals.selection.stroke = Stroke::new(1.5_f32, INK);
        visuals.widgets.inactive.bg_fill = CARD;
        visuals.widgets.inactive.weak_bg_fill = CARD;
        visuals.widgets.inactive.bg_stroke = Stroke::new(1.2_f32, INK);
        visuals.widgets.hovered.bg_fill = SAND;
        visuals.widgets.hovered.bg_stroke = Stroke::new(1.5_f32, INK);
        visuals.widgets.active.bg_fill = VERMILION;
        visuals.widgets.active.bg_stroke = Stroke::new(1.5_f32, INK);
        visuals.window_stroke = Stroke::new(2.0_f32, INK);
        ctx.set_visuals(visuals);
    }

    fn push_toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), Instant::now() + Duration::from_secs(3)));
    }

    fn finish_tour(&mut self) {
        self.show_tour = false;
        let _ = fs::write(data_dir().join("onboarded_v22.flag"), b"1");
    }

    fn start_auto_capture(&mut self) {
        self.capture_end = Some(Instant::now() + Duration::from_secs(5));
        self.push_toast("Step out of frame — capturing empty room in 5s...");
    }

    fn commit_clean_plate(&mut self) {
        let saved = if let Ok(cam) = self.latest_cam.lock() {
            if let Some(g) = &self.gpu {
                g.upload_clean_plate(&cam);
            }
            let _ = fs::write(data_dir().join("clean_plate.rgba"), &*cam);
            true
        } else {
            false
        };
        if saved {
            self.has_clean_plate = true;
            self.uniforms.has_clean_plate = 1;
            self.push_toast("Empty room saved! Persisted for future launches.");
        }
    }

    fn toggle_cloak_with_delay(&mut self) {
        if !self.has_clean_plate {
            self.tab = StudioTab::Room;
            self.push_toast("Capture your empty room first (Tab 02 -> Auto-Capture 5s)");
            return;
        }
        if self.bg_mode != BgMode::Cloak {
            self.cloak_off_at = None;
            self.bg_mode = BgMode::Cloak;
            self.push_toast("Cloak View ON (press C again to reappear after 3s delay)");
        } else if self.cloak_off_at.is_none() {
            self.cloak_off_at = Some(Instant::now() + Duration::from_secs(3));
            self.push_toast("Reappearing in 3 seconds...");
        }
    }
}

fn pill_button(ui: &mut egui::Ui, text: &str, active: bool, fill_active: Color32) -> egui::Response {
    let fill = if active { fill_active } else { CARD };
    let fg = if active { CARD } else { INK };
    ui.add(
        egui::Button::new(RichText::new(text).color(fg).strong().size(12.5))
            .fill(fill)
            .stroke(Stroke::new(1.5_f32, INK))
            .rounding(Rounding::same(18.0))
            .min_size(Vec2::new(0.0, 28.0)),
    )
}

impl eframe::App for KromaStudioApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Keyboard studio shortcuts (Space=FX, N=Next Filter, C=Cloak w/ 3s delay, M=Mirror)
        ctx.input(|i| {
            if i.key_pressed(egui::Key::Space) {
                self.uniforms.fx_enabled = if self.uniforms.fx_enabled == 1 { 0 } else { 1 };
            }
            if i.key_pressed(egui::Key::N) {
                self.filter = self.filter.next();
            }
            if i.key_pressed(egui::Key::C) {
                self.toggle_cloak_with_delay();
            }
            if i.key_pressed(egui::Key::M) {
                self.uniforms.mirror = if self.uniforms.mirror == 1 { 0 } else { 1 };
            }
        });

        // Handle 5-second Auto-Capture countdown completion
        if let Some(end) = self.capture_end {
            if Instant::now() >= end {
                self.capture_end = None;
                self.commit_clean_plate();
            }
        }

        // Handle 3-second Cloak-Off reappear delay completion
        if let Some(off_at) = self.cloak_off_at {
            if Instant::now() >= off_at {
                self.cloak_off_at = None;
                self.bg_mode = BgMode::Normal;
                self.push_toast("Cloak View OFF");
            }
        }

        self.uniforms.time = self.started_at.elapsed().as_secs_f32();
        self.uniforms.filter_id = self.filter as u32;
        self.uniforms.thermal_palette = self.palette as u32;
        self.uniforms.bg_mode = self.bg_mode as u32;
        self.uniforms.has_clean_plate = u32::from(self.has_clean_plate);

        if let (Some(gpu), Ok(src)) = (&self.gpu, self.latest_cam.lock()) {
            gpu.process_rgba(&src, &self.uniforms, &mut self.out_rgba);
            self.vcam.try_send(&self.out_rgba);
        }
        self.gesture_cfg.mirror = self.uniforms.mirror == 1;
        let (tel, pending_action) = self.gesture_worker.sync(&self.gesture_cfg, self.uniforms.portal_radius);
        self.gesture_tel = tel;
        if let Some(act) = pending_action {
            match act {
                GestureAction::ToggleFx => {
                    self.uniforms.fx_enabled = if self.uniforms.fx_enabled == 1 { 0 } else { 1 };
                    self.push_toast(if self.uniforms.fx_enabled == 1 { "Rock-On: Effect ON" } else { "Rock-On: Effect OFF" });
                }
                GestureAction::NextFilter => {
                    self.filter = self.filter.next();
                    self.uniforms.fx_enabled = 1;
                    self.push_toast(format!("Peace Sign: {}", self.filter.label()));
                }
                GestureAction::ToggleCloak => {
                    self.toggle_cloak_with_delay();
                }
                GestureAction::SetPortalRadius(r_milli) => {
                    self.uniforms.portal_radius = (r_milli as f32 / 1000.0).clamp(0.16, 0.52);
                }
            }
        }

        self.frames_in_window += 1;
        let dt = self.fps_tick.elapsed().as_secs_f32();
        if dt >= 0.5 {
            self.fps = self.frames_in_window as f32 / dt;
            self.frames_in_window = 0;
            self.fps_tick = Instant::now();
            if self.fps < 10.0 {
                if self.low_fps_since.is_none() {
                    self.low_fps_since = Some(Instant::now());
                } else if self.low_fps_since.unwrap().elapsed() > Duration::from_secs(4) {
                    self.show_low_fps_alert = true;
                }
            } else {
                self.low_fps_since = None;
                if self.fps >= 18.0 {
                    self.show_low_fps_alert = false;
                }
            }
        }

        let img = egui::ColorImage::from_rgba_unmultiplied([FRAME_W as usize, FRAME_H as usize], &self.out_rgba);
        match &mut self.texture {
            Some(tex) => tex.set(img, egui::TextureOptions::LINEAR),
            None => self.texture = Some(ctx.load_texture("kroma_live", img, egui::TextureOptions::LINEAR)),
        }

        // TOP EDITORIAL HEADER
        egui::TopBottomPanel::top("header")
            .frame(egui::Frame::none().fill(CARD).inner_margin(Margin::symmetric(16.0, 10.0)).stroke(Stroke::new(1.5_f32, INK)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("KROMA CAM").size(20.0).strong().color(INK));
                    egui::Frame::none()
                        .fill(PINE)
                        .rounding(Rounding::same(12.0))
                        .inner_margin(Margin::symmetric(8.0, 3.0))
                        .show(ui, |ui| {
                            ui.label(RichText::new("THEWHALES INDIA • v2.2").size(10.5).strong().color(PAPER));
                        });
                    ui.add_space(6.0);
                    egui::Frame::none()
                        .fill(SAND)
                        .stroke(Stroke::new(1.2_f32, INK))
                        .rounding(Rounding::same(12.0))
                        .inner_margin(Margin::symmetric(10.0, 3.0))
                        .show(ui, |ui| {
                            ui.label(RichText::new(&self.vcam.status).size(11.0).strong().color(INK));
                        });

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let fps_bg = if self.fps >= 24.0 { PINE } else if self.fps >= 10.0 { MARIGOLD } else { OXBLOOD };
                        let fps_fg = if self.fps >= 10.0 && self.fps < 24.0 { INK } else { PAPER };
                        egui::Frame::none()
                            .fill(fps_bg)
                            .stroke(Stroke::new(1.2_f32, INK))
                            .rounding(Rounding::same(12.0))
                            .inner_margin(Margin::symmetric(10.0, 4.0))
                            .show(ui, |ui| {
                                ui.label(RichText::new(format!("{:.0} FPS", self.fps)).monospace().strong().size(11.5).color(fps_fg));
                            });
                        ui.add_space(6.0);
                        if pill_button(ui, "Guide ->", true, VERMILION).clicked() {
                            self.tour_step = 0;
                            self.show_tour = true;
                        }
                    });
                });
            });

        // LOW FPS ALERT BANNER
        if self.show_low_fps_alert {
            egui::TopBottomPanel::top("low_fps")
                .frame(egui::Frame::none().fill(OXBLOOD).inner_margin(Margin::symmetric(16.0, 8.0)))
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("FPS dropped below 10 — close heavy GPU apps or switch to No Filter.").color(CARD).strong());
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if pill_button(ui, "Dismiss", false, CARD).clicked() {
                                self.show_low_fps_alert = false;
                            }
                        });
                    });
                });
        }

        // RIGHT EDITORIAL 3-TAB STUDIO RAIL
        egui::SidePanel::right("studio_rail")
            .exact_width(365.0)
            .frame(egui::Frame::none().fill(CARD).inner_margin(Margin::same(14.0)).stroke(Stroke::new(1.5_f32, INK)))
            .show(ctx, |ui| {
                // 3 Numbered Tabs
                egui::Frame::none()
                    .fill(SAND)
                    .stroke(Stroke::new(1.5_f32, INK))
                    .rounding(Rounding::same(20.0))
                    .inner_margin(Margin::same(4.0))
                    .show(ui, |ui| {
                        ui.columns(3, |cols| {
                            if cols[0].add(egui::Button::new(RichText::new("01 Filters").strong().color(if self.tab == StudioTab::Filters { CARD } else { INK_SOFT })).fill(if self.tab == StudioTab::Filters { INK } else { Color32::TRANSPARENT }).rounding(Rounding::same(16.0)).min_size(Vec2::new(cols[0].available_width(), 28.0))).clicked() {
                                self.tab = StudioTab::Filters;
                            }
                            if cols[1].add(egui::Button::new(RichText::new("02 Room").strong().color(if self.tab == StudioTab::Room { CARD } else { INK_SOFT })).fill(if self.tab == StudioTab::Room { INK } else { Color32::TRANSPARENT }).rounding(Rounding::same(16.0)).min_size(Vec2::new(cols[1].available_width(), 28.0))).clicked() {
                                self.tab = StudioTab::Room;
                            }
                            if cols[2].add(egui::Button::new(RichText::new("03 Hands").strong().color(if self.tab == StudioTab::Controls { CARD } else { INK_SOFT })).fill(if self.tab == StudioTab::Controls { INK } else { Color32::TRANSPARENT }).rounding(Rounding::same(16.0)).min_size(Vec2::new(cols[2].available_width(), 28.0))).clicked() {
                                self.tab = StudioTab::Controls;
                            }
                        });
                    });

                ui.add_space(12.0);

                egui::ScrollArea::vertical().show(ui, |ui| match self.tab {
                    StudioTab::Filters => {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("01 / FILTER DECK (20)").strong().size(14.0).color(INK));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.label(RichText::new("DRAG RING TO MOVE").monospace().size(10.0).color(OXBLOOD));
                            });
                        });
                        ui.add_space(6.0);

                        // 2-Column Numbered Editorial Filter Grid
                        egui::Grid::new("filter_grid").num_columns(2).spacing([8.0, 8.0]).show(ui, |ui| {
                            for (idx, &fk) in FilterKind::ALL.iter().enumerate() {
                                let active = self.filter == fk;
                                let fill = if active { VERMILION } else { PAPER };
                                let fg = if active { CARD } else { INK };
                                let label = format!("{:02}  {}", idx + 1, fk.label());
                                let btn = egui::Button::new(RichText::new(label).strong().size(12.0).color(fg))
                                    .fill(fill)
                                    .stroke(Stroke::new(1.4_f32, INK))
                                    .rounding(Rounding::same(10.0))
                                    .min_size(Vec2::new(160.0, 32.0));
                                if ui.add(btn).clicked() {
                                    self.filter = fk;
                                    self.uniforms.fx_enabled = 1;
                                }
                                if idx % 2 == 1 {
                                    ui.end_row();
                                }
                            }
                        });

                        ui.add_space(12.0);
                        egui::Frame::none()
                            .fill(PAPER)
                            .stroke(Stroke::new(1.5_f32, INK))
                            .rounding(Rounding::same(14.0))
                            .inner_margin(Margin::same(12.0))
                            .show(ui, |ui| {
                                ui.label(RichText::new(format!("{} TWEAKS", self.filter.label().to_uppercase())).strong().size(12.0).color(INK));
                                ui.add_space(6.0);
                                ui.add(egui::Slider::new(&mut self.uniforms.portal_radius, 0.16..=0.52).text("Portal Size"));

                                if self.filter == FilterKind::ThermalIr {
                                    ui.add_space(6.0);
                                    ui.add(egui::Slider::new(&mut self.uniforms.thermal_gain, 0.7..=2.2).text("IR Sensitivity"));
                                    ui.add(egui::Slider::new(&mut self.uniforms.thermal_skin, 0.0..=1.0).text("Skin Heat Boost"));
                                    ui.add_space(6.0);
                                    ui.horizontal(|ui| {
                                        for (pal, name) in [
                                            (ThermalPalette::Ironbow, "Ironbow"),
                                            (ThermalPalette::WhiteHot, "WhiteHot"),
                                            (ThermalPalette::Arctic, "Arctic"),
                                            (ThermalPalette::Lava, "Lava"),
                                        ] {
                                            if pill_button(ui, name, self.palette == pal, VERMILION).clicked() {
                                                self.palette = pal;
                                            }
                                        }
                                    });
                                    ui.add_space(4.0);
                                    ui.label(RichText::new("Tip: Save your empty room in Tab 02 for true foreground thermal isolation!").size(11.0).color(INK_SOFT));
                                }
                            });
                    }
                    StudioTab::Room => {
                        ui.label(RichText::new("02 / ROOM & CLOAK VIEW").strong().size(14.0).color(INK));
                        ui.add_space(8.0);
                        ui.horizontal(|ui| {
                            if pill_button(ui, "Normal", self.bg_mode == BgMode::Normal, INK).clicked() {
                                self.bg_mode = BgMode::Normal;
                                self.cloak_off_at = None;
                            }
                            if pill_button(ui, "Hide BG", self.bg_mode == BgMode::HideBg, PINE).clicked() {
                                if self.has_clean_plate { self.bg_mode = BgMode::HideBg; }
                                else { self.push_toast("Capture your empty room first!"); }
                            }
                            if pill_button(ui, "Cloak View", self.bg_mode == BgMode::Cloak, VERMILION).clicked() {
                                self.toggle_cloak_with_delay();
                            }
                        });

                        ui.add_space(12.0);
                        egui::Frame::none()
                            .fill(PAPER)
                            .stroke(Stroke::new(1.5_f32, INK))
                            .rounding(Rounding::same(14.0))
                            .inner_margin(Margin::same(12.0))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("SAVED CLOAK BACKGROUND").strong().size(12.0));
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        let badge = if self.has_clean_plate { "SAVED ON DISK" } else { "NOT SAVED" };
                                        ui.label(RichText::new(badge).monospace().strong().size(10.0).color(if self.has_clean_plate { PINE } else { OXBLOOD }));
                                    });
                                });
                                ui.add_space(4.0);
                                ui.label(RichText::new("Captured once and automatically remembered across launches until recaptured. Also improves Thermal IR heat accuracy.").size(11.5).color(INK_SOFT));
                                ui.add_space(8.0);
                                ui.horizontal(|ui| {
                                    if pill_button(ui, "Auto-Capture (5s) ->", true, PINE).clicked() {
                                        self.start_auto_capture();
                                    }
                                    if pill_button(ui, "Capture Now", false, INK).clicked() {
                                        self.commit_clean_plate();
                                    }
                                });
                                ui.add_space(8.0);
                                ui.add(egui::Slider::new(&mut self.uniforms.bg_threshold, 0.06..=0.45).text("Edge Sensitivity"));
                            });
                    }
                    StudioTab::Controls => {
                        ui.label(RichText::new("03 / HAND GESTURES").strong().size(14.0).color(INK));
                        ui.add_space(8.0);
                        egui::Frame::none()
                            .fill(PINE)
                            .stroke(Stroke::new(1.5_f32, INK))
                            .rounding(Rounding::same(14.0))
                            .inner_margin(Margin::same(12.0))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.vertical(|ui| {
                                        ui.label(RichText::new("HAND TRACKING").strong().size(12.0).color(PAPER));
                                        ui.label(RichText::new(&self.gesture_tel.status).monospace().size(11.0).color(MARIGOLD));
                                    });
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        let on = self.gesture_cfg.enabled;
                                        if pill_button(ui, if on { "ON" } else { "OFF" }, on, VERMILION).clicked() {
                                            self.gesture_cfg.enabled = !on;
                                        }
                                    });
                                });
                            });

                        ui.add_space(10.0);
                        egui::Frame::none()
                            .fill(PAPER)
                            .stroke(Stroke::new(1.5_f32, INK))
                            .rounding(Rounding::same(14.0))
                            .inner_margin(Margin::same(12.0))
                            .show(ui, |ui| {
                                ui.label(RichText::new("COLLISION-FREE GESTURES").strong().size(12.0).color(INK));
                                ui.add_space(6.0);
                                ui.checkbox(&mut self.gesture_cfg.resize_enabled, "01 • Two-Hand Spread / Pinch (Resize Ring)");
                                ui.checkbox(&mut self.gesture_cfg.rock_enabled, "02 • Rock-On Wide Horns (Filter On / Off)");
                                ui.checkbox(&mut self.gesture_cfg.cycle_enabled, "03 • Peace Sign Narrow V (Next Filter)");
                                ui.checkbox(&mut self.gesture_cfg.thumb_cloak_enabled, "04 • Thumbs Up (Cloak ON / 3s Delay OFF)");
                                ui.separator();
                                ui.checkbox(&mut self.gesture_cfg.show_overlay, "Show 21-Point Hand Skeleton & Hold Ring");
                            });

                        ui.add_space(10.0);
                        egui::Frame::none()
                            .fill(PAPER)
                            .stroke(Stroke::new(1.5_f32, INK))
                            .rounding(Rounding::same(14.0))
                            .inner_margin(Margin::same(12.0))
                            .show(ui, |ui| {
                                ui.label(RichText::new("KEYBOARD SHORTCUTS").strong().size(11.5).color(INK));
                                ui.add_space(4.0);
                                ui.label(RichText::new("Space: FX On/Off • N: Next Filter • C: Cloak (3s off) • M: Mirror").size(11.0).color(INK_SOFT));
                            });
                    }
                });
            });

        // BOTTOM EDITORIAL DOCK
        egui::TopBottomPanel::bottom("dock")
            .frame(egui::Frame::none().fill(CARD).inner_margin(Margin::symmetric(16.0, 10.0)).stroke(Stroke::new(1.5_f32, INK)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    let fx_on = self.uniforms.fx_enabled == 1;
                    if pill_button(ui, if fx_on { "Effect: On" } else { "Effect: Off" }, fx_on, VERMILION).clicked() {
                        self.uniforms.fx_enabled = if fx_on { 0 } else { 1 };
                    }
                    let portal = self.uniforms.region_mode == 0;
                    if pill_button(ui, "Portal Ring", portal, INK).clicked() {
                        self.uniforms.region_mode = 0;
                    }
                    if pill_button(ui, "Full Frame", !portal, INK).clicked() {
                        self.uniforms.region_mode = 1;
                    }
                    if pill_button(ui, if self.bg_mode == BgMode::Cloak { "Cloak: Active" } else { "Cloak View" }, self.bg_mode == BgMode::Cloak, PINE).clicked() {
                        self.toggle_cloak_with_delay();
                    }
                    if pill_button(ui, if self.gesture_cfg.enabled { "Gestures: On" } else { "Gestures: Off" }, self.gesture_cfg.enabled, PINE).clicked() {
                        self.gesture_cfg.enabled = !self.gesture_cfg.enabled;
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let mir = self.uniforms.mirror == 1;
                        if pill_button(ui, if mir { "Mirror: On" } else { "Mirror: Off" }, mir, PINE).clicked() {
                            self.uniforms.mirror = if mir { 0 } else { 1 };
                        }
                        if let Some((msg, until)) = &self.toast {
                            if Instant::now() < *until {
                                ui.add_space(8.0);
                                ui.label(RichText::new(msg).strong().size(11.5).color(OXBLOOD));
                            }
                        }
                    });
                });
            });

        // CENTRAL BOTANICAL PINE MONITOR STAGE
        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(PAPER).inner_margin(Margin::same(16.0)))
            .show(ctx, |ui| {
                egui::Frame::none()
                    .fill(PINE)
                    .stroke(Stroke::new(2.0_f32, INK))
                    .rounding(Rounding::same(16.0))
                    .inner_margin(Margin::same(8.0))
                    .show(ui, |ui| {
                        let avail = ui.available_size();
                        let aspect = FRAME_W as f32 / FRAME_H as f32;
                        let w = avail.x.min(avail.y * aspect);
                        let h = w / aspect;

                        ui.centered_and_justified(|ui| {
                            if let Some(tex) = &self.texture {
                                let resp = ui.add(
                                    egui::Image::new((tex.id(), Vec2::new(w, h)))
                                        .sense(egui::Sense::click_and_drag()),
                                );
                                // Drag to move portal ring
                                if resp.dragged() {
                                    if let Some(pos) = resp.interact_pointer_pos() {
                                        let rect = resp.rect;
                                        self.uniforms.portal_center[0] = ((pos.x - rect.left()) / rect.width()).clamp(0.1, 0.9);
                                        self.uniforms.portal_center[1] = ((pos.y - rect.top()) / rect.height()).clamp(0.1, 0.9);
                                    }
                                }
                                // Scroll to resize portal ring
                                if resp.hovered() {
                                    let scroll = ui.input(|i| i.raw_scroll_delta.y);
                                    if scroll.abs() > 0.1 {
                                        self.uniforms.portal_radius = (self.uniforms.portal_radius + scroll * 0.0008).clamp(0.16, 0.52);
                                    }
                                }

                                // Countdown overlay for 5s Auto-Capture or 3s Cloak-Off delay
                                let painter = ui.painter();
                                if self.gesture_cfg.enabled && self.gesture_cfg.show_overlay {
                                    let r = resp.rect;
                                    for h in &self.gesture_tel.hands {
                                        for &(a, b) in &HAND_CONNECTIONS {
                                            let pa = egui::pos2(r.left() + h.landmarks[a].0 * r.width(), r.top() + h.landmarks[a].1 * r.height());
                                            let pb = egui::pos2(r.left() + h.landmarks[b].0 * r.width(), r.top() + h.landmarks[b].1 * r.height());
                                            painter.line_segment([pa, pb], Stroke::new(2.2_f32, MARIGOLD));
                                        }
                                        for (idx, &(lx, ly)) in h.landmarks.iter().enumerate() {
                                            let pt = egui::pos2(r.left() + lx * r.width(), r.top() + ly * r.height());
                                            let is_tip = matches!(idx, 4 | 8 | 12 | 16 | 20);
                                            let rad = if is_tip { 4.8_f32 } else { 3.0_f32 };
                                            let col = if is_tip { VERMILION } else { PAPER };
                                            painter.circle_filled(pt, rad, col);
                                            painter.circle_stroke(pt, rad, Stroke::new(1.2_f32, INK));
                                        }
                                    }
                                    if self.gesture_tel.hands.len() == 2 {
                                        let p0 = egui::pos2(r.left() + self.gesture_tel.hands[0].palm_center.0 * r.width(), r.top() + self.gesture_tel.hands[0].palm_center.1 * r.height());
                                        let p1 = egui::pos2(r.left() + self.gesture_tel.hands[1].palm_center.0 * r.width(), r.top() + self.gesture_tel.hands[1].palm_center.1 * r.height());
                                        painter.line_segment([p0, p1], Stroke::new(2.5_f32, VERMILION));
                                    }
                                    if self.gesture_tel.hold_progress > 0.02 {
                                        let hc = egui::pos2(r.left() + self.gesture_tel.hold_pos.0 * r.width(), r.top() + self.gesture_tel.hold_pos.1 * r.height());
                                        let rad = 26.0;
                                        painter.circle_stroke(hc, rad, Stroke::new(3.0_f32, Color32::from_white_alpha(80)));
                                        let steps = ((self.gesture_tel.hold_progress * 28.0) as usize).max(2);
                                        let mut pts = Vec::with_capacity(steps + 1);
                                        for s in 0..=steps {
                                            let a = -std::f32::consts::FRAC_PI_2 + (s as f32 / 28.0) * std::f32::consts::TAU;
                                            pts.push(egui::pos2(hc.x + a.cos() * rad, hc.y + a.sin() * rad));
                                        }
                                        painter.add(egui::Shape::line(pts, Stroke::new(4.0_f32, VERMILION)));
                                    }
                                    if let Some(pose_lbl) = self.gesture_tel.pose {
                                        let badge = egui::Rect::from_min_size(r.min + Vec2::new(14.0, r.height() - 40.0), Vec2::new(185.0, 26.0));
                                        painter.rect_filled(badge, Rounding::same(13.0), VERMILION);
                                        painter.text(badge.center(), egui::Align2::CENTER_CENTER, pose_lbl, egui::FontId::monospace(11.0), PAPER);
                                    }
                                }
                                if let Some(end) = self.capture_end {
                                    let rem = end.saturating_duration_since(Instant::now()).as_secs() + 1;
                                    painter.rect_filled(resp.rect, Rounding::same(10.0), Color32::from_black_alpha(175));
                                    painter.text(
                                        resp.rect.center() - Vec2::new(0.0, 20.0),
                                        egui::Align2::CENTER_CENTER,
                                        format!("{rem}"),
                                        egui::FontId::proportional(76.0),
                                        PAPER,
                                    );
                                    painter.text(
                                        resp.rect.center() + Vec2::new(0.0, 42.0),
                                        egui::Align2::CENTER_CENTER,
                                        "STEP OUT OF FRAME — CAPTURING EMPTY ROOM",
                                        egui::FontId::proportional(15.0),
                                        MARIGOLD,
                                    );
                                } else if let Some(off_at) = self.cloak_off_at {
                                    let rem = off_at.saturating_duration_since(Instant::now()).as_secs() + 1;
                                    let badge_rect = egui::Rect::from_min_size(resp.rect.min + Vec2::new(14.0, 14.0), Vec2::new(190.0, 28.0));
                                    painter.rect_filled(badge_rect, Rounding::same(14.0), MARIGOLD);
                                    painter.text(
                                        badge_rect.center(),
                                        egui::Align2::CENTER_CENTER,
                                        format!("REAPPEARING IN {rem}s..."),
                                        egui::FontId::monospace(12.0),
                                        INK,
                                    );
                                }
                            }
                        });
                    });
            });

        // FIRST-TIME ON-SCREEN GUIDED TOUR MODAL
        if self.show_tour {
            egui::Window::new("READY FOR KROMA CAM? — FIRST-RUN TOUR")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
                .fixed_size(Vec2::new(520.0, 260.0))
                .show(ctx, |ui| {
                    egui::Frame::none()
                        .fill(OXBLOOD)
                        .rounding(Rounding::same(8.0))
                        .inner_margin(Margin::symmetric(12.0, 8.0))
                        .show(ui, |ui| {
                            ui.label(RichText::new("KROMA CAM v2.2 • THEWHALES INDIA").strong().size(15.0).color(PAPER));
                        });
                    ui.add_space(10.0);
                    match self.tour_step {
                        0 => {
                            ui.label(RichText::new("01. Use KROMA Camera in Zoom, Meet, Chrome & WhatsApp").strong().size(14.0));
                            ui.add_space(4.0);
                            ui.label("• Confirm 'KROMA Camera • Live' is active in the top bar.");
                            ui.label("• Pick 'KROMA Camera' inside Zoom, Google Meet, Chrome, or WhatsApp.");
                            ui.label("• Minimize KROMA CAM during calls (it stays locked at 60 FPS).");
                        }
                        1 => {
                            ui.label(RichText::new("02. 20 GPU Filters & Interactive Portal Ring").strong().size(14.0));
                            ui.add_space(4.0);
                            ui.label("• Choose from 20 real-time GPU filters including realistic FLIR Thermal, Night Vision, Retro VHS, 8-Bit, Blueprint, and Matrix Rain.");
                            ui.label("• Drag on the video to move the portal ring; scroll to resize.");
                            ui.label("• The ring automatically hides when Cloak is active or effects are off.");
                        }
                        2 => {
                            ui.label(RichText::new("03. Save Your Empty Room for Cloak & Thermal IR").strong().size(14.0));
                            ui.add_space(4.0);
                            ui.label("• Click 'Auto-Capture Room (5s)' below and step out of frame.");
                            ui.label("• Your room is saved to disk and auto-loaded on every future launch.");
                            ui.label("• Also lets Thermal IR isolate your body heat from bright room walls!");
                        }
                        _ => {
                            ui.label(RichText::new("04. Hand Gestures Are Already ON!").strong().size(14.0));
                            ui.add_space(4.0);
                            ui.label("• Two Hands Spread / Pinch: Resize the Portal Ring smoothly.");
                            ui.label("• Rock-On (wide horns): Turn filter effect On or Off.");
                            ui.label("• Peace Sign (narrow V): Switch to the next filter (all 20).");
                            ui.label("• Thumbs Up: Cloak ON instantly — Thumbs Up again for 3s reappear delay!");
                        }
                    }
                    ui.add_space(16.0);
                    ui.horizontal(|ui| {
                        if self.tour_step > 0 && pill_button(ui, "<- Back", false, INK).clicked() {
                            self.tour_step -= 1;
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let next_lbl = if self.tour_step == 3 { "Start Studio ->" } else { "Next ->" };
                            if pill_button(ui, next_lbl, true, VERMILION).clicked() {
                                if self.tour_step == 3 { self.finish_tour(); } else { self.tour_step += 1; }
                            }
                            if self.tour_step == 2 && pill_button(ui, "Auto-Capture Room (5s)", true, PINE).clicked() {
                                self.finish_tour();
                                self.tab = StudioTab::Room;
                                self.start_auto_capture();
                            }
                        });
                    });
                });
        }

        ctx.request_repaint();
    }
}
