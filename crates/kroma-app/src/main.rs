mod gestures;
mod vcam_pipe;

use gestures::{CameraFrame, GestureAction, GestureConfig, GestureTelemetry, GestureWorker, HAND_CONNECTIONS};

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use eframe::egui::{self, Color32, Margin, RichText, Rounding, Stroke, Vec2};
use eframe::egui_wgpu::wgpu;
use kroma_core::{BgMode, BgStyle, FilterKind, FilterUniforms, GpuFilterPipeline, FRAME_BYTES, FRAME_H, FRAME_W};
use nokhwa::pixel_format::RgbAFormat;
use nokhwa::utils::{ApiBackend, CameraIndex, RequestedFormat, RequestedFormatType};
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

fn save_plate_to_disk(frame: &CameraFrame) {
    let mut bytes = Vec::with_capacity(8 + frame.rgba.len());
    bytes.extend_from_slice(&frame.width.to_le_bytes());
    bytes.extend_from_slice(&frame.height.to_le_bytes());
    bytes.extend_from_slice(&frame.rgba);
    let _ = fs::write(data_dir().join("clean_plate_v22.bin"), bytes);
}

fn load_plate_from_disk() -> Option<CameraFrame> {
    let bytes = fs::read(data_dir().join("clean_plate_v22.bin")).ok()?;
    if bytes.len() < 8 {
        return None;
    }
    let w = u32::from_le_bytes(bytes[0..4].try_into().ok()?);
    let h = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
    let rgba = bytes[8..].to_vec();
    if w > 0 && h > 0 && rgba.len() == (w * h * 4) as usize {
        Some(CameraFrame { rgba, width: w, height: h })
    } else {
        None
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1400.0, 840.0])
            .with_min_inner_size([1000.0, 640.0])
            .with_title("KROMA CAM v2.2 — TheWhales India"),
        ..Default::default()
    };
    eframe::run_native(
        "KROMA CAM",
        options,
        Box::new(|cc| Ok(Box::new(KromaStudioApp::new(cc)))),
    )
}

fn open_best_camera(idx: usize) -> Option<Camera> {
    let fmt = RequestedFormat::new::<RgbAFormat>(RequestedFormatType::AbsoluteHighestFrameRate);
    let mut cam = Camera::new(CameraIndex::Index(idx as u32), fmt).ok()?;
    // Guard against Windows MSMF 1 FPS default bug (#110) by picking best 30-60 FPS format <= 1280px wide
    if let Ok(formats) = cam.compatible_camera_formats() {
        if let Some(best) = formats
            .into_iter()
            .filter(|f| f.resolution().width() >= 640 && f.resolution().width() <= 1280)
            .max_by_key(|f| (f.frame_rate(), f.resolution().width()))
        {
            let _ = cam.set_camera_requset(RequestedFormat::new::<RgbAFormat>(
                RequestedFormatType::Exact(best),
            ));
        }
    }
    let _ = cam.open_stream();
    Some(cam)
}

struct KromaStudioApp {
    gpu: Option<GpuFilterPipeline>,
    preview_tex_id: Option<egui::TextureId>,
    vcam: VCamPipe,
    vcam_scratch: Vec<u8>,
    latest_cam_ui: Arc<Mutex<Option<CameraFrame>>>,
    last_frame_snapshot: Option<CameraFrame>,
    camera_names: Vec<String>,
    selected_cam_idx: usize,
    desired_cam_idx: Arc<AtomicUsize>,
    uniforms: FilterUniforms,
    filter: FilterKind,
    bg_mode: BgMode,
    bg_style: BgStyle,
    has_clean_plate: bool,
    turbo_mode: bool,
    tab: StudioTab,
    capture_end: Option<Instant>,
    cloak_off_at: Option<Instant>,
    gesture_worker: GestureWorker,
    gesture_cfg: GestureConfig,
    gesture_tel: GestureTelemetry,
    show_tour: bool,
    tour_step: usize,
    started_at: Instant,
    last_vcam_readback: Instant,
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

        let camera_names: Vec<String> = nokhwa::query(ApiBackend::Auto)
            .map(|list| {
                list.into_iter()
                    .enumerate()
                    .map(|(i, info)| format!("{}: {}", i + 1, info.human_name()))
                    .collect()
            })
            .unwrap_or_else(|_| vec!["1: Default Webcam".into()]);
        let camera_names = if camera_names.is_empty() {
            vec!["1: Default Webcam".into()]
        } else {
            camera_names
        };

        let latest_cam_ui: Arc<Mutex<Option<CameraFrame>>> = Arc::new(Mutex::new(None));
        let latest_cam_ai: Arc<Mutex<Option<CameraFrame>>> = Arc::new(Mutex::new(None));
        let desired_cam_idx = Arc::new(AtomicUsize::new(0));

        let ui_slot = Arc::clone(&latest_cam_ui);
        let ai_slot = Arc::clone(&latest_cam_ai);
        let cam_idx_bg = Arc::clone(&desired_cam_idx);
        let ctx_wake = cc.egui_ctx.clone();

        // Dedicated camera capture thread: zero per-pixel CPU resize, zero lock held during decode!
        thread::spawn(move || {
            let mut active_idx = cam_idx_bg.load(Ordering::Relaxed);
            let mut cam_opt = open_best_camera(active_idx);
            loop {
                let target_idx = cam_idx_bg.load(Ordering::Relaxed);
                if target_idx != active_idx {
                    active_idx = target_idx;
                    cam_opt = open_best_camera(active_idx);
                }
                let Some(camera) = cam_opt.as_mut() else {
                    thread::sleep(Duration::from_millis(250));
                    continue;
                };
                if let Ok(frame) = camera.frame() {
                    if let Ok(decoded) = frame.decode_image::<RgbAFormat>() {
                        let cf = CameraFrame {
                            width: decoded.width(),
                            height: decoded.height(),
                            rgba: decoded.into_raw(),
                        };
                        if let Ok(mut g) = ai_slot.lock() {
                            *g = Some(cf.clone());
                        }
                        if let Ok(mut g) = ui_slot.lock() {
                            *g = Some(cf);
                        }
                        ctx_wake.request_repaint();
                    }
                } else {
                    thread::sleep(Duration::from_millis(10));
                }
            }
        });

        let mut uniforms = FilterUniforms::default();
        let mut has_clean_plate = false;

        let (mut gpu, preview_tex_id) = if let Some(rs) = &cc.wgpu_render_state {
            let pipeline = GpuFilterPipeline::from_shared(Arc::clone(&rs.device), Arc::clone(&rs.queue));
            let tex_id = rs.renderer.write().register_native_texture(
                &rs.device,
                pipeline.output_view(),
                wgpu::FilterMode::Linear,
            );
            (Some(pipeline), Some(tex_id))
        } else {
            (None, None)
        };

        if let Some(plate) = load_plate_from_disk() {
            if let Some(g) = gpu.as_mut() {
                g.upload_clean_plate(&plate.rgba, plate.width, plate.height);
            }
            has_clean_plate = true;
            uniforms.has_clean_plate = 1;
        }

        let onboard_flag = data_dir().join("onboarded_v22.flag");
        let show_tour = !onboard_flag.exists();
        let gesture_worker = GestureWorker::spawn(latest_cam_ai);

        Self {
            gpu,
            preview_tex_id,
            vcam: VCamPipe::start(),
            vcam_scratch: vec![0u8; FRAME_BYTES],
            latest_cam_ui,
            last_frame_snapshot: None,
            camera_names,
            selected_cam_idx: 0,
            desired_cam_idx,
            uniforms,
            filter: FilterKind::ThermalIr,
            bg_mode: BgMode::Normal,
            bg_style: BgStyle::Blur,
            has_clean_plate,
            turbo_mode: false,
            tab: StudioTab::Filters,
            capture_end: None,
            cloak_off_at: None,
            gesture_worker,
            gesture_cfg: GestureConfig::default(),
            gesture_tel: GestureTelemetry {
                status: "Loading MediaPipe ONNX AI...".into(),
                ..Default::default()
            },
            show_tour,
            tour_step: 0,
            started_at: Instant::now(),
            last_vcam_readback: Instant::now(),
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

    fn select_filter(&mut self, fk: FilterKind) {
        self.filter = fk;
        let (p1, p2, pal) = fk.default_params();
        self.uniforms.param1 = p1;
        self.uniforms.param2 = p2;
        self.uniforms.palette_id = pal;
        self.uniforms.fx_enabled = 1;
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
        if let Some(frame) = self.last_frame_snapshot.clone() {
            if let Some(g) = self.gpu.as_mut() {
                g.upload_clean_plate(&frame.rgba, frame.width, frame.height);
            }
            save_plate_to_disk(&frame);
            self.has_clean_plate = true;
            self.uniforms.has_clean_plate = 1;
            self.push_toast("Empty room saved! Persisted across launches.");
        } else {
            self.push_toast("Waiting for camera frame before capturing room.");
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
            self.push_toast("Cloak View ON (trigger again for 3s reappear delay)");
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
        egui::Button::new(RichText::new(text).color(fg).strong().size(12.0))
            .fill(fill)
            .stroke(Stroke::new(1.5_f32, INK))
            .rounding(Rounding::same(18.0))
            .min_size(Vec2::new(0.0, 28.0)),
    )
}

impl eframe::App for KromaStudioApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Keyboard studio shortcuts
        ctx.input(|i| {
            if i.key_pressed(egui::Key::Space) {
                self.uniforms.fx_enabled = if self.uniforms.fx_enabled == 1 { 0 } else { 1 };
            }
            if i.key_pressed(egui::Key::N) {
                let next = self.filter.next();
                self.select_filter(next);
            }
            if i.key_pressed(egui::Key::C) {
                self.toggle_cloak_with_delay();
            }
            if i.key_pressed(egui::Key::M) {
                self.uniforms.mirror = if self.uniforms.mirror == 1 { 0 } else { 1 };
            }
        });

        if let Some(end) = self.capture_end {
            if Instant::now() >= end {
                self.capture_end = None;
                self.commit_clean_plate();
            }
        }

        if let Some(off_at) = self.cloak_off_at {
            if Instant::now() >= off_at {
                self.cloak_off_at = None;
                self.bg_mode = BgMode::Normal;
                self.push_toast("Cloak View OFF");
            }
        }

        self.uniforms.time = self.started_at.elapsed().as_secs_f32();
        self.uniforms.filter_id = self.filter as u32;
        self.uniforms.bg_mode = self.bg_mode as u32;
        self.uniforms.bg_style = self.bg_style as u32;
        self.uniforms.has_clean_plate = u32::from(self.has_clean_plate);

        // Take newest camera frame in nanoseconds (zero lock held during GPU pass!)
        let fresh_cam = self.latest_cam_ui.lock().ok().and_then(|mut g| g.take());
        if let Some(ref f) = fresh_cam {
            self.last_frame_snapshot = Some(f.clone());
        }

        // Non-blocking zero-copy GPU render + async vcam readback only when vcam is live
        let vcam_interval = if self.turbo_mode {
            Duration::from_millis(33)
        } else {
            Duration::from_millis(16)
        };
        let want_readback = self.vcam.is_live() && self.last_vcam_readback.elapsed() >= vcam_interval;
        if let Some(gpu) = self.gpu.as_mut() {
            let src_ref = fresh_cam
                .as_ref()
                .map(|f| (f.rgba.as_slice(), f.width, f.height));
            let drained = gpu.render_and_poll(
                src_ref,
                &self.uniforms,
                want_readback,
                if self.vcam.is_live() { Some(&mut self.vcam_scratch) } else { None },
            );
            if drained {
                self.vcam.try_send(&self.vcam_scratch);
                self.last_vcam_readback = Instant::now();
            }
        }

        // Poll background MediaPipe ONNX hand worker (non-blocking)
        self.gesture_cfg.mirror = self.uniforms.mirror == 1;
        self.gesture_cfg.turbo_mode = self.turbo_mode;
        let (tel, pending_action) = self
            .gesture_worker
            .sync(&self.gesture_cfg, self.uniforms.portal_radius);
        self.gesture_tel = tel;

        if let Some(act) = pending_action {
            match act {
                GestureAction::ToggleFx => {
                    self.uniforms.fx_enabled = if self.uniforms.fx_enabled == 1 { 0 } else { 1 };
                    self.push_toast(if self.uniforms.fx_enabled == 1 {
                        "Rock-On: Effect ON"
                    } else {
                        "Rock-On: Effect OFF"
                    });
                }
                GestureAction::NextFilter => {
                    let next = self.filter.next();
                    self.select_filter(next);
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

        // FPS telemetry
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

        // TOP EDITORIAL HEADER
        egui::TopBottomPanel::top("header")
            .frame(
                egui::Frame::none()
                    .fill(CARD)
                    .inner_margin(Margin::symmetric(16.0, 10.0))
                    .stroke(Stroke::new(1.5_f32, INK)),
            )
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
                    ui.add_space(4.0);
                    egui::Frame::none()
                        .fill(SAND)
                        .stroke(Stroke::new(1.2_f32, INK))
                        .rounding(Rounding::same(12.0))
                        .inner_margin(Margin::symmetric(10.0, 3.0))
                        .show(ui, |ui| {
                            ui.label(RichText::new(&self.vcam.status).size(11.0).strong().color(INK));
                        });

                    ui.add_space(6.0);
                    let cur_cam_lbl = self
                        .camera_names
                        .get(self.selected_cam_idx)
                        .cloned()
                        .unwrap_or_else(|| "1: Default Webcam".into());
                    let mut switched_cam: Option<String> = None;
                    egui::ComboBox::from_id_salt("cam_picker")
                        .selected_text(RichText::new(cur_cam_lbl).size(11.5).strong())
                        .width(175.0)
                        .show_ui(ui, |ui| {
                            for (i, name) in self.camera_names.iter().enumerate() {
                                if ui.selectable_value(&mut self.selected_cam_idx, i, name).clicked() {
                                    self.desired_cam_idx.store(i, Ordering::Relaxed);
                                    switched_cam = Some(name.clone());
                                }
                            }
                        });
                    if let Some(name) = switched_cam {
                        self.push_toast(format!("Switched camera to {name}"));
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let fps_bg = if self.fps >= 24.0 {
                            PINE
                        } else if self.fps >= 10.0 {
                            MARIGOLD
                        } else {
                            OXBLOOD
                        };
                        let fps_fg = if self.fps >= 10.0 && self.fps < 24.0 { INK } else { PAPER };
                        egui::Frame::none()
                            .fill(fps_bg)
                            .stroke(Stroke::new(1.2_f32, INK))
                            .rounding(Rounding::same(12.0))
                            .inner_margin(Margin::symmetric(10.0, 4.0))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(format!("{:.0} FPS", self.fps))
                                        .monospace()
                                        .strong()
                                        .size(11.5)
                                        .color(fps_fg),
                                );
                            });
                        ui.add_space(6.0);
                        if pill_button(ui, "Guide ->", true, VERMILION).clicked() {
                            self.tour_step = 0;
                            self.show_tour = true;
                        }
                        ui.add_space(6.0);
                        if pill_button(
                            ui,
                            if self.turbo_mode { "Turbo: ON" } else { "Turbo" },
                            self.turbo_mode,
                            OXBLOOD,
                        )
                        .clicked()
                        {
                            self.turbo_mode = !self.turbo_mode;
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
                        ui.label(
                            RichText::new("FPS dropped below 10 — enable Turbo Mode or pause Hand AI for instant 60 FPS.")
                                .color(CARD)
                                .strong(),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if pill_button(ui, "Dismiss", false, CARD).clicked() {
                                self.show_low_fps_alert = false;
                            }
                            if pill_button(ui, "Pause Gestures", false, CARD).clicked() {
                                self.gesture_cfg.enabled = false;
                                self.show_low_fps_alert = false;
                            }
                            if pill_button(ui, "Enable Turbo Mode ->", true, MARIGOLD).clicked() {
                                self.turbo_mode = true;
                                self.show_low_fps_alert = false;
                            }
                        });
                    });
                });
        }

        // RIGHT EDITORIAL 3-TAB STUDIO RAIL
        egui::SidePanel::right("studio_rail")
            .exact_width(375.0)
            .frame(
                egui::Frame::none()
                    .fill(CARD)
                    .inner_margin(Margin::same(14.0))
                    .stroke(Stroke::new(1.5_f32, INK)),
            )
            .show(ctx, |ui| {
                egui::Frame::none()
                    .fill(SAND)
                    .stroke(Stroke::new(1.5_f32, INK))
                    .rounding(Rounding::same(20.0))
                    .inner_margin(Margin::same(4.0))
                    .show(ui, |ui| {
                        ui.columns(3, |cols| {
                            if cols[0]
                                .add(
                                    egui::Button::new(
                                        RichText::new("01 Filters")
                                            .strong()
                                            .color(if self.tab == StudioTab::Filters { CARD } else { INK_SOFT }),
                                    )
                                    .fill(if self.tab == StudioTab::Filters { INK } else { Color32::TRANSPARENT })
                                    .rounding(Rounding::same(16.0))
                                    .min_size(Vec2::new(cols[0].available_width(), 28.0)),
                                )
                                .clicked()
                            {
                                self.tab = StudioTab::Filters;
                            }
                            if cols[1]
                                .add(
                                    egui::Button::new(
                                        RichText::new("02 Room")
                                            .strong()
                                            .color(if self.tab == StudioTab::Room { CARD } else { INK_SOFT }),
                                    )
                                    .fill(if self.tab == StudioTab::Room { INK } else { Color32::TRANSPARENT })
                                    .rounding(Rounding::same(16.0))
                                    .min_size(Vec2::new(cols[1].available_width(), 28.0)),
                                )
                                .clicked()
                            {
                                self.tab = StudioTab::Room;
                            }
                            if cols[2]
                                .add(
                                    egui::Button::new(
                                        RichText::new("03 Hands")
                                            .strong()
                                            .color(if self.tab == StudioTab::Controls { CARD } else { INK_SOFT }),
                                    )
                                    .fill(if self.tab == StudioTab::Controls { INK } else { Color32::TRANSPARENT })
                                    .rounding(Rounding::same(16.0))
                                    .min_size(Vec2::new(cols[2].available_width(), 28.0)),
                                )
                                .clicked()
                            {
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

                        egui::Grid::new("filter_grid").num_columns(2).spacing([8.0, 7.0]).show(ui, |ui| {
                            for (idx, &fk) in FilterKind::ALL.iter().enumerate() {
                                let active = self.filter == fk;
                                let fill = if active { VERMILION } else { PAPER };
                                let fg = if active { CARD } else { INK };
                                let label = format!("{:02}  {}", idx + 1, fk.label());
                                let btn = egui::Button::new(RichText::new(label).strong().size(12.0).color(fg))
                                    .fill(fill)
                                    .stroke(Stroke::new(1.4_f32, INK))
                                    .rounding(Rounding::same(10.0))
                                    .min_size(Vec2::new(164.0, 30.0));
                                if ui.add(btn).clicked() {
                                    self.select_filter(fk);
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
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(format!("{} TWEAKS", self.filter.label().to_uppercase()))
                                            .strong()
                                            .size(12.0)
                                            .color(INK),
                                    );
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        if pill_button(ui, "RESET", false, INK).clicked() {
                                            let (p1, p2, pal) = self.filter.default_params();
                                            self.uniforms.param1 = p1;
                                            self.uniforms.param2 = p2;
                                            self.uniforms.palette_id = pal;
                                            self.uniforms.portal_radius = 0.38;
                                        }
                                    });
                                });
                                ui.add_space(6.0);
                                ui.add(
                                    egui::Slider::new(&mut self.uniforms.portal_radius, 0.16..=0.52)
                                        .text("Portal Size"),
                                );

                                // Contextual per-filter tweak sliders & palettes (100% parity with v1.0.5)
                                match self.filter {
                                    FilterKind::ThermalIr => {
                                        ui.add(egui::Slider::new(&mut self.uniforms.param1, 0.7..=2.2).text("IR Sensitivity"));
                                        ui.add(egui::Slider::new(&mut self.uniforms.param2, 0.0..=1.0).text("Skin Heat Boost"));
                                        ui.add_space(4.0);
                                        ui.horizontal(|ui| {
                                            for (id, name) in [(0u32, "Ironbow"), (1, "WhiteHot"), (2, "Arctic"), (3, "Lava")] {
                                                if pill_button(ui, name, self.uniforms.palette_id == id, VERMILION).clicked() {
                                                    self.uniforms.palette_id = id;
                                                }
                                            }
                                        });
                                    }
                                    FilterKind::StringArt => {
                                        ui.add(egui::Slider::new(&mut self.uniforms.param1, 0.18..=0.70).text("String Density"));
                                        ui.add(egui::Slider::new(&mut self.uniforms.param2, 0.6..=1.8).text("Contrast"));
                                        ui.add_space(4.0);
                                        ui.horizontal(|ui| {
                                            for (id, name) in [(0u32, "Crimson"), (1, "Ink"), (2, "Cyber"), (3, "Gold")] {
                                                if pill_button(ui, name, self.uniforms.palette_id == id, VERMILION).clicked() {
                                                    self.uniforms.palette_id = id;
                                                }
                                            }
                                        });
                                    }
                                    FilterKind::EightBit => {
                                        ui.add(egui::Slider::new(&mut self.uniforms.param1, 4.0..=20.0).text("Pixel Size"));
                                        ui.add_space(4.0);
                                        ui.horizontal(|ui| {
                                            for (id, name) in [(0u32, "PICO-8"), (1, "GameBoy"), (2, "NES"), (3, "Synthwave")] {
                                                if pill_button(ui, name, self.uniforms.palette_id == id, VERMILION).clicked() {
                                                    self.uniforms.palette_id = id;
                                                }
                                            }
                                        });
                                    }
                                    FilterKind::Duotone => {
                                        ui.add_space(4.0);
                                        ui.horizontal(|ui| {
                                            for (id, name) in [(0u32, "Vermilion"), (1, "Cyan/Pink"), (2, "Gold/Ink")] {
                                                if pill_button(ui, name, self.uniforms.palette_id == id, VERMILION).clicked() {
                                                    self.uniforms.palette_id = id;
                                                }
                                            }
                                        });
                                    }
                                    FilterKind::RetroVhs => {
                                        ui.add(egui::Slider::new(&mut self.uniforms.param1, 0.001..=0.02).text("Chroma Shift"));
                                        ui.add(egui::Slider::new(&mut self.uniforms.param2, 0.0..=0.25).text("Tape Grain"));
                                    }
                                    FilterKind::NightVision => {
                                        ui.add(egui::Slider::new(&mut self.uniforms.param1, 0.8..=2.5).text("NV Gain"));
                                    }
                                    FilterKind::Minecraft => {
                                        ui.add(egui::Slider::new(&mut self.uniforms.param1, 10.0..=32.0).text("Voxel Size"));
                                    }
                                    FilterKind::ComicInk => {
                                        ui.add(egui::Slider::new(&mut self.uniforms.param1, 0.08..=0.38).text("Ink Edge"));
                                    }
                                    FilterKind::CyberGlitch => {
                                        ui.add(egui::Slider::new(&mut self.uniforms.param1, 0.02..=0.18).text("Glitch Amount"));
                                    }
                                    FilterKind::Sketch => {
                                        ui.add(egui::Slider::new(&mut self.uniforms.param1, 1.5..=6.0).text("Sketch Darkness"));
                                    }
                                    FilterKind::Kaleidoscope => {
                                        ui.add(egui::Slider::new(&mut self.uniforms.param1, 3.0..=12.0).text("Wedges"));
                                    }
                                    FilterKind::NeonEdge => {
                                        ui.add(egui::Slider::new(&mut self.uniforms.param1, 2.0..=7.5).text("Neon Gain"));
                                    }
                                    FilterKind::PopArt => {
                                        ui.add(egui::Slider::new(&mut self.uniforms.param1, 0.9..=2.2).text("Pop Contrast"));
                                    }
                                    FilterKind::Halftone => {
                                        ui.add(egui::Slider::new(&mut self.uniforms.param1, 5.0..=16.0).text("Dot Size"));
                                    }
                                    FilterKind::OilPaint => {
                                        ui.add(egui::Slider::new(&mut self.uniforms.param1, 3.0..=12.0).text("Color Levels"));
                                    }
                                    FilterKind::CrtMonitor => {
                                        ui.add(egui::Slider::new(&mut self.uniforms.param1, 0.15..=0.65).text("CRT Mask"));
                                    }
                                    FilterKind::Blueprint => {
                                        ui.add(egui::Slider::new(&mut self.uniforms.param1, 0.5..=2.2).text("Blueprint Edge"));
                                    }
                                    FilterKind::MatrixRain => {
                                        ui.add(egui::Slider::new(&mut self.uniforms.param1, 6.0..=18.0).text("Rain Size"));
                                    }
                                    FilterKind::AsciiArt => {
                                        ui.add(egui::Slider::new(&mut self.uniforms.param1, 6.0..=18.0).text("Cell Size"));
                                    }
                                    FilterKind::Clean => {}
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
                                if self.has_clean_plate {
                                    self.bg_mode = BgMode::HideBg;
                                } else {
                                    self.push_toast("Capture your empty room first!");
                                }
                            }
                            if pill_button(ui, "Cloak View", self.bg_mode == BgMode::Cloak, VERMILION).clicked() {
                                self.toggle_cloak_with_delay();
                            }
                        });

                        ui.add_space(10.0);
                        egui::Frame::none()
                            .fill(PAPER)
                            .stroke(Stroke::new(1.5_f32, INK))
                            .rounding(Rounding::same(14.0))
                            .inner_margin(Margin::same(12.0))
                            .show(ui, |ui| {
                                ui.label(RichText::new("HIDE BG BACKDROP STYLE").strong().size(11.5).color(INK));
                                ui.add_space(6.0);
                                ui.horizontal_wrapped(|ui| {
                                    for (st, name) in [
                                        (BgStyle::Blur, "Blur"),
                                        (BgStyle::Dark, "Dark"),
                                        (BgStyle::Green, "Green"),
                                        (BgStyle::Alpha, "Alpha"),
                                        (BgStyle::Studio, "Studio"),
                                    ] {
                                        if pill_button(ui, name, self.bg_style == st, PINE).clicked() {
                                            self.bg_style = st;
                                            if self.has_clean_plate {
                                                self.bg_mode = BgMode::HideBg;
                                            }
                                        }
                                    }
                                });
                            });

                        ui.add_space(10.0);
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
                                        ui.label(
                                            RichText::new(badge)
                                                .monospace()
                                                .strong()
                                                .size(10.0)
                                                .color(if self.has_clean_plate { PINE } else { OXBLOOD }),
                                        );
                                    });
                                });
                                ui.add_space(4.0);
                                ui.label(
                                    RichText::new("Captured once and automatically remembered across launches. Also isolates foreground heat for Thermal IR.")
                                        .size(11.5)
                                        .color(INK_SOFT),
                                );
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
                                ui.add(
                                    egui::Slider::new(&mut self.uniforms.bg_threshold, 0.06..=0.45)
                                        .text("Edge Sensitivity"),
                                );
                            });
                    }
                    StudioTab::Controls => {
                        ui.label(RichText::new("03 / HAND GESTURES (MEDIAPIPE ONNX)").strong().size(13.5).color(INK));
                        ui.add_space(8.0);
                        egui::Frame::none()
                            .fill(PINE)
                            .stroke(Stroke::new(1.5_f32, INK))
                            .rounding(Rounding::same(14.0))
                            .inner_margin(Margin::same(12.0))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.vertical(|ui| {
                                        ui.label(RichText::new("MEDIAPIPE HAND AI").strong().size(12.0).color(PAPER));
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
                                ui.checkbox(&mut self.gesture_cfg.rock_enabled, "02 • Rock-On Horns (Filter On / Off)");
                                ui.checkbox(&mut self.gesture_cfg.cycle_enabled, "03 • Peace Sign V (Next Filter)");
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
                                ui.label(
                                    RichText::new("Space: FX On/Off • N: Next Filter • C: Cloak (3s off) • M: Mirror")
                                        .size(11.0)
                                        .color(INK_SOFT),
                                );
                            });
                    }
                });
            });

        // BOTTOM EDITORIAL DOCK
        egui::TopBottomPanel::bottom("dock")
            .frame(
                egui::Frame::none()
                    .fill(CARD)
                    .inner_margin(Margin::symmetric(16.0, 10.0))
                    .stroke(Stroke::new(1.5_f32, INK)),
            )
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
                    if pill_button(
                        ui,
                        if self.bg_mode == BgMode::Cloak { "Cloak: Active" } else { "Cloak View" },
                        self.bg_mode == BgMode::Cloak,
                        PINE,
                    )
                    .clicked()
                    {
                        self.toggle_cloak_with_delay();
                    }
                    if pill_button(
                        ui,
                        if self.gesture_cfg.enabled { "Gestures: On" } else { "Gestures: Off" },
                        self.gesture_cfg.enabled,
                        PINE,
                    )
                    .clicked()
                    {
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

        // CENTRAL BOTANICAL PINE MONITOR STAGE (ZERO-COPY WGPU TEXTURE)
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
                            if let Some(tex_id) = self.preview_tex_id {
                                let sized = egui::load::SizedTexture::new(tex_id, Vec2::new(w, h));
                                let resp = ui.add(
                                    egui::Image::from_texture(sized).sense(egui::Sense::click_and_drag()),
                                );

                                if resp.dragged() {
                                    if let Some(pos) = resp.interact_pointer_pos() {
                                        let rect = resp.rect;
                                        self.uniforms.portal_center[0] =
                                            ((pos.x - rect.left()) / rect.width()).clamp(0.1, 0.9);
                                        self.uniforms.portal_center[1] =
                                            ((pos.y - rect.top()) / rect.height()).clamp(0.1, 0.9);
                                    }
                                }
                                if resp.hovered() {
                                    let scroll = ui.input(|i| i.raw_scroll_delta.y);
                                    if scroll.abs() > 0.1 {
                                        self.uniforms.portal_radius =
                                            (self.uniforms.portal_radius + scroll * 0.0008).clamp(0.16, 0.52);
                                    }
                                }

                                let painter = ui.painter();
                                let r = resp.rect;

                                // FLIR LWIR Telemetry HUD when Thermal IR is active
                                if self.filter == FilterKind::ThermalIr
                                    && self.uniforms.fx_enabled == 1
                                    && self.bg_mode != BgMode::Cloak
                                {
                                    let c = r.center();
                                    painter.line_segment(
                                        [c - Vec2::new(14.0, 0.0), c + Vec2::new(14.0, 0.0)],
                                        Stroke::new(1.2_f32, Color32::from_white_alpha(180)),
                                    );
                                    painter.line_segment(
                                        [c - Vec2::new(0.0, 14.0), c + Vec2::new(0.0, 14.0)],
                                        Stroke::new(1.2_f32, Color32::from_white_alpha(180)),
                                    );
                                    painter.text(
                                        r.min + Vec2::new(14.0, 14.0),
                                        egui::Align2::LEFT_TOP,
                                        "FLIR LWIR • 36.4°C PEAK  |  22.1°C ROOM",
                                        egui::FontId::monospace(11.0),
                                        MARIGOLD,
                                    );
                                }

                                // 21-Keypoint MediaPipe Hand Skeleton Overlay
                                if self.gesture_cfg.enabled && !self.turbo_mode && self.gesture_cfg.show_overlay {
                                    for hnd in &self.gesture_tel.hands {
                                        for &(a, b) in &HAND_CONNECTIONS {
                                            let pa = egui::pos2(
                                                r.left() + hnd.landmarks[a].0 * r.width(),
                                                r.top() + hnd.landmarks[a].1 * r.height(),
                                            );
                                            let pb = egui::pos2(
                                                r.left() + hnd.landmarks[b].0 * r.width(),
                                                r.top() + hnd.landmarks[b].1 * r.height(),
                                            );
                                            painter.line_segment([pa, pb], Stroke::new(2.2_f32, MARIGOLD));
                                        }
                                        for (idx, &(lx, ly)) in hnd.landmarks.iter().enumerate() {
                                            let pt = egui::pos2(r.left() + lx * r.width(), r.top() + ly * r.height());
                                            let is_tip = matches!(idx, 4 | 8 | 12 | 16 | 20);
                                            let rad = if is_tip { 4.8_f32 } else { 3.0_f32 };
                                            let col = if is_tip { VERMILION } else { PAPER };
                                            painter.circle_filled(pt, rad, col);
                                            painter.circle_stroke(pt, rad, Stroke::new(1.2_f32, INK));
                                        }
                                    }
                                    if self.gesture_tel.hands.len() == 2 {
                                        let p0 = egui::pos2(
                                            r.left() + self.gesture_tel.hands[0].palm_center.0 * r.width(),
                                            r.top() + self.gesture_tel.hands[0].palm_center.1 * r.height(),
                                        );
                                        let p1 = egui::pos2(
                                            r.left() + self.gesture_tel.hands[1].palm_center.0 * r.width(),
                                            r.top() + self.gesture_tel.hands[1].palm_center.1 * r.height(),
                                        );
                                        painter.line_segment([p0, p1], Stroke::new(2.5_f32, VERMILION));
                                    }
                                    if self.gesture_tel.hold_progress > 0.02 {
                                        let hc = egui::pos2(
                                            r.left() + self.gesture_tel.hold_pos.0 * r.width(),
                                            r.top() + self.gesture_tel.hold_pos.1 * r.height(),
                                        );
                                        let rad = 26.0_f32;
                                        painter.circle_stroke(hc, rad, Stroke::new(3.0_f32, Color32::from_white_alpha(80)));
                                        let steps = ((self.gesture_tel.hold_progress * 28.0) as usize).max(2);
                                        let mut pts = Vec::with_capacity(steps + 1);
                                        for s in 0..=steps {
                                            let a = -std::f32::consts::FRAC_PI_2
                                                + (s as f32 / 28.0) * std::f32::consts::TAU;
                                            pts.push(egui::pos2(hc.x + a.cos() * rad, hc.y + a.sin() * rad));
                                        }
                                        painter.add(egui::Shape::line(pts, Stroke::new(4.0_f32, VERMILION)));
                                    }
                                    if let Some(pose_lbl) = self.gesture_tel.pose {
                                        let badge = egui::Rect::from_min_size(
                                            r.min + Vec2::new(14.0, r.height() - 40.0),
                                            Vec2::new(185.0, 26.0),
                                        );
                                        painter.rect_filled(badge, Rounding::same(13.0), VERMILION);
                                        painter.text(
                                            badge.center(),
                                            egui::Align2::CENTER_CENTER,
                                            pose_lbl,
                                            egui::FontId::monospace(11.0),
                                            PAPER,
                                        );
                                    }
                                }

                                // 5s Auto-Capture or 3s Cloak-Off overlays
                                if let Some(end) = self.capture_end {
                                    let rem = end.saturating_duration_since(Instant::now()).as_secs() + 1;
                                    painter.rect_filled(r, Rounding::same(10.0), Color32::from_black_alpha(175));
                                    painter.text(
                                        r.center() - Vec2::new(0.0, 20.0),
                                        egui::Align2::CENTER_CENTER,
                                        format!("{rem}"),
                                        egui::FontId::proportional(76.0),
                                        PAPER,
                                    );
                                    painter.text(
                                        r.center() + Vec2::new(0.0, 42.0),
                                        egui::Align2::CENTER_CENTER,
                                        "STEP OUT OF FRAME — CAPTURING EMPTY ROOM",
                                        egui::FontId::proportional(15.0),
                                        MARIGOLD,
                                    );
                                } else if let Some(off_at) = self.cloak_off_at {
                                    let rem = off_at.saturating_duration_since(Instant::now()).as_secs() + 1;
                                    let badge_rect =
                                        egui::Rect::from_min_size(r.min + Vec2::new(14.0, 14.0), Vec2::new(190.0, 28.0));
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
                            ui.label("• Zero-copy GPU rendering keeps preview locked at 60 FPS.");
                        }
                        1 => {
                            ui.label(RichText::new("02. 20 GPU Filters, Live Tweaks & Interactive Portal Ring").strong().size(14.0));
                            ui.add_space(4.0);
                            ui.label("• Customize every filter with live sliders & palettes (FLIR Thermal, String Art, 8-Bit, Duotone).");
                            ui.label("• Drag on the video to move the portal ring; scroll to resize.");
                            ui.label("• The ring automatically hides when Cloak is active or effects are off.");
                        }
                        2 => {
                            ui.label(RichText::new("03. Save Your Empty Room for Cloak, Hide BG & Thermal IR").strong().size(14.0));
                            ui.add_space(4.0);
                            ui.label("• Click 'Auto-Capture Room (5s)' below and step out of frame.");
                            ui.label("• Unlocks Blur, Dark, Green Screen, Alpha & Studio backdrops plus Cloak View.");
                            ui.label("• Persisted automatically across future launches.");
                        }
                        _ => {
                            ui.label(RichText::new("04. MediaPipe Hand AI Is Already ON!").strong().size(14.0));
                            ui.add_space(4.0);
                            ui.label("• Two Hands Spread / Pinch: Resize the Portal Ring smoothly.");
                            ui.label("• Rock-On Horns: Turn filter effect On or Off.");
                            ui.label("• Peace Sign V: Switch to the next filter (all 20).");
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
                                if self.tour_step == 3 {
                                    self.finish_tour();
                                } else {
                                    self.tour_step += 1;
                                }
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

        // Only force continuous repaint while animated countdowns/toasts are running;
        // otherwise the nokhwa camera thread wakes egui on every new camera frame!
        if self.capture_end.is_some() || self.cloak_off_at.is_some() {
            ctx.request_repaint();
        }
    }
}
