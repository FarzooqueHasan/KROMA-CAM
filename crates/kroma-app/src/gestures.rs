use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use ndarray::Array4;
use ort::{
    inputs,
    session::{builder::GraphOptimizationLevel, Session},
    value::TensorRef,
};

const PALM_MODEL_FILE: &str = "palm_detection_mediapipe_2023feb.onnx";
const HAND_MODEL_FILE: &str = "handpose_estimation_mediapipe_2023feb.onnx";

const PALM_IN: usize = 192;
const HAND_IN: usize = 224;
const PALM_SCORE_THRESH: f32 = 0.55;
const PALM_NMS_THRESH: f32 = 0.30;
const HAND_CONF_THRESH: f32 = 0.70;
const PALM_REDETECT_INTERVAL: u32 = 20;

pub const HAND_CONNECTIONS: [(usize, usize); 21] = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
];

#[derive(Debug, Clone)]
pub struct CameraFrame {
    pub rgba: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectedPose {
    None,
    ThumbsUp,
    Peace,
    RockOn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GestureAction {
    ToggleFx,
    NextFilter,
    ToggleCloak,
    SetPortalRadius(u32), // radius * 1000
}

#[derive(Debug, Clone)]
pub struct HandSkeleton {
    pub landmarks: [(f32, f32); 21], // normalized 0..1 screen coords
    pub palm_center: (f32, f32),
}

#[derive(Debug, Clone, Default)]
pub struct GestureTelemetry {
    pub hands: Vec<HandSkeleton>,
    pub pose: Option<&'static str>,
    pub hold_progress: f32, // 0.0 .. 1.0
    pub hold_pos: (f32, f32),
    pub status: String,
}

#[derive(Debug, Clone)]
pub struct GestureConfig {
    pub enabled: bool,
    pub resize_enabled: bool,
    pub rock_enabled: bool,
    pub cycle_enabled: bool,
    pub thumb_cloak_enabled: bool,
    pub show_overlay: bool,
    pub mirror: bool,
    pub turbo_mode: bool,
}

impl Default for GestureConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            resize_enabled: true,
            rock_enabled: true,
            cycle_enabled: true,
            thumb_cloak_enabled: true,
            show_overlay: true,
            mirror: true,
            turbo_mode: false,
        }
    }
}

struct SharedState {
    cfg: GestureConfig,
    current_radius: f32,
    telemetry: GestureTelemetry,
    pending_action: Option<GestureAction>,
}

/// High-performance ONNX Runtime (ort 2.0.0-rc.15) MediaPipe Hand Tracker.
/// Runs on 1 non-spinning background thread (~3-5 ms/frame) with MediaPipe's official
/// ROI tracking-by-detection feedback loop so the 60 FPS GPU preview is never affected.
pub struct GestureWorker {
    shared: Arc<Mutex<SharedState>>,
}

impl GestureWorker {
    pub fn spawn(latest_cam: Arc<Mutex<Option<CameraFrame>>>) -> Self {
        let shared = Arc::new(Mutex::new(SharedState {
            cfg: GestureConfig::default(),
            current_radius: 0.38,
            telemetry: GestureTelemetry {
                status: "Loading MediaPipe ONNX AI...".into(),
                ..Default::default()
            },
            pending_action: None,
        }));

        let shared_bg = Arc::clone(&shared);
        thread::spawn(move || worker_loop(latest_cam, shared_bg));

        Self { shared }
    }

    pub fn sync(
        &self,
        cfg: &GestureConfig,
        current_radius: f32,
    ) -> (GestureTelemetry, Option<GestureAction>) {
        if let Ok(mut st) = self.shared.lock() {
            st.cfg = cfg.clone();
            st.current_radius = current_radius;
            let tel = st.telemetry.clone();
            let act = st.pending_action.take();
            (tel, act)
        } else {
            (GestureTelemetry::default(), None)
        }
    }
}

fn find_model_paths() -> Option<(PathBuf, PathBuf)> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            dirs.push(parent.join("models"));
        }
    }
    dirs.push(PathBuf::from("models"));
    if let Some(appdata) = std::env::var_os("APPDATA") {
        dirs.push(PathBuf::from(appdata).join("KromaCam").join("models"));
    }
    if let Some(home) = std::env::var_os("HOME") {
        dirs.push(PathBuf::from(home).join(".config").join("KromaCam").join("models"));
    }

    for dir in dirs {
        let palm = dir.join(PALM_MODEL_FILE);
        let hand = dir.join(HAND_MODEL_FILE);
        if palm.exists() && hand.exists() {
            return Some((palm, hand));
        }
    }
    None
}

fn build_ort_session(env: &ort::environment::Environment, path: &Path) -> ort::Result<Session> {
    Session::builder(env)?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_intra_threads(1)?
        .with_inter_threads(1)?
        .with_intra_op_spinning(false)?
        .with_inter_op_spinning(false)?
        .with_parallel_execution(false)?
        .commit_from_file(path)
}

fn generate_ssd_anchors() -> Vec<(f32, f32)> {
    let mut anchors = Vec::with_capacity(2016);
    for (grid, repeats) in [(24usize, 2usize), (12usize, 6usize)] {
        for y in 0..grid {
            let cy = (y as f32 + 0.5) / grid as f32;
            for x in 0..grid {
                let cx = (x as f32 + 0.5) / grid as f32;
                for _ in 0..repeats {
                    anchors.push((cx, cy));
                }
            }
        }
    }
    anchors
}

#[derive(Clone, Copy)]
struct HandRoi {
    cx: f32,       // center x in pixels
    cy: f32,       // center y in pixels
    side: f32,     // square crop side in pixels
    radians: f32,  // rotation angle
}

fn worker_loop(latest_cam: Arc<Mutex<Option<CameraFrame>>>, shared: Arc<Mutex<SharedState>>) {
    let Some((palm_path, hand_path)) = find_model_paths() else {
        if let Ok(mut st) = shared.lock() {
            st.telemetry.status = "Missing models/*.onnx — reinstall v2.2".into();
        }
        return;
    };

    let env = match ort::init().build() {
        Ok(e) => e,
        Err(e) => {
            if let Ok(mut st) = shared.lock() {
                st.telemetry.status = format!("ONNX init error: {e}");
            }
            return;
        }
    };

    let mut palm_model = match build_ort_session(&env, &palm_path) {
        Ok(m) => m,
        Err(e) => {
            if let Ok(mut st) = shared.lock() {
                st.telemetry.status = format!("Palm model error: {e}");
            }
            return;
        }
    };

    let mut hand_model = match build_ort_session(&env, &hand_path) {
        Ok(m) => m,
        Err(e) => {
            if let Ok(mut st) = shared.lock() {
                st.telemetry.status = format!("Hand model error: {e}");
            }
            return;
        }
    };

    if let Ok(mut st) = shared.lock() {
        st.telemetry.status = "MediaPipe ONNX Ready — show hand".into();
    }

    let anchors = generate_ssd_anchors();
    let mut palm_input = Array4::<f32>::zeros((1, PALM_IN, PALM_IN, 3));
    let mut hand_input = Array4::<f32>::zeros((1, HAND_IN, HAND_IN, 3));
    let mut tracker = GestureStateMachine::new();
    let mut tracked_rois: Vec<HandRoi> = Vec::new();
    let mut frames_since_palm: u32 = PALM_REDETECT_INTERVAL;

    loop {
        let (cfg, current_radius) = {
            if let Ok(st) = shared.lock() {
                (st.cfg.clone(), st.current_radius)
            } else {
                thread::sleep(Duration::from_millis(60));
                continue;
            }
        };

        if !cfg.enabled || cfg.turbo_mode {
            tracker.reset_all();
            tracked_rois.clear();
            frames_since_palm = PALM_REDETECT_INTERVAL;
            if let Ok(mut st) = shared.lock() {
                st.telemetry = GestureTelemetry {
                    status: if cfg.turbo_mode {
                        "Paused (Turbo Mode ON)".into()
                    } else {
                        "Gestures Paused".into()
                    },
                    ..Default::default()
                };
            }
            thread::sleep(Duration::from_millis(120));
            continue;
        }

        // Non-blocking snapshot of latest camera frame
        let frame_opt = latest_cam.lock().ok().and_then(|g| g.clone());
        let Some(frame) = frame_opt else {
            thread::sleep(Duration::from_millis(40));
            continue;
        };

        // MediaPipe ROI Tracking-by-Detection:
        // Only run palm_detection when 0 hands are tracked, or every 20 frames (to detect a 2nd hand).
        let need_palm = tracked_rois.is_empty()
            || (tracked_rois.len() < 2 && frames_since_palm >= PALM_REDETECT_INTERVAL);

        if need_palm {
            frames_since_palm = 0;
            let new_rois = run_palm_detection(
                &mut palm_model,
                &mut palm_input,
                &anchors,
                &frame,
                cfg.mirror,
            );
            // Merge new palm ROIs with existing tracked ROIs without duplicating
            for r in new_rois {
                let duplicate = tracked_rois.iter().any(|existing| {
                    let dx = existing.cx - r.cx;
                    let dy = existing.cy - r.cy;
                    (dx * dx + dy * dy).sqrt() < existing.side.max(r.side) * 0.45
                });
                if !duplicate && tracked_rois.len() < 2 {
                    tracked_rois.push(r);
                }
            }
        } else {
            frames_since_palm += 1;
        }

        // Run 21-keypoint hand landmark model on tracked ROIs and update ROIs for next frame
        let mut hands = Vec::with_capacity(tracked_rois.len());
        let mut next_rois = Vec::with_capacity(tracked_rois.len());

        for roi in &tracked_rois {
            if let Some((skel, next_roi)) =
                run_hand_landmarks(&mut hand_model, &mut hand_input, *roi, &frame, cfg.mirror)
            {
                hands.push(skel);
                next_rois.push(next_roi);
            }
        }
        tracked_rois = next_rois;

        let (tel, action) = tracker.update(hands, &cfg, current_radius);
        if let Ok(mut st) = shared.lock() {
            st.telemetry = tel;
            if let Some(act) = action {
                st.pending_action = Some(act);
            }
        }

        // ~18 Hz cadence: ~4ms inference + 50ms sleep = <7% of 1 CPU core!
        thread::sleep(Duration::from_millis(50));
    }
}

#[derive(Clone)]
struct PalmDet {
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    kps: [(f32, f32); 7],
    score: f32,
}

fn sample_rgb_bilinear(frame: &CameraFrame, x: f32, y: f32, mirror: bool) -> [f32; 3] {
    let w = frame.width as f32;
    let h = frame.height as f32;
    if x < 0.0 || y < 0.0 || x >= w || y >= h {
        return [0.0, 0.0, 0.0];
    }
    let sx = if mirror { (w - 1.0 - x).clamp(0.0, w - 1.0) } else { x };
    let sy = y.clamp(0.0, h - 1.0);
    let x0 = sx.floor() as usize;
    let y0 = sy.floor() as usize;
    let max_x = (frame.width as usize).saturating_sub(1);
    let max_y = (frame.height as usize).saturating_sub(1);
    let x1 = (x0 + 1).min(max_x);
    let y1 = (y0 + 1).min(max_y);
    let fx = sx - x0 as f32;
    let fy = sy - y0 as f32;

    let stride = frame.width as usize;
    let i00 = (y0 * stride + x0) * 4;
    let i10 = (y0 * stride + x1) * 4;
    let i01 = (y1 * stride + x0) * 4;
    let i11 = (y1 * stride + x1) * 4;
    let rgba = &frame.rgba;

    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let top = rgba[i00 + c] as f32 * (1.0 - fx) + rgba[i10 + c] as f32 * fx;
        let bot = rgba[i01 + c] as f32 * (1.0 - fx) + rgba[i11 + c] as f32 * fx;
        out[c] = (top * (1.0 - fy) + bot * fy) / 255.0;
    }
    out
}

fn iou(a: &PalmDet, b: &PalmDet) -> f32 {
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2);
    let iy2 = a.y2.min(b.y2);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    let area_a = (a.x2 - a.x1).max(0.0) * (a.y2 - a.y1).max(0.0);
    let area_b = (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0);
    inter / (area_a + area_b - inter + 1e-6)
}

fn palm_to_roi(palm: &PalmDet) -> HandRoi {
    let p1 = palm.kps[0];
    let p2 = palm.kps[2];
    let mut radians = std::f32::consts::FRAC_PI_2 - (-(p2.1 - p1.1)).atan2(p2.0 - p1.0);
    radians -= std::f32::consts::TAU
        * ((radians + std::f32::consts::PI) / std::f32::consts::TAU).floor();

    let alpha = radians.cos();
    let beta = radians.sin();
    let pcx = (palm.x1 + palm.x2) * 0.5;
    let pcy = (palm.y1 + palm.y2) * 0.5;

    let mut rmin_x = f32::MAX;
    let mut rmax_x = f32::MIN;
    let mut rmin_y = f32::MAX;
    let mut rmax_y = f32::MIN;
    for &(kx, ky) in &palm.kps {
        let dx = kx - pcx;
        let dy = ky - pcy;
        let rx = alpha * dx + beta * dy;
        let ry = -beta * dx + alpha * dy;
        rmin_x = rmin_x.min(rx);
        rmax_x = rmax_x.max(rx);
        rmin_y = rmin_y.min(ry);
        rmax_y = rmax_y.max(ry);
    }

    let rw = (rmax_x - rmin_x).max(12.0);
    let rh = (rmax_y - rmin_y).max(12.0);
    let rcx = (rmin_x + rmax_x) * 0.5;
    let rcy = (rmin_y + rmax_y) * 0.5 - 0.4 * rh;
    let side = (rw.max(rh) * 3.0).max(52.0);

    // Transform rotated ROI center back to pixel coordinates
    let cx = alpha * rcx - beta * rcy + pcx;
    let cy = beta * rcx + alpha * rcy + pcy;

    HandRoi { cx, cy, side, radians }
}

fn landmarks_to_roi(lm_px: &[(f32, f32); 21]) -> HandRoi {
    // MediaPipe HandLandmarksToRectCalculator: scale=2.0, shift_y=-0.1, square_long=true
    let p1 = lm_px[0]; // wrist
    let p2 = lm_px[9]; // middle MCP
    let mut radians = std::f32::consts::FRAC_PI_2 - (-(p2.1 - p1.1)).atan2(p2.0 - p1.0);
    radians -= std::f32::consts::TAU
        * ((radians + std::f32::consts::PI) / std::f32::consts::TAU).floor();

    let alpha = radians.cos();
    let beta = radians.sin();

    let mut rmin_x = f32::MAX;
    let mut rmax_x = f32::MIN;
    let mut rmin_y = f32::MAX;
    let mut rmax_y = f32::MIN;
    for &(x, y) in lm_px {
        let rx = alpha * x + beta * y;
        let ry = -beta * x + alpha * y;
        rmin_x = rmin_x.min(rx);
        rmax_x = rmax_x.max(rx);
        rmin_y = rmin_y.min(ry);
        rmax_y = rmax_y.max(ry);
    }

    let rw = (rmax_x - rmin_x).max(20.0);
    let rh = (rmax_y - rmin_y).max(20.0);
    let rcx = (rmin_x + rmax_x) * 0.5;
    let rcy = (rmin_y + rmax_y) * 0.5 - 0.1 * rh;
    let side = (rw.max(rh) * 2.0).max(56.0);

    let cx = alpha * rcx - beta * rcy;
    let cy = beta * rcx + alpha * rcy;
    HandRoi { cx, cy, side, radians }
}

fn run_palm_detection(
    palm_model: &mut Session,
    palm_input: &mut Array4<f32>,
    anchors: &[(f32, f32)],
    frame: &CameraFrame,
    mirror: bool,
) -> Vec<HandRoi> {
    let orig_w = frame.width as f32;
    let orig_h = frame.height as f32;
    let ratio = (PALM_IN as f32 / orig_w).min(PALM_IN as f32 / orig_h);
    let scaled_w = (orig_w * ratio).round() as usize;
    let scaled_h = (orig_h * ratio).round() as usize;
    let pad_left = (PALM_IN - scaled_w) / 2;
    let pad_top = (PALM_IN - scaled_h) / 2;

    palm_input.fill(0.0);
    for py in 0..scaled_h {
        let dst_y = pad_top + py;
        let src_y = (py as f32 + 0.5) / ratio;
        for px in 0..scaled_w {
            let dst_x = pad_left + px;
            let src_x = (px as f32 + 0.5) / ratio;
            let rgb = sample_rgb_bilinear(frame, src_x, src_y, mirror);
            palm_input[[0, dst_y, dst_x, 0]] = rgb[0];
            palm_input[[0, dst_y, dst_x, 1]] = rgb[1];
            palm_input[[0, dst_y, dst_x, 2]] = rgb[2];
        }
    }

    let Ok(tensor_ref) = TensorRef::from_array_view(&*palm_input) else {
        return Vec::new();
    };
    let Ok(outputs) = palm_model.run(inputs!["input_1" => tensor_ref]) else {
        return Vec::new();
    };
    if outputs.len() < 2 {
        return Vec::new();
    }

    let Ok(arr0) = outputs[0].try_extract_array::<f32>() else { return Vec::new(); };
    let Ok(arr1) = outputs[1].try_extract_array::<f32>() else { return Vec::new(); };
    let o0: Vec<f32> = arr0.iter().copied().collect();
    let o1: Vec<f32> = arr1.iter().copied().collect();

    let (regs, scores) = if o0.len() == 2016 * 18 && o1.len() == 2016 {
        (&o0, &o1)
    } else if o1.len() == 2016 * 18 && o0.len() == 2016 {
        (&o1, &o0)
    } else {
        return Vec::new();
    };

    let scale = orig_w.max(orig_h);
    let pad_bias_x = pad_left as f32 / ratio;
    let pad_bias_y = pad_top as f32 / ratio;
    let inv_in = 1.0 / PALM_IN as f32;

    let mut candidates: Vec<PalmDet> = Vec::new();
    for (i, &(ax, ay)) in anchors.iter().enumerate() {
        let logit = scores[i].clamp(-40.0, 40.0);
        let score = 1.0 / (1.0 + (-logit).exp());
        if score < PALM_SCORE_THRESH {
            continue;
        }
        let base = i * 18;
        let cx = ax + regs[base] * inv_in;
        let cy = ay + regs[base + 1] * inv_in;
        let bw = regs[base + 2] * inv_in;
        let bh = regs[base + 3] * inv_in;

        let x1 = (cx - bw * 0.5) * scale - pad_bias_x;
        let y1 = (cy - bh * 0.5) * scale - pad_bias_y;
        let x2 = (cx + bw * 0.5) * scale - pad_bias_x;
        let y2 = (cy + bh * 0.5) * scale - pad_bias_y;

        let mut kps = [(0.0f32, 0.0f32); 7];
        for k in 0..7 {
            let kx = (ax + regs[base + 4 + k * 2] * inv_in) * scale - pad_bias_x;
            let ky = (ay + regs[base + 4 + k * 2 + 1] * inv_in) * scale - pad_bias_y;
            kps[k] = (kx, ky);
        }

        candidates.push(PalmDet { x1, y1, x2, y2, kps, score });
    }

    candidates.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    let mut kept: Vec<PalmDet> = Vec::new();
    for cand in candidates {
        if kept.iter().all(|k| iou(k, &cand) < PALM_NMS_THRESH) {
            kept.push(cand);
            if kept.len() >= 2 {
                break;
            }
        }
    }

    kept.iter().map(palm_to_roi).collect()
}

fn run_hand_landmarks(
    hand_model: &mut Session,
    hand_input: &mut Array4<f32>,
    roi: HandRoi,
    frame: &CameraFrame,
    mirror: bool,
) -> Option<(HandSkeleton, HandRoi)> {
    let alpha = roi.radians.cos();
    let beta = roi.radians.sin();
    let half = roi.side * 0.5;
    let inv_hand = 1.0 / HAND_IN as f32;

    for v in 0..HAND_IN {
        let ry = -half + (v as f32 + 0.5) * inv_hand * roi.side;
        for u in 0..HAND_IN {
            let rx = -half + (u as f32 + 0.5) * inv_hand * roi.side;
            let src_x = alpha * rx - beta * ry + roi.cx;
            let src_y = beta * rx + alpha * ry + roi.cy;
            let rgb = sample_rgb_bilinear(frame, src_x, src_y, mirror);
            hand_input[[0, v, u, 0]] = rgb[0];
            hand_input[[0, v, u, 1]] = rgb[1];
            hand_input[[0, v, u, 2]] = rgb[2];
        }
    }

    let tensor_ref = TensorRef::from_array_view(&*hand_input).ok()?;
    let outputs = hand_model.run(inputs!["input_1" => tensor_ref]).ok()?;
    if outputs.len() < 2 {
        return None;
    }

    let lm_arr = outputs[0].try_extract_array::<f32>().ok()?;
    let conf_arr = outputs[1].try_extract_array::<f32>().ok()?;
    let lm_raw: Vec<f32> = lm_arr.iter().copied().collect();
    let conf = conf_arr.iter().next().copied().unwrap_or(0.0);

    if lm_raw.len() < 63 || conf < HAND_CONF_THRESH {
        return None;
    }

    let scale_back = roi.side * inv_hand;
    let orig_w = frame.width as f32;
    let orig_h = frame.height as f32;
    let mut lm_px = [(0.0f32, 0.0f32); 21];
    let mut landmarks = [(0.0f32, 0.0f32); 21];

    for i in 0..21 {
        let lx = lm_raw[i * 3];
        let ly = lm_raw[i * 3 + 1];
        let rx = (lx - HAND_IN as f32 * 0.5) * scale_back;
        let ry = (ly - HAND_IN as f32 * 0.5) * scale_back;
        let ox = alpha * rx - beta * ry + roi.cx;
        let oy = beta * rx + alpha * ry + roi.cy;
        lm_px[i] = (ox, oy);
        landmarks[i] = ((ox / orig_w).clamp(0.0, 1.0), (oy / orig_h).clamp(0.0, 1.0));
    }

    let next_roi = landmarks_to_roi(&lm_px);
    let palm_center = (
        (landmarks[0].0 + landmarks[9].0) * 0.5,
        (landmarks[0].1 + landmarks[9].1) * 0.5,
    );

    Some((HandSkeleton { landmarks, palm_center }, next_roi))
}

fn dist2d(a: (f32, f32), b: (f32, f32)) -> f32 {
    let dx = a.0 - b.0;
    let dy = a.1 - b.1;
    (dx * dx + dy * dy).sqrt()
}

fn classify_single_hand(lm: &[(f32, f32); 21], cfg: &GestureConfig) -> DetectedPose {
    let wrist = lm[0];
    let palm_size = dist2d(wrist, lm[9]).max(0.025);

    let is_extended = |mcp: usize, pip: usize, tip: usize| -> bool {
        let d_tip_w = dist2d(lm[tip], wrist);
        let d_pip_w = dist2d(lm[pip], wrist);
        let d_tip_m = dist2d(lm[tip], lm[mcp]);
        d_tip_w > d_pip_w * 1.15 && d_tip_m > palm_size * 0.50
    };

    let is_curled = |pip: usize, tip: usize| -> bool {
        dist2d(lm[tip], wrist) < dist2d(lm[pip], wrist) * 1.10
    };

    let idx_ext = is_extended(5, 6, 8);
    let mid_ext = is_extended(9, 10, 12);
    let pnk_ext = is_extended(17, 18, 20);

    let idx_curled = is_curled(6, 8);
    let mid_curled = is_curled(10, 12);
    let rng_curled = is_curled(14, 16);
    let pnk_curled = is_curled(18, 20);

    // 1. Thumbs Up (Cloak toggle)
    let thumb_up = lm[4].1 < lm[3].1 - palm_size * 0.10
        && lm[3].1 < lm[2].1
        && lm[4].1 < lm[5].1 - palm_size * 0.14
        && dist2d(lm[4], lm[5]) > palm_size * 0.40;

    if cfg.thumb_cloak_enabled && thumb_up && idx_curled && mid_curled && rng_curled && pnk_curled {
        return DetectedPose::ThumbsUp;
    }

    // 2. Rock-On (Horns: FX On/Off)
    if cfg.rock_enabled && idx_ext && pnk_ext && mid_curled && rng_curled {
        return DetectedPose::RockOn;
    }

    // 3. Peace Sign (V: Next Filter)
    let v_gap = dist2d(lm[8], lm[12]);
    if cfg.cycle_enabled && idx_ext && mid_ext && rng_curled && pnk_curled && v_gap > palm_size * 0.24 {
        return DetectedPose::Peace;
    }

    DetectedPose::None
}

struct GestureStateMachine {
    hold_pose: DetectedPose,
    hold_start: Option<Instant>,
    last_trigger: Instant,
    prev_center: Option<(f32, f32)>,
    resize_active: bool,
    resize_start_dist: f32,
    resize_start_radius: f32,
    resize_cooldown_until: Instant,
    smoothed_hands: Vec<HandSkeleton>,
}

impl GestureStateMachine {
    fn new() -> Self {
        let now = Instant::now();
        Self {
            hold_pose: DetectedPose::None,
            hold_start: None,
            last_trigger: now - Duration::from_secs(5),
            prev_center: None,
            resize_active: false,
            resize_start_dist: 0.25,
            resize_start_radius: 0.38,
            resize_cooldown_until: now - Duration::from_secs(5),
            smoothed_hands: Vec::new(),
        }
    }

    fn reset_hold(&mut self) {
        self.hold_pose = DetectedPose::None;
        self.hold_start = None;
    }

    fn reset_all(&mut self) {
        self.reset_hold();
        self.resize_active = false;
        self.prev_center = None;
        self.smoothed_hands.clear();
    }

    fn smooth_hands(&mut self, incoming: Vec<HandSkeleton>) -> Vec<HandSkeleton> {
        if incoming.is_empty() {
            self.smoothed_hands.clear();
            return Vec::new();
        }
        let alpha = 0.60_f32;
        let mut next = Vec::with_capacity(incoming.len());
        for mut h in incoming {
            if let Some(prev) = self.smoothed_hands.iter().min_by(|a, b| {
                dist2d(a.palm_center, h.palm_center)
                    .partial_cmp(&dist2d(b.palm_center, h.palm_center))
                    .unwrap_or(std::cmp::Ordering::Equal)
            }) {
                if dist2d(prev.palm_center, h.palm_center) < 0.20 {
                    for i in 0..21 {
                        h.landmarks[i].0 = prev.landmarks[i].0 * (1.0 - alpha) + h.landmarks[i].0 * alpha;
                        h.landmarks[i].1 = prev.landmarks[i].1 * (1.0 - alpha) + h.landmarks[i].1 * alpha;
                    }
                    h.palm_center = (
                        (h.landmarks[0].0 + h.landmarks[9].0) * 0.5,
                        (h.landmarks[0].1 + h.landmarks[9].1) * 0.5,
                    );
                }
            }
            next.push(h);
        }
        self.smoothed_hands = next.clone();
        next
    }

    fn update(
        &mut self,
        raw_hands: Vec<HandSkeleton>,
        cfg: &GestureConfig,
        current_radius: f32,
    ) -> (GestureTelemetry, Option<GestureAction>) {
        let hands = self.smooth_hands(raw_hands);
        let now = Instant::now();

        let mut tel = GestureTelemetry {
            status: if hands.is_empty() {
                "MediaPipe ONNX Active — show hand".into()
            } else {
                format!("Tracking {} hand(s) (ROI lock)", hands.len())
            },
            hands: hands.clone(),
            ..Default::default()
        };

        if hands.len() == 2 && cfg.resize_enabled {
            let d = dist2d(hands[0].palm_center, hands[1].palm_center);
            if !self.resize_active {
                self.resize_active = true;
                self.resize_start_dist = d.max(0.08);
                self.resize_start_radius = current_radius;
                self.reset_hold();
            }
            self.resize_cooldown_until = now + Duration::from_millis(450);
            let scale = d / self.resize_start_dist;
            let target_r = (self.resize_start_radius * scale).clamp(0.16, 0.52);
            tel.pose = Some("2-HAND RESIZE");
            tel.status = format!("Resizing portal ({:.0}%)", target_r * 100.0);
            return (tel, Some(GestureAction::SetPortalRadius((target_r * 1000.0) as u32)));
        } else {
            self.resize_active = false;
        }

        if now < self.resize_cooldown_until || hands.is_empty() {
            self.reset_hold();
            if hands.is_empty() {
                self.prev_center = None;
            }
            return (tel, None);
        }

        let hand = &hands[0];
        let speed = self.prev_center.map(|p| dist2d(hand.palm_center, p)).unwrap_or(0.0);
        self.prev_center = Some(hand.palm_center);

        if speed > 0.055 {
            self.reset_hold();
            return (tel, None);
        }

        let pose = classify_single_hand(&hand.landmarks, cfg);
        if pose == DetectedPose::None {
            self.reset_hold();
            return (tel, None);
        }

        let label = match pose {
            DetectedPose::ThumbsUp => "THUMBS UP (CLOAK)",
            DetectedPose::Peace => "PEACE (NEXT FILTER)",
            DetectedPose::RockOn => "ROCK-ON (FX TOGGLE)",
            DetectedPose::None => "",
        };
        tel.pose = Some(label);
        tel.hold_pos = hand.palm_center;

        if now.duration_since(self.last_trigger) < Duration::from_millis(900) {
            self.reset_hold();
            return (tel, None);
        }

        if self.hold_pose != pose {
            self.hold_pose = pose;
            self.hold_start = Some(now);
            tel.hold_progress = 0.05;
            return (tel, None);
        }

        let elapsed_ms = self.hold_start.map(|s| s.elapsed().as_millis() as f32).unwrap_or(0.0);
        let hold_req = 420.0_f32;
        tel.hold_progress = (elapsed_ms / hold_req).clamp(0.0, 1.0);

        if elapsed_ms >= hold_req {
            self.last_trigger = now;
            self.reset_hold();
            let action = match pose {
                DetectedPose::ThumbsUp => GestureAction::ToggleCloak,
                DetectedPose::Peace => GestureAction::NextFilter,
                DetectedPose::RockOn => GestureAction::ToggleFx,
                DetectedPose::None => return (tel, None),
            };
            return (tel, Some(action));
        }

        (tel, None)
    }
}
