use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use kroma_core::{FRAME_BYTES, FRAME_H, FRAME_W};
use tract_onnx::prelude::*;

const PALM_MODEL_FILE: &str = "palm_detection_mediapipe_2023feb.onnx";
const HAND_MODEL_FILE: &str = "handpose_estimation_mediapipe_2023feb.onnx";

const PALM_IN: usize = 192;
const HAND_IN: usize = 224;
const PALM_SCORE_THRESH: f32 = 0.55;
const PALM_NMS_THRESH: f32 = 0.30;
const HAND_CONF_THRESH: f32 = 0.72;

pub const HAND_CONNECTIONS: [(usize, usize); 21] = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
];

type TractRunnable = SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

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
        }
    }
}

struct SharedState {
    cfg: GestureConfig,
    current_radius: f32,
    telemetry: GestureTelemetry,
    pending_action: Option<GestureAction>,
}

/// Asynchronous background MediaPipe 21-keypoint hand tracking worker.
/// Runs ONNX inference off the main UI/GPU thread so KROMA CAM stays locked at 60 FPS.
pub struct GestureWorker {
    shared: Arc<Mutex<SharedState>>,
}

impl GestureWorker {
    pub fn spawn(latest_cam: Arc<Mutex<Vec<u8>>>) -> Self {
        let shared = Arc::new(Mutex::new(SharedState {
            cfg: GestureConfig::default(),
            current_radius: 0.38,
            telemetry: GestureTelemetry {
                status: "Loading MediaPipe Hand AI...".into(),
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

fn load_onnx(path: &Path) -> TractResult<TractRunnable> {
    tract_onnx::onnx()
        .model_for_path(path)?
        .into_optimized()?
        .into_runnable()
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

fn worker_loop(latest_cam: Arc<Mutex<Vec<u8>>>, shared: Arc<Mutex<SharedState>>) {
    let Some((palm_path, hand_path)) = find_model_paths() else {
        if let Ok(mut st) = shared.lock() {
            st.telemetry.status = "Missing models/*.onnx — reinstall v2.2".into();
        }
        return;
    };

    let palm_model = match load_onnx(&palm_path) {
        Ok(m) => m,
        Err(e) => {
            if let Ok(mut st) = shared.lock() {
                st.telemetry.status = format!("Palm model error: {e}");
                }
            return;
        }
    };

    let hand_model = match load_onnx(&hand_path) {
        Ok(m) => m,
        Err(e) => {
            if let Ok(mut st) = shared.lock() {
                st.telemetry.status = format!("Hand model error: {e}");
                }
            return;
        }
    };

    if let Ok(mut st) = shared.lock() {
        st.telemetry.status = "MediaPipe AI Ready — show hand".into();
    }

    let anchors = generate_ssd_anchors();
    let mut frame_copy = vec![0u8; FRAME_BYTES];
    let mut tracker = GestureStateMachine::new();

    loop {
        let (cfg, current_radius) = {
            if let Ok(st) = shared.lock() {
                (st.cfg.clone(), st.current_radius)
            } else {
                thread::sleep(Duration::from_millis(50));
                continue;
            }
        };

        if !cfg.enabled {
            tracker.reset_all();
            if let Ok(mut st) = shared.lock() {
                st.telemetry = GestureTelemetry {
                    status: "Gestures Paused".into(),
                    ..Default::default()
                };
            }
            thread::sleep(Duration::from_millis(80));
            continue;
        }

        // Snapshot latest camera RGBA frame quickly without holding lock during inference
        let copied = if let Ok(cam) = latest_cam.lock() {
            if cam.len() == FRAME_BYTES {
                frame_copy.copy_from_slice(&cam);
                true
            } else {
                false
            }
        } else {
            false
        };

        if !copied {
            thread::sleep(Duration::from_millis(30));
            continue;
        }

        let raw_hands = detect_hands(&palm_model, &hand_model, &anchors, &frame_copy, cfg.mirror);
        let (tel, action) = tracker.update(raw_hands, &cfg, current_radius);

        if let Ok(mut st) = shared.lock() {
            st.telemetry = tel;
            if let Some(act) = action {
                st.pending_action = Some(act);
            }
        }

        // ~15-20 Hz cadence keeps CPU usage low while feeling instant
        thread::sleep(Duration::from_millis(28));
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

fn sample_rgb_bilinear(rgba: &[u8], x: f32, y: f32, mirror: bool) -> [f32; 3] {
    let w = FRAME_W as f32;
    let h = FRAME_H as f32;
    if x < 0.0 || y < 0.0 || x >= w || y >= h {
        return [0.0, 0.0, 0.0];
    }
    let sx = if mirror { (w - 1.0 - x).clamp(0.0, w - 1.0) } else { x };
    let sy = y.clamp(0.0, h - 1.0);
    let x0 = sx.floor() as usize;
    let y0 = sy.floor() as usize;
    let x1 = (x0 + 1).min(FRAME_W as usize - 1);
    let y1 = (y0 + 1).min(FRAME_H as usize - 1);
    let fx = sx - x0 as f32;
    let fy = sy - y0 as f32;

    let i00 = (y0 * FRAME_W as usize + x0) * 4;
    let i10 = (y0 * FRAME_W as usize + x1) * 4;
    let i01 = (y1 * FRAME_W as usize + x0) * 4;
    let i11 = (y1 * FRAME_W as usize + x1) * 4;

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

fn detect_hands(
    palm_model: &TractRunnable,
    hand_model: &TractRunnable,
    anchors: &[(f32, f32)],
    rgba: &[u8],
    mirror: bool,
) -> Vec<HandSkeleton> {
    let orig_w = FRAME_W as f32;
    let orig_h = FRAME_H as f32;
    let ratio = (PALM_IN as f32 / orig_w).min(PALM_IN as f32 / orig_h);
    let scaled_w = (orig_w * ratio).round() as usize;
    let scaled_h = (orig_h * ratio).round() as usize;
    let pad_left = (PALM_IN - scaled_w) / 2;
    let pad_top = (PALM_IN - scaled_h) / 2;

    // 1. Build 192x192 letterboxed RGB NHWC tensor for Palm Detector
    let mut palm_buf = vec![0.0f32; PALM_IN * PALM_IN * 3];
    for py in 0..scaled_h {
        let dst_y = pad_top + py;
        let src_y = (py as f32 + 0.5) / ratio;
        for px in 0..scaled_w {
            let dst_x = pad_left + px;
            let src_x = (px as f32 + 0.5) / ratio;
            let rgb = sample_rgb_bilinear(rgba, src_x, src_y, mirror);
            let idx = (dst_y * PALM_IN + dst_x) * 3;
            palm_buf[idx] = rgb[0];
            palm_buf[idx + 1] = rgb[1];
            palm_buf[idx + 2] = rgb[2];
        }
    }

    let palm_tensor: Tensor = match tract_ndarray::Array4::from_shape_vec((1, PALM_IN, PALM_IN, 3), palm_buf) {
        Ok(arr) => arr.into(),
        Err(_) => return Vec::new(),
    };

    let palm_out = match palm_model.run(tvec!(palm_tensor.into())) {
        Ok(o) if o.len() >= 2 => o,
        _ => return Vec::new(),
    };

    let o0: Vec<f32> = match palm_out[0].to_array_view::<f32>() {
        Ok(v) => v.iter().copied().collect(),
        Err(_) => return Vec::new(),
    };
    let o1: Vec<f32> = match palm_out[1].to_array_view::<f32>() {
        Ok(v) => v.iter().copied().collect(),
        Err(_) => return Vec::new(),
    };

    // Robustly identify regressors [2016*18] vs scores [2016] regardless of output ordering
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
    let mut palms: Vec<PalmDet> = Vec::new();
    for cand in candidates {
        if palms.iter().all(|kept| iou(kept, &cand) < PALM_NMS_THRESH) {
            palms.push(cand);
            if palms.len() >= 2 {
                break;
            }
        }
    }

    // 2. Run 21-Keypoint Hand Landmark model on each detected palm
    let mut hands = Vec::new();
    for palm in &palms {
        if let Some(skel) = run_hand_landmarks(hand_model, palm, rgba, mirror) {
            hands.push(skel);
        }
    }
    hands
}

fn run_hand_landmarks(
    hand_model: &TractRunnable,
    palm: &PalmDet,
    rgba: &[u8],
    mirror: bool,
) -> Option<HandSkeleton> {
    // Compute upright hand rotation from wrist (kp 0) -> middle finger MCP (kp 2)
    let p1 = palm.kps[0];
    let p2 = palm.kps[2];
    let mut radians = std::f32::consts::FRAC_PI_2 - (-(p2.1 - p1.1)).atan2(p2.0 - p1.0);
    radians -= std::f32::consts::TAU
        * ((radians + std::f32::consts::PI) / std::f32::consts::TAU).floor();

    let alpha = radians.cos();
    let beta = radians.sin();
    let pcx = (palm.x1 + palm.x2) * 0.5;
    let pcy = (palm.y1 + palm.y2) * 0.5;

    // Rotate 7 palm keypoints into upright frame to get tight rotated bounding box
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
    // MediaPipe palm-to-hand box shift [0, -0.4] and enlarge 3.0x
    let rcx = (rmin_x + rmax_x) * 0.5;
    let rcy = (rmin_y + rmax_y) * 0.5 - 0.4 * rh;
    let crop_side = (rw.max(rh) * 3.0).max(48.0);
    let half_crop = crop_side * 0.5;

    // Build 224x224 upright rotated RGB crop via single-pass inverse affine sampling
    let mut hand_buf = vec![0.0f32; HAND_IN * HAND_IN * 3];
    let inv_hand = 1.0 / HAND_IN as f32;
    for v in 0..HAND_IN {
        let ry = rcy - half_crop + (v as f32 + 0.5) * inv_hand * crop_side;
        for u in 0..HAND_IN {
            let rx = rcx - half_crop + (u as f32 + 0.5) * inv_hand * crop_side;
            let src_x = alpha * rx - beta * ry + pcx;
            let src_y = beta * rx + alpha * ry + pcy;
            let rgb = sample_rgb_bilinear(rgba, src_x, src_y, mirror);
            let idx = (v * HAND_IN + u) * 3;
            hand_buf[idx] = rgb[0];
            hand_buf[idx + 1] = rgb[1];
            hand_buf[idx + 2] = rgb[2];
        }
    }

    let hand_tensor: Tensor = tract_ndarray::Array4::from_shape_vec((1, HAND_IN, HAND_IN, 3), hand_buf)
        .ok()?
        .into();
    let out = hand_model.run(tvec!(hand_tensor.into())).ok()?;
    if out.len() < 2 {
        return None;
    }

    let lm_raw: Vec<f32> = out[0].to_array_view::<f32>().ok()?.iter().copied().collect();
    let conf_raw: Vec<f32> = out[1].to_array_view::<f32>().ok()?.iter().copied().collect();
    if lm_raw.len() < 63 || conf_raw.is_empty() {
        return None;
    }

    let conf = conf_raw[0];
    if conf < HAND_CONF_THRESH {
        return None;
    }

    let scale_back = crop_side * inv_hand;
    let orig_w = FRAME_W as f32;
    let orig_h = FRAME_H as f32;
    let mut landmarks = [(0.0f32, 0.0f32); 21];

    for i in 0..21 {
        let lx = lm_raw[i * 3];
        let ly = lm_raw[i * 3 + 1];
        let rx = rcx + (lx - HAND_IN as f32 * 0.5) * scale_back;
        let ry = rcy + (ly - HAND_IN as f32 * 0.5) * scale_back;
        let ox = alpha * rx - beta * ry + pcx;
        let oy = beta * rx + alpha * ry + pcy;
        landmarks[i] = ((ox / orig_w).clamp(0.0, 1.0), (oy / orig_h).clamp(0.0, 1.0));
    }

    // Palm center = midpoint between wrist (0) and middle MCP (9)
    let palm_center = (
        (landmarks[0].0 + landmarks[9].0) * 0.5,
        (landmarks[0].1 + landmarks[9].1) * 0.5,
    );

    Some(HandSkeleton {
        landmarks,
        palm_center,
    })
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
        d_tip_w > d_pip_w * 1.16 && d_tip_m > palm_size * 0.52
    };

    let is_curled = |pip: usize, tip: usize| -> bool {
        dist2d(lm[tip], wrist) < dist2d(lm[pip], wrist) * 1.08
    };

    let idx_ext = is_extended(5, 6, 8);
    let mid_ext = is_extended(9, 10, 12);
    let rng_ext = is_extended(13, 14, 16);
    let pnk_ext = is_extended(17, 18, 20);

    let idx_curled = is_curled(6, 8);
    let mid_curled = is_curled(10, 12);
    let rng_curled = is_curled(14, 16);
    let pnk_curled = is_curled(18, 20);

    // 1. Thumbs Up: thumb tip pointing cleanly UP above IP, MCP, and index knuckle, while all 4 fingers curled
    let thumb_up = lm[4].1 < lm[3].1 - palm_size * 0.10
        && lm[3].1 < lm[2].1
        && lm[4].1 < lm[5].1 - palm_size * 0.14
        && dist2d(lm[4], lm[5]) > palm_size * 0.42;

    if cfg.thumb_cloak_enabled && thumb_up && idx_curled && mid_curled && rng_curled && pnk_curled {
        return DetectedPose::ThumbsUp;
    }

    // 2. Rock-On (Horns): Index + Pinky extended, Middle + Ring curled
    if cfg.rock_enabled && idx_ext && pnk_ext && mid_curled && rng_curled {
        return DetectedPose::RockOn;
    }

    // 3. Peace Sign (V): Index + Middle extended with clear V-spread, Ring + Pinky curled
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
        let alpha = 0.58_f32;
        let mut next = Vec::with_capacity(incoming.len());
        for mut h in incoming {
            if let Some(prev) = self
                .smoothed_hands
                .iter()
                .min_by(|a, b| {
                    dist2d(a.palm_center, h.palm_center)
                        .partial_cmp(&dist2d(b.palm_center, h.palm_center))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
            {
                if dist2d(prev.palm_center, h.palm_center) < 0.18 {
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
                "MediaPipe AI Active — show hand".into()
            } else {
                format!("MediaPipe tracking {} hand(s)", hands.len())
            },
            hands: hands.clone(),
            ..Default::default()
        };

        // 1. Two-Hand Spread / Pinch Resize (highest priority, collision-free)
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

        // 2. Single-Hand 21-Landmark Pose Classification + Velocity Gate + 420ms Hold-to-Confirm
        let hand = &hands[0];
        let speed = self
            .prev_center
            .map(|p| dist2d(hand.palm_center, p))
            .unwrap_or(0.0);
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
            _ => "",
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

        let elapsed_ms = self
            .hold_start
            .map(|s| s.elapsed().as_millis() as f32)
            .unwrap_or(0.0);
        let hold_req = 420.0_f32;
        tel.hold_progress = (elapsed_ms / hold_req).clamp(0.0, 1.0);

        if elapsed_ms >= hold_req {
            self.last_trigger = now;
            self.reset_hold();
            let action = match pose {
                DetectedPose::ThumbsUp => GestureAction::ToggleCloak,
                DetectedPose::Peace => GestureAction::NextFilter,
                DetectedPose::RockOn => GestureAction::ToggleFx,
                _ => return (tel, None),
            };
            return (tel, Some(action));
        }

        (tel, None)
    }
}
