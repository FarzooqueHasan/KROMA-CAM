use std::collections::VecDeque;
use std::time::{Duration, Instant};

use kroma_core::{FRAME_BYTES, FRAME_H, FRAME_W};

const GW: usize = 160;
const GH: usize = 90;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectedPose {
    None,
    ThumbsUp,
    Peace,
    RockOn,
    TwoHandResize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GestureAction {
    ToggleFx,
    NextFilter,
    ToggleCloak,
    SetPortalRadius(u32), // radius * 1000
}

#[derive(Debug, Clone)]
pub struct HandBlob {
    pub cx: f32,
    pub cy: f32,
    pub min_x: f32,
    pub min_y: f32,
    pub max_x: f32,
    pub max_y: f32,
    pub tips: Vec<(f32, f32)>,
}

#[derive(Debug, Clone, Default)]
pub struct GestureTelemetry {
    pub hands: Vec<HandBlob>,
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

pub struct GestureEngine {
    hold_pose: DetectedPose,
    hold_start: Option<Instant>,
    last_trigger: Instant,
    prev_center: Option<(f32, f32)>,
    resize_active: bool,
    resize_start_dist: f32,
    resize_start_radius: f32,
    resize_cooldown_until: Instant,
    mask: Vec<u8>,
    visited: Vec<u8>,
}

impl GestureEngine {
    pub fn new() -> Self {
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
            mask: vec![0u8; GW * GH],
            visited: vec![0u8; GW * GH],
        }
    }

    /// Analyze a 960x540 RGBA camera frame in < 1 ms using YCbCr skin segmentation,
    /// connected-component hand isolation (excluding head/face), and radial fingertip peak counting.
    pub fn process(
        &mut self,
        rgba: &[u8],
        cfg: &GestureConfig,
        current_radius: f32,
    ) -> (GestureTelemetry, Option<GestureAction>) {
        if !cfg.enabled || rgba.len() != FRAME_BYTES {
            self.reset_hold();
            return (
                GestureTelemetry {
                    status: if cfg.enabled { "Waiting for camera".into() } else { "Gestures Paused".into() },
                    ..Default::default()
                },
                None,
            );
        }

        // 1. Downsample 960x540 -> 160x90 & compute YCbCr skin mask
        let sx_step = (FRAME_W as usize) / GW;
        let sy_step = (FRAME_H as usize) / GH;
        self.mask.fill(0);
        self.visited.fill(0);

        for gy in 0..GH {
            let fy = gy * sy_step;
            for gx in 0..GW {
                let raw_gx = if cfg.mirror { GW - 1 - gx } else { gx };
                let fx = raw_gx * sx_step;
                let idx = (fy * (FRAME_W as usize) + fx) * 4;
                let r = rgba[idx] as f32;
                let g = rgba[idx + 1] as f32;
                let b = rgba[idx + 2] as f32;
                let y = 0.299 * r + 0.587 * g + 0.114 * b;
                let cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b;
                let cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b;
                // Robust multi-tone skin window
                if y > 48.0 && (77.0..=127.0).contains(&cb) && (133.0..=178.0).contains(&cr) {
                    self.mask[gy * GW + gx] = 1;
                }
            }
        }

        // 2. Connected components (BFS) to find candidate blobs
        let mut blobs: Vec<(usize, f32, f32, usize, usize, usize, usize, Vec<(usize, usize)>)> = Vec::new();
        let mut queue: VecDeque<(usize, usize)> = VecDeque::with_capacity(256);

        for y in 0..GH {
            for x in 0..GW {
                let p = y * GW + x;
                if self.mask[p] == 0 || self.visited[p] != 0 {
                    continue;
                }
                self.visited[p] = 1;
                queue.clear();
                queue.push_back((x, y));

                let mut area = 0usize;
                let mut sum_x = 0f32;
                let mut sum_y = 0f32;
                let mut min_x = x;
                let mut max_x = x;
                let mut min_y = y;
                let mut max_y = y;
                let mut boundary: Vec<(usize, usize)> = Vec::new();

                while let Some((cx, cy)) = queue.pop_front() {
                    area += 1;
                    sum_x += cx as f32;
                    sum_y += cy as f32;
                    if cx < min_x { min_x = cx; }
                    if cx > max_x { max_x = cx; }
                    if cy < min_y { min_y = cy; }
                    if cy > max_y { max_y = cy; }

                    let mut is_edge = false;
                    let neighbors = [
                        (cx.wrapping_sub(1), cy),
                        (cx + 1, cy),
                        (cx, cy.wrapping_sub(1)),
                        (cx, cy + 1),
                    ];
                    for (nx, ny) in neighbors {
                        if nx < GW && ny < GH {
                            let np = ny * GW + nx;
                            if self.mask[np] == 1 {
                                if self.visited[np] == 0 {
                                    self.visited[np] = 1;
                                    queue.push_back((nx, ny));
                                }
                            } else {
                                is_edge = true;
                            }
                        } else {
                            is_edge = true;
                        }
                    }
                    if is_edge {
                        boundary.push((cx, cy));
                    }
                }

                // Filter out noise specks (< 90 px) and giant wall blobs (> 3200 px)
                if (95..=3200).contains(&area) {
                    blobs.push((area, sum_x / area as f32, sum_y / area as f32, min_x, min_y, max_x, max_y, boundary));
                }
            }
        }

        // 3. Identify likely face blob (largest central blob) and exclude it so face never triggers gestures
        blobs.sort_by(|a, b| b.0.cmp(&a.0));
        let face_idx = blobs.iter().position(|b| {
            let ncx = b.1 / GW as f32;
            let ncy = b.2 / GH as f32;
            b.0 > 380 && (0.28..=0.72).contains(&ncx) && (0.14..=0.72).contains(&ncy)
        });

        let mut hand_blobs: Vec<(HandBlob, usize, f32)> = Vec::new(); // (blob, area, spread_deg)
        for (idx, (area, cx, cy, min_x, min_y, max_x, max_y, boundary)) in blobs.into_iter().enumerate() {
            if Some(idx) == face_idx {
                continue;
            }
            if hand_blobs.len() >= 2 {
                break;
            }
            let (tips, spread_deg) = extract_upper_tips(cx, cy, &boundary);
            hand_blobs.push((
                HandBlob {
                    cx: cx / GW as f32,
                    cy: cy / GH as f32,
                    min_x: min_x as f32 / GW as f32,
                    min_y: min_y as f32 / GH as f32,
                    max_x: max_x as f32 / GW as f32,
                    max_y: max_y as f32 / GH as f32,
                    tips,
                },
                area,
                spread_deg,
            ));
        }

        let now = Instant::now();
        let mut telemetry = GestureTelemetry {
            hands: hand_blobs.iter().map(|h| h.0.clone()).collect(),
            status: if hand_blobs.is_empty() {
                "Active — show hand".into()
            } else {
                format!("Tracking {} hand(s)", hand_blobs.len())
            },
            ..Default::default()
        };

        // 4. Two-Hand Spread / Pinch Resize (highest priority, collision-free!)
        if hand_blobs.len() == 2 && cfg.resize_enabled {
            let h0 = &hand_blobs[0].0;
            let h1 = &hand_blobs[1].0;
            let dist = ((h0.cx - h1.cx).powi(2) + (h0.cy - h1.cy).powi(2)).sqrt();
            if !self.resize_active {
                self.resize_active = true;
                self.resize_start_dist = dist.max(0.08);
                self.resize_start_radius = current_radius;
                self.reset_hold();
            }
            self.resize_cooldown_until = now + Duration::from_millis(450);
            let scale = dist / self.resize_start_dist;
            let target_r = (self.resize_start_radius * scale).clamp(0.16, 0.52);
            telemetry.pose = Some("2-HAND RESIZE");
            telemetry.status = format!("Resizing ring ({:.0}%)", target_r * 100.0);
            return (telemetry, Some(GestureAction::SetPortalRadius((target_r * 1000.0) as u32)));
        } else {
            self.resize_active = false;
        }

        // Post-resize lockout prevents accidental single-hand triggers when lowering one hand
        if now < self.resize_cooldown_until || hand_blobs.is_empty() {
            self.reset_hold();
            return (telemetry, None);
        }

        // 5. Single-Hand Gesture Classification + Velocity Gate + 420ms Hold-to-Confirm
        let (hand, _area, spread_deg) = &hand_blobs[0];
        let speed = if let Some((px, py)) = self.prev_center {
            ((hand.cx - px).powi(2) + (hand.cy - py).powi(2)).sqrt()
        } else {
            0.0
        };
        self.prev_center = Some((hand.cx, hand.cy));

        // Moving hand rapidly -> pause hold so waving never false-triggers
        if speed > 0.045 {
            self.reset_hold();
            return (telemetry, None);
        }

        let tip_count = hand.tips.len();
        let aspect = (hand.max_y - hand.min_y) / (hand.max_x - hand.min_x).max(0.01);

        let pose = if tip_count == 1 && aspect > 1.05 && cfg.thumb_cloak_enabled {
            DetectedPose::ThumbsUp
        } else if tip_count == 2 && *spread_deg < 44.0 && cfg.cycle_enabled {
            DetectedPose::Peace
        } else if tip_count == 2 && *spread_deg >= 44.0 && cfg.rock_enabled {
            DetectedPose::RockOn
        } else {
            DetectedPose::None
        };

        if pose == DetectedPose::None {
            self.reset_hold();
            return (telemetry, None);
        }

        let label = match pose {
            DetectedPose::ThumbsUp => "THUMBS UP (CLOAK)",
            DetectedPose::Peace => "PEACE (NEXT FILTER)",
            DetectedPose::RockOn => "ROCK-ON (FX TOGGLE)",
            _ => "",
        };
        telemetry.pose = Some(label);
        telemetry.hold_pos = (hand.cx, hand.cy);

        // Cooldown gate (900ms between discrete triggers)
        if now.duration_since(self.last_trigger) < Duration::from_millis(900) {
            self.reset_hold();
            return (telemetry, None);
        }

        if self.hold_pose != pose {
            self.hold_pose = pose;
            self.hold_start = Some(now);
            telemetry.hold_progress = 0.05;
            return (telemetry, None);
        }

        let elapsed_ms = self.hold_start.map(|s| s.elapsed().as_millis() as f32).unwrap_or(0.0);
        let hold_req = 420.0;
        telemetry.hold_progress = (elapsed_ms / hold_req).clamp(0.0, 1.0);

        if elapsed_ms >= hold_req {
            self.last_trigger = now;
            self.reset_hold();
            let action = match pose {
                DetectedPose::ThumbsUp => GestureAction::ToggleCloak,
                DetectedPose::Peace => GestureAction::NextFilter,
                DetectedPose::RockOn => GestureAction::ToggleFx,
                _ => return (telemetry, None),
            };
            return (telemetry, Some(action));
        }

        (telemetry, None)
    }

    fn reset_hold(&mut self) {
        self.hold_pose = DetectedPose::None;
        self.hold_start = None;
    }
}

/// Extract upper fingertip peaks from a hand blob's boundary using 36-bin angular radial profiling.
fn extract_upper_tips(cx: f32, cy: f32, boundary: &[(usize, usize)]) -> (Vec<(f32, f32)>, f32) {
    if boundary.is_empty() {
        return (Vec::new(), 0.0);
    }
    const BINS: usize = 36;
    let mut max_r = [0.0f32; BINS];
    let mut best_pt = [(cx, cy); BINS];
    let mut mean_r = 0.0f32;

    for &(bx, by) in boundary {
        let dx = bx as f32 - cx;
        let dy = by as f32 - cy;
        let r = (dx * dx + dy * dy).sqrt();
        mean_r += r;
        let mut ang = dy.atan2(dx); // -pi .. pi
        if ang < 0.0 {
            ang += std::f32::consts::TAU;
        }
        let bin = ((ang / std::f32::consts::TAU) * BINS as f32) as usize % BINS;
        if r > max_r[bin] {
            max_r[bin] = r;
            best_pt[bin] = (bx as f32, by as f32);
        }
    }
    mean_r /= boundary.len() as f32;

    // Upper hemisphere in screen coordinates is dy < 0 -> angle in (pi .. 2*pi), bins 18..36
    let mut peaks: Vec<(usize, f32, (f32, f32))> = Vec::new();
    for b in 18..BINS {
        let prev = max_r[(b + BINS - 1) % BINS];
        let cur = max_r[b];
        let next = max_r[(b + 1) % BINS];
        if cur > mean_r * 1.32 && cur >= prev && cur >= next {
            peaks.push((b, cur, best_pt[b]));
        }
    }

    // Merge adjacent bins belonging to the same finger
    let mut merged: Vec<(usize, f32, (f32, f32))> = Vec::new();
    for pk in peaks {
        if let Some(last) = merged.last_mut() {
            if pk.0.saturating_sub(last.0) <= 2 {
                if pk.1 > last.1 {
                    *last = pk;
                }
                continue;
            }
        }
        merged.push(pk);
    }

    merged.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    merged.truncate(5);

    let spread_deg = if merged.len() >= 2 {
        let d_bins = (merged[0].0 as i32 - merged[1].0 as i32).abs() as f32;
        d_bins * (360.0 / BINS as f32)
    } else {
        0.0
    };

    let tips = merged
        .into_iter()
        .map(|(_, _, (px, py))| (px / GW as f32, py / GH as f32))
        .collect();

    (tips, spread_deg)
}
