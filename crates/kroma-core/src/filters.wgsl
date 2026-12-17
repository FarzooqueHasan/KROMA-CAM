// KROMA CAM v2.2 GPU Filter & Cloak Pipeline (WGSL - Metal / DirectX 12 / Vulkan)
// 20 real-time GPU filters + Cloak/Hide Background + Foreground-Aware FLIR Thermal at 60 FPS.

struct Uniforms {
    resolution: vec2<f32>,
    time: f32,
    filter_id: u32,
    portal_center: vec2<f32>,
    portal_radius: f32,
    region_mode: u32,       // 0 = portal ring, 1 = full frame
    fx_enabled: u32,
    mirror: u32,
    bg_mode: u32,           // 0 = normal, 1 = hide bg, 2 = cloak
    has_clean_plate: u32,
    thermal_palette: u32,   // 0 = Ironbow, 1 = WhiteHot, 2 = Arctic, 3 = Lava
    thermal_gain: f32,
    thermal_skin: f32,      // 0.0 .. 1.0
    bg_threshold: f32,      // 0.05 .. 0.45
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var bg_tex: texture_2d<f32>;
@group(0) @binding(2) var src_samp: sampler;
@group(0) @binding(3) var<uniform> u: Uniforms;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
    var pts = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 3.0,  1.0)
    );
    let p = pts[idx];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
    return out;
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.299, 0.587, 0.114));
}

fn hash12(p: vec2<f32>) -> f32 {
    let h = dot(p, vec2<f32>(127.1, 311.7));
    return fract(sin(h) * 43758.5453123);
}

fn sample_cam(uv: vec2<f32>) -> vec3<f32> {
    let muv = select(uv, vec2<f32>(1.0 - uv.x, uv.y), u.mirror == 1u);
    return textureSample(src_tex, src_samp, clamp(muv, vec2<f32>(0.0), vec2<f32>(1.0))).rgb;
}

fn sample_bg(uv: vec2<f32>) -> vec3<f32> {
    let muv = select(uv, vec2<f32>(1.0 - uv.x, uv.y), u.mirror == 1u);
    return textureSample(bg_tex, src_samp, clamp(muv, vec2<f32>(0.0), vec2<f32>(1.0))).rgb;
}

fn sobel_edge(uv: vec2<f32>) -> f32 {
    let px = vec2<f32>(1.5) / u.resolution;
    let l1 = luma(sample_cam(uv + vec2<f32>(px.x, 0.0)));
    let l2 = luma(sample_cam(uv - vec2<f32>(px.x, 0.0)));
    let l3 = luma(sample_cam(uv + vec2<f32>(0.0, px.y)));
    let l4 = luma(sample_cam(uv - vec2<f32>(0.0, px.y)));
    return abs(l1 - l2) + abs(l3 - l4);
}

fn ironbow(v: f32) -> vec3<f32> {
    let t = clamp(v, 0.0, 1.0);
    if (t < 0.20) { return mix(vec3<f32>(0.02, 0.01, 0.07), vec3<f32>(0.18, 0.04, 0.36), t / 0.20); }
    if (t < 0.45) { return mix(vec3<f32>(0.18, 0.04, 0.36), vec3<f32>(0.70, 0.13, 0.38), (t - 0.20) / 0.25); }
    if (t < 0.72) { return mix(vec3<f32>(0.70, 0.13, 0.38), vec3<f32>(0.96, 0.52, 0.09), (t - 0.45) / 0.27); }
    if (t < 0.90) { return mix(vec3<f32>(0.96, 0.52, 0.09), vec3<f32>(1.00, 0.92, 0.42), (t - 0.72) / 0.18); }
    return mix(vec3<f32>(1.00, 0.92, 0.42), vec3<f32>(1.00, 1.00, 0.98), (t - 0.90) / 0.10);
}

fn arctic_ir(v: f32) -> vec3<f32> {
    let t = clamp(v, 0.0, 1.0);
    if (t < 0.35) { return mix(vec3<f32>(0.02, 0.05, 0.19), vec3<f32>(0.06, 0.38, 0.68), t / 0.35); }
    if (t < 0.68) { return mix(vec3<f32>(0.06, 0.38, 0.68), vec3<f32>(0.92, 0.66, 0.20), (t - 0.35) / 0.33); }
    return mix(vec3<f32>(0.92, 0.66, 0.20), vec3<f32>(1.00, 0.97, 0.90), (t - 0.68) / 0.32);
}

fn lava_ir(v: f32) -> vec3<f32> {
    let t = clamp(v, 0.0, 1.0);
    if (t < 0.45) { return mix(vec3<f32>(0.02, 0.02, 0.03), vec3<f32>(0.64, 0.09, 0.06), t / 0.45); }
    if (t < 0.80) { return mix(vec3<f32>(0.64, 0.09, 0.06), vec3<f32>(0.98, 0.68, 0.12), (t - 0.45) / 0.35); }
    return mix(vec3<f32>(0.98, 0.68, 0.12), vec3<f32>(1.00, 1.00, 0.96), (t - 0.80) / 0.20);
}

// Upgraded Realistic LWIR / FLIR Thermal Camera:
// Suppresses bright static walls/ceilings and elevates living skin & foreground body warmth!
fn fx_thermal(rgb: vec3<f32>, uv: vec2<f32>, fg_mask: f32) -> vec3<f32> {
    let y = luma(rgb);
    let max_c = max(rgb.r, max(rgb.g, rgb.b));
    let min_c = min(rgb.r, min(rgb.g, rgb.b));
    let sat = select(0.0, (max_c - min_c) / max_c, max_c > 0.001);

    // YCbCr skin-emissivity probability
    let cb = 0.5 - 0.168736 * rgb.r - 0.331264 * rgb.g + 0.5 * rgb.b;
    let cr = 0.5 + 0.5 * rgb.r - 0.418688 * rgb.g - 0.081312 * rgb.b;
    let dcr = (cr - 0.585) / 0.095;
    let dcb = (cb - 0.420) / 0.085;
    let skin_prob = exp(-0.5 * (dcr * dcr + dcb * dcb));

    // Bright desaturated walls/ceilings stay cool instead of glowing hotter than skin
    let wall_penalty = smoothstep(0.60, 0.92, y) * (1.0 - smoothstep(0.10, 0.32, sat));
    let center_bias = 1.0 - smoothstep(0.25, 0.85, length(uv - vec2<f32>(0.5, 0.55)));

    var base_heat = (y * 0.42 + skin_prob * (0.48 * u.thermal_skin + 0.22) + center_bias * 0.10) - wall_penalty * 0.34;
    if (u.has_clean_plate == 1u) {
        // When room background is saved, lock room walls to cool 21C-25C and human subject to warm 32C-38C
        base_heat = mix(0.14 + y * 0.16, 0.48 + skin_prob * 0.40 * u.thermal_skin + y * 0.18, fg_mask);
    }

    let noise = (hash12(uv * u.resolution + vec2<f32>(u.time * 17.0, u.time * 9.0)) - 0.5) * 0.025;
    let heat = clamp((base_heat - 0.42) * u.thermal_gain + 0.46 + noise, 0.0, 1.0);

    if (u.thermal_palette == 1u) { return vec3<f32>(heat); }
    if (u.thermal_palette == 2u) { return arctic_ir(heat); }
    if (u.thermal_palette == 3u) { return lava_ir(heat); }
    return ironbow(heat);
}

fn fx_night_vision(rgb: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let y = luma(rgb);
    let scint = (hash12(uv * u.resolution + vec2<f32>(u.time * 60.0, 3.1)) - 0.5) * 0.15;
    let v = clamp(pow(y, 0.72) * 1.55 + scint, 0.0, 1.0);
    let d = length((uv - vec2<f32>(0.5, 0.5)) * vec2<f32>(u.resolution.x / u.resolution.y, 1.0));
    let vig = smoothstep(0.95, 0.42, d);
    return vec3<f32>(v * v * 0.36, v, v * 0.44) * vig;
}

fn fx_retro_vhs(uv: vec2<f32>) -> vec3<f32> {
    let glitch_y = fract(u.time * 0.18);
    let jitter = select(0.0, sin(uv.y * 120.0 + u.time * 35.0) * 0.008, abs(uv.y - glitch_y) < 0.018);
    let shift = 0.0045;
    let r = sample_cam(uv + vec2<f32>(-shift + jitter, 0.0)).r * 1.08;
    let g = sample_cam(uv + vec2<f32>(jitter, 0.0)).g * 1.01;
    let b = sample_cam(uv + vec2<f32>(shift + jitter, 0.0)).b * 0.90;
    let scan = select(1.0, 0.82, (u32(uv.y * u.resolution.y) % 3u) == 0u);
    return clamp(vec3<f32>(r, g, b) * scan, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn fx_8bit(uv: vec2<f32>) -> vec3<f32> {
    let grid = vec2<f32>(120.0, 68.0);
    let q = floor(uv * grid) / grid;
    return floor(sample_cam(q) * 5.0 + 0.5) / 5.0;
}

fn fx_minecraft(uv: vec2<f32>) -> vec3<f32> {
    let grid = vec2<f32>(54.0, 30.0);
    let cell = floor(uv * grid);
    let local = fract(uv * grid);
    let col = floor(sample_cam((cell + 0.5) / grid) * 6.0) / 6.0;
    let bevel = select(1.0, 0.78, local.x < 0.08 || local.y < 0.08 || local.x > 0.92 || local.y > 0.92);
    return col * bevel;
}

fn fx_string_art(rgb: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let y = luma(rgb);
    let p = uv * u.resolution;
    let l1 = abs(sin((p.x + p.y) * 0.35));
    let l2 = abs(sin((p.x - p.y) * 0.35));
    let l3 = abs(sin(p.x * 0.45));
    var thread = 1.0;
    if (y < 0.72 && l1 < 0.22) { thread = 0.25; }
    if (y < 0.48 && l2 < 0.24) { thread = 0.14; }
    if (y < 0.28 && l3 < 0.28) { thread = 0.06; }
    let paper = vec3<f32>(0.95, 0.93, 0.89);
    let crimson = vec3<f32>(0.78, 0.12, 0.14);
    return mix(crimson, paper, thread);
}

fn fx_comic(rgb: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let quant = floor(rgb * 4.5 + 0.3) / 4.5;
    let edge = sobel_edge(uv);
    return select(quant * 1.1, vec3<f32>(0.06, 0.06, 0.06), edge > 0.20);
}

fn fx_glitch(uv: vec2<f32>) -> vec3<f32> {
    let band = floor(uv.y * 28.0);
    let rnd = hash12(vec2<f32>(band, floor(u.time * 12.0)));
    let off = select(0.0, (rnd - 0.5) * 0.09, rnd > 0.80);
    let r = sample_cam(uv + vec2<f32>(off + 0.008, 0.0)).r;
    let g = sample_cam(uv + vec2<f32>(off, 0.0)).g;
    let b = sample_cam(uv + vec2<f32>(off - 0.008, 0.0)).b;
    return vec3<f32>(r, g, b);
}

fn fx_sketch(uv: vec2<f32>) -> vec3<f32> {
    let edge = clamp(sobel_edge(uv) * 3.4, 0.0, 1.0);
    let v = 1.0 - edge;
    return vec3<f32>(v * 0.96, v * 0.94, v * 0.89);
}

fn fx_kaleidoscope(uv: vec2<f32>) -> vec3<f32> {
    let p = uv - vec2<f32>(0.5, 0.5);
    let r = length(p);
    let ang = atan2(p.y, p.x) + u.time * 0.22;
    let sector = 3.14159265 / 4.0;
    let a = abs(((ang % (sector * 2.0)) + sector * 2.0) % (sector * 2.0) - sector);
    let kuv = vec2<f32>(0.5) + vec2<f32>(cos(a), sin(a)) * r;
    return sample_cam(kuv);
}

fn fx_neon(uv: vec2<f32>) -> vec3<f32> {
    let edge = clamp(sobel_edge(uv) * 4.2, 0.0, 1.0);
    let c = mix(vec3<f32>(0.02, 0.02, 0.06), mix(vec3<f32>(0.0, 0.95, 1.0), vec3<f32>(1.0, 0.18, 0.65), uv.x), edge);
    return c;
}

fn fx_popart(uv: vec2<f32>) -> vec3<f32> {
    let q = fract(uv * 2.0);
    let y = clamp((luma(sample_cam(q)) - 0.15) * 1.4, 0.0, 1.0);
    let right = uv.x > 0.5;
    let bottom = uv.y > 0.5;
    if (!right && !bottom) { return mix(vec3<f32>(0.09, 0.04, 0.24), vec3<f32>(1.0, 0.82, 0.12), y); }
    if (right && !bottom)  { return mix(vec3<f32>(0.06, 0.22, 0.16), vec3<f32>(1.0, 0.29, 0.13), y); }
    if (!right && bottom)  { return mix(vec3<f32>(0.36, 0.04, 0.22), vec3<f32>(0.18, 0.92, 0.86), y); }
    return mix(vec3<f32>(0.08, 0.08, 0.08), vec3<f32>(0.96, 0.93, 0.88), y);
}

fn fx_halftone(rgb: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let grid = vec2<f32>(110.0, 62.0);
    let local = fract(uv * grid) - 0.5;
    let y = luma(rgb);
    let dot_r = (1.0 - y) * 0.52;
    let ink = select(1.0, 0.10, length(local) < dot_r);
    return vec3<f32>(0.95, 0.93, 0.88) * ink;
}

fn fx_oilpaint(rgb: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let q = floor(rgb * 6.0 + 0.25) / 6.0;
    let weave = select(0.0, 0.04, (u32(uv.x * u.resolution.x) % 4u == 0u) || (u32(uv.y * u.resolution.y) % 4u == 0u));
    return clamp(q * 1.08 + weave, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn fx_duotone(rgb: vec3<f32>) -> vec3<f32> {
    let t = clamp((luma(rgb) - 0.12) * 1.28, 0.0, 1.0);
    return mix(vec3<f32>(0.086, 0.141, 0.114), vec3<f32>(1.0, 0.294, 0.133), t);
}

fn fx_crt(rgb: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let sub = u32(uv.x * u.resolution.x) % 3u;
    let mask = select(select(vec3<f32>(0.72, 0.72, 1.15), vec3<f32>(0.72, 1.15, 0.72), sub == 1u), vec3<f32>(1.15, 0.72, 0.72), sub == 0u);
    let scan = select(1.06, 0.72, (u32(uv.y * u.resolution.y) % 2u) == 1u);
    return clamp(rgb * mask * scan, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn fx_blueprint(uv: vec2<f32>) -> vec3<f32> {
    let edge = sobel_edge(uv);
    let grid = select(0.0, 0.08, (u32(uv.x * u.resolution.x) % 32u == 0u) || (u32(uv.y * u.resolution.y) % 32u == 0u));
    let base = vec3<f32>(0.055 + grid, 0.25 + grid, 0.54 + grid);
    return mix(base, vec3<f32>(0.92, 0.97, 1.0), smoothstep(0.08, 0.22, edge));
}

fn fx_matrix(rgb: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let cols = 72.0;
    let col_id = floor(uv.x * cols);
    let speed = 0.25 + hash12(vec2<f32>(col_id, 1.7)) * 0.45;
    let drop_y = fract(uv.y - u.time * speed + hash12(vec2<f32>(col_id, 9.2)));
    let trail = smoothstep(0.45, 0.0, drop_y);
    let y = luma(rgb);
    let g = clamp(y * 0.85 + trail * 0.55, 0.0, 1.0);
    return vec3<f32>(g * 0.14, g, g * 0.34);
}

fn fx_ascii(uv: vec2<f32>) -> vec3<f32> {
    let grid = vec2<f32>(96.0, 54.0);
    let cell = floor(uv * grid);
    let local = fract(uv * grid);
    let y = luma(sample_cam((cell + 0.5) / grid));
    let bar = select(0.0, 1.0, local.x > (0.5 - y * 0.42) && local.x < (0.5 + y * 0.42) && local.y > 0.15 && local.y < 0.85);
    return vec3<f32>(0.12, 0.92, 0.65) * bar * (0.4 + y * 0.6);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let cam = sample_cam(in.uv);
    let clean = sample_bg(in.uv);
    let diff = length(cam - clean);
    let fg_mask = smoothstep(u.bg_threshold * 0.6, u.bg_threshold * 1.4, diff);

    // Cloak View: show only saved empty room background, hide portal ring!
    if (u.bg_mode == 2u && u.has_clean_plate == 1u) {
        return vec4<f32>(clean, 1.0);
    }

    // Hide Background: replace static room with deep Botanical Pine studio backdrop
    var base = cam;
    if (u.bg_mode == 1u && u.has_clean_plate == 1u) {
        let studio = mix(vec3<f32>(0.086, 0.141, 0.114), vec3<f32>(0.14, 0.21, 0.17), in.uv.y);
        base = mix(studio, cam, fg_mask);
    }

    // Filter Off or No Filter: return base with NO portal ring
    if (u.fx_enabled == 0u || u.filter_id == 0u) {
        return vec4<f32>(base, 1.0);
    }

    var fx = base;
    if      (u.filter_id == 1u)  { fx = fx_thermal(base, in.uv, fg_mask); }
    else if (u.filter_id == 2u)  { fx = fx_night_vision(base, in.uv); }
    else if (u.filter_id == 3u)  { fx = fx_retro_vhs(in.uv); }
    else if (u.filter_id == 4u)  { fx = fx_8bit(in.uv); }
    else if (u.filter_id == 5u)  { fx = fx_minecraft(in.uv); }
    else if (u.filter_id == 6u)  { fx = fx_string_art(base, in.uv); }
    else if (u.filter_id == 7u)  { fx = fx_comic(base, in.uv); }
    else if (u.filter_id == 8u)  { fx = fx_glitch(in.uv); }
    else if (u.filter_id == 9u)  { fx = fx_sketch(in.uv); }
    else if (u.filter_id == 10u) { fx = fx_kaleidoscope(in.uv); }
    else if (u.filter_id == 11u) { fx = fx_neon(in.uv); }
    else if (u.filter_id == 12u) { fx = fx_popart(in.uv); }
    else if (u.filter_id == 13u) { fx = fx_halftone(base, in.uv); }
    else if (u.filter_id == 14u) { fx = fx_oilpaint(base, in.uv); }
    else if (u.filter_id == 15u) { fx = fx_duotone(base); }
    else if (u.filter_id == 16u) { fx = fx_crt(base, in.uv); }
    else if (u.filter_id == 17u) { fx = fx_blueprint(in.uv); }
    else if (u.filter_id == 18u) { fx = fx_matrix(base, in.uv); }
    else if (u.filter_id == 19u) { fx = fx_ascii(in.uv); }

    if (u.region_mode == 1u) {
        return vec4<f32>(fx, 1.0);
    }

    let px = in.uv * u.resolution;
    let center = u.portal_center * u.resolution;
    let dist = distance(px, center);
    let r = u.portal_radius * u.resolution.y;
    if (dist < r) {
        return vec4<f32>(fx, 1.0);
    }
    if (abs(dist - r) < 2.2) {
        return vec4<f32>(0.95, 0.93, 0.89, 1.0);
    }
    return vec4<f32>(base, 1.0);
}
