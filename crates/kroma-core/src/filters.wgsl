// KROMA CAM v2.2 GPU Filter, Room & Cloak Pipeline (WGSL - DirectX 12 / Metal / Vulkan)
// Zero-copy 60 FPS GPU pipeline: 20 parameterized filters + 5 Hide-BG styles + Cloak + Foreground-Aware FLIR Thermal.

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
    palette_id: u32,        // shared palette index (Thermal 0..3, StringArt 0..3, 8-Bit 0..3, Duotone 0..2)
    bg_style: u32,          // 0 = Blur, 1 = Dark, 2 = Green, 3 = Alpha, 4 = Studio
    param1: f32,            // primary filter tweak slider
    param2: f32,            // secondary filter tweak slider
    bg_threshold: f32,      // 0.05 .. 0.45
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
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

fn fx_thermal(rgb: vec3<f32>, uv: vec2<f32>, fg_mask: f32) -> vec3<f32> {
    let gain = max(u.param1, 0.5);
    let skin_boost = clamp(u.param2, 0.0, 1.0);
    let y = luma(rgb);
    let max_c = max(rgb.r, max(rgb.g, rgb.b));
    let min_c = min(rgb.r, min(rgb.g, rgb.b));
    let sat = select(0.0, (max_c - min_c) / max_c, max_c > 0.001);

    let cb = 0.5 - 0.168736 * rgb.r - 0.331264 * rgb.g + 0.5 * rgb.b;
    let cr = 0.5 + 0.5 * rgb.r - 0.418688 * rgb.g - 0.081312 * rgb.b;
    let dcr = (cr - 0.585) / 0.095;
    let dcb = (cb - 0.420) / 0.085;
    let skin_prob = exp(-0.5 * (dcr * dcr + dcb * dcb));

    let wall_penalty = smoothstep(0.60, 0.92, y) * (1.0 - smoothstep(0.10, 0.32, sat));
    let center_bias = 1.0 - smoothstep(0.25, 0.85, length(uv - vec2<f32>(0.5, 0.55)));

    var base_heat = (y * 0.42 + skin_prob * (0.48 * skin_boost + 0.22) + center_bias * 0.10) - wall_penalty * 0.34;
    if (u.has_clean_plate == 1u) {
        base_heat = mix(0.14 + y * 0.16, 0.48 + skin_prob * 0.40 * skin_boost + y * 0.18, fg_mask);
    }

    let noise = (hash12(uv * u.resolution + vec2<f32>(u.time * 17.0, u.time * 9.0)) - 0.5) * 0.025;
    let heat = clamp((base_heat - 0.42) * gain + 0.46 + noise, 0.0, 1.0);

    if (u.palette_id == 1u) { return vec3<f32>(heat); }
    if (u.palette_id == 2u) { return arctic_ir(heat); }
    if (u.palette_id == 3u) { return lava_ir(heat); }
    return ironbow(heat);
}

fn fx_night_vision(rgb: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let nv_gain = clamp(u.param1, 0.8, 2.5);
    let y = luma(rgb);
    let scint = (hash12(uv * u.resolution + vec2<f32>(u.time * 60.0, 3.1)) - 0.5) * 0.14;
    let v = clamp(pow(y, 0.72) * nv_gain + scint, 0.0, 1.0);
    let d = length((uv - vec2<f32>(0.5, 0.5)) * vec2<f32>(u.resolution.x / u.resolution.y, 1.0));
    let vig = smoothstep(0.95, 0.42, d);
    return vec3<f32>(v * v * 0.36, v, v * 0.44) * vig;
}

fn fx_retro_vhs(uv: vec2<f32>) -> vec3<f32> {
    let shift = clamp(u.param1, 0.001, 0.02);
    let grain_amt = clamp(u.param2, 0.0, 0.25);
    let glitch_y = fract(u.time * 0.18);
    let jitter = select(0.0, sin(uv.y * 120.0 + u.time * 35.0) * 0.008, abs(uv.y - glitch_y) < 0.018);
    let r = sample_cam(uv + vec2<f32>(-shift + jitter, 0.0)).r * 1.08;
    let g = sample_cam(uv + vec2<f32>(jitter, 0.0)).g * 1.01;
    let b = sample_cam(uv + vec2<f32>(shift + jitter, 0.0)).b * 0.90;
    let scan = select(1.0, 0.82, (u32(uv.y * u.resolution.y) % 3u) == 0u);
    let grain = (hash12(uv * u.resolution + vec2<f32>(u.time * 43.0, 7.0)) - 0.5) * grain_amt;
    return clamp(vec3<f32>(r, g, b) * scan + grain, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn fx_8bit(uv: vec2<f32>) -> vec3<f32> {
    let px_size = clamp(u.param1, 4.0, 20.0);
    let grid = u.resolution / px_size;
    let q = floor(uv * grid) / grid;
    let c = sample_cam(q);
    let y = luma(c);
    if (u.palette_id == 1u) {
        // GameBoy 4-shade olive green
        if (y < 0.25) { return vec3<f32>(0.06, 0.22, 0.06); }
        if (y < 0.50) { return vec3<f32>(0.19, 0.38, 0.19); }
        if (y < 0.75) { return vec3<f32>(0.55, 0.67, 0.06); }
        return vec3<f32>(0.61, 0.74, 0.06);
    }
    if (u.palette_id == 2u) {
        // NES vivid stepped palette
        return floor(c * 3.0 + 0.5) / 3.0;
    }
    if (u.palette_id == 3u) {
        // Synthwave magenta/cyan
        let qy = floor(y * 5.0) / 5.0;
        return mix(vec3<f32>(0.10, 0.02, 0.26), mix(vec3<f32>(1.0, 0.14, 0.58), vec3<f32>(0.12, 0.95, 0.98), qy), qy);
    }
    // PICO-8 crisp quantized
    return floor(c * 5.0 + 0.5) / 5.0;
}

fn fx_minecraft(uv: vec2<f32>) -> vec3<f32> {
    let block = clamp(u.param1, 10.0, 32.0);
    let grid = u.resolution / block;
    let cell = floor(uv * grid);
    let local = fract(uv * grid);
    let col = floor(sample_cam((cell + 0.5) / grid) * 6.0) / 6.0;
    let bevel = select(1.0, 0.78, local.x < 0.08 || local.y < 0.08 || local.x > 0.92 || local.y > 0.92);
    return col * bevel;
}

fn fx_string_art(rgb: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let density = clamp(u.param1, 0.18, 0.70);
    let contrast = clamp(u.param2, 0.6, 1.8);
    let y = clamp((luma(rgb) - 0.5) * contrast + 0.5, 0.0, 1.0);
    let p = uv * u.resolution;
    let l1 = abs(sin((p.x + p.y) * density));
    let l2 = abs(sin((p.x - p.y) * density));
    let l3 = abs(sin(p.x * (density * 1.25)));
    var thread = 1.0;
    if (y < 0.74 && l1 < 0.22) { thread = 0.25; }
    if (y < 0.50 && l2 < 0.24) { thread = 0.14; }
    if (y < 0.30 && l3 < 0.28) { thread = 0.06; }

    let paper = vec3<f32>(0.95, 0.93, 0.89);
    var ink = vec3<f32>(0.78, 0.12, 0.14); // 0 = Crimson
    if (u.palette_id == 1u) { ink = vec3<f32>(0.08, 0.08, 0.07); } // 1 = Ink
    if (u.palette_id == 2u) { ink = vec3<f32>(0.00, 0.76, 0.88); } // 2 = Cyber
    if (u.palette_id == 3u) { ink = vec3<f32>(0.74, 0.52, 0.06); } // 3 = Gold
    let bg = select(paper, vec3<f32>(0.05, 0.07, 0.10), u.palette_id == 2u);
    return mix(ink, bg, thread);
}

fn fx_comic(rgb: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let edge_th = clamp(u.param1, 0.08, 0.38);
    let quant = floor(rgb * 4.5 + 0.3) / 4.5;
    let edge = sobel_edge(uv);
    return select(quant * 1.1, vec3<f32>(0.06, 0.06, 0.06), edge > edge_th);
}

fn fx_glitch(uv: vec2<f32>) -> vec3<f32> {
    let amt = clamp(u.param1, 0.02, 0.18);
    let band = floor(uv.y * 28.0);
    let rnd = hash12(vec2<f32>(band, floor(u.time * 12.0)));
    let off = select(0.0, (rnd - 0.5) * amt, rnd > 0.78);
    let r = sample_cam(uv + vec2<f32>(off + 0.008, 0.0)).r;
    let g = sample_cam(uv + vec2<f32>(off, 0.0)).g;
    let b = sample_cam(uv + vec2<f32>(off - 0.008, 0.0)).b;
    return vec3<f32>(r, g, b);
}

fn fx_sketch(uv: vec2<f32>) -> vec3<f32> {
    let dark = clamp(u.param1, 1.5, 6.0);
    let edge = clamp(sobel_edge(uv) * dark, 0.0, 1.0);
    let v = 1.0 - edge;
    return vec3<f32>(v * 0.96, v * 0.94, v * 0.89);
}

fn fx_kaleidoscope(uv: vec2<f32>) -> vec3<f32> {
    let wedges = clamp(u.param1, 3.0, 12.0);
    let p = uv - vec2<f32>(0.5, 0.5);
    let r = length(p);
    let ang = atan2(p.y, p.x) + u.time * 0.22;
    let sector = 3.14159265 / wedges;
    let a = abs(((ang % (sector * 2.0)) + sector * 2.0) % (sector * 2.0) - sector);
    let kuv = vec2<f32>(0.5) + vec2<f32>(cos(a), sin(a)) * r;
    return sample_cam(kuv);
}

fn fx_neon(uv: vec2<f32>) -> vec3<f32> {
    let gain = clamp(u.param1, 2.0, 7.5);
    let edge = clamp(sobel_edge(uv) * gain, 0.0, 1.0);
    return mix(vec3<f32>(0.02, 0.02, 0.06), mix(vec3<f32>(0.0, 0.95, 1.0), vec3<f32>(1.0, 0.18, 0.65), uv.x), edge);
}

fn fx_popart(uv: vec2<f32>) -> vec3<f32> {
    let contrast = clamp(u.param1, 0.9, 2.2);
    let q = fract(uv * 2.0);
    let y = clamp((luma(sample_cam(q)) - 0.15) * contrast, 0.0, 1.0);
    let right = uv.x > 0.5;
    let bottom = uv.y > 0.5;
    if (!right && !bottom) { return mix(vec3<f32>(0.09, 0.04, 0.24), vec3<f32>(1.0, 0.82, 0.12), y); }
    if (right && !bottom)  { return mix(vec3<f32>(0.06, 0.22, 0.16), vec3<f32>(1.0, 0.29, 0.13), y); }
    if (!right && bottom)  { return mix(vec3<f32>(0.36, 0.04, 0.22), vec3<f32>(0.18, 0.92, 0.86), y); }
    return mix(vec3<f32>(0.08, 0.08, 0.08), vec3<f32>(0.96, 0.93, 0.88), y);
}

fn fx_halftone(rgb: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let dot_size = clamp(u.param1, 5.0, 16.0);
    let grid = u.resolution / dot_size;
    let local = fract(uv * grid) - 0.5;
    let y = luma(rgb);
    let dot_r = (1.0 - y) * 0.52;
    let ink = select(1.0, 0.10, length(local) < dot_r);
    return vec3<f32>(0.95, 0.93, 0.88) * ink;
}

fn fx_oilpaint(rgb: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let levels = clamp(u.param1, 3.0, 12.0);
    let q = floor(rgb * levels + 0.25) / levels;
    let weave = select(0.0, 0.04, (u32(uv.x * u.resolution.x) % 4u == 0u) || (u32(uv.y * u.resolution.y) % 4u == 0u));
    return clamp(q * 1.08 + weave, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn fx_duotone(rgb: vec3<f32>) -> vec3<f32> {
    let t = clamp((luma(rgb) - 0.12) * 1.28, 0.0, 1.0);
    if (u.palette_id == 1u) {
        return mix(vec3<f32>(0.05, 0.12, 0.24), vec3<f32>(1.0, 0.22, 0.62), t); // Cyan/Pink
    }
    if (u.palette_id == 2u) {
        return mix(vec3<f32>(0.08, 0.08, 0.07), vec3<f32>(0.95, 0.72, 0.06), t); // Gold/Ink
    }
    return mix(vec3<f32>(0.086, 0.141, 0.114), vec3<f32>(1.0, 0.294, 0.133), t); // Vermilion
}

fn fx_crt(rgb: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let strength = clamp(u.param1, 0.15, 0.65);
    let sub = u32(uv.x * u.resolution.x) % 3u;
    let lo = 1.0 - strength;
    let hi = 1.0 + strength * 0.45;
    let mask = select(select(vec3<f32>(lo, lo, hi), vec3<f32>(lo, hi, lo), sub == 1u), vec3<f32>(hi, lo, lo), sub == 0u);
    let scan = select(1.04, 1.0 - strength * 0.85, (u32(uv.y * u.resolution.y) % 2u) == 1u);
    return clamp(rgb * mask * scan, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn fx_blueprint(uv: vec2<f32>) -> vec3<f32> {
    let edge_gain = clamp(u.param1, 0.5, 2.2);
    let edge = sobel_edge(uv) * edge_gain;
    let grid = select(0.0, 0.08, (u32(uv.x * u.resolution.x) % 32u == 0u) || (u32(uv.y * u.resolution.y) % 32u == 0u));
    let base = vec3<f32>(0.055 + grid, 0.25 + grid, 0.54 + grid);
    return mix(base, vec3<f32>(0.92, 0.97, 1.0), smoothstep(0.08, 0.22, edge));
}

fn fx_matrix(uv: vec2<f32>) -> vec3<f32> {
    let cell_px = clamp(u.param1, 6.0, 18.0);
    let cols = u.resolution / cell_px;
    let cell = floor(uv * cols);
    let local = fract(uv * cols);
    let col_rnd = hash12(vec2<f32>(cell.x, 1.0));
    let drop_y = fract(u.time * (0.28 + col_rnd * 0.45) + col_rnd * 13.0);
    let dist = fract(drop_y - uv.y);
    let trail = exp(-dist * 5.0);
    let y = luma(sample_cam((cell + 0.5) / cols));
    let glyph = select(0.0, 1.0, local.x > 0.20 && local.x < 0.80 && local.y > 0.15 && local.y < 0.85);
    let intensity = clamp((y * 0.72 + trail * 0.65) * glyph, 0.0, 1.0);
    return vec3<f32>(intensity * 0.14, intensity, intensity * 0.28);
}

fn fx_ascii(uv: vec2<f32>) -> vec3<f32> {
    let cell_px = clamp(u.param1, 6.0, 18.0);
    let grid = u.resolution / cell_px;
    let cell = floor(uv * grid);
    let local = fract(uv * grid) - 0.5;
    let y = luma(sample_cam((cell + 0.5) / grid));
    let bar = select(0.0, 1.0, abs(local.x) < (y * 0.42) && abs(local.y) < (y * 0.42));
    return mix(vec3<f32>(0.04, 0.06, 0.05), vec3<f32>(0.92, 0.95, 0.88), bar);
}

fn sample_blurred_cam(uv: vec2<f32>) -> vec3<f32> {
    let px = vec2<f32>(6.0, 6.0) / u.resolution;
    var acc = sample_cam(uv) * 0.20;
    acc += sample_cam(uv + vec2<f32>( px.x,  px.y)) * 0.10;
    acc += sample_cam(uv + vec2<f32>(-px.x,  px.y)) * 0.10;
    acc += sample_cam(uv + vec2<f32>( px.x, -px.y)) * 0.10;
    acc += sample_cam(uv + vec2<f32>(-px.x, -px.y)) * 0.10;
    acc += sample_cam(uv + vec2<f32>( px.x * 1.8, 0.0)) * 0.10;
    acc += sample_cam(uv + vec2<f32>(-px.x * 1.8, 0.0)) * 0.10;
    acc += sample_cam(uv + vec2<f32>(0.0,  px.y * 1.8)) * 0.10;
    acc += sample_cam(uv + vec2<f32>(0.0, -px.y * 1.8)) * 0.10;
    return acc;
}

fn hide_bg_replacement(uv: vec2<f32>) -> vec3<f32> {
    if (u.bg_style == 0u) {
        return sample_blurred_cam(uv); // Blur
    }
    if (u.bg_style == 1u) {
        return vec3<f32>(0.07, 0.08, 0.09); // Dark
    }
    if (u.bg_style == 2u) {
        return vec3<f32>(0.0, 0.694, 0.251); // Green (#00b140)
    }
    if (u.bg_style == 3u) {
        // Alpha matte checkerboard
        let c = (u32(uv.x * u.resolution.x) / 16u + u32(uv.y * u.resolution.y) / 16u) % 2u;
        return select(vec3<f32>(0.22), vec3<f32>(0.32), c == 0u);
    }
    // 4 = Studio (Editorial Botanical Pine -> Warm Bone vignette)
    let d = length(uv - vec2<f32>(0.5, 0.45));
    return mix(vec3<f32>(0.15, 0.24, 0.19), vec3<f32>(0.06, 0.10, 0.08), clamp(d * 1.35, 0.0, 1.0));
}

fn apply_filter(rgb: vec3<f32>, uv: vec2<f32>, fg_mask: f32) -> vec3<f32> {
    switch (u.filter_id) {
        case 1u:  { return fx_thermal(rgb, uv, fg_mask); }
        case 2u:  { return fx_night_vision(rgb, uv); }
        case 3u:  { return fx_retro_vhs(uv); }
        case 4u:  { return fx_8bit(uv); }
        case 5u:  { return fx_minecraft(uv); }
        case 6u:  { return fx_string_art(rgb, uv); }
        case 7u:  { return fx_comic(rgb, uv); }
        case 8u:  { return fx_glitch(uv); }
        case 9u:  { return fx_sketch(uv); }
        case 10u: { return fx_kaleidoscope(uv); }
        case 11u: { return fx_neon(uv); }
        case 12u: { return fx_popart(uv); }
        case 13u: { return fx_halftone(rgb, uv); }
        case 14u: { return fx_oilpaint(rgb, uv); }
        case 15u: { return fx_duotone(rgb); }
        case 16u: { return fx_crt(rgb, uv); }
        case 17u: { return fx_blueprint(uv); }
        case 18u: { return fx_matrix(uv); }
        case 19u: { return fx_ascii(uv); }
        default:  { return rgb; }
    }
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let raw = sample_cam(in.uv);
    let bg = sample_bg(in.uv);

    var fg_mask = 1.0;
    if (u.has_clean_plate == 1u) {
        let diff = length(raw - bg);
        fg_mask = smoothstep(u.bg_threshold * 0.65, u.bg_threshold * 1.35, diff);
    }

    // Cloak View: show saved empty room and automatically hide Portal Ring
    if (u.bg_mode == 2u && u.has_clean_plate == 1u) {
        return vec4<f32>(bg, 1.0);
    }

    var base_col = raw;
    if (u.bg_mode == 1u && u.has_clean_plate == 1u) {
        base_col = mix(hide_bg_replacement(in.uv), raw, fg_mask);
    }

    // Auto-hide Portal Ring when effect is off or filter is Clean (No Filter)
    if (u.fx_enabled == 0u || u.filter_id == 0u) {
        return vec4<f32>(base_col, 1.0);
    }

    let fx_col = apply_filter(base_col, in.uv, fg_mask);
    if (u.region_mode == 1u) {
        return vec4<f32>(fx_col, 1.0);
    }

    let aspect = u.resolution.x / u.resolution.y;
    let d = length((in.uv - u.portal_center) * vec2<f32>(aspect, 1.0));
    let r = u.portal_radius;
    let feather = 0.006;

    if (abs(d - r) < 0.0045) {
        return vec4<f32>(0.98, 0.97, 0.95, 1.0);
    }
    let mask = 1.0 - smoothstep(r - feather, r + feather, d);
    return vec4<f32>(mix(base_col, fx_col, mask), 1.0);
}
