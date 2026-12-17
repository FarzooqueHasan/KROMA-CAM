// KROMA CAM GPU Filter Pipeline (WGSL - Metal / DirectX 12 / Vulkan)
// Runs at 60+ FPS with zero CPU pixel loops.

struct Uniforms {
    resolution: vec2<f32>,
    time: f32,
    filter_id: u32,
    portal_center: vec2<f32>,
    portal_radius: f32,
    region_mode: u32,      // 0 = portal ring, 1 = full frame
    fx_enabled: u32,
    mirror: u32,
    thermal_palette: u32,  // 0 = Ironbow, 1 = WhiteHot, 2 = Arctic, 3 = Lava
    thermal_gain: f32,
    thermal_skin: f32,     // 0.0 .. 1.0
    extra_param: f32,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_samp: sampler;
@group(0) @binding(2) var<uniform> u: Uniforms;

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

// Realistic LWIR / FLIR Thermal Camera shader with YCbCr skin-emissivity boost
fn fx_thermal(rgb: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let y = luma(rgb);
    let cb = 0.5 - 0.168736 * rgb.r - 0.331264 * rgb.g + 0.5 * rgb.b;
    let cr = 0.5 + 0.5 * rgb.r - 0.418688 * rgb.g - 0.081312 * rgb.b;
    let dcr = (cr - 0.592) / 0.094;
    let dcb = (cb - 0.416) / 0.086;
    let skin_prob = exp(-0.5 * (dcr * dcr + dcb * dcb));
    let noise = (hash12(uv * u.resolution + vec2<f32>(u.time * 13.0, u.time * 7.0)) - 0.5) * 0.022;
    let raw_heat = y * (0.64 + 0.36 * skin_prob) + skin_prob * 0.36 * u.thermal_skin;
    let heat = clamp((raw_heat - 0.44) * u.thermal_gain + 0.48 + noise, 0.0, 1.0);

    if (u.thermal_palette == 1u) { return vec3<f32>(heat); }
    if (u.thermal_palette == 2u) { return arctic_ir(heat); }
    if (u.thermal_palette == 3u) { return lava_ir(heat); }
    return ironbow(heat);
}

fn fx_night_vision(rgb: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let y = luma(rgb);
    let scint = (hash12(uv * u.resolution + vec2<f32>(u.time * 60.0, 3.1)) - 0.5) * 0.14;
    let v = clamp(pow(y, 0.72) * 1.55 + scint, 0.0, 1.0);
    let d = length((uv - vec2<f32>(0.5, 0.5)) * vec2<f32>(u.resolution.x / u.resolution.y, 1.0));
    let vig = smoothstep(0.95, 0.42, d);
    return vec3<f32>(v * v * 0.36, v, v * 0.44) * vig;
}

fn fx_retro_vhs(uv: vec2<f32>) -> vec3<f32> {
    let shift = 0.0045;
    let r = textureSample(src_tex, src_samp, uv + vec2<f32>(-shift, 0.0)).r * 1.08;
    let g = textureSample(src_tex, src_samp, uv).g * 1.01;
    let b = textureSample(src_tex, src_samp, uv + vec2<f32>(shift, 0.0)).b * 0.90;
    let scan = select(1.0, 0.84, (u32(uv.y * u.resolution.y) % 3u) == 0u);
    return clamp(vec3<f32>(r, g, b) * scan, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn fx_blueprint(uv: vec2<f32>) -> vec3<f32> {
    let px = vec2<f32>(1.0) / u.resolution;
    let l1 = luma(textureSample(src_tex, src_samp, uv + vec2<f32>(px.x, 0.0)).rgb);
    let l2 = luma(textureSample(src_tex, src_samp, uv - vec2<f32>(px.x, 0.0)).rgb);
    let l3 = luma(textureSample(src_tex, src_samp, uv + vec2<f32>(0.0, px.y)).rgb);
    let l4 = luma(textureSample(src_tex, src_samp, uv - vec2<f32>(0.0, px.y)).rgb);
    let edge = abs(l1 - l2) + abs(l3 - l4);
    let grid = select(0.0, 0.08, (u32(uv.x * u.resolution.x) % 32u == 0u) || (u32(uv.y * u.resolution.y) % 32u == 0u));
    let base = vec3<f32>(0.055 + grid, 0.25 + grid, 0.54 + grid);
    return mix(base, vec3<f32>(0.92, 0.97, 1.0), smoothstep(0.08, 0.22, edge));
}

fn fx_crt(rgb: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let sub = u32(uv.x * u.resolution.x) % 3u;
    let mask = select(select(vec3<f32>(0.72, 0.72, 1.15), vec3<f32>(0.72, 1.15, 0.72), sub == 1u), vec3<f32>(1.15, 0.72, 0.72), sub == 0u);
    let scan = select(1.06, 0.72, (u32(uv.y * u.resolution.y) % 2u) == 1u);
    return clamp(rgb * mask * scan, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn fx_duotone(rgb: vec3<f32>) -> vec3<f32> {
    let t = clamp((luma(rgb) - 0.12) * 1.28, 0.0, 1.0);
    return mix(vec3<f32>(0.086, 0.141, 0.114), vec3<f32>(1.0, 0.294, 0.133), t);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let uv = select(in.uv, vec2<f32>(1.0 - in.uv.x, in.uv.y), u.mirror == 1u);
    let base = textureSample(src_tex, src_samp, uv).rgb;
    if (u.fx_enabled == 0u || u.filter_id == 0u) {
        return vec4<f32>(base, 1.0);
    }

    var fx = base;
    if (u.filter_id == 1u) { fx = fx_thermal(base, uv); }
    else if (u.filter_id == 2u) { fx = fx_night_vision(base, uv); }
    else if (u.filter_id == 3u) { fx = fx_retro_vhs(uv); }
    else if (u.filter_id == 4u) { fx = fx_blueprint(uv); }
    else if (u.filter_id == 5u) { fx = fx_crt(base, uv); }
    else if (u.filter_id == 6u) { fx = fx_duotone(base); }
    else if (u.filter_id == 7u) {
        // 8-Bit quantization
        let q = floor(uv * vec2<f32>(120.0, 68.0)) / vec2<f32>(120.0, 68.0);
        fx = floor(textureSample(src_tex, src_samp, q).rgb * 5.0) / 5.0;
    }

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
    if (abs(dist - r) < 2.0) {
        return vec4<f32>(0.95, 0.93, 0.89, 1.0);
    }
    return vec4<f32>(base, 1.0);
}
