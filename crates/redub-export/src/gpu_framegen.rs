//! Built-in cross-platform GPU compute optical flow frame generator (`wgpu`: Metal / Vulkan / DX12).
//!
//! Performs coarse-to-fine pyramidal bidirectional optical flow estimation at a configurable
//! flow resolution (`Auto` / `Fast` / `Balanced` / `High` / `Ultra`) with:
//! - 3×3 Gaussian luma pre-denoising (suppressing film grain without blurring output frames)
//! - Deep pyramid (`MAX_PYRAMID_LEVELS = 7`) with bilinear flow upsampling
//! - Precomputed `(luma, gx, gy)` feature buffers with mean-centered + gradient patch matching
//!   and texture-adaptive regularization (keeps flat grainy regions coherent)
//! - 3×3 component-wise vector median + multi-scale à-trous edge-aware bilateral flow smoothing
//! - Smooth target-time flow field synthesis with 3×3 patch candidate blending + velocity-aware
//!   smoothing (eliminating per-pixel winner-take-all tearing seams)
//! - Full-resolution anti-ringing Catmull-Rom bicubic warping and occlusion-aware blending
//!
//! Pyramid levels are submitted in separate command buffers to stay safely within OS GPU
//! watchdog / TDR timeouts on both low-end integrated GPUs and high-end discrete cards.

use std::sync::{mpsc, OnceLock};
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt;

const MAX_PYRAMID_LEVELS: usize = 7;

/// Configurable quality tier for the built-in GPU Optical Flow frame generator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum GpuOpticalFlowQuality {
    /// Automatically benchmark the GPU once (~50 ms) and pick the best responsive tier.
    #[default]
    Auto,
    /// Lightweight 640 px flow grid for integrated / older GPUs and laptops.
    Fast,
    /// Balanced 960 px flow grid (default for mid-range GPUs and base Apple Silicon).
    Balanced,
    /// Finer 1440 px flow grid with larger search radius and multi-pass smoothing.
    High,
    /// Maximum 1920 px flow grid with 5×5 gradient patch matching and multi-pass smoothing.
    Ultra,
}

#[derive(Debug, Clone, Copy)]
struct FlowConfig {
    max_flow_dim: u32,
    patch_radius: i32,
    fine_radius: i32,
    coarse_radius: i32,
    smooth_cycles: usize,
}

impl GpuOpticalFlowQuality {
    pub const ALL: [Self; 5] = [
        Self::Auto,
        Self::Fast,
        Self::Balanced,
        Self::High,
        Self::Ultra,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto (Benchmark GPU)",
            Self::Fast => "Fast (640 px · 3×3)",
            Self::Balanced => "Balanced (960 px · 3×3)",
            Self::High => "High (1440 px · 3×3 · 2× smooth)",
            Self::Ultra => "Ultra (1920 px · 5×5 · 2× smooth)",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Fast => "Fast",
            Self::Balanced => "Balanced",
            Self::High => "High",
            Self::Ultra => "Ultra",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::Auto => {
                "Runs a one-time ~50 ms GPU probe to select the highest quality tier that stays responsive."
            }
            Self::Fast => {
                "Best for integrated or older GPUs. Lower flow grid with full-resolution Catmull-Rom warping."
            }
            Self::Balanced => {
                "Great quality-to-speed balance for mid-range GPUs and base Apple Silicon."
            }
            Self::High => {
                "Finer edges around thin objects and smoother motion masks for Pro/Max and mid-high discrete GPUs."
            }
            Self::Ultra => {
                "1920 px flow grid with 5×5 patch matching for fast pans and high-end discrete/workstation GPUs."
            }
        }
    }

    fn flow_config(self) -> FlowConfig {
        match self {
            Self::Fast => FlowConfig {
                max_flow_dim: 640,
                patch_radius: 1,
                fine_radius: 2,
                coarse_radius: 2,
                smooth_cycles: 1,
            },
            Self::Auto | Self::Balanced => FlowConfig {
                max_flow_dim: 960,
                patch_radius: 1,
                fine_radius: 2,
                coarse_radius: 3,
                smooth_cycles: 1,
            },
            Self::High => FlowConfig {
                max_flow_dim: 1440,
                patch_radius: 1,
                fine_radius: 3,
                coarse_radius: 3,
                smooth_cycles: 2,
            },
            Self::Ultra => FlowConfig {
                max_flow_dim: 1920,
                patch_radius: 2,
                fine_radius: 3,
                coarse_radius: 4,
                smooth_cycles: 2,
            },
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct ShaderParams {
    width: u32,
    height: u32,
    prev_width: u32,
    prev_height: u32,
    radius: i32,
    use_prev: u32,
    t: f32,
    patch_radius: i32,
}

const WGSL_COMMON: &str = r#"
struct Params {
    width: u32,
    height: u32,
    prev_width: u32,
    prev_height: u32,
    radius: i32,
    use_prev: u32,
    t: f32,
    patch_radius: i32,
};

@group(0) @binding(0) var<uniform> params: Params;

fn clamp_i(v: i32, lo: i32, hi: i32) -> i32 {
    return max(lo, min(v, hi));
}

fn idx_xy(x: i32, y: i32, w: u32, h: u32) -> u32 {
    let cx = u32(clamp_i(x, 0, i32(w) - 1));
    let cy = u32(clamp_i(y, 0, i32(h) - 1));
    return cy * w + cx;
}

fn unpack_rgba(packed: u32) -> vec4<f32> {
    let r = f32(packed & 0xffu) / 255.0;
    let g = f32((packed >> 8u) & 0xffu) / 255.0;
    let b = f32((packed >> 16u) & 0xffu) / 255.0;
    let a = f32((packed >> 24u) & 0xffu) / 255.0;
    return vec4<f32>(r, g, b, a);
}

fn pack_rgba(c: vec4<f32>) -> u32 {
    let r = u32(clamp(round(c.x * 255.0), 0.0, 255.0));
    let g = u32(clamp(round(c.y * 255.0), 0.0, 255.0));
    let b = u32(clamp(round(c.z * 255.0), 0.0, 255.0));
    let a = u32(clamp(round(c.w * 255.0), 0.0, 255.0));
    return r | (g << 8u) | (b << 16u) | (a << 24u);
}

fn cubic_weight(x: f32) -> f32 {
    let ax = abs(x);
    if (ax <= 1.0) {
        return (1.5 * ax - 2.5) * ax * ax + 1.0;
    } else if (ax < 2.0) {
        return ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0;
    }
    return 0.0;
}
"#;

const WGSL_RGBA_TO_LUMA: &str = r#"
@group(0) @binding(1) var<storage, read> src_rgba: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst_luma: array<f32>;

fn luma_at(ix: i32, iy: i32) -> f32 {
    let c = unpack_rgba(src_rgba[idx_xy(ix, iy, params.prev_width, params.prev_height)]);
    return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    if (params.prev_width == params.width && params.prev_height == params.height) {
        dst_luma[idx] = luma_at(i32(gid.x), i32(gid.y));
        return;
    }
    let sx = f32(params.prev_width) / f32(params.width);
    let sy = f32(params.prev_height) / f32(params.height);
    let x0 = f32(gid.x) * sx;
    let y0 = f32(gid.y) * sy;
    let x1 = x0 + sx;
    let y1 = y0 + sy;
    // 2x2 stratified box average within the source footprint to reduce aliasing on downscale
    let u0 = i32(floor(mix(x0, x1, 0.25)));
    let u1 = i32(floor(mix(x0, x1, 0.75)));
    let v0 = i32(floor(mix(y0, y1, 0.25)));
    let v1 = i32(floor(mix(y0, y1, 0.75)));
    let avg = 0.25 * (luma_at(u0, v0) + luma_at(u1, v0) + luma_at(u0, v1) + luma_at(u1, v1));
    dst_luma[idx] = avg;
}
"#;

// 3x3 Gaussian pre-denoise on luma ONLY (suppresses film grain so optical flow never chases grain;
// full-resolution output RGBA frames remain completely sharp and untouched).
const WGSL_LUMA_DENOISE: &str = r#"
@group(0) @binding(1) var<storage, read> src_luma: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst_luma: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let ix = i32(gid.x);
    let iy = i32(gid.y);
    var sum = 0.0;
    var wsum = 0.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        let wy = select(1.0, 2.0, dy == 0);
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let wx = select(1.0, 2.0, dx == 0);
            let w = wx * wy;
            sum = sum + src_luma[idx_xy(ix + dx, iy + dy, params.width, params.height)] * w;
            wsum = wsum + w;
        }
    }
    dst_luma[gid.y * params.width + gid.x] = sum / wsum;
}
"#;

const WGSL_DOWNSAMPLE_LUMA: &str = r#"
@group(0) @binding(1) var<storage, read> prev_luma: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst_luma: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let cx = i32(gid.x) * 2;
    let cy = i32(gid.y) * 2;
    var sum = 0.0;
    var wsum = 0.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        let wy = select(1.0, 2.0, dy == 0);
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let wx = select(1.0, 2.0, dx == 0);
            let w = wx * wy;
            sum = sum + prev_luma[idx_xy(cx + dx, cy + dy, params.prev_width, params.prev_height)] * w;
            wsum = wsum + w;
        }
    }
    dst_luma[gid.y * params.width + gid.x] = sum / wsum;
}
"#;

const WGSL_COMPUTE_GRAD: &str = r#"
@group(0) @binding(1) var<storage, read> src_luma: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst_feat: array<vec4<f32>>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let w = params.width;
    let h = params.height;
    let ix = i32(gid.x);
    let iy = i32(gid.y);
    let y_val = src_luma[gid.y * w + gid.x];
    let gx = src_luma[idx_xy(ix + 1, iy, w, h)] - src_luma[idx_xy(ix - 1, iy, w, h)];
    let gy = src_luma[idx_xy(ix, iy + 1, w, h)] - src_luma[idx_xy(ix, iy - 1, w, h)];
    dst_feat[gid.y * w + gid.x] = vec4<f32>(y_val, gx, gy, 0.0);
}
"#;

const WGSL_FLOW_REFINE: &str = r#"
@group(0) @binding(1) var<storage, read> feat_src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> feat_dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> prev_flow: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> out_flow: array<vec2<f32>>;

fn sample_prev_flow_bilinear(px: f32, py: f32) -> vec2<f32> {
    let pw = params.prev_width;
    let ph = params.prev_height;
    let x0 = i32(floor(px));
    let y0 = i32(floor(py));
    let fx = px - f32(x0);
    let fy = py - f32(y0);
    let top = mix(prev_flow[idx_xy(x0, y0, pw, ph)], prev_flow[idx_xy(x0 + 1, y0, pw, ph)], fx);
    let bot = mix(prev_flow[idx_xy(x0, y0 + 1, pw, ph)], prev_flow[idx_xy(x0 + 1, y0 + 1, pw, ph)], fx);
    return mix(top, bot, fy);
}

fn sample_feat_dst(px: f32, py: f32) -> vec3<f32> {
    let w = params.width;
    let h = params.height;
    let x0 = i32(floor(px));
    let y0 = i32(floor(py));
    let fx = px - f32(x0);
    let fy = py - f32(y0);
    let top = mix(feat_dst[idx_xy(x0, y0, w, h)].xyz, feat_dst[idx_xy(x0 + 1, y0, w, h)].xyz, fx);
    let bot = mix(feat_dst[idx_xy(x0, y0 + 1, w, h)].xyz, feat_dst[idx_xy(x0 + 1, y0 + 1, w, h)].xyz, fx);
    return mix(top, bot, fy);
}

fn patch_cost(x: i32, y: i32, tx: f32, ty: f32, mean_s: f32, inv_cnt: f32) -> f32 {
    let w = params.width;
    let h = params.height;
    let pr = params.patch_radius;

    var mean_d = 0.0;
    for (var dy: i32 = -pr; dy <= pr; dy = dy + 1) {
        for (var dx: i32 = -pr; dx <= pr; dx = dx + 1) {
            mean_d = mean_d + sample_feat_dst(tx + f32(dx), ty + f32(dy)).x;
        }
    }
    mean_d = mean_d * inv_cnt;

    var cost = 0.0;
    for (var dy: i32 = -pr; dy <= pr; dy = dy + 1) {
        for (var dx: i32 = -pr; dx <= pr; dx = dx + 1) {
            let sf = feat_src[idx_xy(x + dx, y + dy, w, h)].xyz;
            let df = sample_feat_dst(tx + f32(dx), ty + f32(dy));
            let luma_diff = abs(sf.x - df.x);
            let mc_diff = abs((sf.x - mean_s) - (df.x - mean_d));
            let grad_diff = abs(sf.y - df.y) + abs(sf.z - df.z);
            cost = cost + 0.55 * luma_diff + 0.35 * mc_diff + 0.75 * grad_diff;
        }
    }
    return cost * inv_cnt;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let ix = i32(gid.x);
    let iy = i32(gid.y);
    let w = params.width;
    let h = params.height;
    let pr = params.patch_radius;
    let side = f32(2 * pr + 1);
    let inv_cnt = 1.0 / (side * side);

    var base = vec2<f32>(0.0, 0.0);
    if (params.use_prev != 0u) {
        let to_prev = vec2<f32>(f32(params.prev_width) / f32(w), f32(params.prev_height) / f32(h));
        let scale_up = vec2<f32>(f32(w) / f32(params.prev_width), f32(h) / f32(params.prev_height));
        let pf = (vec2<f32>(f32(ix), f32(iy)) + vec2<f32>(0.5, 0.5)) * to_prev - vec2<f32>(0.5, 0.5);
        base = sample_prev_flow_bilinear(pf.x, pf.y) * scale_up;
    }

    // Precompute source patch mean luma and local texture energy
    var mean_s = 0.0;
    var local_tex = 0.0;
    for (var dy: i32 = -pr; dy <= pr; dy = dy + 1) {
        for (var dx: i32 = -pr; dx <= pr; dx = dx + 1) {
            let sf = feat_src[idx_xy(ix + dx, iy + dy, w, h)].xyz;
            mean_s = mean_s + sf.x;
            local_tex = local_tex + abs(sf.y) + abs(sf.z);
        }
    }
    mean_s = mean_s * inv_cnt;
    local_tex = local_tex * inv_cnt;

    // Texture-adaptive regularization: flat grainy areas trust the smooth coarse flow
    // instead of latching onto random film grain at arbitrary displacements.
    let reg_weight = 0.035 / (local_tex + 0.08);

    let r = params.radius;
    var best_dx: i32 = 0;
    var best_dy: i32 = 0;
    var best_cost = patch_cost(ix, iy, f32(ix) + base.x, f32(iy) + base.y, mean_s, inv_cnt);

    for (var dy: i32 = -r; dy <= r; dy = dy + 1) {
        for (var dx: i32 = -r; dx <= r; dx = dx + 1) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let cand_x = f32(ix) + base.x + f32(dx);
            let cand_y = f32(iy) + base.y + f32(dy);
            let reg = reg_weight * f32(dx * dx + dy * dy);
            let c = patch_cost(ix, iy, cand_x, cand_y, mean_s, inv_cnt) + reg;
            if (c < best_cost) {
                best_cost = c;
                best_dx = dx;
                best_dy = dy;
            }
        }
    }

    // Subpixel parabolic refinement around the winning integer offset
    let cx = f32(ix) + base.x + f32(best_dx);
    let cy = f32(iy) + base.y + f32(best_dy);
    let c0 = patch_cost(ix, iy, cx, cy, mean_s, inv_cnt);
    let cl = patch_cost(ix, iy, cx - 1.0, cy, mean_s, inv_cnt);
    let cr = patch_cost(ix, iy, cx + 1.0, cy, mean_s, inv_cnt);
    let cu = patch_cost(ix, iy, cx, cy - 1.0, mean_s, inv_cnt);
    let cd = patch_cost(ix, iy, cx, cy + 1.0, mean_s, inv_cnt);

    var sub_x = 0.0;
    let d2x = cl - 2.0 * c0 + cr;
    if (abs(d2x) > 1e-5 && d2x > 0.0) {
        sub_x = clamp((cl - cr) / (2.0 * d2x), -0.5, 0.5);
    }

    var sub_y = 0.0;
    let d2y = cu - 2.0 * c0 + cd;
    if (abs(d2y) > 1e-5 && d2y > 0.0) {
        sub_y = clamp((cu - cd) / (2.0 * d2y), -0.5, 0.5);
    }

    out_flow[gid.y * w + gid.x] = base + vec2<f32>(f32(best_dx) + sub_x, f32(best_dy) + sub_y);
}
"#;

// 3x3 component-wise vector median removes salt-and-pepper outlier vectors while preserving sharp edges.
const WGSL_FLOW_MEDIAN: &str = r#"
@group(0) @binding(1) var<storage, read> in_flow: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> out_flow: array<vec2<f32>>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let w = params.width;
    let h = params.height;
    let ix = i32(gid.x);
    let iy = i32(gid.y);

    var xs: array<f32, 9>;
    var ys: array<f32, 9>;
    var k: i32 = 0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let v = in_flow[idx_xy(ix + dx, iy + dy, w, h)];
            xs[k] = v.x;
            ys[k] = v.y;
            k = k + 1;
        }
    }

    // Insertion sort xs and ys independently
    for (var i: i32 = 1; i < 9; i = i + 1) {
        let kx = xs[i];
        var j = i - 1;
        while (j >= 0 && xs[j] > kx) {
            xs[j + 1] = xs[j];
            j = j - 1;
        }
        xs[j + 1] = kx;

        let ky = ys[i];
        var j2 = i - 1;
        while (j2 >= 0 && ys[j2] > ky) {
            ys[j2 + 1] = ys[j2];
            j2 = j2 - 1;
        }
        ys[j2 + 1] = ky;
    }

    out_flow[gid.y * w + gid.x] = vec2<f32>(xs[4], ys[4]);
}
"#;

// À-trous multi-scale edge-aware bilateral flow filter (stride = max(params.radius, 1)).
const WGSL_FLOW_SMOOTH: &str = r#"
@group(0) @binding(1) var<storage, read> guide_luma: array<f32>;
@group(0) @binding(2) var<storage, read> in_flow: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> out_flow: array<vec2<f32>>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let w = params.width;
    let h = params.height;
    let ix = i32(gid.x);
    let iy = i32(gid.y);
    let step = max(params.radius, 1);
    let center_y = guide_luma[gid.y * w + gid.x];

    var acc = vec2<f32>(0.0, 0.0);
    var wsum = 0.0;
    let inv_two_sigma_r2 = 1.0 / (2.0 * 0.055 * 0.055);
    let inv_two_sigma_s2 = 1.0 / (2.0 * 2.0 * 2.0);

    for (var dy: i32 = -2; dy <= 2; dy = dy + 1) {
        for (var dx: i32 = -2; dx <= 2; dx = dx + 1) {
            let nidx = idx_xy(ix + dx * step, iy + dy * step, w, h);
            let dy_l = guide_luma[nidx] - center_y;
            let ws = exp(-f32(dx * dx + dy * dy) * inv_two_sigma_s2);
            let wr = exp(-(dy_l * dy_l) * inv_two_sigma_r2);
            let wt = ws * wr;
            acc = acc + in_flow[nidx] * wt;
            wsum = wsum + wt;
        }
    }

    out_flow[gid.y * w + gid.x] = acc / max(wsum, 1e-6);
}
"#;

// Builds a smooth target-time flow field and occlusion mask at flow resolution by softly blending
// forward, backward, midpoint, and static candidates scored with a 3x3 patch + FB-consistency.
const WGSL_BUILD_TARGET_FLOW: &str = r#"
@group(0) @binding(1) var<storage, read> luma_a: array<f32>;
@group(0) @binding(2) var<storage, read> luma_b: array<f32>;
@group(0) @binding(3) var<storage, read> flow_ab: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> flow_ba: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> out_target_flow: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> out_target_occ: array<vec2<f32>>;

fn sample_vec2_ab(px: f32, py: f32) -> vec2<f32> {
    let w = params.width;
    let h = params.height;
    let x0 = i32(floor(px));
    let y0 = i32(floor(py));
    let fx = px - f32(x0);
    let fy = py - f32(y0);
    let top = mix(flow_ab[idx_xy(x0, y0, w, h)], flow_ab[idx_xy(x0 + 1, y0, w, h)], fx);
    let bot = mix(flow_ab[idx_xy(x0, y0 + 1, w, h)], flow_ab[idx_xy(x0 + 1, y0 + 1, w, h)], fx);
    return mix(top, bot, fy);
}

fn sample_vec2_ba(px: f32, py: f32) -> vec2<f32> {
    let w = params.width;
    let h = params.height;
    let x0 = i32(floor(px));
    let y0 = i32(floor(py));
    let fx = px - f32(x0);
    let fy = py - f32(y0);
    let top = mix(flow_ba[idx_xy(x0, y0, w, h)], flow_ba[idx_xy(x0 + 1, y0, w, h)], fx);
    let bot = mix(flow_ba[idx_xy(x0, y0 + 1, w, h)], flow_ba[idx_xy(x0 + 1, y0 + 1, w, h)], fx);
    return mix(top, bot, fy);
}

fn sample_luma_a(px: f32, py: f32) -> f32 {
    let w = params.width;
    let h = params.height;
    let x0 = i32(floor(px));
    let y0 = i32(floor(py));
    let fx = px - f32(x0);
    let fy = py - f32(y0);
    let top = mix(luma_a[idx_xy(x0, y0, w, h)], luma_a[idx_xy(x0 + 1, y0, w, h)], fx);
    let bot = mix(luma_a[idx_xy(x0, y0 + 1, w, h)], luma_a[idx_xy(x0 + 1, y0 + 1, w, h)], fx);
    return mix(top, bot, fy);
}

fn sample_luma_b(px: f32, py: f32) -> f32 {
    let w = params.width;
    let h = params.height;
    let x0 = i32(floor(px));
    let y0 = i32(floor(py));
    let fx = px - f32(x0);
    let fy = py - f32(y0);
    let top = mix(luma_b[idx_xy(x0, y0, w, h)], luma_b[idx_xy(x0 + 1, y0, w, h)], fx);
    let bot = mix(luma_b[idx_xy(x0, y0 + 1, w, h)], luma_b[idx_xy(x0 + 1, y0 + 1, w, h)], fx);
    return mix(top, bot, fy);
}

fn candidate_error_patch(fp: vec2<f32>, vf: vec2<f32>, t: f32) -> vec3<f32> {
    let pa = fp - t * vf;
    let pb = fp + (1.0 - t) * vf;
    var photo = 0.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let off = vec2<f32>(f32(dx), f32(dy));
            photo = photo + abs(sample_luma_a(pa.x + off.x, pa.y + off.y) - sample_luma_b(pb.x + off.x, pb.y + off.y));
        }
    }
    photo = photo / 9.0;

    let fab = sample_vec2_ab(pa.x, pa.y);
    let fba = sample_vec2_ba(pb.x, pb.y);
    let occ_a = length(fab + sample_vec2_ba(pa.x + fab.x, pa.y + fab.y));
    let occ_b = length(fba + sample_vec2_ab(pb.x + fba.x, pb.y + fba.y));
    let total = photo + 0.03 * (occ_a + occ_b);
    return vec3<f32>(total, occ_a, occ_b);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    let fp = vec2<f32>(f32(gid.x), f32(gid.y));
    let t = params.t;

    var v1 = flow_ab[idx];
    let p1a = fp - t * v1;
    v1 = sample_vec2_ab(p1a.x, p1a.y);

    var v2 = -flow_ba[idx];
    let p2b = fp + (1.0 - t) * v2;
    v2 = -sample_vec2_ba(p2b.x, p2b.y);

    let v3 = 0.5 * (v1 + v2);
    let v0 = vec2<f32>(0.0, 0.0);

    let e1 = candidate_error_patch(fp, v1, t);
    let e2 = candidate_error_patch(fp, v2, t);
    let e3 = candidate_error_patch(fp, v3, t);
    let e0 = candidate_error_patch(fp, v0, t);

    // Slight bias against static (0,0) when equal so moving silhouettes stay crisp
    let c1 = e1.x;
    let c2 = e2.x;
    let c3 = e3.x;
    let c0 = e0.x + 0.015;
    let min_c = min(min(c1, c2), min(c3, c0));

    // Softmax blend avoids hard per-pixel discontinuities / torn-paper seams
    let sharp = 14.0;
    let w1 = exp(-(c1 - min_c) * sharp);
    let w2 = exp(-(c2 - min_c) * sharp);
    let w3 = exp(-(c3 - min_c) * sharp);
    let w0 = exp(-(c0 - min_c) * sharp);
    let wsum = max(w1 + w2 + w3 + w0, 1e-6);

    let blended_v = (v1 * w1 + v2 * w2 + v3 * w3 + v0 * w0) / wsum;
    let blended_occ = (e1.yz * w1 + e2.yz * w2 + e3.yz * w3 + e0.yz * w0) / wsum;

    out_target_flow[idx] = blended_v;
    out_target_occ[idx] = blended_occ;
}
"#;

// Velocity-aware bilateral filter on the target-time flow field: makes flat moving regions
// (like a bright jacket) completely coherent while preserving sharp velocity discontinuities at edges.
const WGSL_TARGET_FLOW_SMOOTH: &str = r#"
@group(0) @binding(1) var<storage, read> in_flow: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> out_flow: array<vec2<f32>>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let w = params.width;
    let h = params.height;
    let ix = i32(gid.x);
    let iy = i32(gid.y);
    let center_v = in_flow[gid.y * w + gid.x];

    var acc = vec2<f32>(0.0, 0.0);
    var wsum = 0.0;
    let inv_two_sigma_v2 = 1.0 / (2.0 * 2.0 * 2.0);
    let inv_two_sigma_s2 = 1.0 / (2.0 * 2.0 * 2.0);

    for (var dy: i32 = -2; dy <= 2; dy = dy + 1) {
        for (var dx: i32 = -2; dx <= 2; dx = dx + 1) {
            let nidx = idx_xy(ix + dx, iy + dy, w, h);
            let nv = in_flow[nidx];
            let dv = nv - center_v;
            let ws = exp(-f32(dx * dx + dy * dy) * inv_two_sigma_s2);
            let wv = exp(-dot(dv, dv) * inv_two_sigma_v2);
            let wt = ws * wv;
            acc = acc + nv * wt;
            wsum = wsum + wt;
        }
    }

    out_flow[gid.y * w + gid.x] = acc / max(wsum, 1e-6);
}
"#;

// Full-resolution synthesis warping native RGBA pixels with anti-ringing Catmull-Rom bicubic sampling
// along the coherent target-time flow field.
const WGSL_SYNTHESIZE: &str = r#"
@group(0) @binding(1) var<storage, read> frame_a: array<u32>;
@group(0) @binding(2) var<storage, read> frame_b: array<u32>;
@group(0) @binding(3) var<storage, read> target_flow: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> target_occ: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> out_rgba: array<u32>;

fn sample_target_flow(px: f32, py: f32) -> vec2<f32> {
    let w = params.prev_width;
    let h = params.prev_height;
    let x0 = i32(floor(px));
    let y0 = i32(floor(py));
    let fx = px - f32(x0);
    let fy = py - f32(y0);
    let top = mix(target_flow[idx_xy(x0, y0, w, h)], target_flow[idx_xy(x0 + 1, y0, w, h)], fx);
    let bot = mix(target_flow[idx_xy(x0, y0 + 1, w, h)], target_flow[idx_xy(x0 + 1, y0 + 1, w, h)], fx);
    return mix(top, bot, fy);
}

fn sample_target_occ(px: f32, py: f32) -> vec2<f32> {
    let w = params.prev_width;
    let h = params.prev_height;
    let x0 = i32(floor(px));
    let y0 = i32(floor(py));
    let fx = px - f32(x0);
    let fy = py - f32(y0);
    let top = mix(target_occ[idx_xy(x0, y0, w, h)], target_occ[idx_xy(x0 + 1, y0, w, h)], fx);
    let bot = mix(target_occ[idx_xy(x0, y0 + 1, w, h)], target_occ[idx_xy(x0 + 1, y0 + 1, w, h)], fx);
    return mix(top, bot, fy);
}

fn sample_rgba_catmull_a(px: f32, py: f32) -> vec4<f32> {
    let w = params.width;
    let h = params.height;
    let x0 = i32(floor(px));
    let y0 = i32(floor(py));
    let fx = px - f32(x0);
    let fy = py - f32(y0);
    var acc = vec4<f32>(0.0);
    var wsum = 0.0;
    var mn = vec4<f32>(1.0);
    var mx = vec4<f32>(0.0);
    for (var j: i32 = -1; j <= 2; j = j + 1) {
        let wy = cubic_weight(fy - f32(j));
        for (var i: i32 = -1; i <= 2; i = i + 1) {
            let s = unpack_rgba(frame_a[idx_xy(x0 + i, y0 + j, w, h)]);
            if (i >= 0 && i <= 1 && j >= 0 && j <= 1) {
                mn = min(mn, s);
                mx = max(mx, s);
            }
            let wt = cubic_weight(fx - f32(i)) * wy;
            acc = acc + s * wt;
            wsum = wsum + wt;
        }
    }
    return clamp(acc / max(wsum, 1e-6), mn, mx);
}

fn sample_rgba_catmull_b(px: f32, py: f32) -> vec4<f32> {
    let w = params.width;
    let h = params.height;
    let x0 = i32(floor(px));
    let y0 = i32(floor(py));
    let fx = px - f32(x0);
    let fy = py - f32(y0);
    var acc = vec4<f32>(0.0);
    var wsum = 0.0;
    var mn = vec4<f32>(1.0);
    var mx = vec4<f32>(0.0);
    for (var j: i32 = -1; j <= 2; j = j + 1) {
        let wy = cubic_weight(fy - f32(j));
        for (var i: i32 = -1; i <= 2; i = i + 1) {
            let s = unpack_rgba(frame_b[idx_xy(x0 + i, y0 + j, w, h)]);
            if (i >= 0 && i <= 1 && j >= 0 && j <= 1) {
                mn = min(mn, s);
                mx = max(mx, s);
            }
            let wt = cubic_weight(fx - f32(i)) * wy;
            acc = acc + s * wt;
            wsum = wsum + wt;
        }
    }
    return clamp(acc / max(wsum, 1e-6), mn, mx);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    let p = vec2<f32>(f32(gid.x), f32(gid.y));
    let to_flow = vec2<f32>(f32(params.prev_width) / f32(params.width), f32(params.prev_height) / f32(params.height));
    let to_full = vec2<f32>(f32(params.width) / f32(params.prev_width), f32(params.height) / f32(params.prev_height));
    let fp = (p + vec2<f32>(0.5, 0.5)) * to_flow - vec2<f32>(0.5, 0.5);
    let t = params.t;

    let vf = sample_target_flow(fp.x, fp.y);
    let occ = sample_target_occ(fp.x, fp.y);
    let v_full = vf * to_full;

    let pa = p - t * v_full;
    let pb = p + (1.0 - t) * v_full;

    let col_a = sample_rgba_catmull_a(pa.x, pa.y);
    let col_b = sample_rgba_catmull_b(pb.x, pb.y);

    // Occlusion-weighted blend based on smooth forward-backward consistency
    let w_a = (1.0 - t) * exp(-occ.x * 0.45);
    let w_b = t * exp(-occ.y * 0.45);
    let w_sum = w_a + w_b;
    var warped = (col_a * w_a + col_b * w_b) / max(w_sum, 1e-6);

    // Smooth fallback toward linear temporal blend on extreme unresolvable occlusions
    let diff_rgb = (abs(col_a.x - col_b.x) + abs(col_a.y - col_b.y) + abs(col_a.z - col_b.z)) / 3.0;
    let fallback_mix = smoothstep(0.16, 0.42, diff_rgb);
    if (fallback_mix > 0.001) {
        let lin = mix(unpack_rgba(frame_a[idx]), unpack_rgba(frame_b[idx]), t);
        warped = mix(warped, lin, fallback_mix);
    }

    warped.w = 1.0;
    out_rgba[idx] = pack_rgba(warped);
}
"#;

/// Detects a hardware-accelerated (or default) GPU adapter suitable for compute frame generation.
pub fn detect_gpu_framegen_device() -> Option<String> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))?;
    let info = adapter.get_info();
    Some(format!("{} ({:?})", info.name, info.backend))
}

/// Runs a cached one-time ~50 ms GPU micro-benchmark (`960×540` `Balanced` flow pass) and
/// returns the recommended concrete [`GpuOpticalFlowQuality`] preset plus measured elapsed ms.
pub fn recommend_gpu_optical_flow_quality() -> Option<(GpuOpticalFlowQuality, f64)> {
    static AUTO_CACHE: OnceLock<Option<(GpuOpticalFlowQuality, f64)>> = OnceLock::new();
    *AUTO_CACHE.get_or_init(|| {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))?;
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            return Some((GpuOpticalFlowQuality::Fast, 0.0));
        }

        let w = 960u32;
        let h = 540u32;
        let mut gen =
            GpuFrameGenerator::new_with_quality(w, h, GpuOpticalFlowQuality::Balanced).ok()?;
        let frame_a = vec![48u8; (w * h * 4) as usize];
        let mut frame_b = vec![48u8; (w * h * 4) as usize];
        for y in 200..320 {
            for x in 400..560 {
                let off = ((y * w + x) * 4) as usize;
                frame_b[off] = 210;
                frame_b[off + 1] = 210;
                frame_b[off + 2] = 210;
                frame_b[off + 3] = 255;
            }
        }

        // Warmup submit to compile shaders/pipelines and stabilize clocks
        gen.prepare_pair(&frame_a, &frame_b);
        gen.device.poll(wgpu::Maintain::Wait);

        let t0 = Instant::now();
        gen.prepare_pair(&frame_a, &frame_b);
        gen.device.poll(wgpu::Maintain::Wait);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let recommended = if elapsed_ms < 12.0 {
            GpuOpticalFlowQuality::Ultra
        } else if elapsed_ms < 28.0 {
            GpuOpticalFlowQuality::High
        } else if elapsed_ms < 70.0 {
            GpuOpticalFlowQuality::Balanced
        } else {
            GpuOpticalFlowQuality::Fast
        };
        Some((recommended, elapsed_ms))
    })
}

struct PrebuiltPass {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    _params_buf: wgpu::Buffer,
    groups_x: u32,
    groups_y: u32,
    label: &'static str,
}

/// Reusable GPU compute session for pyramidal bidirectional optical flow frame generation.
pub struct GpuFrameGenerator {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pub adapter_name: String,
    pub resolved_quality: GpuOpticalFlowQuality,
    width: u32,
    height: u32,
    flow_width: u32,
    flow_height: u32,

    frame_a_rgba: wgpu::Buffer,
    frame_b_rgba: wgpu::Buffer,
    out_rgba: wgpu::Buffer,
    staging_readback: wgpu::Buffer,

    /// Batched dispatches (batch 0: pyramid/denoise/gradients; batches 1..=levels: one per level)
    /// to keep individual GPU command buffers well within OS watchdog / TDR limits.
    prepare_batches: Vec<Vec<PrebuiltPass>>,

    /// Flow-resolution uniform buffer for target-time flow build, median, and smooth passes.
    synth_flow_params_buf: wgpu::Buffer,
    build_target_pipeline: wgpu::ComputePipeline,
    build_target_bind_group: wgpu::BindGroup,
    target_median_pipeline: wgpu::ComputePipeline,
    target_median_bind_group: wgpu::BindGroup,
    target_smooth_pipeline: wgpu::ComputePipeline,
    target_smooth_bind_group: wgpu::BindGroup,

    /// Full-resolution uniform buffer for final Catmull-Rom synthesis.
    synth_params_buf: wgpu::Buffer,
    synth_pipeline: wgpu::ComputePipeline,
    synth_bind_group: wgpu::BindGroup,
}

fn create_compute_pipeline(
    device: &wgpu::Device,
    label: &str,
    shader_body: &str,
) -> wgpu::ComputePipeline {
    let source = format!("{WGSL_COMMON}\n{shader_body}");
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

fn dispatch_groups(width: u32, height: u32) -> (u32, u32) {
    (width.div_ceil(16), height.div_ceil(16))
}

fn build_pass(
    device: &wgpu::Device,
    pipeline: &wgpu::ComputePipeline,
    params: ShaderParams,
    buffers: &[&wgpu::Buffer],
    label: &'static str,
) -> PrebuiltPass {
    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let mut entries = Vec::with_capacity(buffers.len() + 1);
    entries.push(wgpu::BindGroupEntry {
        binding: 0,
        resource: params_buf.as_entire_binding(),
    });
    for (i, buf) in buffers.iter().enumerate() {
        entries.push(wgpu::BindGroupEntry {
            binding: (i + 1) as u32,
            resource: buf.as_entire_binding(),
        });
    }
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let (groups_x, groups_y) = dispatch_groups(params.width, params.height);
    PrebuiltPass {
        pipeline: pipeline.clone(),
        bind_group,
        _params_buf: params_buf,
        groups_x,
        groups_y,
        label,
    }
}

struct PyramidLevel {
    width: u32,
    height: u32,
    luma_a: wgpu::Buffer,
    luma_b: wgpu::Buffer,
    feat_a: wgpu::Buffer,
    feat_b: wgpu::Buffer,
    flow_ab: wgpu::Buffer,
    flow_ba: wgpu::Buffer,
    flow_tmp: wgpu::Buffer,
}

impl GpuFrameGenerator {
    /// Initializes a GPU compute optical flow session using the `Balanced` preset.
    pub fn new(width: u32, height: u32) -> Result<Self, String> {
        Self::new_with_quality(width, height, GpuOpticalFlowQuality::Balanced)
    }

    /// Initializes a GPU compute optical flow session for frames of dimensions `(width, height)`
    /// with the specified [`GpuOpticalFlowQuality`] preset (`Auto` runs a cached one-time probe).
    pub fn new_with_quality(
        width: u32,
        height: u32,
        quality: GpuOpticalFlowQuality,
    ) -> Result<Self, String> {
        if width < 2 || height < 2 {
            return Err(format!(
                "Invalid frame dimensions {width}x{height} for GPU framegen"
            ));
        }

        let resolved_quality = if quality == GpuOpticalFlowQuality::Auto {
            recommend_gpu_optical_flow_quality()
                .map(|(q, _)| q)
                .unwrap_or(GpuOpticalFlowQuality::Balanced)
        } else {
            quality
        };
        let cfg = resolved_quality.flow_config();

        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| {
            "No compatible GPU compute adapter found for GPU Frame Generation".to_string()
        })?;

        let info = adapter.get_info();
        let adapter_name = format!("{} ({:?})", info.name, info.backend);

        let adapter_limits = adapter.limits();
        let max_cap = 512 * 1024 * 1024u32;
        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: adapter_limits
                .max_storage_buffer_binding_size
                .min(max_cap),
            max_buffer_size: adapter_limits.max_buffer_size.min(max_cap as u64),
            ..Default::default()
        };

        let rgba_bytes = (width as u64) * (height as u64) * 4;
        if rgba_bytes > limits.max_storage_buffer_binding_size as u64 {
            return Err(format!(
                "Frame size {width}x{height} ({} MB RGBA) exceeds GPU storage buffer limit ({} MB)",
                rgba_bytes / (1024 * 1024),
                limits.max_storage_buffer_binding_size / (1024 * 1024)
            ));
        }

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("cutdub_gpu_framegen"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("Failed to create GPU compute device: {e}"))?;

        let max_side = width.max(height);
        let (flow_width, flow_height) = if max_side > cfg.max_flow_dim {
            let scale = (cfg.max_flow_dim as f64) / (max_side as f64);
            (
                ((width as f64 * scale).round() as u32).max(16),
                ((height as f64 * scale).round() as u32).max(16),
            )
        } else {
            (width, height)
        };

        let frame_a_rgba = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame_a_rgba"),
            size: rgba_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let frame_b_rgba = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame_b_rgba"),
            size: rgba_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let out_rgba = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("out_rgba"),
            size: rgba_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging_readback"),
            size: rgba_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let flow_px_count = (flow_width as u64) * (flow_height as u64);
        let luma_tmp = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("luma_tmp_0"),
            size: (flow_px_count * 4).max(16),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let target_flow_a = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("target_flow_a"),
            size: (flow_px_count * 8).max(16),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let target_flow_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("target_flow_b"),
            size: (flow_px_count * 8).max(16),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let target_occ = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("target_occ"),
            size: (flow_px_count * 8).max(16),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        // Build deep pyramid starting at flow resolution (level 0) down to min_dim >= 20
        let mut levels = Vec::with_capacity(MAX_PYRAMID_LEVELS);
        let mut lw = flow_width;
        let mut lh = flow_height;
        for lvl in 0..MAX_PYRAMID_LEVELS {
            let px_count = (lw as u64) * (lh as u64);
            let luma_bytes = (px_count * 4).max(16);
            let feat_bytes = (px_count * 16).max(16);
            let flow_bytes = (px_count * 8).max(16);
            let luma_a = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("luma_a_{lvl}")),
                size: luma_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let luma_b = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("luma_b_{lvl}")),
                size: luma_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let feat_a = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("feat_a_{lvl}")),
                size: feat_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let feat_b = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("feat_b_{lvl}")),
                size: feat_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let flow_ab = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("flow_ab_{lvl}")),
                size: flow_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let flow_ba = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("flow_ba_{lvl}")),
                size: flow_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let flow_tmp = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("flow_tmp_{lvl}")),
                size: flow_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            levels.push(PyramidLevel {
                width: lw,
                height: lh,
                luma_a,
                luma_b,
                feat_a,
                feat_b,
                flow_ab,
                flow_ba,
                flow_tmp,
            });
            if lw.min(lh) < 20 {
                break;
            }
            lw = (lw / 2).max(1);
            lh = (lh / 2).max(1);
        }

        let pipe_rgba_to_luma = create_compute_pipeline(&device, "rgba_to_luma", WGSL_RGBA_TO_LUMA);
        let pipe_luma_denoise = create_compute_pipeline(&device, "luma_denoise", WGSL_LUMA_DENOISE);
        let pipe_downsample =
            create_compute_pipeline(&device, "downsample_luma", WGSL_DOWNSAMPLE_LUMA);
        let pipe_grad = create_compute_pipeline(&device, "compute_grad", WGSL_COMPUTE_GRAD);
        let pipe_flow_refine = create_compute_pipeline(&device, "flow_refine", WGSL_FLOW_REFINE);
        let pipe_flow_median = create_compute_pipeline(&device, "flow_median", WGSL_FLOW_MEDIAN);
        let pipe_flow_smooth = create_compute_pipeline(&device, "flow_smooth", WGSL_FLOW_SMOOTH);
        let build_target_pipeline =
            create_compute_pipeline(&device, "build_target_flow", WGSL_BUILD_TARGET_FLOW);
        let target_smooth_pipeline =
            create_compute_pipeline(&device, "target_flow_smooth", WGSL_TARGET_FLOW_SMOOTH);
        let synth_pipeline = create_compute_pipeline(&device, "synthesize_frame", WGSL_SYNTHESIZE);

        // Batch 0: RGBA->luma + 3x3 Gaussian grain pre-denoise + pyramid + gradients
        let mut prepare_batches = Vec::with_capacity(levels.len() + 1);
        let mut pyramid_batch = Vec::new();
        let p_luma0 = ShaderParams {
            width: flow_width,
            height: flow_height,
            prev_width: width,
            prev_height: height,
            radius: 0,
            use_prev: 0,
            t: 0.0,
            patch_radius: cfg.patch_radius,
        };
        let p_denoise0 = ShaderParams {
            width: flow_width,
            height: flow_height,
            prev_width: flow_width,
            prev_height: flow_height,
            radius: 0,
            use_prev: 0,
            t: 0.0,
            patch_radius: cfg.patch_radius,
        };
        // A: rgba -> luma_tmp -> luma_a[0]
        pyramid_batch.push(build_pass(
            &device,
            &pipe_rgba_to_luma,
            p_luma0,
            &[&frame_a_rgba, &luma_tmp],
            "luma_a_raw",
        ));
        pyramid_batch.push(build_pass(
            &device,
            &pipe_luma_denoise,
            p_denoise0,
            &[&luma_tmp, &levels[0].luma_a],
            "luma_a_denoise",
        ));
        // B: rgba -> luma_tmp -> luma_b[0]
        pyramid_batch.push(build_pass(
            &device,
            &pipe_rgba_to_luma,
            p_luma0,
            &[&frame_b_rgba, &luma_tmp],
            "luma_b_raw",
        ));
        pyramid_batch.push(build_pass(
            &device,
            &pipe_luma_denoise,
            p_denoise0,
            &[&luma_tmp, &levels[0].luma_b],
            "luma_b_denoise",
        ));

        for lvl in 1..levels.len() {
            let p_down = ShaderParams {
                width: levels[lvl].width,
                height: levels[lvl].height,
                prev_width: levels[lvl - 1].width,
                prev_height: levels[lvl - 1].height,
                radius: 0,
                use_prev: 0,
                t: 0.0,
                patch_radius: cfg.patch_radius,
            };
            pyramid_batch.push(build_pass(
                &device,
                &pipe_downsample,
                p_down,
                &[&levels[lvl - 1].luma_a, &levels[lvl].luma_a],
                "down_a",
            ));
            pyramid_batch.push(build_pass(
                &device,
                &pipe_downsample,
                p_down,
                &[&levels[lvl - 1].luma_b, &levels[lvl].luma_b],
                "down_b",
            ));
        }

        for cur in &levels {
            let p_grad = ShaderParams {
                width: cur.width,
                height: cur.height,
                prev_width: cur.width,
                prev_height: cur.height,
                radius: 0,
                use_prev: 0,
                t: 0.0,
                patch_radius: cfg.patch_radius,
            };
            pyramid_batch.push(build_pass(
                &device,
                &pipe_grad,
                p_grad,
                &[&cur.luma_a, &cur.feat_a],
                "grad_a",
            ));
            pyramid_batch.push(build_pass(
                &device,
                &pipe_grad,
                p_grad,
                &[&cur.luma_b, &cur.feat_b],
                "grad_b",
            ));
        }
        prepare_batches.push(pyramid_batch);

        // Batches 1..=levels.len(): one watchdog/TDR-safe submit per pyramid level
        let coarsest = levels.len() - 1;
        for lvl in (0..=coarsest).rev() {
            let cur = &levels[lvl];
            let has_prev = lvl < coarsest;
            let (prev_w, prev_h) = if has_prev {
                (levels[lvl + 1].width, levels[lvl + 1].height)
            } else {
                (cur.width, cur.height)
            };
            let radius = if lvl == 0 {
                cfg.fine_radius
            } else {
                cfg.coarse_radius
            };
            let p_flow = ShaderParams {
                width: cur.width,
                height: cur.height,
                prev_width: prev_w,
                prev_height: prev_h,
                radius,
                use_prev: u32::from(has_prev),
                t: 0.0,
                patch_radius: cfg.patch_radius,
            };
            let p_step1 = ShaderParams {
                width: cur.width,
                height: cur.height,
                radius: 1,
                ..p_flow
            };
            let p_step2 = ShaderParams { radius: 2, ..p_step1 };
            let p_step4 = ShaderParams { radius: 4, ..p_step1 };

            let prev_ab = if has_prev {
                &levels[lvl + 1].flow_ab
            } else {
                &cur.flow_tmp
            };
            let prev_ba = if has_prev {
                &levels[lvl + 1].flow_ba
            } else {
                &cur.flow_tmp
            };

            let mut level_batch = Vec::with_capacity(14);
            // A -> B: refine -> median(->tmp) -> à-trous bilateral(1->flow, 2->tmp, 4->flow)
            level_batch.push(build_pass(
                &device,
                &pipe_flow_refine,
                p_flow,
                &[&cur.feat_a, &cur.feat_b, prev_ab, &cur.flow_ab],
                "refine_ab",
            ));
            level_batch.push(build_pass(
                &device,
                &pipe_flow_median,
                p_step1,
                &[&cur.flow_ab, &cur.flow_tmp],
                "median_ab_1",
            ));
            level_batch.push(build_pass(
                &device,
                &pipe_flow_smooth,
                p_step1,
                &[&cur.luma_a, &cur.flow_tmp, &cur.flow_ab],
                "smooth_ab_s1",
            ));
            level_batch.push(build_pass(
                &device,
                &pipe_flow_smooth,
                p_step2,
                &[&cur.luma_a, &cur.flow_ab, &cur.flow_tmp],
                "smooth_ab_s2",
            ));
            level_batch.push(build_pass(
                &device,
                &pipe_flow_smooth,
                p_step4,
                &[&cur.luma_a, &cur.flow_tmp, &cur.flow_ab],
                "smooth_ab_s4",
            ));
            if cfg.smooth_cycles >= 2 {
                level_batch.push(build_pass(
                    &device,
                    &pipe_flow_median,
                    p_step1,
                    &[&cur.flow_ab, &cur.flow_tmp],
                    "median_ab_2",
                ));
                level_batch.push(build_pass(
                    &device,
                    &pipe_flow_smooth,
                    p_step2,
                    &[&cur.luma_a, &cur.flow_tmp, &cur.flow_ab],
                    "smooth_ab_s2b",
                ));
            }

            // B -> A: refine -> median(->tmp) -> à-trous bilateral(1->flow, 2->tmp, 4->flow)
            level_batch.push(build_pass(
                &device,
                &pipe_flow_refine,
                p_flow,
                &[&cur.feat_b, &cur.feat_a, prev_ba, &cur.flow_ba],
                "refine_ba",
            ));
            level_batch.push(build_pass(
                &device,
                &pipe_flow_median,
                p_step1,
                &[&cur.flow_ba, &cur.flow_tmp],
                "median_ba_1",
            ));
            level_batch.push(build_pass(
                &device,
                &pipe_flow_smooth,
                p_step1,
                &[&cur.luma_b, &cur.flow_tmp, &cur.flow_ba],
                "smooth_ba_s1",
            ));
            level_batch.push(build_pass(
                &device,
                &pipe_flow_smooth,
                p_step2,
                &[&cur.luma_b, &cur.flow_ba, &cur.flow_tmp],
                "smooth_ba_s2",
            ));
            level_batch.push(build_pass(
                &device,
                &pipe_flow_smooth,
                p_step4,
                &[&cur.luma_b, &cur.flow_tmp, &cur.flow_ba],
                "smooth_ba_s4",
            ));
            if cfg.smooth_cycles >= 2 {
                level_batch.push(build_pass(
                    &device,
                    &pipe_flow_median,
                    p_step1,
                    &[&cur.flow_ba, &cur.flow_tmp],
                    "median_ba_2",
                ));
                level_batch.push(build_pass(
                    &device,
                    &pipe_flow_smooth,
                    p_step2,
                    &[&cur.luma_b, &cur.flow_tmp, &cur.flow_ba],
                    "smooth_ba_s2b",
                ));
            }
            prepare_batches.push(level_batch);
        }

        // Flow-resolution uniform & bind groups for target-time flow field construction
        let synth_flow_params = ShaderParams {
            width: flow_width,
            height: flow_height,
            prev_width: flow_width,
            prev_height: flow_height,
            radius: 1,
            use_prev: 0,
            t: 0.5,
            patch_radius: cfg.patch_radius,
        };
        let synth_flow_params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("synth_flow_params"),
            contents: bytemuck::bytes_of(&synth_flow_params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let lvl0 = &levels[0];
        let build_target_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("build_target_flow"),
            layout: &build_target_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: synth_flow_params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lvl0.luma_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: lvl0.luma_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: lvl0.flow_ab.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: lvl0.flow_ba.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: target_flow_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: target_occ.as_entire_binding(),
                },
            ],
        });
        let target_median_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("target_flow_median"),
            layout: &pipe_flow_median.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: synth_flow_params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: target_flow_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: target_flow_b.as_entire_binding(),
                },
            ],
        });
        let target_smooth_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("target_flow_smooth"),
            layout: &target_smooth_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: synth_flow_params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: target_flow_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: target_flow_a.as_entire_binding(),
                },
            ],
        });

        // Full-resolution uniform & bind group for final anti-ringing Catmull-Rom synthesis
        let synth_params = ShaderParams {
            width,
            height,
            prev_width: flow_width,
            prev_height: flow_height,
            radius: 0,
            use_prev: 0,
            t: 0.5,
            patch_radius: cfg.patch_radius,
        };
        let synth_params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("synth_params"),
            contents: bytemuck::bytes_of(&synth_params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let synth_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("synthesize"),
            layout: &synth_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: synth_params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: frame_a_rgba.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: frame_b_rgba.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: target_flow_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: target_occ.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: out_rgba.as_entire_binding(),
                },
            ],
        });

        Ok(Self {
            device,
            queue,
            adapter_name,
            resolved_quality,
            width,
            height,
            flow_width,
            flow_height,
            frame_a_rgba,
            frame_b_rgba,
            out_rgba,
            staging_readback,
            prepare_batches,
            synth_flow_params_buf,
            build_target_pipeline,
            build_target_bind_group,
            target_median_pipeline: pipe_flow_median,
            target_median_bind_group,
            target_smooth_pipeline,
            target_smooth_bind_group,
            synth_params_buf,
            synth_pipeline,
            synth_bind_group,
        })
    }

    /// Fast CPU strided luma mean-absolute-difference scene-cut detector (threshold `0.22`).
    pub fn is_scene_cut(frame_a: &[u8], frame_b: &[u8], width: u32, height: u32) -> bool {
        let expected = (width as usize) * (height as usize) * 4;
        if frame_a.len() < expected || frame_b.len() < expected || width == 0 || height == 0 {
            return false;
        }
        let step_x = (width as usize / 64).max(1);
        let step_y = (height as usize / 36).max(1);
        let mut diff_sum = 0.0f64;
        let mut count = 0u64;
        let w = width as usize;
        let h = height as usize;
        let mut y = 0usize;
        while y < h {
            let row = y * w * 4;
            let mut x = 0usize;
            while x < w {
                let off = row + x * 4;
                let la = 0.2126 * (frame_a[off] as f64)
                    + 0.7152 * (frame_a[off + 1] as f64)
                    + 0.0722 * (frame_a[off + 2] as f64);
                let lb = 0.2126 * (frame_b[off] as f64)
                    + 0.7152 * (frame_b[off + 1] as f64)
                    + 0.0722 * (frame_b[off + 2] as f64);
                diff_sum += (la - lb).abs() / 255.0;
                count += 1;
                x += step_x;
            }
            y += step_y;
        }
        if count == 0 {
            return false;
        }
        (diff_sum / (count as f64)) > 0.22
    }

    /// Uploads a source frame pair `(frame_a, frame_b)` and computes bidirectional pyramidal
    /// optical flow + median & à-trous bilateral smoothing using one watchdog-safe submit per level.
    pub fn prepare_pair(&mut self, frame_a_rgba: &[u8], frame_b_rgba: &[u8]) {
        self.queue.write_buffer(&self.frame_a_rgba, 0, frame_a_rgba);
        self.queue.write_buffer(&self.frame_b_rgba, 0, frame_b_rgba);

        for batch in &self.prepare_batches {
            let mut encoder =
                self.device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("prepare_pair_batch"),
                    });
            for p in batch {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(p.label),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&p.pipeline);
                pass.set_bind_group(0, &p.bind_group, &[]);
                pass.dispatch_workgroups(p.groups_x, p.groups_y, 1);
            }
            self.queue.submit(Some(encoder.finish()));
        }
    }

    /// Synthesizes an intermediate RGBA frame at `t` ∈ `(0.0, 1.0)` from the currently prepared pair.
    pub fn synthesize(&mut self, t: f32, out_rgba: &mut [u8]) -> Result<(), String> {
        let expected_len = (self.width as usize) * (self.height as usize) * 4;
        if out_rgba.len() < expected_len {
            return Err(format!(
                "Output buffer too small: got {}, expected {expected_len}",
                out_rgba.len()
            ));
        }

        let t_clamped = t.clamp(0.0, 1.0);
        let p_flow = ShaderParams {
            width: self.flow_width,
            height: self.flow_height,
            prev_width: self.flow_width,
            prev_height: self.flow_height,
            radius: 1,
            use_prev: 0,
            t: t_clamped,
            patch_radius: 1,
        };
        let p_full = ShaderParams {
            width: self.width,
            height: self.height,
            prev_width: self.flow_width,
            prev_height: self.flow_height,
            radius: 0,
            use_prev: 0,
            t: t_clamped,
            patch_radius: 1,
        };
        self.queue
            .write_buffer(&self.synth_flow_params_buf, 0, bytemuck::bytes_of(&p_flow));
        self.queue
            .write_buffer(&self.synth_params_buf, 0, bytemuck::bytes_of(&p_full));

        let (fgx, fgy) = dispatch_groups(self.flow_width, self.flow_height);
        let (gx, gy) = dispatch_groups(self.width, self.height);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("synthesize_and_copy"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("build_target_flow"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.build_target_pipeline);
            pass.set_bind_group(0, &self.build_target_bind_group, &[]);
            pass.dispatch_workgroups(fgx, fgy, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("target_flow_median"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.target_median_pipeline);
            pass.set_bind_group(0, &self.target_median_bind_group, &[]);
            pass.dispatch_workgroups(fgx, fgy, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("target_flow_smooth"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.target_smooth_pipeline);
            pass.set_bind_group(0, &self.target_smooth_bind_group, &[]);
            pass.dispatch_workgroups(fgx, fgy, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("synthesize"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.synth_pipeline);
            pass.set_bind_group(0, &self.synth_bind_group, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        encoder.copy_buffer_to_buffer(
            &self.out_rgba,
            0,
            &self.staging_readback,
            0,
            expected_len as u64,
        );
        self.queue.submit(Some(encoder.finish()));

        let slice = self.staging_readback.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| format!("GPU readback channel failed: {e}"))?
            .map_err(|e| format!("GPU buffer map failed: {e}"))?;

        {
            let data = slice.get_mapped_range();
            out_rgba[..expected_len].copy_from_slice(&data[..expected_len]);
        }
        self.staging_readback.unmap();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_square_frame(w: u32, h: u32, sx: i32, sy: i32, size: i32) -> Vec<u8> {
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let off = ((y as u32 * w + x as u32) * 4) as usize;
                let inside = x >= sx && x < sx + size && y >= sy && y < sy + size;
                let v = if inside { 255u8 } else { 20u8 };
                buf[off] = v;
                buf[off + 1] = v;
                buf[off + 2] = v;
                buf[off + 3] = 255;
            }
        }
        buf
    }

    fn make_grainy_jacket_frame(
        w: u32,
        h: u32,
        rect_x: i32,
        rect_y: i32,
        rect_w: i32,
        rect_h: i32,
        frame_seed: u32,
    ) -> Vec<u8> {
        let mut buf = vec![0u8; (w * h * 4) as usize];
        let hash = |x: i32, y: i32, seed: u32| -> i32 {
            let mut n = (x as u32)
                .wrapping_mul(374_761_393)
                .wrapping_add((y as u32).wrapping_mul(668_265_263))
                .wrapping_add(seed.wrapping_mul(2_246_822_519));
            n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
            n = n ^ (n >> 16);
            (n % 17) as i32 - 8 // deterministic film grain in [-8, +8]
        };

        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let off = ((y as u32 * w + x as u32) * 4) as usize;
                let inside = x >= rect_x
                    && x < rect_x + rect_w
                    && y >= rect_y
                    && y < rect_y + rect_h;
                let grain = hash(x, y, frame_seed);
                let (r, g, b) = if inside {
                    let v = (228 + grain).clamp(0, 255) as u8;
                    (v, v, v)
                } else {
                    // Textured dark background (vertical stripes + grain)
                    let base = if (x / 8) % 2 == 0 { 38 } else { 58 };
                    (
                        (base + grain).clamp(0, 255) as u8,
                        (base - 8 + grain).clamp(0, 255) as u8,
                        (base - 14 + grain).clamp(0, 255) as u8,
                    )
                };
                buf[off] = r;
                buf[off + 1] = g;
                buf[off + 2] = b;
                buf[off + 3] = 255;
            }
        }
        buf
    }

    fn mse_rgb(a: &[u8], b: &[u8]) -> f64 {
        let mut sum = 0.0f64;
        let mut n = 0usize;
        for (pa, pb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
            for c in 0..3 {
                let d = pa[c] as f64 - pb[c] as f64;
                sum += d * d;
                n += 1;
            }
        }
        sum / (n.max(1) as f64)
    }

    #[test]
    fn scene_cut_detector_distinguishes_shift_from_flash() {
        let w = 64u32;
        let h = 64u32;
        let a = make_square_frame(w, h, 16, 20, 16);
        let b_shift = make_square_frame(w, h, 24, 20, 16);
        assert!(!GpuFrameGenerator::is_scene_cut(&a, &b_shift, w, h));

        let black = vec![0u8; (w * h * 4) as usize];
        let white = vec![255u8; (w * h * 4) as usize];
        assert!(GpuFrameGenerator::is_scene_cut(&black, &white, w, h));
    }

    #[test]
    fn gpu_optical_flow_beats_linear_blend_on_moving_square() {
        let w = 64u32;
        let h = 64u32;
        let frame_a = make_square_frame(w, h, 16, 20, 16);
        let frame_b = make_square_frame(w, h, 24, 20, 16);
        let truth_mid = make_square_frame(w, h, 20, 20, 16);

        let mut blend_mid = vec![0u8; frame_a.len()];
        for ((out, pa), pb) in blend_mid.iter_mut().zip(&frame_a).zip(&frame_b) {
            *out = ((*pa as u16 + *pb as u16) / 2) as u8;
        }
        let blend_mse = mse_rgb(&blend_mid, &truth_mid);

        for quality in [
            GpuOpticalFlowQuality::Fast,
            GpuOpticalFlowQuality::Balanced,
            GpuOpticalFlowQuality::Ultra,
        ] {
            let mut gen = GpuFrameGenerator::new_with_quality(w, h, quality)
                .expect("GPU compute adapter required");
            gen.prepare_pair(&frame_a, &frame_b);
            let mut gpu_mid = vec![0u8; frame_a.len()];
            gen.synthesize(0.5, &mut gpu_mid)
                .expect("GPU synthesis failed");
            let gpu_mse = mse_rgb(&gpu_mid, &truth_mid);

            assert!(
                gpu_mse < blend_mse * 0.5,
                "Expected {quality:?} MSE ({gpu_mse:.1}) < 0.5 * blend MSE ({blend_mse:.1})"
            );
        }
    }

    #[test]
    fn gpu_optical_flow_stays_smooth_on_grainy_flat_moving_object() {
        if detect_gpu_framegen_device().is_none() {
            return;
        }
        let w = 160u32;
        let h = 120u32;
        let rw = 48i32;
        let rh = 64i32;
        let frame_a = make_grainy_jacket_frame(w, h, 48, 28, rw, rh, 1);
        let frame_b = make_grainy_jacket_frame(w, h, 60, 28, rw, rh, 2);
        let truth_mid = make_grainy_jacket_frame(w, h, 54, 28, rw, rh, 3);

        let mut blend_mid = vec![0u8; frame_a.len()];
        for ((out, pa), pb) in blend_mid.iter_mut().zip(&frame_a).zip(&frame_b) {
            *out = ((*pa as u16 + *pb as u16) / 2) as u8;
        }
        let blend_mse = mse_rgb(&blend_mid, &truth_mid);

        let mut gen = GpuFrameGenerator::new_with_quality(w, h, GpuOpticalFlowQuality::High)
            .expect("GPU init failed");
        gen.prepare_pair(&frame_a, &frame_b);
        let mut gpu_mid = vec![0u8; frame_a.len()];
        gen.synthesize(0.5, &mut gpu_mid)
            .expect("GPU synthesis failed");
        let gpu_mse = mse_rgb(&gpu_mid, &truth_mid);

        eprintln!(
            "Grainy jacket test: GPU MSE = {gpu_mse:.1}, blend MSE = {blend_mse:.1}"
        );
        assert!(
            gpu_mse < blend_mse * 0.65,
            "Expected GPU MSE ({gpu_mse:.1}) to beat blend MSE ({blend_mse:.1}) on grainy moving object"
        );

        // Check interior uniformity (inset 4 px from edges of the shifted rectangle x=54..102, y=28..92)
        let mut total = 0usize;
        let mut clean = 0usize;
        let mut dark_tears = 0usize;
        for y in 32..88 {
            for x in 58..98 {
                let off = ((y * w + x) * 4) as usize;
                let luma = (gpu_mid[off] as i32 + gpu_mid[off + 1] as i32 + gpu_mid[off + 2] as i32) / 3;
                total += 1;
                if (luma - 228).abs() <= 25 {
                    clean += 1;
                }
                if luma < 120 {
                    dark_tears += 1;
                }
            }
        }
        let clean_pct = (clean as f64) * 100.0 / (total as f64);
        assert!(
            clean_pct > 95.0 && dark_tears == 0,
            "Expected clean interior jacket ({clean_pct:.1}% within ±25, {dark_tears} dark tears)"
        );
    }

    #[test]
    fn gpu_optical_flow_auto_recommends_concrete_tier() {
        let Some((tier, probe_ms)) = recommend_gpu_optical_flow_quality() else {
            return;
        };
        eprintln!("Auto GPU Optical Flow recommendation: {tier:?} ({probe_ms:.1} ms probe)");
        assert_ne!(tier, GpuOpticalFlowQuality::Auto);
    }

    #[test]
    fn gpu_optical_flow_handles_4k_fast() {
        let Some(device_name) = detect_gpu_framegen_device() else {
            return;
        };
        let lower = device_name.to_ascii_lowercase();
        let is_software_rasterizer = lower.contains("llvmpipe")
            || lower.contains("lavapipe")
            || lower.contains("swiftshader")
            || lower.contains("microsoft basic render driver")
            || lower.contains("warp")
            || lower.contains("cpu");
        if is_software_rasterizer {
            eprintln!("Skipping 4K GPU timing benchmark on software rasterizer: {device_name}");
            return;
        }
        let w = 3840u32;
        let h = 2160u32;
        let frame_a = vec![40u8; (w * h * 4) as usize];
        let mut frame_b = vec![40u8; (w * h * 4) as usize];
        for y in 900..1100 {
            for x in 1700..1900 {
                let off = ((y * w + x) * 4) as usize;
                frame_b[off] = 220;
                frame_b[off + 1] = 220;
                frame_b[off + 2] = 220;
                frame_b[off + 3] = 255;
            }
        }
        let mut out = vec![0u8; (w * h * 4) as usize];

        let mut gen = GpuFrameGenerator::new_with_quality(w, h, GpuOpticalFlowQuality::Balanced)
            .expect("4K GPU init failed");
        assert_eq!(gen.flow_width, 960);
        let t0 = Instant::now();
        gen.prepare_pair(&frame_a, &frame_b);
        gen.synthesize(0.5, &mut out).expect("4K synthesis failed");
        let elapsed = t0.elapsed();
        eprintln!(
            "4K GPU Optical Flow pair (Balanced, prepare + synth): {:.1} ms",
            elapsed.as_secs_f64() * 1000.0
        );
        assert!(
            elapsed.as_secs_f64() < 5.0,
            "4K GPU optical flow took too long: {:.2}s",
            elapsed.as_secs_f64()
        );
    }
}
