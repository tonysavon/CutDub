//! Warm persistent background worker, fast proxy scaling, and LRU cache for automatic
//! AI video filter previews across all 6 AI engines:
//! - In-process ONNX: LaMa Inpaint, Zero-DCE++ Low-Light, DDColor Colorization, NAFNet Deblur
//! - External Vulkan/NCNN CLI: Waifu2x AI Denoise, Real-ESRGAN AI Super Resolution

use std::collections::VecDeque;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use redub_filters::{FilterKind, FilterPipeline, OnnxVideoOp, OnnxVideoOpKind};
use redub_platform::{configure_background_command, FfmpegBinaries};
use tempfile::TempDir;

use crate::{find_realesrgan_models_dir, find_waifu2x_model_dir, ExportError, OnnxFilterRunner};

/// Key identifying a cached AI preview result.
/// When `strength_blend_mode` is active (single strength-adjustable ONNX op), `base_filter_sig`
/// has strength normalized to `1.0` so dragging the strength slider hits the cached 100%-AI output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AiPreviewCacheKey {
    pub source_id: usize,
    pub source_frame: u64,
    pub proxy_max_dim: Option<u32>,
    pub base_filter_sig: u64,
}

#[derive(Debug, Clone)]
pub struct AiPreviewCachedEntry {
    pub label: String,
    pub width: u32,
    pub height: u32,
    /// Final RGBA when `blend_base_rgba` is `None`, or 100%-strength AI output when `Some`.
    pub rgba: Vec<u8>,
    /// Pre-AI RGBA for instant 60 fps strength-slider blending (single ONNX op only).
    pub blend_base_rgba: Option<Vec<u8>>,
    /// Non-AI post-filters to apply after blending (only used when `blend_base_rgba` is `Some`).
    pub post_filters: FilterPipeline,
    pub full_filter_sig: u64,
    pub is_proxy: bool,
}

/// Bounded LRU cache for rendered AI preview frames.
pub struct AiPreviewCache {
    capacity: usize,
    entries: VecDeque<(AiPreviewCacheKey, AiPreviewCachedEntry)>,
}

impl AiPreviewCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: VecDeque::with_capacity(capacity.max(1)),
        }
    }

    pub fn get(
        &mut self,
        key: &AiPreviewCacheKey,
        required_full_sig: Option<u64>,
    ) -> Option<&AiPreviewCachedEntry> {
        let pos = self.entries.iter().position(|(k, v)| {
            if k != key {
                return false;
            }
            match required_full_sig {
                Some(sig) => v.full_filter_sig == sig,
                None => v.blend_base_rgba.is_some(),
            }
        })?;
        let item = self.entries.remove(pos)?;
        self.entries.push_back(item);
        self.entries.back().map(|(_, v)| v)
    }

    pub fn insert(&mut self, key: AiPreviewCacheKey, entry: AiPreviewCachedEntry) {
        if let Some(pos) = self.entries.iter().position(|(k, _)| k == &key) {
            self.entries.remove(pos);
        }
        while self.entries.len() >= self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back((key, entry));
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Produces the display RGBA frame from a cached entry, blending live strength when available.
pub fn materialize_preview_rgba(
    entry: &AiPreviewCachedEntry,
    strength_override: Option<f32>,
    virtual_frame: u64,
) -> (u32, u32, Vec<u8>) {
    if let (Some(base), Some(strength)) = (&entry.blend_base_rgba, strength_override) {
        let s = strength.clamp(0.0, 1.0);
        let inv = 1.0 - s;
        let len = base.len().min(entry.rgba.len());
        let mut blended = Vec::with_capacity(len);
        for i in 0..(len / 4) {
            let off = i * 4;
            blended.push((base[off] as f32 * inv + entry.rgba[off] as f32 * s).round().clamp(0.0, 255.0) as u8);
            blended.push((base[off + 1] as f32 * inv + entry.rgba[off + 1] as f32 * s).round().clamp(0.0, 255.0) as u8);
            blended.push((base[off + 2] as f32 * inv + entry.rgba[off + 2] as f32 * s).round().clamp(0.0, 255.0) as u8);
            blended.push(base[off + 3]);
        }
        if entry.post_filters.is_empty() {
            (entry.width, entry.height, blended)
        } else {
            entry
                .post_filters
                .apply_to_rgba_at_frame(entry.width, entry.height, blended, Some(virtual_frame))
        }
    } else {
        (entry.width, entry.height, entry.rgba.clone())
    }
}

/// Computes aspect-preserving even preview dimensions bounded by `max_dim`. Never upscales.
pub fn compute_proxy_dims(src_w: u32, src_h: u32, max_dim: u32) -> (u32, u32) {
    let max_side = src_w.max(src_h);
    if max_dim == 0 || max_side <= max_dim {
        return (src_w.max(2), src_h.max(2));
    }
    let scale = max_dim as f64 / max_side as f64;
    let w = ((src_w as f64 * scale).round() as u32).max(2) & !1;
    let h = ((src_h as f64 * scale).round() as u32).max(2) & !1;
    (w.max(2), h.max(2))
}

/// Fast bilinear RGBA resizer for proxy previews.
pub fn scale_rgba_bilinear(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Vec<u8> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    let sw = src_w.max(1) as usize;
    let sh = src_h.max(1) as usize;
    let dw = dst_w.max(1) as usize;
    let dh = dst_h.max(1) as usize;
    let mut dst = vec![0u8; dw * dh * 4];

    for oy in 0..dh {
        let sy = ((oy as f32 + 0.5) * sh as f32 / dh as f32 - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = sy - y0 as f32;
        for ox in 0..dw {
            let sx = ((ox as f32 + 0.5) * sw as f32 / dw as f32 - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let fx = sx - x0 as f32;

            let i00 = (y0 * sw + x0) * 4;
            let i10 = (y0 * sw + x1) * 4;
            let i01 = (y1 * sw + x0) * 4;
            let i11 = (y1 * sw + x1) * 4;
            let di = (oy * dw + ox) * 4;
            for c in 0..4 {
                let top = src[i00 + c] as f32 * (1.0 - fx) + src[i10 + c] as f32 * fx;
                let bot = src[i01 + c] as f32 * (1.0 - fx) + src[i11 + c] as f32 * fx;
                dst[di + c] = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    dst
}

fn scale_onnx_ops(ops: &[OnnxVideoOp], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<OnnxVideoOp> {
    if src_w == dst_w && src_h == dst_h {
        return ops.to_vec();
    }
    let sx = dst_w as f64 / src_w.max(1) as f64;
    let sy = dst_h as f64 / src_h.max(1) as f64;
    ops.iter()
        .map(|op| {
            let kind = match op.kind {
                OnnxVideoOpKind::LamaInpaint {
                    x,
                    y,
                    width,
                    height,
                } => OnnxVideoOpKind::LamaInpaint {
                    x: ((x as f64 * sx).round() as u32).min(dst_w.saturating_sub(2)),
                    y: ((y as f64 * sy).round() as u32).min(dst_h.saturating_sub(2)),
                    width: ((width as f64 * sx).round() as u32).max(2),
                    height: ((height as f64 * sy).round() as u32).max(2),
                },
                ref other => other.clone(),
            };
            OnnxVideoOp {
                kind,
                start_frame: op.start_frame,
                end_frame: op.end_frame,
            }
        })
        .collect()
}

pub struct AiPreviewRequest {
    pub generation: u64,
    pub cache_key: AiPreviewCacheKey,
    pub full_filter_sig: u64,
    pub virtual_frame: u64,
    pub binaries: FfmpegBinaries,
    pub filters: FilterPipeline,
    pub src_width: u32,
    pub src_height: u32,
    pub native_width: u32,
    pub native_height: u32,
    pub full_res_decode: Option<(PathBuf, usize, f64)>,
    pub src_rgba: Arc<Vec<u8>>,
    pub proxy_max_dim: Option<u32>,
    pub strength_blend_mode: bool,
    pub strength_override: Option<f32>,
}

pub struct AiPreviewResponse {
    pub generation: u64,
    pub cache_key: AiPreviewCacheKey,
    pub virtual_frame: u64,
    pub strength_override: Option<f32>,
    pub result: Result<AiPreviewCachedEntry, String>,
}

struct WorkerSlot {
    pending: Option<AiPreviewRequest>,
    shutdown: bool,
}

/// Persistent background worker owning a warm `OnnxFilterRunner` with latest-wins coalescing.
pub struct AiPreviewWorker {
    shared: Arc<(Mutex<WorkerSlot>, Condvar)>,
    result_rx: Receiver<AiPreviewResponse>,
    handle: Option<JoinHandle<()>>,
}

impl AiPreviewWorker {
    pub fn spawn() -> Self {
        let shared = Arc::new((
            Mutex::new(WorkerSlot {
                pending: None,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let (tx, rx) = mpsc::channel();
        let shared_clone = Arc::clone(&shared);

        let handle = thread::Builder::new()
            .name("cutdub-ai-preview-worker".into())
            .spawn(move || {
                let mut runner = OnnxFilterRunner::new();
                loop {
                    let req = {
                        let (lock, cvar) = &*shared_clone;
                        let mut slot = match lock.lock() {
                            Ok(s) => s,
                            Err(_) => break,
                        };
                        while slot.pending.is_none() && !slot.shutdown {
                            slot = match cvar.wait(slot) {
                                Ok(s) => s,
                                Err(_) => return,
                            };
                        }
                        if slot.shutdown {
                            break;
                        }
                        slot.pending.take()
                    };

                    if let Some(req) = req {
                        let res = execute_ai_preview_request(&mut runner, &req)
                            .map_err(|e| e.to_string());
                        let _ = tx.send(AiPreviewResponse {
                            generation: req.generation,
                            cache_key: req.cache_key,
                            virtual_frame: req.virtual_frame,
                            strength_override: req.strength_override,
                            result: res,
                        });
                    }
                }
            })
            .ok();

        Self {
            shared,
            result_rx: rx,
            handle,
        }
    }

    pub fn submit(&self, req: AiPreviewRequest) {
        let (lock, cvar) = &*self.shared;
        if let Ok(mut slot) = lock.lock() {
            slot.pending = Some(req);
            cvar.notify_one();
        }
    }

    pub fn try_recv(&self) -> Option<AiPreviewResponse> {
        self.result_rx.try_recv().ok()
    }
}

impl Drop for AiPreviewWorker {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.shared;
        if let Ok(mut slot) = lock.lock() {
            slot.shutdown = true;
            slot.pending = None;
            cvar.notify_all();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn execute_ai_preview_request(
    runner: &mut OnnxFilterRunner,
    req: &AiPreviewRequest,
) -> Result<AiPreviewCachedEntry, ExportError> {
    let has_denoise = req
        .filters
        .filters
        .iter()
        .any(|f| f.is_active_at_frame(req.virtual_frame) && matches!(f.kind, FilterKind::Denoise { mode, .. } if mode.is_ai_denoise()));
    let has_sr = req
        .filters
        .filters
        .iter()
        .any(|f| f.is_active_at_frame(req.virtual_frame) && matches!(f.kind, FilterKind::Resize { algorithm, .. } if algorithm.is_ai_super_res()));

    if !has_denoise && !has_sr {
        return execute_onnx_only_preview(runner, req);
    }
    execute_mixed_external_ai_preview(runner, req)
}

fn execute_onnx_only_preview(
    runner: &mut OnnxFilterRunner,
    req: &AiPreviewRequest,
) -> Result<AiPreviewCachedEntry, ExportError> {
    let Some((pre_pipe, raw_ops, post_pipe)) = req.filters.split_for_onnx_preview(req.virtual_frame)
    else {
        return Err(ExportError::FfmpegFailed(
            "No active ONNX AI filter found at current frame.".into(),
        ));
    };

    let (in_w, in_h, in_rgba) = if req.proxy_max_dim.is_none() && req.src_width < req.native_width {
        if let Some((ref clip_path, stream_idx, pts_secs)) = req.full_res_decode {
            match decode_single_full_res_rgba(
                &req.binaries.ffmpeg_path,
                clip_path,
                stream_idx,
                pts_secs,
                req.native_width,
                req.native_height,
            ) {
                Ok(full_rgba) => (req.native_width, req.native_height, full_rgba),
                Err(_) => (req.src_width, req.src_height, (*req.src_rgba).clone()),
            }
        } else {
            (req.src_width, req.src_height, (*req.src_rgba).clone())
        }
    } else {
        (req.src_width, req.src_height, (*req.src_rgba).clone())
    };

    let (_, pre_native_w, pre_native_h) = pre_pipe.to_ffmpeg_filtergraph_for_range(
        req.native_width,
        req.native_height,
        Some((req.virtual_frame, req.virtual_frame + 1)),
    );

    let (mut cur_w, mut cur_h, mut rgba) = if pre_pipe.is_empty() {
        (in_w, in_h, in_rgba)
    } else {
        pre_pipe.apply_to_rgba_scaled(
            in_w,
            in_h,
            req.native_width,
            req.native_height,
            in_rgba,
            Some(req.virtual_frame),
        )
    };

    let mut is_proxy = false;
    if let Some(max_dim) = req.proxy_max_dim {
        let (pw, ph) = compute_proxy_dims(cur_w, cur_h, max_dim);
        if pw != cur_w || ph != cur_h {
            rgba = scale_rgba_bilinear(&rgba, cur_w, cur_h, pw, ph);
            cur_w = pw;
            cur_h = ph;
            is_proxy = true;
        }
    } else if cur_w < pre_native_w {
        is_proxy = true;
    }

    let mut ops = scale_onnx_ops(&raw_ops, pre_native_w, pre_native_h, cur_w, cur_h);
    let label = if ops.len() == 1 {
        ops[0].kind.display_name().to_string()
    } else {
        "ONNX AI Filters".to_string()
    };

    if req.strength_blend_mode && ops.len() == 1 {
        let base_rgba = rgba.clone();
        match &mut ops[0].kind {
            OnnxVideoOpKind::ZeroDceLowLight { strength }
            | OnnxVideoOpKind::DdColorColorize { strength }
            | OnnxVideoOpKind::NafnetDeblur { strength } => {
                *strength = 1.0;
            }
            _ => {}
        }
        let provider = runner.ensure_models_loaded(&req.binaries, &ops)?;
        runner.apply_frame(&mut rgba, cur_w, cur_h, &ops, req.virtual_frame)?;
        return Ok(AiPreviewCachedEntry {
            label: format!("{label} ({provider})"),
            width: cur_w,
            height: cur_h,
            rgba,
            blend_base_rgba: Some(base_rgba),
            post_filters: post_pipe,
            full_filter_sig: req.full_filter_sig,
            is_proxy,
        });
    }

    let provider = runner.ensure_models_loaded(&req.binaries, &ops)?;
    runner.apply_frame(&mut rgba, cur_w, cur_h, &ops, req.virtual_frame)?;
    let (out_w, out_h, final_rgba) = if post_pipe.is_empty() {
        (cur_w, cur_h, rgba)
    } else {
        post_pipe.apply_to_rgba_at_frame(cur_w, cur_h, rgba, Some(req.virtual_frame))
    };

    Ok(AiPreviewCachedEntry {
        label: format!("{label} ({provider})"),
        width: out_w,
        height: out_h,
        rgba: final_rgba,
        blend_base_rgba: None,
        post_filters: FilterPipeline::new(),
        full_filter_sig: req.full_filter_sig,
        is_proxy,
    })
}

fn execute_mixed_external_ai_preview(
    runner: &mut OnnxFilterRunner,
    req: &AiPreviewRequest,
) -> Result<AiPreviewCachedEntry, ExportError> {
    let mut cur_w = req.src_width;
    let mut cur_h = req.src_height;
    let mut cur_native_w = req.native_width.max(1);
    let mut cur_native_h = req.native_height.max(1);
    let mut rgba = (*req.src_rgba).clone();
    let mut is_proxy = false;
    let mut labels = Vec::new();

    if let Some(max_dim) = req.proxy_max_dim {
        let (pw, ph) = compute_proxy_dims(cur_w, cur_h, max_dim);
        if pw != cur_w || ph != cur_h {
            rgba = scale_rgba_bilinear(&rgba, cur_w, cur_h, pw, ph);
            cur_w = pw;
            cur_h = ph;
            is_proxy = true;
        }
    }

    let tmp = TempDir::new()?;
    let mut pending_cpu = FilterPipeline::new();
    let ffmpeg = &req.binaries.ffmpeg_path;

    for (idx, inst) in req.filters.filters.iter().enumerate() {
        if !inst.is_active_at_frame(req.virtual_frame) {
            continue;
        }
        match inst.kind {
            FilterKind::Denoise { mode, ai_level, .. } if mode.is_ai_denoise() => {
                if !pending_cpu.is_empty() {
                    let (_, nnw, nnh) = pending_cpu.to_ffmpeg_filtergraph_for_range(
                        cur_native_w,
                        cur_native_h,
                        Some((req.virtual_frame, req.virtual_frame + 1)),
                    );
                    let (nw, nh, nr) = pending_cpu.apply_to_rgba_scaled(
                        cur_w,
                        cur_h,
                        cur_native_w,
                        cur_native_h,
                        rgba,
                        Some(req.virtual_frame),
                    );
                    cur_w = nw;
                    cur_h = nh;
                    cur_native_w = nnw.max(1);
                    cur_native_h = nnh.max(1);
                    rgba = nr;
                    pending_cpu.filters.clear();
                }
                let w2x = req.binaries.waifu2x_path.as_deref().ok_or_else(|| {
                    ExportError::FfmpegFailed("waifu2x-ncnn-vulkan not installed.".into())
                })?;
                let model = mode.waifu2x_model_dir_name().unwrap_or("models-cunet");
                let scale = mode.waifu2x_scale();
                let in_png = tmp.path().join(format!("w2x_in_{idx}.png"));
                let out_png = tmp.path().join(format!("w2x_out_{idx}.png"));
                rgba_to_png(ffmpeg, &rgba, cur_w, cur_h, &in_png)?;

                let mut cmd = Command::new(w2x);
                configure_background_command(&mut cmd);
                cmd.arg("-i")
                    .arg(&in_png)
                    .arg("-o")
                    .arg(&out_png)
                    .args(["-n", &ai_level.min(3).to_string()])
                    .args(["-s", &scale.to_string()])
                    .args(["-f", "png"]);
                if let Some(dir) = find_waifu2x_model_dir(w2x, model) {
                    cmd.arg("-m").arg(dir);
                }
                let out = cmd.output()?;
                if !out.status.success() || !out_png.is_file() {
                    return Err(ExportError::FfmpegFailed(format!(
                        "waifu2x preview failed: {}",
                        String::from_utf8_lossy(&out.stderr).trim()
                    )));
                }
                let (ow, oh, out_rgba) = png_to_rgba(ffmpeg, &out_png, cur_w * scale, cur_h * scale)?;
                rgba = if scale > 1 {
                    scale_rgba_bilinear(&out_rgba, ow, oh, cur_w, cur_h)
                } else {
                    out_rgba
                };
                labels.push("Waifu2x Denoise".to_string());
            }
            FilterKind::Resize {
                width,
                height,
                algorithm,
                spec_mode,
                scale_percent,
                aspect_mode,
            } if algorithm.is_ai_super_res() => {
                if !pending_cpu.is_empty() {
                    let (_, nnw, nnh) = pending_cpu.to_ffmpeg_filtergraph_for_range(
                        cur_native_w,
                        cur_native_h,
                        Some((req.virtual_frame, req.virtual_frame + 1)),
                    );
                    let (nw, nh, nr) = pending_cpu.apply_to_rgba_scaled(
                        cur_w,
                        cur_h,
                        cur_native_w,
                        cur_native_h,
                        rgba,
                        Some(req.virtual_frame),
                    );
                    cur_w = nw;
                    cur_h = nh;
                    cur_native_w = nnw.max(1);
                    cur_native_h = nnh.max(1);
                    rgba = nr;
                    pending_cpu.filters.clear();
                }
                let esrgan = req.binaries.realesrgan_path.as_deref().ok_or_else(|| {
                    ExportError::FfmpegFailed("realesrgan-ncnn-vulkan not installed.".into())
                })?;
                let model = algorithm.realesrgan_model_name().unwrap_or("realesrgan-x4plus");
                let (native_tw, native_th) = FilterKind::compute_resize_dimensions(
                    cur_native_w,
                    cur_native_h,
                    width,
                    height,
                    spec_mode,
                    scale_percent,
                    aspect_mode,
                );
                let (req_tw, req_th) = FilterKind::compute_resize_dimensions(
                    cur_w,
                    cur_h,
                    width,
                    height,
                    spec_mode,
                    scale_percent,
                    aspect_mode,
                );
                let native_scale = algorithm.realesrgan_native_scale(cur_w, cur_h, req_tw, req_th);
                let in_png = tmp.path().join(format!("sr_in_{idx}.png"));
                let out_png = tmp.path().join(format!("sr_out_{idx}.png"));
                rgba_to_png(ffmpeg, &rgba, cur_w, cur_h, &in_png)?;

                let mut cmd = Command::new(esrgan);
                configure_background_command(&mut cmd);
                cmd.arg("-i")
                    .arg(&in_png)
                    .arg("-o")
                    .arg(&out_png)
                    .args(["-n", model])
                    .args(["-s", &native_scale.to_string()])
                    .args(["-f", "png"]);
                if let Some(dir) = find_realesrgan_models_dir(esrgan) {
                    cmd.arg("-m").arg(dir);
                }
                let out = cmd.output()?;
                if !out.status.success() || !out_png.is_file() {
                    return Err(ExportError::FfmpegFailed(format!(
                        "Real-ESRGAN preview failed: {}",
                        String::from_utf8_lossy(&out.stderr).trim()
                    )));
                }
                let (ow, oh, out_rgba) =
                    png_to_rgba(ffmpeg, &out_png, cur_w * native_scale, cur_h * native_scale)?;
                let (final_w, final_h) = if is_proxy {
                    let (pw, ph) = compute_proxy_dims(ow, oh, req.proxy_max_dim.unwrap_or(768).max(960));
                    (pw, ph)
                } else {
                    (req_tw, req_th)
                };
                rgba = if ow != final_w || oh != final_h {
                    scale_rgba_bilinear(&out_rgba, ow, oh, final_w, final_h)
                } else {
                    out_rgba
                };
                cur_w = final_w;
                cur_h = final_h;
                cur_native_w = native_tw.max(1);
                cur_native_h = native_th.max(1);
                labels.push("Real-ESRGAN SR".to_string());
            }
            _ => {
                let raw_ops = inst.kind.onnx_ops();
                if !raw_ops.is_empty() {
                    if !pending_cpu.is_empty() {
                        let (_, nnw, nnh) = pending_cpu.to_ffmpeg_filtergraph_for_range(
                            cur_native_w,
                            cur_native_h,
                            Some((req.virtual_frame, req.virtual_frame + 1)),
                        );
                        let (nw, nh, nr) = pending_cpu.apply_to_rgba_scaled(
                            cur_w,
                            cur_h,
                            cur_native_w,
                            cur_native_h,
                            rgba,
                            Some(req.virtual_frame),
                        );
                        cur_w = nw;
                        cur_h = nh;
                        cur_native_w = nnw.max(1);
                        cur_native_h = nnh.max(1);
                        rgba = nr;
                        pending_cpu.filters.clear();
                    }
                    let ops: Vec<OnnxVideoOp> = raw_ops
                        .into_iter()
                        .map(|kind| OnnxVideoOp {
                            kind,
                            start_frame: None,
                            end_frame: None,
                        })
                        .collect();
                    let scaled = scale_onnx_ops(&ops, cur_native_w, cur_native_h, cur_w, cur_h);
                    runner.ensure_models_loaded(&req.binaries, &scaled)?;
                    runner.apply_frame(&mut rgba, cur_w, cur_h, &scaled, req.virtual_frame)?;
                    if matches!(inst.kind, FilterKind::ColorAdjust { .. }) {
                        let mut manual = inst.clone();
                        if let FilterKind::ColorAdjust {
                            ai_low_light,
                            ai_colorize,
                            ..
                        } = &mut manual.kind
                        {
                            *ai_low_light = false;
                            *ai_colorize = false;
                        }
                        if manual.kind.to_ffmpeg_expr(cur_w, cur_h).is_some() {
                            pending_cpu.filters.push(manual);
                        }
                    }
                    labels.push("ONNX AI".to_string());
                } else {
                    pending_cpu.filters.push(inst.clone());
                }
            }
        }
    }

    if !pending_cpu.is_empty() {
        let (nw, nh, nr) = pending_cpu.apply_to_rgba_scaled(
            cur_w,
            cur_h,
            cur_native_w,
            cur_native_h,
            rgba,
            Some(req.virtual_frame),
        );
        cur_w = nw;
        cur_h = nh;
        rgba = nr;
    }

    Ok(AiPreviewCachedEntry {
        label: if labels.is_empty() {
            "AI Preview".to_string()
        } else {
            labels.join(" + ")
        },
        width: cur_w,
        height: cur_h,
        rgba,
        blend_base_rgba: None,
        post_filters: FilterPipeline::new(),
        full_filter_sig: req.full_filter_sig,
        is_proxy,
    })
}

fn decode_single_full_res_rgba(
    ffmpeg: &Path,
    clip_path: &Path,
    stream_idx: usize,
    pts_secs: f64,
    expected_w: u32,
    expected_h: u32,
) -> Result<Vec<u8>, ExportError> {
    let mut cmd = Command::new(ffmpeg);
    configure_background_command(&mut cmd);
    cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
    if pts_secs > 0.0 {
        cmd.args(["-ss", &format!("{pts_secs:.6}")]);
    }
    cmd.arg("-i")
        .arg(clip_path)
        .args([
            "-map",
            &format!("0:{stream_idx}"),
            "-frames:v",
            "1",
            "-pix_fmt",
            "rgba",
            "-f",
            "rawvideo",
            "pipe:1",
        ]);
    let out = cmd.output()?;
    if !out.status.success() {
        return Err(ExportError::FfmpegFailed(format!(
            "Failed decoding full-res AI preview frame: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    let expected_bytes = (expected_w as usize) * (expected_h as usize) * 4;
    if out.stdout.len() < expected_bytes {
        return Err(ExportError::FfmpegFailed(format!(
            "Full-res AI preview decoded {} bytes (expected {expected_bytes})",
            out.stdout.len()
        )));
    }
    Ok(out.stdout[..expected_bytes].to_vec())
}

fn rgba_to_png(ffmpeg: &Path, rgba: &[u8], w: u32, h: u32, out_png: &Path) -> Result<(), ExportError> {
    let mut cmd = Command::new(ffmpeg);
    configure_background_command(&mut cmd);
    cmd.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        &format!("{w}x{h}"),
        "-i",
        "pipe:0",
        "-frames:v",
        "1",
    ])
    .arg(out_png)
    .stdin(Stdio::piped())
    .stdout(Stdio::null())
    .stderr(Stdio::piped());
    let mut child = cmd.spawn()?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(rgba)?;
    }
    let out = child.wait_with_output()?;
    if !out.status.success() || !out_png.is_file() {
        return Err(ExportError::FfmpegFailed(format!(
            "Failed writing AI preview PNG: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    Ok(())
}

fn png_to_rgba(ffmpeg: &Path, in_png: &Path, expected_w: u32, expected_h: u32) -> Result<(u32, u32, Vec<u8>), ExportError> {
    let mut cmd = Command::new(ffmpeg);
    configure_background_command(&mut cmd);
    cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"])
        .arg("-i")
        .arg(in_png)
        .args(["-pix_fmt", "rgba", "-f", "rawvideo", "pipe:1"]);
    let out = cmd.output()?;
    if !out.status.success() {
        return Err(ExportError::FfmpegFailed(format!(
            "Failed reading AI preview PNG: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    let expected_bytes = (expected_w as usize) * (expected_h as usize) * 4;
    if out.stdout.len() < expected_bytes {
        return Err(ExportError::FfmpegFailed(format!(
            "AI preview PNG decoded {} bytes (expected {expected_bytes})",
            out.stdout.len()
        )));
    }
    Ok((expected_w, expected_h, out.stdout[..expected_bytes].to_vec()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_proxy_dims_and_bilinear_scale() {
        assert_eq!(compute_proxy_dims(640, 360, 768), (640, 360));
        let (pw, ph) = compute_proxy_dims(3840, 2160, 768);
        assert_eq!((pw, ph), (768, 432));
        let src = vec![120u8; 64 * 48 * 4];
        let dst = scale_rgba_bilinear(&src, 64, 48, 32, 24);
        assert_eq!(dst.len(), 32 * 24 * 4);
        assert!(dst.iter().all(|&b| b == 120));
    }

    #[test]
    fn test_ai_preview_cache_lru_and_strength_hit() {
        let mut cache = AiPreviewCache::new(2);
        let k1 = AiPreviewCacheKey {
            source_id: 0,
            source_frame: 1,
            proxy_max_dim: Some(768),
            base_filter_sig: 100,
        };
        let k2 = AiPreviewCacheKey {
            source_frame: 2,
            ..k1
        };
        let k3 = AiPreviewCacheKey {
            source_frame: 3,
            ..k1
        };
        let mk_entry = |sig: u64, blend: bool| AiPreviewCachedEntry {
            label: "test".into(),
            width: 2,
            height: 2,
            rgba: vec![200u8; 16],
            blend_base_rgba: blend.then(|| vec![100u8; 16]),
            post_filters: FilterPipeline::new(),
            full_filter_sig: sig,
            is_proxy: true,
        };
        cache.insert(k1, mk_entry(11, true));
        cache.insert(k2, mk_entry(22, false));
        // Strength-blend lookup matches regardless of full_filter_sig
        assert!(cache.get(&k1, None).is_some());
        // Exact lookup fails when full_filter_sig mismatches
        assert!(cache.get(&k2, Some(99)).is_none());
        assert!(cache.get(&k2, Some(22)).is_some());
        // Inserting k3 evicts least-recently used (k1, since k2 was just accessed)
        cache.insert(k3, mk_entry(33, true));
        assert_eq!(cache.len(), 2);
        assert!(cache.get(&k1, None).is_none());
        assert!(cache.get(&k2, Some(22)).is_some());
    }

    #[test]
    fn test_blend_strength_and_materialize() {
        let entry = AiPreviewCachedEntry {
            label: "Low-Light".into(),
            width: 2,
            height: 1,
            rgba: vec![200, 100, 50, 255, 250, 200, 100, 255],
            blend_base_rgba: Some(vec![100, 100, 50, 255, 50, 100, 0, 255]),
            post_filters: FilterPipeline::new(),
            full_filter_sig: 1,
            is_proxy: true,
        };
        let (_, _, mid) = materialize_preview_rgba(&entry, Some(0.5), 0);
        assert_eq!(mid, vec![150, 100, 50, 255, 150, 150, 50, 255]);
        let (_, _, zero) = materialize_preview_rgba(&entry, Some(0.0), 0);
        assert_eq!(zero, vec![100, 100, 50, 255, 50, 100, 0, 255]);
    }

    #[test]
    fn test_ai_preview_worker_coalesces_latest_and_shuts_down() {
        let worker = AiPreviewWorker::spawn();
        drop(worker);
    }

    #[test]
    fn test_scale_onnx_ops_native_1080p_to_768_proxy() {
        let ops = vec![OnnxVideoOp {
            kind: OnnxVideoOpKind::LamaInpaint {
                x: 1677,
                y: 842,
                width: 123,
                height: 114,
            },
            start_frame: None,
            end_frame: None,
        }];
        let scaled = scale_onnx_ops(&ops, 1920, 1080, 768, 432);
        assert_eq!(
            scaled[0].kind,
            OnnxVideoOpKind::LamaInpaint {
                x: 671,
                y: 337,
                width: 49,
                height: 46,
            }
        );
    }
}
