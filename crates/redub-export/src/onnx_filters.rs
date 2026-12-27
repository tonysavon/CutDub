//! Unified in-process ONNX Runtime video filter engine powering:
//! - #1 LaMa AI Inpainting (`lama_fp32.onnx`)
//! - #4a Zero-DCE++ AI Low-Light Recovery (`zero-dce-pp.onnx`)
//! - #4b DDColor AI B&W Colorization (`ddcolor-tiny-fp16.onnx`)
//! - #5 NAFNet AI Deblur (`deblurring_nafnet_2025may.onnx`)
//!
//! Automatically attempts hardware acceleration (CoreML on macOS, DirectML on Windows)
//! and falls back gracefully to CPU execution if an operator or provider is unavailable.

use std::path::Path;
use std::sync::OnceLock;

use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use redub_filters::{OnnxVideoOp, OnnxVideoOpKind};
use redub_platform::FfmpegBinaries;
use tracing::{info, warn};

use crate::ExportError;

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

fn ort_environment() -> Result<&'static Environment, ExportError> {
    let res = ORT_ENV.get_or_init(|| {
        ort::init()
            .with_name("CutDub")
            .build()
            .map_err(|e| format!("Failed initializing ONNX Runtime environment: {e}"))
    });
    res.as_ref().map_err(|e| ExportError::FfmpegFailed(e.clone()))
}

const LAMA_SIZE: usize = 512;
const DDCOLOR_SIZE: usize = 512;
const NAFNET_TILE: usize = 512;
const NAFNET_OVERLAP: usize = 32;
const ZERO_DCE_TILE: usize = 1024;
const ZERO_DCE_OVERLAP: usize = 32;

struct LoadedModel {
    session: Session,
    provider: &'static str,
}

fn load_onnx_session(model_path: &Path, prefer_hw_ep: bool) -> Result<LoadedModel, ExportError> {
    let env = ort_environment()?;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8))
        .unwrap_or(4);

    if prefer_hw_ep {
        #[cfg(target_os = "macos")]
        {
            let attempt = Session::builder(env)
                .map_err(|e| e.to_string())
                .and_then(|b| {
                    b.with_execution_providers([ort::ep::CoreML::default().build()])
                        .map_err(|e| e.to_string())
                })
                .and_then(|b| b.with_intra_threads(threads).map_err(|e| e.to_string()))
                .and_then(|mut b| b.commit_from_file(model_path).map_err(|e| e.to_string()));
            if let Ok(session) = attempt {
                info!(model = %model_path.display(), provider = "CoreML", "Loaded ONNX model");
                return Ok(LoadedModel {
                    session,
                    provider: "CoreML",
                });
            }
            warn!(
                model = %model_path.display(),
                "CoreML EP unavailable for this ONNX model; falling back to CPU"
            );
        }

        #[cfg(target_os = "windows")]
        {
            let attempt = Session::builder(env)
                .map_err(|e| e.to_string())
                .and_then(|b| {
                    b.with_execution_providers([ort::ep::DirectML::default().build()])
                        .map_err(|e| e.to_string())
                })
                .and_then(|b| b.with_intra_threads(threads).map_err(|e| e.to_string()))
                .and_then(|mut b| b.commit_from_file(model_path).map_err(|e| e.to_string()));
            if let Ok(session) = attempt {
                info!(model = %model_path.display(), provider = "DirectML", "Loaded ONNX model");
                return Ok(LoadedModel {
                    session,
                    provider: "DirectML",
                });
            }
            warn!(
                model = %model_path.display(),
                "DirectML EP unavailable for this ONNX model; falling back to CPU"
            );
        }
    }

    let session = Session::builder(env)
        .map_err(|e| ExportError::FfmpegFailed(format!("ONNX session builder failed: {e}")))?
        .with_intra_threads(threads)
        .map_err(|e| ExportError::FfmpegFailed(format!("ONNX thread config failed: {e}")))?
        .commit_from_file(model_path)
        .map_err(|e| {
            ExportError::FfmpegFailed(format!(
                "Failed loading ONNX model '{}': {e}",
                model_path.display()
            ))
        })?;
    info!(model = %model_path.display(), provider = "CPU", "Loaded ONNX model");
    Ok(LoadedModel {
        session,
        provider: "CPU",
    })
}

/// Lazily loads and caches ONNX Runtime sessions across all frames of an export or preview.
pub struct OnnxFilterRunner {
    lama: Option<LoadedModel>,
    zero_dce: Option<LoadedModel>,
    ddcolor: Option<LoadedModel>,
    nafnet: Option<LoadedModel>,
}

impl Default for OnnxFilterRunner {
    fn default() -> Self {
        Self::new()
    }
}

impl OnnxFilterRunner {
    pub fn new() -> Self {
        Self {
            lama: None,
            zero_dce: None,
            ddcolor: None,
            nafnet: None,
        }
    }

    /// Ensures every model required by `ops` is present on disk and verifies loading succeeds.
    pub fn ensure_models_loaded(
        &mut self,
        binaries: &FfmpegBinaries,
        ops: &[OnnxVideoOp],
    ) -> Result<String, ExportError> {
        let mut providers = Vec::new();
        for op in ops {
            match op.kind {
                OnnxVideoOpKind::LamaInpaint { .. } => {
                    let path = binaries.lama_model_path.as_deref().ok_or_else(|| {
                        ExportError::FfmpegFailed(
                            "LaMa AI Inpainting model not installed. Download it from the DeLogo filter card or Tools -> FFmpeg Toolchain.".into(),
                        )
                    })?;
                    if self.lama.is_none() {
                        // LaMa's 17,480-node graph decomposes 2D FFTs (Fast Fourier Convolutions).
                        // On macOS, CoreML EP partitions this into 22+ subgraphs, leaks contexts,
                        // and overflows FFT intermediates in FP16 (collapsing the mask to a dark
                        // constant bias box ~RGB(32,27,26)). Run exact FP32 on CPU EP on macOS.
                        let prefer_hw = !cfg!(target_os = "macos");
                        self.lama = Some(load_onnx_session(path, prefer_hw)?);
                    }
                    push_unique(&mut providers, self.lama.as_ref().unwrap().provider);
                }
                OnnxVideoOpKind::ZeroDceLowLight { .. } => {
                    let path = binaries.zero_dce_model_path.as_deref().ok_or_else(|| {
                        ExportError::FfmpegFailed(
                            "Zero-DCE++ AI Low-Light model not installed. Download it from the Colour filter card or Tools -> FFmpeg Toolchain.".into(),
                        )
                    })?;
                    if self.zero_dce.is_none() {
                        self.zero_dce = Some(load_onnx_session(path, true)?);
                    }
                    push_unique(&mut providers, self.zero_dce.as_ref().unwrap().provider);
                }
                OnnxVideoOpKind::DdColorColorize { .. } => {
                    let path = binaries.ddcolor_model_path.as_deref().ok_or_else(|| {
                        ExportError::FfmpegFailed(
                            "DDColor AI Colorization model not installed. Download it from the Colour filter card or Tools -> FFmpeg Toolchain.".into(),
                        )
                    })?;
                    if self.ddcolor.is_none() {
                        self.ddcolor = Some(load_onnx_session(path, true)?);
                    }
                    push_unique(&mut providers, self.ddcolor.as_ref().unwrap().provider);
                }
                OnnxVideoOpKind::NafnetDeblur { .. } => {
                    let path = binaries.nafnet_model_path.as_deref().ok_or_else(|| {
                        ExportError::FfmpegFailed(
                            "NAFNet AI Deblur model not installed. Download it from the Sharpen filter card or Tools -> FFmpeg Toolchain.".into(),
                        )
                    })?;
                    if self.nafnet.is_none() {
                        self.nafnet = Some(load_onnx_session(path, true)?);
                    }
                    push_unique(&mut providers, self.nafnet.as_ref().unwrap().provider);
                }
            }
        }
        Ok(if providers.is_empty() {
            "CPU".to_string()
        } else {
            providers.join("/")
        })
    }

    /// Runs all ONNX ops active at `virtual_frame` in pipeline order over `rgba` (`w × h`).
    pub fn apply_frame(
        &mut self,
        rgba: &mut [u8],
        w: u32,
        h: u32,
        ops: &[OnnxVideoOp],
        virtual_frame: u64,
    ) -> Result<(), ExportError> {
        for op in ops {
            if !op.is_active_at(virtual_frame) {
                continue;
            }
            match op.kind {
                OnnxVideoOpKind::LamaInpaint {
                    x,
                    y,
                    width,
                    height,
                } => {
                    let loaded = self.lama.as_mut().ok_or_else(|| {
                        ExportError::FfmpegFailed("LaMa session not initialized".into())
                    })?;
                    run_lama_inpaint(&mut loaded.session, rgba, w, h, x, y, width, height)?;
                }
                OnnxVideoOpKind::ZeroDceLowLight { strength } => {
                    let loaded = self.zero_dce.as_mut().ok_or_else(|| {
                        ExportError::FfmpegFailed("Zero-DCE++ session not initialized".into())
                    })?;
                    run_zero_dce_low_light(&mut loaded.session, rgba, w, h, strength)?;
                }
                OnnxVideoOpKind::DdColorColorize { strength } => {
                    let loaded = self.ddcolor.as_mut().ok_or_else(|| {
                        ExportError::FfmpegFailed("DDColor session not initialized".into())
                    })?;
                    run_ddcolor_colorize(&mut loaded.session, rgba, w, h, strength)?;
                }
                OnnxVideoOpKind::NafnetDeblur { strength } => {
                    let loaded = self.nafnet.as_mut().ok_or_else(|| {
                        ExportError::FfmpegFailed("NAFNet session not initialized".into())
                    })?;
                    run_nafnet_deblur(&mut loaded.session, rgba, w, h, strength)?;
                }
            }
        }
        Ok(())
    }
}

fn push_unique(list: &mut Vec<&'static str>, item: &'static str) {
    if !list.contains(&item) {
        list.push(item);
    }
}

// --- Smart crop & feather geometry for LaMa Inpainting ---

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CropRect {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

fn compute_lama_context_crop(
    frame_w: usize,
    frame_h: usize,
    bx: usize,
    by: usize,
    bw: usize,
    bh: usize,
) -> (CropRect, CropRect) {
    // Expand the mask rectangle slightly by 2 px on each side for clean logo edge removal.
    let mx0 = bx.saturating_sub(2);
    let my0 = by.saturating_sub(2);
    let mx1 = (bx + bw + 2).min(frame_w);
    let my1 = (by + bh + 2).min(frame_h);
    let mask = CropRect {
        x: mx0,
        y: my0,
        w: mx1.saturating_sub(mx0).max(1),
        h: my1.saturating_sub(my0).max(1),
    };

    // Context square ~3x the logo's larger dimension, clamped to frame dimensions.
    let desired = (mask.w.max(mask.h) * 3).max(256);
    let cw = desired.min(frame_w).max(mask.w);
    let ch = desired.min(frame_h).max(mask.h);
    let center_x = mask.x + mask.w / 2;
    let center_y = mask.y + mask.h / 2;
    let cx = center_x.saturating_sub(cw / 2).min(frame_w.saturating_sub(cw));
    let cy = center_y.saturating_sub(ch / 2).min(frame_h.saturating_sub(ch));
    (
        CropRect {
            x: cx,
            y: cy,
            w: cw,
            h: ch,
        },
        mask,
    )
}

/// Blends an inpainted RGB patch (size `crop.w × crop.h`, packed RGB float `[0, 255]`)
/// back into `rgba` ONLY inside `mask` plus a soft `feather_px` border.
fn paste_feathered_patch(
    rgba: &mut [u8],
    frame_w: usize,
    crop: CropRect,
    mask: CropRect,
    patch_rgb_0_255: &[f32],
    feather_px: usize,
) {
    let f = feather_px as f32;
    let x_start = mask.x.saturating_sub(feather_px).max(crop.x);
    let y_start = mask.y.saturating_sub(feather_px).max(crop.y);
    let x_end = (mask.x + mask.w + feather_px).min(crop.x + crop.w);
    let y_end = (mask.y + mask.h + feather_px).min(crop.y + crop.h);

    for fy in y_start..y_end {
        let dy = if fy < mask.y {
            (mask.y - fy) as f32
        } else if fy >= mask.y + mask.h {
            (fy - (mask.y + mask.h - 1)) as f32
        } else {
            0.0
        };
        let py = fy - crop.y;
        for fx in x_start..x_end {
            let dx = if fx < mask.x {
                (mask.x - fx) as f32
            } else if fx >= mask.x + mask.w {
                (fx - (mask.x + mask.w - 1)) as f32
            } else {
                0.0
            };
            let dist = (dx * dx + dy * dy).sqrt();
            let alpha = if dist <= 0.0 {
                1.0
            } else if f <= 0.0 || dist >= f {
                0.0
            } else {
                1.0 - (dist / f)
            };
            if alpha <= 0.0 {
                continue;
            }
            let px = fx - crop.x;
            let src_i = (py * crop.w + px) * 3;
            let dst_i = (fy * frame_w + fx) * 4;
            for c in 0..3 {
                let orig = rgba[dst_i + c] as f32;
                let pred = patch_rgb_0_255[src_i + c].clamp(0.0, 255.0);
                rgba[dst_i + c] = (orig * (1.0 - alpha) + pred * alpha)
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_lama_inpaint(
    session: &mut Session,
    rgba: &mut [u8],
    frame_w: u32,
    frame_h: u32,
    bx: u32,
    by: u32,
    bw: u32,
    bh: u32,
) -> Result<(), ExportError> {
    let fw = frame_w as usize;
    let fh = frame_h as usize;
    if fw < 4 || fh < 4 || bw == 0 || bh == 0 {
        return Ok(());
    }
    let bx = (bx as usize).min(fw.saturating_sub(1));
    let by = (by as usize).min(fh.saturating_sub(1));
    let bw = (bw as usize).min(fw.saturating_sub(bx)).max(1);
    let bh = (bh as usize).min(fh.saturating_sub(by)).max(1);

    let (crop, mask) = compute_lama_context_crop(fw, fh, bx, by, bw, bh);
    let plane = LAMA_SIZE * LAMA_SIZE;
    let mut img_nchw = vec![0.0f32; 3 * plane];
    let mut mask_nchw = vec![0.0f32; plane];

    // Bilinear resize crop RGBA -> [1, 3, 512, 512] float32 in [0, 1]
    for oy in 0..LAMA_SIZE {
        let sy = ((oy as f32 + 0.5) * crop.h as f32 / LAMA_SIZE as f32 - 0.5)
            .clamp(0.0, (crop.h - 1) as f32);
        let fy_abs = crop.y as f32 + sy;
        for ox in 0..LAMA_SIZE {
            let sx = ((ox as f32 + 0.5) * crop.w as f32 / LAMA_SIZE as f32 - 0.5)
                .clamp(0.0, (crop.w - 1) as f32);
            let fx_abs = crop.x as f32 + sx;
            let [r, g, b] = sample_rgba_bilinear_01(rgba, fw, fh, fx_abs, fy_abs);
            let p = oy * LAMA_SIZE + ox;
            img_nchw[p] = r;
            img_nchw[plane + p] = g;
            img_nchw[2 * plane + p] = b;

            let mx_min = (mask.x.saturating_sub(crop.x)) as f32;
            let mx_max = (mask.x + mask.w - crop.x) as f32;
            let my_min = (mask.y.saturating_sub(crop.y)) as f32;
            let my_max = (mask.y + mask.h - crop.y) as f32;
            if sx >= mx_min - 0.5 && sx <= mx_max - 0.5 && sy >= my_min - 0.5 && sy <= my_max - 0.5
            {
                mask_nchw[p] = 1.0;
            }
        }
    }

    let img_name = session
        .inputs()
        .first()
        .map(|i| i.name().to_string())
        .unwrap_or_else(|| "image".to_string());
    let mask_name = session
        .inputs()
        .get(1)
        .map(|i| i.name().to_string())
        .unwrap_or_else(|| "mask".to_string());

    let img_tensor = Tensor::from_array(([1usize, 3, LAMA_SIZE, LAMA_SIZE], img_nchw))
        .map_err(|e| ExportError::FfmpegFailed(format!("LaMa image tensor error: {e}")))?;
    let mask_tensor = Tensor::from_array(([1usize, 1, LAMA_SIZE, LAMA_SIZE], mask_nchw))
        .map_err(|e| ExportError::FfmpegFailed(format!("LaMa mask tensor error: {e}")))?;

    let inputs = ort::inputs![
        img_name.as_str() => img_tensor,
        mask_name.as_str() => mask_tensor,
    ];
    let outputs = session
        .run(inputs)
        .map_err(|e| ExportError::FfmpegFailed(format!("LaMa inference failed: {e}")))?;

    let (_, out_slice) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| ExportError::FfmpegFailed(format!("LaMa output extract failed: {e}")))?;
    if out_slice.len() < 3 * plane {
        return Err(ExportError::FfmpegFailed(format!(
            "LaMa returned unexpected tensor size {} (expected >= {})",
            out_slice.len(),
            3 * plane
        )));
    }

    // Carve/LaMa-ONNX returns [0, 255]; handle [0, 1] defensively if another export is used.
    let mut max_val = 0.0f32;
    for &v in &out_slice[..3 * plane] {
        if v.is_finite() && v > max_val {
            max_val = v;
        }
    }
    let scale = if max_val <= 1.5 { 255.0 } else { 1.0 };

    // Resize 512×512 inpainted output back to crop size
    let mut patch_rgb = vec![0.0f32; crop.w * crop.h * 3];
    for py in 0..crop.h {
        let oy = ((py as f32 + 0.5) * LAMA_SIZE as f32 / crop.h as f32 - 0.5)
            .clamp(0.0, (LAMA_SIZE - 1) as f32);
        for px in 0..crop.w {
            let ox = ((px as f32 + 0.5) * LAMA_SIZE as f32 / crop.w as f32 - 0.5)
                .clamp(0.0, (LAMA_SIZE - 1) as f32);
            let dst = (py * crop.w + px) * 3;
            for c in 0..3 {
                let val = sample_nchw_bilinear(out_slice, c, LAMA_SIZE, LAMA_SIZE, ox, oy);
                if val.is_finite() {
                    patch_rgb[dst + c] = (val * scale).clamp(0.0, 255.0);
                } else {
                    let fx = (crop.x + px).min(fw - 1);
                    let fy = (crop.y + py).min(fh - 1);
                    patch_rgb[dst + c] = rgba[(fy * fw + fx) * 4 + c] as f32;
                }
            }
        }
    }

    paste_feathered_patch(rgba, fw, crop, mask, &patch_rgb, 4);
    Ok(())
}

// --- #4a Zero-DCE++ Low-Light Recovery ---

fn run_zero_dce_low_light(
    session: &mut Session,
    rgba: &mut [u8],
    frame_w: u32,
    frame_h: u32,
    strength: f32,
) -> Result<(), ExportError> {
    let strength = strength.clamp(0.0, 1.0);
    if strength <= 1e-4 {
        return Ok(());
    }
    let fw = frame_w as usize;
    let fh = frame_h as usize;
    if fw == 0 || fh == 0 {
        return Ok(());
    }

    let in_name = session
        .inputs()
        .first()
        .map(|i| i.name().to_string())
        .unwrap_or_else(|| "input".to_string());

    let mut enhanced = vec![0.0f32; fw * fh * 3];
    if fw * fh <= 1920 * 1080 {
        let pad_w = fw.div_ceil(16) * 16;
        let pad_h = fh.div_ceil(16) * 16;
        let out_tile = run_rgb_nchw_model_padded(
            session,
            &in_name,
            rgba,
            fw,
            fh,
            0,
            0,
            fw,
            fh,
            pad_w,
            pad_h,
            "Zero-DCE++",
        )?;
        enhanced.copy_from_slice(&out_tile);
    } else {
        enhanced = process_tiled_rgb(
            rgba,
            fw,
            fh,
            ZERO_DCE_TILE,
            ZERO_DCE_OVERLAP,
            |tx, ty, tw, th| {
                let pad_w = tw.div_ceil(16) * 16;
                let pad_h = th.div_ceil(16) * 16;
                run_rgb_nchw_model_padded(
                    session,
                    &in_name,
                    rgba,
                    fw,
                    fh,
                    tx,
                    ty,
                    tw,
                    th,
                    pad_w,
                    pad_h,
                    "Zero-DCE++",
                )
            },
        )?;
    }

    blend_rgb_into_rgba(rgba, &enhanced, strength);
    Ok(())
}

// --- #5 NAFNet Deblur ---

fn run_nafnet_deblur(
    session: &mut Session,
    rgba: &mut [u8],
    frame_w: u32,
    frame_h: u32,
    strength: f32,
) -> Result<(), ExportError> {
    let strength = strength.clamp(0.0, 1.0);
    if strength <= 1e-4 {
        return Ok(());
    }
    let fw = frame_w as usize;
    let fh = frame_h as usize;
    if fw == 0 || fh == 0 {
        return Ok(());
    }

    let in_name = session
        .inputs()
        .first()
        .map(|i| i.name().to_string())
        .unwrap_or_else(|| "input".to_string());

    let deblurred = process_tiled_rgb(
        rgba,
        fw,
        fh,
        NAFNET_TILE,
        NAFNET_OVERLAP,
        |tx, ty, tw, th| {
            let pad_w = tw.div_ceil(32) * 32;
            let pad_h = th.div_ceil(32) * 32;
            run_rgb_nchw_model_padded(
                session,
                &in_name,
                rgba,
                fw,
                fh,
                tx,
                ty,
                tw,
                th,
                pad_w,
                pad_h,
                "NAFNet",
            )
        },
    )?;

    blend_rgb_into_rgba(rgba, &deblurred, strength);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_rgb_nchw_model_padded(
    session: &mut Session,
    in_name: &str,
    rgba: &[u8],
    fw: usize,
    fh: usize,
    tx: usize,
    ty: usize,
    tw: usize,
    th: usize,
    pad_w: usize,
    pad_h: usize,
    label: &str,
) -> Result<Vec<f32>, ExportError> {
    let plane = pad_w * pad_h;
    let mut nchw = vec![0.0f32; 3 * plane];
    for py in 0..pad_h {
        let sy = reflect_index(ty + py, fh);
        for px in 0..pad_w {
            let sx = reflect_index(tx + px, fw);
            let off = (sy * fw + sx) * 4;
            let p = py * pad_w + px;
            nchw[p] = rgba[off] as f32 / 255.0;
            nchw[plane + p] = rgba[off + 1] as f32 / 255.0;
            nchw[2 * plane + p] = rgba[off + 2] as f32 / 255.0;
        }
    }

    let tensor = Tensor::from_array(([1usize, 3, pad_h, pad_w], nchw))
        .map_err(|e| ExportError::FfmpegFailed(format!("{label} tensor error: {e}")))?;
    let inputs = ort::inputs![in_name => tensor];
    let outputs = session
        .run(inputs)
        .map_err(|e| ExportError::FfmpegFailed(format!("{label} inference failed: {e}")))?;
    let (_, out_slice) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| ExportError::FfmpegFailed(format!("{label} output extract failed: {e}")))?;
    if out_slice.len() < 3 * plane {
        return Err(ExportError::FfmpegFailed(format!(
            "{label} returned {} floats (expected >= {})",
            out_slice.len(),
            3 * plane
        )));
    }

    let mut max_val = 0.0f32;
    for &v in &out_slice[..3 * plane] {
        if v.is_finite() && v > max_val {
            max_val = v;
        }
    }
    let scale = if max_val > 1.5 { 1.0 } else { 255.0 };

    let mut out_rgb = vec![0.0f32; tw * th * 3];
    for y in 0..th {
        for x in 0..tw {
            let src_p = y * pad_w + x;
            let dst = (y * tw + x) * 3;
            out_rgb[dst] = (out_slice[src_p] * scale).clamp(0.0, 255.0);
            out_rgb[dst + 1] = (out_slice[plane + src_p] * scale).clamp(0.0, 255.0);
            out_rgb[dst + 2] = (out_slice[2 * plane + src_p] * scale).clamp(0.0, 255.0);
        }
    }
    Ok(out_rgb)
}

/// Processes an arbitrary `fw × fh` image in overlapping tiles with smooth linear feather blending.
fn process_tiled_rgb<F>(
    _rgba: &[u8],
    fw: usize,
    fh: usize,
    tile_size: usize,
    overlap: usize,
    mut run_tile: F,
) -> Result<Vec<f32>, ExportError>
where
    F: FnMut(usize, usize, usize, usize) -> Result<Vec<f32>, ExportError>,
{
    let step = tile_size.saturating_sub(overlap).max(1);
    let mut accum = vec![0.0f32; fw * fh * 3];
    let mut weights = vec![0.0f32; fw * fh];

    let mut y_positions = Vec::new();
    let mut y = 0usize;
    loop {
        if y + tile_size >= fh {
            y_positions.push(fh.saturating_sub(tile_size));
            break;
        }
        y_positions.push(y);
        y += step;
    }
    y_positions.dedup();

    let mut x_positions = Vec::new();
    let mut x = 0usize;
    loop {
        if x + tile_size >= fw {
            x_positions.push(fw.saturating_sub(tile_size));
            break;
        }
        x_positions.push(x);
        x += step;
    }
    x_positions.dedup();

    let ov = overlap as f32;
    for (yi, &ty) in y_positions.iter().enumerate() {
        let th = tile_size.min(fh - ty);
        let top_feather = yi > 0;
        let bot_feather = yi + 1 < y_positions.len();
        for (xi, &tx) in x_positions.iter().enumerate() {
            let tw = tile_size.min(fw - tx);
            let left_feather = xi > 0;
            let right_feather = xi + 1 < x_positions.len();

            let tile_rgb = run_tile(tx, ty, tw, th)?;
            for py in 0..th {
                let mut wy = 1.0f32;
                if top_feather && (py as f32) < ov {
                    wy = wy.min((py as f32 + 0.5) / ov);
                }
                if bot_feather && ((th - 1 - py) as f32) < ov {
                    wy = wy.min(((th - 1 - py) as f32 + 0.5) / ov);
                }
                for px in 0..tw {
                    let mut wx = 1.0f32;
                    if left_feather && (px as f32) < ov {
                        wx = wx.min((px as f32 + 0.5) / ov);
                    }
                    if right_feather && ((tw - 1 - px) as f32) < ov {
                        wx = wx.min(((tw - 1 - px) as f32 + 0.5) / ov);
                    }
                    let w = (wx * wy).max(1e-4);
                    let src = (py * tw + px) * 3;
                    let dst_p = (ty + py) * fw + (tx + px);
                    let dst = dst_p * 3;
                    accum[dst] += tile_rgb[src] * w;
                    accum[dst + 1] += tile_rgb[src + 1] * w;
                    accum[dst + 2] += tile_rgb[src + 2] * w;
                    weights[dst_p] += w;
                }
            }
        }
    }

    for p in 0..(fw * fh) {
        let inv = 1.0 / weights[p].max(1e-6);
        accum[p * 3] *= inv;
        accum[p * 3 + 1] *= inv;
        accum[p * 3 + 2] *= inv;
    }
    Ok(accum)
}

// --- #4b DDColor B&W Colorization (CIE-Lab full-res L + 512×512 predicted ab) ---

fn run_ddcolor_colorize(
    session: &mut Session,
    rgba: &mut [u8],
    frame_w: u32,
    frame_h: u32,
    strength: f32,
) -> Result<(), ExportError> {
    let strength = strength.clamp(0.0, 1.0);
    if strength <= 1e-4 {
        return Ok(());
    }
    let fw = frame_w as usize;
    let fh = frame_h as usize;
    if fw == 0 || fh == 0 {
        return Ok(());
    }

    // 1. Extract full-res CIE-Lab L channel and grayscale sRGB (L, 0, 0)
    let mut full_l = vec![0.0f32; fw * fh];
    let mut gray_srgb = vec![0.0f32; fw * fh];
    for p in 0..(fw * fh) {
        let off = p * 4;
        let (l, _, _) = srgb_u8_to_lab(rgba[off], rgba[off + 1], rgba[off + 2]);
        full_l[p] = l;
        let (gr, _, _) = lab_to_srgb_f32_01(l, 0.0, 0.0);
        gray_srgb[p] = gr;
    }

    // 2. Bilinear-resize grayscale RGB to 512×512 [1, 3, 512, 512] float32 in [0, 1]
    let plane = DDCOLOR_SIZE * DDCOLOR_SIZE;
    let mut nchw = vec![0.0f32; 3 * plane];
    for oy in 0..DDCOLOR_SIZE {
        let sy = ((oy as f32 + 0.5) * fh as f32 / DDCOLOR_SIZE as f32 - 0.5)
            .clamp(0.0, (fh - 1) as f32);
        for ox in 0..DDCOLOR_SIZE {
            let sx = ((ox as f32 + 0.5) * fw as f32 / DDCOLOR_SIZE as f32 - 0.5)
                .clamp(0.0, (fw - 1) as f32);
            let g = sample_plane_bilinear(&gray_srgb, fw, fh, sx, sy);
            let p = oy * DDCOLOR_SIZE + ox;
            nchw[p] = g;
            nchw[plane + p] = g;
            nchw[2 * plane + p] = g;
        }
    }

    let in_name = session
        .inputs()
        .first()
        .map(|i| i.name().to_string())
        .unwrap_or_else(|| "input".to_string());
    let tensor = Tensor::from_array(([1usize, 3, DDCOLOR_SIZE, DDCOLOR_SIZE], nchw))
        .map_err(|e| ExportError::FfmpegFailed(format!("DDColor tensor error: {e}")))?;
    let inputs = ort::inputs![in_name => tensor];
    let outputs = session
        .run(inputs)
        .map_err(|e| ExportError::FfmpegFailed(format!("DDColor inference failed: {e}")))?;
    let (_, ab_slice) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| ExportError::FfmpegFailed(format!("DDColor output extract failed: {e}")))?;
    if ab_slice.len() < 2 * plane {
        return Err(ExportError::FfmpegFailed(format!(
            "DDColor returned {} floats (expected >= {})",
            ab_slice.len(),
            2 * plane
        )));
    }

    // 3. Upscale predicted (a, b) back to full resolution and combine with crisp original L
    for fy in 0..fh {
        let oy = ((fy as f32 + 0.5) * DDCOLOR_SIZE as f32 / fh as f32 - 0.5)
            .clamp(0.0, (DDCOLOR_SIZE - 1) as f32);
        for fx in 0..fw {
            let ox = ((fx as f32 + 0.5) * DDCOLOR_SIZE as f32 / fw as f32 - 0.5)
                .clamp(0.0, (DDCOLOR_SIZE - 1) as f32);
            let p = fy * fw + fx;
            let a = sample_nchw_bilinear(ab_slice, 0, DDCOLOR_SIZE, DDCOLOR_SIZE, ox, oy);
            let b = sample_nchw_bilinear(ab_slice, 1, DDCOLOR_SIZE, DDCOLOR_SIZE, ox, oy);
            let (rr, gg, bb) = lab_to_srgb_f32_01(full_l[p], a, b);
            let off = p * 4;
            let orig_r = rgba[off] as f32;
            let orig_g = rgba[off + 1] as f32;
            let orig_b = rgba[off + 2] as f32;
            rgba[off] = (orig_r * (1.0 - strength) + rr * 255.0 * strength)
                .round()
                .clamp(0.0, 255.0) as u8;
            rgba[off + 1] = (orig_g * (1.0 - strength) + gg * 255.0 * strength)
                .round()
                .clamp(0.0, 255.0) as u8;
            rgba[off + 2] = (orig_b * (1.0 - strength) + bb * 255.0 * strength)
                .round()
                .clamp(0.0, 255.0) as u8;
        }
    }
    Ok(())
}

// --- Color space math (exact sRGB D65 <-> CIE-Lab) ---

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

fn lab_f(t: f32) -> f32 {
    const DELTA: f32 = 6.0 / 29.0;
    const DELTA3: f32 = DELTA * DELTA * DELTA;
    if t > DELTA3 {
        t.cbrt()
    } else {
        t / (3.0 * DELTA * DELTA) + 4.0 / 29.0
    }
}

fn lab_f_inv(t: f32) -> f32 {
    const DELTA: f32 = 6.0 / 29.0;
    if t > DELTA {
        t * t * t
    } else {
        3.0 * DELTA * DELTA * (t - 4.0 / 29.0)
    }
}

/// Converts sRGB `u8` triple to CIE-Lab `(L in 0..=100, a in -128..=127, b in -128..=127)` (D65).
fn srgb_u8_to_lab(r: u8, g: u8, b: u8) -> (f32, f32, f32) {
    let rl = srgb_to_linear(r as f32 / 255.0);
    let gl = srgb_to_linear(g as f32 / 255.0);
    let bl = srgb_to_linear(b as f32 / 255.0);

    let x = (0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl) / 0.95047;
    let y = 0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl;
    let z = (0.0193339 * rl + 0.119_192 * gl + 0.9503041 * bl) / 1.08883;

    let fx = lab_f(x);
    let fy = lab_f(y);
    let fz = lab_f(z);
    let l = 116.0 * fy - 16.0;
    let a = 500.0 * (fx - fy);
    let b_out = 200.0 * (fy - fz);
    (l, a, b_out)
}

/// Converts CIE-Lab (D65) to sRGB floats in `[0.0, 1.0]`.
fn lab_to_srgb_f32_01(l: f32, a: f32, b: f32) -> (f32, f32, f32) {
    let fy = (l + 16.0) / 116.0;
    let fx = fy + a / 500.0;
    let fz = fy - b / 200.0;

    let x = 0.95047 * lab_f_inv(fx);
    let y = lab_f_inv(fy);
    let z = 1.08883 * lab_f_inv(fz);

    let rl = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z;
    let gl = -0.969_266 * x + 1.8760108 * y + 0.0415560 * z;
    let bl = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z;

    (linear_to_srgb(rl), linear_to_srgb(gl), linear_to_srgb(bl))
}

// --- Sampling & blending helpers ---

fn blend_rgb_into_rgba(rgba: &mut [u8], rgb_0_255: &[f32], strength: f32) {
    let inv = 1.0 - strength;
    let pixels = rgba.len() / 4;
    for p in 0..pixels {
        let d = p * 4;
        let s = p * 3;
        rgba[d] = (rgba[d] as f32 * inv + rgb_0_255[s] * strength)
            .round()
            .clamp(0.0, 255.0) as u8;
        rgba[d + 1] = (rgba[d + 1] as f32 * inv + rgb_0_255[s + 1] * strength)
            .round()
            .clamp(0.0, 255.0) as u8;
        rgba[d + 2] = (rgba[d + 2] as f32 * inv + rgb_0_255[s + 2] * strength)
            .round()
            .clamp(0.0, 255.0) as u8;
    }
}

fn reflect_index(idx: usize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    if idx < len {
        return idx;
    }
    let period = 2 * len - 2;
    let m = idx % period;
    if m < len {
        m
    } else {
        period - m
    }
}

fn sample_rgba_bilinear_01(rgba: &[u8], w: usize, h: usize, x: f32, y: f32) -> [f32; 3] {
    let x0 = x.floor().clamp(0.0, (w - 1) as f32) as usize;
    let y0 = y.floor().clamp(0.0, (h - 1) as f32) as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = (x - x0 as f32).clamp(0.0, 1.0);
    let fy = (y - y0 as f32).clamp(0.0, 1.0);

    let i00 = (y0 * w + x0) * 4;
    let i10 = (y0 * w + x1) * 4;
    let i01 = (y1 * w + x0) * 4;
    let i11 = (y1 * w + x1) * 4;

    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let top = rgba[i00 + c] as f32 * (1.0 - fx) + rgba[i10 + c] as f32 * fx;
        let bot = rgba[i01 + c] as f32 * (1.0 - fx) + rgba[i11 + c] as f32 * fx;
        out[c] = (top * (1.0 - fy) + bot * fy) / 255.0;
    }
    out
}

fn sample_plane_bilinear(plane: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
    let x0 = x.floor().clamp(0.0, (w - 1) as f32) as usize;
    let y0 = y.floor().clamp(0.0, (h - 1) as f32) as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = (x - x0 as f32).clamp(0.0, 1.0);
    let fy = (y - y0 as f32).clamp(0.0, 1.0);

    let top = plane[y0 * w + x0] * (1.0 - fx) + plane[y0 * w + x1] * fx;
    let bot = plane[y1 * w + x0] * (1.0 - fx) + plane[y1 * w + x1] * fx;
    top * (1.0 - fy) + bot * fy
}

fn sample_nchw_bilinear(nchw: &[f32], ch: usize, w: usize, h: usize, x: f32, y: f32) -> f32 {
    let base = ch * w * h;
    let x0 = x.floor().clamp(0.0, (w - 1) as f32) as usize;
    let y0 = y.floor().clamp(0.0, (h - 1) as f32) as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = (x - x0 as f32).clamp(0.0, 1.0);
    let fy = (y - y0 as f32).clamp(0.0, 1.0);

    let top = nchw[base + y0 * w + x0] * (1.0 - fx) + nchw[base + y0 * w + x1] * fx;
    let bot = nchw[base + y1 * w + x0] * (1.0 - fx) + nchw[base + y1 * w + x1] * fx;
    top * (1.0 - fy) + bot * fy
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_srgb_lab_roundtrip_accuracy() {
        let samples = [
            (0, 0, 0),
            (255, 255, 255),
            (128, 128, 128),
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
            (215, 168, 134), // skin tone
            (42, 97, 183),
            (240, 220, 60),
        ];
        for (r, g, b) in samples {
            let (l, a, bl) = srgb_u8_to_lab(r, g, b);
            let (rr, gg, bb) = lab_to_srgb_f32_01(l, a, bl);
            let ri = (rr * 255.0).round() as i32;
            let gi = (gg * 255.0).round() as i32;
            let bi = (bb * 255.0).round() as i32;
            assert!(
                (ri - r as i32).abs() <= 1
                    && (gi - g as i32).abs() <= 1
                    && (bi - b as i32).abs() <= 1,
                "Lab roundtrip drift for ({r},{g},{b}) -> ({ri},{gi},{bi})"
            );
        }
    }

    #[test]
    fn test_lama_context_crop_and_feather_preserves_outside_pixels() {
        let fw = 1920usize;
        let fh = 1080usize;
        // Corner logo box
        let (crop, mask) = compute_lama_context_crop(fw, fh, 0, 0, 80, 40);
        assert_eq!(crop.x, 0);
        assert_eq!(crop.y, 0);
        assert!(crop.w >= mask.w && crop.h >= mask.h);
        assert!(crop.x + crop.w <= fw && crop.y + crop.h <= fh);

        // Feather paste-back must leave pixels outside mask+feather 100% untouched
        let w = 64usize;
        let h = 48usize;
        let mut rgba = vec![100u8; w * h * 4];
        let (c2, m2) = compute_lama_context_crop(w, h, 20, 16, 12, 10);
        let patch = vec![240.0f32; c2.w * c2.h * 3];
        paste_feathered_patch(&mut rgba, w, c2, m2, &patch, 4);

        // Inside mask center must be replaced with 240
        assert_eq!(rgba[(21 * w + 26) * 4], 240);
        // Far corner outside feather must stay 100
        assert_eq!(rgba[0], 100);
        assert_eq!(rgba[((h - 1) * w + (w - 1)) * 4], 100);
    }

    #[test]
    fn test_tiled_feather_reconstruction_identity() {
        for &(fw, fh) in &[(137usize, 99usize), (640, 360), (1200, 700)] {
            let mut rgba = vec![0u8; fw * fh * 4];
            for y in 0..fh {
                for x in 0..fw {
                    let off = (y * fw + x) * 4;
                    rgba[off] = ((x * 7 + y * 3) % 256) as u8;
                    rgba[off + 1] = ((x * 5 + y * 11) % 256) as u8;
                    rgba[off + 2] = ((x * 13 + y * 2) % 256) as u8;
                    rgba[off + 3] = 255;
                }
            }
            let out = process_tiled_rgb(&rgba, fw, fh, 512, 32, |tx, ty, tw, th| {
                let mut tile = vec![0.0f32; tw * th * 3];
                for py in 0..th {
                    for px in 0..tw {
                        let s = ((ty + py) * fw + (tx + px)) * 4;
                        let d = (py * tw + px) * 3;
                        tile[d] = rgba[s] as f32;
                        tile[d + 1] = rgba[s + 1] as f32;
                        tile[d + 2] = rgba[s + 2] as f32;
                    }
                }
                Ok(tile)
            })
            .unwrap();
            for p in 0..(fw * fh) {
                for c in 0..3 {
                    let diff = (out[p * 3 + c] - rgba[p * 4 + c] as f32).abs();
                    assert!(diff < 1e-2, "Tile seam error at ({fw}x{fh}) px {p} ch {c}: {diff}");
                }
            }
        }
    }

    #[test]
    fn test_lama_inpaint_erases_synthetic_logo_if_model_installed() {
        let model_path = redub_platform::AppPaths::resolve()
            .managed_onnx_models_dir()
            .join(redub_platform::LAMA_MODEL_FILENAME);
        if !model_path.is_file() {
            println!("Skipping live LaMa test: {} not installed", model_path.display());
            return;
        }
        let bins = FfmpegBinaries {
            ffmpeg_path: std::path::PathBuf::from("ffmpeg"),
            ffprobe_path: std::path::PathBuf::from("ffprobe"),
            ffmpeg_version: String::new(),
            ffprobe_version: String::new(),
            vvencapp_path: None,
            vvencapp_version: None,
            svtav2_path: None,
            svtav2_version: None,
            avmdec_path: None,
            avmdec_version: None,
            rife_path: None,
            rife_version: None,
            realesrgan_path: None,
            realesrgan_version: None,
            waifu2x_path: None,
            waifu2x_version: None,
            lama_model_path: Some(model_path),
            zero_dce_model_path: None,
            ddcolor_model_path: None,
            nafnet_model_path: None,
        };
        let (fw, fh) = (768u32, 432u32);
        let mut rgba = vec![0u8; (fw * fh * 4) as usize];
        for px in rgba.chunks_exact_mut(4) {
            px[0] = 170;
            px[1] = 145;
            px[2] = 115;
            px[3] = 255;
        }
        // Bright white 40x40 logo inside the scaled box (671, 337, 49, 46)
        for y in 340..380usize {
            for x in 676..716usize {
                let off = (y * fw as usize + x) * 4;
                rgba[off] = 255;
                rgba[off + 1] = 255;
                rgba[off + 2] = 255;
            }
        }
        let ops = vec![OnnxVideoOp {
            kind: OnnxVideoOpKind::LamaInpaint {
                x: 671,
                y: 337,
                width: 49,
                height: 46,
            },
            start_frame: None,
            end_frame: None,
        }];
        let mut runner = OnnxFilterRunner::new();
        let provider = runner.ensure_models_loaded(&bins, &ops).unwrap();
        let center_off = (360 * fw as usize + 696) * 4;
        println!(
            "LaMa provider={provider}, flat before=({},{},{})",
            rgba[center_off],
            rgba[center_off + 1],
            rgba[center_off + 2]
        );
        let t0 = std::time::Instant::now();
        runner.apply_frame(&mut rgba, fw, fh, &ops, 0).unwrap();
        let flat_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let (r, g, b) = (rgba[center_off], rgba[center_off + 1], rgba[center_off + 2]);
        println!("LaMa provider={provider}, flat after=({r},{g},{b}) in {flat_ms:.1} ms");
        assert!(
            (r as i32 - 170).abs() < 30
                && (g as i32 - 145).abs() < 30
                && (b as i32 - 115).abs() < 30,
            "Expected LaMa ({provider}) to erase white logo to ~(170,145,115), got ({r},{g},{b})"
        );

        // Stress test: 3 consecutive runs on a high-contrast textured beach scene
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_i = || -> i32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as i32 % 25) - 12
        };
        let mut beach = vec![0u8; (fw * fh * 4) as usize];
        for y in 0..fh as usize {
            for x in 0..fw as usize {
                let off = (y * fw as usize + x) * 4;
                let n = next_i();
                let (br, bg, bb) = if y < 180 {
                    // Sky gradient
                    let t = y as f32 / 180.0;
                    ((160.0 + 50.0 * t) as i32, (185.0 + 25.0 * t) as i32, (215.0 - 15.0 * t) as i32)
                } else if y < 220 {
                    // Dark horizon trees/shoreline
                    (42 + n, 54 + n, 38 + n)
                } else {
                    // Textured sunlit sand
                    (172 + n, 150 + n, 118 + n)
                };
                beach[off] = (br + n / 2).clamp(0, 255) as u8;
                beach[off + 1] = (bg + n / 2).clamp(0, 255) as u8;
                beach[off + 2] = (bb + n / 2).clamp(0, 255) as u8;
                beach[off + 3] = 255;
            }
        }
        // Bright white sparkle logo inside box (671, 337, 49, 46)
        for y in 342..378usize {
            for x in 678..714usize {
                let off = (y * fw as usize + x) * 4;
                beach[off] = 250;
                beach[off + 1] = 250;
                beach[off + 2] = 252;
            }
        }
        for run in 1..=3 {
            let mut frame = beach.clone();
            let tr = std::time::Instant::now();
            runner.apply_frame(&mut frame, fw, fh, &ops, run).unwrap();
            let ms = tr.elapsed().as_secs_f64() * 1000.0;
            let mut sum_r = 0u64;
            let mut sum_g = 0u64;
            let mut sum_b = 0u64;
            let mut count = 0u64;
            for y in 345..375usize {
                for x in 681..711usize {
                    let off = (y * fw as usize + x) * 4;
                    sum_r += frame[off] as u64;
                    sum_g += frame[off + 1] as u64;
                    sum_b += frame[off + 2] as u64;
                    count += 1;
                }
            }
            let (ar, ag, ab) = (sum_r / count, sum_g / count, sum_b / count);
            println!("LaMa provider={provider}, beach run {run}: avg_rgb=({ar},{ag},{ab}) in {ms:.1} ms");
            assert!(
                ar > 120 && ag > 100 && ab > 75 && ar < 225,
                "LaMa ({provider}) beach run {run} produced bad/dark box avg_rgb=({ar},{ag},{ab})"
            );
        }
    }
}
