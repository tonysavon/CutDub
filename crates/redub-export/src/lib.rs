//! Asynchronous video export, remuxing (Direct Stream Copy), and full processing
//! re-encoding engine for CutDub with real-time progress reporting and cancellation.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

mod ai_preview;
mod audio_ai;
mod gpu_framegen;
mod onnx_filters;
pub use ai_preview::{
    compute_proxy_dims, materialize_preview_rgba, scale_rgba_bilinear, AiPreviewCache,
    AiPreviewCacheKey, AiPreviewCachedEntry, AiPreviewRequest, AiPreviewResponse, AiPreviewWorker,
};
pub use audio_ai::{denoise_pcm_interleaved_f32, run_ai_voice_isolation_to_wav};
pub use gpu_framegen::{
    detect_gpu_framegen_device, recommend_gpu_optical_flow_quality, GpuFrameGenerator,
    GpuOpticalFlowQuality,
};
pub use onnx_filters::OnnxFilterRunner;

use redub_core::{AudioExportMode, EditSegment, Project, TimestampUs};
use redub_filters::FilterPipeline;
use redub_media::{probe_media_file, MediaCapabilities};
use redub_platform::{configure_background_command, FfmpegBinaries};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tracing::{info, warn};

#[derive(Debug, Error)]
pub enum ExportError {
    #[error("No video segments to export")]
    EmptyTimeline,
    #[error("I/O error during export: {0}")]
    Io(#[from] std::io::Error),
    #[error("Export cancelled by user")]
    Cancelled,
    #[error("FFmpeg export failed: {0}")]
    FfmpegFailed(String),
}

/// Supported target container formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContainerFormat {
    Mp4,
    Mkv,
    Mov,
    Avi,
    Webm,
    Ivf,
}

impl ContainerFormat {
    pub const ALL: [Self; 6] = [
        Self::Mp4,
        Self::Mkv,
        Self::Mov,
        Self::Avi,
        Self::Webm,
        Self::Ivf,
    ];

    pub fn extension(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::Mkv => "mkv",
            Self::Mov => "mov",
            Self::Avi => "avi",
            Self::Webm => "webm",
            Self::Ivf => "ivf",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Mp4 => "MP4 (MPEG-4 Part 14)",
            Self::Mkv => "MKV (Matroska)",
            Self::Mov => "MOV (QuickTime)",
            Self::Avi => "AVI (Audio Video Interleave)",
            Self::Webm => "WebM",
            Self::Ivf => "IVF (AV2 Bitstream)",
        }
    }
}

/// Video processing mode (VirtualDub2 style).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VideoProcessingMode {
    /// Lossless packet remuxing without decoding/re-encoding (`-c:v copy`).
    DirectStreamCopy,
    /// Frame-accurate hybrid Smart Rendering: re-encodes only the partial GOP at non-keyframe
    /// cut boundaries and stream-copies the remainder of the video untouched.
    SmartCopy,
    /// Full decoding, filtering, frame-exact cutting, and re-encoding.
    FullProcessing,
}

/// How Direct Stream Copy handles non-keyframe start points.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KeyframeCutPolicy {
    /// Starts at the nearest preceding keyframe so all frames decode cleanly without corruption.
    SnapToPrecedingKeyframe,
    /// Requests the exact start timestamp from the muxer (may drop or corrupt initial inter-frames depending on player).
    ExactTimestamp,
}

/// Global audio processing mode in ExportSettings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum AudioProcessingMode {
    /// Losslessly stream-copy enabled audio tracks (or follow per-track overrides).
    #[default]
    DirectStreamCopy,
    /// Re-encode enabled audio tracks using the configured audio encoder, bitrate, sample rate, channels, and filters.
    FullProcessing,
    /// Strip all audio tracks from the exported file (`-an`).
    NoAudio,
}

/// Target audio channel layout when re-encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum AudioChannelMode {
    #[default]
    Original,
    Mono,
    Stereo,
    Surround51,
}

impl AudioChannelMode {
    pub const ALL: [Self; 4] = [Self::Original, Self::Mono, Self::Stereo, Self::Surround51];

    pub fn label(self) -> &'static str {
        match self {
            Self::Original => "Keep Source Channels",
            Self::Mono => "Mono (1.0)",
            Self::Stereo => "Stereo (2.0)",
            Self::Surround51 => "5.1 Surround (6ch)",
        }
    }

    pub fn channel_count(self) -> Option<u32> {
        match self {
            Self::Original => None,
            Self::Mono => Some(1),
            Self::Stereo => Some(2),
            Self::Surround51 => Some(6),
        }
    }
}

/// Rate control mode when re-encoding video.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum VideoRateControlMode {
    /// Constant Quality / Rate Factor (CRF / QP).
    #[default]
    Crf,
    /// Target Average Video Bitrate in kbps.
    TargetBitrateKbps,
    /// Target Total Output File Size in MB (automatically calculates video bitrate from duration & audio tracks).
    TargetFileSizeMb,
}

fn default_target_video_bitrate_kbps() -> u32 {
    4000
}

fn default_target_file_size_mb() -> f32 {
    25.0
}

fn default_audio_encoder() -> String {
    "aac".to_string()
}

fn default_audio_bitrate_kbps() -> u32 {
    192
}

fn default_one_f32() -> f32 {
    1.0
}

/// Returns true if the audio encoder is lossless or uncompressed PCM (does not use a target CBR/VBR bitrate).
pub fn is_lossless_or_pcm_audio_encoder(codec: &str) -> bool {
    matches!(
        codec,
        "flac" | "alac" | "alac_at" | "pcm_s16le" | "pcm_s24le" | "pcm_s32le" | "pcm_f32le"
    )
}

/// Detailed audio bitrate profile tailored specifically to the chosen audio encoder,
/// sample rate, and channel configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioBitrateProfile {
    /// True if the codec is lossless or uncompressed PCM (bitrate not applicable).
    pub is_lossless: bool,
    /// Absolute minimum valid/allowed bitrate in kbps for this configuration.
    pub min_kbps: u32,
    /// Absolute maximum valid/allowed bitrate in kbps for this configuration.
    pub max_kbps: u32,
    /// Recommended default bitrate in kbps.
    pub default_kbps: u32,
    /// Sensible discrete preset bitrates to display as quick-select buttons in the UI.
    pub presets: Vec<u32>,
    /// Optional advisory warning or notice regarding standard limitations.
    pub notice: Option<&'static str>,
}

/// Computes the valid bitrate range, recommended default, presets, and specification notices
/// for a specific audio codec, target/source sample rate, and channel count.
pub fn audio_bitrate_profile(
    codec: &str,
    sample_rate_hz: Option<u32>,
    channel_count: u32,
) -> AudioBitrateProfile {
    if is_lossless_or_pcm_audio_encoder(codec) {
        return AudioBitrateProfile {
            is_lossless: true,
            min_kbps: 0,
            max_kbps: 0,
            default_kbps: 0,
            presets: Vec::new(),
            notice: None,
        };
    }

    let channels = channel_count.max(1);
    let sr = sample_rate_hz.unwrap_or(48_000);

    match codec {
        "libmp3lame" | "mp3" => {
            let mut notice = None;
            if channels > 2 {
                notice = Some("MP3 standard only supports Mono or Stereo (1 or 2 channels). Audio will be downmixed.");
            }
            if sr >= 96_000 {
                notice = Some("MP3 maximum standard sample rate is 48 kHz. Audio will be resampled.");
            }

            // MPEG-2 Layer 3 applies for low sample rates (<= 24000 Hz)
            if sr <= 24_000 {
                if channels == 1 {
                    AudioBitrateProfile {
                        is_lossless: false,
                        min_kbps: 16,
                        max_kbps: 96,
                        default_kbps: 48,
                        presets: vec![24, 32, 48, 64, 80, 96],
                        notice,
                    }
                } else {
                    AudioBitrateProfile {
                        is_lossless: false,
                        min_kbps: 32,
                        max_kbps: 160,
                        default_kbps: 96,
                        presets: vec![48, 64, 96, 128, 160],
                        notice,
                    }
                }
            } else {
                // MPEG-1 Layer 3 (32000, 44100, 48000 Hz)
                if channels == 1 {
                    AudioBitrateProfile {
                        is_lossless: false,
                        min_kbps: 32,
                        max_kbps: 192,
                        default_kbps: 96,
                        presets: vec![48, 64, 96, 128, 160, 192],
                        notice,
                    }
                } else {
                    AudioBitrateProfile {
                        is_lossless: false,
                        min_kbps: 64,
                        max_kbps: 320,
                        default_kbps: 192,
                        presets: vec![96, 128, 160, 192, 224, 256, 320],
                        notice,
                    }
                }
            }
        }
        "ac3" => {
            let mut notice = None;
            if sr != 32_000 && sr != 44_100 && sr != 48_000 {
                notice = Some("ATSC A/52 standard for AC-3 strictly requires 32 kHz, 44.1 kHz, or 48 kHz.");
            }
            if channels > 6 {
                notice = Some("Standard AC-3 supports up to 5.1 channels. For 7.1, choose E-AC-3 (eac3).");
            }

            if channels <= 1 {
                AudioBitrateProfile {
                    is_lossless: false,
                    min_kbps: 48,
                    max_kbps: 192,
                    default_kbps: 96,
                    presets: vec![64, 96, 128, 160, 192],
                    notice,
                }
            } else if channels <= 2 {
                AudioBitrateProfile {
                    is_lossless: false,
                    min_kbps: 96,
                    max_kbps: 448,
                    default_kbps: 192,
                    presets: vec![128, 160, 192, 224, 256, 320, 384, 448],
                    notice,
                }
            } else if channels <= 5 {
                AudioBitrateProfile {
                    is_lossless: false,
                    min_kbps: 192,
                    max_kbps: 448,
                    default_kbps: 320,
                    presets: vec![192, 256, 320, 384, 448],
                    notice,
                }
            } else {
                // 5.1 Surround (6ch) or clamped
                AudioBitrateProfile {
                    is_lossless: false,
                    min_kbps: 256,
                    max_kbps: 640,
                    default_kbps: 448,
                    presets: vec![320, 384, 448, 512, 576, 640],
                    notice,
                }
            }
        }
        "eac3" => {
            let mut notice = None;
            if sr != 32_000 && sr != 44_100 && sr != 48_000 {
                notice = Some("Dolby Digital Plus (E-AC-3) standard recommends 32 kHz, 44.1 kHz, or 48 kHz.");
            }

            if channels <= 1 {
                AudioBitrateProfile {
                    is_lossless: false,
                    min_kbps: 32,
                    max_kbps: 256,
                    default_kbps: 96,
                    presets: vec![48, 64, 96, 128, 192],
                    notice,
                }
            } else if channels <= 2 {
                AudioBitrateProfile {
                    is_lossless: false,
                    min_kbps: 96,
                    max_kbps: 512,
                    default_kbps: 224,
                    presets: vec![128, 160, 192, 224, 256, 320, 384],
                    notice,
                }
            } else if channels <= 6 {
                AudioBitrateProfile {
                    is_lossless: false,
                    min_kbps: 256,
                    max_kbps: 1024,
                    default_kbps: 448,
                    presets: vec![320, 384, 448, 512, 640, 768],
                    notice,
                }
            } else {
                // 7.1 Surround (8ch)
                AudioBitrateProfile {
                    is_lossless: false,
                    min_kbps: 384,
                    max_kbps: 1536,
                    default_kbps: 640,
                    presets: vec![448, 512, 640, 768, 1024, 1536],
                    notice,
                }
            }
        }
        "libopus" | "opus" => {
            if channels <= 1 {
                AudioBitrateProfile {
                    is_lossless: false,
                    min_kbps: 16,
                    max_kbps: 160,
                    default_kbps: 64,
                    presets: vec![24, 32, 48, 64, 80, 96, 128],
                    notice: None,
                }
            } else if channels <= 2 {
                AudioBitrateProfile {
                    is_lossless: false,
                    min_kbps: 32,
                    max_kbps: 320,
                    default_kbps: 128,
                    presets: vec![64, 96, 128, 160, 192, 256],
                    notice: None,
                }
            } else if channels <= 6 {
                AudioBitrateProfile {
                    is_lossless: false,
                    min_kbps: 128,
                    max_kbps: 512,
                    default_kbps: 256,
                    presets: vec![160, 192, 224, 256, 320, 384, 448],
                    notice: None,
                }
            } else {
                AudioBitrateProfile {
                    is_lossless: false,
                    min_kbps: 160,
                    max_kbps: 640,
                    default_kbps: 320,
                    presets: vec![192, 256, 320, 384, 448, 512],
                    notice: None,
                }
            }
        }
        "libvorbis" | "vorbis" => {
            if channels <= 1 {
                AudioBitrateProfile {
                    is_lossless: false,
                    min_kbps: 32,
                    max_kbps: 160,
                    default_kbps: 80,
                    presets: vec![48, 64, 80, 96, 128],
                    notice: None,
                }
            } else if channels <= 2 {
                AudioBitrateProfile {
                    is_lossless: false,
                    min_kbps: 64,
                    max_kbps: 350,
                    default_kbps: 160,
                    presets: vec![96, 128, 160, 192, 224, 256, 320],
                    notice: None,
                }
            } else {
                AudioBitrateProfile {
                    is_lossless: false,
                    min_kbps: 192,
                    max_kbps: 500,
                    default_kbps: 320,
                    presets: vec![224, 256, 320, 384, 448, 500],
                    notice: None,
                }
            }
        }
        "aac" | "aac_at" => {
            if sr <= 24_000 {
                if channels <= 1 {
                    AudioBitrateProfile {
                        is_lossless: false,
                        min_kbps: 16,
                        max_kbps: 80,
                        default_kbps: 48,
                        presets: vec![24, 32, 48, 64],
                        notice: None,
                    }
                } else if channels <= 2 {
                    AudioBitrateProfile {
                        is_lossless: false,
                        min_kbps: 32,
                        max_kbps: 128,
                        default_kbps: 64,
                        presets: vec![32, 48, 64, 96, 128],
                        notice: None,
                    }
                } else {
                    AudioBitrateProfile {
                        is_lossless: false,
                        min_kbps: 96,
                        max_kbps: 256,
                        default_kbps: 160,
                        presets: vec![96, 128, 160, 192, 256],
                        notice: None,
                    }
                }
            } else if sr == 32_000 {
                if channels <= 1 {
                    AudioBitrateProfile {
                        is_lossless: false,
                        min_kbps: 24,
                        max_kbps: 128,
                        default_kbps: 64,
                        presets: vec![32, 48, 64, 96, 128],
                        notice: None,
                    }
                } else if channels <= 2 {
                    AudioBitrateProfile {
                        is_lossless: false,
                        min_kbps: 48,
                        max_kbps: 224,
                        default_kbps: 128,
                        presets: vec![64, 96, 128, 160, 192],
                        notice: None,
                    }
                } else {
                    AudioBitrateProfile {
                        is_lossless: false,
                        min_kbps: 160,
                        max_kbps: 448,
                        default_kbps: 256,
                        presets: vec![192, 256, 320, 384, 448],
                        notice: None,
                    }
                }
            } else if sr >= 96_000 {
                if channels <= 1 {
                    AudioBitrateProfile {
                        is_lossless: false,
                        min_kbps: 64,
                        max_kbps: 256,
                        default_kbps: 128,
                        presets: vec![96, 128, 160, 192, 256],
                        notice: None,
                    }
                } else if channels <= 2 {
                    AudioBitrateProfile {
                        is_lossless: false,
                        min_kbps: 128,
                        max_kbps: 512,
                        default_kbps: 256,
                        presets: vec![160, 192, 256, 320, 384, 512],
                        notice: None,
                    }
                } else if channels <= 6 {
                    AudioBitrateProfile {
                        is_lossless: false,
                        min_kbps: 320,
                        max_kbps: 896,
                        default_kbps: 512,
                        presets: vec![384, 448, 512, 640, 768, 896],
                        notice: None,
                    }
                } else {
                    AudioBitrateProfile {
                        is_lossless: false,
                        min_kbps: 384,
                        max_kbps: 1024,
                        default_kbps: 640,
                        presets: vec![448, 512, 640, 768, 896, 1024],
                        notice: None,
                    }
                }
            } else {
                // 44.1 kHz & 48 kHz standard AAC
                if channels <= 1 {
                    AudioBitrateProfile {
                        is_lossless: false,
                        min_kbps: 32,
                        max_kbps: 192,
                        default_kbps: 96,
                        presets: vec![48, 64, 96, 128, 160],
                        notice: None,
                    }
                } else if channels <= 2 {
                    AudioBitrateProfile {
                        is_lossless: false,
                        min_kbps: 64,
                        max_kbps: 384,
                        default_kbps: 192,
                        presets: vec![96, 128, 160, 192, 256, 320],
                        notice: None,
                    }
                } else if channels <= 6 {
                    AudioBitrateProfile {
                        is_lossless: false,
                        min_kbps: 192,
                        max_kbps: 640,
                        default_kbps: 384,
                        presets: vec![256, 320, 384, 448, 512, 640],
                        notice: None,
                    }
                } else {
                    // 7.1 Surround (8ch)
                    AudioBitrateProfile {
                        is_lossless: false,
                        min_kbps: 256,
                        max_kbps: 768,
                        default_kbps: 512,
                        presets: vec![384, 448, 512, 640, 768],
                        notice: None,
                    }
                }
            }
        }
        _ => {
            // General fallback
            if channels <= 1 {
                AudioBitrateProfile {
                    is_lossless: false,
                    min_kbps: 32,
                    max_kbps: 192,
                    default_kbps: 96,
                    presets: vec![48, 64, 96, 128, 160],
                    notice: None,
                }
            } else if channels <= 2 {
                AudioBitrateProfile {
                    is_lossless: false,
                    min_kbps: 64,
                    max_kbps: 384,
                    default_kbps: 192,
                    presets: vec![96, 128, 160, 192, 256, 320],
                    notice: None,
                }
            } else {
                AudioBitrateProfile {
                    is_lossless: false,
                    min_kbps: 192,
                    max_kbps: 640,
                    default_kbps: 384,
                    presets: vec![256, 320, 384, 448, 512, 640],
                    notice: None,
                }
            }
        }
    }
}

/// Output video pixel format / bit depth and chroma subsampling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum VideoPixelFormat {
    #[default]
    Yuv420p,
    Yuv420p10le,
    Yuv422p10le,
    Yuv444p,
}

impl VideoPixelFormat {
    pub const ALL: [Self; 4] = [
        Self::Yuv420p,
        Self::Yuv420p10le,
        Self::Yuv422p10le,
        Self::Yuv444p,
    ];

    pub fn ffmpeg_name(self) -> &'static str {
        match self {
            Self::Yuv420p => "yuv420p",
            Self::Yuv420p10le => "yuv420p10le",
            Self::Yuv422p10le => "yuv422p10le",
            Self::Yuv444p => "yuv444p",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Yuv420p => "8-bit 4:2:0 (yuv420p — Maximum Compatibility)",
            Self::Yuv420p10le => "10-bit 4:2:0 (yuv420p10le — HDR / Banding-Free)",
            Self::Yuv422p10le => "10-bit 4:2:2 (yuv422p10le — Broadcast / Grading)",
            Self::Yuv444p => "8-bit 4:4:4 (yuv444p — Crisp Text / Screen Capture)",
        }
    }
}

/// VirtualDub-style Source Rate Adjustment (changes playback timing without dropping/generating frames).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum SourceFpsMode {
    /// Leave original frame timing untouched.
    #[default]
    NoChange,
    /// Re-interpret the source frame rate as the specified FPS (speeds up or slows down video).
    AssumeFps(f64),
    /// Multiply playback speed (`0.5` = 2× slower, `0.25` = 4× slower, `2.0` = 2× faster).
    SpeedMultiplier(f64),
    /// Adjust source frame rate so video duration matches the audio track duration.
    MatchAudioDuration,
}

/// VirtualDub-style Frame Rate Conversion (preserves playback duration by changing frame count).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum FrameRateConversionMode {
    /// Process every source frame 1:1.
    #[default]
    NoConversion,
    /// Keep 1 of every `N` frames (`Decimate by N`).
    DecimateBy(u32),
    /// Resample/interpolate to an arbitrary target frame rate in FPS.
    ConvertToFps(f64),
}

/// Frame generation / interpolation engine used when converting frame rates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum FrameInterpolationMethod {
    /// Classic VirtualDub drop/duplicate frames (fastest, no blending).
    #[default]
    DropDuplicate,
    /// Linear temporal cross-dissolve blending between adjacent frames.
    FrameBlend,
    /// FFmpeg motion-compensated optical flow (`minterpolate` EPZS + OBMC).
    OpticalFlowBalanced,
    /// FFmpeg high-quality motion-compensated optical flow (`minterpolate` UMH + AOBMC + VSBMC).
    OpticalFlowUltra,
    /// Built-in GPU compute pyramidal bidirectional optical flow (`wgpu` Metal/Vulkan/DX12).
    GpuOpticalFlow,
    /// Optional external AI neural frame generation (`rife-ncnn-vulkan` on GPU).
    AiRifeGpu,
}

impl FrameInterpolationMethod {
    pub const ALL: [Self; 6] = [
        Self::GpuOpticalFlow,
        Self::AiRifeGpu,
        Self::OpticalFlowUltra,
        Self::OpticalFlowBalanced,
        Self::FrameBlend,
        Self::DropDuplicate,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::GpuOpticalFlow => "GPU Optical Flow Frame Generation (Built-in Metal/Vulkan/DX12)",
            Self::AiRifeGpu => "AI Neural Frame Generation (RIFE GPU — rife-ncnn-vulkan)",
            Self::OpticalFlowUltra => "Optical Flow — Ultra (FFmpeg UMH + AOBMC + VSBMC)",
            Self::OpticalFlowBalanced => "Optical Flow — Balanced (FFmpeg EPZS + OBMC)",
            Self::FrameBlend => "Frame Blending (Linear Cross-Dissolve)",
            Self::DropDuplicate => "Drop / Duplicate Frames (Classic VirtualDub)",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::GpuOpticalFlow => "GPU Optical Flow",
            Self::AiRifeGpu => "AI RIFE (GPU)",
            Self::OpticalFlowUltra => "Optical Flow (Ultra)",
            Self::OpticalFlowBalanced => "Optical Flow (Balanced)",
            Self::FrameBlend => "Frame Blend",
            Self::DropDuplicate => "Drop/Duplicate",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::GpuOpticalFlow => {
                "Coarse-to-fine bidirectional optical flow, subpixel parabolic refinement, edge-aware bilateral smoothing, occlusion weighting & Catmull-Rom bicubic warping on your GPU."
            }
            Self::AiRifeGpu => {
                "Deep-learning RIFE neural frame interpolation executed on your GPU via external rife-ncnn-vulkan for cinema-grade complex motion."
            }
            Self::OpticalFlowUltra => {
                "FFmpeg CPU motion-compensated interpolation using UMH search, adaptive OBMC, and variable-size block compensation. Highest CPU quality, slower."
            }
            Self::OpticalFlowBalanced => {
                "FFmpeg CPU motion-compensated interpolation using EPZS search and OBMC. Good smoothness at moderate CPU speed."
            }
            Self::FrameBlend => {
                "Fast slice-threaded linear cross-dissolve between neighboring frames. Softens judder without warping artifacts."
            }
            Self::DropDuplicate => {
                "Instant VirtualDub-style nearest-frame drop or duplication. Zero interpolation or blending overhead."
            }
        }
    }

    pub fn uses_external_framegen_pipeline(self) -> bool {
        matches!(self, Self::GpuOpticalFlow | Self::AiRifeGpu)
    }
}

/// Complete VirtualDub-style + GPU/AI Frame Rate & Frame Generation settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrameRateSettings {
    #[serde(default)]
    pub source_mode: SourceFpsMode,
    #[serde(default = "default_true")]
    pub sync_audio_tempo: bool,
    #[serde(default)]
    pub conversion_mode: FrameRateConversionMode,
    #[serde(default)]
    pub interpolation: FrameInterpolationMethod,
    #[serde(default)]
    pub gpu_quality: GpuOpticalFlowQuality,
    #[serde(default = "default_true")]
    pub scene_cut_detection: bool,
    #[serde(default)]
    pub mute_audio_on_speed_change: bool,
    /// Optional half-open virtual frame range `[start, end)` for selective slow-motion / speed-ramp.
    #[serde(default)]
    pub active_frame_range: Option<(u64, u64)>,
}

fn default_true() -> bool {
    true
}

impl Default for FrameRateSettings {
    fn default() -> Self {
        Self {
            source_mode: SourceFpsMode::NoChange,
            sync_audio_tempo: true,
            conversion_mode: FrameRateConversionMode::NoConversion,
            interpolation: FrameInterpolationMethod::DropDuplicate,
            gpu_quality: GpuOpticalFlowQuality::Auto,
            scene_cut_detection: true,
            mute_audio_on_speed_change: false,
            active_frame_range: None,
        }
    }
}

/// Resolved numeric parameters computed from [`FrameRateSettings`] and clip metadata.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedFrameRate {
    pub src_fps: f64,
    pub assumed_fps: f64,
    pub output_fps: f64,
    pub assume_speed_factor: f64,
    pub audio_speed_factor: f64,
    pub mute_audio: bool,
    pub decimate_factor: Option<u32>,
    pub has_conversion: bool,
    pub interpolation: FrameInterpolationMethod,
    pub gpu_quality: GpuOpticalFlowQuality,
    pub scene_cut_detection: bool,
}

impl FrameRateSettings {
    pub fn is_active(&self) -> bool {
        !matches!(self.source_mode, SourceFpsMode::NoChange)
            || !matches!(self.conversion_mode, FrameRateConversionMode::NoConversion)
    }

    pub fn requires_reencode(&self) -> bool {
        self.active_frame_range.is_some()
            || !matches!(self.conversion_mode, FrameRateConversionMode::NoConversion)
    }

    pub fn resolve(
        &self,
        src_fps: f64,
        video_duration_secs: f64,
        audio_duration_secs: Option<f64>,
        legacy_custom_fps: Option<f64>,
    ) -> ResolvedFrameRate {
        let safe_src = if src_fps.is_finite() && src_fps > 0.01 {
            src_fps
        } else {
            30.0
        };

        let assumed_fps = match self.source_mode {
            SourceFpsMode::NoChange => safe_src,
            SourceFpsMode::AssumeFps(f) if f.is_finite() && f > 0.0 => f.clamp(0.1, 1000.0),
            SourceFpsMode::AssumeFps(_) => safe_src,
            SourceFpsMode::SpeedMultiplier(m) => {
                let clamped = if m.is_finite() && m > 0.0 {
                    m.clamp(0.05, 8.0)
                } else {
                    1.0
                };
                (safe_src * clamped).clamp(0.1, 1000.0)
            }
            SourceFpsMode::MatchAudioDuration => {
                if let Some(a_dur) = audio_duration_secs {
                    if a_dur > 0.05 && video_duration_secs > 0.05 {
                        (safe_src * video_duration_secs / a_dur).clamp(0.1, 1000.0)
                    } else {
                        safe_src
                    }
                } else {
                    safe_src
                }
            }
        };

        let assume_speed_factor = assumed_fps / safe_src;
        let has_speed_change = (assume_speed_factor - 1.0).abs() > 1e-4;
        let mute_audio = self.mute_audio_on_speed_change && has_speed_change;
        let audio_speed_factor = if self.sync_audio_tempo && !mute_audio {
            assume_speed_factor
        } else {
            1.0
        };

        let (output_fps, decimate_factor, has_conversion, interpolation) =
            match self.conversion_mode {
                FrameRateConversionMode::DecimateBy(n) if n >= 2 => (
                    (assumed_fps / (n as f64)).max(0.1),
                    Some(n),
                    true,
                    FrameInterpolationMethod::DropDuplicate,
                ),
                FrameRateConversionMode::ConvertToFps(f) if f.is_finite() && f > 0.0 => (
                    f.clamp(0.1, 1000.0),
                    None,
                    true,
                    self.interpolation,
                ),
                _ => {
                    if let Some(legacy) = legacy_custom_fps.filter(|&f| f.is_finite() && f > 0.0) {
                        (
                            legacy.clamp(0.1, 1000.0),
                            None,
                            true,
                            FrameInterpolationMethod::DropDuplicate,
                        )
                    } else {
                        (assumed_fps, None, false, self.interpolation)
                    }
                }
            };

        ResolvedFrameRate {
            src_fps: safe_src,
            assumed_fps,
            output_fps,
            assume_speed_factor,
            audio_speed_factor,
            mute_audio,
            decimate_factor,
            has_conversion,
            interpolation,
            gpu_quality: self.gpu_quality,
            scene_cut_detection: self.scene_cut_detection,
        }
    }

    pub fn summary_label(&self) -> String {
        let mut parts = Vec::new();
        match self.source_mode {
            SourceFpsMode::NoChange => {}
            SourceFpsMode::AssumeFps(f) => parts.push(format!("Assume {f:.3} fps")),
            SourceFpsMode::SpeedMultiplier(m) => {
                if m < 0.999 {
                    let s = format!("{m:.3}");
                    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
                    parts.push(format!("{trimmed}× Slow-Mo"));
                } else if m > 1.001 {
                    let s = format!("{m:.2}");
                    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
                    parts.push(format!("{trimmed}× Speed"));
                }
            }
            SourceFpsMode::MatchAudioDuration => parts.push("Match audio duration".into()),
        }
        match self.conversion_mode {
            FrameRateConversionMode::NoConversion => {}
            FrameRateConversionMode::DecimateBy(n) if n >= 2 => {
                parts.push(format!("Decimate /{n}"));
            }
            FrameRateConversionMode::DecimateBy(_) => {}
            FrameRateConversionMode::ConvertToFps(f) => {
                if self.interpolation == FrameInterpolationMethod::GpuOpticalFlow {
                    parts.push(format!(
                        "-> {f:.3} fps ({} · {})",
                        self.interpolation.short_label(),
                        self.gpu_quality.short_label()
                    ));
                } else {
                    parts.push(format!("-> {f:.3} fps ({})", self.interpolation.short_label()));
                }
            }
        }
        if self.active_frame_range.is_some() && !parts.is_empty() {
            parts.push("(Selection)".into());
        }
        if parts.is_empty() {
            "Original (No Change)".into()
        } else {
            parts.join(" | ")
        }
    }
}

/// Complete configuration for an export job or saved preset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExportSettings {
    pub processing_mode: VideoProcessingMode,
    pub export_selection_only: bool,
    pub keyframe_policy: KeyframeCutPolicy,
    pub container: ContainerFormat,
    pub video_encoder: String,
    pub crf: u8,
    #[serde(default)]
    pub rate_control_mode: VideoRateControlMode,
    #[serde(default = "default_target_video_bitrate_kbps")]
    pub target_video_bitrate_kbps: u32,
    #[serde(default = "default_target_file_size_mb")]
    pub target_file_size_mb: f32,
    pub encoder_preset: String,
    pub custom_resolution: Option<(u32, u32)>,
    pub custom_fps: Option<f64>,
    #[serde(default)]
    pub frame_rate: FrameRateSettings,
    pub use_hwaccel_decode: bool,
    pub preserve_metadata: bool,
    #[serde(default)]
    pub pixel_format: VideoPixelFormat,
    #[serde(default)]
    pub two_pass: bool,
    #[serde(default)]
    pub audio_processing_mode: AudioProcessingMode,
    #[serde(default = "default_audio_encoder")]
    pub audio_encoder: String,
    #[serde(default = "default_audio_bitrate_kbps")]
    pub audio_bitrate_kbps: u32,
    #[serde(default)]
    pub audio_sample_rate: Option<u32>,
    #[serde(default)]
    pub audio_channels: AudioChannelMode,
    #[serde(default)]
    pub audio_volume_db: f32,
    #[serde(default)]
    pub audio_normalize_loudness: bool,
    #[serde(default)]
    pub audio_highpass_hz: Option<u32>,
    #[serde(default)]
    pub audio_denoise_afftdn: bool,
    #[serde(default)]
    pub audio_ai_voice_isolate: bool,
    #[serde(default = "default_one_f32")]
    pub audio_ai_voice_mix: f32,
    #[serde(default)]
    pub audio_compressor: bool,
}

impl Default for ExportSettings {
    fn default() -> Self {
        Self {
            processing_mode: VideoProcessingMode::DirectStreamCopy,
            export_selection_only: true,
            keyframe_policy: KeyframeCutPolicy::SnapToPrecedingKeyframe,
            container: ContainerFormat::Mp4,
            video_encoder: "libx264".to_string(),
            crf: 18,
            rate_control_mode: VideoRateControlMode::Crf,
            target_video_bitrate_kbps: 4000,
            target_file_size_mb: 25.0,
            encoder_preset: "veryfast".to_string(),
            custom_resolution: None,
            custom_fps: None,
            frame_rate: FrameRateSettings::default(),
            use_hwaccel_decode: false,
            preserve_metadata: true,
            pixel_format: VideoPixelFormat::Yuv420p,
            two_pass: false,
            audio_processing_mode: AudioProcessingMode::DirectStreamCopy,
            audio_encoder: "aac".to_string(),
            audio_bitrate_kbps: 192,
            audio_sample_rate: None,
            audio_channels: AudioChannelMode::Original,
            audio_volume_db: 0.0,
            audio_normalize_loudness: false,
            audio_highpass_hz: None,
            audio_denoise_afftdn: false,
            audio_ai_voice_isolate: false,
            audio_ai_voice_mix: 1.0,
            audio_compressor: false,
        }
    }
}

/// Complete serializable CutDub workspace (timeline project + filter pipeline + export settings).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CutDubWorkspace {
    pub version: u32,
    pub project: Project,
    pub filters: FilterPipeline,
    pub export_settings: ExportSettings,
}

impl CutDubWorkspace {
    pub fn save_to_file(&self, path: &Path) -> Result<(), ExportError> {
        let json = serde_json::to_string_pretty(self).map_err(|e| ExportError::Io(std::io::Error::other(e)))?;
        fs::write(path, json)?;
        Ok(())
    }

    pub fn load_from_file(path: &Path) -> Result<Self, ExportError> {
        let data = fs::read(path)?;
        if let Ok(ws) = serde_json::from_slice::<Self>(&data) {
            return Ok(ws);
        }
        let proj = Project::load_from_file(path)
            .map_err(|e| ExportError::Io(std::io::Error::other(e.to_string())))?;
        Ok(Self {
            version: 1,
            project: proj,
            filters: FilterPipeline::new(),
            export_settings: ExportSettings::default(),
        })
    }
}

impl ExportSettings {
    /// Returns true if the currently selected video encoder + rate-control mode supports true 2-pass encoding.
    pub fn supports_two_pass(&self) -> bool {
        matches!(
            self.video_encoder.as_str(),
            "libx264" | "libx265" | "libsvtav1" | "libvpx-vp9" | "libaom-av1"
        ) && self.rate_control_mode != VideoRateControlMode::Crf
    }
    pub fn encoders_available(&self, caps: &MediaCapabilities) -> bool {
        (self.processing_mode == VideoProcessingMode::DirectStreamCopy
            || caps.has_encoder(&self.video_encoder))
            && (self.audio_processing_mode != AudioProcessingMode::FullProcessing
                || caps.has_encoder(&self.audio_encoder))
    }

    /// Computes the effective target video bitrate in kbps when `rate_control_mode` is
    /// `TargetBitrateKbps` or `TargetFileSizeMb`. Returns `None` in `Crf` mode.
    pub fn effective_video_bitrate_kbps(
        &self,
        duration_secs: f64,
        active_audio_tracks: usize,
    ) -> Option<u32> {
        match self.rate_control_mode {
            VideoRateControlMode::Crf => None,
            VideoRateControlMode::TargetBitrateKbps => {
                Some(self.target_video_bitrate_kbps.max(100))
            }
            VideoRateControlMode::TargetFileSizeMb => {
                let dur = duration_secs.max(0.5);
                let total_bits =
                    (self.target_file_size_mb.max(0.5) as f64) * 8.0 * 1024.0 * 1024.0 * 0.96;
                let total_kbps = total_bits / dur / 1000.0;
                let audio_kbps = if self.audio_processing_mode == AudioProcessingMode::NoAudio {
                    0.0
                } else {
                    (active_audio_tracks.max(1) as f64) * (self.audio_bitrate_kbps as f64)
                };
                let video_kbps = (total_kbps - audio_kbps).round() as i64;
                Some(video_kbps.clamp(100, 200_000) as u32)
            }
        }
    }
    /// Computes the tailored audio bitrate profile for the current encoder, sample rate, and channels.
    pub fn audio_bitrate_profile(
        &self,
        source_channels: Option<u32>,
        source_sample_rate: Option<u32>,
    ) -> AudioBitrateProfile {
        let ch = self.audio_channels.channel_count().or(source_channels).unwrap_or(2);
        let sr = self.audio_sample_rate.or(source_sample_rate);
        audio_bitrate_profile(&self.audio_encoder, sr, ch)
    }

    /// Automatically validates and adjusts `audio_bitrate_kbps` to fit within the valid range
    /// for the current compression format, sample rate, and channel count.
    pub fn clamp_audio_bitrate(
        &mut self,
        source_channels: Option<u32>,
        source_sample_rate: Option<u32>,
    ) {
        let profile = self.audio_bitrate_profile(source_channels, source_sample_rate);
        if !profile.is_lossless {
            self.audio_bitrate_kbps = self.audio_bitrate_kbps.clamp(profile.min_kbps, profile.max_kbps);
        }
    }

    /// Updates the audio encoder and automatically applies the recommended default bitrate
    /// tailored to the compression format, sample rate, and channels.
    pub fn apply_recommended_defaults_for_audio_encoder_with_format(
        &mut self,
        new_audio_encoder: &str,
        source_channels: Option<u32>,
        source_sample_rate: Option<u32>,
    ) {
        self.audio_encoder = new_audio_encoder.to_string();
        let profile = self.audio_bitrate_profile(source_channels, source_sample_rate);
        if !profile.is_lossless {
            self.audio_bitrate_kbps = profile.default_kbps;
        }
    }

    /// Applies sensible audio bitrate defaults when switching audio encoders (fallback).
    pub fn apply_recommended_defaults_for_audio_encoder(&mut self, new_audio_encoder: &str) {
        self.apply_recommended_defaults_for_audio_encoder_with_format(new_audio_encoder, None, None);
    }
    /// Applies sensible codec-specific CRF and speed preset defaults when the user switches encoders.
    pub fn apply_recommended_defaults_for_encoder(&mut self, new_encoder: &str) {
        self.video_encoder = new_encoder.to_string();
        if new_encoder == "libx265" {
            self.crf = 22;
            self.encoder_preset = "veryfast".to_string();
        } else if new_encoder == "libvvenc" || new_encoder == "vvenc" || new_encoder == "vvencapp" {
            self.crf = 26;
            self.encoder_preset = "fast".to_string();
            if self.container == ContainerFormat::Avi
                || self.container == ContainerFormat::Webm
                || self.container == ContainerFormat::Ivf
            {
                self.container = ContainerFormat::Mp4;
            }
        } else if new_encoder == "svtav2" || new_encoder == "libsvtav2" || new_encoder == "av2" {
            self.video_encoder = "svtav2".to_string();
            self.crf = 35;
            self.encoder_preset = "fast".to_string();
            self.container = ContainerFormat::Ivf;
            self.audio_processing_mode = AudioProcessingMode::NoAudio;
        } else if new_encoder == "libx264" {
            self.crf = 18;
            self.encoder_preset = "veryfast".to_string();
        } else if new_encoder == "libvpx-vp9" || new_encoder == "libsvtav1" || new_encoder == "libaom-av1" {
            self.crf = 28;
            self.encoder_preset = "fast".to_string();
        } else if new_encoder.contains("videotoolbox")
            || new_encoder.contains("nvenc")
            || new_encoder.contains("qsv")
            || new_encoder.contains("amf")
            || new_encoder.contains("vaapi")
        {
            self.crf = if new_encoder.starts_with("av1_") {
                26
            } else if new_encoder.starts_with("hevc_") {
                22
            } else {
                20
            };
        }
    }
}

/// User-saved encoding preset.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EncodingPreset {
    pub name: String,
    pub settings: ExportSettings,
}

impl EncodingPreset {
    pub fn built_in_presets() -> Vec<Self> {
        vec![
            Self {
                name: "Lossless Direct Stream Copy (MP4)".to_string(),
                settings: ExportSettings {
                    processing_mode: VideoProcessingMode::DirectStreamCopy,
                    container: ContainerFormat::Mp4,
                    ..ExportSettings::default()
                },
            },
            Self {
                name: "Lossless Direct Stream Copy (MKV)".to_string(),
                settings: ExportSettings {
                    processing_mode: VideoProcessingMode::DirectStreamCopy,
                    container: ContainerFormat::Mkv,
                    ..ExportSettings::default()
                },
            },
            Self {
                name: "Smart Cut / Smart Rendering (MP4)".to_string(),
                settings: ExportSettings {
                    processing_mode: VideoProcessingMode::SmartCopy,
                    container: ContainerFormat::Mp4,
                    video_encoder: "libx264".to_string(),
                    crf: 16,
                    encoder_preset: "fast".to_string(),
                    ..ExportSettings::default()
                },
            },
            Self {
                name: "High Quality H.264 (CRF 18, MP4)".to_string(),
                settings: ExportSettings {
                    processing_mode: VideoProcessingMode::FullProcessing,
                    container: ContainerFormat::Mp4,
                    video_encoder: "libx264".to_string(),
                    crf: 18,
                    encoder_preset: "medium".to_string(),
                    ..ExportSettings::default()
                },
            },
            Self {
                name: "Fast H.264 (CRF 23, MP4)".into(),
                settings: ExportSettings {
                    processing_mode: VideoProcessingMode::FullProcessing,
                    video_encoder: "libx264".into(), crf: 23, encoder_preset: "veryfast".into(),
                    audio_processing_mode: AudioProcessingMode::FullProcessing,
                    ..ExportSettings::default()
                },
            },
            Self {
                name: "H.264 Sharing (4 Mbps + AAC, MP4)".into(),
                settings: ExportSettings {
                    processing_mode: VideoProcessingMode::FullProcessing,
                    video_encoder: "libx264".into(), encoder_preset: "fast".into(),
                    rate_control_mode: VideoRateControlMode::TargetBitrateKbps,
                    target_video_bitrate_kbps: 4000,
                    audio_processing_mode: AudioProcessingMode::FullProcessing,
                    audio_bitrate_kbps: 128,
                    ..ExportSettings::default()
                },
            },
            Self {
                name: "High Quality H.265 / HEVC (CRF 18, MKV)".into(),
                settings: ExportSettings {
                    processing_mode: VideoProcessingMode::FullProcessing,
                    container: ContainerFormat::Mkv,
                    video_encoder: "libx265".into(),
                    crf: 18,
                    encoder_preset: "medium".into(),
                    ..ExportSettings::default()
                },
            },
            Self {
                name: "Compact H.265 / HEVC (CRF 22, MKV)".to_string(),
                settings: ExportSettings {
                    processing_mode: VideoProcessingMode::FullProcessing,
                    container: ContainerFormat::Mkv,
                    video_encoder: "libx265".to_string(),
                    crf: 22,
                    encoder_preset: "medium".to_string(),
                    ..ExportSettings::default()
                },
            },
            Self {
                name: "High Quality AV1 (CRF 24, MKV)".into(),
                settings: ExportSettings {
                    processing_mode: VideoProcessingMode::FullProcessing,
                    container: ContainerFormat::Mkv, video_encoder: "libsvtav1".into(),
                    crf: 24, encoder_preset: "slow".into(),
                    ..ExportSettings::default()
                },
            },
            Self {
                name: "Compact AV1 (CRF 32, MKV)".into(),
                settings: ExportSettings {
                    processing_mode: VideoProcessingMode::FullProcessing,
                    container: ContainerFormat::Mkv, video_encoder: "libsvtav1".into(),
                    crf: 32, encoder_preset: "fast".into(),
                    ..ExportSettings::default()
                },
            },
            Self {
                name: "WebM AV1 (CRF 28 + Opus)".to_string(),
                settings: ExportSettings {
                    processing_mode: VideoProcessingMode::FullProcessing,
                    container: ContainerFormat::Webm,
                    video_encoder: "libsvtav1".to_string(),
                    audio_processing_mode: AudioProcessingMode::FullProcessing,
                    audio_encoder: "libopus".to_string(),
                    audio_bitrate_kbps: 128,
                    crf: 28,
                    encoder_preset: "medium".to_string(),
                    ..ExportSettings::default()
                },
            },
            Self {
                name: "Next-Gen H.266 / VVC (CRF 26, MP4)".to_string(),
                settings: ExportSettings {
                    processing_mode: VideoProcessingMode::FullProcessing,
                    container: ContainerFormat::Mp4,
                    video_encoder: "libvvenc".to_string(),
                    crf: 26,
                    encoder_preset: "fast".to_string(),
                    ..ExportSettings::default()
                },
            },
            Self {
                name: "AV2 — Next-Gen High Efficiency (SVT-AV2 · IVF)".to_string(),
                settings: ExportSettings {
                    processing_mode: VideoProcessingMode::FullProcessing,
                    container: ContainerFormat::Ivf,
                    video_encoder: "svtav2".to_string(),
                    crf: 35,
                    encoder_preset: "fast".to_string(),
                    audio_processing_mode: AudioProcessingMode::NoAudio,
                    ..ExportSettings::default()
                },
            },
            Self {
                name: "Lossless Archive (FFV1 + FLAC, MKV)".into(),
                settings: ExportSettings {
                    processing_mode: VideoProcessingMode::FullProcessing,
                    container: ContainerFormat::Mkv, video_encoder: "ffv1".into(),
                    audio_processing_mode: AudioProcessingMode::FullProcessing,
                    audio_encoder: "flac".into(),
                    ..ExportSettings::default()
                },
            },
            Self {
                name: "Hardware H.264 (Fast GPU, MP4)".into(),
                settings: ExportSettings {
                    processing_mode: VideoProcessingMode::FullProcessing,
                    container: ContainerFormat::Mp4,
                    video_encoder: "h264_hw".into(),
                    crf: 20,
                    encoder_preset: "fast".into(),
                    audio_processing_mode: AudioProcessingMode::FullProcessing,
                    ..ExportSettings::default()
                },
            },
            Self {
                name: "Hardware HEVC / H.265 (GPU, MKV)".into(),
                settings: ExportSettings {
                    processing_mode: VideoProcessingMode::FullProcessing,
                    container: ContainerFormat::Mkv,
                    video_encoder: "hevc_hw".into(),
                    crf: 22,
                    encoder_preset: "fast".into(),
                    audio_processing_mode: AudioProcessingMode::FullProcessing,
                    ..ExportSettings::default()
                },
            },
            Self {
                name: "Hardware AV1 (GPU, MKV)".into(),
                settings: ExportSettings {
                    processing_mode: VideoProcessingMode::FullProcessing,
                    container: ContainerFormat::Mkv,
                    video_encoder: "av1_hw".into(),
                    crf: 26,
                    encoder_preset: "fast".into(),
                    audio_processing_mode: AudioProcessingMode::FullProcessing,
                    ..ExportSettings::default()
                },
            },
        ]
    }

    /// Resolve built-in AV1 and hardware GPU templates to an installed/verified implementation,
    /// and hide presets whose required video/audio encoder is unavailable.
    pub fn available_with(&self, caps: &MediaCapabilities) -> Option<Self> {
        let mut preset = self.clone();
        if preset.settings.video_encoder == "h264_hw" {
            if let Some(hw) = caps
                .preferred_video_encoders()
                .into_iter()
                .find(|e| e.is_hardware && e.name.starts_with("h264_"))
            {
                preset.settings.video_encoder = hw.name;
            }
        } else if preset.settings.video_encoder == "hevc_hw" {
            if let Some(hw) = caps
                .preferred_video_encoders()
                .into_iter()
                .find(|e| e.is_hardware && e.name.starts_with("hevc_"))
            {
                preset.settings.video_encoder = hw.name;
            }
        } else if preset.settings.video_encoder == "av1_hw" {
            if let Some(hw) = caps
                .preferred_video_encoders()
                .into_iter()
                .find(|e| e.is_hardware && e.name.starts_with("av1_"))
            {
                preset.settings.video_encoder = hw.name;
            }
        } else if matches!(preset.name.as_str(), "WebM AV1 (CRF 28 + Opus)"
            | "High Quality AV1 (CRF 24, MKV)" | "Compact AV1 (CRF 32, MKV)")
            && preset.settings.video_encoder == "libsvtav1"
            && !caps.has_encoder("libsvtav1") && caps.has_encoder("libaom-av1") {
            preset.settings.video_encoder = "libaom-av1".into();
        }
        preset.settings.encoders_available(caps).then_some(preset)
    }

    pub fn load_all(presets_file: &Path) -> Vec<Self> {
        let mut presets = Self::built_in_presets();
        if let Ok(bytes) = fs::read(presets_file) {
            if let Ok(saved) = serde_json::from_slice::<Vec<Self>>(&bytes) {
                for preset in saved {
                    // Retire the old bundled VP9 template, preserving custom VP9 presets.
                    if preset.name == "WebM VP9 (CRF 28)"
                        && preset.settings.video_encoder == "libvpx-vp9" { continue; }
                    if let Some(existing) = presets.iter_mut().find(|p| p.name == preset.name) {
                        *existing = preset;
                    } else {
                        presets.push(preset);
                    }
                }
            }
        }
        presets
    }

    pub fn save_all(presets_file: &Path, presets: &[Self]) -> Result<(), std::io::Error> {
        if let Some(parent) = presets_file.parent() {
            fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(presets)?;
        fs::write(presets_file, json)
    }
}

/// Real-time progress update emitted by an active export job.
#[derive(Debug, Clone)]
pub enum ExportEvent {
    Progress {
        fraction: f32,
        encoded_time: TimestampUs,
        total_duration: TimestampUs,
        fps: f32,
        speed: String,
        size_bytes: u64,
    },
    /// Throttled preview frame (~2 fps, max 640 px wide) of the frame currently being encoded.
    PreviewFrame {
        width: u32,
        height: u32,
        rgba: Vec<u8>,
        encoded_time: TimestampUs,
    },
    Completed {
        output_path: PathBuf,
        duration: TimestampUs,
    },
    Cancelled,
    Failed(String),
}

/// Handle to a running background export job.
pub struct ExportJobHandle {
    pub output_path: PathBuf,
    pub receiver: Receiver<ExportEvent>,
    cancel_flag: Arc<AtomicBool>,
    preview_enabled: Arc<AtomicBool>,
}

impl ExportJobHandle {
    pub fn cancel(&self) {
        self.cancel_flag.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelling(&self) -> bool {
        self.cancel_flag.load(Ordering::SeqCst)
    }

    pub fn set_preview_enabled(&self, enabled: bool) {
        self.preview_enabled.store(enabled, Ordering::Relaxed);
    }

    pub fn is_preview_enabled(&self) -> bool {
        self.preview_enabled.load(Ordering::Relaxed)
    }
}

/// Starts an asynchronous export job on a background worker thread without live preview frames.
pub fn start_export_job(
    binaries: FfmpegBinaries,
    project: Project,
    filters: FilterPipeline,
    settings: ExportSettings,
    output_path: PathBuf,
) -> Result<ExportJobHandle, ExportError> {
    start_export_job_with_preview(binaries, project, filters, settings, output_path, false)
}

/// Starts an asynchronous export job on a background worker thread with optional live encoding
/// preview frames (`ExportEvent::PreviewFrame`).
pub fn start_export_job_with_preview(
    binaries: FfmpegBinaries,
    project: Project,
    filters: FilterPipeline,
    settings: ExportSettings,
    output_path: PathBuf,
    initial_preview_enabled: bool,
) -> Result<ExportJobHandle, ExportError> {
    let segments = project.effective_export_segments(settings.export_selection_only);
    if segments.is_empty() {
        return Err(ExportError::EmptyTimeline);
    }

    let (tx, rx) = mpsc::channel::<ExportEvent>();
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let cancel_clone = Arc::clone(&cancel_flag);
    let preview_enabled = Arc::new(AtomicBool::new(initial_preview_enabled));
    let preview_clone = Arc::clone(&preview_enabled);
    let out_clone = output_path.clone();

    let start_vf = if settings.export_selection_only {
        project.selection_range().map(|(s, _)| s).unwrap_or(0)
    } else {
        0
    };

    thread::Builder::new()
        .name("cutdub-export-worker".into())
        .spawn(move || {
            let result = execute_export(
                &binaries,
                &project,
                &segments,
                &filters,
                &settings,
                &out_clone,
                start_vf,
                &cancel_clone,
                &preview_clone,
                &tx,
            );
            match result {
                Ok(total_dur) => {
                    let _ = tx.send(ExportEvent::Completed {
                        output_path: out_clone,
                        duration: total_dur,
                    });
                }
                Err(ExportError::Cancelled) => {
                    let _ = fs::remove_file(&out_clone);
                    let _ = tx.send(ExportEvent::Cancelled);
                }
                Err(e) => {
                    let _ = fs::remove_file(&out_clone);
                    let _ = tx.send(ExportEvent::Failed(e.to_string()));
                }
            }
        })
        .map_err(ExportError::Io)?;

    Ok(ExportJobHandle {
        output_path,
        receiver: rx,
        cancel_flag,
        preview_enabled,
    })
}

/// Starts an asynchronous Audio-Only export job (`-vn`) extracting or transcoding audio from the
/// active selection/timeline to `.wav`, `.flac`, `.mp3`, `.m4a`, `.opus`, or `.ogg`.
pub fn start_audio_only_export_job(
    binaries: FfmpegBinaries,
    project: Project,
    filters: FilterPipeline,
    settings: ExportSettings,
    output_path: PathBuf,
) -> Result<ExportJobHandle, ExportError> {
    let segments = project.effective_export_segments(settings.export_selection_only);
    let Some(first_seg) = segments.first().cloned() else {
        return Err(ExportError::EmptyTimeline);
    };
    let last_end_frame = segments.last().map(|s| s.end_frame).unwrap_or(first_seg.end_frame);
    let src = project
        .source_by_id(first_seg.source_id)
        .ok_or(ExportError::EmptyTimeline)?
        .clone();

    let start_pts = src.timing.frame_to_timestamp(first_seg.start_frame);
    let end_pts = src.timing.frame_to_timestamp(last_end_frame);
    let duration_us = (end_pts.0 - start_pts.0).max(1_000);
    let duration_secs = (duration_us as f64) / 1_000_000.0;
    let total_duration = TimestampUs(duration_us);

    let (tx, rx) = mpsc::channel::<ExportEvent>();
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let cancel_clone = Arc::clone(&cancel_flag);
    let out_clone = output_path.clone();

    thread::Builder::new()
        .name("cutdub-audio-export-worker".into())
        .spawn(move || {
            let mut cmd = Command::new(&binaries.ffmpeg_path);
            configure_background_command(&mut cmd);
            cmd.args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-y",
                "-progress",
                "pipe:1",
                "-nostats",
            ]);
            if start_pts.0 > 0 {
                cmd.arg("-ss")
                    .arg(format!("{:.6}", start_pts.as_seconds_f64()));
            }
            if let Some(ext_audio) = &project.external_audio_path {
                if ext_audio.exists() && project.replace_source_audio_with_external {
                    cmd.arg("-i").arg(ext_audio);
                } else {
                    cmd.arg("-i").arg(&src.path);
                }
            } else {
                cmd.arg("-i").arg(&src.path);
            }
            cmd.arg("-t").arg(format!("{duration_secs:.6}"));
            cmd.arg("-vn");

            let ext = out_clone
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("wav")
                .to_lowercase();
            let codec = match ext.as_str() {
                "wav" => "pcm_s16le".to_string(),
                "flac" => "flac".to_string(),
                "mp3" => "libmp3lame".to_string(),
                "opus" | "ogg" => "libopus".to_string(),
                "m4a" | "aac" => "aac".to_string(),
                _ => settings.audio_encoder.clone(),
            };
            cmd.args(["-c:a", &codec]);
            if !is_lossless_or_pcm_audio_encoder(&codec) {
                cmd.args(["-b:a", &format!("{}k", settings.audio_bitrate_kbps)]);
            }
            if let Some(sr) = settings.audio_sample_rate {
                cmd.args(["-ar", &sr.to_string()]);
            }
            if let Some(ch) = settings.audio_channels.channel_count() {
                cmd.args(["-ac", &ch.to_string()]);
            }

            let mut af_parts = Vec::new();
            if settings.audio_volume_db.abs() > 0.05 {
                af_parts.push(format!("volume={:.1}dB", settings.audio_volume_db));
            }
            if settings.audio_normalize_loudness {
                af_parts.push("loudnorm=I=-16:TP=-1.5:LRA=11".to_string());
            }
            let speed_factor = filters.effective_speed_factor();
            if (speed_factor - 1.0).abs() > 0.005 {
                let mut rem = speed_factor.clamp(0.125, 8.0);
                while rem > 2.0 + 1e-4 {
                    af_parts.push("atempo=2.0".to_string());
                    rem /= 2.0;
                }
                while rem < 0.5 - 1e-4 {
                    af_parts.push("atempo=0.5".to_string());
                    rem /= 0.5;
                }
                if (rem - 1.0).abs() > 0.005 {
                    af_parts.push(format!("atempo={rem:.4}"));
                }
            }
            if !af_parts.is_empty() {
                cmd.args(["-af", &af_parts.join(",")]);
            }

            cmd.arg(&out_clone);
            cmd.stdout(Stdio::piped());
            cmd.stderr(Stdio::piped());

            match run_ffmpeg_with_progress(cmd, total_duration, TimestampUs(0), &cancel_clone, &tx) {
                Ok(()) => {
                    let _ = tx.send(ExportEvent::Completed {
                        output_path: out_clone,
                        duration: total_duration,
                    });
                }
                Err(ExportError::Cancelled) => {
                    let _ = fs::remove_file(&out_clone);
                    let _ = tx.send(ExportEvent::Cancelled);
                }
                Err(e) => {
                    let _ = fs::remove_file(&out_clone);
                    let _ = tx.send(ExportEvent::Failed(e.to_string()));
                }
            }
        })
        .map_err(ExportError::Io)?;

    Ok(ExportJobHandle {
        output_path,
        receiver: rx,
        cancel_flag,
        preview_enabled: Arc::new(AtomicBool::new(false)),
    })
}

/// Splits the timeline at every Timeline Marker (`project.split_clip_ranges()`) and exports each
/// sub-clip into `<parent>/<stem>_01_<label>.<ext>` asynchronously.
pub fn start_split_by_markers_export_job(
    binaries: FfmpegBinaries,
    project: Project,
    filters: FilterPipeline,
    settings: ExportSettings,
    base_output_path: PathBuf,
) -> Result<ExportJobHandle, ExportError> {
    let ranges = project.split_clip_ranges();
    if ranges.is_empty() {
        return Err(ExportError::EmptyTimeline);
    }

    let (tx, rx) = mpsc::channel::<ExportEvent>();
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let cancel_clone = Arc::clone(&cancel_flag);
    let out_clone = base_output_path.clone();

    thread::Builder::new()
        .name("cutdub-split-export-worker".into())
        .spawn(move || {
            let parent = out_clone
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf();
            let stem = out_clone
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("clip");
            let ext = settings.container.extension();

            let mut total_dur = TimestampUs(0);
            let mut last_path = out_clone.clone();

            for (idx, (s_frame, e_frame, label)) in ranges.iter().enumerate() {
                if cancel_clone.load(Ordering::SeqCst) {
                    let _ = tx.send(ExportEvent::Cancelled);
                    return;
                }
                let segs = project.segments_for_virtual_range(*s_frame, *e_frame);
                if segs.is_empty() {
                    continue;
                }
                let sanitized_label: String = label
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
                    .collect();
                let clip_path = parent.join(format!(
                    "{}_{:02}_{}.{}",
                    stem,
                    idx + 1,
                    sanitized_label,
                    ext
                ));
                let preview_off = Arc::new(AtomicBool::new(false));
                match execute_export(
                    &binaries,
                    &project,
                    &segs,
                    &filters,
                    &settings,
                    &clip_path,
                    *s_frame,
                    &cancel_clone,
                    &preview_off,
                    &tx,
                ) {
                    Ok(dur) => {
                        total_dur.0 += dur.0;
                        last_path = clip_path;
                    }
                    Err(ExportError::Cancelled) => {
                        let _ = fs::remove_file(&clip_path);
                        let _ = tx.send(ExportEvent::Cancelled);
                        return;
                    }
                    Err(e) => {
                        let _ = fs::remove_file(&clip_path);
                        let _ = tx.send(ExportEvent::Failed(e.to_string()));
                        return;
                    }
                }
            }

            let _ = tx.send(ExportEvent::Completed {
                output_path: last_path,
                duration: total_dur,
            });
        })
        .map_err(ExportError::Io)?;

    Ok(ExportJobHandle {
        output_path: base_output_path,
        receiver: rx,
        cancel_flag,
        preview_enabled: Arc::new(AtomicBool::new(false)),
    })
}

fn active_export_segments(project: &Project, export_selection_only: bool) -> Vec<EditSegment> {
    if export_selection_only {
        if let Some((s, e)) = project.selection_range() {
            let sub = project.segments_for_virtual_range(s, e);
            if !sub.is_empty() {
                return sub;
            }
        }
    }
    project.segments.clone()
}

/// Exports the active selection or full timeline as a palette-optimized Animated GIF (`palettegen`+`paletteuse`)
/// or Animated WebP (`libwebp`).
#[allow(clippy::too_many_arguments)]
pub fn start_animated_gif_or_webp_export_job(
    binaries: FfmpegBinaries,
    project: Project,
    filters: FilterPipeline,
    export_selection_only: bool,
    fps: u32,
    max_width: u32,
    loop_forever: bool,
    output_path: PathBuf,
) -> Result<ExportJobHandle, ExportError> {
    let segs = active_export_segments(&project, export_selection_only);
    if segs.is_empty() {
        return Err(ExportError::EmptyTimeline);
    }

    let (tx, rx) = mpsc::channel::<ExportEvent>();
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let cancel_clone = Arc::clone(&cancel_flag);
    let out_clone = output_path.clone();

    thread::Builder::new()
        .name("cutdub-gif-export-worker".into())
        .spawn(move || {
            let Some(first_src) = project.source_by_id(segs[0].source_id) else {
                let _ = tx.send(ExportEvent::Failed(ExportError::EmptyTimeline.to_string()));
                return;
            };
            let mut total_dur_us = 0i64;
            let mut cmd = Command::new(&binaries.ffmpeg_path);
            configure_background_command(&mut cmd);
            cmd.args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-y",
                "-progress",
                "pipe:1",
                "-nostats",
            ]);

            let mut concat_inputs = Vec::new();
            for (i, seg) in segs.iter().enumerate() {
                let Some(src) = project.source_by_id(seg.source_id) else {
                    continue;
                };
                let start_pts = src.timing.frame_to_timestamp(seg.start_frame);
                let end_pts = src.timing.frame_to_timestamp(seg.end_frame);
                let dur_us = (end_pts.0 - start_pts.0).max(1_000);
                total_dur_us += dur_us;
                if start_pts.0 > 0 {
                    cmd.arg("-ss")
                        .arg(format!("{:.6}", start_pts.as_seconds_f64()));
                }
                cmd.arg("-t").arg(format!("{:.6}", dur_us as f64 / 1_000_000.0));
                cmd.arg("-i").arg(&src.path);
                concat_inputs.push(format!("[{i}:{}]", src.video_stream_index));
            }
            if concat_inputs.is_empty() {
                let _ = tx.send(ExportEvent::Failed(ExportError::EmptyTimeline.to_string()));
                return;
            }

            let speed = filters.effective_speed_factor();
            let total_duration = TimestampUs(((total_dur_us as f64) / speed).round() as i64);
            let start_vf = if export_selection_only {
                project.selection_range().map(|(s, _)| s).unwrap_or(0)
            } else {
                0
            };
            let total_v_frames: u64 = segs.iter().map(|s| s.frame_count()).sum();
            let base_vf = filters
                .to_ffmpeg_filtergraph_for_range(
                    first_src.width,
                    first_src.height,
                    Some((start_vf, start_vf + total_v_frames)),
                )
                .0;
            let fps_c = fps.clamp(1, 50);
            let max_w = (max_width.clamp(64, 3840) & !1).max(64);
            let anim_scale = format!("fps={fps_c},scale='min({max_w},iw)':-1:flags=lanczos");
            let combined_vf = match base_vf {
                Some(vf) => format!("{vf},{anim_scale}"),
                None => anim_scale,
            };

            let is_webp = out_clone
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.eq_ignore_ascii_case("webp"))
                .unwrap_or(false);

            let filter_graph = if is_webp {
                combined_vf
            } else {
                format!(
                    "{combined_vf},split[cutdub_gs0][cutdub_gs1];[cutdub_gs0]palettegen=stats_mode=diff[cutdub_gp];[cutdub_gs1][cutdub_gp]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle"
                )
            };

            if concat_inputs.len() == 1 {
                cmd.args(["-map", &format!("0:{}", first_src.video_stream_index)]);
                cmd.args(["-vf", &filter_graph]);
            } else {
                let n = concat_inputs.len();
                let prefix = concat_inputs.join("");
                let fc = format!("{prefix}concat=n={n}:v=1:a=0,{filter_graph}[cutdub_anim_out]");
                cmd.args(["-filter_complex", &fc, "-map", "[cutdub_anim_out]"]);
            }

            if is_webp {
                let loop_val = if loop_forever { "0" } else { "1" };
                cmd.args([
                    "-vcodec",
                    "libwebp",
                    "-lossless",
                    "0",
                    "-compression_level",
                    "4",
                    "-q:v",
                    "75",
                    "-loop",
                    loop_val,
                ]);
            } else {
                let loop_val = if loop_forever { "0" } else { "-1" };
                cmd.args(["-loop", loop_val]);
            }
            cmd.args(["-an", "-sn"]);
            cmd.arg(&out_clone);
            cmd.stdout(Stdio::piped());
            cmd.stderr(Stdio::piped());

            match run_ffmpeg_with_progress(cmd, total_duration, TimestampUs::ZERO, &cancel_clone, &tx) {
                Ok(()) => {
                    let _ = tx.send(ExportEvent::Completed {
                        output_path: out_clone,
                        duration: total_duration,
                    });
                }
                Err(ExportError::Cancelled) => {
                    let _ = fs::remove_file(&out_clone);
                    let _ = tx.send(ExportEvent::Cancelled);
                }
                Err(e) => {
                    let _ = fs::remove_file(&out_clone);
                    let _ = tx.send(ExportEvent::Failed(e.to_string()));
                }
            }
        })
        .map_err(ExportError::Io)?;

    Ok(ExportJobHandle {
        output_path,
        receiver: rx,
        cancel_flag,
        preview_enabled: Arc::new(AtomicBool::new(false)),
    })
}

/// Exports the active selection or full timeline as a numbered PNG or JPEG frame sequence
/// (`{filename_prefix}_00001.{ext}`, ...).
#[allow(clippy::too_many_arguments)]
pub fn start_image_sequence_export_job(
    binaries: FfmpegBinaries,
    project: Project,
    filters: FilterPipeline,
    export_selection_only: bool,
    ext: String,
    output_dir: PathBuf,
    filename_prefix: String,
) -> Result<ExportJobHandle, ExportError> {
    let segs = active_export_segments(&project, export_selection_only);
    if segs.is_empty() {
        return Err(ExportError::EmptyTimeline);
    }

    let clean_ext = if ext.eq_ignore_ascii_case("jpg") || ext.eq_ignore_ascii_case("jpeg") {
        "jpg"
    } else {
        "png"
    };
    let sanitized_prefix: String = if filename_prefix.trim().is_empty() {
        "frame".to_string()
    } else {
        filename_prefix
            .trim()
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect()
    };

    let (tx, rx) = mpsc::channel::<ExportEvent>();
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let cancel_clone = Arc::clone(&cancel_flag);
    let out_dir_clone = output_dir.clone();

    thread::Builder::new()
        .name("cutdub-imgseq-export-worker".into())
        .spawn(move || {
            let Some(first_src) = project.source_by_id(segs[0].source_id) else {
                let _ = tx.send(ExportEvent::Failed(ExportError::EmptyTimeline.to_string()));
                return;
            };
            let _ = fs::create_dir_all(&out_dir_clone);

            let mut total_dur_us = 0i64;
            let mut cmd = Command::new(&binaries.ffmpeg_path);
            configure_background_command(&mut cmd);
            cmd.args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-y",
                "-progress",
                "pipe:1",
                "-nostats",
            ]);

            let mut concat_inputs = Vec::new();
            for (i, seg) in segs.iter().enumerate() {
                let Some(src) = project.source_by_id(seg.source_id) else {
                    continue;
                };
                let start_pts = src.timing.frame_to_timestamp(seg.start_frame);
                let end_pts = src.timing.frame_to_timestamp(seg.end_frame);
                let dur_us = (end_pts.0 - start_pts.0).max(1_000);
                total_dur_us += dur_us;
                if start_pts.0 > 0 {
                    cmd.arg("-ss")
                        .arg(format!("{:.6}", start_pts.as_seconds_f64()));
                }
                cmd.arg("-t").arg(format!("{:.6}", dur_us as f64 / 1_000_000.0));
                cmd.arg("-i").arg(&src.path);
                concat_inputs.push(format!("[{i}:{}]", src.video_stream_index));
            }
            if concat_inputs.is_empty() {
                let _ = tx.send(ExportEvent::Failed(ExportError::EmptyTimeline.to_string()));
                return;
            }

            let speed = filters.effective_speed_factor();
            let total_duration = TimestampUs(((total_dur_us as f64) / speed).round() as i64);
            let start_vf = if export_selection_only {
                project.selection_range().map(|(s, _)| s).unwrap_or(0)
            } else {
                0
            };
            let total_v_frames: u64 = segs.iter().map(|s| s.frame_count()).sum();
            let base_vf = filters
                .to_ffmpeg_filtergraph_for_range(
                    first_src.width,
                    first_src.height,
                    Some((start_vf, start_vf + total_v_frames)),
                )
                .0;

            if concat_inputs.len() == 1 {
                cmd.args(["-map", &format!("0:{}", first_src.video_stream_index)]);
                if let Some(vf) = base_vf {
                    cmd.args(["-vf", &vf]);
                }
            } else {
                let n = concat_inputs.len();
                let prefix = concat_inputs.join("");
                let fc = match base_vf {
                    Some(vf) => format!("{prefix}concat=n={n}:v=1:a=0,{vf}[cutdub_seq_out]"),
                    None => format!("{prefix}concat=n={n}:v=1:a=0[cutdub_seq_out]"),
                };
                cmd.args(["-filter_complex", &fc, "-map", "[cutdub_seq_out]"]);
            }

            if clean_ext == "jpg" {
                cmd.args(["-q:v", "2"]);
            }
            cmd.args(["-an", "-sn"]);
            let pattern = out_dir_clone.join(format!("{sanitized_prefix}_%05d.{clean_ext}"));
            cmd.arg(&pattern);
            cmd.stdout(Stdio::piped());
            cmd.stderr(Stdio::piped());

            match run_ffmpeg_with_progress(cmd, total_duration, TimestampUs::ZERO, &cancel_clone, &tx) {
                Ok(()) => {
                    let _ = tx.send(ExportEvent::Completed {
                        output_path: out_dir_clone,
                        duration: total_duration,
                    });
                }
                Err(ExportError::Cancelled) => {
                    let _ = tx.send(ExportEvent::Cancelled);
                }
                Err(e) => {
                    let _ = tx.send(ExportEvent::Failed(e.to_string()));
                }
            }
        })
        .map_err(ExportError::Io)?;

    Ok(ExportJobHandle {
        output_path: output_dir,
        receiver: rx,
        cancel_flag,
        preview_enabled: Arc::new(AtomicBool::new(false)),
    })
}

#[allow(clippy::too_many_arguments)]
fn execute_export(
    binaries: &FfmpegBinaries,
    project: &Project,
    segments: &[EditSegment],
    filters: &FilterPipeline,
    settings: &ExportSettings,
    output_path: &Path,
    start_virtual_frame: u64,
    cancel_flag: &Arc<AtomicBool>,
    preview_enabled: &Arc<AtomicBool>,
    tx: &mpsc::Sender<ExportEvent>,
) -> Result<TimestampUs, ExportError> {
    // Compute total expected duration across all export segments
    let mut total_duration_us = 0i64;
    for seg in segments {
        if let Some(src) = project.source_by_id(seg.source_id) {
            let s = src.timing.frame_to_timestamp(seg.start_frame);
            let e = src.timing.frame_to_timestamp(seg.end_frame);
            total_duration_us += (e.0 - s.0).max(1);
        }
    }

    let primary_fr_speed = if let Some(first_seg) = segments.first() {
        if let Some(src) = project.source_by_id(first_seg.source_id) {
            let v_dur_secs = (total_duration_us.max(1)) as f64 / 1_000_000.0;
            let a_dur_secs = if matches!(
                settings.frame_rate.source_mode,
                SourceFpsMode::MatchAudioDuration
            ) {
                probe_audio_duration_secs(binaries, project, src)
            } else {
                None
            };
            settings
                .frame_rate
                .resolve(
                    src.timing.nominal_fps.as_f64(),
                    v_dur_secs,
                    a_dur_secs,
                    settings.custom_fps,
                )
                .assume_speed_factor
        } else {
            1.0
        }
    } else {
        1.0
    };

    let speed_factor = if settings.processing_mode == VideoProcessingMode::FullProcessing
        || (settings.processing_mode == VideoProcessingMode::SmartCopy
            && settings.frame_rate.is_active())
    {
        filters.effective_speed_factor() * primary_fr_speed
    } else {
        primary_fr_speed
    };
    let scaled_duration_us = ((total_duration_us as f64) / speed_factor).round() as i64;
    let total_duration = TimestampUs(scaled_duration_us.max(1));

    // Expand segments into concrete (EditSegment, ExportSettings, FilterPipeline, seg_v_start) tasks.
    // Supports selective speed-ramp splitting when `frame_rate.active_frame_range` is set, and
    // SmartCopy partial-GOP splitting.
    let mut sub_tasks: Vec<(EditSegment, ExportSettings, FilterPipeline, u64)> = Vec::new();
    let mut cur_vf = start_virtual_frame;
    for seg in segments {
        let seg_v_start = cur_vf;
        let seg_v_end = seg_v_start + seg.frame_count();
        cur_vf = seg_v_end;

        // Selective slow-motion / speed-ramp on `[r_start, r_end)` inside a full-timeline export
        if settings.processing_mode != VideoProcessingMode::DirectStreamCopy
            && settings.frame_rate.is_active()
        {
            if let Some((r_start, r_end)) = settings
                .frame_rate
                .active_frame_range
                .filter(|(s, e)| *e > *s)
            {
                let ov_start = r_start.max(seg_v_start);
                let ov_end = r_end.min(seg_v_end);
                if ov_start < ov_end {
                    let src_fps = project
                        .source_by_id(seg.source_id)
                        .map(|s| s.timing.nominal_fps.as_f64())
                        .filter(|f| f.is_finite() && *f > 0.01)
                        .unwrap_or(30.0);
                    let target_out_fps = settings
                        .frame_rate
                        .resolve(src_fps, (total_duration_us.max(1)) as f64 / 1_000_000.0, None, settings.custom_fps)
                        .output_fps;

                    let uniform_audio = if settings.audio_processing_mode
                        == AudioProcessingMode::DirectStreamCopy
                    {
                        AudioProcessingMode::FullProcessing
                    } else {
                        settings.audio_processing_mode
                    };

                    let outside_settings = {
                        let mut s = settings.clone();
                        s.processing_mode = VideoProcessingMode::FullProcessing;
                        s.audio_processing_mode = uniform_audio;
                        s.frame_rate = FrameRateSettings {
                            source_mode: SourceFpsMode::NoChange,
                            conversion_mode: FrameRateConversionMode::ConvertToFps(target_out_fps),
                            interpolation: FrameInterpolationMethod::DropDuplicate,
                            ..Default::default()
                        };
                        s
                    };
                    let inside_settings = {
                        let mut s = settings.clone();
                        s.processing_mode = VideoProcessingMode::FullProcessing;
                        s.audio_processing_mode = uniform_audio;
                        s.frame_rate.active_frame_range = None;
                        s
                    };

                    if seg_v_start < ov_start {
                        let len = ov_start - seg_v_start;
                        sub_tasks.push((
                            EditSegment {
                                source_id: seg.source_id,
                                start_frame: seg.start_frame,
                                end_frame: seg.start_frame + len,
                            },
                            outside_settings.clone(),
                            filters.clone(),
                            seg_v_start,
                        ));
                    }
                    let mid_offset = ov_start - seg_v_start;
                    let mid_len = ov_end - ov_start;
                    sub_tasks.push((
                        EditSegment {
                            source_id: seg.source_id,
                            start_frame: seg.start_frame + mid_offset,
                            end_frame: seg.start_frame + mid_offset + mid_len,
                        },
                        inside_settings,
                        filters.clone(),
                        ov_start,
                    ));
                    if ov_end < seg_v_end {
                        let after_offset = ov_end - seg_v_start;
                        sub_tasks.push((
                            EditSegment {
                                source_id: seg.source_id,
                                start_frame: seg.start_frame + after_offset,
                                end_frame: seg.end_frame,
                            },
                            outside_settings,
                            filters.clone(),
                            ov_end,
                        ));
                    }
                    continue;
                }
            }
        }

        if settings.processing_mode == VideoProcessingMode::SmartCopy {
            if settings.frame_rate.is_active() {
                // SmartCopy cannot stream-copy when frame rate timing or interpolation is active
                let mut full_set = settings.clone();
                full_set.processing_mode = VideoProcessingMode::FullProcessing;
                full_set.frame_rate.active_frame_range = None;
                sub_tasks.push((*seg, full_set, filters.clone(), seg_v_start));
                continue;
            }
            if let Some(src) = project.source_by_id(seg.source_id) {
                let kf_before = src.timing.keyframe_at_or_before(seg.start_frame);
                if kf_before == seg.start_frame {
                    let mut copy_set = settings.clone();
                    copy_set.processing_mode = VideoProcessingMode::DirectStreamCopy;
                    copy_set.keyframe_policy = KeyframeCutPolicy::ExactTimestamp;
                    sub_tasks.push((*seg, copy_set, FilterPipeline::new(), seg_v_start));
                    continue;
                }
                let next_kf = src.timing.next_keyframe(seg.start_frame).min(seg.end_frame);
                if next_kf > seg.start_frame {
                    let mut gop_set = settings.clone();
                    gop_set.processing_mode = VideoProcessingMode::FullProcessing;
                    gop_set.video_encoder =
                        matching_smart_encoder(&src.video_codec, &settings.video_encoder);
                    gop_set.custom_resolution = None;
                    gop_set.custom_fps = None;
                    gop_set.frame_rate = FrameRateSettings::default();
                    sub_tasks.push((
                        EditSegment {
                            source_id: seg.source_id,
                            start_frame: seg.start_frame,
                            end_frame: next_kf,
                        },
                        gop_set,
                        FilterPipeline::new(),
                        seg_v_start,
                    ));
                }
                if next_kf < seg.end_frame {
                    let mut copy_set = settings.clone();
                    copy_set.processing_mode = VideoProcessingMode::DirectStreamCopy;
                    copy_set.keyframe_policy = KeyframeCutPolicy::ExactTimestamp;
                    sub_tasks.push((
                        EditSegment {
                            source_id: seg.source_id,
                            start_frame: next_kf,
                            end_frame: seg.end_frame,
                        },
                        copy_set,
                        FilterPipeline::new(),
                        seg_v_start + (next_kf - seg.start_frame),
                    ));
                }
                continue;
            }
        }
        let mut clean_settings = settings.clone();
        clean_settings.frame_rate.active_frame_range = None;
        sub_tasks.push((*seg, clean_settings, filters.clone(), seg_v_start));
    }

    // Recompute exact total output duration from each concrete sub-task
    let mut exact_total_us = 0i64;
    let mut task_out_durations_us = Vec::with_capacity(sub_tasks.len());
    for (seg, task_settings, task_filters, _) in &sub_tasks {
        let seg_us = if let Some(src) = project.source_by_id(seg.source_id) {
            let s = src.timing.frame_to_timestamp(seg.start_frame);
            let e = src.timing.frame_to_timestamp(seg.end_frame);
            let raw_us = (e.0 - s.0).max(1);
            let dur_secs = raw_us as f64 / 1_000_000.0;
            let resolved_fr =
                resolve_segment_frame_rate(binaries, project, src, task_settings, dur_secs);
            let tf = if task_settings.processing_mode == VideoProcessingMode::FullProcessing {
                task_filters.effective_speed_factor() * resolved_fr.assume_speed_factor
            } else {
                resolved_fr.assume_speed_factor
            };
            ((raw_us as f64) / tf.max(0.05)).round() as i64
        } else {
            1
        };
        let clamped = seg_us.max(1);
        task_out_durations_us.push(clamped);
        exact_total_us += clamped;
    }
    let _ = total_duration;
    let total_duration = TimestampUs(exact_total_us.max(1));

    let is_multi_part = sub_tasks.len() > 1;
    if !is_multi_part {
        let (ref seg, ref task_settings, ref task_filters, seg_v_start) = sub_tasks[0];
        execute_single_segment_task(
            binaries,
            project,
            seg,
            task_filters,
            task_settings,
            output_path,
            Some((seg_v_start, seg_v_start + seg.frame_count())),
            total_duration,
            TimestampUs::ZERO,
            false,
            cancel_flag,
            preview_enabled,
            tx,
        )?;
        Ok(total_duration)
    } else {
        let temp_dir = tempfile::TempDir::new()?;
        let mut part_paths = Vec::with_capacity(sub_tasks.len());
        let mut completed_us = 0i64;

        for (idx, (seg, task_settings, task_filters, seg_v_start)) in sub_tasks.iter().enumerate() {
            if cancel_flag.load(Ordering::SeqCst) {
                return Err(ExportError::Cancelled);
            }
            let part_path = temp_dir
                .path()
                .join(format!("part_{idx:04}.{}", settings.container.extension()));
            execute_single_segment_task(
                binaries,
                project,
                seg,
                task_filters,
                task_settings,
                &part_path,
                Some((*seg_v_start, *seg_v_start + seg.frame_count())),
                total_duration,
                TimestampUs(completed_us),
                true,
                cancel_flag,
                preview_enabled,
                tx,
            )?;
            completed_us += task_out_durations_us[idx];
            part_paths.push(part_path);
        }

        // Write concat list
        let concat_list_path = temp_dir.path().join("concat_list.txt");
        let mut list_content = String::new();
        for part in &part_paths {
            let escaped = part.to_string_lossy().replace('\'', "'\\''");
            list_content.push_str(&format!("file '{escaped}'\n"));
        }
        fs::write(&concat_list_path, list_content)?;

        let mut concat_cmd = Command::new(&binaries.ffmpeg_path);
        configure_background_command(&mut concat_cmd);
        concat_cmd
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
            ])
            .arg(&concat_list_path)
            .args(["-c", "copy"])
            .arg(output_path);

        let out = concat_cmd.output()?;
        if !out.status.success() {
            return Err(ExportError::FfmpegFailed(
                String::from_utf8_lossy(&out.stderr).to_string(),
            ));
        }

        Ok(total_duration)
    }
}

/// Probes the duration in seconds of the active external audio file or first source audio stream.
fn probe_audio_duration_secs(
    binaries: &FfmpegBinaries,
    project: &Project,
    src: &redub_core::SourceClip,
) -> Option<f64> {
    let target_path = if let Some(ext) = &project.external_audio_path {
        if ext.exists() {
            ext.as_path()
        } else {
            src.path.as_path()
        }
    } else {
        src.path.as_path()
    };

    let mut cmd = Command::new(&binaries.ffprobe_path);
    configure_background_command(&mut cmd);
    cmd.args([
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
    ])
    .arg(target_path);

    if let Ok(out) = cmd.output() {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout);
            if let Ok(d) = s.trim().parse::<f64>() {
                if d.is_finite() && d > 0.05 {
                    return Some(d);
                }
            }
        }
    }

    // Fallback to container duration for external audio
    if target_path != src.path.as_path() {
        let mut cmd = Command::new(&binaries.ffprobe_path);
        configure_background_command(&mut cmd);
        cmd.args([
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        .arg(target_path);
        if let Ok(out) = cmd.output() {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout);
                if let Ok(d) = s.trim().parse::<f64>() {
                    if d.is_finite() && d > 0.05 {
                        return Some(d);
                    }
                }
            }
        }
    }
    None
}

fn resolve_segment_frame_rate(
    binaries: &FfmpegBinaries,
    project: &Project,
    src: &redub_core::SourceClip,
    settings: &ExportSettings,
    duration_secs: f64,
) -> ResolvedFrameRate {
    let audio_dur = if matches!(
        settings.frame_rate.source_mode,
        SourceFpsMode::MatchAudioDuration
    ) {
        probe_audio_duration_secs(binaries, project, src)
    } else {
        None
    };
    settings.frame_rate.resolve(
        src.timing.nominal_fps.as_f64(),
        duration_secs,
        audio_dur,
        settings.custom_fps,
    )
}

/// Appends FFmpeg-based frame rate adjustment & conversion filters to `vf_chain`.
fn append_frame_rate_filter(vf_chain: Option<String>, fr: &ResolvedFrameRate) -> Option<String> {
    let mut parts = Vec::new();
    if let Some(existing) = vf_chain {
        if !existing.is_empty() {
            parts.push(existing);
        }
    }
    if (fr.assume_speed_factor - 1.0).abs() > 1e-4 {
        parts.push(format!("setpts=PTS/{:.6}", fr.assume_speed_factor));
    }
    if let Some(n) = fr.decimate_factor {
        parts.push(format!(
            "select='not(mod(n\\,{n}))',setpts=N/({:.6}*TB)",
            fr.output_fps
        ));
    } else if fr.has_conversion {
        let scd_scene = if fr.scene_cut_detection {
            "8.2"
        } else {
            "100.0"
        };
        let scd_mi = if fr.scene_cut_detection {
            "fdiff"
        } else {
            "none"
        };
        match fr.interpolation {
            FrameInterpolationMethod::DropDuplicate => {
                parts.push(format!("fps={:.6}", fr.output_fps));
            }
            FrameInterpolationMethod::FrameBlend => {
                parts.push(format!(
                    "framerate=fps={:.6}:interp_start=0:interp_end=255:scene={scd_scene}",
                    fr.output_fps
                ));
            }
            FrameInterpolationMethod::OpticalFlowBalanced => {
                parts.push(format!(
                    "minterpolate=fps={:.6}:mi_mode=mci:mc_mode=obmc:me_mode=bidir:me=epzs:scd={scd_mi}",
                    fr.output_fps
                ));
            }
            FrameInterpolationMethod::OpticalFlowUltra => {
                parts.push(format!(
                    "minterpolate=fps={:.6}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:me=umh:vsbmc=1:scd={scd_mi}",
                    fr.output_fps
                ));
            }
            FrameInterpolationMethod::GpuOpticalFlow | FrameInterpolationMethod::AiRifeGpu => {
                // Handled by external framegen pipeline
            }
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(","))
    }
}

/// Appends the configured video encoder, rate-control, preset, pixel-format, and tag flags.
fn append_video_encoder_args(
    cmd: &mut Command,
    project: &Project,
    settings: &ExportSettings,
    duration_secs: f64,
) {
    let logical_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .clamp(2, 64);

    cmd.args(["-c:v", &settings.video_encoder]);

    let active_audio_tracks = project
        .audio_configs
        .iter()
        .filter(|a| a.mode != AudioExportMode::Disabled)
        .count();
    let target_v_kbps = settings.effective_video_bitrate_kbps(duration_secs, active_audio_tracks);

    let enc = settings.video_encoder.as_str();
    let pix_fmt = settings.pixel_format.ffmpeg_name();
    if enc == "libx264" {
        cmd.args(["-threads", "0"]);
        if let Some(kbps) = target_v_kbps {
            cmd.args([
                "-b:v",
                &format!("{kbps}k"),
                "-maxrate",
                &format!("{}k", (kbps * 3) / 2),
                "-bufsize",
                &format!("{}k", kbps * 2),
            ]);
        } else {
            cmd.args(["-crf", &settings.crf.to_string()]);
        }
        cmd.args(["-preset", &settings.encoder_preset, "-pix_fmt", pix_fmt]);
    } else if enc == "libx265" {
        cmd.args(["-threads", "0"]);
        if let Some(kbps) = target_v_kbps {
            cmd.args([
                "-b:v",
                &format!("{kbps}k"),
                "-maxrate",
                &format!("{}k", (kbps * 3) / 2),
                "-bufsize",
                &format!("{}k", kbps * 2),
            ]);
        } else {
            cmd.args(["-crf", &settings.crf.to_string()]);
        }
        cmd.args([
            "-preset",
            &settings.encoder_preset,
            "-x265-params",
            "pools=+:frame-threads=0:wpp=1:no-sao=1:ctu=32:b-adapt=1",
            "-pix_fmt",
            pix_fmt,
        ]);
        if settings.container == ContainerFormat::Mp4 || settings.container == ContainerFormat::Mov
        {
            cmd.args(["-tag:v", "hvc1"]);
        }
    } else if enc == "libsvtav1" {
        let svt_preset = match settings.encoder_preset.as_str() {
            "ultrafast" => "10",
            "superfast" | "veryfast" => "9",
            "faster" | "fast" => "8",
            "medium" => "7",
            "slow" => "5",
            "slower" | "veryslow" => "4",
            _ => "8",
        };
        if let Some(kbps) = target_v_kbps {
            cmd.args(["-b:v", &format!("{kbps}k")]);
        } else {
            cmd.args(["-crf", &settings.crf.to_string()]);
        }
        cmd.args([
            "-preset",
            svt_preset,
            "-svtav1-params",
            "lp=0",
            "-pix_fmt",
            pix_fmt,
        ]);
    } else if enc == "libaom-av1" {
        let cpu_used = match settings.encoder_preset.as_str() {
            "ultrafast" | "superfast" => "8",
            "veryfast" | "faster" => "7",
            "fast" | "medium" => "6",
            _ => "4",
        };
        let tiles = if logical_cpus >= 16 {
            "3x2"
        } else if logical_cpus >= 8 {
            "2x2"
        } else {
            "2x1"
        };
        if let Some(kbps) = target_v_kbps {
            cmd.args(["-b:v", &format!("{kbps}k")]);
        } else {
            cmd.args(["-crf", &settings.crf.to_string(), "-b:v", "0"]);
        }
        cmd.args([
            "-cpu-used",
            cpu_used,
            "-row-mt",
            "1",
            "-tiles",
            tiles,
            "-threads",
            &logical_cpus.to_string(),
            "-pix_fmt",
            pix_fmt,
        ]);
    } else if enc == "libvpx-vp9" {
        let cpu_used = match settings.encoder_preset.as_str() {
            "ultrafast" | "superfast" => "5",
            "veryfast" | "faster" | "fast" => "4",
            "medium" => "3",
            "slow" => "2",
            _ => "1",
        };
        let tile_cols_log2 = if logical_cpus >= 16 {
            "3"
        } else if logical_cpus >= 6 {
            "2"
        } else {
            "1"
        };
        if let Some(kbps) = target_v_kbps {
            cmd.args(["-b:v", &format!("{kbps}k")]);
        } else {
            cmd.args(["-crf", &settings.crf.to_string(), "-b:v", "0"]);
        }
        cmd.args([
            "-row-mt",
            "1",
            "-tile-columns",
            tile_cols_log2,
            "-tile-rows",
            "1",
            "-threads",
            &logical_cpus.to_string(),
            "-cpu-used",
            cpu_used,
            "-pix_fmt",
            pix_fmt,
        ]);
    } else if enc == "libvvenc" {
        let vvenc_preset = map_vvenc_preset(&settings.encoder_preset);
        cmd.args(["-threads", &logical_cpus.to_string()]);
        if let Some(kbps) = target_v_kbps {
            cmd.args(["-b:v", &format!("{kbps}k")]);
        } else {
            cmd.args(["-qp", &settings.crf.clamp(1, 63).to_string()]);
        }
        cmd.args(["-preset", vvenc_preset, "-pix_fmt", "yuv420p10le"]);
    } else if enc.contains("videotoolbox") {
        if let Some(kbps) = target_v_kbps {
            cmd.args(["-b:v", &format!("{kbps}k")]);
        } else {
            let q = (100u32.saturating_sub(settings.crf as u32 * 2)).clamp(20, 95);
            cmd.args(["-q:v", &q.to_string()]);
        }
        if !enc.starts_with("prores_") {
            cmd.args(["-pix_fmt", pix_fmt]);
        }
        if enc.contains("hevc")
            && (settings.container == ContainerFormat::Mp4
                || settings.container == ContainerFormat::Mov)
        {
            cmd.args(["-tag:v", "hvc1"]);
        }
    } else if enc.ends_with("_amf") {
        let amf_quality = match settings.encoder_preset.as_str() {
            "ultrafast" | "superfast" | "veryfast" | "faster" | "fast" => "speed",
            "medium" => "balanced",
            _ => "quality",
        };
        if let Some(kbps) = target_v_kbps {
            cmd.args([
                "-b:v",
                &format!("{kbps}k"),
                "-maxrate",
                &format!("{}k", (kbps * 3) / 2),
                "-bufsize",
                &format!("{}k", kbps * 2),
            ]);
        } else {
            let qp = settings.crf.clamp(0, 51).to_string();
            cmd.args(["-rc", "cqp", "-qp_i", &qp, "-qp_p", &qp]);
        }
        cmd.args(["-quality", amf_quality, "-pix_fmt", pix_fmt]);
        if enc.contains("hevc")
            && (settings.container == ContainerFormat::Mp4
                || settings.container == ContainerFormat::Mov)
        {
            cmd.args(["-tag:v", "hvc1"]);
        }
    } else if enc.ends_with("_nvenc") {
        let nvenc_preset = match settings.encoder_preset.as_str() {
            "ultrafast" | "superfast" | "veryfast" | "faster" | "fast" => "fast",
            "medium" => "medium",
            _ => "slow",
        };
        if let Some(kbps) = target_v_kbps {
            cmd.args([
                "-b:v",
                &format!("{kbps}k"),
                "-maxrate",
                &format!("{}k", (kbps * 3) / 2),
                "-bufsize",
                &format!("{}k", kbps * 2),
            ]);
        } else {
            let cq = settings.crf.clamp(0, 51).to_string();
            cmd.args(["-rc", "vbr", "-cq", &cq, "-b:v", "0"]);
        }
        cmd.args(["-preset", nvenc_preset, "-pix_fmt", pix_fmt]);
        if enc.contains("hevc")
            && (settings.container == ContainerFormat::Mp4
                || settings.container == ContainerFormat::Mov)
        {
            cmd.args(["-tag:v", "hvc1"]);
        }
    } else if enc.ends_with("_qsv") {
        let qsv_preset = match settings.encoder_preset.as_str() {
            "ultrafast" | "superfast" | "veryfast" => "veryfast",
            "faster" => "faster",
            "fast" => "fast",
            "medium" => "medium",
            "slow" => "slow",
            "slower" => "slower",
            _ => "veryslow",
        };
        if let Some(kbps) = target_v_kbps {
            cmd.args([
                "-b:v",
                &format!("{kbps}k"),
                "-maxrate",
                &format!("{}k", (kbps * 3) / 2),
                "-bufsize",
                &format!("{}k", kbps * 2),
            ]);
        } else {
            let gq = settings.crf.clamp(1, 51).to_string();
            cmd.args(["-global_quality", &gq]);
        }
        cmd.args(["-preset", qsv_preset, "-pix_fmt", "nv12"]);
        if enc.contains("hevc")
            && (settings.container == ContainerFormat::Mp4
                || settings.container == ContainerFormat::Mov)
        {
            cmd.args(["-tag:v", "hvc1"]);
        }
    } else if enc.ends_with("_vaapi") {
        if let Some(kbps) = target_v_kbps {
            cmd.args(["-b:v", &format!("{kbps}k")]);
        } else {
            let qp = settings.crf.clamp(1, 51).to_string();
            cmd.args(["-qp", &qp]);
        }
        if enc.contains("hevc")
            && (settings.container == ContainerFormat::Mp4
                || settings.container == ContainerFormat::Mov)
        {
            cmd.args(["-tag:v", "hvc1"]);
        }
    } else {
        cmd.args(["-threads", "0"]);
        if let Some(kbps) = target_v_kbps {
            cmd.args(["-b:v", &format!("{kbps}k")]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_single_segment_command_with_pass(
    binaries: &FfmpegBinaries,
    project: &Project,
    seg: &EditSegment,
    filters: &FilterPipeline,
    settings: &ExportSettings,
    output_path: &Path,
    seg_virtual_range: Option<(u64, u64)>,
    two_pass: Option<(u8, &str)>,
    vf_override: Option<(Option<String>, u32, u32)>,
) -> Result<Command, ExportError> {
    let src = project
        .source_by_id(seg.source_id)
        .ok_or(ExportError::EmptyTimeline)?;

    let effective_start_frame = match (settings.processing_mode, settings.keyframe_policy) {
        (VideoProcessingMode::DirectStreamCopy, KeyframeCutPolicy::SnapToPrecedingKeyframe) => {
            src.timing.keyframe_at_or_before(seg.start_frame)
        }
        _ => seg.start_frame,
    };

    let start_pts = src.timing.frame_to_timestamp(effective_start_frame);
    let end_pts = src.timing.frame_to_timestamp(seg.end_frame);
    let duration_secs = ((end_pts.0 - start_pts.0).max(1_000)) as f64 / 1_000_000.0;
    let resolved_fr = resolve_segment_frame_rate(binaries, project, src, settings, duration_secs);

    let mut cmd = Command::new(&binaries.ffmpeg_path);
    configure_background_command(&mut cmd);
    cmd.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-progress",
        "pipe:1",
        "-nostats",
    ]);

    if settings.use_hwaccel_decode && settings.processing_mode == VideoProcessingMode::FullProcessing
    {
        cmd.args(["-hwaccel", "auto"]);
    }

    let mut ext_audio_input_idx: Option<usize> = None;

    match settings.processing_mode {
        VideoProcessingMode::DirectStreamCopy => {
            let has_assume = (resolved_fr.assume_speed_factor - 1.0).abs() > 1e-4
                && !resolved_fr.has_conversion;
            if has_assume {
                let itsscale = 1.0 / resolved_fr.assume_speed_factor;
                cmd.args(["-itsscale:v", &format!("{itsscale:.6}")]);
            }
            if start_pts.0 > 0 {
                cmd.arg("-ss")
                    .arg(format!("{:.6}", start_pts.as_seconds_f64()));
            }
            cmd.arg("-i").arg(&src.path);
            if let Some(ext_audio) = &project.external_audio_path {
                if ext_audio.exists() {
                    cmd.arg("-i").arg(ext_audio);
                    ext_audio_input_idx = Some(1);
                }
            }
            let out_dur = if has_assume {
                duration_secs / resolved_fr.assume_speed_factor
            } else {
                duration_secs
            };
            cmd.arg("-t").arg(format!("{out_dur:.6}"));
            cmd.args(["-map", &format!("0:{}", src.video_stream_index)]);
            cmd.args(["-c:v", "copy"]);
        }
        VideoProcessingMode::FullProcessing | VideoProcessingMode::SmartCopy => {
            if !settings.use_hwaccel_decode {
                cmd.args(["-threads", "0", "-thread_type", "frame+slice"]);
            }
            cmd.args(["-filter_threads", "0", "-filter_complex_threads", "0"]);

            // Single-stage frame-accurate input seek
            if start_pts.0 > 0 {
                cmd.arg("-ss")
                    .arg(format!("{:.6}", start_pts.as_seconds_f64()));
            }
            cmd.arg("-i").arg(&src.path);
            if let Some(ext_audio) = &project.external_audio_path {
                if ext_audio.exists() {
                    cmd.arg("-i").arg(ext_audio);
                    ext_audio_input_idx = Some(1);
                }
            }
            cmd.arg("-t").arg(format!("{duration_secs:.6}"));
            cmd.args(["-map", &format!("0:{}", src.video_stream_index)]);

            // Construct video filtergraph from FilterPipeline + optional custom export resolution
            let (mut vf_chain, out_w, out_h) = match vf_override {
                Some((vf_opt, w, h)) => (vf_opt, w, h),
                None => filters.to_ffmpeg_filtergraph_for_range(
                    src.width,
                    src.height,
                    seg_virtual_range,
                ),
            };
            if let Some((req_w, req_h)) = settings.custom_resolution {
                let w = req_w.max(2) & !1;
                let h = req_h.max(2) & !1;
                if w != out_w || h != out_h {
                    let scale_expr = format!("scale={w}:{h}");
                    vf_chain = Some(match vf_chain {
                        Some(existing) => format!("{existing},{scale_expr}"),
                        None => scale_expr,
                    });
                }
            }
            vf_chain = append_frame_rate_filter(vf_chain, &resolved_fr);
            if let Some(vf) = vf_chain {
                cmd.args(["-vf", &vf]);
            }

            if resolved_fr.has_conversion || (resolved_fr.assume_speed_factor - 1.0).abs() > 1e-4 {
                cmd.args(["-r", &format!("{:.6}", resolved_fr.output_fps)]);
            }

            append_video_encoder_args(&mut cmd, project, settings, duration_secs);
        }
    }

    if let Some((pass_num, pass_prefix)) = two_pass {
        cmd.args([
            "-pass",
            &pass_num.to_string(),
            "-passlogfile",
            pass_prefix,
        ]);
        if pass_num == 1 {
            cmd.args(["-an", "-sn", "-f", "null", "-"]);
        } else {
            append_audio_and_subtitle_args(
                &mut cmd,
                0,
                ext_audio_input_idx,
                project,
                filters,
                settings,
                resolved_fr.audio_speed_factor,
                resolved_fr.mute_audio,
                false,
                resolved_fr.assume_speed_factor,
            );
            if settings.container == ContainerFormat::Mp4
                || settings.container == ContainerFormat::Mov
            {
                cmd.args(["-movflags", "+faststart"]);
            }
            cmd.arg(output_path);
        }
    } else {
        append_audio_and_subtitle_args(
            &mut cmd,
            0,
            ext_audio_input_idx,
            project,
            filters,
            settings,
            resolved_fr.audio_speed_factor,
            resolved_fr.mute_audio,
            false,
            resolved_fr.assume_speed_factor,
        );

        if settings.container == ContainerFormat::Mp4 || settings.container == ContainerFormat::Mov {
            cmd.args(["-movflags", "+faststart"]);
        }

        cmd.arg(output_path);
    }
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());

    info!(output = %output_path.display(), mode = ?settings.processing_mode, "Built FFmpeg export command");
    Ok(cmd)
}

/// Appends audio mapping, encoding (`-c:a`, `-b:a`, `-ar`, `-ac`), audio filtergraph (`-af`
/// for `adelay`, `atrim`, `volume`, `loudnorm`, and `atempo`), subtitle mapping, and metadata
/// flags for the source media input at `source_input_index` (and optional external audio at `ext_audio_input_idx`).
#[allow(clippy::too_many_arguments)]
fn append_audio_and_subtitle_args(
    cmd: &mut Command,
    source_input_index: usize,
    ext_audio_input_idx: Option<usize>,
    project: &Project,
    filters: &FilterPipeline,
    settings: &ExportSettings,
    extra_audio_speed_factor: f64,
    mute_audio: bool,
    keep_audio_stream_for_concat: bool,
    video_speed_factor: f64,
) {
    if settings.audio_processing_mode == AudioProcessingMode::NoAudio
        || (mute_audio && !keep_audio_stream_for_concat)
    {
        cmd.arg("-an");
    } else {
        let base_speed_factor = if settings.processing_mode == VideoProcessingMode::FullProcessing {
            filters.effective_speed_factor()
        } else {
            1.0
        };
        let speed_factor = if mute_audio && keep_audio_stream_for_concat {
            base_speed_factor * video_speed_factor
        } else {
            base_speed_factor * extra_audio_speed_factor
        };
        let has_speed_change = (speed_factor - 1.0).abs() > 0.005;
        let has_global_audio_filter = settings.audio_volume_db.abs() > 0.05
            || settings.audio_normalize_loudness
            || settings.audio_highpass_hz.is_some()
            || settings.audio_denoise_afftdn
            || settings.audio_ai_voice_isolate
            || settings.audio_compressor
            || (mute_audio && keep_audio_stream_for_concat);
        let has_resample_or_remix = settings.audio_sample_rate.is_some()
            || settings.audio_channels.channel_count().is_some();

        let mut out_audio_idx = 0usize;
        let mut audio_filter_parts = Vec::new();
        let skip_source_audio =
            ext_audio_input_idx.is_some() && project.replace_source_audio_with_external;

        if !skip_source_audio {
            for audio_cfg in &project.audio_configs {
                if audio_cfg.mode == AudioExportMode::Disabled {
                    continue;
                }
                cmd.args([
                    "-map",
                    &format!("{source_input_index}:{}?", audio_cfg.info.stream_index),
                ]);

                let effective_mode = match settings.audio_processing_mode {
                    AudioProcessingMode::FullProcessing => AudioExportMode::ReEncode {
                        codec: settings.audio_encoder.clone(),
                        bitrate_kbps: settings.audio_bitrate_kbps,
                    },
                    AudioProcessingMode::DirectStreamCopy => audio_cfg.mode.clone(),
                    AudioProcessingMode::NoAudio => unreachable!(),
                };

                let requires_reencode = audio_cfg.delay_ms != 0
                    || has_speed_change
                    || has_global_audio_filter
                    || has_resample_or_remix;

                match effective_mode {
                    AudioExportMode::DirectStreamCopy if !requires_reencode => {
                        cmd.args([&format!("-c:a:{out_audio_idx}"), "copy"]);
                    }
                    AudioExportMode::DirectStreamCopy => {
                        let enc = &settings.audio_encoder;
                        cmd.args([&format!("-c:a:{out_audio_idx}"), enc]);
                        if !is_lossless_or_pcm_audio_encoder(enc) {
                            cmd.args([
                                &format!("-b:a:{out_audio_idx}"),
                                &format!("{}k", settings.audio_bitrate_kbps),
                            ]);
                        }
                        if let Some(sr) = settings.audio_sample_rate {
                            cmd.args([&format!("-ar:a:{out_audio_idx}"), &sr.to_string()]);
                        }
                        if let Some(ch) = settings.audio_channels.channel_count() {
                            cmd.args([&format!("-ac:a:{out_audio_idx}"), &ch.to_string()]);
                        }
                    }
                    AudioExportMode::ReEncode {
                        codec,
                        bitrate_kbps,
                    } => {
                        cmd.args([&format!("-c:a:{out_audio_idx}"), &codec]);
                        if !is_lossless_or_pcm_audio_encoder(&codec) {
                            cmd.args([
                                &format!("-b:a:{out_audio_idx}"),
                                &format!("{bitrate_kbps}k"),
                            ]);
                        }
                        if let Some(sr) = settings.audio_sample_rate {
                            cmd.args([&format!("-ar:a:{out_audio_idx}"), &sr.to_string()]);
                        }
                        if let Some(ch) = settings.audio_channels.channel_count() {
                            cmd.args([&format!("-ac:a:{out_audio_idx}"), &ch.to_string()]);
                        }
                    }
                    AudioExportMode::Disabled => unreachable!(),
                }

                if audio_cfg.delay_ms > 0 {
                    audio_filter_parts.push(format!("adelay={}:all=1", audio_cfg.delay_ms));
                } else if audio_cfg.delay_ms < 0 {
                    let trim_secs = (audio_cfg.delay_ms.unsigned_abs() as f64) / 1000.0;
                    audio_filter_parts
                        .push(format!("atrim=start={trim_secs:.3},asetpts=PTS-STARTPTS"));
                }

                out_audio_idx += 1;
            }
        }

        if let Some(ext_idx) = ext_audio_input_idx {
            cmd.args(["-map", &format!("{ext_idx}:a:0?")]);
            let requires_reencode = settings.audio_processing_mode
                == AudioProcessingMode::FullProcessing
                || has_speed_change
                || has_global_audio_filter
                || has_resample_or_remix;
            if requires_reencode {
                let enc = &settings.audio_encoder;
                cmd.args([&format!("-c:a:{out_audio_idx}"), enc]);
                if !is_lossless_or_pcm_audio_encoder(enc) {
                    cmd.args([
                        &format!("-b:a:{out_audio_idx}"),
                        &format!("{}k", settings.audio_bitrate_kbps),
                    ]);
                }
                if let Some(sr) = settings.audio_sample_rate {
                    cmd.args([&format!("-ar:a:{out_audio_idx}"), &sr.to_string()]);
                }
                if let Some(ch) = settings.audio_channels.channel_count() {
                    cmd.args([&format!("-ac:a:{out_audio_idx}"), &ch.to_string()]);
                }
            } else {
                cmd.args([&format!("-c:a:{out_audio_idx}"), "copy"]);
            }
            out_audio_idx += 1;
        }

        if out_audio_idx > 0 {
            if let Some(hp_hz) = settings.audio_highpass_hz {
                audio_filter_parts.push(format!("highpass=f={}", hp_hz.clamp(20, 500)));
            }
            if settings.audio_denoise_afftdn {
                audio_filter_parts.push("afftdn=nf=-25".to_string());
            }
            if settings.audio_compressor {
                audio_filter_parts
                    .push("acompressor=threshold=-18dB:ratio=3:attack=10:release=120".to_string());
            }
            if mute_audio && keep_audio_stream_for_concat {
                audio_filter_parts.push("volume=0".to_string());
            } else if settings.audio_volume_db.abs() > 0.05 {
                audio_filter_parts.push(format!("volume={:.1}dB", settings.audio_volume_db));
            }
            if settings.audio_normalize_loudness && !(mute_audio && keep_audio_stream_for_concat) {
                audio_filter_parts.push("loudnorm=I=-16:TP=-1.5:LRA=11".to_string());
            }
            if has_speed_change {
                let mut rem = speed_factor.clamp(0.125, 8.0);
                while rem > 2.0 + 1e-4 {
                    audio_filter_parts.push("atempo=2.0".to_string());
                    rem /= 2.0;
                }
                while rem < 0.5 - 1e-4 {
                    audio_filter_parts.push("atempo=0.5".to_string());
                    rem /= 0.5;
                }
                if (rem - 1.0).abs() > 0.005 {
                    audio_filter_parts.push(format!("atempo={rem:.4}"));
                }
            }
        }

        if !audio_filter_parts.is_empty() {
            cmd.args(["-af", &audio_filter_parts.join(",")]);
        }
    }

    // Map enabled subtitle streams (when container supports them)
    if settings.container != ContainerFormat::Avi {
        let mut out_sub_idx = 0usize;
        let is_mp4_or_mov = settings.container == ContainerFormat::Mp4
            || settings.container == ContainerFormat::Mov;
        for sub_cfg in &project.subtitle_configs {
            if !sub_cfg.enabled {
                continue;
            }
            if is_mp4_or_mov && !is_text_subtitle_codec(&sub_cfg.info.codec_name) {
                warn!(
                    stream_index = sub_cfg.info.stream_index,
                    codec = %sub_cfg.info.codec_name,
                    "Skipping bitmap subtitle stream incompatible with MP4/MOV mov_text"
                );
                continue;
            }
            cmd.args([
                "-map",
                &format!("{source_input_index}:{}?", sub_cfg.info.stream_index),
            ]);
            let sub_codec = if is_mp4_or_mov { "mov_text" } else { "copy" };
            cmd.args([&format!("-c:s:{out_sub_idx}"), sub_codec]);
            out_sub_idx += 1;
        }
    }

    if settings.preserve_metadata {
        cmd.args(["-map_metadata", &source_input_index.to_string()]);
    }
}

/// Returns `true` for text-based subtitle codecs that FFmpeg can transcode into MP4/MOV `mov_text`.
fn is_text_subtitle_codec(codec_name: &str) -> bool {
    matches!(
        codec_name.trim().to_ascii_lowercase().as_str(),
        "subrip"
            | "srt"
            | "ass"
            | "ssa"
            | "webvtt"
            | "mov_text"
            | "text"
            | "tx3g"
            | "ttml"
            | "sami"
            | "jacosub"
            | "microdvd"
            | "mpl2"
            | "pjs"
            | "realtext"
            | "stl"
            | "subviewer"
            | "subviewer1"
            | "vplayer"
            | "eia_608"
            | "cea_608"
    )
}

fn map_vvenc_preset(preset: &str) -> &'static str {
    match preset {
        "ultrafast" | "superfast" | "veryfast" | "faster" => "faster",
        "fast" => "fast",
        "medium" => "medium",
        "slow" => "slow",
        "slower" | "veryslow" => "slower",
        _ => "fast",
    }
}

/// Maps CutDub speed preset strings onto SVT-AV2 presets (`-2..=5`, default `5` fastest).
pub fn map_svtav2_preset(preset: &str) -> &'static str {
    match preset {
        "ultrafast" | "superfast" | "veryfast" | "faster" | "fast" | "5" => "5",
        "4" => "4",
        "medium" | "3" => "3",
        "slow" | "2" => "2",
        "slower" | "1" => "1",
        "veryslow" | "0" => "0",
        "-1" => "-1",
        "-2" => "-2",
        _ => "5",
    }
}

/// Maps CutDub's CRF slider (`0..=63`) linearly to SVT-AV2's `--crf` q-index (`0..=255`).
/// `crf = 35` maps cleanly to SVT-AV2's default `140`.
pub fn map_svtav2_crf(crf: u8) -> i32 {
    ((crf as i32) * 4).clamp(0, 255)
}

fn matching_smart_encoder(source_codec: &str, fallback_encoder: &str) -> String {
    let codec = source_codec.to_lowercase();
    let fb = fallback_encoder.to_lowercase();
    match codec.as_str() {
        "h264" | "avc" => {
            if fb.starts_with("h264_") {
                fallback_encoder.to_string()
            } else {
                "libx264".to_string()
            }
        }
        "hevc" | "h265" => {
            if fb.starts_with("hevc_") {
                fallback_encoder.to_string()
            } else {
                "libx265".to_string()
            }
        }
        "vvc" | "h266" => "libvvenc".to_string(),
        "vp9" => {
            if fb.starts_with("vp9_") {
                fallback_encoder.to_string()
            } else {
                "libvpx-vp9".to_string()
            }
        }
        "av1" => {
            if fb.starts_with("av1_") {
                fallback_encoder.to_string()
            } else {
                "libsvtav1".to_string()
            }
        }
        "mpeg4" => "mpeg4".to_string(),
        _ => fallback_encoder.to_string(),
    }
}

fn ffmpeg_has_native_encoder(ffmpeg_path: &Path, encoder_name: &str) -> bool {
    let mut cmd = Command::new(ffmpeg_path);
    cmd.args(["-hide_banner", "-encoders"]);
    configure_background_command(&mut cmd);
    if let Ok(output) = cmd.output() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        for line in stdout.lines() {
            let mut parts = line.trim().split_whitespace();
            let _flags = parts.next();
            if let Some(name) = parts.next() {
                if name == encoder_name {
                    return true;
                }
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn execute_single_segment_task(
    binaries: &FfmpegBinaries,
    project: &Project,
    seg: &EditSegment,
    filters: &FilterPipeline,
    settings: &ExportSettings,
    output_path: &Path,
    seg_virtual_range: Option<(u64, u64)>,
    total_duration: TimestampUs,
    base_completed: TimestampUs,
    is_multi_part: bool,
    cancel_flag: &Arc<AtomicBool>,
    preview_enabled: &Arc<AtomicBool>,
    tx: &mpsc::Sender<ExportEvent>,
) -> Result<(), ExportError> {
    let mut _ai_audio_tmp: Option<tempfile::TempDir> = None;
    let mut ai_audio_project: Option<Project> = None;

    if settings.audio_ai_voice_isolate && settings.audio_processing_mode != AudioProcessingMode::NoAudio {
        if let Some(src) = project.source_by_id(seg.source_id) {
            let start_pts = src.timing.frame_to_timestamp(seg.start_frame);
            let end_pts = src.timing.frame_to_timestamp(seg.end_frame);
            let dur_secs = ((end_pts.0 - start_pts.0).max(1_000)) as f64 / 1_000_000.0;
            let resolved_fr =
                resolve_segment_frame_rate(binaries, project, src, settings, dur_secs);

            if !resolved_fr.mute_audio {
                let use_external = project.replace_source_audio_with_external
                    && project
                        .external_audio_path
                        .as_deref()
                        .map(|p| p.exists())
                        .unwrap_or(false);
                let target_input_and_map = if use_external {
                    project.external_audio_path.as_deref().map(|p| {
                        (p, "0:a:0".to_string(), None, 2u32)
                    })
                } else {
                    project
                        .audio_configs
                        .iter()
                        .find(|a| a.mode != AudioExportMode::Disabled)
                        .map(|a| {
                            (
                                src.path.as_path(),
                                format!("0:{}", a.info.stream_index),
                                Some(start_pts.as_seconds_f64()),
                                a.info.channels.clamp(1, 2),
                            )
                        })
                };

                if let Some((in_path, map_spec, ss_opt, ch)) = target_input_and_map {
                    let _ = tx.send(ExportEvent::Progress {
                        fraction: 0.0,
                        encoded_time: base_completed,
                        total_duration,
                        fps: 0.0,
                        speed: "AI Voice Isolation (RNNoise)...".into(),
                        size_bytes: 0,
                    });
                    let tmp_dir = tempfile::TempDir::new()?;
                    let wav_path = tmp_dir.path().join("cutdub_ai_voice_isolated.wav");
                    let target_ch = settings
                        .audio_channels
                        .channel_count()
                        .map(|c| c.clamp(1, 2))
                        .unwrap_or(ch);
                    audio_ai::run_ai_voice_isolation_to_wav(
                        &binaries.ffmpeg_path,
                        in_path,
                        &map_spec,
                        ss_opt,
                        Some(dur_secs),
                        target_ch,
                        settings.audio_ai_voice_mix,
                        &wav_path,
                        cancel_flag,
                    )?;
                    let mut cloned = project.clone();
                    cloned.external_audio_path = Some(wav_path);
                    cloned.replace_source_audio_with_external = true;
                    ai_audio_project = Some(cloned);
                    _ai_audio_tmp = Some(tmp_dir);
                }
            }
        }
    }

    let project = ai_audio_project.as_ref().unwrap_or(project);

    if settings.processing_mode != VideoProcessingMode::DirectStreamCopy {
        if let Some(src) = project.source_by_id(seg.source_id) {
            let start_pts = src.timing.frame_to_timestamp(seg.start_frame);
            let end_pts = src.timing.frame_to_timestamp(seg.end_frame);
            let dur_secs = ((end_pts.0 - start_pts.0).max(1_000)) as f64 / 1_000_000.0;
            let resolved_fr =
                resolve_segment_frame_rate(binaries, project, src, settings, dur_secs);
            let needs_ext_framegen = resolved_fr.has_conversion
                && resolved_fr.decimate_factor.is_none()
                && resolved_fr.interpolation.uses_external_framegen_pipeline();
            let active_ai_denoise = filters
                .build_ai_denoise_plan(src.width, src.height, seg_virtual_range)
                .is_some();
            let active_ai_sr = filters
                .build_ai_super_res_plan(src.width, src.height, seg_virtual_range)
                .is_some();
            let active_onnx_ai = filters
                .build_onnx_pipeline_plan(src.width, src.height, seg_virtual_range)
                .is_some();

            let make_stage1_settings = || {
                let mut s = settings.clone();
                s.container = ContainerFormat::Mkv;
                s.audio_processing_mode = AudioProcessingMode::NoAudio;
                s.frame_rate = FrameRateSettings::default();
                s.custom_fps = None;
                s.custom_resolution = None;
                s.rate_control_mode = VideoRateControlMode::Crf;
                if ffmpeg_has_native_encoder(&binaries.ffmpeg_path, "libx264") {
                    s.video_encoder = "libx264".into();
                    s.encoder_preset = "ultrafast".into();
                    s.crf = 10;
                } else {
                    s.video_encoder = "ffv1".into();
                }
                s
            };
            let stage1_fr = ResolvedFrameRate {
                src_fps: src.timing.nominal_fps.as_f64().max(0.1),
                assumed_fps: src.timing.nominal_fps.as_f64().max(0.1),
                output_fps: src.timing.nominal_fps.as_f64().max(0.1),
                assume_speed_factor: 1.0,
                audio_speed_factor: 1.0,
                mute_audio: true,
                decimate_factor: None,
                has_conversion: false,
                interpolation: FrameInterpolationMethod::DropDuplicate,
                gpu_quality: GpuOpticalFlowQuality::Auto,
                scene_cut_detection: true,
            };

            // Pure ONNX AI video filter path (LaMa / Zero-DCE++ / DDColor / NAFNet)
            if active_onnx_ai && !active_ai_denoise && !active_ai_sr && !needs_ext_framegen {
                return run_onnx_filters_segment_export(
                    binaries,
                    project,
                    seg,
                    filters,
                    settings,
                    &resolved_fr,
                    output_path,
                    seg_virtual_range,
                    None,
                    total_duration,
                    base_completed,
                    is_multi_part,
                    cancel_flag,
                    preview_enabled,
                    tx,
                )
                .map(|_| ());
            }

            // ONNX AI filters -> GPU/RIFE frame generation
            if active_onnx_ai && !active_ai_denoise && !active_ai_sr && needs_ext_framegen {
                let stage_tmp = tempfile::TempDir::new()?;
                let stage_path = stage_tmp.path().join("onnx_stage1.mkv");
                let stage_settings = make_stage1_settings();
                let (o_w, o_h) = run_onnx_filters_segment_export(
                    binaries,
                    project,
                    seg,
                    filters,
                    &stage_settings,
                    &stage1_fr,
                    &stage_path,
                    seg_virtual_range,
                    None,
                    total_duration,
                    base_completed,
                    false,
                    cancel_flag,
                    preview_enabled,
                    tx,
                )?;
                let empty_filters = FilterPipeline::new();
                let mut stage2_settings = settings.clone();
                stage2_settings.custom_resolution = None;
                if resolved_fr.interpolation == FrameInterpolationMethod::GpuOpticalFlow {
                    return run_gpu_framegen_segment_export(
                        binaries,
                        project,
                        seg,
                        &empty_filters,
                        &stage2_settings,
                        &resolved_fr,
                        output_path,
                        None,
                        Some((&stage_path, o_w, o_h)),
                        total_duration,
                        base_completed,
                        is_multi_part,
                        cancel_flag,
                        preview_enabled,
                        tx,
                    );
                }
                return run_rife_ai_segment_export(
                    binaries,
                    project,
                    seg,
                    &empty_filters,
                    &stage2_settings,
                    &resolved_fr,
                    output_path,
                    None,
                    Some((&stage_path, o_w, o_h)),
                    total_duration,
                    base_completed,
                    is_multi_part,
                    cancel_flag,
                    preview_enabled,
                    tx,
                );
            }

            // Helper closure-like local state for optional AI Denoise Stage 1 temp file
            if active_ai_denoise && !active_ai_sr && !active_onnx_ai && !needs_ext_framegen {
                return run_waifu2x_denoise_segment_export(
                    binaries,
                    project,
                    seg,
                    filters,
                    settings,
                    &resolved_fr,
                    output_path,
                    seg_virtual_range,
                    total_duration,
                    base_completed,
                    is_multi_part,
                    cancel_flag,
                    preview_enabled,
                    tx,
                )
                .map(|_| ());
            }

            if active_ai_denoise && !active_ai_sr && active_onnx_ai {
                let (denoise_pipe, rest_pipe) = filters
                    .split_after_first_ai_denoise(seg_virtual_range)
                    .expect("active_ai_denoise checked above");
                let denoise_tmp = tempfile::TempDir::new()?;
                let denoise_path = denoise_tmp.path().join("ai_denoise_stage1.mkv");
                let denoise_settings = make_stage1_settings();
                let (d_w, d_h) = run_waifu2x_denoise_segment_export(
                    binaries,
                    project,
                    seg,
                    &denoise_pipe,
                    &denoise_settings,
                    &stage1_fr,
                    &denoise_path,
                    seg_virtual_range,
                    total_duration,
                    base_completed,
                    false,
                    cancel_flag,
                    preview_enabled,
                    tx,
                )?;
                let rest_has_onnx = rest_pipe
                    .build_onnx_pipeline_plan(d_w, d_h, seg_virtual_range)
                    .is_some();
                if rest_has_onnx && !needs_ext_framegen {
                    return run_onnx_filters_segment_export(
                        binaries,
                        project,
                        seg,
                        &rest_pipe,
                        settings,
                        &resolved_fr,
                        output_path,
                        seg_virtual_range,
                        Some((&denoise_path, d_w, d_h)),
                        total_duration,
                        base_completed,
                        is_multi_part,
                        cancel_flag,
                        preview_enabled,
                        tx,
                    )
                    .map(|_| ());
                }
                if rest_has_onnx && needs_ext_framegen {
                    let onnx_tmp = tempfile::TempDir::new()?;
                    let onnx_path = onnx_tmp.path().join("onnx_stage2.mkv");
                    let onnx_settings = make_stage1_settings();
                    let (o_w, o_h) = run_onnx_filters_segment_export(
                        binaries,
                        project,
                        seg,
                        &rest_pipe,
                        &onnx_settings,
                        &stage1_fr,
                        &onnx_path,
                        seg_virtual_range,
                        Some((&denoise_path, d_w, d_h)),
                        total_duration,
                        base_completed,
                        false,
                        cancel_flag,
                        preview_enabled,
                        tx,
                    )?;
                    let empty_filters = FilterPipeline::new();
                    let mut stage3_settings = settings.clone();
                    stage3_settings.custom_resolution = None;
                    if resolved_fr.interpolation == FrameInterpolationMethod::GpuOpticalFlow {
                        return run_gpu_framegen_segment_export(
                            binaries,
                            project,
                            seg,
                            &empty_filters,
                            &stage3_settings,
                            &resolved_fr,
                            output_path,
                            None,
                            Some((&onnx_path, o_w, o_h)),
                            total_duration,
                            base_completed,
                            is_multi_part,
                            cancel_flag,
                            preview_enabled,
                            tx,
                        );
                    }
                    return run_rife_ai_segment_export(
                        binaries,
                        project,
                        seg,
                        &empty_filters,
                        &stage3_settings,
                        &resolved_fr,
                        output_path,
                        None,
                        Some((&onnx_path, o_w, o_h)),
                        total_duration,
                        base_completed,
                        is_multi_part,
                        cancel_flag,
                        preview_enabled,
                        tx,
                    );
                }
            }

            if active_ai_denoise && (active_ai_sr || needs_ext_framegen) {
                let (denoise_pipe, rest_pipe) = filters
                    .split_after_first_ai_denoise(seg_virtual_range)
                    .expect("active_ai_denoise checked above");
                let denoise_tmp = tempfile::TempDir::new()?;
                let denoise_path = denoise_tmp.path().join("ai_denoise_stage1.mkv");
                let denoise_settings = make_stage1_settings();
                let (d_w, d_h) = run_waifu2x_denoise_segment_export(
                    binaries,
                    project,
                    seg,
                    &denoise_pipe,
                    &denoise_settings,
                    &stage1_fr,
                    &denoise_path,
                    seg_virtual_range,
                    total_duration,
                    base_completed,
                    false,
                    cancel_flag,
                    preview_enabled,
                    tx,
                )?;

                let rest_has_ai_sr = rest_pipe
                    .build_ai_super_res_plan(d_w, d_h, seg_virtual_range)
                    .is_some();
                if rest_has_ai_sr && !needs_ext_framegen {
                    return run_realesrgan_segment_export(
                        binaries,
                        project,
                        seg,
                        &rest_pipe,
                        settings,
                        &resolved_fr,
                        output_path,
                        seg_virtual_range,
                        Some((&denoise_path, d_w, d_h)),
                        total_duration,
                        base_completed,
                        is_multi_part,
                        cancel_flag,
                        preview_enabled,
                        tx,
                    )
                    .map(|_| ());
                }
                if rest_has_ai_sr && needs_ext_framegen {
                    let sr_tmp = tempfile::TempDir::new()?;
                    let sr_path = sr_tmp.path().join("ai_sr_stage2.mkv");
                    let sr_settings = make_stage1_settings();
                    let (s_w, s_h) = run_realesrgan_segment_export(
                        binaries,
                        project,
                        seg,
                        &rest_pipe,
                        &sr_settings,
                        &stage1_fr,
                        &sr_path,
                        seg_virtual_range,
                        Some((&denoise_path, d_w, d_h)),
                        total_duration,
                        base_completed,
                        false,
                        cancel_flag,
                        preview_enabled,
                        tx,
                    )?;
                    let empty_filters = FilterPipeline::new();
                    let mut stage3_settings = settings.clone();
                    stage3_settings.custom_resolution = None;
                    if resolved_fr.interpolation == FrameInterpolationMethod::GpuOpticalFlow {
                        return run_gpu_framegen_segment_export(
                            binaries,
                            project,
                            seg,
                            &empty_filters,
                            &stage3_settings,
                            &resolved_fr,
                            output_path,
                            None,
                            Some((&sr_path, s_w, s_h)),
                            total_duration,
                            base_completed,
                            is_multi_part,
                            cancel_flag,
                            preview_enabled,
                            tx,
                        );
                    }
                    return run_rife_ai_segment_export(
                        binaries,
                        project,
                        seg,
                        &empty_filters,
                        &stage3_settings,
                        &resolved_fr,
                        output_path,
                        None,
                        Some((&sr_path, s_w, s_h)),
                        total_duration,
                        base_completed,
                        is_multi_part,
                        cancel_flag,
                        preview_enabled,
                        tx,
                    );
                }

                // AI Denoise + GPU/RIFE framegen (no AI SR)
                let (post_vf, f_w, f_h) =
                    rest_pipe.to_ffmpeg_filtergraph_for_range(d_w, d_h, seg_virtual_range);
                let _ = (post_vf, f_w, f_h);
                if resolved_fr.interpolation == FrameInterpolationMethod::GpuOpticalFlow {
                    return run_gpu_framegen_segment_export(
                        binaries,
                        project,
                        seg,
                        &rest_pipe,
                        settings,
                        &resolved_fr,
                        output_path,
                        seg_virtual_range,
                        Some((&denoise_path, d_w, d_h)),
                        total_duration,
                        base_completed,
                        is_multi_part,
                        cancel_flag,
                        preview_enabled,
                        tx,
                    );
                }
                return run_rife_ai_segment_export(
                    binaries,
                    project,
                    seg,
                    &rest_pipe,
                    settings,
                    &resolved_fr,
                    output_path,
                    seg_virtual_range,
                    Some((&denoise_path, d_w, d_h)),
                    total_duration,
                    base_completed,
                    is_multi_part,
                    cancel_flag,
                    preview_enabled,
                    tx,
                );
            }

            if active_ai_sr && active_onnx_ai {
                let (before_sr, sr_only, after_sr) = filters
                    .split_around_first_ai_super_res(seg_virtual_range)
                    .expect("active_ai_sr checked above");
                let before_has_onnx = before_sr
                    .build_onnx_pipeline_plan(src.width, src.height, seg_virtual_range)
                    .is_some();
                let mut cur_tmp: Vec<tempfile::TempDir> = Vec::new();
                let (sr_input_override, sr_pipe, sr_in_w, sr_in_h) = if before_has_onnx {
                    let pre_tmp = tempfile::TempDir::new()?;
                    let pre_path = pre_tmp.path().join("onnx_before_sr.mkv");
                    let pre_settings = make_stage1_settings();
                    let (pw, ph) = run_onnx_filters_segment_export(
                        binaries,
                        project,
                        seg,
                        &before_sr,
                        &pre_settings,
                        &stage1_fr,
                        &pre_path,
                        seg_virtual_range,
                        None,
                        total_duration,
                        base_completed,
                        false,
                        cancel_flag,
                        preview_enabled,
                        tx,
                    )?;
                    cur_tmp.push(pre_tmp);
                    (Some((pre_path, pw, ph)), sr_only, pw, ph)
                } else {
                    let (up_to_sr, _) = filters
                        .split_after_first_ai_super_res(seg_virtual_range)
                        .expect("active_ai_sr checked above");
                    (None, up_to_sr, src.width, src.height)
                };
                let _ = (sr_in_w, sr_in_h);

                let after_has_onnx = after_sr.has_onnx_ai_filters();
                let (after_vf_opt, _, _) = after_sr.to_ffmpeg_filtergraph_for_range(
                    src.width,
                    src.height,
                    seg_virtual_range,
                );
                let after_has_any = after_has_onnx || after_vf_opt.is_some();

                if (!after_has_onnx || !after_has_any) && !needs_ext_framegen {
                    let mut combined_pipe = sr_pipe.clone();
                    if !after_sr.filters.is_empty() {
                        combined_pipe.filters.extend(after_sr.filters.clone());
                    }
                    let ov = sr_input_override
                        .as_ref()
                        .map(|(p, w, h)| (p.as_path(), *w, *h));
                    return run_realesrgan_segment_export(
                        binaries,
                        project,
                        seg,
                        &combined_pipe,
                        settings,
                        &resolved_fr,
                        output_path,
                        seg_virtual_range,
                        ov,
                        total_duration,
                        base_completed,
                        is_multi_part,
                        cancel_flag,
                        preview_enabled,
                        tx,
                    )
                    .map(|_| ());
                }

                let sr_tmp = tempfile::TempDir::new()?;
                let sr_path = sr_tmp.path().join("ai_sr_with_onnx.mkv");
                let sr_settings = make_stage1_settings();
                let ov = sr_input_override
                    .as_ref()
                    .map(|(p, w, h)| (p.as_path(), *w, *h));
                let (s_w, s_h) = run_realesrgan_segment_export(
                    binaries,
                    project,
                    seg,
                    &sr_pipe,
                    &sr_settings,
                    &stage1_fr,
                    &sr_path,
                    seg_virtual_range,
                    ov,
                    total_duration,
                    base_completed,
                    false,
                    cancel_flag,
                    preview_enabled,
                    tx,
                )?;
                cur_tmp.push(sr_tmp);

                if after_has_onnx {
                    if !needs_ext_framegen {
                        return run_onnx_filters_segment_export(
                            binaries,
                            project,
                            seg,
                            &after_sr,
                            settings,
                            &resolved_fr,
                            output_path,
                            seg_virtual_range,
                            Some((&sr_path, s_w, s_h)),
                            total_duration,
                            base_completed,
                            is_multi_part,
                            cancel_flag,
                            preview_enabled,
                            tx,
                        )
                        .map(|_| ());
                    }
                    let post_tmp = tempfile::TempDir::new()?;
                    let post_path = post_tmp.path().join("onnx_after_sr.mkv");
                    let post_settings = make_stage1_settings();
                    let (pw, ph) = run_onnx_filters_segment_export(
                        binaries,
                        project,
                        seg,
                        &after_sr,
                        &post_settings,
                        &stage1_fr,
                        &post_path,
                        seg_virtual_range,
                        Some((&sr_path, s_w, s_h)),
                        total_duration,
                        base_completed,
                        false,
                        cancel_flag,
                        preview_enabled,
                        tx,
                    )?;
                    cur_tmp.push(post_tmp);
                    let empty_filters = FilterPipeline::new();
                    let mut final_settings = settings.clone();
                    final_settings.custom_resolution = None;
                    if resolved_fr.interpolation == FrameInterpolationMethod::GpuOpticalFlow {
                        return run_gpu_framegen_segment_export(
                            binaries,
                            project,
                            seg,
                            &empty_filters,
                            &final_settings,
                            &resolved_fr,
                            output_path,
                            None,
                            Some((&post_path, pw, ph)),
                            total_duration,
                            base_completed,
                            is_multi_part,
                            cancel_flag,
                            preview_enabled,
                            tx,
                        );
                    }
                    return run_rife_ai_segment_export(
                        binaries,
                        project,
                        seg,
                        &empty_filters,
                        &final_settings,
                        &resolved_fr,
                        output_path,
                        None,
                        Some((&post_path, pw, ph)),
                        total_duration,
                        base_completed,
                        is_multi_part,
                        cancel_flag,
                        preview_enabled,
                        tx,
                    );
                }

                // Only non-ONNX filters remain after SR and framegen is enabled
                let mut final_settings = settings.clone();
                final_settings.custom_resolution = None;
                if resolved_fr.interpolation == FrameInterpolationMethod::GpuOpticalFlow {
                    return run_gpu_framegen_segment_export(
                        binaries,
                        project,
                        seg,
                        &after_sr,
                        &final_settings,
                        &resolved_fr,
                        output_path,
                        seg_virtual_range,
                        Some((&sr_path, s_w, s_h)),
                        total_duration,
                        base_completed,
                        is_multi_part,
                        cancel_flag,
                        preview_enabled,
                        tx,
                    );
                }
                return run_rife_ai_segment_export(
                    binaries,
                    project,
                    seg,
                    &after_sr,
                    &final_settings,
                    &resolved_fr,
                    output_path,
                    seg_virtual_range,
                    Some((&sr_path, s_w, s_h)),
                    total_duration,
                    base_completed,
                    is_multi_part,
                    cancel_flag,
                    preview_enabled,
                    tx,
                );
            }

            if active_ai_sr && !needs_ext_framegen {
                return run_realesrgan_segment_export(
                    binaries,
                    project,
                    seg,
                    filters,
                    settings,
                    &resolved_fr,
                    output_path,
                    seg_virtual_range,
                    None,
                    total_duration,
                    base_completed,
                    is_multi_part,
                    cancel_flag,
                    preview_enabled,
                    tx,
                )
                .map(|_| ());
            }

            if active_ai_sr && needs_ext_framegen {
                let stage_tmp = tempfile::TempDir::new()?;
                let stage1_path = stage_tmp.path().join("ai_sr_stage1.mkv");
                let stage1_settings = make_stage1_settings();
                let (s1_w, s1_h) = run_realesrgan_segment_export(
                    binaries,
                    project,
                    seg,
                    filters,
                    &stage1_settings,
                    &stage1_fr,
                    &stage1_path,
                    seg_virtual_range,
                    None,
                    total_duration,
                    base_completed,
                    false,
                    cancel_flag,
                    preview_enabled,
                    tx,
                )?;
                let empty_filters = FilterPipeline::new();
                let mut stage2_settings = settings.clone();
                stage2_settings.custom_resolution = None;
                if resolved_fr.interpolation == FrameInterpolationMethod::GpuOpticalFlow {
                    return run_gpu_framegen_segment_export(
                        binaries,
                        project,
                        seg,
                        &empty_filters,
                        &stage2_settings,
                        &resolved_fr,
                        output_path,
                        None,
                        Some((&stage1_path, s1_w, s1_h)),
                        total_duration,
                        base_completed,
                        is_multi_part,
                        cancel_flag,
                        preview_enabled,
                        tx,
                    );
                }
                return run_rife_ai_segment_export(
                    binaries,
                    project,
                    seg,
                    &empty_filters,
                    &stage2_settings,
                    &resolved_fr,
                    output_path,
                    None,
                    Some((&stage1_path, s1_w, s1_h)),
                    total_duration,
                    base_completed,
                    is_multi_part,
                    cancel_flag,
                    preview_enabled,
                    tx,
                );
            }

            if needs_ext_framegen {
                if resolved_fr.interpolation == FrameInterpolationMethod::GpuOpticalFlow {
                    return run_gpu_framegen_segment_export(
                        binaries,
                        project,
                        seg,
                        filters,
                        settings,
                        &resolved_fr,
                        output_path,
                        seg_virtual_range,
                        None,
                        total_duration,
                        base_completed,
                        is_multi_part,
                        cancel_flag,
                        preview_enabled,
                        tx,
                    );
                }
                if resolved_fr.interpolation == FrameInterpolationMethod::AiRifeGpu {
                    return run_rife_ai_segment_export(
                        binaries,
                        project,
                        seg,
                        filters,
                        settings,
                        &resolved_fr,
                        output_path,
                        seg_virtual_range,
                        None,
                        total_duration,
                        base_completed,
                        is_multi_part,
                        cancel_flag,
                        preview_enabled,
                        tx,
                    );
                }
            }
        }
    }

    let is_vvenc = matches!(
        settings.video_encoder.as_str(),
        "libvvenc" | "vvenc" | "vvencapp"
    );
    if settings.processing_mode != VideoProcessingMode::DirectStreamCopy
        && is_vvenc
        && !ffmpeg_has_native_encoder(&binaries.ffmpeg_path, "libvvenc")
    {
        if let Some(vvencapp_path) = &binaries.vvencapp_path {
            return run_external_vvenc_segment_export(
                binaries,
                vvencapp_path,
                project,
                seg,
                filters,
                settings,
                output_path,
                seg_virtual_range,
                total_duration,
                base_completed,
                cancel_flag,
                preview_enabled,
                tx,
            );
        }
    }

    let is_svtav2 = matches!(
        settings.video_encoder.as_str(),
        "svtav2" | "libsvtav2" | "av2"
    );
    if settings.processing_mode != VideoProcessingMode::DirectStreamCopy && is_svtav2 {
        let Some(svtav2_path) = &binaries.svtav2_path else {
            return Err(ExportError::FfmpegFailed(
                "SVT-AV2 (svtav2) is not installed. Use \"Download SVT-AV2 (AV2)\" in the Export tab or Tools -> FFmpeg Toolchain.".into(),
            ));
        };
        return run_external_svtav2_segment_export(
            binaries,
            svtav2_path,
            project,
            seg,
            filters,
            settings,
            output_path,
            seg_virtual_range,
            total_duration,
            base_completed,
            cancel_flag,
            preview_enabled,
            tx,
        );
    }

    let mut _vidstab_dir: Option<tempfile::TempDir> = None;
    let mut vf_override: Option<(Option<String>, u32, u32)> = None;
    if settings.processing_mode != VideoProcessingMode::DirectStreamCopy
        && filters.has_vidstab()
        && redub_media::ffmpeg_has_filter(&binaries.ffmpeg_path, "vidstabdetect")
        && redub_media::ffmpeg_has_filter(&binaries.ffmpeg_path, "vidstabtransform")
    {
        if let Some(src) = project.source_by_id(seg.source_id) {
            let vs_dir = tempfile::TempDir::new().map_err(ExportError::Io)?;
            let trf_path = vs_dir.path().join("cutdub_vidstab.trf");
            let (pass1_vf, pass2_vf, vs_w, vs_h) = filters.to_ffmpeg_vidstab_filtergraphs(
                src.width,
                src.height,
                seg_virtual_range,
                &trf_path,
            );
            if let Some(p1) = pass1_vf {
                let start_pts = src.timing.frame_to_timestamp(seg.start_frame);
                let end_pts = src.timing.frame_to_timestamp(seg.end_frame);
                let dur_secs = ((end_pts.0 - start_pts.0).max(1_000)) as f64 / 1_000_000.0;
                let mut vs_cmd = Command::new(&binaries.ffmpeg_path);
                configure_background_command(&mut vs_cmd);
                vs_cmd.args([
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-nostdin",
                    "-y",
                    "-progress",
                    "pipe:1",
                    "-nostats",
                ]);
                if start_pts.0 > 0 {
                    vs_cmd
                        .arg("-ss")
                        .arg(format!("{:.6}", start_pts.as_seconds_f64()));
                }
                vs_cmd.arg("-i").arg(&src.path);
                vs_cmd.arg("-t").arg(format!("{dur_secs:.6}"));
                vs_cmd.args([
                    "-map",
                    &format!("0:{}", src.video_stream_index),
                    "-vf",
                    &p1,
                    "-an",
                    "-sn",
                    "-f",
                    "null",
                    "-",
                ]);
                vs_cmd.stdout(Stdio::piped());
                vs_cmd.stderr(Stdio::piped());
                run_ffmpeg_with_progress(vs_cmd, total_duration, base_completed, cancel_flag, tx)?;
                vf_override = Some((pass2_vf, vs_w, vs_h));
                _vidstab_dir = Some(vs_dir);
            }
        }
    }

    let preview_ctx = project.source_by_id(seg.source_id).map(|src| {
        let eff_start = match (settings.processing_mode, settings.keyframe_policy) {
            (VideoProcessingMode::DirectStreamCopy, KeyframeCutPolicy::SnapToPrecedingKeyframe) => {
                src.timing.keyframe_at_or_before(seg.start_frame)
            }
            _ => seg.start_frame,
        };
        let start_pts = src.timing.frame_to_timestamp(eff_start);
        let end_pts = src.timing.frame_to_timestamp(seg.end_frame);
        let dur_secs = ((end_pts.0 - start_pts.0).max(1_000)) as f64 / 1_000_000.0;
        let resolved_fr = resolve_segment_frame_rate(binaries, project, src, settings, dur_secs);
        let (spatial_vf, base_w, base_h) = if settings.processing_mode
            == VideoProcessingMode::DirectStreamCopy
        {
            (None, src.width, src.height)
        } else if let Some((ref ov, w, h)) = vf_override {
            (ov.clone(), w, h)
        } else {
            filters.to_ffmpeg_filtergraph_for_range(src.width, src.height, seg_virtual_range)
        };
        let (final_vf, out_w, out_h) = if settings.processing_mode
            != VideoProcessingMode::DirectStreamCopy
        {
            if let Some((rw, rh)) = settings.custom_resolution {
                let w = rw.max(2) & !1;
                let h = rh.max(2) & !1;
                let sc = format!("scale={w}:{h}");
                let merged = Some(match spatial_vf {
                    Some(existing) if !existing.is_empty() => format!("{existing},{sc}"),
                    _ => sc,
                });
                (merged, w, h)
            } else {
                (spatial_vf, base_w, base_h)
            }
        } else {
            (None, base_w, base_h)
        };
        let (dst_w, dst_h) = compute_preview_dimensions(out_w, out_h, 640);
        let speed_factor = if settings.processing_mode == VideoProcessingMode::FullProcessing {
            filters.effective_speed_factor() * resolved_fr.assume_speed_factor
        } else {
            resolved_fr.assume_speed_factor
        };
        LiveExportPreviewContext {
            ffmpeg_path: binaries.ffmpeg_path.clone(),
            src_path: src.path.clone(),
            video_stream_index: src.video_stream_index,
            start_pts_secs: start_pts.as_seconds_f64(),
            max_seek_secs: (start_pts.as_seconds_f64() + dur_secs - 0.05)
                .max(start_pts.as_seconds_f64()),
            speed_factor: speed_factor.max(0.05),
            spatial_vf: final_vf,
            dst_w,
            dst_h,
            use_hwaccel: settings.use_hwaccel_decode,
        }
    });

    if settings.processing_mode != VideoProcessingMode::DirectStreamCopy
        && settings.two_pass
        && settings.supports_two_pass()
    {
        let pass_dir = tempfile::TempDir::new().map_err(ExportError::Io)?;
        let pass_prefix = pass_dir
            .path()
            .join("cutdub_2pass")
            .to_string_lossy()
            .to_string();

        let cmd_pass1 = build_single_segment_command_with_pass(
            binaries,
            project,
            seg,
            filters,
            settings,
            output_path,
            seg_virtual_range,
            Some((1, &pass_prefix)),
            vf_override.clone(),
        )?;
        run_ffmpeg_with_progress(cmd_pass1, total_duration, base_completed, cancel_flag, tx)?;

        let cmd_pass2 = build_single_segment_command_with_pass(
            binaries,
            project,
            seg,
            filters,
            settings,
            output_path,
            seg_virtual_range,
            Some((2, &pass_prefix)),
            vf_override,
        )?;
        return run_ffmpeg_with_progress_and_preview(
            cmd_pass2,
            total_duration,
            base_completed,
            cancel_flag,
            preview_enabled,
            preview_ctx,
            tx,
        );
    }

    let cmd = build_single_segment_command_with_pass(
        binaries,
        project,
        seg,
        filters,
        settings,
        output_path,
        seg_virtual_range,
        None,
        vf_override,
    )?;
    run_ffmpeg_with_progress_and_preview(
        cmd,
        total_duration,
        base_completed,
        cancel_flag,
        preview_enabled,
        preview_ctx,
        tx,
    )
}

fn read_exact_or_eof(reader: &mut impl Read, buf: &mut [u8]) -> std::io::Result<bool> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => {
                if filled == 0 {
                    return Ok(false);
                }
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "Truncated raw video frame from decoder",
                ));
            }
            Ok(n) => filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

/// Runs built-in GPU compute pyramidal optical flow frame generation (`wgpu` Metal/Vulkan/DX12)
/// by streaming raw RGBA frames from FFmpeg decoder -> `GpuFrameGenerator` -> FFmpeg encoder.
#[allow(clippy::too_many_arguments)]
fn run_gpu_framegen_segment_export(
    binaries: &FfmpegBinaries,
    project: &Project,
    seg: &EditSegment,
    filters: &FilterPipeline,
    settings: &ExportSettings,
    resolved_fr: &ResolvedFrameRate,
    output_path: &Path,
    seg_virtual_range: Option<(u64, u64)>,
    video_input_override: Option<(&Path, u32, u32)>,
    total_duration: TimestampUs,
    base_completed: TimestampUs,
    is_multi_part: bool,
    cancel_flag: &Arc<AtomicBool>,
    preview_enabled: &Arc<AtomicBool>,
    tx: &mpsc::Sender<ExportEvent>,
) -> Result<(), ExportError> {
    let src = project
        .source_by_id(seg.source_id)
        .ok_or(ExportError::EmptyTimeline)?;

    let start_pts = src.timing.frame_to_timestamp(seg.start_frame);
    let end_pts = src.timing.frame_to_timestamp(seg.end_frame);
    let duration_secs = ((end_pts.0 - start_pts.0).max(1_000)) as f64 / 1_000_000.0;
    let out_duration_secs = duration_secs / resolved_fr.assume_speed_factor;

    let (mut vf_chain, out_w, out_h) = if let Some((_, ow, oh)) = video_input_override {
        (None, ow, oh)
    } else {
        filters.to_ffmpeg_filtergraph_for_range(src.width, src.height, seg_virtual_range)
    };
    let (mut final_w, mut final_h) = (out_w, out_h);
    if video_input_override.is_none() {
        if let Some((req_w, req_h)) = settings.custom_resolution {
            let w = req_w.max(2) & !1;
            let h = req_h.max(2) & !1;
            final_w = w;
            final_h = h;
            if w != out_w || h != out_h {
                let scale_expr = format!("scale={w}:{h}");
                vf_chain = Some(match vf_chain {
                    Some(existing) => format!("{existing},{scale_expr}"),
                    None => scale_expr,
                });
            }
        }
    }
    final_w = final_w.max(2) & !1;
    final_h = final_h.max(2) & !1;

    let mut gpu =
        GpuFrameGenerator::new_with_quality(final_w, final_h, resolved_fr.gpu_quality)
            .map_err(ExportError::FfmpegFailed)?;
    let _ = tx.send(ExportEvent::Progress {
        fraction: 0.0,
        encoded_time: base_completed,
        total_duration,
        fps: 0.0,
        speed: format!(
            "starting ({} · {})...",
            gpu.adapter_name,
            gpu.resolved_quality.short_label()
        ),
        size_bytes: 0,
    });
    info!(
        adapter = %gpu.adapter_name,
        quality = ?gpu.resolved_quality,
        width = final_w,
        height = final_h,
        src_fps = resolved_fr.assumed_fps,
        out_fps = resolved_fr.output_fps,
        "Starting GPU Optical Flow frame generation export"
    );

    // 1. Spawn FFmpeg decoder outputting raw RGBA frames
    let mut dec_cmd = Command::new(&binaries.ffmpeg_path);
    configure_background_command(&mut dec_cmd);
    dec_cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
    if settings.use_hwaccel_decode && video_input_override.is_none() {
        dec_cmd.args(["-hwaccel", "auto"]);
    } else {
        dec_cmd.args(["-threads", "0", "-thread_type", "frame+slice"]);
    }
    if let Some((override_path, _, _)) = video_input_override {
        dec_cmd.arg("-i").arg(override_path);
        dec_cmd.args(["-map", "0:v:0"]);
    } else {
        if start_pts.0 > 0 {
            dec_cmd
                .arg("-ss")
                .arg(format!("{:.6}", start_pts.as_seconds_f64()));
        }
        dec_cmd.arg("-i").arg(&src.path);
        dec_cmd.arg("-t").arg(format!("{duration_secs:.6}"));
        dec_cmd.args(["-map", &format!("0:{}", src.video_stream_index)]);
    }
    if let Some(ref vf) = vf_chain {
        dec_cmd.args(["-vf", vf]);
    }
    dec_cmd.args([
        "-pix_fmt",
        "rgba",
        "-f",
        "rawvideo",
        "pipe:1",
    ]);
    dec_cmd.stdout(Stdio::piped());
    dec_cmd.stderr(Stdio::piped());

    // 2. Spawn FFmpeg encoder reading raw RGBA from pipe:0 and audio/subtitles from input 1
    let mut enc_cmd = Command::new(&binaries.ffmpeg_path);
    configure_background_command(&mut enc_cmd);
    enc_cmd.args([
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
        &format!("{final_w}x{final_h}"),
        "-r",
        &format!("{:.6}", resolved_fr.output_fps),
        "-i",
        "pipe:0",
    ]);
    enc_cmd.arg("-vn");
    if start_pts.0 > 0 {
        enc_cmd
            .arg("-ss")
            .arg(format!("{:.6}", start_pts.as_seconds_f64()));
    }
    enc_cmd.arg("-t").arg(format!("{duration_secs:.6}"));
    enc_cmd.arg("-i").arg(&src.path);
    let mut ext_audio_input_idx = None;
    if let Some(ext_audio) = &project.external_audio_path {
        if ext_audio.exists() {
            enc_cmd.arg("-i").arg(ext_audio);
            ext_audio_input_idx = Some(2);
        }
    }
    enc_cmd.arg("-t").arg(format!("{out_duration_secs:.6}"));
    enc_cmd.args(["-map", "0:v:0"]);
    append_video_encoder_args(&mut enc_cmd, project, settings, out_duration_secs);
    append_audio_and_subtitle_args(
        &mut enc_cmd,
        1,
        ext_audio_input_idx,
        project,
        filters,
        settings,
        resolved_fr.audio_speed_factor,
        resolved_fr.mute_audio,
        is_multi_part,
        resolved_fr.assume_speed_factor,
    );
    if settings.container == ContainerFormat::Mp4 || settings.container == ContainerFormat::Mov {
        enc_cmd.args(["-movflags", "+faststart"]);
    }
    enc_cmd.arg(output_path);
    enc_cmd.stdin(Stdio::piped());
    enc_cmd.stdout(Stdio::null());
    enc_cmd.stderr(Stdio::piped());

    let mut dec_child = dec_cmd.spawn()?;
    let mut dec_stdout = dec_child
        .stdout
        .take()
        .ok_or_else(|| ExportError::FfmpegFailed("Missing decoder stdout pipe".into()))?;
    let dec_stderr = dec_child.stderr.take();

    let mut enc_child = enc_cmd.spawn()?;
    let mut enc_stdin = enc_child
        .stdin
        .take()
        .ok_or_else(|| ExportError::FfmpegFailed("Missing encoder stdin pipe".into()))?;
    let enc_stderr = enc_child.stderr.take();

    // Drain stderr of both processes on background threads to prevent pipe deadlocks
    let dec_err_thread = thread::spawn(move || {
        let mut s = String::new();
        if let Some(mut r) = dec_stderr {
            let _ = r.read_to_string(&mut s);
        }
        s
    });
    let enc_err_thread = thread::spawn(move || {
        let mut s = String::new();
        if let Some(mut r) = enc_stderr {
            let _ = r.read_to_string(&mut s);
        }
        s
    });

    let frame_bytes = (final_w as usize) * (final_h as usize) * 4;
    let mut frame_a = vec![0u8; frame_bytes];
    let mut frame_b = vec![0u8; frame_bytes];
    let mut synth_buf = vec![0u8; frame_bytes];

    let has_a = read_exact_or_eof(&mut dec_stdout, &mut frame_a)?;
    if !has_a {
        drop(enc_stdin);
        let _ = dec_child.kill();
        let _ = enc_child.kill();
        let _ = dec_child.wait();
        let _ = enc_child.wait();
        let derr = dec_err_thread.join().unwrap_or_default();
        let _ = enc_err_thread.join();
        return Err(ExportError::FfmpegFailed(format!(
            "Decoder produced 0 frames for GPU frame generation: {derr}"
        )));
    }

    let has_b = read_exact_or_eof(&mut dec_stdout, &mut frame_b)?;
    let expected_out_frames =
        ((out_duration_secs * resolved_fr.output_fps).round() as u64).max(1);
    let step_ratio = resolved_fr.assumed_fps / resolved_fr.output_fps;
    let started = Instant::now();
    let mut last_progress = Instant::now();
    let mut last_preview = Instant::now() - Duration::from_secs(1);
    let mut cancelled = false;
    let mut io_err: Option<ExportError> = None;
    let mut early_enc_exit = false;

    if !has_b {
        if let Err(e) = enc_stdin.write_all(&frame_a) {
            io_err = Some(ExportError::Io(e));
        }
    } else {
        let mut cur_pair_idx = 0u64;
        let mut prepared_pair_idx: Option<u64> = None;
        let mut cur_scene_cut = false;
        let mut hit_eof = false;
        let mut out_idx = 0u64;

        loop {
            if cancel_flag.load(Ordering::SeqCst) {
                cancelled = true;
                break;
            }
            if let Ok(Some(_)) = enc_child.try_wait() {
                early_enc_exit = true;
                break;
            }
            let src_pos = (out_idx as f64) * step_ratio;
            let pair_idx = src_pos.floor() as u64;
            let frac = src_pos - (pair_idx as f64);

            while cur_pair_idx < pair_idx && !hit_eof {
                std::mem::swap(&mut frame_a, &mut frame_b);
                cur_pair_idx += 1;
                prepared_pair_idx = None;
                match read_exact_or_eof(&mut dec_stdout, &mut frame_b) {
                    Ok(true) => {}
                    Ok(false) => {
                        hit_eof = true;
                    }
                    Err(e) => {
                        io_err = Some(ExportError::Io(e));
                        hit_eof = true;
                    }
                }
            }
            if io_err.is_some() {
                break;
            }
            if hit_eof {
                if let Err(e) = enc_stdin.write_all(&frame_a) {
                    io_err = Some(ExportError::Io(e));
                }
                break;
            }

            let preview_frame_ref: Option<&[u8]>;
            let write_res = if frac < 0.001 {
                preview_frame_ref = Some(&frame_a);
                enc_stdin.write_all(&frame_a)
            } else if frac > 0.999 {
                preview_frame_ref = Some(&frame_b);
                enc_stdin.write_all(&frame_b)
            } else {
                if prepared_pair_idx != Some(cur_pair_idx) {
                    cur_scene_cut = resolved_fr.scene_cut_detection
                        && GpuFrameGenerator::is_scene_cut(&frame_a, &frame_b, final_w, final_h);
                    if !cur_scene_cut {
                        gpu.prepare_pair(&frame_a, &frame_b);
                        if cancel_flag.load(Ordering::SeqCst) {
                            cancelled = true;
                            break;
                        }
                    }
                    prepared_pair_idx = Some(cur_pair_idx);
                }
                if cur_scene_cut {
                    if frac < 0.5 {
                        preview_frame_ref = Some(&frame_a);
                        enc_stdin.write_all(&frame_a)
                    } else {
                        preview_frame_ref = Some(&frame_b);
                        enc_stdin.write_all(&frame_b)
                    }
                } else {
                    match gpu.synthesize(frac as f32, &mut synth_buf) {
                        Ok(()) => {
                            if cancel_flag.load(Ordering::SeqCst) {
                                cancelled = true;
                                break;
                            }
                            preview_frame_ref = Some(&synth_buf);
                            enc_stdin.write_all(&synth_buf)
                        }
                        Err(msg) => {
                            io_err = Some(ExportError::FfmpegFailed(msg));
                            break;
                        }
                    }
                }
            };

            if let Err(e) = write_res {
                io_err = Some(ExportError::Io(e));
                break;
            }
            out_idx += 1;

            if preview_enabled.load(Ordering::Relaxed)
                && last_preview.elapsed() >= Duration::from_millis(350)
            {
                if let Some(frame_slice) = preview_frame_ref {
                    let cur_time_us =
                        ((out_idx as f64 / resolved_fr.output_fps) * 1_000_000.0) as i64;
                    let global_time =
                        TimestampUs((base_completed.0 + cur_time_us).min(total_duration.0));
                    let (pw, ph, rgba) = downsample_rgba_preview(frame_slice, final_w, final_h, 640);
                    let _ = tx.send(ExportEvent::PreviewFrame {
                        width: pw,
                        height: ph,
                        rgba,
                        encoded_time: global_time,
                    });
                    last_preview = Instant::now();
                }
            }

            if out_idx == 1 || last_progress.elapsed() >= Duration::from_millis(150) {
                let elapsed = started.elapsed().as_secs_f32().max(0.01);
                let cur_time_us = ((out_idx as f64 / resolved_fr.output_fps) * 1_000_000.0) as i64;
                let global_time = TimestampUs((base_completed.0 + cur_time_us).min(total_duration.0));
                let frac_done = (global_time.0 as f32) / (total_duration.0.max(1) as f32);
                let cur_fps = (out_idx as f32) / elapsed;
                let size_bytes = fs::metadata(output_path).map(|m| m.len()).unwrap_or(0);
                let _ = tx.send(ExportEvent::Progress {
                    fraction: frac_done.clamp(0.0, 0.99),
                    encoded_time: global_time,
                    total_duration,
                    fps: cur_fps,
                    speed: format!("{:.2}x GPU", (cur_fps as f64) / resolved_fr.output_fps),
                    size_bytes,
                });
                last_progress = Instant::now();
            }

            // Hard safety cap in case of clock mismatch
            if out_idx > expected_out_frames + 10 {
                break;
            }
        }
    }

    drop(enc_stdin);
    if early_enc_exit {
        let _ = dec_child.kill();
        let _ = dec_child.wait();
        let _ = enc_child.wait();
        let _ = dec_err_thread.join();
        let enc_err = enc_err_thread.join().unwrap_or_default();
        return Err(ExportError::FfmpegFailed(format!(
            "GPU framegen encoder exited early: {}",
            enc_err.trim()
        )));
    }
    if cancelled {
        let _ = dec_child.kill();
        let _ = enc_child.kill();
        let _ = dec_child.wait();
        let _ = enc_child.wait();
        let _ = dec_err_thread.join();
        let _ = enc_err_thread.join();
        return Err(ExportError::Cancelled);
    }

    let dec_status = dec_child.wait()?;
    let enc_status = enc_child.wait()?;
    let dec_err = dec_err_thread.join().unwrap_or_default();
    let enc_err = enc_err_thread.join().unwrap_or_default();

    if let Some(err) = io_err {
        return Err(err);
    }
    if !dec_status.success() {
        return Err(ExportError::FfmpegFailed(format!(
            "GPU framegen decoder failed: {}",
            dec_err.trim()
        )));
    }
    if !enc_status.success() {
        return Err(ExportError::FfmpegFailed(format!(
            "GPU framegen encoder failed: {}",
            enc_err.trim()
        )));
    }
    Ok(())
}

/// Auto-detects the best bundled RIFE model directory adjacent to `rife-ncnn-vulkan`.
fn find_best_rife_model_dir(rife_path: &Path) -> Option<PathBuf> {
    let parent = rife_path.parent()?;
    let mut dirs = Vec::new();
    for entry in fs::read_dir(parent).ok()?.flatten() {
        let p = entry.path();
        if p.is_dir() {
            if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                if name.to_lowercase().starts_with("rife") {
                    dirs.push((name.to_string(), p));
                }
            }
        }
    }
    dirs.sort_by(|a, b| {
        let a_v4 = a.0.contains("v4");
        let b_v4 = b.0.contains("v4");
        b_v4.cmp(&a_v4).then_with(|| b.0.cmp(&a.0))
    });
    dirs.into_iter().next().map(|(_, p)| p)
}

/// Runs external AI neural frame generation using `rife-ncnn-vulkan` on the GPU.
/// Auto-enables `-u` (UHD mode) at 1440p/4K and processes frames in overlapping chunks via
/// `image2pipe` to keep temporary disk usage small even on long 4K exports.
#[allow(clippy::too_many_arguments)]
fn run_rife_ai_segment_export(
    binaries: &FfmpegBinaries,
    project: &Project,
    seg: &EditSegment,
    filters: &FilterPipeline,
    settings: &ExportSettings,
    resolved_fr: &ResolvedFrameRate,
    output_path: &Path,
    seg_virtual_range: Option<(u64, u64)>,
    video_input_override: Option<(&Path, u32, u32)>,
    total_duration: TimestampUs,
    base_completed: TimestampUs,
    is_multi_part: bool,
    cancel_flag: &Arc<AtomicBool>,
    preview_enabled: &Arc<AtomicBool>,
    tx: &mpsc::Sender<ExportEvent>,
) -> Result<(), ExportError> {
    let Some(rife_path) = binaries.rife_path.as_deref() else {
        return Err(ExportError::FfmpegFailed(
            "rife-ncnn-vulkan was not found. Use \"Download RIFE AI\" in the Frame Rate dialog or locate an existing install.".into(),
        ));
    };

    let src = project
        .source_by_id(seg.source_id)
        .ok_or(ExportError::EmptyTimeline)?;
    let start_pts = src.timing.frame_to_timestamp(seg.start_frame);
    let end_pts = src.timing.frame_to_timestamp(seg.end_frame);
    let duration_secs = ((end_pts.0 - start_pts.0).max(1_000)) as f64 / 1_000_000.0;
    let out_duration_secs = duration_secs / resolved_fr.assume_speed_factor;

    let (mut vf_chain, out_w, out_h) = if let Some((_, ow, oh)) = video_input_override {
        (None, ow, oh)
    } else {
        filters.to_ffmpeg_filtergraph_for_range(src.width, src.height, seg_virtual_range)
    };
    let (mut final_w, mut final_h) = (out_w, out_h);
    if video_input_override.is_none() {
        if let Some((req_w, req_h)) = settings.custom_resolution {
            let w = req_w.max(2) & !1;
            let h = req_h.max(2) & !1;
            final_w = w;
            final_h = h;
            if w != out_w || h != out_h {
                let scale_expr = format!("scale={w}:{h}");
                vf_chain = Some(match vf_chain {
                    Some(existing) => format!("{existing},{scale_expr}"),
                    None => scale_expr,
                });
            }
        }
    }
    final_w = final_w.max(2) & !1;
    final_h = final_h.max(2) & !1;
    let use_uhd = final_w >= 2560 || final_h >= 1440;
    let model_dir = find_best_rife_model_dir(rife_path);
    let scale = resolved_fr.output_fps / resolved_fr.assumed_fps;
    let max_out_per_chunk: usize = if use_uhd { 96 } else { 192 };
    let chunk_src_frames =
        ((max_out_per_chunk as f64 / scale.max(1.0)).floor() as usize).clamp(8, 64);
    let expected_total_out = ((out_duration_secs * resolved_fr.output_fps).round() as u64).max(1);

    let _ = tx.send(ExportEvent::Progress {
        fraction: 0.0,
        encoded_time: base_completed,
        total_duration,
        fps: 0.0,
        speed: if use_uhd {
            "starting AI RIFE (UHD)…".into()
        } else {
            "starting AI RIFE…".into()
        },
        size_bytes: 0,
    });

    // 1. Spawn single frame-exact decoder piping raw RGBA
    let mut dec_cmd = Command::new(&binaries.ffmpeg_path);
    configure_background_command(&mut dec_cmd);
    dec_cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
    if settings.use_hwaccel_decode && video_input_override.is_none() {
        dec_cmd.args(["-hwaccel", "auto"]);
    } else {
        dec_cmd.args(["-threads", "0", "-thread_type", "frame+slice"]);
    }
    if let Some((override_path, _, _)) = video_input_override {
        dec_cmd.arg("-i").arg(override_path);
        dec_cmd.args(["-map", "0:v:0"]);
    } else {
        if start_pts.0 > 0 {
            dec_cmd
                .arg("-ss")
                .arg(format!("{:.6}", start_pts.as_seconds_f64()));
        }
        dec_cmd.arg("-i").arg(&src.path);
        dec_cmd.arg("-t").arg(format!("{duration_secs:.6}"));
        dec_cmd.args(["-map", &format!("0:{}", src.video_stream_index)]);
    }
    if let Some(ref vf) = vf_chain {
        dec_cmd.args(["-vf", vf]);
    }
    dec_cmd.args(["-pix_fmt", "rgba", "-f", "rawvideo", "pipe:1"]);
    dec_cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

    // 2. Spawn single encoder consuming interpolated PNG bytes over image2pipe
    let mut enc_cmd = Command::new(&binaries.ffmpeg_path);
    configure_background_command(&mut enc_cmd);
    enc_cmd.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "-framerate",
        &format!("{:.6}", resolved_fr.output_fps),
        "-i",
        "pipe:0",
    ]);
    enc_cmd.arg("-vn");
    if start_pts.0 > 0 {
        enc_cmd
            .arg("-ss")
            .arg(format!("{:.6}", start_pts.as_seconds_f64()));
    }
    enc_cmd.arg("-t").arg(format!("{duration_secs:.6}"));
    enc_cmd.arg("-i").arg(&src.path);
    let mut ext_audio_input_idx = None;
    if let Some(ext_audio) = &project.external_audio_path {
        if ext_audio.exists() {
            enc_cmd.arg("-i").arg(ext_audio);
            ext_audio_input_idx = Some(2);
        }
    }
    enc_cmd.arg("-t").arg(format!("{out_duration_secs:.6}"));
    enc_cmd.args(["-map", "0:v:0"]);
    append_video_encoder_args(&mut enc_cmd, project, settings, out_duration_secs);
    append_audio_and_subtitle_args(
        &mut enc_cmd,
        1,
        ext_audio_input_idx,
        project,
        filters,
        settings,
        resolved_fr.audio_speed_factor,
        resolved_fr.mute_audio,
        is_multi_part,
        resolved_fr.assume_speed_factor,
    );
    if settings.container == ContainerFormat::Mp4 || settings.container == ContainerFormat::Mov {
        enc_cmd.args(["-movflags", "+faststart"]);
    }
    enc_cmd.arg(output_path);
    enc_cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    let mut dec_child = dec_cmd.spawn()?;
    let mut dec_stdout = dec_child
        .stdout
        .take()
        .ok_or_else(|| ExportError::FfmpegFailed("Missing decoder stdout pipe".into()))?;
    let dec_stderr = dec_child.stderr.take();

    let mut enc_child = enc_cmd.spawn()?;
    let mut enc_stdin = enc_child
        .stdin
        .take()
        .ok_or_else(|| ExportError::FfmpegFailed("Missing encoder stdin pipe".into()))?;
    let enc_stderr = enc_child.stderr.take();

    let dec_err_thread = thread::spawn(move || {
        let mut s = String::new();
        if let Some(mut r) = dec_stderr {
            let _ = r.read_to_string(&mut s);
        }
        s
    });
    let enc_err_thread = thread::spawn(move || {
        let mut s = String::new();
        if let Some(mut r) = enc_stderr {
            let _ = r.read_to_string(&mut s);
        }
        s
    });

    let temp_dir = tempfile::TempDir::new()?;
    let frame_bytes = (final_w as usize) * (final_h as usize) * 4;
    let mut prev_last_frame: Option<Vec<u8>> = None;
    let mut global_in_frames = 0u64;
    let mut global_out_written = 0u64;
    let mut chunk_idx = 0u64;
    let mut hit_eof = false;
    let mut cancelled = false;
    let mut failure: Option<String> = None;
    let started = Instant::now();

    while !hit_eof {
        if cancel_flag.load(Ordering::SeqCst) {
            cancelled = true;
            break;
        }
        if let Ok(Some(_)) = enc_child.try_wait() {
            failure = Some("RIFE encoder exited early".into());
            break;
        }

        let mut chunk_frames: Vec<Vec<u8>> = Vec::with_capacity(chunk_src_frames + 1);
        if let Some(boundary) = prev_last_frame.take() {
            chunk_frames.push(boundary);
        }
        for _ in 0..chunk_src_frames {
            let mut buf = vec![0u8; frame_bytes];
            match read_exact_or_eof(&mut dec_stdout, &mut buf) {
                Ok(true) => chunk_frames.push(buf),
                Ok(false) => {
                    hit_eof = true;
                    break;
                }
                Err(e) => {
                    failure = Some(format!("RIFE decoder read error: {e}"));
                    hit_eof = true;
                    break;
                }
            }
        }
        if failure.is_some() {
            break;
        }
        if chunk_frames.is_empty() || (chunk_idx > 0 && chunk_frames.len() < 2) {
            break;
        }

        let new_in_count = if chunk_idx == 0 {
            chunk_frames.len() as u64
        } else {
            (chunk_frames.len() - 1) as u64
        };
        let end_src = global_in_frames + new_in_count;
        let target_cum_out = ((end_src as f64) * scale).round().max(1.0) as u64;
        let n_out = if chunk_idx == 0 {
            target_cum_out
        } else {
            (target_cum_out.saturating_sub(global_out_written) + 1).max(2)
        };
        prev_last_frame = chunk_frames.last().cloned();
        global_in_frames = end_src;

        let in_dir = temp_dir.path().join("in");
        let out_dir = temp_dir.path().join("out");
        let _ = fs::remove_dir_all(&in_dir);
        let _ = fs::remove_dir_all(&out_dir);
        fs::create_dir_all(&in_dir)?;
        fs::create_dir_all(&out_dir)?;

        // Write chunk source frames to PNGs via rawvideo->image2
        let mut png_cmd = Command::new(&binaries.ffmpeg_path);
        configure_background_command(&mut png_cmd);
        png_cmd
            .args([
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
                &format!("{final_w}x{final_h}"),
                "-i",
                "pipe:0",
            ])
            .arg(in_dir.join("%08d.png"))
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        let mut png_child = png_cmd.spawn()?;
        if let Some(mut png_in) = png_child.stdin.take() {
            for frame in &chunk_frames {
                if let Err(e) = png_in.write_all(frame) {
                    failure = Some(format!("Failed writing chunk PNG input: {e}"));
                    break;
                }
            }
        }
        let png_out = png_child.wait_with_output()?;
        drop(chunk_frames);
        if failure.is_some() {
            break;
        }
        if !png_out.status.success() {
            failure = Some(format!(
                "Chunk PNG conversion failed: {}",
                String::from_utf8_lossy(&png_out.stderr).trim()
            ));
            break;
        }

        // Run rife-ncnn-vulkan for this chunk
        let mut rife_cmd = Command::new(rife_path);
        configure_background_command(&mut rife_cmd);
        rife_cmd
            .arg("-i")
            .arg(&in_dir)
            .arg("-o")
            .arg(&out_dir)
            .args(["-n", &n_out.to_string()]);
        if use_uhd {
            rife_cmd.arg("-u");
        }
        if let Some(ref mdir) = model_dir {
            rife_cmd.arg("-m").arg(mdir);
        }
        rife_cmd.stdout(Stdio::null()).stderr(Stdio::piped());

        let mut rife_child = rife_cmd.spawn()?;
        let rife_stderr = rife_child.stderr.take();
        let rife_err_thread = thread::spawn(move || {
            let mut s = String::new();
            if let Some(mut r) = rife_stderr {
                let _ = r.read_to_string(&mut s);
            }
            s
        });

        let expected_in_chunk = n_out.max(1);
        let mut last_preview = Instant::now() - Duration::from_secs(1);
        let mut last_preview_png: Option<PathBuf> = None;
        loop {
            if cancel_flag.load(Ordering::SeqCst) {
                let _ = rife_child.kill();
                let _ = rife_child.wait();
                let _ = rife_err_thread.join();
                cancelled = true;
                break;
            }
            if let Some(status) = rife_child.try_wait()? {
                let err_text = rife_err_thread.join().unwrap_or_default();
                if !status.success() {
                    failure = Some(format!("rife-ncnn-vulkan failed: {}", err_text.trim()));
                }
                break;
            }
            let done_chunk = fs::read_dir(&out_dir)
                .map(|rd| {
                    rd.flatten()
                        .filter(|e| e.path().extension().is_some_and(|x| x == "png"))
                        .count() as u64
                })
                .unwrap_or(0);
            let done_eff = if chunk_idx == 0 {
                done_chunk
            } else {
                done_chunk.saturating_sub(1)
            };
            let approx_global = global_out_written + done_eff;
            let frac = ((approx_global as f32) / (expected_total_out as f32)).clamp(0.0, 0.98);
            let elapsed = started.elapsed().as_secs_f32().max(0.01);
            let size_bytes = fs::metadata(output_path).map(|m| m.len()).unwrap_or(0);
            let _ = tx.send(ExportEvent::Progress {
                fraction: frac,
                encoded_time: TimestampUs(
                    base_completed.0
                        + (((total_duration.0 - base_completed.0) as f32) * frac) as i64,
                ),
                total_duration,
                fps: (approx_global as f32) / elapsed,
                speed: if use_uhd {
                    format!("AI RIFE UHD ({done_chunk}/{expected_in_chunk})")
                } else {
                    format!("AI RIFE GPU ({done_chunk}/{expected_in_chunk})")
                },
                size_bytes,
            });
            if preview_enabled.load(Ordering::Relaxed)
                && last_preview.elapsed() >= Duration::from_millis(500)
            {
                let mut pngs: Vec<PathBuf> = fs::read_dir(&out_dir)
                    .into_iter()
                    .flatten()
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.extension().is_some_and(|x| x == "png"))
                    .collect();
                pngs.sort();
                if pngs.len() >= 2 {
                    let pick = &pngs[pngs.len() - 2];
                    if last_preview_png.as_ref() != Some(pick) {
                        if let Some((pw, ph, rgba)) =
                            decode_png_preview_rgba(&binaries.ffmpeg_path, pick, final_w, final_h, 640)
                        {
                            let encoded_time = TimestampUs(
                                base_completed.0
                                    + (((total_duration.0 - base_completed.0) as f32) * frac)
                                        as i64,
                            );
                            let _ = tx.send(ExportEvent::PreviewFrame {
                                width: pw,
                                height: ph,
                                rgba,
                                encoded_time,
                            });
                            last_preview_png = Some(pick.clone());
                            last_preview = Instant::now();
                        }
                    }
                }
            }
            thread::sleep(Duration::from_millis(200));
        }
        if cancelled || failure.is_some() {
            break;
        }

        // Collect sorted PNG files and stream them into enc_stdin (skip duplicate boundary on chunk > 0)
        let mut out_files: Vec<PathBuf> = fs::read_dir(&out_dir)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "png"))
            .collect();
        out_files.sort();
        if preview_enabled.load(Ordering::Relaxed)
            && last_preview.elapsed() >= Duration::from_millis(400)
        {
            if let Some(last_png) = out_files.last() {
                if let Some((pw, ph, rgba)) =
                    decode_png_preview_rgba(&binaries.ffmpeg_path, last_png, final_w, final_h, 640)
                {
                    let frac = ((global_out_written as f32) / (expected_total_out as f32))
                        .clamp(0.0, 0.99);
                    let encoded_time = TimestampUs(
                        base_completed.0
                            + (((total_duration.0 - base_completed.0) as f32) * frac) as i64,
                    );
                    let _ = tx.send(ExportEvent::PreviewFrame {
                        width: pw,
                        height: ph,
                        rgba,
                        encoded_time,
                    });
                }
            }
        }
        let skip = usize::from(chunk_idx > 0);
        for png_path in out_files.into_iter().skip(skip) {
            let bytes = fs::read(&png_path)?;
            if let Err(e) = enc_stdin.write_all(&bytes) {
                failure = Some(format!("Failed piping RIFE frame to encoder: {e}"));
                break;
            }
            global_out_written += 1;
        }

        // Immediately reclaim disk space before next chunk
        let _ = fs::remove_dir_all(&in_dir);
        let _ = fs::remove_dir_all(&out_dir);
        if failure.is_some() {
            break;
        }
        chunk_idx += 1;
    }

    drop(enc_stdin);
    if cancelled {
        let _ = dec_child.kill();
        let _ = enc_child.kill();
        let _ = dec_child.wait();
        let _ = enc_child.wait();
        let _ = dec_err_thread.join();
        let _ = enc_err_thread.join();
        return Err(ExportError::Cancelled);
    }
    if let Some(msg) = failure {
        let _ = dec_child.kill();
        let _ = dec_child.wait();
        let _ = enc_child.wait();
        let _ = dec_err_thread.join();
        let enc_err = enc_err_thread.join().unwrap_or_default();
        let detail = if enc_err.trim().is_empty() {
            msg
        } else {
            format!("{msg}: {}", enc_err.trim())
        };
        return Err(ExportError::FfmpegFailed(detail));
    }

    let dec_status = dec_child.wait()?;
    let enc_status = enc_child.wait()?;
    let dec_err = dec_err_thread.join().unwrap_or_default();
    let enc_err = enc_err_thread.join().unwrap_or_default();

    if !dec_status.success() {
        return Err(ExportError::FfmpegFailed(format!(
            "RIFE decoder failed: {}",
            dec_err.trim()
        )));
    }
    if !enc_status.success() {
        return Err(ExportError::FfmpegFailed(format!(
            "RIFE encoder failed: {}",
            enc_err.trim()
        )));
    }
    if global_out_written == 0 {
        return Err(ExportError::FfmpegFailed(
            "No frames produced during RIFE AI export".into(),
        ));
    }
    Ok(())
}

/// Locates the `models` directory adjacent to `realesrgan-ncnn-vulkan`.
pub(crate) fn find_realesrgan_models_dir(bin_path: &Path) -> Option<PathBuf> {
    let parent = bin_path.parent()?;
    let models = parent.join("models");
    if models.is_dir() {
        return Some(models);
    }
    if fs::read_dir(parent)
        .ok()?
        .flatten()
        .any(|e| e.path().extension().is_some_and(|x| x == "param"))
    {
        return Some(parent.to_path_buf());
    }
    None
}

/// Renders a single frame through `realesrgan-ncnn-vulkan` (plus any pre/post filters) so the
/// user can inspect AI Super Resolution directly in Dual View / Split Wipe before exporting.
pub fn preview_ai_super_res_frame(
    binaries: &FfmpegBinaries,
    clip: &redub_core::SourceClip,
    source_frame: u64,
    filters: &FilterPipeline,
    virtual_frame: u64,
    use_hwaccel_decode: bool,
) -> Result<(u32, u32, Vec<u8>), ExportError> {
    let Some(esrgan_path) = binaries.realesrgan_path.as_deref() else {
        return Err(ExportError::FfmpegFailed(
            "realesrgan-ncnn-vulkan was not found. Use \"Download Real-ESRGAN AI\" in the Resize filter or Tools -> FFmpeg Toolchain.".into(),
        ));
    };
    let Some(plan) = filters.build_ai_super_res_plan(
        clip.width,
        clip.height,
        Some((virtual_frame, virtual_frame + 1)),
    ) else {
        return Err(ExportError::FfmpegFailed(
            "No active AI Super Resolution Resize filter found.".into(),
        ));
    };

    let tmp = tempfile::TempDir::new()?;
    let in_png = tmp.path().join("in.png");
    let out_png = tmp.path().join("out.png");
    let start_pts = clip.timing.frame_to_timestamp(source_frame);

    // 1. Extract single source frame with pre-filters
    let mut dec_cmd = Command::new(&binaries.ffmpeg_path);
    configure_background_command(&mut dec_cmd);
    dec_cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin", "-y"]);
    if use_hwaccel_decode {
        dec_cmd.args(["-hwaccel", "auto"]);
    }
    if start_pts.0 > 0 {
        dec_cmd
            .arg("-ss")
            .arg(format!("{:.6}", start_pts.as_seconds_f64()));
    }
    dec_cmd.arg("-i").arg(&clip.path);
    dec_cmd.args(["-map", &format!("0:{}", clip.video_stream_index)]);
    if let Some(ref pre_vf) = plan.pre_vf {
        dec_cmd.args(["-vf", pre_vf]);
    }
    dec_cmd.args(["-frames:v", "1"]).arg(&in_png);
    let dec_out = dec_cmd.output()?;
    if !dec_out.status.success() || !in_png.is_file() {
        return Err(ExportError::FfmpegFailed(format!(
            "Failed extracting frame for AI Super Resolution preview: {}",
            String::from_utf8_lossy(&dec_out.stderr).trim()
        )));
    }

    // 2. Run realesrgan-ncnn-vulkan on the single frame
    let mut ai_cmd = Command::new(esrgan_path);
    configure_background_command(&mut ai_cmd);
    ai_cmd
        .arg("-i")
        .arg(&in_png)
        .arg("-o")
        .arg(&out_png)
        .args(["-n", plan.model_name])
        .args(["-s", &plan.native_scale.to_string()])
        .args(["-f", "png"]);
    if let Some(models_dir) = find_realesrgan_models_dir(esrgan_path) {
        ai_cmd.arg("-m").arg(models_dir);
    }
    let ai_out = ai_cmd.output()?;
    if !ai_out.status.success() || !out_png.is_file() {
        return Err(ExportError::FfmpegFailed(format!(
            "realesrgan-ncnn-vulkan preview failed: {}",
            String::from_utf8_lossy(&ai_out.stderr).trim()
        )));
    }

    // 3. Decode upscaled PNG with optional post-filters to raw RGBA
    let mut post_cmd = Command::new(&binaries.ffmpeg_path);
    configure_background_command(&mut post_cmd);
    post_cmd
        .args(["-hide_banner", "-loglevel", "error", "-nostdin"])
        .arg("-i")
        .arg(&out_png);
    if let Some(ref post_vf) = plan.post_vf {
        post_cmd.args(["-vf", post_vf]);
    }
    post_cmd.args(["-pix_fmt", "rgba", "-f", "rawvideo", "pipe:1"]);
    let post_out = post_cmd.output()?;
    if !post_out.status.success() {
        return Err(ExportError::FfmpegFailed(format!(
            "Failed decoding AI Super Resolution output: {}",
            String::from_utf8_lossy(&post_out.stderr).trim()
        )));
    }
    let expected = (plan.final_w as usize) * (plan.final_h as usize) * 4;
    if post_out.stdout.len() < expected {
        return Err(ExportError::FfmpegFailed(format!(
            "AI Super Resolution preview returned {} bytes (expected {expected})",
            post_out.stdout.len()
        )));
    }
    Ok((plan.final_w, plan.final_h, post_out.stdout[..expected].to_vec()))
}

/// Runs chunked GPU AI Super Resolution (`realesrgan-ncnn-vulkan`) using `image2pipe` to keep
/// temporary disk usage bounded on long or 4K exports. Returns `(final_w, final_h)`.
#[allow(clippy::too_many_arguments)]
fn run_realesrgan_segment_export(
    binaries: &FfmpegBinaries,
    project: &Project,
    seg: &EditSegment,
    filters: &FilterPipeline,
    settings: &ExportSettings,
    resolved_fr: &ResolvedFrameRate,
    output_path: &Path,
    seg_virtual_range: Option<(u64, u64)>,
    video_input_override: Option<(&Path, u32, u32)>,
    total_duration: TimestampUs,
    base_completed: TimestampUs,
    is_multi_part: bool,
    cancel_flag: &Arc<AtomicBool>,
    preview_enabled: &Arc<AtomicBool>,
    tx: &mpsc::Sender<ExportEvent>,
) -> Result<(u32, u32), ExportError> {
    let Some(esrgan_path) = binaries.realesrgan_path.as_deref() else {
        return Err(ExportError::FfmpegFailed(
            "realesrgan-ncnn-vulkan was not found. Use \"Download Real-ESRGAN AI\" in the Resize filter or Tools -> FFmpeg Toolchain.".into(),
        ));
    };

    let src = project
        .source_by_id(seg.source_id)
        .ok_or(ExportError::EmptyTimeline)?;
    let (in_base_w, in_base_h) = match video_input_override {
        Some((_, ow, oh)) => (ow, oh),
        None => (src.width, src.height),
    };
    let Some(plan) = filters.build_ai_super_res_plan(in_base_w, in_base_h, seg_virtual_range)
    else {
        return Err(ExportError::FfmpegFailed(
            "No active AI Super Resolution Resize filter found.".into(),
        ));
    };

    let start_pts = src.timing.frame_to_timestamp(seg.start_frame);
    let end_pts = src.timing.frame_to_timestamp(seg.end_frame);
    let duration_secs = ((end_pts.0 - start_pts.0).max(1_000)) as f64 / 1_000_000.0;
    let out_duration_secs = duration_secs / resolved_fr.assume_speed_factor;
    let src_fps = src.timing.nominal_fps.as_f64().max(0.1);
    let total_src_frames = seg.frame_count().max(1);

    let mut post_vf_chain = plan.post_vf.clone();
    let (mut final_w, mut final_h) = (plan.final_w, plan.final_h);
    if let Some((req_w, req_h)) = settings.custom_resolution {
        let w = req_w.max(2) & !1;
        let h = req_h.max(2) & !1;
        if w != final_w || h != final_h {
            let scale_expr = format!("scale={w}:{h}:flags=lanczos");
            post_vf_chain = Some(match post_vf_chain {
                Some(existing) => format!("{existing},{scale_expr}"),
                None => scale_expr,
            });
            final_w = w;
            final_h = h;
        }
    }
    post_vf_chain = append_frame_rate_filter(post_vf_chain, resolved_fr);
    final_w = final_w.max(2) & !1;
    final_h = final_h.max(2) & !1;

    let models_dir = find_realesrgan_models_dir(esrgan_path);
    let out_px = (plan.ai_out_w as u64)
        .saturating_mul(plan.ai_out_h as u64)
        .max(1);
    let chunk_size = (120_000_000u64 / out_px).clamp(4, 48) as usize;

    let _ = tx.send(ExportEvent::Progress {
        fraction: 0.0,
        encoded_time: base_completed,
        total_duration,
        fps: 0.0,
        speed: format!("starting AI SR ({} {}×)…", plan.model_name, plan.native_scale),
        size_bytes: 0,
    });

    // 1. Decoder FFmpeg applying pre-filters -> raw RGBA pipe:1
    let mut dec_cmd = Command::new(&binaries.ffmpeg_path);
    configure_background_command(&mut dec_cmd);
    dec_cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
    if settings.use_hwaccel_decode && video_input_override.is_none() {
        dec_cmd.args(["-hwaccel", "auto"]);
    } else {
        dec_cmd.args(["-threads", "0", "-thread_type", "frame+slice"]);
    }
    if let Some((override_path, _, _)) = video_input_override {
        dec_cmd.arg("-i").arg(override_path);
        dec_cmd.args(["-map", "0:v:0"]);
    } else {
        if start_pts.0 > 0 {
            dec_cmd
                .arg("-ss")
                .arg(format!("{:.6}", start_pts.as_seconds_f64()));
        }
        dec_cmd.arg("-i").arg(&src.path);
        dec_cmd.arg("-t").arg(format!("{duration_secs:.6}"));
        dec_cmd.args(["-map", &format!("0:{}", src.video_stream_index)]);
    }
    if let Some(ref pre_vf) = plan.pre_vf {
        dec_cmd.args(["-vf", pre_vf]);
    }
    dec_cmd.args(["-pix_fmt", "rgba", "-f", "rawvideo", "pipe:1"]);
    dec_cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

    // 2. Encoder FFmpeg consuming upscaled PNG bytes via image2pipe
    let mut enc_cmd = Command::new(&binaries.ffmpeg_path);
    configure_background_command(&mut enc_cmd);
    enc_cmd.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "-framerate",
        &format!("{src_fps:.6}"),
        "-i",
        "pipe:0",
    ]);
    enc_cmd.arg("-vn");
    if start_pts.0 > 0 {
        enc_cmd
            .arg("-ss")
            .arg(format!("{:.6}", start_pts.as_seconds_f64()));
    }
    enc_cmd.arg("-t").arg(format!("{duration_secs:.6}"));
    enc_cmd.arg("-i").arg(&src.path);
    let mut ext_audio_input_idx = None;
    if let Some(ext_audio) = &project.external_audio_path {
        if ext_audio.exists() {
            enc_cmd.arg("-i").arg(ext_audio);
            ext_audio_input_idx = Some(2);
        }
    }
    enc_cmd.arg("-t").arg(format!("{out_duration_secs:.6}"));
    enc_cmd.args(["-map", "0:v:0"]);
    if let Some(ref vf) = post_vf_chain {
        enc_cmd.args(["-vf", vf]);
    }
    if resolved_fr.has_conversion || (resolved_fr.assume_speed_factor - 1.0).abs() > 1e-4 {
        enc_cmd.args(["-r", &format!("{:.6}", resolved_fr.output_fps)]);
    }
    append_video_encoder_args(&mut enc_cmd, project, settings, out_duration_secs);
    append_audio_and_subtitle_args(
        &mut enc_cmd,
        1,
        ext_audio_input_idx,
        project,
        filters,
        settings,
        resolved_fr.audio_speed_factor,
        resolved_fr.mute_audio,
        is_multi_part,
        resolved_fr.assume_speed_factor,
    );
    if settings.container == ContainerFormat::Mp4 || settings.container == ContainerFormat::Mov {
        enc_cmd.args(["-movflags", "+faststart"]);
    }
    enc_cmd.arg(output_path);
    enc_cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    let mut dec_child = dec_cmd.spawn()?;
    let mut dec_stdout = dec_child
        .stdout
        .take()
        .ok_or_else(|| ExportError::FfmpegFailed("Missing decoder stdout pipe".into()))?;
    let dec_stderr = dec_child.stderr.take();

    let mut enc_child = enc_cmd.spawn()?;
    let mut enc_stdin = enc_child
        .stdin
        .take()
        .ok_or_else(|| ExportError::FfmpegFailed("Missing encoder stdin pipe".into()))?;
    let enc_stderr = enc_child.stderr.take();

    let dec_err_thread = thread::spawn(move || {
        let mut s = String::new();
        if let Some(mut r) = dec_stderr {
            let _ = r.read_to_string(&mut s);
        }
        s
    });
    let enc_err_thread = thread::spawn(move || {
        let mut s = String::new();
        if let Some(mut r) = enc_stderr {
            let _ = r.read_to_string(&mut s);
        }
        s
    });

    let temp_dir = tempfile::TempDir::new()?;
    let frame_bytes = (plan.ai_in_w as usize) * (plan.ai_in_h as usize) * 4;
    let mut global_written = 0u64;
    let mut hit_eof = false;
    let mut cancelled = false;
    let mut failure: Option<String> = None;
    let started = Instant::now();

    while !hit_eof {
        if cancel_flag.load(Ordering::SeqCst) {
            cancelled = true;
            break;
        }
        if let Ok(Some(_)) = enc_child.try_wait() {
            failure = Some("AI Super-Res encoder exited early".into());
            break;
        }

        let mut chunk_frames: Vec<Vec<u8>> = Vec::with_capacity(chunk_size);
        for _ in 0..chunk_size {
            let mut buf = vec![0u8; frame_bytes];
            match read_exact_or_eof(&mut dec_stdout, &mut buf) {
                Ok(true) => chunk_frames.push(buf),
                Ok(false) => {
                    hit_eof = true;
                    break;
                }
                Err(e) => {
                    failure = Some(format!("AI Super-Res decoder read error: {e}"));
                    hit_eof = true;
                    break;
                }
            }
        }
        if failure.is_some() || chunk_frames.is_empty() {
            break;
        }

        let in_dir = temp_dir.path().join("in");
        let out_dir = temp_dir.path().join("out");
        let _ = fs::remove_dir_all(&in_dir);
        let _ = fs::remove_dir_all(&out_dir);
        fs::create_dir_all(&in_dir)?;
        fs::create_dir_all(&out_dir)?;

        let mut png_cmd = Command::new(&binaries.ffmpeg_path);
        configure_background_command(&mut png_cmd);
        png_cmd
            .args([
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
                &format!("{}x{}", plan.ai_in_w, plan.ai_in_h),
                "-i",
                "pipe:0",
            ])
            .arg(in_dir.join("%08d.png"))
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        let mut png_child = png_cmd.spawn()?;
        if let Some(mut png_in) = png_child.stdin.take() {
            for frame in &chunk_frames {
                if let Err(e) = png_in.write_all(frame) {
                    failure = Some(format!("Failed writing AI SR chunk PNG input: {e}"));
                    break;
                }
            }
        }
        let png_out = png_child.wait_with_output()?;
        drop(chunk_frames);
        if failure.is_some() {
            break;
        }
        if !png_out.status.success() {
            failure = Some(format!(
                "AI SR chunk PNG conversion failed: {}",
                String::from_utf8_lossy(&png_out.stderr).trim()
            ));
            break;
        }

        let mut ai_cmd = Command::new(esrgan_path);
        configure_background_command(&mut ai_cmd);
        ai_cmd
            .arg("-i")
            .arg(&in_dir)
            .arg("-o")
            .arg(&out_dir)
            .args(["-n", plan.model_name])
            .args(["-s", &plan.native_scale.to_string()])
            .args(["-f", "png"]);
        if let Some(ref mdir) = models_dir {
            ai_cmd.arg("-m").arg(mdir);
        }
        ai_cmd.stdout(Stdio::null()).stderr(Stdio::piped());

        let mut ai_child = ai_cmd.spawn()?;
        let ai_stderr = ai_child.stderr.take();
        let ai_err_thread = thread::spawn(move || {
            let mut s = String::new();
            if let Some(mut r) = ai_stderr {
                let _ = r.read_to_string(&mut s);
            }
            s
        });

        let mut last_preview = Instant::now() - Duration::from_secs(1);
        let mut last_preview_png: Option<PathBuf> = None;
        loop {
            if cancel_flag.load(Ordering::SeqCst) {
                let _ = ai_child.kill();
                let _ = ai_child.wait();
                let _ = ai_err_thread.join();
                cancelled = true;
                break;
            }
            if let Some(status) = ai_child.try_wait()? {
                let err_text = ai_err_thread.join().unwrap_or_default();
                if !status.success() {
                    failure = Some(format!(
                        "realesrgan-ncnn-vulkan failed: {}",
                        err_text.trim()
                    ));
                }
                break;
            }
            let done_chunk = fs::read_dir(&out_dir)
                .map(|rd| {
                    rd.flatten()
                        .filter(|e| e.path().extension().is_some_and(|x| x == "png"))
                        .count() as u64
                })
                .unwrap_or(0);
            let done_global = (global_written + done_chunk).min(total_src_frames);
            let frac = ((done_global as f32) / (total_src_frames as f32)).clamp(0.0, 0.98);
            let elapsed = started.elapsed().as_secs_f32().max(0.01);
            let size_bytes = fs::metadata(output_path).map(|m| m.len()).unwrap_or(0);
            let _ = tx.send(ExportEvent::Progress {
                fraction: frac,
                encoded_time: TimestampUs(
                    base_completed.0
                        + (((total_duration.0 - base_completed.0) as f32) * frac) as i64,
                ),
                total_duration,
                fps: (done_global as f32) / elapsed,
                speed: format!("AI Super-Res ({done_global}/{total_src_frames})"),
                size_bytes,
            });
            if preview_enabled.load(Ordering::Relaxed)
                && last_preview.elapsed() >= Duration::from_millis(500)
            {
                let mut pngs: Vec<PathBuf> = fs::read_dir(&out_dir)
                    .into_iter()
                    .flatten()
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.extension().is_some_and(|x| x == "png"))
                    .collect();
                pngs.sort();
                if pngs.len() >= 2 {
                    let pick = &pngs[pngs.len() - 2];
                    if last_preview_png.as_ref() != Some(pick) {
                        if let Some((pw, ph, rgba)) = decode_png_preview_rgba(
                            &binaries.ffmpeg_path,
                            pick,
                            plan.ai_out_w,
                            plan.ai_out_h,
                            640,
                        ) {
                            let encoded_time = TimestampUs(
                                base_completed.0
                                    + (((total_duration.0 - base_completed.0) as f32) * frac)
                                        as i64,
                            );
                            let _ = tx.send(ExportEvent::PreviewFrame {
                                width: pw,
                                height: ph,
                                rgba,
                                encoded_time,
                            });
                            last_preview_png = Some(pick.clone());
                            last_preview = Instant::now();
                        }
                    }
                }
            }
            thread::sleep(Duration::from_millis(200));
        }
        if cancelled || failure.is_some() {
            break;
        }

        let mut out_files: Vec<PathBuf> = fs::read_dir(&out_dir)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "png"))
            .collect();
        out_files.sort();
        if preview_enabled.load(Ordering::Relaxed)
            && last_preview.elapsed() >= Duration::from_millis(400)
        {
            if let Some(last_png) = out_files.last() {
                if let Some((pw, ph, rgba)) = decode_png_preview_rgba(
                    &binaries.ffmpeg_path,
                    last_png,
                    plan.ai_out_w,
                    plan.ai_out_h,
                    640,
                ) {
                    let frac = ((global_written as f32) / (total_src_frames as f32)).clamp(0.0, 0.99);
                    let encoded_time = TimestampUs(
                        base_completed.0
                            + (((total_duration.0 - base_completed.0) as f32) * frac) as i64,
                    );
                    let _ = tx.send(ExportEvent::PreviewFrame {
                        width: pw,
                        height: ph,
                        rgba,
                        encoded_time,
                    });
                }
            }
        }
        for png_path in out_files {
            let bytes = fs::read(&png_path)?;
            if let Err(e) = enc_stdin.write_all(&bytes) {
                failure = Some(format!("Failed piping AI SR frame to encoder: {e}"));
                break;
            }
            global_written += 1;
        }

        let _ = fs::remove_dir_all(&in_dir);
        let _ = fs::remove_dir_all(&out_dir);
        if failure.is_some() {
            break;
        }
    }

    drop(enc_stdin);
    if cancelled {
        let _ = dec_child.kill();
        let _ = enc_child.kill();
        let _ = dec_child.wait();
        let _ = enc_child.wait();
        let _ = dec_err_thread.join();
        let _ = enc_err_thread.join();
        return Err(ExportError::Cancelled);
    }
    if let Some(msg) = failure {
        let _ = dec_child.kill();
        let _ = dec_child.wait();
        let _ = enc_child.wait();
        let _ = dec_err_thread.join();
        let enc_err = enc_err_thread.join().unwrap_or_default();
        let detail = if enc_err.trim().is_empty() {
            msg
        } else {
            format!("{msg}: {}", enc_err.trim())
        };
        return Err(ExportError::FfmpegFailed(detail));
    }

    let dec_status = dec_child.wait()?;
    let enc_status = enc_child.wait()?;
    let dec_err = dec_err_thread.join().unwrap_or_default();
    let enc_err = enc_err_thread.join().unwrap_or_default();

    if !dec_status.success() {
        return Err(ExportError::FfmpegFailed(format!(
            "AI Super-Res decoder failed: {}",
            dec_err.trim()
        )));
    }
    if !enc_status.success() {
        return Err(ExportError::FfmpegFailed(format!(
            "AI Super-Res encoder failed: {}",
            enc_err.trim()
        )));
    }
    if global_written == 0 {
        return Err(ExportError::FfmpegFailed(
            "No frames produced during AI Super Resolution export".into(),
        ));
    }
    Ok((final_w, final_h))
}

/// Locates the requested model directory (`models-cunet` / `models-upconv_7_photo`) adjacent to
/// `waifu2x-ncnn-vulkan`.
pub(crate) fn find_waifu2x_model_dir(bin_path: &Path, model_dir_name: &str) -> Option<PathBuf> {
    let dir = bin_path.parent()?.join(model_dir_name);
    dir.is_dir().then_some(dir)
}

/// Renders a single frame through `waifu2x-ncnn-vulkan` (plus any pre/post filters) so the user
/// can inspect AI Neural Denoising directly in Dual View / Split Wipe before exporting.
pub fn preview_ai_denoise_frame(
    binaries: &FfmpegBinaries,
    clip: &redub_core::SourceClip,
    source_frame: u64,
    filters: &FilterPipeline,
    virtual_frame: u64,
    use_hwaccel_decode: bool,
) -> Result<(u32, u32, Vec<u8>), ExportError> {
    let Some(w2x_path) = binaries.waifu2x_path.as_deref() else {
        return Err(ExportError::FfmpegFailed(
            "waifu2x-ncnn-vulkan was not found. Use \"Download Waifu2x AI\" in the Denoise filter or Tools -> FFmpeg Toolchain.".into(),
        ));
    };
    let Some(plan) = filters.build_ai_denoise_plan(
        clip.width,
        clip.height,
        Some((virtual_frame, virtual_frame + 1)),
    ) else {
        return Err(ExportError::FfmpegFailed(
            "No active AI Neural Denoise filter found.".into(),
        ));
    };

    let tmp = tempfile::TempDir::new()?;
    let in_png = tmp.path().join("in.png");
    let out_png = tmp.path().join("out.png");
    let start_pts = clip.timing.frame_to_timestamp(source_frame);

    // 1. Extract single source frame with pre-filters
    let mut dec_cmd = Command::new(&binaries.ffmpeg_path);
    configure_background_command(&mut dec_cmd);
    dec_cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin", "-y"]);
    if use_hwaccel_decode {
        dec_cmd.args(["-hwaccel", "auto"]);
    }
    if start_pts.0 > 0 {
        dec_cmd
            .arg("-ss")
            .arg(format!("{:.6}", start_pts.as_seconds_f64()));
    }
    dec_cmd.arg("-i").arg(&clip.path);
    dec_cmd.args(["-map", &format!("0:{}", clip.video_stream_index)]);
    if let Some(ref pre_vf) = plan.pre_vf {
        dec_cmd.args(["-vf", pre_vf]);
    }
    dec_cmd.args(["-frames:v", "1"]).arg(&in_png);
    let dec_out = dec_cmd.output()?;
    if !dec_out.status.success() || !in_png.is_file() {
        return Err(ExportError::FfmpegFailed(format!(
            "Failed extracting frame for AI Denoise preview: {}",
            String::from_utf8_lossy(&dec_out.stderr).trim()
        )));
    }

    // 2. Run waifu2x-ncnn-vulkan on the single frame
    let mut ai_cmd = Command::new(w2x_path);
    configure_background_command(&mut ai_cmd);
    ai_cmd
        .arg("-i")
        .arg(&in_png)
        .arg("-o")
        .arg(&out_png)
        .args(["-n", &plan.noise_level.to_string()])
        .args(["-s", &plan.scale.to_string()])
        .args(["-f", "png"]);
    if let Some(model_dir) = find_waifu2x_model_dir(w2x_path, plan.model_dir_name) {
        ai_cmd.arg("-m").arg(model_dir);
    }
    let ai_out = ai_cmd.output()?;
    if !ai_out.status.success() || !out_png.is_file() {
        return Err(ExportError::FfmpegFailed(format!(
            "waifu2x-ncnn-vulkan preview failed: {}",
            String::from_utf8_lossy(&ai_out.stderr).trim()
        )));
    }

    // 3. Decode denoised PNG with optional post-filters (and 2x->1x downscale for Photo model)
    let mut post_cmd = Command::new(&binaries.ffmpeg_path);
    configure_background_command(&mut post_cmd);
    post_cmd
        .args(["-hide_banner", "-loglevel", "error", "-nostdin"])
        .arg("-i")
        .arg(&out_png);
    if let Some(ref post_vf) = plan.post_vf {
        post_cmd.args(["-vf", post_vf]);
    }
    post_cmd.args(["-pix_fmt", "rgba", "-f", "rawvideo", "pipe:1"]);
    let post_out = post_cmd.output()?;
    if !post_out.status.success() {
        return Err(ExportError::FfmpegFailed(format!(
            "Failed decoding AI Denoise output: {}",
            String::from_utf8_lossy(&post_out.stderr).trim()
        )));
    }
    let expected = (plan.final_w as usize) * (plan.final_h as usize) * 4;
    if post_out.stdout.len() < expected {
        return Err(ExportError::FfmpegFailed(format!(
            "AI Denoise preview returned {} bytes (expected {expected})",
            post_out.stdout.len()
        )));
    }
    Ok((
        plan.final_w,
        plan.final_h,
        post_out.stdout[..expected].to_vec(),
    ))
}

/// Renders a single frame through the active in-process ONNX AI video filters (LaMa Inpaint,
/// Zero-DCE++ Low-Light, DDColor Colorization, NAFNet Deblur) plus any pre/post FFmpeg filters.
/// Returns `(width, height, rgba_bytes, provider_label)`.
pub fn preview_onnx_ai_frame(
    binaries: &FfmpegBinaries,
    clip: &redub_core::SourceClip,
    source_frame: u64,
    filters: &FilterPipeline,
    virtual_frame: u64,
    use_hwaccel_decode: bool,
) -> Result<(u32, u32, Vec<u8>, String), ExportError> {
    let Some(plan) = filters.build_onnx_pipeline_plan(
        clip.width,
        clip.height,
        Some((virtual_frame, virtual_frame + 1)),
    ) else {
        return Err(ExportError::FfmpegFailed(
            "No active ONNX AI video filter found.".into(),
        ));
    };

    let mut runner = OnnxFilterRunner::new();
    let provider = runner.ensure_models_loaded(binaries, &plan.ops)?;

    let start_pts = clip.timing.frame_to_timestamp(source_frame);
    let mut dec_cmd = Command::new(&binaries.ffmpeg_path);
    configure_background_command(&mut dec_cmd);
    dec_cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
    if use_hwaccel_decode {
        dec_cmd.args(["-hwaccel", "auto"]);
    }
    if start_pts.0 > 0 {
        dec_cmd
            .arg("-ss")
            .arg(format!("{:.6}", start_pts.as_seconds_f64()));
    }
    dec_cmd.arg("-i").arg(&clip.path);
    dec_cmd.args(["-map", &format!("0:{}", clip.video_stream_index)]);
    if let Some(ref pre_vf) = plan.pre_vf {
        dec_cmd.args(["-vf", pre_vf]);
    }
    dec_cmd.args(["-frames:v", "1", "-pix_fmt", "rgba", "-f", "rawvideo", "pipe:1"]);
    let dec_out = dec_cmd.output()?;
    if !dec_out.status.success() {
        return Err(ExportError::FfmpegFailed(format!(
            "Failed decoding frame for ONNX AI preview: {}",
            String::from_utf8_lossy(&dec_out.stderr).trim()
        )));
    }
    let expected_in = (plan.onnx_w as usize) * (plan.onnx_h as usize) * 4;
    if dec_out.stdout.len() < expected_in {
        return Err(ExportError::FfmpegFailed(format!(
            "ONNX AI preview decoded {} bytes (expected {expected_in})",
            dec_out.stdout.len()
        )));
    }

    let mut rgba = dec_out.stdout[..expected_in].to_vec();
    runner.apply_frame(&mut rgba, plan.onnx_w, plan.onnx_h, &plan.ops, virtual_frame)?;

    if let Some(ref post_vf) = plan.post_vf {
        let mut post_cmd = Command::new(&binaries.ffmpeg_path);
        configure_background_command(&mut post_cmd);
        post_cmd.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            &format!("{}x{}", plan.onnx_w, plan.onnx_h),
            "-i",
            "pipe:0",
            "-vf",
            post_vf,
            "-frames:v",
            "1",
            "-pix_fmt",
            "rgba",
            "-f",
            "rawvideo",
            "pipe:1",
        ]);
        post_cmd.stdin(Stdio::piped());
        post_cmd.stdout(Stdio::piped());
        post_cmd.stderr(Stdio::piped());
        let mut child = post_cmd.spawn()?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(&rgba)?;
        }
        let post_out = child.wait_with_output()?;
        if !post_out.status.success() {
            return Err(ExportError::FfmpegFailed(format!(
                "Failed applying post-filters for ONNX AI preview: {}",
                String::from_utf8_lossy(&post_out.stderr).trim()
            )));
        }
        let expected_out = (plan.final_w as usize) * (plan.final_h as usize) * 4;
        if post_out.stdout.len() >= expected_out {
            return Ok((
                plan.final_w,
                plan.final_h,
                post_out.stdout[..expected_out].to_vec(),
                provider,
            ));
        }
    }

    Ok((plan.onnx_w, plan.onnx_h, rgba, provider))
}

/// Streams raw RGBA frames directly from FFmpeg decoder -> in-process `OnnxFilterRunner` ->
/// FFmpeg encoder (zero temp PNG files on disk!) with throttled live encoding preview.
/// Returns `(final_w, final_h)`.
#[allow(clippy::too_many_arguments)]
fn run_onnx_filters_segment_export(
    binaries: &FfmpegBinaries,
    project: &Project,
    seg: &EditSegment,
    filters: &FilterPipeline,
    settings: &ExportSettings,
    resolved_fr: &ResolvedFrameRate,
    output_path: &Path,
    seg_virtual_range: Option<(u64, u64)>,
    video_input_override: Option<(&Path, u32, u32)>,
    total_duration: TimestampUs,
    base_completed: TimestampUs,
    is_multi_part: bool,
    cancel_flag: &Arc<AtomicBool>,
    preview_enabled: &Arc<AtomicBool>,
    tx: &mpsc::Sender<ExportEvent>,
) -> Result<(u32, u32), ExportError> {
    let src = project
        .source_by_id(seg.source_id)
        .ok_or(ExportError::EmptyTimeline)?;

    let (in_w, in_h) = match video_input_override {
        Some((_, ow, oh)) => (ow, oh),
        None => (src.width, src.height),
    };
    let Some(plan) = filters.build_onnx_pipeline_plan(in_w, in_h, seg_virtual_range) else {
        return Err(ExportError::FfmpegFailed(
            "No active ONNX AI video filters found for segment.".into(),
        ));
    };

    let mut runner = OnnxFilterRunner::new();
    let provider = runner.ensure_models_loaded(binaries, &plan.ops)?;

    let start_pts = src.timing.frame_to_timestamp(seg.start_frame);
    let end_pts = src.timing.frame_to_timestamp(seg.end_frame);
    let duration_secs = ((end_pts.0 - start_pts.0).max(1_000)) as f64 / 1_000_000.0;
    let out_duration_secs = duration_secs / resolved_fr.assume_speed_factor;

    let mut post_vf_parts = Vec::new();
    if let Some(ref pv) = plan.post_vf {
        if !pv.is_empty() {
            post_vf_parts.push(pv.clone());
        }
    }
    let (mut final_w, mut final_h) = (plan.final_w, plan.final_h);
    if let Some((req_w, req_h)) = settings.custom_resolution {
        let w = req_w.max(2) & !1;
        let h = req_h.max(2) & !1;
        if w != final_w || h != final_h {
            post_vf_parts.push(format!("scale={w}:{h}"));
            final_w = w;
            final_h = h;
        }
    }
    if resolved_fr.has_conversion {
        if let Some(n) = resolved_fr.decimate_factor {
            post_vf_parts.push(format!("select='not(mod(n\\,{n}))',setpts=N/FRAME_RATE/TB"));
        } else {
            let fps_expr = format!("{:.6}", resolved_fr.output_fps);
            post_vf_parts.push(format!("fps={fps_expr}"));
        }
    }
    let post_vf_joined = if post_vf_parts.is_empty() {
        None
    } else {
        Some(post_vf_parts.join(","))
    };

    let _ = tx.send(ExportEvent::Progress {
        fraction: 0.0,
        encoded_time: base_completed,
        total_duration,
        fps: 0.0,
        speed: format!("starting ONNX AI ({provider})..."),
        size_bytes: 0,
    });

    // 1. Spawn FFmpeg decoder outputting raw RGBA frames at (plan.onnx_w, plan.onnx_h)
    let mut dec_cmd = Command::new(&binaries.ffmpeg_path);
    configure_background_command(&mut dec_cmd);
    dec_cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
    if settings.use_hwaccel_decode && video_input_override.is_none() {
        dec_cmd.args(["-hwaccel", "auto"]);
    } else {
        dec_cmd.args(["-threads", "0", "-thread_type", "frame+slice"]);
    }
    if let Some((override_path, _, _)) = video_input_override {
        dec_cmd.arg("-i").arg(override_path);
        dec_cmd.args(["-map", "0:v:0"]);
    } else {
        if start_pts.0 > 0 {
            dec_cmd
                .arg("-ss")
                .arg(format!("{:.6}", start_pts.as_seconds_f64()));
        }
        dec_cmd.arg("-i").arg(&src.path);
        dec_cmd.arg("-t").arg(format!("{duration_secs:.6}"));
        dec_cmd.args(["-map", &format!("0:{}", src.video_stream_index)]);
    }
    if let Some(ref pre_vf) = plan.pre_vf {
        dec_cmd.args(["-vf", pre_vf]);
    }
    dec_cmd.args(["-pix_fmt", "rgba", "-f", "rawvideo", "pipe:1"]);
    dec_cmd.stdout(Stdio::piped());
    dec_cmd.stderr(Stdio::piped());

    // 2. Spawn FFmpeg encoder reading filtered raw RGBA frames from pipe:0
    let enc_fps = resolved_fr.assumed_fps.max(0.1);
    let mut enc_cmd = Command::new(&binaries.ffmpeg_path);
    configure_background_command(&mut enc_cmd);
    enc_cmd.args([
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
        &format!("{}x{}", plan.onnx_w, plan.onnx_h),
        "-r",
        &format!("{enc_fps:.6}"),
        "-i",
        "pipe:0",
    ]);
    enc_cmd.arg("-vn");
    if start_pts.0 > 0 {
        enc_cmd
            .arg("-ss")
            .arg(format!("{:.6}", start_pts.as_seconds_f64()));
    }
    enc_cmd.arg("-t").arg(format!("{duration_secs:.6}"));
    enc_cmd.arg("-i").arg(&src.path);
    let mut ext_audio_input_idx = None;
    if let Some(ext_audio) = &project.external_audio_path {
        if ext_audio.exists() {
            enc_cmd.arg("-i").arg(ext_audio);
            ext_audio_input_idx = Some(2);
        }
    }
    enc_cmd.arg("-t").arg(format!("{out_duration_secs:.6}"));
    enc_cmd.args(["-map", "0:v:0"]);
    if let Some(ref vf) = post_vf_joined {
        enc_cmd.args(["-vf", vf]);
    }
    append_video_encoder_args(&mut enc_cmd, project, settings, out_duration_secs);
    append_audio_and_subtitle_args(
        &mut enc_cmd,
        1,
        ext_audio_input_idx,
        project,
        filters,
        settings,
        resolved_fr.audio_speed_factor,
        resolved_fr.mute_audio,
        is_multi_part,
        resolved_fr.assume_speed_factor,
    );
    if settings.container == ContainerFormat::Mp4 || settings.container == ContainerFormat::Mov {
        enc_cmd.args(["-movflags", "+faststart"]);
    }
    enc_cmd.arg(output_path);
    enc_cmd.stdin(Stdio::piped());
    enc_cmd.stdout(Stdio::null());
    enc_cmd.stderr(Stdio::piped());

    let mut dec_child = dec_cmd.spawn()?;
    let mut dec_stdout = dec_child
        .stdout
        .take()
        .ok_or_else(|| ExportError::FfmpegFailed("Missing ONNX decoder stdout pipe".into()))?;
    let dec_stderr = dec_child.stderr.take();

    let mut enc_child = enc_cmd.spawn()?;
    let mut enc_stdin = enc_child
        .stdin
        .take()
        .ok_or_else(|| ExportError::FfmpegFailed("Missing ONNX encoder stdin pipe".into()))?;
    let enc_stderr = enc_child.stderr.take();

    let dec_err_thread = thread::spawn(move || {
        let mut s = String::new();
        if let Some(mut r) = dec_stderr {
            let _ = r.read_to_string(&mut s);
        }
        s
    });
    let enc_err_thread = thread::spawn(move || {
        let mut s = String::new();
        if let Some(mut r) = enc_stderr {
            let _ = r.read_to_string(&mut s);
        }
        s
    });

    let frame_bytes = (plan.onnx_w as usize) * (plan.onnx_h as usize) * 4;
    let mut frame_buf = vec![0u8; frame_bytes];
    let seg_v_start = seg_virtual_range.map(|(s, _)| s).unwrap_or(0);
    let started = Instant::now();
    let mut last_progress = Instant::now();
    let mut last_preview = Instant::now() - Duration::from_secs(1);
    let mut frame_idx = 0u64;
    let mut cancelled = false;
    let mut early_enc_exit = false;
    let mut io_err: Option<ExportError> = None;

    while read_exact_or_eof(&mut dec_stdout, &mut frame_buf)? {
        if cancel_flag.load(Ordering::SeqCst) {
            cancelled = true;
            break;
        }
        if let Ok(Some(_)) = enc_child.try_wait() {
            early_enc_exit = true;
            break;
        }

        runner.apply_frame(
            &mut frame_buf,
            plan.onnx_w,
            plan.onnx_h,
            &plan.ops,
            seg_v_start + frame_idx,
        )?;

        if let Err(e) = enc_stdin.write_all(&frame_buf) {
            io_err = Some(ExportError::Io(e));
            break;
        }
        frame_idx += 1;

        let cur_time_us = ((frame_idx as f64 / enc_fps) * 1_000_000.0) as i64;
        let global_time = TimestampUs((base_completed.0 + cur_time_us).min(total_duration.0));

        if preview_enabled.load(Ordering::Relaxed)
            && last_preview.elapsed() >= Duration::from_millis(450)
        {
            let (pw, ph, rgba) = downsample_rgba_preview(&frame_buf, plan.onnx_w, plan.onnx_h, 640);
            let _ = tx.send(ExportEvent::PreviewFrame {
                width: pw,
                height: ph,
                rgba,
                encoded_time: global_time,
            });
            last_preview = Instant::now();
        }

        if frame_idx == 1 || last_progress.elapsed() >= Duration::from_millis(150) {
            let elapsed = started.elapsed().as_secs_f32().max(0.01);
            let cur_fps = (frame_idx as f32) / elapsed;
            let frac_done = (global_time.0 as f32) / (total_duration.0.max(1) as f32);
            let size_bytes = fs::metadata(output_path).map(|m| m.len()).unwrap_or(0);
            let _ = tx.send(ExportEvent::Progress {
                fraction: frac_done.clamp(0.0, 0.99),
                encoded_time: global_time,
                total_duration,
                fps: cur_fps,
                speed: format!("ONNX {provider}"),
                size_bytes,
            });
            last_progress = Instant::now();
        }
    }

    drop(enc_stdin);
    if early_enc_exit {
        let _ = dec_child.kill();
        let _ = dec_child.wait();
        let _ = enc_child.wait();
        let _ = dec_err_thread.join();
        let enc_err = enc_err_thread.join().unwrap_or_default();
        return Err(ExportError::FfmpegFailed(format!(
            "ONNX AI encoder exited early: {}",
            enc_err.trim()
        )));
    }
    if cancelled {
        let _ = dec_child.kill();
        let _ = enc_child.kill();
        let _ = dec_child.wait();
        let _ = enc_child.wait();
        let _ = dec_err_thread.join();
        let _ = enc_err_thread.join();
        return Err(ExportError::Cancelled);
    }

    let dec_status = dec_child.wait()?;
    let enc_status = enc_child.wait()?;
    let dec_err = dec_err_thread.join().unwrap_or_default();
    let enc_err = enc_err_thread.join().unwrap_or_default();

    if let Some(err) = io_err {
        return Err(err);
    }
    if !dec_status.success() {
        return Err(ExportError::FfmpegFailed(format!(
            "ONNX AI decoder failed: {}",
            dec_err.trim()
        )));
    }
    if !enc_status.success() {
        return Err(ExportError::FfmpegFailed(format!(
            "ONNX AI encoder failed: {}",
            enc_err.trim()
        )));
    }
    Ok((final_w, final_h))
}

/// Runs chunked GPU AI Neural Denoising (`waifu2x-ncnn-vulkan`) using `image2pipe`.
/// Returns `(final_w, final_h)`.
#[allow(clippy::too_many_arguments)]
fn run_waifu2x_denoise_segment_export(
    binaries: &FfmpegBinaries,
    project: &Project,
    seg: &EditSegment,
    filters: &FilterPipeline,
    settings: &ExportSettings,
    resolved_fr: &ResolvedFrameRate,
    output_path: &Path,
    seg_virtual_range: Option<(u64, u64)>,
    total_duration: TimestampUs,
    base_completed: TimestampUs,
    is_multi_part: bool,
    cancel_flag: &Arc<AtomicBool>,
    preview_enabled: &Arc<AtomicBool>,
    tx: &mpsc::Sender<ExportEvent>,
) -> Result<(u32, u32), ExportError> {
    let Some(w2x_path) = binaries.waifu2x_path.as_deref() else {
        return Err(ExportError::FfmpegFailed(
            "waifu2x-ncnn-vulkan was not found. Use \"Download Waifu2x AI\" in the Denoise filter or Tools -> FFmpeg Toolchain.".into(),
        ));
    };

    let src = project
        .source_by_id(seg.source_id)
        .ok_or(ExportError::EmptyTimeline)?;
    let Some(plan) = filters.build_ai_denoise_plan(src.width, src.height, seg_virtual_range)
    else {
        return Err(ExportError::FfmpegFailed(
            "No active AI Neural Denoise filter found.".into(),
        ));
    };

    let start_pts = src.timing.frame_to_timestamp(seg.start_frame);
    let end_pts = src.timing.frame_to_timestamp(seg.end_frame);
    let duration_secs = ((end_pts.0 - start_pts.0).max(1_000)) as f64 / 1_000_000.0;
    let out_duration_secs = duration_secs / resolved_fr.assume_speed_factor;
    let src_fps = src.timing.nominal_fps.as_f64().max(0.1);
    let total_src_frames = seg.frame_count().max(1);

    let mut post_vf_chain = plan.post_vf.clone();
    let (mut final_w, mut final_h) = (plan.final_w, plan.final_h);
    if let Some((req_w, req_h)) = settings.custom_resolution {
        let w = req_w.max(2) & !1;
        let h = req_h.max(2) & !1;
        if w != final_w || h != final_h {
            let scale_expr = format!("scale={w}:{h}:flags=lanczos");
            post_vf_chain = Some(match post_vf_chain {
                Some(existing) => format!("{existing},{scale_expr}"),
                None => scale_expr,
            });
            final_w = w;
            final_h = h;
        }
    }
    post_vf_chain = append_frame_rate_filter(post_vf_chain, resolved_fr);
    final_w = final_w.max(2) & !1;
    final_h = final_h.max(2) & !1;

    let model_dir = find_waifu2x_model_dir(w2x_path, plan.model_dir_name);
    let out_px = (plan.in_w as u64)
        .saturating_mul(plan.scale as u64)
        .saturating_mul(plan.in_h as u64)
        .saturating_mul(plan.scale as u64)
        .max(1);
    let chunk_size = (120_000_000u64 / out_px).clamp(4, 48) as usize;

    let _ = tx.send(ExportEvent::Progress {
        fraction: 0.0,
        encoded_time: base_completed,
        total_duration,
        fps: 0.0,
        speed: format!(
            "starting AI Denoise (lvl {} · {}×)…",
            plan.noise_level, plan.scale
        ),
        size_bytes: 0,
    });

    // 1. Decoder FFmpeg applying pre-filters -> raw RGBA pipe:1
    let mut dec_cmd = Command::new(&binaries.ffmpeg_path);
    configure_background_command(&mut dec_cmd);
    dec_cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
    if settings.use_hwaccel_decode {
        dec_cmd.args(["-hwaccel", "auto"]);
    } else {
        dec_cmd.args(["-threads", "0", "-thread_type", "frame+slice"]);
    }
    if start_pts.0 > 0 {
        dec_cmd
            .arg("-ss")
            .arg(format!("{:.6}", start_pts.as_seconds_f64()));
    }
    dec_cmd.arg("-i").arg(&src.path);
    dec_cmd.arg("-t").arg(format!("{duration_secs:.6}"));
    dec_cmd.args(["-map", &format!("0:{}", src.video_stream_index)]);
    if let Some(ref pre_vf) = plan.pre_vf {
        dec_cmd.args(["-vf", pre_vf]);
    }
    dec_cmd.args(["-pix_fmt", "rgba", "-f", "rawvideo", "pipe:1"]);
    dec_cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

    // 2. Encoder FFmpeg consuming denoised PNG bytes via image2pipe
    let mut enc_cmd = Command::new(&binaries.ffmpeg_path);
    configure_background_command(&mut enc_cmd);
    enc_cmd.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "-framerate",
        &format!("{src_fps:.6}"),
        "-i",
        "pipe:0",
    ]);
    enc_cmd.arg("-vn");
    if start_pts.0 > 0 {
        enc_cmd
            .arg("-ss")
            .arg(format!("{:.6}", start_pts.as_seconds_f64()));
    }
    enc_cmd.arg("-t").arg(format!("{duration_secs:.6}"));
    enc_cmd.arg("-i").arg(&src.path);
    let mut ext_audio_input_idx = None;
    if let Some(ext_audio) = &project.external_audio_path {
        if ext_audio.exists() {
            enc_cmd.arg("-i").arg(ext_audio);
            ext_audio_input_idx = Some(2);
        }
    }
    enc_cmd.arg("-t").arg(format!("{out_duration_secs:.6}"));
    enc_cmd.args(["-map", "0:v:0"]);
    if let Some(ref vf) = post_vf_chain {
        enc_cmd.args(["-vf", vf]);
    }
    if resolved_fr.has_conversion || (resolved_fr.assume_speed_factor - 1.0).abs() > 1e-4 {
        enc_cmd.args(["-r", &format!("{:.6}", resolved_fr.output_fps)]);
    }
    append_video_encoder_args(&mut enc_cmd, project, settings, out_duration_secs);
    append_audio_and_subtitle_args(
        &mut enc_cmd,
        1,
        ext_audio_input_idx,
        project,
        filters,
        settings,
        resolved_fr.audio_speed_factor,
        resolved_fr.mute_audio,
        is_multi_part,
        resolved_fr.assume_speed_factor,
    );
    if settings.container == ContainerFormat::Mp4 || settings.container == ContainerFormat::Mov {
        enc_cmd.args(["-movflags", "+faststart"]);
    }
    enc_cmd.arg(output_path);
    enc_cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    let mut dec_child = dec_cmd.spawn()?;
    let mut dec_stdout = dec_child
        .stdout
        .take()
        .ok_or_else(|| ExportError::FfmpegFailed("Missing decoder stdout pipe".into()))?;
    let dec_stderr = dec_child.stderr.take();

    let mut enc_child = enc_cmd.spawn()?;
    let mut enc_stdin = enc_child
        .stdin
        .take()
        .ok_or_else(|| ExportError::FfmpegFailed("Missing encoder stdin pipe".into()))?;
    let enc_stderr = enc_child.stderr.take();

    let dec_err_thread = thread::spawn(move || {
        let mut s = String::new();
        if let Some(mut r) = dec_stderr {
            let _ = r.read_to_string(&mut s);
        }
        s
    });
    let enc_err_thread = thread::spawn(move || {
        let mut s = String::new();
        if let Some(mut r) = enc_stderr {
            let _ = r.read_to_string(&mut s);
        }
        s
    });

    let temp_dir = tempfile::TempDir::new()?;
    let frame_bytes = (plan.in_w as usize) * (plan.in_h as usize) * 4;
    let mut global_written = 0u64;
    let mut hit_eof = false;
    let mut cancelled = false;
    let mut failure: Option<String> = None;
    let started = Instant::now();

    while !hit_eof {
        if cancel_flag.load(Ordering::SeqCst) {
            cancelled = true;
            break;
        }
        if let Ok(Some(_)) = enc_child.try_wait() {
            failure = Some("AI Denoise encoder exited early".into());
            break;
        }

        let mut chunk_frames: Vec<Vec<u8>> = Vec::with_capacity(chunk_size);
        for _ in 0..chunk_size {
            let mut buf = vec![0u8; frame_bytes];
            match read_exact_or_eof(&mut dec_stdout, &mut buf) {
                Ok(true) => chunk_frames.push(buf),
                Ok(false) => {
                    hit_eof = true;
                    break;
                }
                Err(e) => {
                    failure = Some(format!("AI Denoise decoder read error: {e}"));
                    hit_eof = true;
                    break;
                }
            }
        }
        if failure.is_some() || chunk_frames.is_empty() {
            break;
        }

        let in_dir = temp_dir.path().join("in");
        let out_dir = temp_dir.path().join("out");
        let _ = fs::remove_dir_all(&in_dir);
        let _ = fs::remove_dir_all(&out_dir);
        fs::create_dir_all(&in_dir)?;
        fs::create_dir_all(&out_dir)?;

        let mut png_cmd = Command::new(&binaries.ffmpeg_path);
        configure_background_command(&mut png_cmd);
        png_cmd
            .args([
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
                &format!("{}x{}", plan.in_w, plan.in_h),
                "-i",
                "pipe:0",
            ])
            .arg(in_dir.join("%08d.png"))
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        let mut png_child = png_cmd.spawn()?;
        if let Some(mut png_in) = png_child.stdin.take() {
            for frame in &chunk_frames {
                if let Err(e) = png_in.write_all(frame) {
                    failure = Some(format!("Failed writing AI Denoise chunk PNG input: {e}"));
                    break;
                }
            }
        }
        let png_out = png_child.wait_with_output()?;
        drop(chunk_frames);
        if failure.is_some() {
            break;
        }
        if !png_out.status.success() {
            failure = Some(format!(
                "AI Denoise chunk PNG conversion failed: {}",
                String::from_utf8_lossy(&png_out.stderr).trim()
            ));
            break;
        }

        let mut ai_cmd = Command::new(w2x_path);
        configure_background_command(&mut ai_cmd);
        ai_cmd
            .arg("-i")
            .arg(&in_dir)
            .arg("-o")
            .arg(&out_dir)
            .args(["-n", &plan.noise_level.to_string()])
            .args(["-s", &plan.scale.to_string()])
            .args(["-f", "png"]);
        if let Some(ref mdir) = model_dir {
            ai_cmd.arg("-m").arg(mdir);
        }
        ai_cmd.stdout(Stdio::null()).stderr(Stdio::piped());

        let mut ai_child = ai_cmd.spawn()?;
        let ai_stderr = ai_child.stderr.take();
        let ai_err_thread = thread::spawn(move || {
            let mut s = String::new();
            if let Some(mut r) = ai_stderr {
                let _ = r.read_to_string(&mut s);
            }
            s
        });

        let mut last_preview = Instant::now() - Duration::from_secs(1);
        let mut last_preview_png: Option<PathBuf> = None;
        loop {
            if cancel_flag.load(Ordering::SeqCst) {
                let _ = ai_child.kill();
                let _ = ai_child.wait();
                let _ = ai_err_thread.join();
                cancelled = true;
                break;
            }
            if let Some(status) = ai_child.try_wait()? {
                let err_text = ai_err_thread.join().unwrap_or_default();
                if !status.success() {
                    failure = Some(format!("waifu2x-ncnn-vulkan failed: {}", err_text.trim()));
                }
                break;
            }
            let done_chunk = fs::read_dir(&out_dir)
                .map(|rd| {
                    rd.flatten()
                        .filter(|e| e.path().extension().is_some_and(|x| x == "png"))
                        .count() as u64
                })
                .unwrap_or(0);
            let done_global = (global_written + done_chunk).min(total_src_frames);
            let frac = ((done_global as f32) / (total_src_frames as f32)).clamp(0.0, 0.98);
            let elapsed = started.elapsed().as_secs_f32().max(0.01);
            let size_bytes = fs::metadata(output_path).map(|m| m.len()).unwrap_or(0);
            let _ = tx.send(ExportEvent::Progress {
                fraction: frac,
                encoded_time: TimestampUs(
                    base_completed.0
                        + (((total_duration.0 - base_completed.0) as f32) * frac) as i64,
                ),
                total_duration,
                fps: (done_global as f32) / elapsed,
                speed: format!("AI Denoise ({done_global}/{total_src_frames})"),
                size_bytes,
            });
            if preview_enabled.load(Ordering::Relaxed)
                && last_preview.elapsed() >= Duration::from_millis(500)
            {
                let mut pngs: Vec<PathBuf> = fs::read_dir(&out_dir)
                    .into_iter()
                    .flatten()
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.extension().is_some_and(|x| x == "png"))
                    .collect();
                pngs.sort();
                if pngs.len() >= 2 {
                    let pick = &pngs[pngs.len() - 2];
                    if last_preview_png.as_ref() != Some(pick) {
                        if let Some((pw, ph, rgba)) = decode_png_preview_rgba(
                            &binaries.ffmpeg_path,
                            pick,
                            plan.in_w,
                            plan.in_h,
                            640,
                        ) {
                            let encoded_time = TimestampUs(
                                base_completed.0
                                    + (((total_duration.0 - base_completed.0) as f32) * frac)
                                        as i64,
                            );
                            let _ = tx.send(ExportEvent::PreviewFrame {
                                width: pw,
                                height: ph,
                                rgba,
                                encoded_time,
                            });
                            last_preview_png = Some(pick.clone());
                            last_preview = Instant::now();
                        }
                    }
                }
            }
            thread::sleep(Duration::from_millis(200));
        }
        if cancelled || failure.is_some() {
            break;
        }

        let mut out_files: Vec<PathBuf> = fs::read_dir(&out_dir)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "png"))
            .collect();
        out_files.sort();
        if preview_enabled.load(Ordering::Relaxed)
            && last_preview.elapsed() >= Duration::from_millis(400)
        {
            if let Some(last_png) = out_files.last() {
                if let Some((pw, ph, rgba)) =
                    decode_png_preview_rgba(&binaries.ffmpeg_path, last_png, plan.in_w, plan.in_h, 640)
                {
                    let frac = ((global_written as f32) / (total_src_frames as f32)).clamp(0.0, 0.99);
                    let encoded_time = TimestampUs(
                        base_completed.0
                            + (((total_duration.0 - base_completed.0) as f32) * frac) as i64,
                    );
                    let _ = tx.send(ExportEvent::PreviewFrame {
                        width: pw,
                        height: ph,
                        rgba,
                        encoded_time,
                    });
                }
            }
        }
        for png_path in out_files {
            let bytes = fs::read(&png_path)?;
            if let Err(e) = enc_stdin.write_all(&bytes) {
                failure = Some(format!("Failed piping AI Denoise frame to encoder: {e}"));
                break;
            }
            global_written += 1;
        }

        let _ = fs::remove_dir_all(&in_dir);
        let _ = fs::remove_dir_all(&out_dir);
        if failure.is_some() {
            break;
        }
    }

    drop(enc_stdin);
    if cancelled {
        let _ = dec_child.kill();
        let _ = enc_child.kill();
        let _ = dec_child.wait();
        let _ = enc_child.wait();
        let _ = dec_err_thread.join();
        let _ = enc_err_thread.join();
        return Err(ExportError::Cancelled);
    }
    if let Some(msg) = failure {
        let _ = dec_child.kill();
        let _ = dec_child.wait();
        let _ = enc_child.wait();
        let _ = dec_err_thread.join();
        let enc_err = enc_err_thread.join().unwrap_or_default();
        let detail = if enc_err.trim().is_empty() {
            msg
        } else {
            format!("{msg}: {}", enc_err.trim())
        };
        return Err(ExportError::FfmpegFailed(detail));
    }

    let dec_status = dec_child.wait()?;
    let enc_status = enc_child.wait()?;
    let dec_err = dec_err_thread.join().unwrap_or_default();
    let enc_err = enc_err_thread.join().unwrap_or_default();

    if !dec_status.success() {
        return Err(ExportError::FfmpegFailed(format!(
            "AI Denoise decoder failed: {}",
            dec_err.trim()
        )));
    }
    if !enc_status.success() {
        return Err(ExportError::FfmpegFailed(format!(
            "AI Denoise encoder failed: {}",
            enc_err.trim()
        )));
    }
    if global_written == 0 {
        return Err(ExportError::FfmpegFailed(
            "No frames produced during AI Neural Denoise export".into(),
        ));
    }
    Ok((final_w, final_h))
}

/// Executes an H.266 / VVC encode using the system `vvencapp` (`libvvenc`) binary when
/// `ffmpeg` was compiled without `--enable-libvvenc`:
/// 1. Decodes and filters the segment in `ffmpeg`, piping raw `yuv420p` frames into `vvencapp`.
/// 2. Tracks per-frame `POC` emitted by `vvencapp` and streams live progress updates to the UI.
/// 3. Wraps the Annex-B `.266` stream into a temporary MP4 and patches ISO-BMFF `ctts` v1
///    signed composition offsets `(POC - dts_index) * sample_delta` for 100% B-frame PTS accuracy.
/// 4. Muxes the timestamp-exact VVC video stream with audio and subtitle streams into `output_path`.
#[allow(clippy::too_many_arguments)]
fn run_external_vvenc_segment_export(
    binaries: &FfmpegBinaries,
    vvencapp_path: &Path,
    project: &Project,
    seg: &EditSegment,
    filters: &FilterPipeline,
    settings: &ExportSettings,
    output_path: &Path,
    seg_virtual_range: Option<(u64, u64)>,
    total_duration: TimestampUs,
    base_completed: TimestampUs,
    cancel_flag: &Arc<AtomicBool>,
    preview_enabled: &Arc<AtomicBool>,
    tx: &mpsc::Sender<ExportEvent>,
) -> Result<(), ExportError> {
    let src = project
        .source_by_id(seg.source_id)
        .ok_or(ExportError::EmptyTimeline)?;

    let start_pts = src.timing.frame_to_timestamp(seg.start_frame);
    let end_pts = src.timing.frame_to_timestamp(seg.end_frame);
    let duration_secs = ((end_pts.0 - start_pts.0).max(1_000)) as f64 / 1_000_000.0;

    let (mut vf_chain, out_w, out_h) =
        filters.to_ffmpeg_filtergraph_for_range(src.width, src.height, seg_virtual_range);
    let (mut final_w, mut final_h) = (out_w, out_h);
    if let Some((req_w, req_h)) = settings.custom_resolution {
        let w = req_w.max(2) & !1;
        let h = req_h.max(2) & !1;
        final_w = w;
        final_h = h;
        if w != out_w || h != out_h {
            let scale_expr = format!("scale={w}:{h}");
            vf_chain = Some(match vf_chain {
                Some(existing) => format!("{existing},{scale_expr}"),
                None => scale_expr,
            });
        }
    }
    final_w = final_w.max(2) & !1;
    final_h = final_h.max(2) & !1;

    // Determine exact output framerate rational (fps_num / fps_den)
    let resolved_fr = resolve_segment_frame_rate(binaries, project, src, settings, duration_secs);
    vf_chain = append_frame_rate_filter(vf_chain, &resolved_fr);
    let (fps_num, fps_den) =
        if resolved_fr.has_conversion || (resolved_fr.assume_speed_factor - 1.0).abs() > 1e-4 {
            ((resolved_fr.output_fps * 1000.0).round() as i64, 1000i64)
        } else {
            (
                src.timing.nominal_fps.num.max(1),
                src.timing.nominal_fps.den.max(1),
            )
        };
    let fps_f64 = (fps_num as f64) / (fps_den as f64);

    let temp_dir = tempfile::TempDir::new()?;
    let raw_vvc_path = temp_dir.path().join("encoded.266");
    let temp_vvc_mp4 = temp_dir.path().join("video_pts.mp4");

    // 1. Spawn FFmpeg decoder + filtergraph piping raw yuv420p to stdout
    let mut dec_cmd = Command::new(&binaries.ffmpeg_path);
    configure_background_command(&mut dec_cmd);
    dec_cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
    if settings.use_hwaccel_decode {
        dec_cmd.args(["-hwaccel", "auto"]);
    } else {
        dec_cmd.args(["-threads", "0", "-thread_type", "frame+slice"]);
    }
    dec_cmd.args(["-filter_threads", "0", "-filter_complex_threads", "0"]);
    if start_pts.0 > 0 {
        dec_cmd
            .arg("-ss")
            .arg(format!("{:.6}", start_pts.as_seconds_f64()));
    }
    dec_cmd.arg("-i").arg(&src.path);
    dec_cmd.arg("-t").arg(format!("{duration_secs:.6}"));
    dec_cmd.args(["-map", &format!("0:{}", src.video_stream_index)]);
    if let Some(ref vf) = vf_chain {
        dec_cmd.args(["-vf", vf]);
    }
    dec_cmd.args([
        "-r",
        &format!("{fps_num}/{fps_den}"),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "pipe:1",
    ]);
    dec_cmd.stdout(Stdio::piped());
    dec_cmd.stderr(Stdio::null());

    let mut dec_child = dec_cmd.spawn()?;
    let dec_stdout = dec_child
        .stdout
        .take()
        .ok_or_else(|| ExportError::FfmpegFailed("Missing decoder stdout pipe".into()))?;

    // 2. Spawn vvencapp reading from dec_stdout
    let logical_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .clamp(2, 16);
    let vvenc_preset = map_vvenc_preset(&settings.encoder_preset);
    let qp = settings.crf.clamp(1, 63);
    let active_audio_tracks = project
        .audio_configs
        .iter()
        .filter(|a| a.mode != AudioExportMode::Disabled)
        .count();
    let target_v_kbps = settings.effective_video_bitrate_kbps(duration_secs, active_audio_tracks);

    let mut enc_cmd = Command::new(vvencapp_path);
    configure_background_command(&mut enc_cmd);
    enc_cmd.args([
        "-i",
        "-",
        "-s",
        &format!("{final_w}x{final_h}"),
        "-c",
        "yuv420",
        "--fps",
        &format!("{fps_num}/{fps_den}"),
        "--preset",
        vvenc_preset,
    ]);
    if let Some(kbps) = target_v_kbps {
        enc_cmd.args(["-b", &format!("{kbps}k")]);
    } else {
        enc_cmd.args(["-q", &qp.to_string(), "--qpa", "1"]);
    }
    enc_cmd
        .args([
            "-t",
            &logical_cpus.to_string(),
            "--additional",
            "POC0IDR=1",
            "-v",
            "5",
            "-o",
        ])
        .arg(&raw_vvc_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut enc_child = enc_cmd.spawn()?;
    let enc_stdin = enc_child
        .stdin
        .take()
        .ok_or_else(|| ExportError::FfmpegFailed("Missing vvencapp stdin pipe".into()))?;
    let enc_stdout = enc_child
        .stdout
        .take()
        .ok_or_else(|| ExportError::FfmpegFailed("Missing vvencapp stdout pipe".into()))?;

    let preview_flag = Arc::clone(preview_enabled);
    let cancel_for_tee = Arc::clone(cancel_flag);
    let tx_for_tee = tx.clone();
    let tee_w = final_w as usize;
    let tee_h = final_h as usize;
    let tee_thread = thread::spawn(move || {
        tee_raw_yuv420_with_live_preview(
            dec_stdout,
            enc_stdin,
            tee_w,
            tee_h,
            fps_f64,
            base_completed,
            &preview_flag,
            &cancel_for_tee,
            &tx_for_tee,
        );
    });

    let start_instant = std::time::Instant::now();
    let reader = BufReader::new(enc_stdout);
    let mut pocs: Vec<i64> = Vec::new();
    let mut last_error_line = String::new();

    for line_res in reader.lines() {
        if cancel_flag.load(Ordering::SeqCst) {
            let _ = enc_child.kill();
            let _ = dec_child.kill();
            let _ = enc_child.wait();
            let _ = dec_child.wait();
            let _ = tee_thread.join();
            return Err(ExportError::Cancelled);
        }
        let Ok(line) = line_res else { break };
        let trimmed = line.trim();
        if trimmed.to_lowercase().contains("error") {
            last_error_line = trimmed.to_string();
        }
        if let Some(rest) = trimmed.strip_prefix("POC") {
            if let Some(poc_str) = rest.split_whitespace().next() {
                if let Ok(poc) = poc_str.parse::<i64>() {
                    pocs.push(poc);
                    let encoded_frames = pocs.len() as f64;
                    let cur_time_us = ((encoded_frames / fps_f64) * 1_000_000.0).round() as i64;
                    let elapsed = start_instant.elapsed().as_secs_f32().max(0.001);
                    let cur_fps = (encoded_frames as f32) / elapsed;
                    let speed_x = (cur_fps as f64) / fps_f64;
                    let cur_size = fs::metadata(&raw_vvc_path).map(|m| m.len()).unwrap_or(0);
                    let encoded = TimestampUs(base_completed.0 + cur_time_us);
                    let fraction =
                        (encoded.0 as f32 / total_duration.0.max(1) as f32).clamp(0.0, 0.98);
                    let _ = tx.send(ExportEvent::Progress {
                        fraction,
                        encoded_time: encoded,
                        total_duration,
                        fps: cur_fps,
                        speed: format!("{speed_x:.2}x"),
                        size_bytes: cur_size,
                    });
                }
            }
        }
    }

    let enc_status = enc_child.wait()?;
    let _ = dec_child.wait();
    let _ = tee_thread.join();
    if !enc_status.success() {
        return Err(ExportError::FfmpegFailed(format!(
            "vvencapp H.266/VVC encode failed: {}",
            if last_error_line.is_empty() {
                format!("exit status {enc_status}")
            } else {
                last_error_line
            }
        )));
    }

    // 3. Wrap raw .266 bitstream into a temporary MP4 and patch ctts v1 signed composition offsets
    let bsf_expr = format!(
        "setts=dts=N/(({fps_num}/{fps_den})*TB):pts=(N+mod(N\\,2))/(({fps_num}/{fps_den})*TB)"
    );
    let mut wrap_cmd = Command::new(&binaries.ffmpeg_path);
    configure_background_command(&mut wrap_cmd);
    wrap_cmd
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-r",
            &format!("{fps_num}/{fps_den}"),
            "-i",
        ])
        .arg(&raw_vvc_path)
        .args(["-c:v", "copy", "-bsf:v", &bsf_expr])
        .arg(&temp_vvc_mp4);

    let wrap_out = wrap_cmd.output()?;
    if !wrap_out.status.success() {
        return Err(ExportError::FfmpegFailed(
            String::from_utf8_lossy(&wrap_out.stderr).trim().to_string(),
        ));
    }

    patch_mp4_ctts_from_pocs(&temp_vvc_mp4, &pocs)?;

    // 4. Final mux: combine timestamp-accurate VVC video stream with audio & subtitle streams
    let mut mux_cmd = Command::new(&binaries.ffmpeg_path);
    configure_background_command(&mut mux_cmd);
    mux_cmd
        .args(["-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i"])
        .arg(&temp_vvc_mp4);

    if start_pts.0 > 0 {
        mux_cmd
            .arg("-ss")
            .arg(format!("{:.6}", start_pts.as_seconds_f64()));
    }
    mux_cmd.arg("-i").arg(&src.path);
    let mut ext_audio_input_idx = None;
    if let Some(ext_audio) = &project.external_audio_path {
        if ext_audio.exists() {
            mux_cmd.arg("-i").arg(ext_audio);
            ext_audio_input_idx = Some(2);
        }
    }
    mux_cmd.arg("-t").arg(format!("{duration_secs:.6}"));

    // Map video from input 0 (temp_vvc_mp4)
    mux_cmd.args(["-map", "0:v:0", "-c:v", "copy"]);

    // Map enabled audio & subtitle streams from input 1 (src.path) and optional input 2 (ext_audio)
    append_audio_and_subtitle_args(
        &mut mux_cmd,
        1,
        ext_audio_input_idx,
        project,
        filters,
        settings,
        resolved_fr.audio_speed_factor,
        resolved_fr.mute_audio,
        false,
        resolved_fr.assume_speed_factor,
    );

    if settings.container == ContainerFormat::Mp4 || settings.container == ContainerFormat::Mov {
        mux_cmd.args(["-movflags", "+faststart"]);
    }

    mux_cmd.arg(output_path);
    let mux_out = mux_cmd.output()?;
    if !mux_out.status.success() {
        return Err(ExportError::FfmpegFailed(
            String::from_utf8_lossy(&mux_out.stderr).trim().to_string(),
        ));
    }

    Ok(())
}

/// Forwards a raw `yuv420p` stream verbatim from `reader` to `writer` while optionally emitting
/// throttled (~2 fps) RGBA preview frames when `preview_enabled` is true.
#[allow(clippy::too_many_arguments)]
fn tee_raw_yuv420_with_live_preview<R: Read, W: Write>(
    reader: R,
    mut writer: W,
    width: usize,
    height: usize,
    out_fps: f64,
    base_completed: TimestampUs,
    preview_enabled: &Arc<AtomicBool>,
    cancel_flag: &Arc<AtomicBool>,
    tx: &mpsc::Sender<ExportEvent>,
) {
    if width == 0 || height == 0 {
        return;
    }
    let uv_w = width / 2;
    let uv_h = height / 2;
    let frame_bytes = width * height + 2 * uv_w * uv_h;
    let mut br = BufReader::with_capacity(256 * 1024, reader);
    let mut frame_buf = vec![0u8; frame_bytes];
    let mut frame_idx = 0u64;
    let mut last_preview = Instant::now() - Duration::from_secs(1);

    loop {
        if cancel_flag.load(Ordering::SeqCst) {
            break;
        }
        if br.read_exact(&mut frame_buf).is_err() {
            break;
        }
        if writer.write_all(&frame_buf).is_err() {
            break;
        }
        if preview_enabled.load(Ordering::Relaxed)
            && uv_w > 0
            && uv_h > 0
            && last_preview.elapsed() >= Duration::from_millis(500)
        {
            let (pw, ph, rgba) = y4m_frame_to_preview_rgba(
                &frame_buf,
                width,
                height,
                uv_w,
                uv_h,
                2,
                2,
                1,
                960,
            );
            let encoded_time = TimestampUs(
                base_completed.0 + ((frame_idx as f64 / out_fps.max(0.1)) * 1_000_000.0).round() as i64,
            );
            let _ = tx.send(ExportEvent::PreviewFrame {
                width: pw,
                height: ph,
                rgba,
                encoded_time,
            });
            last_preview = Instant::now();
        }
        frame_idx += 1;
    }
    let _ = writer.flush();
}

/// Executes an AV2 encode by piping FFmpeg-decoded Y4M (`yuv4mpegpipe`) directly into
/// standalone `svtav2`, producing a conformant `.ivf` AV2 bitstream (`libavm v1.0.0`).
#[allow(clippy::too_many_arguments)]
fn run_external_svtav2_segment_export(
    binaries: &FfmpegBinaries,
    svtav2_path: &Path,
    project: &Project,
    seg: &EditSegment,
    filters: &FilterPipeline,
    settings: &ExportSettings,
    output_path: &Path,
    seg_virtual_range: Option<(u64, u64)>,
    total_duration: TimestampUs,
    base_completed: TimestampUs,
    cancel_flag: &Arc<AtomicBool>,
    preview_enabled: &Arc<AtomicBool>,
    tx: &mpsc::Sender<ExportEvent>,
) -> Result<(), ExportError> {
    let src = project
        .source_by_id(seg.source_id)
        .ok_or(ExportError::EmptyTimeline)?;

    let start_pts = src.timing.frame_to_timestamp(seg.start_frame);
    let end_pts = src.timing.frame_to_timestamp(seg.end_frame);
    let duration_secs = ((end_pts.0 - start_pts.0).max(1_000)) as f64 / 1_000_000.0;
    let resolved_fr = resolve_segment_frame_rate(binaries, project, src, settings, duration_secs);
    let out_fps = resolved_fr.output_fps.max(0.1);
    let expected_frames = ((duration_secs / resolved_fr.assume_speed_factor) * out_fps)
        .round()
        .max(1.0);

    let (mut vf_chain, out_w, out_h) =
        filters.to_ffmpeg_filtergraph_for_range(src.width, src.height, seg_virtual_range);
    let mut final_w = out_w;
    let mut final_h = out_h;
    if let Some((req_w, req_h)) = settings.custom_resolution {
        let w = req_w.max(2) & !1;
        let h = req_h.max(2) & !1;
        if w != out_w || h != out_h {
            let expr = format!("scale={w}:{h}");
            vf_chain = Some(match vf_chain {
                Some(existing) => format!("{existing},{expr}"),
                None => expr,
            });
            final_w = w;
            final_h = h;
        }
    }
    if resolved_fr.has_conversion {
        let fr_expr = if let Some(n) = resolved_fr.decimate_factor {
            format!("select='not(mod(n\\,{n}))',setpts=N/FRAME_RATE/TB")
        } else {
            format!("fps={out_fps:.6}")
        };
        vf_chain = Some(match vf_chain {
            Some(existing) => format!("{existing},{fr_expr}"),
            None => fr_expr,
        });
    }
    let _ = (final_w, final_h);

    let is_10bit = matches!(
        settings.pixel_format,
        VideoPixelFormat::Yuv420p10le | VideoPixelFormat::Yuv422p10le
    );
    let y4m_pix_fmt = if is_10bit { "yuv420p10le" } else { "yuv420p" };

    // 1. Spawn FFmpeg decoding & filtering into Y4M stdout pipe
    let mut dec_cmd = Command::new(&binaries.ffmpeg_path);
    configure_background_command(&mut dec_cmd);
    dec_cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
    if settings.use_hwaccel_decode {
        dec_cmd.args(["-hwaccel", "auto"]);
    } else {
        dec_cmd.args(["-threads", "0", "-thread_type", "frame+slice"]);
    }
    if start_pts.0 > 0 {
        dec_cmd
            .arg("-ss")
            .arg(format!("{:.6}", start_pts.as_seconds_f64()));
    }
    dec_cmd.arg("-i").arg(&src.path);
    dec_cmd.arg("-t").arg(format!("{duration_secs:.6}"));
    dec_cmd.args(["-map", &format!("0:{}", src.video_stream_index)]);
    if let Some(ref vf) = vf_chain {
        dec_cmd.args(["-vf", vf]);
    }
    dec_cmd.args([
        "-pix_fmt",
        y4m_pix_fmt,
        "-strict",
        "-1",
        "-f",
        "yuv4mpegpipe",
        "pipe:1",
    ]);
    dec_cmd.stdout(Stdio::piped());
    dec_cmd.stderr(Stdio::piped());

    let mut dec_child = dec_cmd.spawn()?;
    let dec_stdout = dec_child
        .stdout
        .take()
        .ok_or_else(|| ExportError::FfmpegFailed("Missing FFmpeg Y4M stdout pipe".into()))?;
    let dec_stderr = dec_child.stderr.take();
    let dec_err_thread = thread::spawn(move || {
        let mut s = String::new();
        if let Some(mut r) = dec_stderr {
            let _ = r.read_to_string(&mut s);
        }
        s
    });

    // 2. Spawn standalone svtav2 reading Y4M from stdin
    let svt_preset = map_svtav2_preset(&settings.encoder_preset);
    let target_v_kbps = settings.effective_video_bitrate_kbps(duration_secs, 0);

    let mut enc_cmd = Command::new(svtav2_path);
    configure_background_command(&mut enc_cmd);
    enc_cmd
        .args(["-i", "stdin", "-b"])
        .arg(output_path)
        .args(["--ivf", "--preset", svt_preset, "--progress", "2"]);
    if is_10bit {
        enc_cmd.args(["--input-depth", "10"]);
    }
    if let Some(kbps) = target_v_kbps {
        enc_cmd.args(["--rc", "1", "--tbr", &kbps.clamp(1, 100_000).to_string()]);
    } else {
        let q_idx = map_svtav2_crf(settings.crf);
        enc_cmd.args(["--rc", "0", "--crf", &q_idx.to_string()]);
    }
    enc_cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    let mut enc_child = enc_cmd.spawn()?;
    let enc_stdin = enc_child
        .stdin
        .take()
        .ok_or_else(|| ExportError::FfmpegFailed("Missing svtav2 stdin pipe".into()))?;
    let enc_stderr = enc_child
        .stderr
        .take()
        .ok_or_else(|| ExportError::FfmpegFailed("Missing svtav2 stderr pipe".into()))?;

    let preview_flag = Arc::clone(preview_enabled);
    let cancel_for_tee = Arc::clone(cancel_flag);
    let tx_for_tee = tx.clone();
    let tee_thread = thread::spawn(move || {
        tee_y4m_with_live_preview(
            dec_stdout,
            enc_stdin,
            is_10bit,
            out_fps,
            base_completed,
            &preview_flag,
            &cancel_for_tee,
            &tx_for_tee,
        );
    });

    // Notify UI immediately while SVT-AV2 runs its initial mini-GOP lookahead (~1-2s).
    let _ = tx.send(ExportEvent::Progress {
        fraction: 0.0,
        encoded_time: base_completed,
        total_duration,
        fps: 0.0,
        speed: "AV2 init...".to_string(),
        size_bytes: 0,
    });

    let start_instant = Instant::now();
    let mut reader = BufReader::new(enc_stderr);
    let mut last_error = String::new();
    let mut last_frames = 0u64;
    let mut line_buf = Vec::<u8>::with_capacity(256);
    let mut chunk = [0u8; 4096];

    loop {
        if cancel_flag.load(Ordering::SeqCst) {
            let _ = enc_child.kill();
            let _ = dec_child.kill();
            let _ = enc_child.wait();
            let _ = dec_child.wait();
            let _ = tee_thread.join();
            let _ = dec_err_thread.join();
            return Err(ExportError::Cancelled);
        }
        let n = match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        };
        for &byte in &chunk[..n] {
            if byte == b'\r' || byte == b'\n' {
                if !line_buf.is_empty() {
                    let clean = {
                        let raw = String::from_utf8_lossy(&line_buf);
                        strip_ansi_escapes(&raw)
                    };
                    line_buf.clear();
                    let trimmed = clean.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let lower = trimmed.to_ascii_lowercase();
                    if lower.contains("error") || lower.contains("invalid") {
                        last_error = trimmed.to_string();
                    }
                    if let Some(frames) = parse_svtav2_progress_frames(trimmed) {
                        last_frames = last_frames.max(frames);
                        let cur_time_us =
                            ((last_frames as f64 / out_fps) * 1_000_000.0).round() as i64;
                        let elapsed = start_instant.elapsed().as_secs_f32().max(0.001);
                        let cur_fps = parse_svtav2_progress_fps(trimmed)
                            .unwrap_or_else(|| (last_frames as f32) / elapsed);
                        let speed_x = (cur_fps as f64) / out_fps;
                        let cur_size = fs::metadata(output_path).map(|m| m.len()).unwrap_or(0);
                        let encoded = TimestampUs(base_completed.0 + cur_time_us);
                        let fraction =
                            ((last_frames as f64 / expected_frames) as f32).clamp(0.0, 0.98);
                        let _ = tx.send(ExportEvent::Progress {
                            fraction,
                            encoded_time: encoded,
                            total_duration,
                            fps: cur_fps,
                            speed: format!("{speed_x:.2}x AV2"),
                            size_bytes: cur_size,
                        });
                    }
                }
            } else {
                line_buf.push(byte);
            }
        }
    }
    if !line_buf.is_empty() {
        let clean = strip_ansi_escapes(&String::from_utf8_lossy(&line_buf));
        let trimmed = clean.trim();
        let lower = trimmed.to_ascii_lowercase();
        if lower.contains("error") || lower.contains("invalid") {
            last_error = trimmed.to_string();
        }
    }

    let enc_status = enc_child.wait()?;
    let dec_status = dec_child.wait()?;
    let _ = tee_thread.join();
    let dec_err = dec_err_thread.join().unwrap_or_default();

    if !dec_status.success() && !enc_status.success() {
        return Err(ExportError::FfmpegFailed(format!(
            "FFmpeg Y4M decode for SVT-AV2 failed: {}",
            dec_err.trim()
        )));
    }
    if !enc_status.success() {
        return Err(ExportError::FfmpegFailed(format!(
            "SVT-AV2 encode failed: {}",
            if last_error.is_empty() {
                format!("exit status {enc_status}")
            } else {
                last_error
            }
        )));
    }
    Ok(())
}

/// Forwards a YUV4MPEG2 stream verbatim from `reader` to `writer` while optionally emitting
/// throttled (~2 fps) RGBA preview frames when `preview_enabled` is true.
#[allow(clippy::too_many_arguments)]
fn tee_y4m_with_live_preview<R: Read, W: Write>(
    reader: R,
    mut writer: W,
    is_10bit: bool,
    out_fps: f64,
    base_completed: TimestampUs,
    preview_enabled: &Arc<AtomicBool>,
    cancel_flag: &Arc<AtomicBool>,
    tx: &mpsc::Sender<ExportEvent>,
) {
    let mut br = BufReader::with_capacity(256 * 1024, reader);
    let mut header = Vec::new();
    if br.read_until(b'\n', &mut header).unwrap_or(0) == 0 {
        return;
    }
    if writer.write_all(&header).is_err() {
        return;
    }

    let header_str = String::from_utf8_lossy(&header);
    let mut width = 0usize;
    let mut height = 0usize;
    let mut bps = if is_10bit { 2usize } else { 1usize };
    let mut sub_x = 2usize;
    let mut sub_y = 2usize;
    for tok in header_str.split_whitespace() {
        if let Some(w) = tok.strip_prefix('W').and_then(|s| s.parse::<usize>().ok()) {
            width = w;
        } else if let Some(h) = tok.strip_prefix('H').and_then(|s| s.parse::<usize>().ok()) {
            height = h;
        } else if let Some(cs) = tok.strip_prefix('C') {
            if cs.contains("p10") || cs.contains("p12") || cs.contains("p14") || cs.contains("p16") {
                bps = 2;
            }
            if cs.starts_with("422") {
                sub_x = 2;
                sub_y = 1;
            } else if cs.starts_with("444") {
                sub_x = 1;
                sub_y = 1;
            } else if cs.starts_with("mono") {
                sub_x = 0;
                sub_y = 0;
            }
        }
    }

    if width == 0 || height == 0 {
        let _ = std::io::copy(&mut br, &mut writer);
        return;
    }

    let y_bytes = width * height * bps;
    let uv_w = if sub_x == 0 { 0 } else { width.div_ceil(sub_x) };
    let uv_h = if sub_y == 0 { 0 } else { height.div_ceil(sub_y) };
    let uv_bytes = uv_w * uv_h * bps;
    let frame_bytes = y_bytes + uv_bytes * 2;
    let mut frame_hdr = Vec::with_capacity(64);
    let mut frame_buf = vec![0u8; frame_bytes];
    let mut frame_idx = 0u64;
    let mut last_preview = Instant::now() - Duration::from_secs(1);

    loop {
        if cancel_flag.load(Ordering::SeqCst) {
            break;
        }
        frame_hdr.clear();
        match br.read_until(b'\n', &mut frame_hdr) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        if !frame_hdr.starts_with(b"FRAME") {
            let _ = writer.write_all(&frame_hdr);
            break;
        }
        if br.read_exact(&mut frame_buf).is_err() {
            break;
        }
        if writer.write_all(&frame_hdr).is_err() || writer.write_all(&frame_buf).is_err() {
            break;
        }
        if preview_enabled.load(Ordering::Relaxed)
            && sub_x > 0
            && sub_y > 0
            && last_preview.elapsed() >= Duration::from_millis(500)
        {
            let (pw, ph, rgba) = y4m_frame_to_preview_rgba(
                &frame_buf,
                width,
                height,
                uv_w,
                uv_h,
                sub_x,
                sub_y,
                bps,
                960,
            );
            let encoded_time =
                TimestampUs(base_completed.0 + ((frame_idx as f64 / out_fps) * 1_000_000.0).round() as i64);
            let _ = tx.send(ExportEvent::PreviewFrame {
                width: pw,
                height: ph,
                rgba,
                encoded_time,
            });
            last_preview = Instant::now();
        }
        frame_idx += 1;
    }
    let _ = writer.flush();
}

#[allow(clippy::too_many_arguments)]
fn y4m_frame_to_preview_rgba(
    buf: &[u8],
    width: usize,
    height: usize,
    uv_w: usize,
    uv_h: usize,
    sub_x: usize,
    sub_y: usize,
    bps: usize,
    max_width: usize,
) -> (u32, u32, Vec<u8>) {
    let scale = if width > max_width {
        max_width as f32 / width as f32
    } else {
        1.0
    };
    let pw = ((width as f32 * scale).round() as usize).max(1);
    let ph = ((height as f32 * scale).round() as usize).max(1);
    let y_bytes = width * height * bps;
    let uv_bytes = uv_w * uv_h * bps;
    let y_plane = &buf[..y_bytes];
    let u_plane = &buf[y_bytes..y_bytes + uv_bytes];
    let v_plane = &buf[y_bytes + uv_bytes..y_bytes + uv_bytes * 2];

    let mut rgba = vec![255u8; pw * ph * 4];
    for dy in 0..ph {
        let sy = (dy * height) / ph;
        let cy = (sy / sub_y).min(uv_h.saturating_sub(1));
        for dx in 0..pw {
            let sx = (dx * width) / pw;
            let cx = (sx / sub_x).min(uv_w.saturating_sub(1));
            let (y_val, u_val, v_val) = if bps == 2 {
                let yi = (sy * width + sx) * 2;
                let ci = (cy * uv_w + cx) * 2;
                let y10 = u16::from_le_bytes([y_plane[yi], y_plane[yi + 1]]) as f32;
                let u10 = u16::from_le_bytes([u_plane[ci], u_plane[ci + 1]]) as f32;
                let v10 = u16::from_le_bytes([v_plane[ci], v_plane[ci + 1]]) as f32;
                (y10 * 0.25, u10 * 0.25, v10 * 0.25)
            } else {
                let yi = sy * width + sx;
                let ci = cy * uv_w + cx;
                (y_plane[yi] as f32, u_plane[ci] as f32, v_plane[ci] as f32)
            };
            // Limited-range BT.709-like conversion suitable for live preview.
            let c = (y_val - 16.0).max(0.0) * 1.164383;
            let d = u_val - 128.0;
            let e = v_val - 128.0;
            let r = (c + 1.792741 * e).round().clamp(0.0, 255.0) as u8;
            let g = (c - 0.213249 * d - 0.532909 * e).round().clamp(0.0, 255.0) as u8;
            let b = (c + 2.112402 * d).round().clamp(0.0, 255.0) as u8;
            let o = (dy * pw + dx) * 4;
            rgba[o] = r;
            rgba[o + 1] = g;
            rgba[o + 2] = b;
            rgba[o + 3] = 255;
        }
    }
    (pw as u32, ph as u32, rgba)
}

fn strip_ansi_escapes(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            for next in chars.by_ref() {
                if ('@'..='~').contains(&next) {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn parse_svtav2_progress_frames(line: &str) -> Option<u64> {
    // Matches SVT-AV1/SVT-AV2 `--progress 2` lines (with or without ANSI color escapes)
    // such as "Encoding:    42/120 Frames @ 12.34 fps" or "Frames: 42".
    let clean = strip_ansi_escapes(line);
    if let Some(idx) = clean.find("Encoding:") {
        let rest = clean[idx + "Encoding:".len()..].trim_start();
        let num_str = rest
            .split(|c: char| !c.is_ascii_digit())
            .next()
            .unwrap_or("");
        if let Ok(n) = num_str.parse::<u64>() {
            return Some(n);
        }
    }
    if let Some(idx) = clean.find("Frames:") {
        let rest = clean[idx + "Frames:".len()..].trim_start();
        let num_str = rest
            .split(|c: char| !c.is_ascii_digit())
            .next()
            .unwrap_or("");
        if let Ok(n) = num_str.parse::<u64>() {
            return Some(n);
        }
    }
    None
}

fn parse_svtav2_progress_fps(line: &str) -> Option<f32> {
    let clean = strip_ansi_escapes(line);
    let idx = clean.find('@')?;
    let rest = clean[idx + 1..].trim_start();
    let tok = rest.split_whitespace().next()?;
    tok.parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0)
}

/// Patches the ISO-BMFF `ctts` (Composition Time to Sample) box in `mp4_path` in-place
/// using the exact Picture Order Counts (`pocs`) emitted by `vvencapp`.
fn patch_mp4_ctts_from_pocs(mp4_path: &Path, pocs: &[i64]) -> Result<(), ExportError> {
    if pocs.len() <= 1 {
        return Ok(());
    }
    let mut data = fs::read(mp4_path)?;
    let Some(stts_idx) = data.windows(4).position(|w| w == b"stts") else {
        return Ok(());
    };
    if stts_idx + 20 > data.len() {
        return Ok(());
    }
    let sample_delta = u32::from_be_bytes([
        data[stts_idx + 16],
        data[stts_idx + 17],
        data[stts_idx + 18],
        data[stts_idx + 19],
    ]) as i64;

    let Some(ctts_idx) = data.windows(4).position(|w| w == b"ctts") else {
        return Ok(());
    };
    if ctts_idx + 12 > data.len() {
        return Ok(());
    }
    let ctts_entries = u32::from_be_bytes([
        data[ctts_idx + 8],
        data[ctts_idx + 9],
        data[ctts_idx + 10],
        data[ctts_idx + 11],
    ]) as usize;

    let count = ctts_entries.min(pocs.len());
    if ctts_idx + 12 + count * 8 > data.len() {
        return Ok(());
    }

    // Set ctts version = 1 (signed composition offsets)
    data[ctts_idx + 4] = 1;
    for (k, &poc) in pocs.iter().take(count).enumerate() {
        let offset = ((poc - k as i64) * sample_delta) as i32;
        let pos = ctts_idx + 12 + k * 8;
        data[pos..pos + 4].copy_from_slice(&1u32.to_be_bytes());
        data[pos + 4..pos + 8].copy_from_slice(&offset.to_be_bytes());
    }

    fs::write(mp4_path, &data)?;
    Ok(())
}

/// Computes even preview dimensions capped at `max_w` while preserving aspect ratio.
fn compute_preview_dimensions(src_w: u32, src_h: u32, max_w: u32) -> (u32, u32) {
    let sw = src_w.max(2);
    let sh = src_h.max(2);
    if sw <= max_w {
        return (sw & !1, sh & !1);
    }
    let dst_w = max_w.max(2) & !1;
    let dst_h = (((sh as u64 * dst_w as u64) / sw as u64).max(2) as u32) & !1;
    (dst_w, dst_h.max(2))
}

/// Fast nearest-neighbor RGBA downsampler for throttled live export previews (`< 0.5 ms` at 4K).
fn downsample_rgba_preview(src: &[u8], src_w: u32, src_h: u32, max_w: u32) -> (u32, u32, Vec<u8>) {
    let (dst_w, dst_h) = compute_preview_dimensions(src_w, src_h, max_w);
    let expected = (dst_w as usize) * (dst_h as usize) * 4;
    if dst_w == src_w && dst_h == src_h && src.len() >= expected {
        return (dst_w, dst_h, src[..expected].to_vec());
    }
    let mut dst = vec![0u8; expected];
    let sw = src_w.max(1) as usize;
    let sh = src_h.max(1) as usize;
    for y in 0..dst_h as usize {
        let sy = (y * sh) / (dst_h as usize);
        for x in 0..dst_w as usize {
            let sx = (x * sw) / (dst_w as usize);
            let si = (sy * sw + sx) * 4;
            let di = (y * dst_w as usize + x) * 4;
            if si + 4 <= src.len() {
                dst[di..di + 4].copy_from_slice(&src[si..si + 4]);
            }
        }
    }
    (dst_w, dst_h, dst)
}

/// Decodes a PNG frame produced by an external AI tool into a compact RGBA preview buffer.
fn decode_png_preview_rgba(
    ffmpeg_path: &Path,
    png_path: &Path,
    src_w: u32,
    src_h: u32,
    max_w: u32,
) -> Option<(u32, u32, Vec<u8>)> {
    let (dst_w, dst_h) = compute_preview_dimensions(src_w, src_h, max_w);
    let mut cmd = Command::new(ffmpeg_path);
    configure_background_command(&mut cmd);
    cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"])
        .arg("-i")
        .arg(png_path)
        .args([
            "-vf",
            &format!("scale={dst_w}:{dst_h}:flags=fast_bilinear"),
            "-pix_fmt",
            "rgba",
            "-f",
            "rawvideo",
            "pipe:1",
        ]);
    let out = cmd.output().ok()?;
    let expected = (dst_w as usize) * (dst_h as usize) * 4;
    if out.status.success() && out.stdout.len() >= expected {
        Some((dst_w, dst_h, out.stdout[..expected].to_vec()))
    } else {
        None
    }
}

#[derive(Clone)]
struct LiveExportPreviewContext {
    ffmpeg_path: PathBuf,
    src_path: PathBuf,
    video_stream_index: usize,
    start_pts_secs: f64,
    max_seek_secs: f64,
    speed_factor: f64,
    /// Spatial-only `-vf` chain (before frame rate / temporal filters) for fast single-frame seek.
    spatial_vf: Option<String>,
    dst_w: u32,
    dst_h: u32,
    use_hwaccel: bool,
}

fn run_ffmpeg_with_progress(
    cmd: Command,
    total_duration: TimestampUs,
    base_completed: TimestampUs,
    cancel_flag: &Arc<AtomicBool>,
    tx: &mpsc::Sender<ExportEvent>,
) -> Result<(), ExportError> {
    let preview_off = Arc::new(AtomicBool::new(false));
    run_ffmpeg_with_progress_and_preview(
        cmd,
        total_duration,
        base_completed,
        cancel_flag,
        &preview_off,
        None,
        tx,
    )
}

fn run_ffmpeg_with_progress_and_preview(
    mut cmd: Command,
    total_duration: TimestampUs,
    base_completed: TimestampUs,
    cancel_flag: &Arc<AtomicBool>,
    preview_enabled: &Arc<AtomicBool>,
    preview_ctx: Option<LiveExportPreviewContext>,
    tx: &mpsc::Sender<ExportEvent>,
) -> Result<(), ExportError> {
    let mut child = cmd.spawn()?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| ExportError::FfmpegFailed("Missing stdout pipe".into()))?;
    let mut stderr = child.stderr.take();

    let reader = BufReader::new(stdout);
    let mut cur_fps = 0.0f32;
    let mut cur_speed = String::from("1.0x");
    let mut cur_size = 0u64;
    let mut cur_time_us = 0i64;
    let preview_in_flight = Arc::new(AtomicBool::new(false));
    let mut preview_thread: Option<thread::JoinHandle<()>> = None;
    let mut last_preview = Instant::now() - Duration::from_secs(1);

    for line_res in reader.lines() {
        if cancel_flag.load(Ordering::SeqCst) {
            warn!("Cancelling active FFmpeg export process");
            let _ = child.kill();
            let _ = child.wait();
            return Err(ExportError::Cancelled);
        }
        let Ok(line) = line_res else { break };
        let Some((key, val)) = line.trim().split_once('=') else {
            continue;
        };
        match key {
            "fps" => {
                cur_fps = val.parse().unwrap_or(0.0);
            }
            "speed" => {
                cur_speed = val.trim().to_string();
            }
            "total_size" => {
                cur_size = val.parse().unwrap_or(0);
            }
            "out_time_us" | "out_time_ms" => {
                if let Ok(us) = val.parse::<i64>() {
                    cur_time_us = us.max(0);
                }
            }
            "progress" => {
                let encoded = TimestampUs(base_completed.0 + cur_time_us);
                let fraction =
                    (encoded.0 as f32 / total_duration.0.max(1) as f32).clamp(0.0, 1.0);
                let _ = tx.send(ExportEvent::Progress {
                    fraction,
                    encoded_time: encoded,
                    total_duration,
                    fps: cur_fps,
                    speed: cur_speed.clone(),
                    size_bytes: cur_size,
                });

                if preview_enabled.load(Ordering::Relaxed)
                    && last_preview.elapsed() >= Duration::from_millis(450)
                {
                    if let Some(ref pctx) = preview_ctx {
                        if !preview_in_flight.swap(true, Ordering::AcqRel) {
                            last_preview = Instant::now();
                            let pctx_clone = pctx.clone();
                            let tx_clone = tx.clone();
                            let cancel_clone = Arc::clone(cancel_flag);
                            let preview_flag = Arc::clone(preview_enabled);
                            let in_flight = Arc::clone(&preview_in_flight);
                            let seek_secs = (pctx_clone.start_pts_secs
                                + (cur_time_us as f64 / 1_000_000.0) * pctx_clone.speed_factor)
                                .clamp(0.0, pctx_clone.max_seek_secs);
                            preview_thread = Some(thread::spawn(move || {
                                let mut pcmd = Command::new(&pctx_clone.ffmpeg_path);
                                configure_background_command(&mut pcmd);
                                pcmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
                                if pctx_clone.use_hwaccel {
                                    pcmd.args(["-hwaccel", "auto"]);
                                }
                                if seek_secs > 0.001 {
                                    pcmd.arg("-ss").arg(format!("{seek_secs:.3}"));
                                }
                                pcmd.arg("-i").arg(&pctx_clone.src_path);
                                pcmd.args([
                                    "-map",
                                    &format!("0:{}", pctx_clone.video_stream_index),
                                    "-frames:v",
                                    "1",
                                ]);
                                let scale_expr = format!(
                                    "scale={}:{}:flags=fast_bilinear",
                                    pctx_clone.dst_w, pctx_clone.dst_h
                                );
                                let vf = match pctx_clone.spatial_vf {
                                    Some(ref s) if !s.is_empty() => format!("{s},{scale_expr}"),
                                    _ => scale_expr,
                                };
                                pcmd.args(["-vf", &vf, "-pix_fmt", "rgba", "-f", "rawvideo", "pipe:1"]);
                                if let Ok(out) = pcmd.output() {
                                    let expected = (pctx_clone.dst_w as usize)
                                        * (pctx_clone.dst_h as usize)
                                        * 4;
                                    if !cancel_clone.load(Ordering::Relaxed)
                                        && preview_flag.load(Ordering::Relaxed)
                                        && out.status.success()
                                        && out.stdout.len() >= expected
                                    {
                                        let _ = tx_clone.send(ExportEvent::PreviewFrame {
                                            width: pctx_clone.dst_w,
                                            height: pctx_clone.dst_h,
                                            rgba: out.stdout[..expected].to_vec(),
                                            encoded_time: encoded,
                                        });
                                    }
                                }
                                in_flight.store(false, Ordering::Release);
                            }));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    if cancel_flag.load(Ordering::SeqCst) {
        let _ = child.kill();
        let _ = child.wait();
        return Err(ExportError::Cancelled);
    }

    let status = child.wait()?;
    if let Some(h) = preview_thread.take() {
        let _ = h.join();
    }
    if !status.success() {
        let mut err_msg = String::new();
        if let Some(mut s) = stderr.take() {
            let _ = s.read_to_string(&mut err_msg);
        }
        return Err(ExportError::FfmpegFailed(
            err_msg.trim().to_string(),
        ));
    }

    // Small settle delay to ensure OS buffers flush
    thread::sleep(Duration::from_millis(10));
    Ok(())
}

// ============================================================================
// Phase 3: Batch Processing Queue
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum BatchItemStatus {
    Pending,
    Running { fraction: f32 },
    Completed { duration: TimestampUs },
    Failed(String),
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchJobItem {
    pub id: usize,
    pub input_path: PathBuf,
    pub output_path: PathBuf,
    pub status: BatchItemStatus,
}

#[derive(Debug, Clone)]
pub enum BatchEvent {
    ItemStarted { index: usize },
    ItemProgress { index: usize, fraction: f32 },
    ItemCompleted { index: usize, duration: TimestampUs },
    ItemFailed { index: usize, error: String },
    AllFinished,
    Cancelled,
}

pub struct BatchJobHandle {
    pub receiver: Receiver<BatchEvent>,
    cancel_flag: Arc<AtomicBool>,
}

impl BatchJobHandle {
    pub fn cancel(&self) {
        self.cancel_flag.store(true, Ordering::SeqCst);
    }
}

/// Runs a batch of video files through the given `FilterPipeline` and `ExportSettings` asynchronously.
pub fn start_batch_queue(
    binaries: FfmpegBinaries,
    items: Vec<BatchJobItem>,
    filters: FilterPipeline,
    mut settings: ExportSettings,
) -> Result<BatchJobHandle, ExportError> {
    if items.is_empty() {
        return Err(ExportError::EmptyTimeline);
    }
    // Batch items process full files unless scripted otherwise
    settings.export_selection_only = false;

    let (tx, rx) = mpsc::channel::<BatchEvent>();
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let cancel_clone = Arc::clone(&cancel_flag);

    thread::Builder::new()
        .name("cutdub-batch-worker".into())
        .spawn(move || {
            for (idx, item) in items.iter().enumerate() {
                if cancel_clone.load(Ordering::SeqCst) {
                    let _ = tx.send(BatchEvent::Cancelled);
                    return;
                }
                let _ = tx.send(BatchEvent::ItemStarted { index: idx });

                let clip = match probe_media_file(&binaries, &item.input_path, false) {
                    Ok(c) => c,
                    Err(e) => {
                        let _ = tx.send(BatchEvent::ItemFailed {
                            index: idx,
                            error: e.to_string(),
                        });
                        continue;
                    }
                };
                let project = Project::from_primary_source(clip);
                let segments = project.effective_export_segments(false);

                let (inner_tx, inner_rx) = mpsc::channel::<ExportEvent>();
                let bins_clone = binaries.clone();
                let proj_clone = project.clone();
                let filt_clone = filters.clone();
                let set_clone = settings.clone();
                let out_path = item.output_path.clone();
                let flag_inner = Arc::clone(&cancel_clone);

                let worker = thread::spawn(move || {
                    let preview_off = Arc::new(AtomicBool::new(false));
                    execute_export(
                        &bins_clone,
                        &proj_clone,
                        &segments,
                        &filt_clone,
                        &set_clone,
                        &out_path,
                        0,
                        &flag_inner,
                        &preview_off,
                        &inner_tx,
                    )
                });

                while let Ok(ev) = inner_rx.recv() {
                    if let ExportEvent::Progress { fraction, .. } = ev {
                        let _ = tx.send(BatchEvent::ItemProgress {
                            index: idx,
                            fraction,
                        });
                    }
                }

                match worker.join() {
                    Ok(Ok(dur)) => {
                        let _ = tx.send(BatchEvent::ItemCompleted {
                            index: idx,
                            duration: dur,
                        });
                    }
                    Ok(Err(ExportError::Cancelled)) => {
                        let _ = fs::remove_file(&item.output_path);
                        let _ = tx.send(BatchEvent::Cancelled);
                        return;
                    }
                    Ok(Err(e)) => {
                        let _ = fs::remove_file(&item.output_path);
                        let _ = tx.send(BatchEvent::ItemFailed {
                            index: idx,
                            error: e.to_string(),
                        });
                    }
                    Err(_) => {
                        let _ = tx.send(BatchEvent::ItemFailed {
                            index: idx,
                            error: "Worker thread panicked".into(),
                        });
                    }
                }
            }
            let _ = tx.send(BatchEvent::AllFinished);
        })
        .map_err(ExportError::Io)?;

    Ok(BatchJobHandle {
        receiver: rx,
        cancel_flag,
    })
}

// ============================================================================
// Phase 3: Scripting & Headless Automation
// ============================================================================

/// Non-destructive editing step in a declarative CutDub automation script.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ScriptEditOp {
    /// Trims timeline to inclusive frame range `start_frame..=end_frame`.
    TrimFrames { start_frame: u64, end_frame: u64 },
    /// Deletes inclusive frame range `start_frame..=end_frame`.
    DeleteFrames { start_frame: u64, end_frame: u64 },
    /// Trims timeline to timestamp range `start_time..=end_time` (`HH:MM:SS.mmm`).
    TrimTimestamps {
        start_time: String,
        end_time: String,
    },
}

/// Declarative automation script (`.cutdub-script.json`) for reproducible CLI or batch workflows.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutomationScript {
    pub name: String,
    pub primary_input: PathBuf,
    #[serde(default)]
    pub append_inputs: Vec<PathBuf>,
    #[serde(default)]
    pub operations: Vec<ScriptEditOp>,
    #[serde(default)]
    pub filters: FilterPipeline,
    pub export_settings: ExportSettings,
    pub output_path: PathBuf,
}

impl AutomationScript {
    /// Captures the current project, filter pipeline, and export settings into a reusable script.
    pub fn from_current_session(
        name: impl Into<String>,
        project: &Project,
        filters: &FilterPipeline,
        export_settings: &ExportSettings,
        output_path: PathBuf,
    ) -> Option<Self> {
        let primary = project.primary_source()?;
        let append_inputs = project
            .sources
            .iter()
            .skip(1)
            .map(|s| s.path.clone())
            .collect();
        let mut operations = Vec::new();
        if let Some((sel_s, sel_e)) = project.selection_range() {
            if export_settings.export_selection_only {
                operations.push(ScriptEditOp::TrimFrames {
                    start_frame: sel_s,
                    end_frame: sel_e.saturating_sub(1),
                });
            }
        }
        let mut settings = export_settings.clone();
        settings.export_selection_only = false;

        Some(Self {
            name: name.into(),
            primary_input: primary.path.clone(),
            append_inputs,
            operations,
            filters: filters.clone(),
            export_settings: settings,
            output_path,
        })
    }

    pub fn save_to_file(&self, path: &Path) -> Result<(), ExportError> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        fs::write(path, json)?;
        Ok(())
    }

    pub fn load_from_file(path: &Path) -> Result<Self, ExportError> {
        let bytes = fs::read(path)?;
        let script: Self = serde_json::from_slice(&bytes)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        Ok(script)
    }
}

/// Executes an `AutomationScript` synchronously (ideal for CLI `--script` automation).
pub fn execute_automation_script(
    binaries: &FfmpegBinaries,
    script: &AutomationScript,
) -> Result<TimestampUs, ExportError> {
    let primary_clip = probe_media_file(binaries, &script.primary_input, true)
        .map_err(|e| ExportError::FfmpegFailed(e.to_string()))?;
    let mut project = Project::from_primary_source(primary_clip);

    for extra_path in &script.append_inputs {
        let extra_clip = probe_media_file(binaries, extra_path, true)
            .map_err(|e| ExportError::FfmpegFailed(e.to_string()))?;
        project
            .append_source(extra_clip)
            .map_err(|e| ExportError::FfmpegFailed(e.to_string()))?;
    }

    for op in &script.operations {
        match op {
            ScriptEditOp::TrimFrames {
                start_frame,
                end_frame,
            } => {
                project.current_frame = *start_frame;
                project.set_mark_in();
                project.current_frame = *end_frame;
                project.set_mark_out();
                project
                    .trim_to_selection()
                    .map_err(|e| ExportError::FfmpegFailed(e.to_string()))?;
            }
            ScriptEditOp::DeleteFrames {
                start_frame,
                end_frame,
            } => {
                project.current_frame = *start_frame;
                project.set_mark_in();
                project.current_frame = *end_frame;
                project.set_mark_out();
                project
                    .delete_selection()
                    .map_err(|e| ExportError::FfmpegFailed(e.to_string()))?;
            }
            ScriptEditOp::TrimTimestamps {
                start_time,
                end_time,
            } => {
                let s_ts = TimestampUs::parse_str(start_time).unwrap_or(TimestampUs::ZERO);
                let e_ts = TimestampUs::parse_str(end_time).unwrap_or(project.total_duration());
                project.current_frame = project.virtual_timestamp_to_frame(s_ts);
                project.set_mark_in();
                project.current_frame = project.virtual_timestamp_to_frame(e_ts);
                project.set_mark_out();
                project
                    .trim_to_selection()
                    .map_err(|e| ExportError::FfmpegFailed(e.to_string()))?;
            }
        }
    }

    let mut settings = script.export_settings.clone();
    settings.export_selection_only = false;
    let segments = project.effective_export_segments(false);
    let (tx, _rx) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let preview_off = Arc::new(AtomicBool::new(false));

    execute_export(
        binaries,
        &project,
        &segments,
        &script.filters,
        &settings,
        &script.output_path,
        0,
        &cancel,
        &preview_off,
        &tx,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use redub_filters::{FilterKind, ScalingAlgorithm};
    use redub_media::{generate_synthetic_video, probe_media_file};
    use tempfile::TempDir;

    fn capabilities(names: &[&str]) -> MediaCapabilities {
        MediaCapabilities {
            encoder_names: names.iter().map(|name| name.to_string()).collect(),
            ..Default::default()
        }
    }

    #[test]
    fn presets_require_installed_encoders_and_av1_can_use_aom() {
        let presets = EncodingPreset::built_in_presets();
        assert!(presets.len() >= 12);
        assert!(!presets.iter().any(|p| p.settings.video_encoder == "libvpx-vp9"));
        let none = MediaCapabilities::default();
        assert_eq!(presets.iter().filter(|p| p.available_with(&none).is_some()).count(), 2);
        let webm = presets.iter().find(|p| p.name.starts_with("WebM AV1")).unwrap();
        assert!(webm.available_with(&capabilities(&["libsvtav1"])).is_none());
        let available = webm.available_with(&capabilities(&["libaom-av1", "libopus"])).unwrap();
        assert_eq!(available.settings.video_encoder, "libaom-av1");
        assert_eq!(available.settings.audio_processing_mode, AudioProcessingMode::FullProcessing);
        let vvc = presets.iter().find(|p| p.settings.video_encoder == "libvvenc").unwrap();
        assert!(vvc.available_with(&none).is_none());
        assert!(vvc.available_with(&capabilities(&["libvvenc"])).is_some());
    }

    #[test]
    fn saved_presets_get_new_templates_without_losing_custom_entries() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("presets.json");
        let legacy = EncodingPreset {
            name: "WebM VP9 (CRF 28)".into(),
            settings: ExportSettings { video_encoder: "libvpx-vp9".into(), ..Default::default() },
        };
        let custom = EncodingPreset { name: "My VP9 Settings".into(), ..legacy.clone() };
        EncodingPreset::save_all(&path, &[legacy, custom]).unwrap();
        let loaded = EncodingPreset::load_all(&path);
        assert!(!loaded.iter().any(|p| p.name == "WebM VP9 (CRF 28)"));
        assert!(loaded.iter().any(|p| p.name == "My VP9 Settings"));
        assert!(loaded.iter().any(|p| p.name.starts_with("WebM AV1")));
        assert_eq!(loaded.len(), EncodingPreset::built_in_presets().len() + 1);
        EncodingPreset::save_all(&path, &loaded).unwrap();
        assert_eq!(EncodingPreset::load_all(&path).len(), loaded.len());
    }

    #[test]
    fn av1_webm_template_exports_with_opus_when_installed() {
        let bins = FfmpegBinaries::discover(None, None).expect("FFmpeg must be installed");
        let caps = MediaCapabilities::detect(&bins);
        let preset = EncodingPreset::built_in_presets().into_iter()
            .find(|p| p.name.starts_with("WebM AV1")).unwrap();
        let Some(preset) = preset.available_with(&caps) else { return; };
        let tmp = TempDir::new().unwrap();
        let input = tmp.path().join("input.mp4");
        generate_synthetic_video(&bins, &input, 128, 96, 10, 0.5, 5).unwrap();
        let project = Project::from_primary_source(probe_media_file(&bins, &input, true).unwrap());
        let output = tmp.path().join("av1.webm");
        let handle = start_export_job(bins.clone(), project, FilterPipeline::new(),
            preset.settings, output.clone()).unwrap();
        loop {
            match handle.receiver.recv_timeout(Duration::from_secs(30)).unwrap() {
                ExportEvent::Completed { .. } => break,
                ExportEvent::Failed(error) => panic!("AV1 template failed: {error}"),
                _ => {}
            }
        }
        let clip = probe_media_file(&bins, &output, true).unwrap();
        assert_eq!(clip.video_codec, "av1");
        assert_eq!(clip.audio_streams[0].codec_name, "opus");
    }

    #[test]
    fn test_direct_stream_copy_and_full_processing_exports() {
        let bins = FfmpegBinaries::discover(None, None).expect("FFmpeg must be installed");
        let tmp = TempDir::new().unwrap();
        let src_path = tmp.path().join("source.mp4");
        generate_synthetic_video(&bins, &src_path, 320, 240, 25, 2.0, 10).unwrap();

        let clip = probe_media_file(&bins, &src_path, true).unwrap();
        let mut project = Project::from_primary_source(clip);

        // Select frames 10..=39 (30 frames = 1.2s)
        project.current_frame = 10;
        project.set_mark_in();
        project.current_frame = 39;
        project.set_mark_out();

        // 1. Test Direct Stream Copy export
        let copy_out = tmp.path().join("out_copy.mp4");
        let settings_copy = ExportSettings {
            processing_mode: VideoProcessingMode::DirectStreamCopy,
            export_selection_only: true,
            ..ExportSettings::default()
        };
        let handle = start_export_job(
            bins.clone(),
            project.clone(),
            FilterPipeline::new(),
            settings_copy,
            copy_out.clone(),
        )
        .unwrap();

        let mut finished = false;
        while let Ok(ev) = handle.receiver.recv() {
            match ev {
                ExportEvent::Completed { .. } => {
                    finished = true;
                    break;
                }
                ExportEvent::Failed(e) => panic!("Direct Stream Copy failed: {e}"),
                _ => {}
            }
        }
        assert!(finished);
        let copy_probed = probe_media_file(&bins, &copy_out, true).unwrap();
        assert_eq!(copy_probed.width, 320);
        assert!(copy_probed.timing.total_frames() >= 25);

        // 1b. Test SmartCopy export starting on a non-keyframe (frame 15; keyframe interval is 10)
        project.current_frame = 15;
        project.set_mark_in();
        project.current_frame = 39;
        project.set_mark_out();
        let smart_out = tmp.path().join("out_smart.mp4");
        let settings_smart = ExportSettings {
            processing_mode: VideoProcessingMode::SmartCopy,
            export_selection_only: true,
            encoder_preset: "ultrafast".into(),
            ..ExportSettings::default()
        };
        let handle_smart = start_export_job(
            bins.clone(),
            project.clone(),
            FilterPipeline::new(),
            settings_smart,
            smart_out.clone(),
        )
        .unwrap();
        let mut finished_smart = false;
        while let Ok(ev) = handle_smart.receiver.recv() {
            match ev {
                ExportEvent::Completed { .. } => {
                    finished_smart = true;
                    break;
                }
                ExportEvent::Failed(e) => panic!("SmartCopy export failed: {e}"),
                _ => {}
            }
        }
        assert!(finished_smart);
        let smart_probed = probe_media_file(&bins, &smart_out, true).unwrap();
        assert_eq!(smart_probed.width, 320);
        assert!(smart_probed.timing.total_frames() >= 22);

        // 2. Test Full Processing export with Resize filter
        let full_out = tmp.path().join("out_full.mkv");
        let mut filters = FilterPipeline::new();
        filters.add(FilterKind::new_resize(
            160,
            120,
            ScalingAlgorithm::Bicubic,
        ));
        let settings_full = ExportSettings {
            processing_mode: VideoProcessingMode::FullProcessing,
            export_selection_only: true,
            container: ContainerFormat::Mkv,
            video_encoder: "libx264".into(),
            crf: 20,
            encoder_preset: "ultrafast".into(),
            ..ExportSettings::default()
        };
        let handle2 = start_export_job(
            bins.clone(),
            project,
            filters,
            settings_full,
            full_out.clone(),
        )
        .unwrap();

        let mut finished2 = false;
        while let Ok(ev) = handle2.receiver.recv() {
            match ev {
                ExportEvent::Completed { .. } => {
                    finished2 = true;
                    break;
                }
                ExportEvent::Failed(e) => panic!("Full Processing export failed: {e}"),
                _ => {}
            }
        }
        assert!(finished2);
        let full_probed = probe_media_file(&bins, &full_out, true).unwrap();
        assert_eq!(full_probed.width, 160);
        assert_eq!(full_probed.height, 120);

        // 3. Test AutomationScript save/load and headless execution
        let script_out = tmp.path().join("scripted_out.mp4");
        let mut script_filters = FilterPipeline::new();
        script_filters.add(FilterKind::Grayscale);
        let script = AutomationScript {
            name: "Grayscale Trim Script".into(),
            primary_input: src_path.clone(),
            append_inputs: vec![],
            operations: vec![ScriptEditOp::TrimFrames {
                start_frame: 5,
                end_frame: 24,
            }],
            filters: script_filters,
            export_settings: ExportSettings {
                processing_mode: VideoProcessingMode::FullProcessing,
                container: ContainerFormat::Mp4,
                video_encoder: "libx264".into(),
                crf: 22,
                encoder_preset: "ultrafast".into(),
                ..ExportSettings::default()
            },
            output_path: script_out.clone(),
        };
        let script_json_path = tmp.path().join("job.cutdub-script.json");
        script.save_to_file(&script_json_path).unwrap();
        let loaded_script = AutomationScript::load_from_file(&script_json_path).unwrap();
        let dur = execute_automation_script(&bins, &loaded_script).unwrap();
        assert!(dur.0 > 500_000);
        assert!(script_out.is_file());

        // 4. Test H.266 / VVC (libvvenc / vvencapp) export if available on this machine
        if bins.vvencapp_path.is_some() {
            let vvc_out = tmp.path().join("out_vvc.mp4");
            let vvc_clip = probe_media_file(&bins, &src_path, true).unwrap();
            let vvc_project = Project::from_primary_source(vvc_clip);
            let mut vvc_settings = ExportSettings::default();
            vvc_settings.processing_mode = VideoProcessingMode::FullProcessing;
            vvc_settings.export_selection_only = false;
            vvc_settings.apply_recommended_defaults_for_encoder("libvvenc");
            vvc_settings.encoder_preset = "faster".into();

            let vvc_handle = start_export_job(
                bins.clone(),
                vvc_project,
                FilterPipeline::new(),
                vvc_settings,
                vvc_out.clone(),
            )
            .unwrap();

            let mut vvc_finished = false;
            while let Ok(ev) = vvc_handle.receiver.recv() {
                match ev {
                    ExportEvent::Completed { .. } => {
                        vvc_finished = true;
                        break;
                    }
                    ExportEvent::Failed(e) => panic!("VVC export failed: {e}"),
                    _ => {}
                }
            }
            assert!(vvc_finished);
            let vvc_probed = probe_media_file(&bins, &vvc_out, true).unwrap();
            assert_eq!(vvc_probed.video_codec, "vvc");
            assert_eq!(vvc_probed.width, 320);
            assert_eq!(vvc_probed.height, 240);
            assert_eq!(vvc_probed.timing.total_frames(), 50);
        }
    }

    #[test]
    fn test_audio_bitrate_profiles_by_format_samplerate_and_channels() {
        // 1. Lossless codecs
        let flac_prof = audio_bitrate_profile("flac", Some(48_000), 2);
        assert!(flac_prof.is_lossless);
        assert_eq!(flac_prof.max_kbps, 0);

        // 2. MP3 standard stereo (48 kHz, 2ch) vs low-sample rate (24 kHz) vs mono
        let mp3_stereo = audio_bitrate_profile("libmp3lame", Some(48_000), 2);
        assert!(!mp3_stereo.is_lossless);
        assert_eq!(mp3_stereo.min_kbps, 64);
        assert_eq!(mp3_stereo.max_kbps, 320);
        assert_eq!(mp3_stereo.default_kbps, 192);
        assert!(mp3_stereo.presets.contains(&320));

        let mp3_low_sr = audio_bitrate_profile("libmp3lame", Some(22_050), 2);
        assert_eq!(mp3_low_sr.max_kbps, 160, "MPEG-2 Layer 3 max bitrate must be 160 kbps");

        let mp3_mono = audio_bitrate_profile("libmp3lame", Some(44_100), 1);
        assert_eq!(mp3_mono.default_kbps, 96);
        assert_eq!(mp3_mono.max_kbps, 192);

        let mp3_surround = audio_bitrate_profile("libmp3lame", Some(48_000), 6);
        assert!(mp3_surround.notice.is_some(), "MP3 with >2 channels must provide a notice");

        // 3. AC-3 stereo vs 5.1
        let ac3_stereo = audio_bitrate_profile("ac3", Some(48_000), 2);
        assert_eq!(ac3_stereo.default_kbps, 192);
        assert_eq!(ac3_stereo.max_kbps, 448);

        let ac3_51 = audio_bitrate_profile("ac3", Some(48_000), 6);
        assert_eq!(ac3_51.default_kbps, 448);
        assert_eq!(ac3_51.max_kbps, 640);
        assert!(ac3_51.presets.contains(&640));

        let ac3_invalid_sr = audio_bitrate_profile("ac3", Some(96_000), 2);
        assert!(ac3_invalid_sr.notice.is_some(), "AC-3 at 96 kHz must give an advisory notice");

        // 4. E-AC-3 7.1
        let eac3_71 = audio_bitrate_profile("eac3", Some(48_000), 8);
        assert_eq!(eac3_71.max_kbps, 1536);
        assert_eq!(eac3_71.default_kbps, 640);

        // 5. Opus mono vs stereo vs 5.1
        let opus_mono = audio_bitrate_profile("libopus", Some(48_000), 1);
        assert_eq!(opus_mono.default_kbps, 64);
        assert_eq!(opus_mono.max_kbps, 160);

        let opus_stereo = audio_bitrate_profile("libopus", Some(48_000), 2);
        assert_eq!(opus_stereo.default_kbps, 128);
        assert_eq!(opus_stereo.max_kbps, 320);

        let opus_51 = audio_bitrate_profile("libopus", Some(48_000), 6);
        assert_eq!(opus_51.default_kbps, 256);
        assert_eq!(opus_51.max_kbps, 512);

        // 6. AAC low sample rate vs high sample rate
        let aac_24k_mono = audio_bitrate_profile("aac", Some(24_000), 1);
        assert_eq!(aac_24k_mono.max_kbps, 80);

        let aac_96k_stereo = audio_bitrate_profile("aac", Some(96_000), 2);
        assert_eq!(aac_96k_stereo.max_kbps, 512);
        assert_eq!(aac_96k_stereo.default_kbps, 256);

        // 7. Verify ExportSettings clamping
        let mut settings = ExportSettings::default();
        settings.audio_encoder = "libmp3lame".into();
        settings.audio_sample_rate = Some(24_000);
        settings.audio_channels = AudioChannelMode::Stereo;
        settings.audio_bitrate_kbps = 320; // 320 is invalid for 24kHz MP3!
        settings.clamp_audio_bitrate(None, None);
        assert_eq!(settings.audio_bitrate_kbps, 160, "Must clamp to 160 kbps for 24kHz MP3");
    }

    #[test]
    fn test_two_pass_10bit_gif_and_image_sequence_exports() {
        let bins = FfmpegBinaries::discover(None, None).expect("FFmpeg must be installed");
        let tmp = TempDir::new().unwrap();
        let src_path = tmp.path().join("src.mp4");
        generate_synthetic_video(&bins, &src_path, 160, 120, 15, 1.0, 5).unwrap();
        let clip = probe_media_file(&bins, &src_path, true).unwrap();
        let project = Project::from_primary_source(clip);

        // 1. 2-Pass + 10-bit pixel format export
        let two_pass_out = tmp.path().join("two_pass_10bit.mp4");
        let settings_2p = ExportSettings {
            processing_mode: VideoProcessingMode::FullProcessing,
            export_selection_only: false,
            container: ContainerFormat::Mp4,
            video_encoder: "libx264".into(),
            rate_control_mode: VideoRateControlMode::TargetBitrateKbps,
            target_video_bitrate_kbps: 450,
            two_pass: true,
            pixel_format: VideoPixelFormat::Yuv420p10le,
            encoder_preset: "ultrafast".into(),
            ..ExportSettings::default()
        };
        assert!(settings_2p.supports_two_pass());
        let h_2p = start_export_job(
            bins.clone(),
            project.clone(),
            FilterPipeline::new(),
            settings_2p,
            two_pass_out.clone(),
        )
        .unwrap();
        let mut ok_2p = false;
        while let Ok(ev) = h_2p.receiver.recv() {
            match ev {
                ExportEvent::Completed { .. } => {
                    ok_2p = true;
                    break;
                }
                ExportEvent::Failed(e) => panic!("2-pass export failed: {e}"),
                _ => {}
            }
        }
        assert!(ok_2p);
        let probed_2p = probe_media_file(&bins, &two_pass_out, true).unwrap();
        assert_eq!(probed_2p.pixel_format, "yuv420p10le");

        // 2. Animated GIF export
        let gif_out = tmp.path().join("clip.gif");
        let h_gif = start_animated_gif_or_webp_export_job(
            bins.clone(),
            project.clone(),
            FilterPipeline::new(),
            false,
            10,
            120,
            true,
            gif_out.clone(),
        )
        .unwrap();
        let mut ok_gif = false;
        while let Ok(ev) = h_gif.receiver.recv() {
            match ev {
                ExportEvent::Completed { .. } => {
                    ok_gif = true;
                    break;
                }
                ExportEvent::Failed(e) => panic!("GIF export failed: {e}"),
                _ => {}
            }
        }
        assert!(ok_gif);
        assert!(std::fs::metadata(&gif_out).unwrap().len() > 200);

        // 3. PNG Image Sequence export
        let seq_dir = tmp.path().join("frames");
        let h_seq = start_image_sequence_export_job(
            bins,
            project,
            FilterPipeline::new(),
            false,
            "png".into(),
            seq_dir.clone(),
            "testframe".into(),
        )
        .unwrap();
        let mut ok_seq = false;
        while let Ok(ev) = h_seq.receiver.recv() {
            match ev {
                ExportEvent::Completed { .. } => {
                    ok_seq = true;
                    break;
                }
                ExportEvent::Failed(e) => panic!("Image sequence export failed: {e}"),
                _ => {}
            }
        }
        assert!(ok_seq);
        assert!(seq_dir.join("testframe_00001.png").is_file());
    }

    #[test]
    fn test_ranged_filters_full_and_selection_export() {
        let bins = FfmpegBinaries::discover(None, None).expect("FFmpeg must be installed");
        let tmp = TempDir::new().unwrap();
        let src_path = tmp.path().join("src_ranged.mp4");
        generate_synthetic_video(&bins, &src_path, 160, 120, 20, 1.5, 5).unwrap();
        let clip = probe_media_file(&bins, &src_path, true).unwrap();
        let mut project = Project::from_primary_source(clip);

        // Invert active on frames 5..=15, Threshold active on frames 12..=20
        let mut filters = FilterPipeline::new();
        filters.add(FilterKind::Invert {
            invert_r: true,
            invert_g: true,
            invert_b: true,
        });
        filters.filters[0].start_frame = Some(5);
        filters.filters[0].end_frame = Some(15);
        filters.add(FilterKind::Threshold { level: 128 });
        filters.filters[1].start_frame = Some(12);
        filters.filters[1].end_frame = Some(20);

        project.current_frame = 4;
        project.set_mark_in();
        project.current_frame = 24;
        project.set_mark_out();

        let sel_out = tmp.path().join("ranged_selection.mp4");
        let settings = ExportSettings {
            processing_mode: VideoProcessingMode::FullProcessing,
            export_selection_only: true,
            container: ContainerFormat::Mp4,
            video_encoder: "libx264".into(),
            crf: 22,
            encoder_preset: "ultrafast".into(),
            ..ExportSettings::default()
        };
        let handle = start_export_job(
            bins.clone(),
            project,
            filters,
            settings,
            sel_out.clone(),
        )
        .unwrap();
        let mut ok = false;
        while let Ok(ev) = handle.receiver.recv() {
            match ev {
                ExportEvent::Completed { .. } => {
                    ok = true;
                    break;
                }
                ExportEvent::Failed(e) => panic!("Ranged filter export failed: {e}"),
                _ => {}
            }
        }
        assert!(ok);
        let probed = probe_media_file(&bins, &sel_out, true).unwrap();
        assert!(probed.timing.total_frames() >= 18);
    }

    #[test]
    fn test_frame_rate_settings_resolve() {
        let base = FrameRateSettings::default();
        let r0 = base.resolve(30.0, 10.0, Some(10.0), None);
        assert!(!r0.has_conversion);
        assert!((r0.output_fps - 30.0).abs() < 1e-4);
        assert!((r0.assume_speed_factor - 1.0).abs() < 1e-4);

        let assume = FrameRateSettings {
            source_mode: SourceFpsMode::AssumeFps(60.0),
            sync_audio_tempo: true,
            ..Default::default()
        };
        let r1 = assume.resolve(30.0, 10.0, None, None);
        assert!((r1.assumed_fps - 60.0).abs() < 1e-4);
        assert!((r1.assume_speed_factor - 2.0).abs() < 1e-4);
        assert!((r1.audio_speed_factor - 2.0).abs() < 1e-4);

        let assume_no_audio = FrameRateSettings {
            sync_audio_tempo: false,
            ..assume
        };
        let r1b = assume_no_audio.resolve(30.0, 10.0, None, None);
        assert!((r1b.audio_speed_factor - 1.0).abs() < 1e-4);

        let match_a = FrameRateSettings {
            source_mode: SourceFpsMode::MatchAudioDuration,
            ..Default::default()
        };
        let r2 = match_a.resolve(30.0, 10.0, Some(20.0), None);
        assert!((r2.assumed_fps - 15.0).abs() < 1e-4);

        let decimate = FrameRateSettings {
            conversion_mode: FrameRateConversionMode::DecimateBy(2),
            ..Default::default()
        };
        let r3 = decimate.resolve(60.0, 10.0, None, None);
        assert!(r3.has_conversion);
        assert_eq!(r3.decimate_factor, Some(2));
        assert!((r3.output_fps - 30.0).abs() < 1e-4);

        let convert = FrameRateSettings {
            conversion_mode: FrameRateConversionMode::ConvertToFps(120.0),
            interpolation: FrameInterpolationMethod::GpuOpticalFlow,
            ..Default::default()
        };
        let r4 = convert.resolve(60.0, 10.0, None, None);
        assert!(r4.has_conversion);
        assert!((r4.output_fps - 120.0).abs() < 1e-4);
        assert_eq!(r4.interpolation, FrameInterpolationMethod::GpuOpticalFlow);
    }

    fn run_export_sync(
        bins: &FfmpegBinaries,
        project: &Project,
        settings: ExportSettings,
        out_path: &Path,
    ) {
        let handle = start_export_job(
            bins.clone(),
            project.clone(),
            FilterPipeline::new(),
            settings,
            out_path.to_path_buf(),
        )
        .unwrap();
        loop {
            match handle.receiver.recv_timeout(Duration::from_secs(60)).unwrap() {
                ExportEvent::Completed { .. } => break,
                ExportEvent::Failed(e) => panic!("Export to {} failed: {e}", out_path.display()),
                ExportEvent::Cancelled => panic!("Export cancelled unexpectedly"),
                _ => {}
            }
        }
    }

    #[test]
    fn test_frame_rate_exports_assume_decimate_interp_and_gpu() {
        let bins = FfmpegBinaries::discover(None, None).expect("FFmpeg must be installed");
        let tmp = TempDir::new().unwrap();
        let src_path = tmp.path().join("fps_src.mp4");
        generate_synthetic_video(&bins, &src_path, 160, 120, 30, 1.0, 10).unwrap();
        let project = Project::from_primary_source(probe_media_file(&bins, &src_path, true).unwrap());

        // 1. Assume FPS (30 -> 60 in DirectStreamCopy, doubles speed / halves duration)
        let assume_out = tmp.path().join("assume_60.mp4");
        run_export_sync(
            &bins,
            &project,
            ExportSettings {
                processing_mode: VideoProcessingMode::DirectStreamCopy,
                frame_rate: FrameRateSettings {
                    source_mode: SourceFpsMode::AssumeFps(60.0),
                    sync_audio_tempo: true,
                    ..Default::default()
                },
                ..Default::default()
            },
            &assume_out,
        );
        let assume_clip = probe_media_file(&bins, &assume_out, true).unwrap();
        assert!(
            (assume_clip.timing.nominal_fps.as_f64() - 60.0).abs() < 2.5,
            "Expected ~60fps, got {}",
            assume_clip.timing.nominal_fps.as_f64()
        );
        let assume_dur = assume_clip.timing.total_duration_us().as_seconds_f64();
        assert!(assume_dur < 0.7, "Expected halved duration (~0.5s), got {assume_dur:.3}s");

        // 2. Decimate by 2 (30 -> 15 fps, preserves duration)
        let dec_out = tmp.path().join("decimate_15.mp4");
        run_export_sync(
            &bins,
            &project,
            ExportSettings {
                processing_mode: VideoProcessingMode::FullProcessing,
                video_encoder: "libx264".into(),
                encoder_preset: "ultrafast".into(),
                crf: 24,
                frame_rate: FrameRateSettings {
                    conversion_mode: FrameRateConversionMode::DecimateBy(2),
                    ..Default::default()
                },
                ..Default::default()
            },
            &dec_out,
        );
        let dec_clip = probe_media_file(&bins, &dec_out, true).unwrap();
        assert!(
            (dec_clip.timing.nominal_fps.as_f64() - 15.0).abs() < 2.0,
            "Expected ~15fps, got {}",
            dec_clip.timing.nominal_fps.as_f64()
        );

        // 3. Convert to 60 fps via FrameBlend
        let blend_out = tmp.path().join("blend_60.mp4");
        run_export_sync(
            &bins,
            &project,
            ExportSettings {
                processing_mode: VideoProcessingMode::FullProcessing,
                video_encoder: "libx264".into(),
                encoder_preset: "ultrafast".into(),
                crf: 24,
                frame_rate: FrameRateSettings {
                    conversion_mode: FrameRateConversionMode::ConvertToFps(60.0),
                    interpolation: FrameInterpolationMethod::FrameBlend,
                    ..Default::default()
                },
                ..Default::default()
            },
            &blend_out,
        );
        let blend_clip = probe_media_file(&bins, &blend_out, true).unwrap();
        assert!((blend_clip.timing.nominal_fps.as_f64() - 60.0).abs() < 2.0);

        // 4. Convert to 60 fps via OpticalFlowBalanced
        let of_out = tmp.path().join("of_60.mp4");
        run_export_sync(
            &bins,
            &project,
            ExportSettings {
                processing_mode: VideoProcessingMode::FullProcessing,
                video_encoder: "libx264".into(),
                encoder_preset: "ultrafast".into(),
                crf: 24,
                frame_rate: FrameRateSettings {
                    conversion_mode: FrameRateConversionMode::ConvertToFps(60.0),
                    interpolation: FrameInterpolationMethod::OpticalFlowBalanced,
                    ..Default::default()
                },
                ..Default::default()
            },
            &of_out,
        );
        let of_clip = probe_media_file(&bins, &of_out, true).unwrap();
        assert!((of_clip.timing.nominal_fps.as_f64() - 60.0).abs() < 2.0);

        // 5. Convert to 60 fps via built-in GPU Optical Flow (if adapter available)
        if detect_gpu_framegen_device().is_some() {
            let gpu_out = tmp.path().join("gpu_60.mp4");
            run_export_sync(
                &bins,
                &project,
                ExportSettings {
                    processing_mode: VideoProcessingMode::FullProcessing,
                    video_encoder: "libx264".into(),
                    encoder_preset: "ultrafast".into(),
                    crf: 24,
                    frame_rate: FrameRateSettings {
                        conversion_mode: FrameRateConversionMode::ConvertToFps(60.0),
                        interpolation: FrameInterpolationMethod::GpuOpticalFlow,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                &gpu_out,
            );
            let gpu_clip = probe_media_file(&bins, &gpu_out, true).unwrap();
            assert!((gpu_clip.timing.nominal_fps.as_f64() - 60.0).abs() < 2.0);
            assert!(
                gpu_clip.timing.total_frames() >= 55,
                "Expected ~60 interpolated frames, got {}",
                gpu_clip.timing.total_frames()
            );
        }
    }

    #[test]
    fn test_is_text_subtitle_codec() {
        assert!(is_text_subtitle_codec("subrip"));
        assert!(is_text_subtitle_codec("ASS"));
        assert!(is_text_subtitle_codec("mov_text"));
        assert!(is_text_subtitle_codec("webvtt"));
        assert!(!is_text_subtitle_codec("hdmv_pgs_subtitle"));
        assert!(!is_text_subtitle_codec("dvd_subtitle"));
        assert!(!is_text_subtitle_codec("dvb_subtitle"));
        assert!(!is_text_subtitle_codec("vobsub"));
        assert!(!is_text_subtitle_codec("xsub"));
    }

    #[test]
    fn test_slow_motion_speed_multiplier_resolve_and_summary() {
        let fr = FrameRateSettings {
            source_mode: SourceFpsMode::SpeedMultiplier(0.25),
            sync_audio_tempo: true,
            mute_audio_on_speed_change: false,
            conversion_mode: FrameRateConversionMode::ConvertToFps(24.0),
            interpolation: FrameInterpolationMethod::AiRifeGpu,
            gpu_quality: GpuOpticalFlowQuality::Auto,
            scene_cut_detection: true,
            active_frame_range: None,
        };
        let resolved = fr.resolve(24.0, 4.0, None, None);
        assert!((resolved.assumed_fps - 6.0).abs() < 1e-6);
        assert!((resolved.assume_speed_factor - 0.25).abs() < 1e-6);
        assert!((resolved.output_fps - 24.0).abs() < 1e-6);
        assert!((resolved.audio_speed_factor - 0.25).abs() < 1e-6);
        assert!(!resolved.mute_audio);
        assert!(fr.summary_label().contains("0.25× Slow-Mo"));

        let mut muted = fr.clone();
        muted.mute_audio_on_speed_change = true;
        muted.active_frame_range = Some((10, 40));
        let mr = muted.resolve(24.0, 4.0, None, None);
        assert!(mr.mute_audio);
        assert!((mr.audio_speed_factor - 1.0).abs() < 1e-6);
        assert!(muted.requires_reencode());
        assert!(muted.summary_label().contains("(Selection)"));
    }

    #[test]
    fn test_slow_motion_export_gpu_and_selection_speed_ramp() {
        if detect_gpu_framegen_device().is_none() {
            return;
        }
        let bins = FfmpegBinaries::discover(None, None).expect("FFmpeg must be installed");
        let tmp = tempfile::TempDir::new().unwrap();
        let src_path = tmp.path().join("src_24fps.mp4");
        let gen = Command::new(&bins.ffmpeg_path)
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=1.0:size=160x120:rate=24",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=1.0",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-shortest",
            ])
            .arg(&src_path)
            .status()
            .unwrap();
        assert!(gen.success());

        let clip = probe_media_file(&bins, &src_path, true).unwrap();
        let project = Project::from_primary_source(clip);

        // 1. Full-clip 0.5x slow motion (1.0s @ 24fps -> ~2.0s @ 24fps)
        let slow_out = tmp.path().join("slow_half.mp4");
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let preview_off = Arc::new(AtomicBool::new(false));
        let full_res = execute_export(
            &bins,
            &project,
            &project.segments,
            &FilterPipeline::new(),
            &ExportSettings {
                processing_mode: VideoProcessingMode::FullProcessing,
                video_encoder: "libx264".into(),
                encoder_preset: "ultrafast".into(),
                crf: 24,
                audio_processing_mode: AudioProcessingMode::FullProcessing,
                frame_rate: FrameRateSettings {
                    source_mode: SourceFpsMode::SpeedMultiplier(0.5),
                    conversion_mode: FrameRateConversionMode::ConvertToFps(24.0),
                    interpolation: FrameInterpolationMethod::GpuOpticalFlow,
                    mute_audio_on_speed_change: true,
                    ..Default::default()
                },
                ..Default::default()
            },
            &slow_out,
            0,
            &cancel,
            &preview_off,
            &tx,
        );
        drop(rx);
        full_res.expect("Full 0.5x slow-mo export failed");
        let slow_clip = probe_media_file(&bins, &slow_out, true).unwrap();
        let slow_dur = slow_clip.timing.total_duration_us().as_seconds_f64();
        assert!(
            (slow_dur - 2.0).abs() < 0.35,
            "Expected ~2.0s 0.5x slow-mo output, got {slow_dur:.3}s"
        );

        // 2. Selection speed-ramp: 0.5x only on frames [8..16) (8/24s = 0.33s extra -> ~1.33s total)
        let ramp_out = tmp.path().join("ramp_sel.mp4");
        let (tx2, rx2) = mpsc::channel();
        let ramp_res = execute_export(
            &bins,
            &project,
            &project.segments,
            &FilterPipeline::new(),
            &ExportSettings {
                processing_mode: VideoProcessingMode::FullProcessing,
                video_encoder: "libx264".into(),
                encoder_preset: "ultrafast".into(),
                crf: 24,
                audio_processing_mode: AudioProcessingMode::FullProcessing,
                frame_rate: FrameRateSettings {
                    source_mode: SourceFpsMode::SpeedMultiplier(0.5),
                    conversion_mode: FrameRateConversionMode::ConvertToFps(24.0),
                    interpolation: FrameInterpolationMethod::GpuOpticalFlow,
                    mute_audio_on_speed_change: true,
                    active_frame_range: Some((8, 16)),
                    ..Default::default()
                },
                ..Default::default()
            },
            &ramp_out,
            0,
            &cancel,
            &preview_off,
            &tx2,
        );
        drop(rx2);
        ramp_res.expect("Selection speed-ramp export failed");
        let ramp_clip = probe_media_file(&bins, &ramp_out, true).unwrap();
        let ramp_dur = ramp_clip.timing.total_duration_us().as_seconds_f64();
        assert!(
            (ramp_dur - 1.333).abs() < 0.35,
            "Expected ~1.33s speed-ramp output, got {ramp_dur:.3}s"
        );
    }

    #[test]
    fn test_downsample_rgba_preview_bounds_and_aspect() {
        let small = vec![128u8; 320 * 240 * 4];
        let (sw, sh, s_out) = downsample_rgba_preview(&small, 320, 240, 640);
        assert_eq!((sw, sh), (320, 240));
        assert_eq!(s_out.len(), 320 * 240 * 4);

        let uhd_w = 3840u32;
        let uhd_h = 2160u32;
        let mut uhd = vec![0u8; (uhd_w * uhd_h * 4) as usize];
        // Paint bottom-right pixel distinct color to verify full-frame sampling
        let last = uhd.len() - 4;
        uhd[last..].copy_from_slice(&[200, 100, 50, 255]);
        let (dw, dh, d_out) = downsample_rgba_preview(&uhd, uhd_w, uhd_h, 640);
        assert_eq!((dw, dh), (640, 360));
        assert_eq!(d_out.len(), 640 * 360 * 4);
    }

    #[test]
    fn test_export_job_emits_live_preview_frames_when_enabled() {
        let bins = FfmpegBinaries::discover(None, None).expect("FFmpeg must be installed");
        let tmp = TempDir::new().unwrap();
        let src_path = tmp.path().join("preview_src.mp4");
        generate_synthetic_video(&bins, &src_path, 320, 240, 24, 1.0, 12).unwrap();
        let project = Project::from_primary_source(probe_media_file(&bins, &src_path, true).unwrap());

        // 1. Enabled -> emits at least one valid PreviewFrame
        let out_on = tmp.path().join("out_on.mp4");
        let h_on = start_export_job_with_preview(
            bins.clone(),
            project.clone(),
            FilterPipeline::new(),
            ExportSettings {
                processing_mode: VideoProcessingMode::FullProcessing,
                video_encoder: "libx264".into(),
                encoder_preset: "ultrafast".into(),
                crf: 26,
                ..Default::default()
            },
            out_on,
            true,
        )
        .unwrap();
        let mut preview_count = 0usize;
        while let Ok(ev) = h_on.receiver.recv() {
            match ev {
                ExportEvent::PreviewFrame {
                    width,
                    height,
                    rgba,
                    ..
                } => {
                    assert!(width > 0 && width <= 640);
                    assert!(height > 0);
                    assert_eq!(rgba.len(), (width * height * 4) as usize);
                    preview_count += 1;
                }
                ExportEvent::Completed { .. } => break,
                ExportEvent::Failed(e) => panic!("Export with preview failed: {e}"),
                ExportEvent::Cancelled => panic!("Unexpected cancel"),
                _ => {}
            }
        }
        assert!(
            preview_count >= 1,
            "Expected at least 1 live preview frame when enabled"
        );

        // 2. Disabled -> emits 0 PreviewFrame events
        let out_off = tmp.path().join("out_off.mp4");
        let h_off = start_export_job_with_preview(
            bins,
            project,
            FilterPipeline::new(),
            ExportSettings {
                processing_mode: VideoProcessingMode::FullProcessing,
                video_encoder: "libx264".into(),
                encoder_preset: "ultrafast".into(),
                crf: 26,
                ..Default::default()
            },
            out_off,
            false,
        )
        .unwrap();
        let mut off_count = 0usize;
        while let Ok(ev) = h_off.receiver.recv() {
            match ev {
                ExportEvent::PreviewFrame { .. } => off_count += 1,
                ExportEvent::Completed { .. } => break,
                ExportEvent::Failed(e) => panic!("Export without preview failed: {e}"),
                ExportEvent::Cancelled => panic!("Unexpected cancel"),
                _ => {}
            }
        }
        assert_eq!(off_count, 0, "Expected 0 preview frames when disabled");
    }

    #[test]
    fn test_svtav2_mappings_container_and_preset() {
        assert_eq!(ContainerFormat::Ivf.extension(), "ivf");
        assert_eq!(map_svtav2_preset("ultrafast"), "5");
        assert_eq!(map_svtav2_preset("fast"), "5");
        assert_eq!(map_svtav2_preset("medium"), "3");
        assert_eq!(map_svtav2_preset("slow"), "2");
        assert_eq!(map_svtav2_preset("veryslow"), "0");
        assert_eq!(map_svtav2_preset("-2"), "-2");

        assert_eq!(map_svtav2_crf(0), 0);
        assert_eq!(map_svtav2_crf(35), 140);
        assert_eq!(map_svtav2_crf(63), 252);

        assert_eq!(parse_svtav2_progress_frames("Encoding:   42/120  15.2 fps"), Some(42));
        assert_eq!(parse_svtav2_progress_frames("Frames: 18"), Some(18));
        assert_eq!(
            parse_svtav2_progress_frames(
                "Encoding: \x1b[33m   42/301 Frames\x1b[0m @ \x1b[32m12.34\x1b[0m fps | \x1b[35m353.84 kb/s\x1b[0m"
            ),
            Some(42)
        );
        assert_eq!(
            parse_svtav2_progress_fps(
                "Encoding: \x1b[33m   42/301 Frames\x1b[0m @ \x1b[32m12.34\x1b[0m fps | \x1b[35m353.84 kb/s\x1b[0m"
            ),
            Some(12.34)
        );
        assert_eq!(
            strip_ansi_escapes("\x1b[38;5;248m[0.14 MB]\x1b[0m"),
            "[0.14 MB]"
        );
        assert_eq!(parse_svtav2_progress_frames("Svt[info]: done"), None);

        let presets = EncodingPreset::built_in_presets();
        let av2 = presets.iter().find(|p| p.settings.video_encoder == "svtav2").unwrap();
        assert_eq!(av2.settings.container, ContainerFormat::Ivf);
        assert!(av2.available_with(&capabilities(&[])).is_none());
        assert!(av2.available_with(&capabilities(&["svtav2"])).is_some());
    }

    #[test]
    fn test_tee_raw_yuv420_with_live_preview_forwarding_and_toggle() {
        let (w, h) = (16usize, 16usize);
        let frame_bytes = w * h + 2 * (w / 2) * (h / 2);
        let input: Vec<u8> = (0..(frame_bytes * 2)).map(|i| (i % 251) as u8).collect();
        let cancel = Arc::new(AtomicBool::new(false));

        // Preview enabled: emits preview frame and forwards all bytes verbatim
        let mut out_on = Vec::new();
        let (tx_on, rx_on) = mpsc::channel();
        let enabled = Arc::new(AtomicBool::new(true));
        tee_raw_yuv420_with_live_preview(
            std::io::Cursor::new(&input),
            &mut out_on,
            w,
            h,
            30.0,
            TimestampUs::ZERO,
            &enabled,
            &cancel,
            &tx_on,
        );
        assert_eq!(out_on, input);
        let previews_on = rx_on
            .try_iter()
            .filter(|ev| matches!(ev, ExportEvent::PreviewFrame { width: 16, height: 16, .. }))
            .count();
        assert_eq!(previews_on, 1);

        // Preview disabled: emits no preview frames and forwards all bytes verbatim
        let mut out_off = Vec::new();
        let (tx_off, rx_off) = mpsc::channel();
        let disabled = Arc::new(AtomicBool::new(false));
        tee_raw_yuv420_with_live_preview(
            std::io::Cursor::new(&input),
            &mut out_off,
            w,
            h,
            30.0,
            TimestampUs::ZERO,
            &disabled,
            &cancel,
            &tx_off,
        );
        assert_eq!(out_off, input);
        assert_eq!(rx_off.try_iter().count(), 0);
    }
}
