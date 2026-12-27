use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use egui::{
    Align, Color32, ColorImage, Context, CornerRadius, FontId, Key, Layout, Margin, Modifiers,
    Pos2, Rect, RichText, Sense, Stroke, StrokeKind, TextureHandle, TextureOptions, Ui, Vec2,
};
use redub_core::{
    AudioExportMode, AudioWaveform, FrameTimingMap, Project, ResolvedFrame, TimestampUs,
};
use redub_export::{
    detect_gpu_framegen_device, execute_automation_script, is_lossless_or_pcm_audio_encoder,
    materialize_preview_rgba, recommend_gpu_optical_flow_quality,
    start_animated_gif_or_webp_export_job, start_audio_only_export_job, start_batch_queue,
    start_export_job_with_preview, start_image_sequence_export_job,
    start_split_by_markers_export_job, AiPreviewCache, AiPreviewCacheKey, AiPreviewRequest,
    AiPreviewWorker, AudioChannelMode, AudioProcessingMode, AutomationScript, BatchEvent,
    BatchItemStatus, BatchJobHandle, BatchJobItem, ContainerFormat, CutDubWorkspace,
    EncodingPreset, ExportEvent, ExportJobHandle, ExportSettings, FrameInterpolationMethod,
    FrameRateConversionMode, FrameRateSettings, GpuOpticalFlowQuality, KeyframeCutPolicy,
    SourceFpsMode, VideoPixelFormat, VideoProcessingMode, VideoRateControlMode,
};
use redub_filters::{
    compute_rgba_scopes, AspectRatioMode, ConvolutionPreset, DeinterlaceEngine, DeinterlaceMode,
    DenoiseMode, FieldParity, FilterKind, FilterPipeline, FrameHistogram, OverlayPosition,
    ResizeSpecMode, RotationAngle, ScalingAlgorithm, SharpenMode,
};
use redub_media::{
    detect_audio_silence, detect_scenes_and_black_frames, export_frame_snapshot,
    extract_audio_waveform, generate_synthetic_video, measure_audio_loudness,
    measure_video_quality, probe_local_keyframes, probe_media_file, probe_packet_timing_map,
    AudioLoudnessReport, DetectedSceneMarker, FfmpegProcessDecoder, MediaCapabilities,
    QualityComparisonReport, SceneMarkerKind,
};
use redub_platform::{
    read_installed_manifest, start_tool_download, start_tool_update_check, AiPreviewMode,
    AppPaths, AppSettings, FfmpegBinaries, ManagedTool, ToolDownloadEvent, ToolDownloadHandle,
    ToolUpdateCheckHandle, ToolUpdateInfo,
};
use redub_preview::{AudioPreviewPlayer, NavigationHint, PlaybackClock, PreviewEngine};
use tracing::{error, info};

type DecodedPreviewFrame = (usize, u64, u32, u32, Arc<Vec<u8>>);

#[derive(Default)]
struct PreviewLatency {
    total_ms: f64,
    wait_ms: f64,
    filters_ms: f64,
    histogram_ms: f64,
    texture_ms: f64,
    cached: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VideoScopeMode {
    Histogram,
    LumaWaveform,
    Vectorscope,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreviewLayoutMode {
    DualSideBySide,
    SourceOnly,
    OutputOnly,
    SplitWipe,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PreviewZoom {
    FitToPanel,
    Scale(f32),
}

impl PreviewZoom {
    pub fn label(self) -> &'static str {
        match self {
            Self::FitToPanel => "Fit",
            Self::Scale(s) if (s - 0.5).abs() < 0.01 => "50%",
            Self::Scale(s) if (s - 1.0).abs() < 0.01 => "100%",
            Self::Scale(s) if (s - 2.0).abs() < 0.01 => "200%",
            Self::Scale(_) => "Custom",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RightSidebarTab {
    Streams,
    Filters,
    Export,
    Batch,
    Edl,
}

#[derive(Debug, Clone)]
pub(crate) enum MenuCommand {
    // File
    OpenVideo,
    AppendVideo,
    GenerateSample,
    OpenRecentFile(PathBuf),
    LoadProject,
    OpenRecentProject(PathBuf),
    SaveProject,
    SaveProjectAs,
    Export,
    Quit,
    // Edit
    Undo,
    Redo,
    MarkIn,
    MarkOut,
    ClearSelection,
    SplitAtPlayhead,
    DeleteSelection,
    TrimToSelection,
    ResetTimeline,
    // View
    SetLayout(PreviewLayoutMode),
    SetZoom(PreviewZoom),
    ToggleInspector,
    // Video
    SetProcessingMode(VideoProcessingMode),
    ShowFilters,
    ShowFrameRateDialog,
    SaveSnapshot,
    ShowExportSettings,
    // Audio
    AudioAllCopy,
    AudioAllAac192,
    AudioAllDisable,
    ShowAudioTracks,
    // Tools
    GotoFrame,
    ShowBatch,
    ShowSceneDetector,
    SaveAutomationScript,
    RunAutomationScript,
    ShowSettings,
    ShowFfmpegInfo,
    ScanPacketIndex,
    // Help
    ShowShortcuts,
    ShowAbout,
}

#[derive(Debug, Clone)]
struct ActiveExportStatus {
    fraction: f32,
    encoded_time: TimestampUs,
    total_duration: TimestampUs,
    fps: f32,
    speed: String,
    size_bytes: u64,
}

pub struct CutDubApp {
    paths: AppPaths,
    settings: AppSettings,
    binaries: Option<FfmpegBinaries>,
    toolchain_error: Option<String>,
    capabilities: MediaCapabilities,

    project: Project,
    filters: FilterPipeline,
    export_settings: ExportSettings,
    presets: Vec<EncodingPreset>,
    new_preset_name: String,
    selected_preset: Option<(String, ExportSettings)>,

    preview_engine: Option<PreviewEngine>,
    playback: PlaybackClock,
    audio_player: AudioPreviewPlayer,

    source_texture: Option<TextureHandle>,
    output_texture: Option<TextureHandle>,
    displayed_frame_key: Option<(usize, u64, u64)>, // (source_id, source_frame, filter_hash)
    pending_preview: Option<((usize, u64), Instant)>,
    pending_preview_cache_hit: Option<bool>,
    preview_latency: Option<PreviewLatency>,
    current_histogram: Option<FrameHistogram>,
    show_histogram: bool,
    scope_mode: VideoScopeMode,

    // Workspace save/restore, quality analyzer & loudness meter
    current_project_path: Option<PathBuf>,
    last_exported_path: Option<PathBuf>,
    quality_compare_path: Option<PathBuf>,
    quality_report: Option<QualityComparisonReport>,
    quality_rx: Option<Receiver<Result<QualityComparisonReport, String>>>,
    is_measuring_quality: bool,
    loudness_report: Option<AudioLoudnessReport>,
    loudness_rx: Option<Receiver<Result<AudioLoudnessReport, String>>>,
    is_measuring_loudness: bool,

    preview_layout: PreviewLayoutMode,
    split_wipe_pos: f32,
    preview_zoom: PreviewZoom,
    show_right_sidebar: bool,
    active_sidebar_tab: RightSidebarTab,

    // Modals / dialogs
    show_goto_dialog: bool,
    goto_frame_input: String,
    goto_time_input: String,
    show_framerate_dialog: bool,
    framerate_draft: FrameRateSettings,
    framerate_assume_input: String,
    framerate_speed_input: String,
    framerate_convert_input: String,
    gpu_framegen_device: Option<String>,
    gpu_auto_recommendation: Option<(GpuOpticalFlowQuality, f64)>,
    show_shortcuts_dialog: bool,
    show_settings_dialog: bool,
    show_ffmpeg_dialog: bool,
    show_about_dialog: bool,

    // Background packet timing scanner channel: (source_id, FrameTimingMap)
    timing_scan_rx: Option<Receiver<(usize, FrameTimingMap)>>,
    is_scanning_timing: bool,
    has_full_timing_index: bool,
    local_kf_rx: Option<Receiver<(usize, TimestampUs, TimestampUs, Vec<TimestampUs>)>>,
    probed_kf_window: Option<(usize, TimestampUs, TimestampUs)>,

    // Background audio waveform extractor channel: (source_id, AudioWaveform)
    waveform_rx: Option<Receiver<(usize, AudioWaveform)>>,
    show_waveform: bool,
    show_bitrate_graph: bool,

    // Active export job
    export_job: Option<ExportJobHandle>,
    export_progress: Option<ActiveExportStatus>,
    export_preview_texture: Option<TextureHandle>,
    export_preview_time: Option<TimestampUs>,
    gif_fps: u32,
    gif_max_width: u32,
    gif_loop: bool,

    // Batch processing queue
    batch_items: Vec<BatchJobItem>,
    batch_output_dir: Option<PathBuf>,
    batch_job: Option<BatchJobHandle>,

    // Managed external tool downloads & auto-updates (FFmpeg / RIFE AI / Real-ESRGAN / Waifu2x)
    tool_download: Option<ToolDownloadHandle>,
    tool_download_status: Option<(ManagedTool, String, u64, Option<u64>)>,
    tool_update_check: Option<ToolUpdateCheckHandle>,
    tool_updates: Vec<ToolUpdateInfo>,
    pending_auto_updates: Vec<ManagedTool>,
    last_update_check_error: Option<String>,
    ai_preview_worker: Option<AiPreviewWorker>,
    ai_preview_cache: AiPreviewCache,
    last_decoded_frame: Option<DecodedPreviewFrame>,
    ai_preview_generation: u64,
    ai_preview_in_flight: Option<(u64, String)>,
    ai_preview_debounce: Option<(u64, Instant)>,
    ai_preview_applied_key: Option<(usize, u64, u64, AiPreviewMode)>,
    ai_preview_badge: Option<String>,

    // Scene change, black-frame & audio silence detector
    scene_markers: Vec<DetectedSceneMarker>,
    scene_scan_rx: Option<Receiver<Vec<DetectedSceneMarker>>>,
    is_scanning_scenes: bool,
    scene_threshold: f32,
    min_black_duration: f32,
    silence_noise_db: f32,
    min_silence_duration: f32,

    // Timeline zoom (1.0..64.0) & horizontal pan center fraction (0.0..1.0)
    timeline_zoom: f32,
    timeline_pan_center: f32,

    status_banner: Option<(String, bool)>, // (message, is_error)

    #[cfg(target_os = "macos")]
    native_menu: Option<crate::native_menu::NativeMenu>,
}

impl CutDubApp {
    pub fn new(cc: &eframe::CreationContext<'_>, initial_file: Option<PathBuf>) -> Self {
        configure_dark_theme(&cc.egui_ctx);

        let paths = AppPaths::resolve();
        let _ = paths.ensure_dirs();
        let settings = AppSettings::load(&paths);
        let presets = EncodingPreset::load_all(&paths.presets_file);

        let discovery = FfmpegBinaries::discover_all(
            settings.custom_ffmpeg_path.as_deref(),
            settings.custom_ffprobe_path.as_deref(),
            settings.custom_rife_path.as_deref(),
            settings.custom_realesrgan_path.as_deref(),
            settings.custom_waifu2x_path.as_deref(),
        );
        let toolchain_error = discovery.as_ref().err().map(ToString::to_string);
        let show_ffmpeg_dialog = toolchain_error.is_some();
        let binaries = discovery.ok();
        let gpu_framegen_device = detect_gpu_framegen_device();

        let capabilities = binaries
            .as_ref()
            .map(MediaCapabilities::detect)
            .unwrap_or_default();

        let preview_engine = binaries.as_ref().map(|bins| {
            let decoder =
                FfmpegProcessDecoder::new(bins.clone(), settings.prefer_hardware_decode);
            PreviewEngine::new(decoder, settings.frame_cache_capacity)
        });

        let mut export_settings = ExportSettings::default();
        export_settings.use_hwaccel_decode =
            !capabilities.hwaccels.is_empty() && settings.prefer_hardware_decode;
        if let Some(saved_enc) = settings
            .last_video_encoder
            .as_deref()
            .filter(|enc| capabilities.has_encoder(enc))
        {
            export_settings.apply_recommended_defaults_for_encoder(saved_enc);
        } else if let Some(first_enc) = capabilities.preferred_video_encoders().first() {
            export_settings.video_encoder = first_enc.name.clone();
        }

        let mut app = Self {
            paths,
            settings,
            binaries,
            toolchain_error,
            capabilities,
            project: Project::new(),
            filters: FilterPipeline::new(),
            export_settings,
            presets,
            new_preset_name: String::new(),
            selected_preset: None,
            preview_engine,
            playback: PlaybackClock::default(),
            audio_player: AudioPreviewPlayer::new(),
            source_texture: None,
            output_texture: None,
            displayed_frame_key: None,
            pending_preview: None,
            pending_preview_cache_hit: None,
            preview_latency: None,
            current_histogram: None,
            show_histogram: true,
            scope_mode: VideoScopeMode::Histogram,
            current_project_path: None,
            last_exported_path: None,
            quality_compare_path: None,
            quality_report: None,
            quality_rx: None,
            is_measuring_quality: false,
            loudness_report: None,
            loudness_rx: None,
            is_measuring_loudness: false,
            preview_layout: PreviewLayoutMode::DualSideBySide,
            split_wipe_pos: 0.5,
            preview_zoom: PreviewZoom::FitToPanel,
            show_right_sidebar: true,
            active_sidebar_tab: RightSidebarTab::Streams,
            show_goto_dialog: false,
            goto_frame_input: String::new(),
            goto_time_input: String::new(),
            show_framerate_dialog: false,
            framerate_draft: FrameRateSettings::default(),
            framerate_assume_input: "24.000".to_string(),
            framerate_speed_input: "1.00".to_string(),
            framerate_convert_input: "60.000".to_string(),
            gpu_framegen_device,
            gpu_auto_recommendation: None,
            show_shortcuts_dialog: false,
            show_settings_dialog: false,
            show_ffmpeg_dialog,
            show_about_dialog: false,
            timing_scan_rx: None,
            is_scanning_timing: false,
            has_full_timing_index: false,
            local_kf_rx: None,
            probed_kf_window: None,
            waveform_rx: None,
            show_waveform: true,
            show_bitrate_graph: true,
            export_job: None,
            export_progress: None,
            export_preview_texture: None,
            export_preview_time: None,
            gif_fps: 15,
            gif_max_width: 640,
            gif_loop: true,
            batch_items: Vec::new(),
            batch_output_dir: None,
            batch_job: None,
            tool_download: None,
            tool_download_status: None,
            tool_update_check: None,
            tool_updates: Vec::new(),
            pending_auto_updates: Vec::new(),
            last_update_check_error: None,
            ai_preview_worker: None,
            ai_preview_cache: AiPreviewCache::new(24),
            last_decoded_frame: None,
            ai_preview_generation: 0,
            ai_preview_in_flight: None,
            ai_preview_debounce: None,
            ai_preview_applied_key: None,
            ai_preview_badge: None,
            scene_markers: Vec::new(),
            scene_scan_rx: None,
            is_scanning_scenes: false,
            scene_threshold: 12.0,
            min_black_duration: 0.20,
            silence_noise_db: -35.0,
            min_silence_duration: 0.50,
            timeline_zoom: 1.0,
            timeline_pan_center: 0.5,
            status_banner: None,
            #[cfg(target_os = "macos")]
            native_menu: crate::native_menu::NativeMenu::new(&cc.egui_ctx),
        };

        if let Some(path) = initial_file {
            app.open_media_file(path);
        }

        // Daily throttled startup check for CutDub-managed tools (never touches system installs)
        if app.settings.auto_check_tool_updates {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let has_incomplete = ManagedTool::ALL
                .into_iter()
                .any(|t| t.is_incomplete_install(&app.paths));
            if has_incomplete
                || now.saturating_sub(app.settings.last_tool_update_check_unix) >= 86_400
            {
                let managed: Vec<ManagedTool> = ManagedTool::ALL
                    .into_iter()
                    .filter(|t| t.primary_binary_present(&app.paths))
                    .collect();
                if !managed.is_empty() {
                    app.tool_update_check = Some(start_tool_update_check(app.paths.clone(), managed));
                }
            }
        }

        app
    }

    fn set_status(&mut self, msg: impl Into<String>, is_error: bool) {
        let s = msg.into();
        if is_error {
            error!("{s}");
        } else {
            info!("{s}");
        }
        self.status_banner = Some((s, is_error));
    }

    fn open_media_file(&mut self, path: PathBuf) {
        let Some(bins) = self.binaries.clone() else {
            self.show_ffmpeg_dialog = true;
            self.set_status(self.toolchain_error.clone().unwrap_or_else(||
                "FFmpeg and ffprobe are required to open videos.".into()), true);
            return;
        };

        self.playback.pause();
        self.audio_player.stop();
        match probe_media_file(&bins, &path, false) {
            Ok(clip) => {
                let nominal_fps = clip.timing.nominal_fps;
                let time_base = clip.timing.time_base;
                let source_id = 0;

                let file_size = clip.file_size_bytes;
                self.project = Project::from_primary_source(clip);
                if let Some(engine) = &mut self.preview_engine {
                    engine.reset();
                }
                self.source_texture = None;
                self.output_texture = None;
                self.displayed_frame_key = None;
                self.pending_preview = None;
                self.preview_latency = None;
                self.pending_preview_cache_hit = None;
                self.ai_preview_cache.clear();
                self.last_decoded_frame = None;
                self.ai_preview_in_flight = None;
                self.ai_preview_debounce = None;
                self.ai_preview_applied_key = None;
                self.ai_preview_badge = None;
                self.has_full_timing_index = false;
                self.probed_kf_window = None;
                self.local_kf_rx = None;
                self.scene_markers.clear();
                self.scene_scan_rx = None;
                self.is_scanning_scenes = false;
                self.settings.add_recent_file(path.clone());
                let _ = self.settings.save(&self.paths);

                self.set_status(
                    format!("Loaded '{}'", path.display()),
                    false,
                );

                // Avoid saturating external hard drive I/O on large files (> 150 MB);
                // only auto-run full-file packet & audio waveform scans on smaller clips.
                if file_size <= 150 * 1024 * 1024 {
                    let (tx, rx) = mpsc::channel();
                    self.timing_scan_rx = Some(rx);
                    self.is_scanning_timing = true;
                    let bins_for_timing = bins.clone();
                    let path_for_timing = path.clone();
                    thread::Builder::new()
                        .name("cutdub-packet-indexer".into())
                        .spawn(move || {
                            if let Ok(map) = probe_packet_timing_map(
                                &bins_for_timing,
                                &path_for_timing,
                                nominal_fps,
                                time_base,
                            ) {
                                let _ = tx.send((source_id, map));
                            }
                        })
                        .ok();

                    if let Some(first_audio) = self
                        .project
                        .primary_source()
                        .and_then(|s| s.audio_streams.first())
                    {
                        let stream_idx = first_audio.stream_index;
                        let (w_tx, w_rx) = mpsc::channel();
                        self.waveform_rx = Some(w_rx);
                        thread::Builder::new()
                            .name("cutdub-waveform-extractor".into())
                            .spawn(move || {
                                if let Ok(wf) =
                                    extract_audio_waveform(&bins, &path, stream_idx, 512)
                                {
                                    let _ = w_tx.send((source_id, wf));
                                }
                            })
                            .ok();
                    }
                }
            }
            Err(e) => {
                self.set_status(format!("Failed to open '{}': {e}", path.display()), true);
            }
        }
    }

    fn append_media_file(&mut self, path: PathBuf) {
        let Some(bins) = self.binaries.clone() else {
            return;
        };
        match probe_media_file(&bins, &path, true) {
            Ok(clip) => match self.project.append_source(clip) {
                Ok(()) => {
                    self.set_status(
                        format!("Appended '{}' to timeline", path.display()),
                        false,
                    );
                }
                Err(e) => {
                    self.set_status(format!("Cannot append file: {e}"), true);
                }
            },
            Err(e) => {
                self.set_status(format!("Failed to probe '{}': {e}", path.display()), true);
            }
        }
    }

    fn generate_and_load_sample_video(&mut self) {
        let Some(bins) = self.binaries.clone() else {
            self.set_status("FFmpeg binary not found.", true);
            return;
        };
        let sample_path = self.paths.cache_dir.join("cutdub_demo_clip.mp4");
        let _ = self.paths.ensure_dirs();
        match generate_synthetic_video(&bins, &sample_path, 960, 540, 30, 5.0, 15) {
            Ok(()) => {
                self.open_media_file(sample_path);
            }
            Err(e) => {
                self.set_status(format!("Failed to generate sample video: {e}"), true);
            }
        }
    }

    fn trigger_snapshot_dialog(&mut self) {
        let Some(resolved) = self.project.resolve_frame(self.project.current_frame) else {
            self.set_status("Load a video file before taking a frame snapshot.", true);
            return;
        };
        let Some(clip) = self.project.source_by_id(resolved.source_id).cloned() else {
            return;
        };
        let Some(bins) = self.binaries.clone() else {
            return;
        };

        let stem = clip
            .path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("frame");
        let default_name = format!("{stem}_frame_{:06}.png", resolved.virtual_frame);

        let Some(out_path) = rfd::FileDialog::new()
            .set_file_name(&default_name)
            .add_filter("PNG Image", &["png"])
            .add_filter("JPEG Image", &["jpg", "jpeg"])
            .save_file()
        else {
            return;
        };

        let (vf, _, _) = self.filters.to_ffmpeg_filtergraph_for_range(
            clip.width,
            clip.height,
            Some((resolved.virtual_frame, resolved.virtual_frame + 1)),
        );
        match export_frame_snapshot(&bins, &clip, resolved.source_frame, vf.as_deref(), &out_path) {
            Ok(()) => {
                self.set_status(
                    format!("Saved frame #{} snapshot to '{}'", resolved.virtual_frame, out_path.display()),
                    false,
                );
            }
            Err(e) => {
                self.set_status(format!("Snapshot failed: {e}"), true);
            }
        }
    }

    fn trigger_export_dialog(&mut self) {
        if !self.export_settings.encoders_available(&self.capabilities) {
            self.set_status("The selected encoder is unavailable. Choose an installed encoder or an available preset.", true);
            return;
        }
        if !self.project.is_loaded() {
            self.set_status("Load a video file before exporting.", true);
            return;
        }
        let Some(bins) = self.binaries.clone() else {
            self.set_status("FFmpeg binary not available.", true);
            return;
        };

        let ext = self.export_settings.container.extension();
        let default_name = self
            .project
            .primary_source()
            .and_then(|s| s.path.file_stem())
            .and_then(|s| s.to_str())
            .map(|stem| format!("{stem}_cutdub.{ext}"))
            .unwrap_or_else(|| format!("output.{ext}"));

        let Some(output_path) = rfd::FileDialog::new()
            .set_file_name(&default_name)
            .add_filter(self.export_settings.container.label(), &[ext])
            .save_file()
        else {
            return;
        };

        // Pause preview playback and close any background streaming decoder so 100% of CPU & disk I/O go to export
        self.playback.pause();
        self.audio_player.stop();
        if let Some(engine) = &mut self.preview_engine {
            engine.sync_playhead(self.project.current_frame, false);
        }

        match start_export_job_with_preview(
            bins,
            self.project.clone(),
            self.filters.clone(),
            self.export_settings.clone(),
            output_path,
            self.settings.show_export_live_preview,
        ) {
            Ok(handle) => {
                self.export_preview_texture = None;
                self.export_preview_time = None;
                let expected_duration = if self.export_settings.export_selection_only {
                    if let Some((sel_start, sel_end)) = self.project.selection_range() {
                        let start_pts = self
                            .project
                            .resolve_frame(sel_start)
                            .map(|r| r.virtual_pts)
                            .unwrap_or(TimestampUs::ZERO);
                        let end_resolved = self.project.resolve_frame(sel_end.saturating_sub(1));
                        let end_pts = end_resolved
                            .map(|r| TimestampUs(r.virtual_pts.0 + r.duration_us))
                            .unwrap_or_else(|| self.project.total_duration());
                        TimestampUs((end_pts.0 - start_pts.0).max(1))
                    } else {
                        self.project.total_duration()
                    }
                } else {
                    self.project.total_duration()
                };
                self.export_progress = Some(ActiveExportStatus {
                    fraction: 0.0,
                    encoded_time: TimestampUs::ZERO,
                    total_duration: expected_duration,
                    fps: 0.0,
                    speed: "starting...".into(),
                    size_bytes: 0,
                });
                self.export_job = Some(handle);
                self.set_status("Export started in background...", false);
            }
            Err(e) => {
                self.set_status(format!("Failed to start export: {e}"), true);
            }
        }
    }

    fn reload_toolchain(&mut self) {
        let discovery = FfmpegBinaries::discover_all(
            self.settings.custom_ffmpeg_path.as_deref(),
            self.settings.custom_ffprobe_path.as_deref(),
            self.settings.custom_rife_path.as_deref(),
            self.settings.custom_realesrgan_path.as_deref(),
            self.settings.custom_waifu2x_path.as_deref(),
        );
        self.toolchain_error = discovery.as_ref().err().map(ToString::to_string);
        if let Ok(bins) = discovery {
            let caps = MediaCapabilities::detect(&bins);
            let was_missing_engine = self.preview_engine.is_none();
            let binaries_changed = self.binaries.as_ref() != Some(&bins);
            if was_missing_engine || binaries_changed {
                let decoder = FfmpegProcessDecoder::new(
                    bins.clone(),
                    self.settings.prefer_hardware_decode,
                );
                self.preview_engine = Some(PreviewEngine::new(
                    decoder,
                    self.settings.frame_cache_capacity,
                ));
                self.displayed_frame_key = None;
                self.pending_preview = None;
                if was_missing_engine {
                    self.export_settings.use_hwaccel_decode =
                        !caps.hwaccels.is_empty() && self.settings.prefer_hardware_decode;
                    if let Some(saved_enc) = self
                        .settings
                        .last_video_encoder
                        .as_deref()
                        .filter(|enc| caps.has_encoder(enc))
                    {
                        self.export_settings
                            .apply_recommended_defaults_for_encoder(saved_enc);
                    } else if let Some(first_enc) = caps.preferred_video_encoders().first() {
                        self.export_settings.video_encoder = first_enc.name.clone();
                    }
                }
            }
            self.capabilities = caps;
            self.binaries = Some(bins);
        }
    }

    fn open_settings_dialog(&mut self, ctx: &Context) {
        self.show_settings_dialog = true;
        focus_dialog_viewport(ctx, "cutdub_dialog_settings");
        if self.tool_updates.is_empty()
            && self.tool_update_check.is_none()
            && self.settings.auto_check_tool_updates
        {
            self.trigger_tool_update_check(true);
        }
    }

    fn trigger_tool_update_check(&mut self, manual: bool) {
        if self.tool_update_check.is_some() {
            return;
        }
        let tools = if manual {
            ManagedTool::ALL.to_vec()
        } else {
            ManagedTool::ALL
                .into_iter()
                .filter(|t| t.primary_binary_present(&self.paths))
                .collect()
        };
        if tools.is_empty() {
            return;
        }
        self.last_update_check_error = None;
        self.tool_update_check = Some(start_tool_update_check(self.paths.clone(), tools));
    }

    fn start_managed_tool_download(&mut self, tool: ManagedTool) {
        if self.tool_download.is_some() {
            return;
        }
        let handle = start_tool_download(self.paths.clone(), tool);
        self.tool_download_status = Some((
            tool,
            format!("Preparing {} download…", tool.display_name()),
            0,
            None,
        ));
        self.tool_download = Some(handle);
    }

    fn poll_background_tasks(&mut self, ctx: &Context) {
        // 0. Poll managed tool downloader (FFmpeg / RIFE AI)
        let mut finish_download: Option<Result<(ManagedTool, PathBuf), Option<String>>> = None;
        if let Some(handle) = &self.tool_download {
            let mut got_progress = false;
            while let Ok(ev) = handle.receiver.try_recv() {
                match ev {
                    ToolDownloadEvent::Progress {
                        stage,
                        downloaded_bytes,
                        total_bytes,
                    } => {
                        self.tool_download_status =
                            Some((handle.tool, stage, downloaded_bytes, total_bytes));
                        got_progress = true;
                    }
                    ToolDownloadEvent::Completed { tool, install_dir } => {
                        finish_download = Some(Ok((tool, install_dir)));
                        break;
                    }
                    ToolDownloadEvent::Failed(err) => {
                        finish_download = Some(Err(Some(err)));
                        break;
                    }
                    ToolDownloadEvent::Cancelled => {
                        finish_download = Some(Err(None));
                        break;
                    }
                }
            }
            if got_progress || finish_download.is_some() {
                ctx.request_repaint();
            }
        }
        if let Some(outcome) = finish_download {
            self.tool_download = None;
            self.tool_download_status = None;
            match outcome {
                Ok((tool, install_dir)) => {
                    self.reload_toolchain();
                    if tool.is_onnx_model()
                        || matches!(tool, ManagedTool::RealEsrgan | ManagedTool::Waifu2x)
                    {
                        self.ai_preview_worker = None;
                        self.ai_preview_cache.clear();
                        self.ai_preview_applied_key = None;
                        self.ai_preview_in_flight = None;
                        self.ai_preview_debounce = None;
                        self.ai_preview_generation = self.ai_preview_generation.wrapping_add(1);
                    }
                    if let Some(info) = self.tool_updates.iter_mut().find(|i| i.tool == tool) {
                        info.installed_version =
                            read_installed_manifest(&self.paths, tool).map(|m| m.display_version);
                        info.update_available = false;
                    }
                    if tool == ManagedTool::Rife
                        && self.show_framerate_dialog
                        && self
                            .binaries
                            .as_ref()
                            .is_some_and(|b| b.rife_path.is_some())
                    {
                        self.framerate_draft.interpolation = FrameInterpolationMethod::AiRifeGpu;
                    }
                    self.set_status(
                        format!(
                            "Installed {} to {}",
                            tool.display_name(),
                            install_dir.display()
                        ),
                        false,
                    );
                }
                Err(Some(err)) => {
                    self.set_status(format!("Download failed: {err}"), true);
                }
                Err(None) => {
                    self.set_status("Download cancelled.", false);
                }
            }
        }

        // 0b. Poll managed tool update checker
        let mut check_finished: Option<Result<Vec<ToolUpdateInfo>, String>> = None;
        if let Some(checker) = &self.tool_update_check {
            if let Ok(res) = checker.receiver.try_recv() {
                check_finished = Some(res);
            }
        }
        if let Some(res) = check_finished {
            ctx.request_repaint();
            self.tool_update_check = None;
            match res {
                Ok(infos) => {
                    let now = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    self.settings.last_tool_update_check_unix = now;
                    let _ = self.settings.save(&self.paths);
                    let updatable: Vec<ManagedTool> = infos
                        .iter()
                        .filter(|i| i.update_available)
                        .map(|i| i.tool)
                        .collect();
                    self.tool_updates = infos;
                    if !updatable.is_empty() {
                        if self.settings.auto_update_managed_tools {
                            for t in updatable {
                                if !self.pending_auto_updates.contains(&t) {
                                    self.pending_auto_updates.push(t);
                                }
                            }
                        } else {
                            let names: Vec<&str> =
                                updatable.iter().map(|t| t.display_name()).collect();
                            self.set_status(
                                format!(
                                    "Update available for {} — open Settings (Cmd/Ctrl+,) to update.",
                                    names.join(", ")
                                ),
                                false,
                            );
                        }
                    }
                }
                Err(e) => {
                    self.last_update_check_error = Some(e);
                }
            }
        }

        // Start next queued auto-update when idle (never interrupt active export or batch jobs)
        if !self.pending_auto_updates.is_empty()
            && self.tool_download.is_none()
            && self.export_job.is_none()
            && self.batch_job.is_none()
        {
            let next_tool = self.pending_auto_updates.remove(0);
            self.start_managed_tool_download(next_tool);
        }
        if self.tool_download.is_some() {
            ctx.request_repaint_after(Duration::from_millis(50));
        }
        if self.tool_update_check.is_some() {
            ctx.request_repaint_after(Duration::from_millis(100));
        }

        // 0c. Poll warm background AI preview worker (all 6 AI video filters)
        let mut received_ai_responses = Vec::new();
        if let Some(worker) = &self.ai_preview_worker {
            while let Some(resp) = worker.try_recv() {
                received_ai_responses.push(resp);
            }
        }
        for resp in received_ai_responses {
            let is_current = resp.generation == self.ai_preview_generation;
            match resp.result {
                Ok(entry) => {
                    let is_proxy = entry.is_proxy;
                    let label = entry.label.clone();
                    let out_w = entry.width;
                    let out_h = entry.height;
                    let full_sig = entry.full_filter_sig;
                    let proxy_mode = if is_proxy {
                        AiPreviewMode::AutoFast
                    } else {
                        AiPreviewMode::AutoFull
                    };
                    self.ai_preview_cache.insert(resp.cache_key, entry);
                    if is_current {
                        self.ai_preview_in_flight = None;
                        if let Some(cached) = self.ai_preview_cache.get(
                            &resp.cache_key,
                            if resp.strength_override.is_some() {
                                None
                            } else {
                                Some(full_sig)
                            },
                        ) {
                            let (mw, mh, rgba) = materialize_preview_rgba(
                                cached,
                                resp.strength_override,
                                resp.virtual_frame,
                            );
                            if self.show_histogram {
                                self.current_histogram = Some(compute_rgba_scopes(&rgba, mw, mh));
                            }
                            let img = ColorImage::from_rgba_unmultiplied(
                                [mw as usize, mh as usize],
                                &rgba,
                            );
                            self.output_texture = Some(ctx.load_texture(
                                "cutdub_output_ai_filter_preview",
                                img,
                                TextureOptions::LINEAR,
                            ));
                            self.ai_preview_applied_key = Some((
                                resp.cache_key.source_id,
                                resp.cache_key.source_frame,
                                full_sig,
                                proxy_mode,
                            ));
                            self.ai_preview_badge = Some(if is_proxy {
                                format!("AI · Proxy {}px", mw.max(mh))
                            } else {
                                "AI · Full Res".to_string()
                            });
                            self.set_status(
                                format!("{label} preview ready ({out_w}×{out_h})"),
                                false,
                            );
                        }
                        ctx.request_repaint();
                    }
                }
                Err(e) => {
                    if is_current {
                        self.ai_preview_in_flight = None;
                        self.ai_preview_badge = Some("AI Preview Error".to_string());
                        self.set_status(format!("AI preview failed: {e}"), true);
                        ctx.request_repaint();
                    }
                }
            }
        }
        if self.ai_preview_in_flight.is_some() {
            ctx.request_repaint_after(Duration::from_millis(50));
        }

        // 1. Poll background packet timing scanner
        if let Some(rx) = &self.timing_scan_rx {
            if let Ok((source_id, map)) = rx.try_recv() {
                let kf_count = map.keyframe_count();
                let total = map.total_frames();
                let is_vfr = map.is_vfr;
                self.project.update_source_timing(source_id, map);
                self.is_scanning_timing = false;
                self.has_full_timing_index = true;
                self.timing_scan_rx = None;
                self.set_status(
                    format!(
                        "Indexed {total} frames ({kf_count} keyframes, {})",
                        if is_vfr { "VFR" } else { "CFR" }
                    ),
                    false,
                );
                ctx.request_repaint();
            }
        }

        // 1a. Fast local-window keyframe indexing on large files (>150 MB)
        if let Some(rx) = &self.local_kf_rx {
            if let Ok((src_id, w_start, w_end, keyframes)) = rx.try_recv() {
                self.project
                    .update_source_local_keyframes(src_id, w_start, w_end, &keyframes);
                self.probed_kf_window = Some((src_id, w_start, w_end));
                self.local_kf_rx = None;
                ctx.request_repaint();
            }
        } else if !self.has_full_timing_index
            && !self.is_scanning_timing
            && !self.playback.is_playing
        {
            if let (Some(bins), Some(resolved)) = (
                self.binaries.clone(),
                self.project.resolve_frame(self.project.current_frame),
            ) {
                let covered = match self.probed_kf_window {
                    Some((id, ws, we)) => {
                        id == resolved.source_id
                            && resolved.source_pts.0 >= ws.0 + 10_000_000
                            && resolved.source_pts.0 <= we.0 - 10_000_000
                    }
                    None => false,
                };
                if !covered {
                    if let Some(clip) = self.project.source_by_id(resolved.source_id).cloned() {
                        let (tx, rx) = mpsc::channel();
                        self.local_kf_rx = Some(rx);
                        let src_id = resolved.source_id;
                        let center_ts = resolved.source_pts;
                        // Optimistically record window so we don't re-trigger while in flight
                        self.probed_kf_window = Some((
                            src_id,
                            TimestampUs((center_ts.0 - 60_000_000).max(0)),
                            TimestampUs(center_ts.0 + 60_000_000),
                        ));
                        thread::Builder::new()
                            .name("cutdub-local-kf-probe".into())
                            .spawn(move || {
                                if let Ok((ws, we, kfs)) =
                                    probe_local_keyframes(&bins, &clip.path, center_ts, 60.0)
                                {
                                    let _ = tx.send((src_id, ws, we, kfs));
                                }
                            })
                            .ok();
                    }
                }
            }
        }

        // 1b. Poll background audio waveform extractor
        if let Some(rx) = &self.waveform_rx {
            if let Ok((source_id, wf)) = rx.try_recv() {
                self.project.update_source_waveform(source_id, wf);
                self.waveform_rx = None;
                ctx.request_repaint();
            }
        }

        // 1b-2. Poll background scene, black-frame & audio silence detector
        if let Some(rx) = &self.scene_scan_rx {
            if let Ok(markers) = rx.try_recv() {
                let count = markers.len();
                let is_silence_scan = markers
                    .iter()
                    .any(|m| matches!(m.kind, SceneMarkerKind::AudioSilence { .. }));
                if count > 0 {
                    if is_silence_scan {
                        self.scene_markers
                            .retain(|m| !matches!(m.kind, SceneMarkerKind::AudioSilence { .. }));
                    } else {
                        self.scene_markers
                            .retain(|m| matches!(m.kind, SceneMarkerKind::AudioSilence { .. }));
                    }
                    self.scene_markers.extend(markers);
                    self.scene_markers.sort_by_key(|m| m.timestamp.0);
                }
                self.is_scanning_scenes = false;
                self.scene_scan_rx = None;
                self.set_status(
                    format!(
                        "Detected {count} new marker(s) ({} total marker(s) on timeline).",
                        self.scene_markers.len()
                    ),
                    false,
                );
                ctx.request_repaint();
            }
        }

        // 1b-3. Poll background SSIM/PSNR quality analyzer & LUFS loudness scanner
        if let Some(rx) = &self.quality_rx {
            if let Ok(res) = rx.try_recv() {
                self.is_measuring_quality = false;
                self.quality_rx = None;
                match res {
                    Ok(rep) => {
                        self.quality_report = Some(rep);
                        self.set_status("Quality analysis (SSIM / PSNR) complete.", false);
                    }
                    Err(e) => {
                        self.set_status(format!("Quality analysis failed: {e}"), true);
                    }
                }
                ctx.request_repaint();
            }
        }
        if let Some(rx) = &self.loudness_rx {
            if let Ok(res) = rx.try_recv() {
                self.is_measuring_loudness = false;
                self.loudness_rx = None;
                match res {
                    Ok(rep) => {
                        self.loudness_report = Some(rep);
                        self.set_status("Audio loudness (LUFS / True Peak) scan complete.", false);
                    }
                    Err(e) => {
                        self.set_status(format!("Loudness scan failed: {e}"), true);
                    }
                }
                ctx.request_repaint();
            }
        }

        // 1c. Poll active batch processing queue
        let mut clear_batch = false;
        let mut batch_status_msg: Option<(String, bool)> = None;
        if let Some(b_job) = &self.batch_job {
            while let Ok(ev) = b_job.receiver.try_recv() {
                match ev {
                    BatchEvent::ItemStarted { index } => {
                        if let Some(item) = self.batch_items.get_mut(index) {
                            item.status = BatchItemStatus::Running { fraction: 0.0 };
                        }
                        ctx.request_repaint();
                    }
                    BatchEvent::ItemProgress { index, fraction } => {
                        if let Some(item) = self.batch_items.get_mut(index) {
                            item.status = BatchItemStatus::Running { fraction };
                        }
                        ctx.request_repaint();
                    }
                    BatchEvent::ItemCompleted { index, duration } => {
                        if let Some(item) = self.batch_items.get_mut(index) {
                            item.status = BatchItemStatus::Completed { duration };
                        }
                        ctx.request_repaint();
                    }
                    BatchEvent::ItemFailed { index, error } => {
                        if let Some(item) = self.batch_items.get_mut(index) {
                            item.status = BatchItemStatus::Failed(error);
                        }
                        ctx.request_repaint();
                    }
                    BatchEvent::AllFinished => {
                        batch_status_msg =
                            Some(("Batch processing queue completed.".to_string(), false));
                        clear_batch = true;
                        ctx.request_repaint();
                    }
                    BatchEvent::Cancelled => {
                        for item in &mut self.batch_items {
                            if matches!(item.status, BatchItemStatus::Running { .. }) {
                                item.status = BatchItemStatus::Cancelled;
                            }
                        }
                        batch_status_msg = Some(("Batch queue cancelled.".to_string(), false));
                        clear_batch = true;
                        ctx.request_repaint();
                    }
                }
            }
        }
        if let Some((m, err)) = batch_status_msg {
            self.set_status(m, err);
        }
        if clear_batch {
            self.batch_job = None;
        }
        if self.batch_job.is_some() {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
        let mut clear_job = false;
        let mut pending_status: Option<(String, bool)> = None;
        if let Some(job) = &self.export_job {
            while let Ok(event) = job.receiver.try_recv() {
                match event {
                    ExportEvent::Progress {
                        fraction,
                        encoded_time,
                        total_duration,
                        fps,
                        speed,
                        size_bytes,
                    } => {
                        self.export_progress = Some(ActiveExportStatus {
                            fraction,
                            encoded_time,
                            total_duration,
                            fps,
                            speed,
                            size_bytes,
                        });
                        ctx.request_repaint();
                    }
                    ExportEvent::PreviewFrame {
                        width,
                        height,
                        rgba,
                        encoded_time,
                    } => {
                        if self.settings.show_export_live_preview {
                            let img = ColorImage::from_rgba_unmultiplied(
                                [width as usize, height as usize],
                                &rgba,
                            );
                            self.export_preview_texture = Some(ctx.load_texture(
                                "cutdub_export_live_preview",
                                img,
                                TextureOptions::LINEAR,
                            ));
                            self.export_preview_time = Some(encoded_time);
                            ctx.request_repaint();
                        }
                    }
                    ExportEvent::Completed {
                        output_path,
                        duration,
                    } => {
                        if output_path.is_file() {
                            self.last_exported_path = Some(output_path.clone());
                            self.quality_compare_path = Some(output_path.clone());
                        }
                        pending_status = Some((
                            format!(
                                "Export complete: '{}' ({})",
                                output_path.display(),
                                duration
                            ),
                            false,
                        ));
                        clear_job = true;
                        ctx.request_repaint();
                    }
                    ExportEvent::Cancelled => {
                        pending_status = Some(("Export cancelled by user.".to_string(), false));
                        clear_job = true;
                        ctx.request_repaint();
                    }
                    ExportEvent::Failed(err) => {
                        pending_status = Some((format!("Export failed: {err}"), true));
                        clear_job = true;
                        ctx.request_repaint();
                    }
                }
            }
        }
        if let Some((msg, is_err)) = pending_status {
            self.set_status(msg, is_err);
        }
        if clear_job {
            self.export_job = None;
            self.export_progress = None;
            self.export_preview_texture = None;
            self.export_preview_time = None;
        }
        if self.export_job.is_some() {
            ctx.request_repaint_after(Duration::from_millis(100));
        }

        // 3. Drain incoming decoded frames first, synchronize playback clock against buffer readiness,
        // and update preview textures.
        if let Some(engine) = &mut self.preview_engine {
            engine.poll_decoded_frames();
        }

        if self.playback.is_playing {
            let ready = if let (Some(engine), Some(resolved)) = (
                &self.preview_engine,
                self.project.resolve_frame(self.project.current_frame),
            ) {
                engine.cache.contains(redub_preview::FrameKey {
                    source_id: resolved.source_id,
                    source_frame: resolved.source_frame,
                })
            } else {
                false
            };

            if ready {
                if self.playback.tick(&mut self.project) {
                    ctx.request_repaint_after(Duration::from_millis(8));
                }
            } else {
                // Hold clock anchor until first frame arrives
                if let Some(resolved) = self.project.resolve_frame(self.project.current_frame) {
                    self.playback.reanchor(resolved.virtual_pts);
                }
                ctx.request_repaint_after(Duration::from_millis(8));
            }
        }

        // Synchronize live speaker audio output with video playback
        if let (Some(bins), Some(resolved)) = (
            self.binaries.as_ref(),
            self.project.resolve_frame(self.project.current_frame),
        ) {
            if let Some(clip) = self.project.source_by_id(resolved.source_id) {
                let active_audio = self
                    .project
                    .audio_configs
                    .iter()
                    .find(|c| c.mode != AudioExportMode::Disabled);
                let stream_idx = active_audio.map(|c| c.info.stream_index);
                let delay_ms = active_audio.map(|c| c.delay_ms).unwrap_or(0);
                self.audio_player.sync_playback(
                    bins,
                    &clip.path,
                    stream_idx,
                    resolved.source_pts,
                    delay_ms,
                    self.playback.speed,
                    self.playback.is_playing,
                );
            }
        } else {
            self.audio_player.stop();
        }

        self.update_preview_textures(ctx);
    }

    fn filter_pipeline_signature(&self, virtual_frame: u64) -> u64 {
        Self::filter_signature_for_pipeline(&self.filters, virtual_frame)
    }

    fn filter_signature_for_pipeline(pipeline: &FilterPipeline, virtual_frame: u64) -> u64 {
        // Lightweight deterministic signature for filter changes + per-frame active gating
        let json = serde_json::to_string(pipeline).unwrap_or_default();
        let mut hash = 14695981039346656037u64;
        for b in json.bytes() {
            hash ^= b as u64;
            hash = hash.wrapping_mul(1099511628211);
        }
        for f in &pipeline.filters {
            let active_byte = u64::from(f.is_active_at_frame(virtual_frame));
            hash ^= active_byte;
            hash = hash.wrapping_mul(1099511628211);
        }
        hash
    }

    fn required_ai_models_installed_at(&self, virtual_frame: u64) -> bool {
        let Some(bins) = &self.binaries else {
            return false;
        };
        for f in &self.filters.filters {
            if !f.is_active_at_frame(virtual_frame) {
                continue;
            }
            if matches!(f.kind, FilterKind::Denoise { mode, .. } if mode.is_ai_denoise())
                && bins.waifu2x_path.is_none()
            {
                return false;
            }
            if matches!(f.kind, FilterKind::Resize { algorithm, .. } if algorithm.is_ai_super_res())
                && bins.realesrgan_path.is_none()
            {
                return false;
            }
            for op in f.kind.onnx_ops() {
                let ok = match op {
                    redub_filters::OnnxVideoOpKind::LamaInpaint { .. } => {
                        bins.lama_model_path.is_some()
                    }
                    redub_filters::OnnxVideoOpKind::ZeroDceLowLight { .. } => {
                        bins.zero_dce_model_path.is_some()
                    }
                    redub_filters::OnnxVideoOpKind::DdColorColorize { .. } => {
                        bins.ddcolor_model_path.is_some()
                    }
                    redub_filters::OnnxVideoOpKind::NafnetDeblur { .. } => {
                        bins.nafnet_model_path.is_some()
                    }
                };
                if !ok {
                    return false;
                }
            }
        }
        true
    }

    fn dispatch_ai_preview_request(
        &mut self,
        source_id: usize,
        source_frame: u64,
        virtual_frame: u64,
        effective_mode: AiPreviewMode,
        label: &str,
    ) {
        let Some(bins) = self.binaries.clone() else {
            return;
        };
        let Some((dsid, dsf, sw, sh, src_rgba)) = self.last_decoded_frame.clone() else {
            return;
        };
        if dsid != source_id || dsf != source_frame {
            return;
        }
        let Some(clip) = self.project.source_by_id(source_id) else {
            return;
        };
        let native_width = clip.width;
        let native_height = clip.height;
        let full_res_decode = if effective_mode == AiPreviewMode::AutoFull && sw < native_width {
            let pts_secs = clip.timing.frame_to_timestamp(source_frame).as_seconds_f64();
            Some((clip.path.clone(), clip.video_stream_index, pts_secs))
        } else {
            None
        };
        let full_sig = self.filter_pipeline_signature(virtual_frame);
        let strength_opt = self.filters.single_strength_onnx_op_at(virtual_frame);
        let base_sig = if strength_opt.is_some() {
            let norm = self.filters.clone_with_normalized_ai_strengths();
            Self::filter_signature_for_pipeline(&norm, virtual_frame)
        } else {
            full_sig
        };
        let cache_key = AiPreviewCacheKey {
            source_id,
            source_frame,
            proxy_max_dim: effective_mode.proxy_max_dim(),
            base_filter_sig: base_sig,
        };
        self.ai_preview_generation = self.ai_preview_generation.wrapping_add(1);
        let generation = self.ai_preview_generation;
        self.ai_preview_in_flight = Some((generation, label.to_string()));
        self.ai_preview_debounce = None;
        let worker = self
            .ai_preview_worker
            .get_or_insert_with(AiPreviewWorker::spawn);
        worker.submit(AiPreviewRequest {
            generation,
            cache_key,
            full_filter_sig: full_sig,
            virtual_frame,
            binaries: bins,
            filters: self.filters.clone(),
            src_width: sw,
            src_height: sh,
            native_width,
            native_height,
            full_res_decode,
            src_rgba,
            proxy_max_dim: effective_mode.proxy_max_dim(),
            strength_blend_mode: strength_opt.is_some(),
            strength_override: strength_opt,
        });
    }

    fn update_auto_ai_preview(&mut self, ctx: &Context) {
        let Some(resolved) = self.project.resolve_frame(self.project.current_frame) else {
            self.ai_preview_badge = None;
            self.ai_preview_debounce = None;
            return;
        };
        if !self.filters.has_active_ai_video_filter_at(resolved.virtual_frame) {
            self.ai_preview_badge = None;
            self.ai_preview_debounce = None;
            self.ai_preview_in_flight = None;
            self.ai_preview_applied_key = None;
            return;
        }
        if !self.required_ai_models_installed_at(resolved.virtual_frame) {
            self.ai_preview_badge = Some("AI Model Not Installed".to_string());
            self.ai_preview_debounce = None;
            self.ai_preview_in_flight = None;
            return;
        }
        let mode = self.settings.ai_preview_mode;
        if mode == AiPreviewMode::Off {
            self.ai_preview_debounce = None;
            // Preserve badge only if a manual preview is currently shown for this frame/filter
            let full_sig = self.filter_pipeline_signature(resolved.virtual_frame);
            let manual_matches = self
                .ai_preview_applied_key
                .is_some_and(|(sid, sf, sig, _)| {
                    sid == resolved.source_id && sf == resolved.source_frame && sig == full_sig
                });
            if !manual_matches && self.ai_preview_in_flight.is_none() {
                self.ai_preview_badge = None;
            }
            return;
        }
        if self.playback.is_playing || self.export_job.is_some() {
            self.ai_preview_debounce = None;
            return;
        }

        let full_sig = self.filter_pipeline_signature(resolved.virtual_frame);
        let applied_tuple = (resolved.source_id, resolved.source_frame, full_sig, mode);
        if self.ai_preview_applied_key == Some(applied_tuple) {
            return;
        }

        let strength_opt = self.filters.single_strength_onnx_op_at(resolved.virtual_frame);
        let base_sig = if strength_opt.is_some() {
            let norm = self.filters.clone_with_normalized_ai_strengths();
            Self::filter_signature_for_pipeline(&norm, resolved.virtual_frame)
        } else {
            full_sig
        };
        let cache_key = AiPreviewCacheKey {
            source_id: resolved.source_id,
            source_frame: resolved.source_frame,
            proxy_max_dim: mode.proxy_max_dim(),
            base_filter_sig: base_sig,
        };
        let req_full = if strength_opt.is_some() {
            None
        } else {
            Some(full_sig)
        };
        if let Some(entry) = self.ai_preview_cache.get(&cache_key, req_full) {
            let is_proxy = entry.is_proxy;
            let (mw, mh, rgba) =
                materialize_preview_rgba(entry, strength_opt, resolved.virtual_frame);
            if self.show_histogram {
                self.current_histogram = Some(compute_rgba_scopes(&rgba, mw, mh));
            }
            let img = ColorImage::from_rgba_unmultiplied([mw as usize, mh as usize], &rgba);
            self.output_texture = Some(ctx.load_texture(
                "cutdub_output_ai_filter_preview",
                img,
                TextureOptions::LINEAR,
            ));
            self.ai_preview_applied_key = Some(applied_tuple);
            self.ai_preview_debounce = None;
            self.ai_preview_in_flight = None;
            self.ai_preview_badge = Some(if is_proxy {
                format!("AI · Proxy {}px", mw.max(mh))
            } else {
                "AI · Full Res".to_string()
            });
            return;
        }

        // Wait until the matching source frame RGBA is decoded in memory
        let has_matching_rgba = self
            .last_decoded_frame
            .as_ref()
            .is_some_and(|(sid, sf, _, _, _)| {
                *sid == resolved.source_id && *sf == resolved.source_frame
            });
        if !has_matching_rgba {
            return;
        }

        // Debounce key combining frame + full filter signature + mode
        let debounce_key = full_sig
            .wrapping_mul(31)
            .wrapping_add(resolved.source_frame)
            .wrapping_add((resolved.source_id as u64) << 32)
            .wrapping_add(mode as u64);
        let now = Instant::now();
        match self.ai_preview_debounce {
            Some((k, deadline)) if k == debounce_key => {
                if now >= deadline {
                    self.dispatch_ai_preview_request(
                        resolved.source_id,
                        resolved.source_frame,
                        resolved.virtual_frame,
                        mode,
                        "AI Preview",
                    );
                    ctx.request_repaint_after(Duration::from_millis(50));
                } else {
                    ctx.request_repaint_after(Duration::from_millis(60));
                }
            }
            _ => {
                // New frame or filter tweak: invalidate stale in-flight result and schedule debounce
                if self.ai_preview_in_flight.is_some() {
                    self.ai_preview_generation = self.ai_preview_generation.wrapping_add(1);
                    self.ai_preview_in_flight = None;
                }
                self.ai_preview_debounce =
                    Some((debounce_key, now + Duration::from_millis(250)));
                ctx.request_repaint_after(Duration::from_millis(60));
            }
        }
    }

    fn update_preview_textures(&mut self, ctx: &Context) {
        let Some(resolved) = self.project.resolve_frame(self.project.current_frame) else {
            return;
        };
        let filter_sig = self.filter_pipeline_signature(resolved.virtual_frame);
        let target_key = (resolved.source_id, resolved.source_frame, filter_sig);

        let source_key = (resolved.source_id, resolved.source_frame);
        if self.displayed_frame_key != Some(target_key)
            && self.pending_preview.as_ref().map(|(key, _)| *key) != Some(source_key)
        {
            self.pending_preview = Some((source_key, Instant::now()));
            self.pending_preview_cache_hit = None;
        }
        let Some(engine) = &mut self.preview_engine else {
            return;
        };

        let newly_arrived = engine.poll_decoded_frames();
        if newly_arrived {
            ctx.request_repaint();
        }
        engine.sync_playhead(resolved.source_frame, self.playback.is_playing);

        if self.displayed_frame_key == Some(target_key) && !self.playback.is_playing {
            self.update_auto_ai_preview(ctx);
            return;
        }

        let Some(clip) = self.project.source_by_id(resolved.source_id) else {
            return;
        };
        let cached = engine.cache.contains(redub_preview::FrameKey {
            source_id: clip.id, source_frame: resolved.source_frame,
        });
        let cached = *self.pending_preview_cache_hit.get_or_insert(cached);
        if let Some(decoded) =
            engine.request_frame(clip, resolved.source_frame, self.playback.is_playing)
        {
            if self.displayed_frame_key != Some(target_key) {
                self.last_decoded_frame = Some((
                    resolved.source_id,
                    resolved.source_frame,
                    decoded.width,
                    decoded.height,
                    Arc::clone(&decoded.rgba),
                ));
                self.ai_preview_applied_key = None;
                let requested_at = self.pending_preview.map(|(_, at)| at).unwrap_or_else(Instant::now);
                let mut sample = PreviewLatency {
                    wait_ms: requested_at.elapsed().as_secs_f64() * 1000.0,
                    cached,
                    ..Default::default()
                };
                let texture_started = Instant::now();
                let src_image = ColorImage::from_rgba_unmultiplied(
                    [decoded.width as usize, decoded.height as usize],
                    &decoded.rgba,
                );
                self.source_texture = Some(ctx.load_texture(
                    "cutdub_source_preview",
                    src_image,
                    TextureOptions::LINEAR,
                ));

                sample.texture_ms += texture_started.elapsed().as_secs_f64() * 1000.0;
                // Compute Output preview (applying active filters when in Full Processing mode or when filters are enabled)
                if !self.filters.is_empty() {
                    let filters_started = Instant::now();
                    let (out_w, out_h, out_rgba) = self.filters.apply_to_rgba_scaled(
                        decoded.width,
                        decoded.height,
                        clip.width,
                        clip.height,
                        (*decoded.rgba).clone(),
                        Some(resolved.virtual_frame),
                    );
                    sample.filters_ms = filters_started.elapsed().as_secs_f64() * 1000.0;
                    if self.show_histogram {
                        let histogram_started = Instant::now();
                        self.current_histogram =
                            Some(compute_rgba_scopes(&out_rgba, out_w, out_h));
                        sample.histogram_ms = histogram_started.elapsed().as_secs_f64() * 1000.0;
                    }
                    let texture_started = Instant::now();
                    let out_image = ColorImage::from_rgba_unmultiplied(
                        [out_w as usize, out_h as usize],
                        &out_rgba,
                    );
                    self.output_texture = Some(ctx.load_texture(
                        "cutdub_output_preview",
                        out_image,
                        TextureOptions::LINEAR,
                    ));
                    sample.texture_ms += texture_started.elapsed().as_secs_f64() * 1000.0;
                } else {
                    if self.show_histogram {
                        let histogram_started = Instant::now();
                        self.current_histogram = Some(compute_rgba_scopes(
                            &decoded.rgba,
                            decoded.width,
                            decoded.height,
                        ));
                        sample.histogram_ms = histogram_started.elapsed().as_secs_f64() * 1000.0;
                    }
                    self.output_texture = self.source_texture.clone();
                }

                self.displayed_frame_key = Some(target_key);
                sample.total_ms = requested_at.elapsed().as_secs_f64() * 1000.0;
                if !self.playback.is_playing {
                    tracing::debug!(source_id = resolved.source_id, frame = resolved.source_frame,
                        total_ms = sample.total_ms, wait_ms = sample.wait_ms,
                        filters_ms = sample.filters_ms, histogram_ms = sample.histogram_ms,
                        texture_queue_ms = sample.texture_ms, cached = sample.cached,
                        "Navigation preview prepared (CPU timing; excludes GPU presentation)");
                    engine.prefetch_navigation(clip, resolved.source_frame);
                }
                self.pending_preview = None;
                self.pending_preview_cache_hit = None;
                self.preview_latency = Some(sample);
            }
            self.update_auto_ai_preview(ctx);
        } else {
            // Decode is in flight on worker thread; schedule repaint so we pick it up promptly
            ctx.request_repaint_after(Duration::from_millis(12));
        }
    }

    fn handle_dropped_files(&mut self, ctx: &Context) {
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect()
        });
        for path in dropped {
            if path
                .extension()
                .and_then(|s| s.to_str())
                .map(|ext| ext.eq_ignore_ascii_case("json"))
                .unwrap_or(false)
            {
                if let Ok(proj) = Project::load_from_file(&path) {
                    self.project = proj;
                    self.set_status(format!("Loaded project '{}'", path.display()), false);
                }
            } else {
                self.open_media_file(path);
            }
        }
    }

    fn native_menu_active(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            self.native_menu.is_some()
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }

    fn delete_selection_or_current_frame(&mut self) {
        if !self.project.is_loaded() {
            return;
        }
        self.playback.pause();
        let had_selection = self.project.selection_range().is_some();
        let target_frame = self.project.current_frame;
        match self.project.delete_selection_or_current_frame() {
            Ok(deleted_count) => {
                if had_selection {
                    self.set_status(
                        format!("Deleted {deleted_count} selected frame(s)"),
                        false,
                    );
                } else {
                    self.set_status(format!("Deleted frame #{target_frame}"), false);
                }
            }
            Err(e) => self.set_status(e.to_string(), true),
        }
    }

    fn open_frame_rate_dialog(&mut self) {
        self.framerate_draft = self.export_settings.frame_rate.clone();
        let src_fps = self
            .project
            .primary_source()
            .map(|s| s.timing.nominal_fps.as_f64())
            .filter(|&f| f.is_finite() && f > 0.01)
            .unwrap_or(30.0);
        self.framerate_assume_input = match self.framerate_draft.source_mode {
            SourceFpsMode::AssumeFps(f) => format!("{f:.3}"),
            _ => format!("{src_fps:.3}"),
        };
        self.framerate_speed_input = match self.framerate_draft.source_mode {
            SourceFpsMode::SpeedMultiplier(m) => format!("{m:.3}"),
            _ => "1.000".to_string(),
        };
        self.framerate_convert_input = match self.framerate_draft.conversion_mode {
            FrameRateConversionMode::ConvertToFps(f) => format!("{f:.3}"),
            _ => {
                if let Some(legacy) = self.export_settings.custom_fps.filter(|&f| f > 0.0) {
                    format!("{legacy:.3}")
                } else {
                    format!("{:.3}", (src_fps * 2.0).min(240.0))
                }
            }
        };
        if self.gpu_framegen_device.is_some() && self.gpu_auto_recommendation.is_none() {
            self.gpu_auto_recommendation = recommend_gpu_optical_flow_quality();
        }
        self.show_framerate_dialog = true;
    }

    fn handle_keyboard_shortcuts(&mut self, ctx: &Context) {
        if ctx.wants_keyboard_input() {
            return;
        }

        let native_menu = self.native_menu_active();
        let input_started = Instant::now();
        let previous_frame = self.project.current_frame;
        let previous_resolved = self
            .project
            .resolve_frame(previous_frame)
            .map(|r| (r.source_id, r.source_frame));
        let mut open_dialog = false;
        let mut trigger_export = false;
        let mut trigger_snapshot = false;
        let mut open_framerate_dialog = false;
        let mut open_settings_dialog = false;
        let mut trigger_delete = false;
        let preview_ready = self.project.resolve_frame(self.project.current_frame)
            .is_some_and(|resolved| self.displayed_frame_key
                .is_some_and(|(source_id, frame, _)|
                    source_id == resolved.source_id && frame == resolved.source_frame));
        ctx.input_mut(|i| {
            // File / Project shortcuts (owned by the native menu bar on macOS)
            if !native_menu {
                if i.consume_key(Modifiers::COMMAND, Key::O) {
                    open_dialog = true;
                }
                if i.consume_key(Modifiers::COMMAND, Key::E) {
                    trigger_export = true;
                }
                if i.consume_key(Modifiers::COMMAND | Modifiers::SHIFT, Key::S) {
                    trigger_snapshot = true;
                }
                if i.consume_key(Modifiers::COMMAND, Key::G) {
                    self.show_goto_dialog = true;
                    focus_dialog_viewport(ctx, "cutdub_dialog_goto");
                }
                if i.consume_key(Modifiers::COMMAND, Key::F) {
                    self.show_right_sidebar = true;
                    self.active_sidebar_tab = RightSidebarTab::Filters;
                }
                if i.consume_key(Modifiers::COMMAND, Key::R) {
                    open_framerate_dialog = true;
                }
                if i.consume_key(Modifiers::COMMAND, Key::Comma) {
                    open_settings_dialog = true;
                }
            }

            // Undo / Redo (Cmd+Y has no native accelerator so it remains handled here)
            if (!native_menu && i.consume_key(Modifiers::COMMAND | Modifiers::SHIFT, Key::Z))
                || i.consume_key(Modifiers::COMMAND, Key::Y)
            {
                self.project.redo();
            } else if !native_menu && i.consume_key(Modifiers::COMMAND, Key::Z) {
                self.project.undo();
            }

            if !self.project.is_loaded() {
                return;
            }

            // Playback toggle: Space, plus J / K / L shuttle keys
            let cur_pts = self
                .project
                .resolve_frame(self.project.current_frame)
                .map(|r| r.virtual_pts)
                .unwrap_or(TimestampUs::ZERO);

            if i.key_pressed(Key::Space) {
                self.playback.toggle(cur_pts);
            } else if i.key_pressed(Key::K) {
                self.playback.pause();
                self.playback.set_speed(1.0, cur_pts);
            } else if i.key_pressed(Key::L) {
                if !self.playback.is_playing {
                    self.playback.start(cur_pts);
                } else {
                    self.playback.step_speed_up(cur_pts);
                }
            } else if i.key_pressed(Key::J) {
                if self.playback.is_playing {
                    self.playback.step_speed_down(cur_pts);
                } else {
                    self.project.step_backward(5);
                }
            }

            // Only deliberate presses may supersede an image still decoding.
            // Held-key repeats are discarded until the previous target is visible.
            let repeat_ready = navigation_repeat_ready(&i.events, preview_ready);
            // Navigation: Left/Right (1 frame), Shift+Left/Right (Prev/Next Keyframe), Alt+Left/Right (10 frames)
            if i.consume_key(Modifiers::SHIFT, Key::ArrowLeft)
                || i.key_pressed(Key::PageUp)
            {
                self.playback.pause();
                if repeat_ready {
                    self.project.seek_prev_keyframe();
                    if let Some(engine) = &mut self.preview_engine {
                        engine.navigation_hint = Some(NavigationHint::Keyframes { backwards: true });
                    }
                }
            } else if i.consume_key(Modifiers::SHIFT, Key::ArrowRight)
                || i.key_pressed(Key::PageDown)
            {
                self.playback.pause();
                if repeat_ready {
                    self.project.seek_next_keyframe();
                    if let Some(engine) = &mut self.preview_engine {
                        engine.navigation_hint = Some(NavigationHint::Keyframes { backwards: false });
                    }
                }
            } else if i.consume_key(Modifiers::ALT, Key::ArrowLeft) {
                self.playback.pause();
                if repeat_ready {
                    self.project.step_backward(10);
                    if let Some(engine) = &mut self.preview_engine {
                        engine.navigation_hint = Some(NavigationHint::Frames(-10));
                    }
                }
            } else if i.consume_key(Modifiers::ALT, Key::ArrowRight) {
                self.playback.pause();
                if repeat_ready {
                    self.project.step_forward(10);
                    if let Some(engine) = &mut self.preview_engine {
                        engine.navigation_hint = Some(NavigationHint::Frames(10));
                    }
                }
            } else if i.key_pressed(Key::ArrowLeft) {
                self.playback.pause();
                if repeat_ready {
                    self.project.step_backward(1);
                    if let Some(engine) = &mut self.preview_engine {
                        engine.navigation_hint = Some(NavigationHint::Frames(-1));
                    }
                }
            } else if i.key_pressed(Key::ArrowRight) {
                self.playback.pause();
                if repeat_ready {
                    self.project.step_forward(1);
                    if let Some(engine) = &mut self.preview_engine {
                        engine.navigation_hint = Some(NavigationHint::Frames(1));
                    }
                }
            }

            if i.key_pressed(Key::Home) {
                self.playback.pause();
                self.project.seek_start();
            }
            if i.key_pressed(Key::End) {
                self.playback.pause();
                self.project.seek_end();
            }

            // Selection markers: [ or I for Mark In, ] or O for Mark Out, M for Timeline Marker / Bookmark
            if i.key_pressed(Key::OpenBracket) || i.key_pressed(Key::I) {
                self.project.set_mark_in();
            }
            if i.key_pressed(Key::CloseBracket) || i.key_pressed(Key::O) {
                self.project.set_mark_out();
            }
            if i.key_pressed(Key::M) {
                let added = self.project.toggle_marker_at_current();
                let f = self.project.current_frame;
                self.status_banner = Some((
                    if added {
                        format!("Added timeline marker at frame #{f}")
                    } else {
                        format!("Removed timeline marker at frame #{f}")
                    },
                    false,
                ));
            }
            if i.key_pressed(Key::S) && !i.modifiers.command && !i.modifiers.ctrl {
                match self.project.split_at_current_frame() {
                    Ok(()) => {
                        self.set_status(
                            format!("Split segment at frame #{}", self.project.current_frame),
                            false,
                        );
                    }
                    Err(e) => self.set_status(format!("Split: {e}"), true),
                }
            }
            if !native_menu && i.consume_key(Modifiers::COMMAND, Key::S) && self.project.is_loaded()
            {
                if let Some(p) = self.current_project_path.clone() {
                    self.save_workspace_to_path(p);
                } else {
                    self.trigger_save_project_dialog();
                }
            }

            // Delete selection, or current frame at playhead if nothing is selected (VirtualDub style)
            if i.key_pressed(Key::Delete) || i.key_pressed(Key::Backspace) {
                trigger_delete = true;
            }

            // Trim to selection: Cmd/Ctrl + T
            if !native_menu && i.consume_key(Modifiers::COMMAND, Key::T) {
                if let Err(e) = self.project.trim_to_selection() {
                    self.status_banner = Some((e.to_string(), true));
                }
            }
        });
        if trigger_delete {
            self.delete_selection_or_current_frame();
        }
        let current_resolved = self
            .project
            .resolve_frame(self.project.current_frame)
            .map(|r| (r.source_id, r.source_frame));
        if self.project.current_frame != previous_frame || current_resolved != previous_resolved {
            if let Some((source_id, source_frame)) = current_resolved {
                self.pending_preview = Some(((source_id, source_frame), input_started));
                self.pending_preview_cache_hit = None;
            }
        }
        if open_framerate_dialog {
            self.open_frame_rate_dialog();
        }
        if open_settings_dialog {
            self.open_settings_dialog(ctx);
        }
        if open_dialog {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter(
                    "Video Files",
                    &["mp4", "mkv", "mov", "avi", "webm", "m4v", "ts", "flv", "ivf"],
                )
                .pick_file()
            {
                self.open_media_file(path);
            }
        }
        if trigger_export {
            self.trigger_export_dialog();
        }
        if trigger_snapshot {
            self.trigger_snapshot_dialog();
        }
    }

    fn save_workspace_to_path(&mut self, path: PathBuf) {
        let ws = CutDubWorkspace {
            version: 2,
            project: self.project.clone(),
            filters: self.filters.clone(),
            export_settings: self.export_settings.clone(),
        };
        match ws.save_to_file(&path) {
            Ok(()) => {
                self.current_project_path = Some(path.clone());
                self.settings.add_recent_project(path.clone());
                let _ = self.settings.save(&self.paths);
                self.set_status(format!("Saved workspace '{}'", path.display()), false);
            }
            Err(e) => self.set_status(format!("Project save error: {e}"), true),
        }
    }

    fn load_workspace_from_path(&mut self, path: PathBuf) {
        match CutDubWorkspace::load_from_file(&path) {
            Ok(ws) => {
                self.playback.pause();
                self.project = ws.project;
                self.filters = ws.filters;
                self.export_settings = ws.export_settings;
                self.current_project_path = Some(path.clone());
                self.source_texture = None;
                self.output_texture = None;
                self.displayed_frame_key = None;
                self.scene_markers.clear();
                self.quality_report = None;
                self.loudness_report = None;
                if let Some(engine) = &mut self.preview_engine {
                    engine.reset();
                }
                self.settings.add_recent_project(path.clone());
                let _ = self.settings.save(&self.paths);
                self.set_status(format!("Loaded workspace '{}'", path.display()), false);
            }
            Err(e) => self.set_status(format!("Project load error: {e}"), true),
        }
    }

    fn trigger_save_project_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name("project.cutdub.json")
            .add_filter("CutDub Project", &["json"])
            .save_file()
        {
            self.save_workspace_to_path(path);
        }
    }

    fn save_automation_script_dialog(&mut self) {
        if let Some(script_path) = rfd::FileDialog::new()
            .set_file_name("workflow.cutdub-script.json")
            .add_filter("CutDub Automation Script", &["json"])
            .save_file()
        {
            let out_ext = self.export_settings.container.extension();
            let default_out = script_path.with_extension(out_ext);
            if let Some(script) = AutomationScript::from_current_session(
                "Exported Session Script",
                &self.project,
                &self.filters,
                &self.export_settings,
                default_out,
            ) {
                match script.save_to_file(&script_path) {
                    Ok(()) => self.set_status(
                        format!("Saved automation script '{}'", script_path.display()),
                        false,
                    ),
                    Err(e) => self.set_status(format!("Failed to save script: {e}"), true),
                }
            }
        }
    }

    fn run_automation_script_dialog(&mut self) {
        if let Some(script_path) = rfd::FileDialog::new()
            .add_filter("CutDub Automation Script", &["json"])
            .pick_file()
        {
            if let Some(bins) = self.binaries.clone() {
                match AutomationScript::load_from_file(&script_path) {
                    Ok(script) => match execute_automation_script(&bins, &script) {
                        Ok(dur) => self.set_status(
                            format!(
                                "Executed script '{}' -> '{}' ({})",
                                script.name,
                                script.output_path.display(),
                                dur
                            ),
                            false,
                        ),
                        Err(e) => self.set_status(format!("Script execution error: {e}"), true),
                    },
                    Err(e) => self.set_status(format!("Invalid script file: {e}"), true),
                }
            }
        }
    }

    fn start_packet_and_waveform_scan(&mut self) {
        if let (Some(bins), Some(src)) =
            (self.binaries.clone(), self.project.primary_source().cloned())
        {
            let (tx, rx) = mpsc::channel();
            self.timing_scan_rx = Some(rx);
            self.is_scanning_timing = true;
            let path = src.path.clone();
            let nominal_fps = src.timing.nominal_fps;
            let time_base = src.timing.time_base;
            let bins_t = bins.clone();
            let path_t = path.clone();
            thread::spawn(move || {
                if let Ok(map) =
                    probe_packet_timing_map(&bins_t, &path_t, nominal_fps, time_base)
                {
                    let _ = tx.send((0, map));
                }
            });
            if let Some(first_audio) = src.audio_streams.first() {
                let stream_idx = first_audio.stream_index;
                let (w_tx, w_rx) = mpsc::channel();
                self.waveform_rx = Some(w_rx);
                thread::spawn(move || {
                    if let Ok(wf) = extract_audio_waveform(&bins, &path, stream_idx, 512) {
                        let _ = w_tx.send((0, wf));
                    }
                });
            }
            self.set_status("Started background packet & waveform scan...", false);
        }
    }

    pub(crate) fn execute_menu_command(&mut self, ctx: &Context, cmd: MenuCommand) {
        match cmd {
            MenuCommand::OpenVideo => {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter(
                        "Video Files",
                        &["mp4", "mkv", "mov", "avi", "webm", "m4v", "ts", "flv", "ivf"],
                    )
                    .pick_file()
                {
                    self.open_media_file(path);
                }
            }
            MenuCommand::AppendVideo => {
                if !self.project.is_loaded() {
                    return;
                }
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Video Files", &["mp4", "mkv", "mov", "avi", "webm"])
                    .pick_file()
                {
                    self.append_media_file(path);
                }
            }
            MenuCommand::GenerateSample => self.generate_and_load_sample_video(),
            MenuCommand::OpenRecentFile(path) => self.open_media_file(path),
            MenuCommand::LoadProject => {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("CutDub Project", &["json"])
                    .pick_file()
                {
                    self.load_workspace_from_path(path);
                }
            }
            MenuCommand::OpenRecentProject(path) => self.load_workspace_from_path(path),
            MenuCommand::SaveProject => {
                if !self.project.is_loaded() {
                    return;
                }
                if let Some(p) = self.current_project_path.clone() {
                    self.save_workspace_to_path(p);
                } else {
                    self.trigger_save_project_dialog();
                }
            }
            MenuCommand::SaveProjectAs => {
                if !self.project.is_loaded() {
                    return;
                }
                self.trigger_save_project_dialog();
            }
            MenuCommand::Export => {
                if !self.project.is_loaded() || self.export_job.is_some() {
                    return;
                }
                self.trigger_export_dialog();
            }
            MenuCommand::Quit => {
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
            MenuCommand::Undo => {
                self.project.undo();
            }
            MenuCommand::Redo => {
                self.project.redo();
            }
            MenuCommand::MarkIn => {
                if self.project.is_loaded() {
                    self.project.set_mark_in();
                }
            }
            MenuCommand::MarkOut => {
                if self.project.is_loaded() {
                    self.project.set_mark_out();
                }
            }
            MenuCommand::ClearSelection => {
                if self.project.selection_range().is_some() {
                    self.project.clear_selection();
                }
            }
            MenuCommand::SplitAtPlayhead => {
                if !self.project.is_loaded() {
                    return;
                }
                match self.project.split_at_current_frame() {
                    Ok(()) => self.set_status(
                        format!("Split segment at frame #{}", self.project.current_frame),
                        false,
                    ),
                    Err(e) => self.set_status(format!("Split: {e}"), true),
                }
            }
            MenuCommand::DeleteSelection => {
                self.delete_selection_or_current_frame();
            }
            MenuCommand::TrimToSelection => {
                if self.project.selection_range().is_none() {
                    return;
                }
                if let Err(e) = self.project.trim_to_selection() {
                    self.set_status(e.to_string(), true);
                }
            }
            MenuCommand::ResetTimeline => {
                if self.project.is_loaded() {
                    self.project.reset_timeline();
                }
            }
            MenuCommand::SetLayout(layout) => self.preview_layout = layout,
            MenuCommand::SetZoom(zoom) => self.preview_zoom = zoom,
            MenuCommand::ToggleInspector => {
                self.show_right_sidebar = !self.show_right_sidebar;
            }
            MenuCommand::SetProcessingMode(mode) => {
                self.export_settings.processing_mode = mode;
            }
            MenuCommand::ShowFilters => {
                self.show_right_sidebar = true;
                self.active_sidebar_tab = RightSidebarTab::Filters;
            }
            MenuCommand::ShowFrameRateDialog => {
                self.open_frame_rate_dialog();
            }
            MenuCommand::SaveSnapshot => {
                if self.project.is_loaded() {
                    self.trigger_snapshot_dialog();
                }
            }
            MenuCommand::ShowExportSettings => {
                self.show_right_sidebar = true;
                self.active_sidebar_tab = RightSidebarTab::Export;
            }
            MenuCommand::AudioAllCopy => {
                for cfg in &mut self.project.audio_configs {
                    cfg.mode = AudioExportMode::DirectStreamCopy;
                }
            }
            MenuCommand::AudioAllAac192 => {
                for cfg in &mut self.project.audio_configs {
                    cfg.mode = AudioExportMode::ReEncode {
                        codec: "aac".into(),
                        bitrate_kbps: 192,
                    };
                }
            }
            MenuCommand::AudioAllDisable => {
                for cfg in &mut self.project.audio_configs {
                    cfg.mode = AudioExportMode::Disabled;
                }
            }
            MenuCommand::ShowAudioTracks => {
                self.show_right_sidebar = true;
                self.active_sidebar_tab = RightSidebarTab::Streams;
            }
            MenuCommand::GotoFrame => {
                self.goto_frame_input = self.project.current_frame.to_string();
                self.goto_time_input = self
                    .project
                    .resolve_frame(self.project.current_frame)
                    .map(|r| r.virtual_pts.format_hms_millis())
                    .unwrap_or_else(|| "00:00:00.000".into());
                self.show_goto_dialog = true;
                focus_dialog_viewport(ctx, "cutdub_dialog_goto");
            }
            MenuCommand::ShowBatch => {
                self.show_right_sidebar = true;
                self.active_sidebar_tab = RightSidebarTab::Batch;
            }
            MenuCommand::ShowSceneDetector => {
                self.show_right_sidebar = true;
                self.active_sidebar_tab = RightSidebarTab::Edl;
            }
            MenuCommand::SaveAutomationScript => {
                if self.project.is_loaded() {
                    self.save_automation_script_dialog();
                }
            }
            MenuCommand::RunAutomationScript => self.run_automation_script_dialog(),
            MenuCommand::ShowSettings => {
                self.open_settings_dialog(ctx);
            }
            MenuCommand::ShowFfmpegInfo => {
                self.show_ffmpeg_dialog = true;
                focus_dialog_viewport(ctx, "cutdub_dialog_ffmpeg");
            }
            MenuCommand::ScanPacketIndex => {
                if self.project.is_loaded() && !self.is_scanning_timing {
                    self.start_packet_and_waveform_scan();
                }
            }
            MenuCommand::ShowShortcuts => {
                self.show_shortcuts_dialog = true;
                focus_dialog_viewport(ctx, "cutdub_dialog_shortcuts");
            }
            MenuCommand::ShowAbout => {
                self.show_about_dialog = true;
                focus_dialog_viewport(ctx, "cutdub_dialog_about");
            }
        }
    }

    fn render_menu_bar(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        egui::menu::bar(ui, |ui| {
            // FILE MENU
            ui.menu_button("File", |ui| {
                if ui.button("Open Video File... (Cmd/Ctrl+O)").clicked() {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::OpenVideo);
                }
                if ui
                    .add_enabled(
                        self.project.is_loaded(),
                        egui::Button::new("Append Video Segment..."),
                    )
                    .clicked()
                {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::AppendVideo);
                }
                if ui.button("Generate & Load Sample Test Video").clicked() {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::GenerateSample);
                }

                ui.separator();
                ui.menu_button("Recent Files", |ui| {
                    let recents = self.settings.recent_files.clone();
                    if recents.is_empty() {
                        ui.label("No recent files");
                    } else {
                        for path in recents {
                            let label = path.display().to_string();
                            if ui.button(label).clicked() {
                                ui.close_menu();
                                self.execute_menu_command(&ctx, MenuCommand::OpenRecentFile(path));
                            }
                        }
                    }
                });

                ui.separator();
                if ui.button("Load Project (.cutdub.json)...").clicked() {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::LoadProject);
                }
                ui.menu_button("Recent Projects", |ui| {
                    let recents = self.settings.recent_projects.clone();
                    if recents.is_empty() {
                        ui.label("No recent projects");
                    } else {
                        for path in recents {
                            let label = path.display().to_string();
                            if ui.button(label).clicked() {
                                ui.close_menu();
                                self.execute_menu_command(&ctx, MenuCommand::OpenRecentProject(path));
                            }
                        }
                    }
                });
                if ui
                    .add_enabled(
                        self.project.is_loaded(),
                        egui::Button::new("Save Project (Cmd/Ctrl+S)"),
                    )
                    .clicked()
                {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::SaveProject);
                }
                if ui
                    .add_enabled(
                        self.project.is_loaded(),
                        egui::Button::new("Save Project As (.cutdub.json)..."),
                    )
                    .clicked()
                {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::SaveProjectAs);
                }

                ui.separator();
                if ui
                    .add_enabled(
                        self.project.is_loaded() && self.export_job.is_none(),
                        egui::Button::new("Export Video... (Cmd/Ctrl+E)"),
                    )
                    .clicked()
                {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::Export);
                }

                ui.separator();
                if ui.button("Quit").clicked() {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::Quit);
                }
            });

            // EDIT MENU
            ui.menu_button("Edit", |ui| {
                let undo_label = match self.project.undo_description() {
                    Some(d) => format!("Undo: {d} (Cmd/Ctrl+Z)"),
                    None => "Undo (Cmd/Ctrl+Z)".to_string(),
                };
                if ui
                    .add_enabled(self.project.can_undo(), egui::Button::new(undo_label))
                    .clicked()
                {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::Undo);
                }

                let redo_label = match self.project.redo_description() {
                    Some(d) => format!("Redo: {d} (Cmd/Ctrl+Y)"),
                    None => "Redo (Cmd/Ctrl+Y)".to_string(),
                };
                if ui
                    .add_enabled(self.project.can_redo(), egui::Button::new(redo_label))
                    .clicked()
                {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::Redo);
                }

                ui.separator();
                if ui
                    .add_enabled(
                        self.project.is_loaded(),
                        egui::Button::new("Set Selection Start [Mark In] ( [ / I )"),
                    )
                    .clicked()
                {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::MarkIn);
                }
                if ui
                    .add_enabled(
                        self.project.is_loaded(),
                        egui::Button::new("Set Selection End [Mark Out] ( ] / O )"),
                    )
                    .clicked()
                {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::MarkOut);
                }
                if ui
                    .add_enabled(
                        self.project.selection_range().is_some(),
                        egui::Button::new("Clear Selection"),
                    )
                    .clicked()
                {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::ClearSelection);
                }

                ui.separator();
                if ui
                    .add_enabled(
                        self.project.is_loaded(),
                        egui::Button::new("Split Segment at Playhead (S)"),
                    )
                    .clicked()
                {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::SplitAtPlayhead);
                }
                let delete_label = if self.project.selection_range().is_some() {
                    "Delete Selected Frames (Del / Backspace)"
                } else {
                    "Delete Current Frame (Del / Backspace)"
                };
                if ui
                    .add_enabled(self.project.is_loaded(), egui::Button::new(delete_label))
                    .clicked()
                {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::DeleteSelection);
                }
                if ui
                    .add_enabled(
                        self.project.selection_range().is_some(),
                        egui::Button::new("Trim Timeline to Selection (Cmd/Ctrl+T)"),
                    )
                    .clicked()
                {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::TrimToSelection);
                }
                if ui
                    .add_enabled(
                        self.project.is_loaded(),
                        egui::Button::new("Reset Timeline to Full Source"),
                    )
                    .clicked()
                {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::ResetTimeline);
                }
            });

            // VIEW MENU
            ui.menu_button("View", |ui| {
                ui.label(RichText::new("Preview Layout").strong());
                ui.radio_value(
                    &mut self.preview_layout,
                    PreviewLayoutMode::DualSideBySide,
                    "Dual Preview (Source + Output)",
                );
                ui.radio_value(
                    &mut self.preview_layout,
                    PreviewLayoutMode::SourceOnly,
                    "Source Panel Only",
                );
                ui.radio_value(
                    &mut self.preview_layout,
                    PreviewLayoutMode::OutputOnly,
                    "Output Panel Only",
                );
                ui.radio_value(
                    &mut self.preview_layout,
                    PreviewLayoutMode::SplitWipe,
                    "A/B Split-Screen Wipe (Source | Output)",
                );

                ui.separator();
                ui.label(RichText::new("Preview Zoom").strong());
                ui.radio_value(
                    &mut self.preview_zoom,
                    PreviewZoom::FitToPanel,
                    "Fit to Panel",
                );
                ui.radio_value(&mut self.preview_zoom, PreviewZoom::Scale(0.5), "50%");
                ui.radio_value(&mut self.preview_zoom, PreviewZoom::Scale(1.0), "100% (1:1)");
                ui.radio_value(&mut self.preview_zoom, PreviewZoom::Scale(2.0), "200%");

                ui.separator();
                ui.checkbox(&mut self.show_right_sidebar, "Show Inspector Sidebar");
            });

            // VIDEO MENU
            ui.menu_button("Video", |ui| {
                ui.radio_value(
                    &mut self.export_settings.processing_mode,
                    VideoProcessingMode::DirectStreamCopy,
                    "Direct Stream Copy (Lossless Remux)",
                );
                ui.radio_value(
                    &mut self.export_settings.processing_mode,
                    VideoProcessingMode::SmartCopy,
                    "Smart Cut (Re-encode GOP Boundary + Stream Copy)",
                );
                ui.radio_value(
                    &mut self.export_settings.processing_mode,
                    VideoProcessingMode::FullProcessing,
                    "Full Processing Mode (Filters + Re-encode)",
                );
                ui.separator();
                if ui.button("Filters Pipeline... (Cmd/Ctrl+F)").clicked() {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::ShowFilters);
                }
                if ui
                    .button("Frame Rate, Slow Motion & AI Frame Gen... (Cmd/Ctrl+R)")
                    .clicked()
                {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::ShowFrameRateDialog);
                }
                if ui
                    .add_enabled(
                        self.project.is_loaded(),
                        egui::Button::new("Save Frame Snapshot (PNG/JPG)... (Cmd/Ctrl+Shift+S)"),
                    )
                    .clicked()
                {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::SaveSnapshot);
                }
                if ui.button("Encoding & Export Settings...").clicked() {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::ShowExportSettings);
                }
            });

            // AUDIO MENU
            ui.menu_button("Audio", |ui| {
                if ui.button("Set All Audio Streams to Direct Stream Copy").clicked() {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::AudioAllCopy);
                }
                if ui.button("Set All Audio Streams to AAC Re-encode (192 kbps)").clicked() {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::AudioAllAac192);
                }
                if ui.button("Disable All Audio Streams").clicked() {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::AudioAllDisable);
                }
                ui.separator();
                if ui.button("Audio Tracks & Sync Delay...").clicked() {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::ShowAudioTracks);
                }
            });

            // TOOLS MENU
            ui.menu_button("Tools", |ui| {
                if ui.button("Go to Frame / Timestamp... (Cmd/Ctrl+G)").clicked() {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::GotoFrame);
                }
                if ui.button("Batch Processing Queue...").clicked() {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::ShowBatch);
                }
                if ui.button("Scene Change & Black-Frame Detector...").clicked() {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::ShowSceneDetector);
                }
                ui.separator();
                if ui
                    .add_enabled(
                        self.project.is_loaded(),
                        egui::Button::new("Save Automation Script (.cutdub-script.json)..."),
                    )
                    .clicked()
                {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::SaveAutomationScript);
                }
                if ui.button("Run Automation Script (.cutdub-script.json)...").clicked() {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::RunAutomationScript);
                }
                ui.separator();
                if ui.button("Settings... (Cmd/Ctrl+,)").clicked() {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::ShowSettings);
                }
                if ui.button("FFmpeg Capabilities & Cache Telemetry...").clicked() {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::ShowFfmpegInfo);
                }
                if ui
                    .add_enabled(
                        self.project.is_loaded() && !self.is_scanning_timing,
                        egui::Button::new("Scan Full Packet & Waveform Index (Background)"),
                    )
                    .clicked()
                {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::ScanPacketIndex);
                }
            });

            // HELP MENU
            ui.menu_button("Help", |ui| {
                if ui.button("Keyboard Shortcuts Reference...").clicked() {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::ShowShortcuts);
                }
                if ui.button("About CutDub...").clicked() {
                    ui.close_menu();
                    self.execute_menu_command(&ctx, MenuCommand::ShowAbout);
                }
            });
        });
    }

    fn render_toolbar(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;

            if ui.button("📂 Open").on_hover_text("Open video file (Cmd/Ctrl+O)").clicked() {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter(
                        "Video Files",
                        &["mp4", "mkv", "mov", "avi", "webm", "m4v", "ts", "flv", "ivf"],
                    )
                    .pick_file()
                {
                    self.open_media_file(path);
                }
            }

            if ui
                .add_enabled(self.project.is_loaded(), egui::Button::new("➕ Append"))
                .on_hover_text("Append compatible video segment to timeline")
                .clicked()
            {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Video Files", &["mp4", "mkv", "mov", "avi", "webm"])
                    .pick_file()
                {
                    self.append_media_file(path);
                }
            }

            if !self.project.is_loaded()
                && ui
                    .button("🎬 Demo Clip")
                    .on_hover_text("Generate and load a 5-second test video using FFmpeg")
                    .clicked()
            {
                self.generate_and_load_sample_video();
            }

            if ui
                .add_enabled(
                    self.project.is_loaded() && self.export_job.is_none(),
                    egui::Button::new(
                        RichText::new("💾 Export Video").color(Color32::from_rgb(130, 220, 150)),
                    ),
                )
                .on_hover_text("Export video / selection (Cmd/Ctrl+E)")
                .clicked()
            {
                self.trigger_export_dialog();
            }

            if ui
                .add_enabled(self.project.is_loaded(), egui::Button::new("📷 Snapshot"))
                .on_hover_text("Save full-resolution PNG/JPEG frame snapshot (Cmd/Ctrl+Shift+S)")
                .clicked()
            {
                self.trigger_snapshot_dialog();
            }

            ui.separator();

            // Processing Mode Quick Switcher
            ui.label(RichText::new("Mode:").weak());
            ui.selectable_value(
                &mut self.export_settings.processing_mode,
                VideoProcessingMode::DirectStreamCopy,
                "⚡ Stream Copy",
            )
            .on_hover_text("Lossless stream copy without re-encoding (keyframe-constrained)");
            ui.selectable_value(
                &mut self.export_settings.processing_mode,
                VideoProcessingMode::SmartCopy,
                "🧠 Smart Cut",
            )
            .on_hover_text("Frame-exact hybrid mode: re-encodes only non-keyframe cut boundaries and stream-copies the rest");
            ui.selectable_value(
                &mut self.export_settings.processing_mode,
                VideoProcessingMode::FullProcessing,
                "🎛 Full Processing",
            )
            .on_hover_text("Frame-exact cutting, filter pipeline, and re-encoding");

            ui.separator();

            if ui
                .add_enabled(self.project.can_undo(), egui::Button::new("↩ Undo"))
                .clicked()
            {
                self.project.undo();
            }
            if ui
                .add_enabled(self.project.can_redo(), egui::Button::new("↪ Redo"))
                .clicked()
            {
                self.project.redo();
            }

            ui.separator();

            ui.label(RichText::new("View:").weak());
            ui.selectable_value(
                &mut self.preview_layout,
                PreviewLayoutMode::DualSideBySide,
                "Dual",
            );
            ui.selectable_value(
                &mut self.preview_layout,
                PreviewLayoutMode::SourceOnly,
                "Source",
            );
            ui.selectable_value(
                &mut self.preview_layout,
                PreviewLayoutMode::OutputOnly,
                "Output",
            );
            ui.selectable_value(
                &mut self.preview_layout,
                PreviewLayoutMode::SplitWipe,
                "Split Wipe",
            );

            egui::ComboBox::from_id_salt("zoom_combo")
                .selected_text(format!("Zoom: {}", self.preview_zoom.label()))
                .show_ui(ui, |ui| {
                    ui.selectable_value(
                        &mut self.preview_zoom,
                        PreviewZoom::FitToPanel,
                        "Fit to Panel",
                    );
                    ui.selectable_value(&mut self.preview_zoom, PreviewZoom::Scale(0.5), "50%");
                    ui.selectable_value(&mut self.preview_zoom, PreviewZoom::Scale(1.0), "100%");
                    ui.selectable_value(&mut self.preview_zoom, PreviewZoom::Scale(2.0), "200%");
                });

            if self.filters.has_any_ai_video_filter() {
                ui.separator();
                let mut changed = false;
                egui::ComboBox::from_id_salt("ai_preview_mode_combo")
                    .selected_text(format!("AI Preview: {}", self.settings.ai_preview_mode.short_label()))
                    .show_ui(ui, |ui| {
                        for m in AiPreviewMode::ALL {
                            if ui
                                .selectable_value(&mut self.settings.ai_preview_mode, m, m.label())
                                .changed()
                            {
                                changed = true;
                            }
                        }
                    });
                if changed {
                    self.ai_preview_applied_key = None;
                    self.ai_preview_debounce = None;
                    self.ai_preview_generation = self.ai_preview_generation.wrapping_add(1);
                    self.ai_preview_in_flight = None;
                    let _ = self.settings.save(&self.paths);
                }
            }

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.toggle_value(&mut self.show_right_sidebar, "Sidebar ◨");
                let active_filters = self.filters.filters.iter().filter(|f| f.enabled).count();
                if active_filters > 0 {
                    ui.label(
                        RichText::new(format!("{active_filters} filter(s) active"))
                            .color(Color32::from_rgb(245, 190, 85)),
                    );
                }
            });
        });
    }

    fn render_preview_area(&mut self, ui: &mut Ui) {
        if self.binaries.is_none() {
            ui.vertical_centered(|ui| {
                ui.add_space(48.0);
                ui.heading("FFmpeg is unavailable");
                ui.add_space(8.0);
                ui.label("CutDub needs FFmpeg and ffprobe to open, preview, and export videos.");
                if let Some(error) = &self.toolchain_error {
                    ui.colored_label(Color32::from_rgb(255, 110, 110), error);
                }
                ui.add_space(12.0);
                if ui.button("Show setup instructions...").clicked() {
                    self.show_ffmpeg_dialog = true;
                }
            });
            return;
        }
        let avail = ui.available_size();
        if !self.project.is_loaded() {
            ui.allocate_ui_with_layout(
                avail,
                Layout::centered_and_justified(egui::Direction::TopDown),
                |ui| {
                    ui.vertical_centered(|ui| {
                        ui.add_space(avail.y * 0.28);
                        ui.label(
                            RichText::new("CutDub — Precision Video Processor")
                                .size(24.0)
                                .strong()
                                .color(Color32::from_rgb(210, 220, 235)),
                        );
                        ui.add_space(8.0);
                        ui.label(
                            RichText::new(
                                "Drop a video file anywhere in this window, click 'Open', or click 'Demo Clip' to generate a sample video.",
                            )
                            .size(14.0)
                            .color(Color32::from_rgb(150, 160, 175)),
                        );
                        ui.add_space(16.0);
                        ui.horizontal(|ui| {
                            let w = ui.available_width();
                            ui.add_space((w - 320.0).max(0.0) * 0.5);
                            if ui
                                .button(RichText::new("📂 Open Video File...").size(15.0))
                                .clicked()
                            {
                                if let Some(path) = rfd::FileDialog::new()
                                    .add_filter(
                                        "Video Files",
                                        &["mp4", "mkv", "mov", "avi", "webm", "m4v", "ivf"],
                                    )
                                    .pick_file()
                                {
                                    self.open_media_file(path);
                                }
                            }
                            if ui
                                .button(RichText::new("🎬 Generate Sample Clip").size(15.0))
                                .clicked()
                            {
                                self.generate_and_load_sample_video();
                            }
                        });
                    });
                },
            );
            return;
        }

        let resolved = self.project.resolve_frame(self.project.current_frame);
        let src_dims = self
            .project
            .primary_source()
            .map(|s| (s.width, s.height))
            .unwrap_or((1920, 1080));
        let (_, out_w, out_h) = self.filters.to_ffmpeg_filtergraph(src_dims.0, src_dims.1);

        // Extract active crop & delogo filters (if any) so the Source preview can render interactive handles
        let mut active_crop: Option<(u32, u32, u32, u32)> = self
            .filters
            .filters
            .iter()
            .find(|f| f.enabled && matches!(f.kind, FilterKind::Crop { .. }))
            .and_then(|f| match f.kind {
                FilterKind::Crop {
                    left,
                    top,
                    right,
                    bottom,
                } => Some((left, top, right, bottom)),
                _ => None,
            });
        let had_crop = active_crop;

        let mut active_delogo: Option<(u32, u32, u32, u32)> = self
            .filters
            .filters
            .iter()
            .find(|f| f.enabled && matches!(f.kind, FilterKind::Delogo { .. }))
            .and_then(|f| match f.kind {
                FilterKind::Delogo {
                    x,
                    y,
                    width,
                    height,
                    ..
                } => Some((x, y, width, height)),
                _ => None,
            });
        let had_delogo = active_delogo;

        match self.preview_layout {
            PreviewLayoutMode::DualSideBySide => {
                ui.columns(2, |cols| {
                    Self::draw_single_preview_pane(
                        &mut cols[0],
                        "SOURCE INPUT",
                        self.source_texture.as_ref(),
                        src_dims,
                        resolved,
                        self.preview_zoom,
                        Color32::from_rgb(70, 145, 235),
                        &mut active_crop,
                        &mut active_delogo,
                    );
                    let live_enc_tex = if self.settings.show_export_live_preview
                        && self.export_job.is_some()
                    {
                        self.export_preview_texture.as_ref()
                    } else {
                        None
                    };
                    let output_title = if let Some(ts) = self
                        .export_preview_time
                        .filter(|_| live_enc_tex.is_some())
                    {
                        format!("OUTPUT (ENCODING LIVE · {ts})")
                    } else if self.ai_preview_in_flight.is_some() {
                        "OUTPUT (AI PREVIEWING...)".to_string()
                    } else if let Some(badge) = &self.ai_preview_badge {
                        format!("OUTPUT ({badge})")
                    } else {
                        match self.export_settings.processing_mode {
                            VideoProcessingMode::DirectStreamCopy => {
                                "OUTPUT (DIRECT STREAM COPY)".to_string()
                            }
                            VideoProcessingMode::SmartCopy => {
                                "OUTPUT (SMART CUT / GOP HYBRID)".to_string()
                            }
                            VideoProcessingMode::FullProcessing => {
                                "OUTPUT (FILTERED / RE-ENCODE)".to_string()
                            }
                        }
                    };
                    let badge_col = if live_enc_tex.is_some() {
                        Color32::from_rgb(245, 185, 90)
                    } else if self.ai_preview_in_flight.is_some() {
                        Color32::from_rgb(110, 210, 255)
                    } else {
                        Color32::from_rgb(80, 200, 130)
                    };
                    let tex = if let Some(lt) = live_enc_tex {
                        Some(lt)
                    } else if self.export_settings.processing_mode
                        != VideoProcessingMode::FullProcessing
                        && self.filters.is_empty()
                    {
                        self.source_texture.as_ref()
                    } else {
                        self.output_texture.as_ref().or(self.source_texture.as_ref())
                    };
                    let mut no_crop = None;
                    let mut no_delogo = None;
                    Self::draw_single_preview_pane(
                        &mut cols[1],
                        &output_title,
                        tex,
                        (out_w, out_h),
                        resolved,
                        self.preview_zoom,
                        badge_col,
                        &mut no_crop,
                        &mut no_delogo,
                    );
                });
            }
            PreviewLayoutMode::SourceOnly => {
                Self::draw_single_preview_pane(
                    ui,
                    "SOURCE INPUT",
                    self.source_texture.as_ref(),
                    src_dims,
                    resolved,
                    self.preview_zoom,
                    Color32::from_rgb(70, 145, 235),
                    &mut active_crop,
                    &mut active_delogo,
                );
            }
            PreviewLayoutMode::OutputOnly => {
                let mut no_crop = None;
                let mut no_delogo = None;
                let live_enc_tex = if self.settings.show_export_live_preview
                    && self.export_job.is_some()
                {
                    self.export_preview_texture.as_ref()
                } else {
                    None
                };
                let (title, tex, badge_col) = if let Some(lt) = live_enc_tex {
                    let ts = self.export_preview_time.unwrap_or(TimestampUs::ZERO);
                    (
                        format!("OUTPUT (ENCODING LIVE · {ts})"),
                        Some(lt),
                        Color32::from_rgb(245, 185, 90),
                    )
                } else if self.ai_preview_in_flight.is_some() {
                    (
                        "OUTPUT (AI PREVIEWING...)".to_string(),
                        self.output_texture.as_ref().or(self.source_texture.as_ref()),
                        Color32::from_rgb(110, 210, 255),
                    )
                } else if let Some(badge) = &self.ai_preview_badge {
                    (
                        format!("OUTPUT ({badge})"),
                        self.output_texture.as_ref().or(self.source_texture.as_ref()),
                        Color32::from_rgb(80, 200, 130),
                    )
                } else {
                    (
                        "OUTPUT PREVIEW".to_string(),
                        self.output_texture.as_ref().or(self.source_texture.as_ref()),
                        Color32::from_rgb(80, 200, 130),
                    )
                };
                Self::draw_single_preview_pane(
                    ui,
                    &title,
                    tex,
                    (out_w, out_h),
                    resolved,
                    self.preview_zoom,
                    badge_col,
                    &mut no_crop,
                    &mut no_delogo,
                );
            }
            PreviewLayoutMode::SplitWipe => {
                let out_tex = if self.export_settings.processing_mode
                    != VideoProcessingMode::FullProcessing
                    && self.filters.is_empty()
                {
                    self.source_texture.as_ref()
                } else {
                    self.output_texture.as_ref().or(self.source_texture.as_ref())
                };
                Self::draw_split_wipe_preview_pane(
                    ui,
                    self.source_texture.as_ref(),
                    src_dims,
                    out_tex,
                    (out_w, out_h),
                    resolved,
                    self.preview_zoom,
                    &mut self.split_wipe_pos,
                );
            }
        }

        // Write back any interactive crop changes made by dragging handles on the Source canvas
        if active_crop != had_crop {
            if let Some((nl, nt, nr, nb)) = active_crop {
                if let Some(inst) = self
                    .filters
                    .filters
                    .iter_mut()
                    .find(|f| f.enabled && matches!(f.kind, FilterKind::Crop { .. }))
                {
                    inst.kind = FilterKind::Crop {
                        left: nl,
                        top: nt,
                        right: nr,
                        bottom: nb,
                    };
                }
            }
        }

        // Write back any interactive DeLogo box changes made on the Source canvas
        if active_delogo != had_delogo {
            if let Some((nx, ny, nw, nh)) = active_delogo {
                if let Some(inst) = self
                    .filters
                    .filters
                    .iter_mut()
                    .find(|f| f.enabled && matches!(f.kind, FilterKind::Delogo { .. }))
                {
                    let (keep_border, keep_ai) = match inst.kind {
                        FilterKind::Delogo {
                            show_border,
                            use_ai_inpaint,
                            ..
                        } => (show_border, use_ai_inpaint),
                        _ => (false, false),
                    };
                    inst.kind = FilterKind::Delogo {
                        x: nx,
                        y: ny,
                        width: nw,
                        height: nh,
                        show_border: keep_border,
                        use_ai_inpaint: keep_ai,
                    };
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_single_preview_pane(
        ui: &mut Ui,
        title: &str,
        texture: Option<&TextureHandle>,
        dimensions: (u32, u32),
        resolved: Option<ResolvedFrame>,
        zoom: PreviewZoom,
        badge_color: Color32,
        crop_overlay: &mut Option<(u32, u32, u32, u32)>,
        delogo_overlay: &mut Option<(u32, u32, u32, u32)>,
    ) {
        let frame = egui::Frame::canvas(ui.style())
            .fill(Color32::from_rgb(16, 18, 22))
            .stroke(Stroke::new(1.0_f32, Color32::from_rgb(44, 48, 58)))
            .inner_margin(Margin::same(6));

        frame.show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new(title).strong().size(11.5).color(badge_color));
                if crop_overlay.is_some() {
                    ui.label(
                        RichText::new("[Drag edges to crop]")
                            .size(10.5)
                            .color(Color32::from_rgb(245, 195, 75)),
                    );
                }
                if delogo_overlay.is_some() {
                    ui.label(
                        RichText::new("[Drag cyan box for DeLogo]")
                            .size(10.5)
                            .color(Color32::from_rgb(65, 235, 230)),
                    );
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if let Some(r) = resolved {
                        let kf_badge = if r.is_keyframe { "[K]" } else { "[I/P]" };
                        ui.label(
                            RichText::new(format!(
                                "{}x{}  |  Src #{} {}  |  {}",
                                dimensions.0, dimensions.1, r.source_frame, kf_badge, r.virtual_pts
                            ))
                            .monospace()
                            .size(11.0)
                            .color(Color32::from_rgb(165, 175, 190)),
                        );
                    }
                });
            });

            let canvas_size = ui.available_size();
            let sense = if crop_overlay.is_some() || delogo_overlay.is_some() {
                Sense::click_and_drag()
            } else {
                Sense::hover()
            };
            let (rect, resp) = ui.allocate_exact_size(canvas_size, sense);
            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, 2.0, Color32::from_rgb(11, 12, 15));

            if let Some(tex) = texture {
                let (w, h) = (dimensions.0.max(1) as f32, dimensions.1.max(1) as f32);
                let target_size = match zoom {
                    PreviewZoom::FitToPanel => {
                        let scale = (rect.width() / w).min(rect.height() / h).max(0.05);
                        Vec2::new(w * scale, h * scale)
                    }
                    PreviewZoom::Scale(s) => Vec2::new(w * s, h * s),
                };
                let img_rect = Rect::from_center_size(rect.center(), target_size);
                painter.image(
                    tex.id(),
                    img_rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );
                painter.rect_stroke(
                    img_rect,
                    0.0,
                    Stroke::new(1.0_f32, Color32::from_rgb(55, 62, 74)),
                    StrokeKind::Outside,
                );

                // Resolve which interactive overlay owns the current drag gesture
                let drag_id = egui::Id::new("cutdub_source_overlay_drag_target");
                if resp.drag_started() {
                    let mut pick_delogo = false;
                    if let (Some((dx, dy, dw, dh)), Some(ptr)) =
                        (*delogo_overlay, resp.interact_pointer_pos())
                    {
                        let d_rect = Rect::from_min_max(
                            Pos2::new(
                                img_rect.left() + (dx as f32 / w) * img_rect.width(),
                                img_rect.top() + (dy as f32 / h) * img_rect.height(),
                            ),
                            Pos2::new(
                                img_rect.left() + ((dx + dw) as f32 / w) * img_rect.width(),
                                img_rect.top() + ((dy + dh) as f32 / h) * img_rect.height(),
                            ),
                        );
                        if crop_overlay.is_none() || d_rect.expand(12.0).contains(ptr) {
                            pick_delogo = true;
                        }
                    }
                    ui.ctx().data_mut(|d| d.insert_temp(drag_id, pick_delogo));
                }
                let dragging_delogo = delogo_overlay.is_some()
                    && (crop_overlay.is_none()
                        || ui.ctx().data(|d| d.get_temp::<bool>(drag_id).unwrap_or(false)));

                // Interactive On-Canvas Crop Overlay & Handles
                if let Some((left, top, right, bottom)) = crop_overlay {
                    if resp.dragged() && !dragging_delogo {
                        if let Some(ptr) = resp.interact_pointer_pos() {
                            let rel_x = ((ptr.x - img_rect.left()) / img_rect.width().max(1.0))
                                .clamp(0.0, 1.0);
                            let rel_y = ((ptr.y - img_rect.top()) / img_rect.height().max(1.0))
                                .clamp(0.0, 1.0);
                            let px_x = (rel_x * w).round() as u32;
                            let px_y = (rel_y * h).round() as u32;

                            // Adjust whichever edge is closest to pointer
                            let dist_l = (px_x as i64 - *left as i64).abs();
                            let dist_r = ((dimensions.0.saturating_sub(*right)) as i64 - px_x as i64).abs();
                            let dist_t = (px_y as i64 - *top as i64).abs();
                            let dist_b = ((dimensions.1.saturating_sub(*bottom)) as i64 - px_y as i64).abs();
                            let min_d = dist_l.min(dist_r).min(dist_t).min(dist_b);

                            if min_d == dist_l {
                                *left = px_x.min(dimensions.0 / 2) & !1;
                            } else if min_d == dist_r {
                                *right = dimensions.0.saturating_sub(px_x).min(dimensions.0 / 2) & !1;
                            } else if min_d == dist_t {
                                *top = px_y.min(dimensions.1 / 2) & !1;
                            } else {
                                *bottom = dimensions.1.saturating_sub(px_y).min(dimensions.1 / 2) & !1;
                            }
                        }
                    }

                    let c_left = img_rect.left() + (*left as f32 / w) * img_rect.width();
                    let c_right = img_rect.right() - (*right as f32 / w) * img_rect.width();
                    let c_top = img_rect.top() + (*top as f32 / h) * img_rect.height();
                    let c_bot = img_rect.bottom() - (*bottom as f32 / h) * img_rect.height();
                    let crop_rect = Rect::from_min_max(
                        Pos2::new(c_left, c_top),
                        Pos2::new(c_right.max(c_left + 4.0), c_bot.max(c_top + 4.0)),
                    );

                    // Dim cropped-out outer margins
                    let matte_col = Color32::from_rgba_unmultiplied(0, 0, 0, 140);
                    if crop_rect.top() > img_rect.top() {
                        painter.rect_filled(
                            Rect::from_min_max(
                                img_rect.left_top(),
                                Pos2::new(img_rect.right(), crop_rect.top()),
                            ),
                            0.0,
                            matte_col,
                        );
                    }
                    if crop_rect.bottom() < img_rect.bottom() {
                        painter.rect_filled(
                            Rect::from_min_max(
                                Pos2::new(img_rect.left(), crop_rect.bottom()),
                                img_rect.right_bottom(),
                            ),
                            0.0,
                            matte_col,
                        );
                    }
                    if crop_rect.left() > img_rect.left() {
                        painter.rect_filled(
                            Rect::from_min_max(
                                Pos2::new(img_rect.left(), crop_rect.top()),
                                Pos2::new(crop_rect.left(), crop_rect.bottom()),
                            ),
                            0.0,
                            matte_col,
                        );
                    }
                    if crop_rect.right() < img_rect.right() {
                        painter.rect_filled(
                            Rect::from_min_max(
                                Pos2::new(crop_rect.right(), crop_rect.top()),
                                Pos2::new(img_rect.right(), crop_rect.bottom()),
                            ),
                            0.0,
                            matte_col,
                        );
                    }

                    // Rule-of-Thirds compositional guide inside crop_rect
                    let third_stroke =
                        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 220, 110, 90));
                    for i in 1..=2 {
                        let tx = crop_rect.left() + crop_rect.width() * (i as f32 / 3.0);
                        let ty = crop_rect.top() + crop_rect.height() * (i as f32 / 3.0);
                        painter.line_segment(
                            [Pos2::new(tx, crop_rect.top()), Pos2::new(tx, crop_rect.bottom())],
                            third_stroke,
                        );
                        painter.line_segment(
                            [Pos2::new(crop_rect.left(), ty), Pos2::new(crop_rect.right(), ty)],
                            third_stroke,
                        );
                    }

                    painter.rect_stroke(
                        crop_rect,
                        0.0,
                        Stroke::new(2.0_f32, Color32::from_rgb(250, 200, 65)),
                        StrokeKind::Inside,
                    );
                    // Corner and midpoint handles
                    for pt in [
                        crop_rect.left_top(),
                        crop_rect.right_top(),
                        crop_rect.left_bottom(),
                        crop_rect.right_bottom(),
                        Pos2::new(crop_rect.center().x, crop_rect.top()),
                        Pos2::new(crop_rect.center().x, crop_rect.bottom()),
                        Pos2::new(crop_rect.left(), crop_rect.center().y),
                        Pos2::new(crop_rect.right(), crop_rect.center().y),
                    ] {
                        painter.rect_filled(
                            Rect::from_center_size(pt, Vec2::splat(7.0)),
                            1.0,
                            Color32::from_rgb(255, 215, 80),
                        );
                    }
                }

                // Interactive On-Canvas DeLogo Watermark Box & Handles (Cyan)
                if let Some((dx, dy, dw, dh)) = delogo_overlay {
                    if resp.dragged() && dragging_delogo && dimensions.0 >= 12 && dimensions.1 >= 12 {
                        if let Some(ptr) = resp.interact_pointer_pos() {
                            let rel_x = ((ptr.x - img_rect.left()) / img_rect.width().max(1.0))
                                .clamp(0.0, 1.0);
                            let rel_y = ((ptr.y - img_rect.top()) / img_rect.height().max(1.0))
                                .clamp(0.0, 1.0);
                            let px_x = (rel_x * w).round() as u32;
                            let px_y = (rel_y * h).round() as u32;

                            let cur_r = *dx + *dw;
                            let cur_b = *dy + *dh;
                            let dist_l = (px_x as i64 - *dx as i64).abs();
                            let dist_r = (cur_r as i64 - px_x as i64).abs();
                            let dist_t = (px_y as i64 - *dy as i64).abs();
                            let dist_b = (cur_b as i64 - px_y as i64).abs();
                            let min_edge = dist_l.min(dist_r).min(dist_t).min(dist_b);
                            let edge_thresh =
                                ((dimensions.0.max(dimensions.1) as f32) * 0.018).clamp(6.0, 24.0)
                                    as i64;

                            if min_edge <= edge_thresh {
                                if min_edge == dist_l {
                                    let new_x = px_x.clamp(1, cur_r.saturating_sub(8).max(1));
                                    *dw = cur_r.saturating_sub(new_x).max(8);
                                    *dx = new_x;
                                } else if min_edge == dist_r {
                                    let new_r = px_x.clamp(*dx + 8, dimensions.0 - 1);
                                    *dw = new_r.saturating_sub(*dx).max(8);
                                } else if min_edge == dist_t {
                                    let new_y = px_y.clamp(1, cur_b.saturating_sub(8).max(1));
                                    *dh = cur_b.saturating_sub(new_y).max(8);
                                    *dy = new_y;
                                } else {
                                    let new_b = px_y.clamp(*dy + 8, dimensions.1 - 1);
                                    *dh = new_b.saturating_sub(*dy).max(8);
                                }
                            } else {
                                *dx = px_x
                                    .saturating_sub(*dw / 2)
                                    .clamp(1, dimensions.0.saturating_sub(*dw + 1).max(1));
                                *dy = px_y
                                    .saturating_sub(*dh / 2)
                                    .clamp(1, dimensions.1.saturating_sub(*dh + 1).max(1));
                            }
                        }
                    }

                    let d_left = img_rect.left() + (*dx as f32 / w) * img_rect.width();
                    let d_top = img_rect.top() + (*dy as f32 / h) * img_rect.height();
                    let d_right = img_rect.left() + ((*dx + *dw) as f32 / w) * img_rect.width();
                    let d_bot = img_rect.top() + ((*dy + *dh) as f32 / h) * img_rect.height();
                    let delogo_rect = Rect::from_min_max(
                        Pos2::new(d_left, d_top),
                        Pos2::new(d_right.max(d_left + 6.0), d_bot.max(d_top + 6.0)),
                    );
                    let cyan = Color32::from_rgb(55, 235, 230);
                    painter.rect_filled(
                        delogo_rect,
                        0.0,
                        Color32::from_rgba_unmultiplied(55, 235, 230, 35),
                    );
                    painter.rect_stroke(
                        delogo_rect,
                        0.0,
                        Stroke::new(2.0_f32, cyan),
                        StrokeKind::Inside,
                    );
                    for pt in [
                        delogo_rect.left_top(),
                        delogo_rect.right_top(),
                        delogo_rect.left_bottom(),
                        delogo_rect.right_bottom(),
                    ] {
                        painter.rect_filled(
                            Rect::from_center_size(pt, Vec2::splat(7.0)),
                            1.0,
                            cyan,
                        );
                    }
                    painter.text(
                        Pos2::new(delogo_rect.left() + 4.0, (delogo_rect.top() - 13.0).max(img_rect.top() + 2.0)),
                        egui::Align2::LEFT_TOP,
                        format!("DELOGO {}×{}", dw, dh),
                        FontId::monospace(10.5),
                        cyan,
                    );
                }
            } else {
                painter.text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    "Decoding frame...",
                    FontId::proportional(14.0),
                    Color32::from_rgb(130, 140, 155),
                );
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_split_wipe_preview_pane(
        ui: &mut Ui,
        source_tex: Option<&TextureHandle>,
        src_dims: (u32, u32),
        output_tex: Option<&TextureHandle>,
        out_dims: (u32, u32),
        resolved: Option<ResolvedFrame>,
        zoom: PreviewZoom,
        split_pos: &mut f32,
    ) {
        let frame = egui::Frame::canvas(ui.style())
            .fill(Color32::from_rgb(16, 18, 22))
            .stroke(Stroke::new(1.0_f32, Color32::from_rgb(44, 48, 58)))
            .inner_margin(Margin::same(6));

        frame.show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("A/B SPLIT WIPE")
                        .strong()
                        .size(11.5)
                        .color(Color32::from_rgb(100, 215, 235)),
                );
                ui.label(
                    RichText::new(format!("({:.0}%)", *split_pos * 100.0))
                        .monospace()
                        .size(11.0)
                        .color(Color32::from_rgb(185, 195, 210)),
                );
                if ui.small_button("50%").clicked() {
                    *split_pos = 0.5;
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if let Some(r) = resolved {
                        let kf_badge = if r.is_keyframe { "[K]" } else { "[I/P]" };
                        ui.label(
                            RichText::new(format!(
                                "Src {}×{}  |  Out {}×{}  |  Src #{} {}  |  {}",
                                src_dims.0,
                                src_dims.1,
                                out_dims.0,
                                out_dims.1,
                                r.source_frame,
                                kf_badge,
                                r.virtual_pts
                            ))
                            .monospace()
                            .size(11.0)
                            .color(Color32::from_rgb(165, 175, 190)),
                        );
                    }
                });
            });

            let canvas_size = ui.available_size();
            let (rect, resp) = ui.allocate_exact_size(canvas_size, Sense::click_and_drag());
            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, 2.0, Color32::from_rgb(11, 12, 15));

            if source_tex.is_none() && output_tex.is_none() {
                painter.text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    "Decoding frame...",
                    FontId::proportional(14.0),
                    Color32::from_rgb(130, 140, 155),
                );
                return;
            }

            let ref_w = src_dims.0.max(out_dims.0).max(1) as f32;
            let ref_h = src_dims.1.max(out_dims.1).max(1) as f32;
            let viewport_size = match zoom {
                PreviewZoom::FitToPanel => {
                    let scale = (rect.width() / ref_w).min(rect.height() / ref_h).max(0.05);
                    Vec2::new(ref_w * scale, ref_h * scale)
                }
                PreviewZoom::Scale(s) => Vec2::new(ref_w * s, ref_h * s),
            };
            let viewport_rect = Rect::from_center_size(rect.center(), viewport_size);

            if resp.dragged() || resp.clicked() {
                if let Some(ptr) = resp.interact_pointer_pos() {
                    *split_pos =
                        ((ptr.x - viewport_rect.left()) / viewport_rect.width().max(1.0))
                            .clamp(0.02, 0.98);
                }
            }

            let src_ar = src_dims.0.max(1) as f32 / src_dims.1.max(1) as f32;
            let out_ar = out_dims.0.max(1) as f32 / out_dims.1.max(1) as f32;
            let same_aspect = (src_ar - out_ar).abs() < 0.015;

            let fit_inside = |container: Rect, dims: (u32, u32)| -> Rect {
                if same_aspect {
                    return container;
                }
                let dw = dims.0.max(1) as f32;
                let dh = dims.1.max(1) as f32;
                let s = (container.width() / dw)
                    .min(container.height() / dh)
                    .max(0.05);
                Rect::from_center_size(container.center(), Vec2::new(dw * s, dh * s))
            };

            let src_rect = fit_inside(viewport_rect, src_dims);
            let out_rect = fit_inside(viewport_rect, out_dims);
            let split_x = viewport_rect.left() + (*split_pos).clamp(0.02, 0.98) * viewport_rect.width();
            let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));

            if let Some(tex) = source_tex {
                let left_clip = Rect::from_min_max(
                    rect.left_top(),
                    Pos2::new(split_x, rect.bottom()),
                );
                painter.with_clip_rect(left_clip).image(
                    tex.id(),
                    src_rect,
                    uv,
                    Color32::WHITE,
                );
            }
            if let Some(tex) = output_tex {
                let right_clip = Rect::from_min_max(
                    Pos2::new(split_x, rect.top()),
                    rect.right_bottom(),
                );
                painter.with_clip_rect(right_clip).image(
                    tex.id(),
                    out_rect,
                    uv,
                    Color32::WHITE,
                );
            }

            painter.rect_stroke(
                viewport_rect,
                0.0,
                Stroke::new(1.0_f32, Color32::from_rgb(55, 62, 74)),
                StrokeKind::Outside,
            );

            // Draggable vertical wipe divider & center handle pill
            let line_col = Color32::from_rgb(95, 225, 235);
            painter.line_segment(
                [
                    Pos2::new(split_x, viewport_rect.top()),
                    Pos2::new(split_x, viewport_rect.bottom()),
                ],
                Stroke::new(2.0_f32, line_col),
            );
            let pill = Rect::from_center_size(
                Pos2::new(split_x, viewport_rect.center().y),
                Vec2::new(28.0, 18.0),
            );
            painter.rect_filled(pill, 4.0, Color32::from_rgba_unmultiplied(18, 22, 28, 220));
            painter.rect_stroke(pill, 4.0, Stroke::new(1.5_f32, line_col), StrokeKind::Inside);
            painter.text(
                pill.center(),
                egui::Align2::CENTER_CENTER,
                "◀ ▶",
                FontId::proportional(10.0),
                line_col,
            );

            // Corner Source / Output labels
            painter.text(
                Pos2::new(viewport_rect.left() + 8.0, viewport_rect.top() + 8.0),
                egui::Align2::LEFT_TOP,
                "SOURCE",
                FontId::monospace(10.5),
                Color32::from_rgb(110, 175, 255),
            );
            painter.text(
                Pos2::new(viewport_rect.right() - 8.0, viewport_rect.top() + 8.0),
                egui::Align2::RIGHT_TOP,
                "OUTPUT",
                FontId::monospace(10.5),
                Color32::from_rgb(100, 225, 150),
            );
        });
    }

    fn render_timeline_and_transport(&mut self, ui: &mut Ui) {
        let total_frames = self.project.total_frames();

        // Compute visible frame window [vis_start, vis_end) from timeline_zoom and timeline_pan_center
        self.timeline_zoom = self.timeline_zoom.clamp(1.0, 64.0);
        let (vis_start, vis_end) = if total_frames == 0 || self.timeline_zoom <= 1.001 {
            self.timeline_pan_center = 0.5;
            (0u64, total_frames.max(1))
        } else {
            let win_len = ((total_frames as f64 / self.timeline_zoom as f64).round() as u64)
                .clamp(2, total_frames);
            let half_frac = (win_len as f32 / total_frames as f32) * 0.5;
            self.timeline_pan_center = self
                .timeline_pan_center
                .clamp(half_frac, (1.0 - half_frac).max(half_frac));
            let center_f = (self.timeline_pan_center as f64 * total_frames as f64).round() as u64;
            let s = center_f
                .saturating_sub(win_len / 2)
                .min(total_frames.saturating_sub(win_len));
            let e = (s + win_len).min(total_frames);
            (s, e)
        };
        let vis_span = (vis_end.saturating_sub(vis_start)).max(1);
        let vis_max_idx = vis_span.saturating_sub(1).max(1) as f32;

        // 1. Custom VirtualDub2-style Timeline Scrubber with Keyframe, Selection & Bookmark Markers
        let timeline_height = 42.0;
        let avail_w = ui.available_width();
        let (rect, response) =
            ui.allocate_exact_size(Vec2::new(avail_w, timeline_height), Sense::click_and_drag());

        // Support Ctrl/Cmd + Mouse Wheel over timeline to zoom in/out
        if response.hovered() && total_frames > 1 {
            let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll_y.abs() > 0.5 {
                let factor = if scroll_y > 0.0 { 1.25 } else { 0.8 };
                self.timeline_zoom = (self.timeline_zoom * factor).clamp(1.0, 64.0);
                self.timeline_pan_center =
                    (self.project.current_frame as f32 / total_frames.max(1) as f32).clamp(0.0, 1.0);
            }
        }

        if (response.clicked() || response.dragged()) && total_frames > 0 {
            if let Some(pos) = response.interact_pointer_pos() {
                let frac = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
                let target_frame = (vis_start
                    + (frac as f64 * (vis_span.saturating_sub(1)) as f64).round() as u64)
                    .min(total_frames.saturating_sub(1));
                self.project.current_frame = target_frame;
                if let Some(r) = self.project.resolve_frame(target_frame) {
                    self.playback.reanchor(r.virtual_pts);
                }
            }
        }

        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 4.0, Color32::from_rgb(20, 23, 29));
        painter.rect_stroke(
            rect,
            4.0,
            Stroke::new(1.0_f32, Color32::from_rgb(52, 58, 70)),
            StrokeKind::Inside,
        );

        if total_frames > 0 {
            let frame_to_x = |f: u64| -> f32 {
                let rel = (f as f64 - vis_start as f64) / (vis_max_idx as f64);
                rect.left() + (rel.clamp(0.0, 1.0) as f32) * rect.width()
            };

            // Render resampled Audio Waveform envelope inside the visible timeline window
            if self.show_waveform {
                let cols = (rect.width() as usize / 2).clamp(32, 600);
                let peaks = self
                    .project
                    .sample_timeline_waveform_range(vis_start, vis_end, cols);
                if !peaks.is_empty() {
                    let mid_y = rect.center().y;
                    let half_h = (rect.height() * 0.44).max(4.0);
                    for (col_idx, peak) in peaks.iter().enumerate() {
                        let x = rect.left()
                            + (col_idx as f32 / (cols.saturating_sub(1).max(1) as f32))
                                * rect.width();
                        let y_top = mid_y - peak.max * half_h;
                        let y_bot = mid_y - peak.min * half_h;
                        painter.line_segment(
                            [Pos2::new(x, y_top), Pos2::new(x, y_bot)],
                            Stroke::new(
                                1.5_f32,
                                Color32::from_rgba_unmultiplied(70, 195, 145, 110),
                            ),
                        );
                        let rms_h = peak.rms * half_h;
                        painter.line_segment(
                            [Pos2::new(x, mid_y - rms_h), Pos2::new(x, mid_y + rms_h)],
                            Stroke::new(
                                1.5_f32,
                                Color32::from_rgba_unmultiplied(110, 235, 175, 175),
                            ),
                        );
                    }
                }
            }

            // Render per-frame Video Bitrate / Packet-Size spike bars along the lower timeline
            if self.show_bitrate_graph {
                let cols = (rect.width() as usize / 3).clamp(32, 420);
                let br_samples = self
                    .project
                    .sample_timeline_bitrate_range(vis_start, vis_end, cols);
                if !br_samples.is_empty() {
                    let max_kbps = br_samples
                        .iter()
                        .map(|s| s.kbps)
                        .fold(100.0_f32, f32::max);
                    let max_bar_h = (rect.height() * 0.62).max(6.0);
                    let base_y = rect.bottom() - 2.0;
                    for (col_idx, sample) in br_samples.iter().enumerate() {
                        if sample.kbps <= 0.0 {
                            continue;
                        }
                        let x = rect.left()
                            + (col_idx as f32 / (cols.saturating_sub(1).max(1) as f32))
                                * rect.width();
                        let bar_h = (sample.kbps / max_kbps).clamp(0.03, 1.0) * max_bar_h;
                        let col = if sample.has_keyframe {
                            Color32::from_rgba_unmultiplied(245, 180, 55, 135)
                        } else {
                            Color32::from_rgba_unmultiplied(85, 165, 245, 95)
                        };
                        painter.line_segment(
                            [Pos2::new(x, base_y), Pos2::new(x, base_y - bar_h)],
                            Stroke::new(2.0_f32, col),
                        );
                    }
                }
            }

            // Highlight Selection Range [sel_start, sel_end)
            if let Some((sel_start, sel_end)) = self.project.selection_range() {
                if sel_end > vis_start && sel_start < vis_end {
                    let x0 = frame_to_x(sel_start.max(vis_start));
                    let x1 = frame_to_x(sel_end.saturating_sub(1).min(vis_end.saturating_sub(1)));
                    let sel_rect = Rect::from_min_max(
                        Pos2::new(x0, rect.top() + 2.0),
                        Pos2::new(x1.max(x0 + 3.0), rect.bottom() - 2.0),
                    );
                    painter.rect_filled(
                        sel_rect,
                        2.0,
                        Color32::from_rgba_unmultiplied(65, 150, 240, 75),
                    );
                    if sel_start >= vis_start {
                        painter.line_segment(
                            [
                                Pos2::new(x0, rect.top() + 1.0),
                                Pos2::new(x0, rect.bottom() - 1.0),
                            ],
                            Stroke::new(2.0_f32, Color32::from_rgb(90, 185, 255)),
                        );
                    }
                    if sel_end.saturating_sub(1) < vis_end {
                        painter.line_segment(
                            [
                                Pos2::new(x1, rect.top() + 1.0),
                                Pos2::new(x1, rect.bottom() - 1.0),
                            ],
                            Stroke::new(2.0_f32, Color32::from_rgb(90, 185, 255)),
                        );
                    }
                }
            }

            // Draw enabled Per-Filter Active Frame Range spans along the upper timeline
            let timeline_last = total_frames.saturating_sub(1);
            for (r_idx, f_inst) in self
                .filters
                .filters
                .iter()
                .filter(|f| f.enabled && f.has_frame_range())
                .enumerate()
            {
                let (opt_s, opt_e) = f_inst.normalized_range();
                let rs = opt_s.unwrap_or(0);
                let re = opt_e.unwrap_or(timeline_last).min(timeline_last);
                if re >= rs && re >= vis_start && rs < vis_end {
                    let x0 = frame_to_x(rs.max(vis_start));
                    let x1 = frame_to_x(re.min(vis_end.saturating_sub(1)));
                    let y0 = rect.top() + 3.0 + ((r_idx % 3) as f32) * 5.0;
                    painter.rect_filled(
                        Rect::from_min_max(
                            Pos2::new(x0, y0),
                            Pos2::new(x1.max(x0 + 3.0), y0 + 3.5),
                        ),
                        1.0,
                        Color32::from_rgba_unmultiplied(155, 115, 245, 185),
                    );
                }
            }

            // Draw Keyframe tick marks along bottom edge within [vis_start, vis_end)
            let max_ticks = (rect.width() / 3.0) as usize;
            let step = (vis_span as usize / max_ticks.max(1)).max(1) as u64;
            let mut f = vis_start;
            while f < vis_end {
                let bucket_end = (f + step).min(vis_end);
                if let Some(kf_frame) = self.project.first_keyframe_in_range(f, bucket_end) {
                    let x = frame_to_x(kf_frame);
                    painter.line_segment(
                        [
                            Pos2::new(x, rect.bottom() - 10.0),
                            Pos2::new(x, rect.bottom() - 2.0),
                        ],
                        Stroke::new(1.2_f32, Color32::from_rgb(235, 175, 65)),
                    );
                }
                f += step;
            }

            // Draw Segment boundary markers
            let mut accum = 0u64;
            for seg in self
                .project
                .segments
                .iter()
                .take(self.project.segments.len().saturating_sub(1))
            {
                accum += seg.frame_count();
                if accum >= vis_start && accum < vis_end {
                    let x = frame_to_x(accum);
                    painter.line_segment(
                        [Pos2::new(x, rect.top() + 2.0), Pos2::new(x, rect.bottom() - 2.0)],
                        Stroke::new(1.5_f32, Color32::from_rgb(230, 95, 95)),
                    );
                }
            }

            // Draw detected Scene Cut & Black-Frame markers along the top edge of the timeline
            for marker in &self.scene_markers {
                let f_idx = self.project.virtual_timestamp_to_frame(marker.timestamp);
                if f_idx >= vis_start && f_idx < vis_end {
                    let x = frame_to_x(f_idx);
                    let color = match marker.kind {
                        SceneMarkerKind::SceneCut { .. } => Color32::from_rgb(235, 95, 225),
                        SceneMarkerKind::BlackSegment { .. } => Color32::from_rgb(75, 215, 235),
                        SceneMarkerKind::AudioSilence { .. } => Color32::from_rgb(250, 175, 60),
                    };
                    painter.line_segment(
                        [Pos2::new(x, rect.top() + 2.0), Pos2::new(x, rect.top() + 13.0)],
                        Stroke::new(2.0_f32, color),
                    );
                }
            }

            // Draw User Timeline Markers / Bookmarks (`self.project.markers`)
            for bm in &self.project.markers {
                if bm.frame >= vis_start && bm.frame < vis_end {
                    let x = frame_to_x(bm.frame);
                    let m_col = Color32::from_rgb(80, 235, 195);
                    painter.line_segment(
                        [Pos2::new(x, rect.top() + 2.0), Pos2::new(x, rect.bottom() - 2.0)],
                        Stroke::new(1.8_f32, m_col),
                    );
                    painter.rect_filled(
                        Rect::from_center_size(Pos2::new(x, rect.top() + 6.0), Vec2::new(7.0, 7.0)),
                        1.5,
                        m_col,
                    );
                }
            }

            // Draw current frame playhead
            if self.project.current_frame >= vis_start && self.project.current_frame < vis_end {
                let playhead_x = frame_to_x(self.project.current_frame);
                painter.line_segment(
                    [
                        Pos2::new(playhead_x, rect.top()),
                        Pos2::new(playhead_x, rect.bottom()),
                    ],
                    Stroke::new(2.2_f32, Color32::from_rgb(255, 95, 75)),
                );
                painter.circle_filled(
                    Pos2::new(playhead_x, rect.top() + 7.0),
                    5.0,
                    Color32::from_rgb(255, 95, 75),
                );
            }
        }

        // Optional Horizontal Pan Bar when zoomed in (`timeline_zoom > 1.01`)
        if self.timeline_zoom > 1.01 && total_frames > 1 {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!(
                        "🔍 {:.1}× (Frames {}..{})",
                        self.timeline_zoom,
                        vis_start,
                        vis_end.saturating_sub(1)
                    ))
                    .monospace()
                    .size(11.0)
                    .color(Color32::from_rgb(135, 200, 250)),
                );
                ui.add(
                    egui::Slider::new(&mut self.timeline_pan_center, 0.0..=1.0)
                        .show_value(false)
                        .text("Pan"),
                );
            });
        }

        ui.add_space(4.0);

        // 2. VirtualDub2 Transport, Markers, Zoom & Selection Controls Bar
        ui.horizontal_wrapped(|ui| {
            let enabled = self.project.is_loaded();
            ui.spacing_mut().item_spacing.x = 5.0;

            if ui
                .add_enabled(enabled, egui::Button::new("|< Start"))
                .on_hover_text("Jump to start frame (Home)")
                .clicked()
            {
                self.playback.pause();
                self.project.seek_start();
            }
            if ui
                .add_enabled(enabled, egui::Button::new("<< Key"))
                .on_hover_text("Jump to previous keyframe (Shift+Left / PageUp)")
                .clicked()
            {
                self.playback.pause();
                self.project.seek_prev_keyframe();
            }
            if ui
                .add_enabled(enabled, egui::Button::new("< Frame"))
                .on_hover_text("Step backward 1 frame (Left Arrow)")
                .clicked()
            {
                self.playback.pause();
                self.project.step_backward(1);
            }

            let play_label = if self.playback.is_playing {
                "⏸ Pause"
            } else {
                "▶ Play"
            };
            if ui
                .add_enabled(
                    enabled,
                    egui::Button::new(RichText::new(play_label).strong()),
                )
                .on_hover_text("Play / Pause (Space, or J/K/L shuttle keys)")
                .clicked()
            {
                let cur_pts = self
                    .project
                    .resolve_frame(self.project.current_frame)
                    .map(|r| r.virtual_pts)
                    .unwrap_or(TimestampUs::ZERO);
                self.playback.toggle(cur_pts);
            }

            let cur_pts = self
                .project
                .resolve_frame(self.project.current_frame)
                .map(|r| r.virtual_pts)
                .unwrap_or(TimestampUs::ZERO);
            let mut selected_speed = self.playback.speed;
            egui::ComboBox::from_id_salt("playback_speed_combo")
                .width(64.0)
                .selected_text(
                    format!("{:.2}×", self.playback.speed)
                        .replace(".00×", "×")
                        .replace(".50×", ".5×"),
                )
                .show_ui(ui, |ui| {
                    for spd in PlaybackClock::SPEED_PRESETS {
                        let lbl = format!("{spd:.2}×")
                            .replace(".00×", ".0×")
                            .replace(".50×", ".5×");
                        ui.selectable_value(&mut selected_speed, spd, lbl);
                    }
                })
                .response
                .on_hover_text(
                    "Preview Playback Speed (Shortcut: J = slower, K = pause/1x, L = faster)",
                );
            if (selected_speed - self.playback.speed).abs() > 0.001 {
                self.playback.set_speed(selected_speed, cur_pts);
            }

            if ui
                .add_enabled(enabled, egui::Button::new("Frame >"))
                .on_hover_text("Step forward 1 frame (Right Arrow)")
                .clicked()
            {
                self.playback.pause();
                self.project.step_forward(1);
            }
            if ui
                .add_enabled(enabled, egui::Button::new("Key >>"))
                .on_hover_text("Jump to next keyframe (Shift+Right / PageDown)")
                .clicked()
            {
                self.playback.pause();
                self.project.seek_next_keyframe();
            }
            if ui
                .add_enabled(enabled, egui::Button::new("End >|"))
                .on_hover_text("Jump to last frame (End)")
                .clicked()
            {
                self.playback.pause();
                self.project.seek_end();
            }

            ui.separator();

            if ui
                .add_enabled(enabled, egui::Button::new("[ Mark In"))
                .on_hover_text("Set selection start at current frame ( [ or I )")
                .clicked()
            {
                self.project.set_mark_in();
            }
            if ui
                .add_enabled(enabled, egui::Button::new("Mark Out ]"))
                .on_hover_text("Set selection end at current frame ( ] or O )")
                .clicked()
            {
                self.project.set_mark_out();
            }

            if ui
                .add_enabled(self.project.is_loaded(), egui::Button::new("✂ Split (S)"))
                .on_hover_text("Split the active segment at the playhead (S)")
                .clicked()
            {
                match self.project.split_at_current_frame() {
                    Ok(()) => self.set_status(
                        format!("Split segment at frame #{}", self.project.current_frame),
                        false,
                    ),
                    Err(e) => self.set_status(format!("Split: {e}"), true),
                }
            }

            let has_sel = self.project.selection_range().is_some();
            let del_btn_label = if has_sel {
                "✂ Delete Sel"
            } else {
                "✂ Delete Frame"
            };
            let del_btn_tip = if has_sel {
                "Delete selected range from timeline (Delete / Backspace)"
            } else {
                "Delete current frame at playhead from timeline (Delete / Backspace)"
            };
            if ui
                .add_enabled(self.project.is_loaded(), egui::Button::new(del_btn_label))
                .on_hover_text(del_btn_tip)
                .clicked()
            {
                self.delete_selection_or_current_frame();
            }
            if ui
                .add_enabled(has_sel, egui::Button::new("Crop Trim to Sel"))
                .on_hover_text("Keep only the selected range (Cmd/Ctrl+T)")
                .clicked()
            {
                if let Err(e) = self.project.trim_to_selection() {
                    self.set_status(e.to_string(), true);
                }
            }

            ui.separator();

            // Timeline Bookmarks / Markers (`M`)
            if ui
                .add_enabled(enabled && !self.project.markers.is_empty(), egui::Button::new("< M"))
                .on_hover_text("Jump to previous Timeline Marker")
                .clicked()
            {
                self.playback.pause();
                self.project.seek_prev_marker();
            }
            if ui
                .add_enabled(enabled, egui::Button::new("🔖 Mark (M)"))
                .on_hover_text("Toggle Timeline Marker / Bookmark at current frame (Shortcut: M)")
                .clicked()
            {
                self.project.toggle_marker_at_current();
            }
            if ui
                .add_enabled(enabled && !self.project.markers.is_empty(), egui::Button::new("M >"))
                .on_hover_text("Jump to next Timeline Marker")
                .clicked()
            {
                self.playback.pause();
                self.project.seek_next_marker();
            }

            ui.separator();

            // Timeline Zoom controls
            if ui
                .add_enabled(enabled && self.timeline_zoom > 1.01, egui::Button::new("1×"))
                .on_hover_text("Reset timeline zoom to full duration")
                .clicked()
            {
                self.timeline_zoom = 1.0;
                self.timeline_pan_center = 0.5;
            }
            if ui
                .add_enabled(enabled && self.timeline_zoom > 1.01, egui::Button::new("🔍-"))
                .on_hover_text("Zoom out timeline")
                .clicked()
            {
                self.timeline_zoom = (self.timeline_zoom * 0.5).max(1.0);
            }
            if ui
                .add_enabled(enabled && self.timeline_zoom < 64.0, egui::Button::new("🔍+"))
                .on_hover_text("Zoom in timeline around playhead")
                .clicked()
            {
                self.timeline_zoom = (self.timeline_zoom * 2.0).min(64.0);
                if total_frames > 0 {
                    self.timeline_pan_center =
                        (self.project.current_frame as f32 / total_frames as f32).clamp(0.0, 1.0);
                }
            }
            if ui
                .add_enabled(has_sel, egui::Button::new("🔍 [Sel]"))
                .on_hover_text("Zoom timeline to fit active selection")
                .clicked()
            {
                if let Some((s, e)) = self.project.selection_range() {
                    let sel_len = (e.saturating_sub(s)).max(2) as f32;
                    let tot = total_frames.max(2) as f32;
                    self.timeline_zoom = (tot / sel_len).clamp(1.0, 64.0);
                    self.timeline_pan_center = (((s + e) as f32 * 0.5) / tot).clamp(0.0, 1.0);
                }
            }

            ui.separator();
            ui.checkbox(&mut self.playback.loop_selection, "Loop Sel");
            ui.checkbox(&mut self.show_waveform, "Waveform");
            ui.checkbox(&mut self.show_bitrate_graph, "Bitrate");

            ui.separator();
            let mute_label = if self.audio_player.muted {
                "🔇 Muted"
            } else {
                "🔊 Audio"
            };
            if ui
                .selectable_label(!self.audio_player.muted, mute_label)
                .on_hover_text("Toggle live speaker audio during preview playback")
                .clicked()
            {
                self.audio_player.muted = !self.audio_player.muted;
            }
            ui.add(
                egui::Slider::new(&mut self.audio_player.volume, 0.0..=1.5)
                    .show_value(false)
                    .trailing_fill(true),
            )
            .on_hover_text(format!(
                "Preview Audio Volume: {:.0}%",
                self.audio_player.volume * 100.0
            ));

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .add_enabled(enabled, egui::Button::new("Go To..."))
                    .on_hover_text("Jump to exact frame number or timestamp (Cmd/Ctrl+G)")
                    .clicked()
                {
                    self.goto_frame_input = self.project.current_frame.to_string();
                    self.goto_time_input = self
                        .project
                        .resolve_frame(self.project.current_frame)
                        .map(|r| r.virtual_pts.format_hms_millis())
                        .unwrap_or_else(|| "00:00:00.000".into());
                    self.show_goto_dialog = true;
                }
            });
        });
    }

    fn render_status_bar(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 12.0;

            if let Some(resolved) = self.project.resolve_frame(self.project.current_frame) {
                let total_f = self.project.total_frames();
                let total_dur = self.project.total_duration();
                let ftype = if resolved.is_keyframe {
                    RichText::new("[K - Keyframe]")
                        .color(Color32::from_rgb(240, 185, 75))
                        .monospace()
                } else {
                    RichText::new("[Inter-frame]")
                        .color(Color32::from_rgb(145, 155, 170))
                        .monospace()
                };

                ui.label(
                    RichText::new(format!(
                        "Frame: {} / {}",
                        resolved.virtual_frame,
                        total_f.saturating_sub(1)
                    ))
                    .monospace()
                    .strong(),
                );
                ui.label(ftype);
                ui.separator();
                ui.label(
                    RichText::new(format!("Time: {} / {}", resolved.virtual_pts, total_dur))
                        .monospace(),
                );

                if let Some(src) = self.project.source_by_id(resolved.source_id) {
                    ui.separator();
                    let rate_mode = if src.timing.is_vfr { "VFR" } else { "CFR" };
                    ui.label(
                        RichText::new(format!(
                            "{}x{}  {} ({})  {:.3} fps ({})",
                            src.width,
                            src.height,
                            src.video_codec.to_uppercase(),
                            src.pixel_format,
                            src.timing.nominal_fps.as_f64(),
                            rate_mode
                        ))
                        .monospace(),
                    );
                }

                if let Some((sel_s, sel_e)) = self.project.selection_range() {
                    ui.separator();
                    let count = sel_e - sel_s;
                    let s_pts = self
                        .project
                        .resolve_frame(sel_s)
                        .map(|r| r.virtual_pts)
                        .unwrap_or(TimestampUs::ZERO);
                    let e_pts = self
                        .project
                        .resolve_frame(sel_e.saturating_sub(1))
                        .map(|r| TimestampUs(r.virtual_pts.0 + r.duration_us))
                        .unwrap_or(TimestampUs::ZERO);
                    let sel_dur = TimestampUs((e_pts.0 - s_pts.0).max(0));
                    ui.label(
                        RichText::new(format!(
                            "Sel: {}..{} ({}f, {})",
                            sel_s,
                            sel_e - 1,
                            count,
                            sel_dur
                        ))
                        .color(Color32::from_rgb(100, 195, 255))
                        .monospace(),
                    );
                }
            } else {
                ui.label(RichText::new("Ready — No media loaded").weak());
            }

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if let Some((msg, is_err)) = &self.status_banner {
                    let color = if *is_err {
                        Color32::from_rgb(255, 110, 110)
                    } else {
                        Color32::from_rgb(140, 210, 160)
                    };
                    ui.label(RichText::new(msg).color(color).size(11.5));
                }
            });
        });
    }

    fn render_right_sidebar(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.selectable_value(
                &mut self.active_sidebar_tab,
                RightSidebarTab::Streams,
                "Streams & Audio",
            );
            ui.selectable_value(
                &mut self.active_sidebar_tab,
                RightSidebarTab::Filters,
                "Filters",
            );
            ui.selectable_value(
                &mut self.active_sidebar_tab,
                RightSidebarTab::Export,
                "Export",
            );
            ui.selectable_value(
                &mut self.active_sidebar_tab,
                RightSidebarTab::Batch,
                "Batch",
            );
            ui.selectable_value(
                &mut self.active_sidebar_tab,
                RightSidebarTab::Edl,
                "EDL",
            );
        });
        ui.separator();

        egui::ScrollArea::vertical().show(ui, |ui| match self.active_sidebar_tab {
            RightSidebarTab::Streams => self.render_streams_panel(ui),
            RightSidebarTab::Filters => self.render_filters_panel(ui),
            RightSidebarTab::Export => self.render_export_panel(ui),
            RightSidebarTab::Batch => self.render_batch_panel(ui),
            RightSidebarTab::Edl => self.render_edl_panel(ui),
        });
    }

    fn render_streams_panel(&mut self, ui: &mut Ui) {
        let Some(primary) = self.project.primary_source().cloned() else {
            ui.label("Open a video file to inspect container, video, audio, and subtitle streams.");
            return;
        };

        ui.heading("Container & Video Stream");
        egui::Grid::new("video_meta_grid")
            .num_columns(2)
            .spacing([12.0, 4.0])
            .striped(true)
            .show(ui, |ui| {
                ui.label("File:");
                ui.label(
                    primary
                        .path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or(""),
                );
                ui.end_row();

                ui.label("Container:");
                ui.label(&primary.container_format);
                ui.end_row();

                ui.label("File Size:");
                ui.label(format!(
                    "{:.2} MB",
                    primary.file_size_bytes as f64 / (1024.0 * 1024.0)
                ));
                ui.end_row();

                ui.label("Video Codec:");
                ui.label(format!(
                    "{} (stream #{})",
                    primary.video_codec, primary.video_stream_index
                ));
                ui.end_row();

                ui.label("Resolution:");
                ui.label(format!(
                    "{} x {} ({})",
                    primary.width, primary.height, primary.pixel_format
                ));
                ui.end_row();

                ui.label("Frame Rate:");
                ui.label(format!(
                    "{} ({})",
                    primary.timing.nominal_fps,
                    if primary.timing.is_vfr { "VFR" } else { "CFR" }
                ));
                ui.end_row();

                ui.label("Time Base:");
                ui.label(primary.timing.time_base.to_string());
                ui.end_row();

                ui.label("Total Frames:");
                ui.label(format!(
                    "{} ({} keyframes)",
                    primary.timing.total_frames(),
                    primary.timing.keyframe_count()
                ));
                ui.end_row();

                if let Some(gop) = self.project.gop_and_bitrate_stats() {
                    ui.label("GOP Structure:");
                    ui.label(format!(
                        "Avg {:.1} f (min {}, max {})  |  {} keyframe(s)",
                        gop.avg_gop_frames, gop.min_gop_frames, gop.max_gop_frames, gop.keyframe_count
                    ));
                    ui.end_row();

                    if gop.known_packet_frames > 0 {
                        ui.label("Stream Bitrate:");
                        ui.label(format!(
                            "Avg {:.0} kbps  |  Peak {:.0} kbps (max pkt {:.1} KB)",
                            gop.avg_kbps,
                            gop.peak_kbps,
                            gop.peak_packet_bytes as f32 / 1024.0
                        ));
                        ui.end_row();
                    }
                }
            });

        ui.add_space(12.0);
        ui.heading("Audio Tracks & Encoding");
        self.render_audio_encoding_section(ui, "streams_tab");

        ui.add_space(12.0);
        ui.heading("Subtitle Tracks");
        if self.project.subtitle_configs.is_empty() {
            ui.label(RichText::new("No subtitle streams present in source.").weak());
        } else {
            for sub in &mut self.project.subtitle_configs {
                ui.checkbox(
                    &mut sub.enabled,
                    format!(
                        "Stream #{} — {} ({})",
                        sub.info.stream_index,
                        sub.info.codec_name,
                        sub.info.language.as_deref().unwrap_or("und")
                    ),
                );
            }
        }

        ui.add_space(12.0);
        ui.separator();
        ui.heading("Compression Quality Analyzer (SSIM / PSNR)");
        ui.label(
            RichText::new(
                "Compare an exported video against this source clip to measure SSIM and PSNR.",
            )
            .size(11.5)
            .weak(),
        );
        ui.horizontal_wrapped(|ui| {
            if ui.button("📂 Choose Exported File...").clicked() {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Video Files", &["mp4", "mkv", "mov", "avi", "webm"])
                    .pick_file()
                {
                    self.quality_compare_path = Some(path);
                    self.quality_report = None;
                }
            }
            if let Some(cmp) = &self.quality_compare_path {
                let name = cmp
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("exported");
                ui.label(RichText::new(name).monospace().size(11.0));
            }
        });
        ui.horizontal(|ui| {
            let can_measure = !self.is_measuring_quality && self.quality_compare_path.is_some();
            if ui
                .add_enabled(can_measure, egui::Button::new("📊 Measure SSIM & PSNR"))
                .clicked()
            {
                if let (Some(bins), Some(cmp_path)) =
                    (self.binaries.clone(), self.quality_compare_path.clone())
                {
                    let ref_path = primary.path.clone();
                    let (tx, rx) = mpsc::channel();
                    self.quality_rx = Some(rx);
                    self.is_measuring_quality = true;
                    self.set_status("Measuring SSIM & PSNR against source...", false);
                    thread::Builder::new()
                        .name("cutdub-quality-analyzer".into())
                        .spawn(move || {
                            let res = measure_video_quality(&bins, &cmp_path, &ref_path, Some(60.0))
                                .map_err(|e| e.to_string());
                            let _ = tx.send(res);
                        })
                        .ok();
                }
            }
            if self.is_measuring_quality {
                ui.spinner();
                ui.label("Analyzing...");
            }
        });
        if let Some(rep) = &self.quality_report {
            ui.group(|ui| {
                if let Some(ssim) = rep.ssim_all {
                    let db_txt = rep
                        .ssim_db
                        .map(|d| format!(" ({d:.2} dB)"))
                        .unwrap_or_default();
                    ui.label(
                        RichText::new(format!("SSIM All: {ssim:.5}{db_txt}"))
                            .monospace()
                            .strong()
                            .color(Color32::from_rgb(115, 225, 165)),
                    );
                }
                if let Some(psnr) = rep.psnr_avg {
                    let y_txt = rep
                        .psnr_y
                        .map(|y| format!("  |  Y: {y:.2} dB"))
                        .unwrap_or_default();
                    ui.label(
                        RichText::new(format!("PSNR Avg: {psnr:.2} dB{y_txt}"))
                            .monospace()
                            .color(Color32::from_rgb(135, 200, 250)),
                    );
                }
            });
        }
    }

    fn render_filters_panel(&mut self, ui: &mut Ui) {
        ui.heading("Video Filter Pipeline");
        ui.label(
            RichText::new(
                "Filters execute in top-to-bottom order. Output preview updates in real time.",
            )
            .size(12.0)
            .weak(),
        );

        let (src_w, src_h) = self
            .project
            .primary_source()
            .map(|s| (s.width, s.height))
            .unwrap_or((1920, 1080));

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.menu_button("➕ Add Video Filter...", |ui| {
                if ui.button("Crop (Margins / Aspect Presets)").clicked() {
                    self.filters.add(FilterKind::Crop {
                        left: 0,
                        top: 0,
                        right: 0,
                        bottom: 0,
                    });
                    self.export_settings.processing_mode = VideoProcessingMode::FullProcessing;
                    ui.close_menu();
                }
                if ui
                    .button("Resize / Scale (Lanczos / AI Super Resolution)")
                    .clicked()
                {
                    self.filters.add(FilterKind::new_resize(
                        src_w,
                        src_h,
                        ScalingAlgorithm::Lanczos,
                    ));
                    self.export_settings.processing_mode = VideoProcessingMode::FullProcessing;
                    ui.close_menu();
                }
                if ui
                    .button("Rotate (90° / 180° / 270° / Fine Angle)")
                    .clicked()
                {
                    self.filters.add(FilterKind::Rotate {
                        angle: RotationAngle::Rotate90Cw,
                        custom_degrees: 0.0,
                        bilinear: true,
                    });
                    self.export_settings.processing_mode = VideoProcessingMode::FullProcessing;
                    ui.close_menu();
                }
                if ui.button("Flip / Mirror").clicked() {
                    self.filters.add(FilterKind::Flip {
                        horizontal: true,
                        vertical: false,
                    });
                    self.export_settings.processing_mode = VideoProcessingMode::FullProcessing;
                    ui.close_menu();
                }
                if ui.button("Brightness, Contrast & Gamma").clicked() {
                    self.filters.add(FilterKind::BrightnessContrast {
                        brightness: 0.0,
                        contrast: 1.0,
                        gamma: 1.0,
                    });
                    self.export_settings.processing_mode = VideoProcessingMode::FullProcessing;
                    ui.close_menu();
                }
                if ui
                    .button("Colour & White Balance (Sat / Temp / AI)")
                    .clicked()
                {
                    self.filters.add(FilterKind::ColorAdjust {
                        saturation: 1.0,
                        gamma: 1.0,
                        hue_degrees: 0.0,
                        temperature: 0.0,
                        r_offset: 0.0,
                        g_offset: 0.0,
                        b_offset: 0.0,
                        ai_low_light: false,
                        ai_low_light_strength: 1.0,
                        ai_colorize: false,
                        ai_colorize_strength: 1.0,
                    });
                    self.export_settings.processing_mode = VideoProcessingMode::FullProcessing;
                    ui.close_menu();
                }
                if ui.button("Deinterlace (BWDIF / YADIF)").clicked() {
                    self.filters.add(FilterKind::Deinterlace {
                        mode: DeinterlaceMode::SendFrame,
                        engine: DeinterlaceEngine::Bwdif,
                        parity: FieldParity::Auto,
                    });
                    self.export_settings.processing_mode = VideoProcessingMode::FullProcessing;
                    ui.close_menu();
                }
                if ui.button("Sharpen (Unsharp / CAS / AI Deblur)").clicked() {
                    self.filters.add(FilterKind::Sharpen {
                        amount: 1.0,
                        mode: SharpenMode::UnsharpMask,
                        radius: 5,
                        chroma_amount: 0.0,
                    });
                    self.export_settings.processing_mode = VideoProcessingMode::FullProcessing;
                    ui.close_menu();
                }
                if ui.button("Denoise (hqdn3d / atadenoise / AI Neural)").clicked() {
                    self.filters.add(FilterKind::Denoise {
                        luma_spatial: 4.0,
                        chroma_spatial: 3.0,
                        luma_temporal: 6.0,
                        chroma_temporal: 4.5,
                        mode: DenoiseMode::Hqdn3d,
                        ai_level: 1,
                    });
                    self.export_settings.processing_mode = VideoProcessingMode::FullProcessing;
                    ui.close_menu();
                }
                if ui.button("Lens Vignette").clicked() {
                    self.filters.add(FilterKind::Vignette {
                        angle_rad: 0.45,
                        backward: false,
                    });
                    self.export_settings.processing_mode = VideoProcessingMode::FullProcessing;
                    ui.close_menu();
                }
                if ui
                    .button("Temporal Speed & Framerate (setpts / fps)")
                    .clicked()
                {
                    self.filters.add(FilterKind::TemporalSpeed {
                        speed_factor: 1.0,
                        target_fps: None,
                    });
                    self.export_settings.processing_mode = VideoProcessingMode::FullProcessing;
                    ui.close_menu();
                }
                if ui.button("Grayscale (Monochrome)").clicked() {
                    self.filters.add(FilterKind::Grayscale);
                    self.export_settings.processing_mode = VideoProcessingMode::FullProcessing;
                    ui.close_menu();
                }
                ui.separator();
                ui.label(
                    RichText::new("Classic VirtualDub Filters")
                        .size(11.0)
                        .weak(),
                );
                if ui.button("Levels (Input / Gamma / Output Range)").clicked() {
                    self.filters.add(FilterKind::Levels {
                        input_black: 0,
                        input_white: 255,
                        gamma: 1.0,
                        output_black: 0,
                        output_white: 255,
                        luma_only: false,
                    });
                    self.export_settings.processing_mode = VideoProcessingMode::FullProcessing;
                    ui.close_menu();
                }
                if ui.button("HSV Adjust (Hue / Saturation / Value)").clicked() {
                    self.filters.add(FilterKind::HsvAdjust {
                        hue_degrees: 0.0,
                        saturation: 1.0,
                        value: 1.0,
                    });
                    self.export_settings.processing_mode = VideoProcessingMode::FullProcessing;
                    ui.close_menu();
                }
                if ui.button("Blur / Gaussian Blur").clicked() {
                    self.filters.add(FilterKind::Blur {
                        sigma: 2.0,
                        steps: 2,
                    });
                    self.export_settings.processing_mode = VideoProcessingMode::FullProcessing;
                    ui.close_menu();
                }
                if ui.button("Invert / Negate Channels").clicked() {
                    self.filters.add(FilterKind::Invert {
                        invert_r: true,
                        invert_g: true,
                        invert_b: true,
                    });
                    self.export_settings.processing_mode = VideoProcessingMode::FullProcessing;
                    ui.close_menu();
                }
                if ui.button("Threshold (1-Bit Binary Luma)").clicked() {
                    self.filters.add(FilterKind::Threshold { level: 128 });
                    self.export_settings.processing_mode = VideoProcessingMode::FullProcessing;
                    ui.close_menu();
                }
                if ui
                    .button("Emboss & Edge Matrix (3×3 Convolution)")
                    .clicked()
                {
                    self.filters.add(FilterKind::EmbossEdge {
                        preset: ConvolutionPreset::Emboss,
                        strength: 1.0,
                    });
                    self.export_settings.processing_mode = VideoProcessingMode::FullProcessing;
                    ui.close_menu();
                }
                if ui.button("2:1 Reduction (Half-Size Downsample)").clicked() {
                    self.filters
                        .add(FilterKind::TwoToOneReduction { high_quality: true });
                    self.export_settings.processing_mode = VideoProcessingMode::FullProcessing;
                    ui.close_menu();
                }
                if ui.button("Border / Letterbox / Canvas Pad").clicked() {
                    self.filters.add(FilterKind::BorderFill {
                        left: 0,
                        top: 40,
                        right: 0,
                        bottom: 40,
                        color_rgb: [0, 0, 0],
                        expand_canvas: false,
                    });
                    self.export_settings.processing_mode = VideoProcessingMode::FullProcessing;
                    ui.close_menu();
                }
                if ui.button("Field Swap (Swap Even/Odd Scanlines)").clicked() {
                    self.filters.add(FilterKind::FieldSwap);
                    self.export_settings.processing_mode = VideoProcessingMode::FullProcessing;
                    ui.close_menu();
                }
                ui.separator();
                ui.label(RichText::new("Overlays & Subtitles").size(11.0).weak());
                if ui
                    .button("Text / Timecode / Frame Counter Overlay")
                    .clicked()
                {
                    self.filters.add(FilterKind::TextOverlay {
                        text: String::new(),
                        show_timecode: true,
                        show_frame_number: true,
                        position: OverlayPosition::BottomLeft,
                        font_size: 28,
                        box_opacity: 0.55,
                    });
                    self.export_settings.processing_mode = VideoProcessingMode::FullProcessing;
                    ui.close_menu();
                }
                if ui.button("Subtitle Burn-In (.srt / .ass / .vtt)").clicked() {
                    self.filters.add(FilterKind::SubtitleBurnIn {
                        subtitle_path: String::new(),
                        font_size: 24,
                    });
                    self.export_settings.processing_mode = VideoProcessingMode::FullProcessing;
                    ui.close_menu();
                }
                ui.separator();
                ui.label(RichText::new("Watermark, Color Grade & Stabilizer").size(11.0).weak());
                if ui
                    .button("DeLogo / Watermark Remover (Interactive Box)")
                    .clicked()
                {
                    let (sw, sh) = self
                        .project
                        .primary_source()
                        .map(|s| (s.width, s.height))
                        .unwrap_or((1280, 720));
                    let bw = (sw / 6).clamp(32, 320);
                    let bh = (sh / 10).clamp(24, 160);
                    let bx = (sw / 16).max(8);
                    let by = (sh / 16).max(8);
                    self.filters.add(FilterKind::Delogo {
                        x: bx,
                        y: by,
                        width: bw,
                        height: bh,
                        show_border: false,
                        use_ai_inpaint: false,
                    });
                    self.export_settings.processing_mode = VideoProcessingMode::FullProcessing;
                    ui.close_menu();
                }
                if ui.button("Logo / Image Watermark (.png / .jpg)").clicked() {
                    self.filters.add(FilterKind::LogoOverlay {
                        image_path: String::new(),
                        x: 24,
                        y: 24,
                        scale_pct: 100.0,
                        opacity: 0.85,
                        position: OverlayPosition::BottomRight,
                    });
                    self.export_settings.processing_mode = VideoProcessingMode::FullProcessing;
                    ui.close_menu();
                }
                if ui.button("3D LUT Color Grade (.cube)").clicked() {
                    self.filters.add(FilterKind::Lut3d {
                        lut_path: String::new(),
                    });
                    self.export_settings.processing_mode = VideoProcessingMode::FullProcessing;
                    ui.close_menu();
                }
                if ui.button("Stabilize Video (Deshake)").clicked() {
                    self.filters.add(FilterKind::Deshake {
                        rx: 16,
                        ry: 16,
                        edge_mirror: true,
                        blocksize: 8,
                    });
                    self.export_settings.processing_mode = VideoProcessingMode::FullProcessing;
                    ui.close_menu();
                }
                if ui.button("Pro Stabilizer (VidStab 2-Pass)").clicked() {
                    self.filters.add(FilterKind::Vidstab {
                        shakiness: 5,
                        accuracy: 15,
                        smoothing: 15,
                        zoom: 0.0,
                        tripod: false,
                    });
                    self.export_settings.processing_mode = VideoProcessingMode::FullProcessing;
                    ui.close_menu();
                }
            });

            if !self.filters.filters.is_empty() {
                if ui
                    .small_button("Collapse All")
                    .on_hover_text("Collapse all filters to compact headers")
                    .clicked()
                {
                    for f in &mut self.filters.filters {
                        f.is_open = false;
                    }
                }
                if ui
                    .small_button("Expand All")
                    .on_hover_text("Expand all filter settings")
                    .clicked()
                {
                    for f in &mut self.filters.filters {
                        f.is_open = true;
                    }
                }
            }
        });

        ui.add_space(8.0);
        let mut action_up = None;
        let mut action_down = None;
        let mut action_remove = None;
        let filter_len = self.filters.filters.len();

        // Precompute input dimensions for each filter stage so Resize/Crop know their exact input aspect ratio
        let stage_dims: Vec<(u32, u32)> = (0..filter_len)
            .map(|i| self.filters.input_dimensions_at(i, src_w, src_h))
            .collect();
        let cur_vf = self.project.current_frame;
        let max_vf = self.project.total_frames().saturating_sub(1);
        let sel_range = self.project.selection_range();
        let has_realesrgan = self
            .binaries
            .as_ref()
            .is_some_and(|b| b.realesrgan_path.is_some());
        let esrgan_update_available = self
            .tool_updates
            .iter()
            .any(|i| i.tool == ManagedTool::RealEsrgan && i.update_available);
        let has_waifu2x = self
            .binaries
            .as_ref()
            .is_some_and(|b| b.waifu2x_path.is_some());
        let has_lama_model = self
            .binaries
            .as_ref()
            .is_some_and(|b| b.lama_model_path.is_some());
        let has_zero_dce_model = self
            .binaries
            .as_ref()
            .is_some_and(|b| b.zero_dce_model_path.is_some());
        let has_ddcolor_model = self
            .binaries
            .as_ref()
            .is_some_and(|b| b.ddcolor_model_path.is_some());
        let has_nafnet_model = self
            .binaries
            .as_ref()
            .is_some_and(|b| b.nafnet_model_path.is_some());
        let waifu2x_update_available = self
            .tool_updates
            .iter()
            .any(|i| i.tool == ManagedTool::Waifu2x && i.update_available);
        let lama_update_available = self
            .tool_updates
            .iter()
            .any(|i| i.tool == ManagedTool::LamaInpaint && i.update_available);
        let zero_dce_update_available = self
            .tool_updates
            .iter()
            .any(|i| i.tool == ManagedTool::ZeroDceLowLight && i.update_available);
        let ddcolor_update_available = self
            .tool_updates
            .iter()
            .any(|i| i.tool == ManagedTool::DdColor && i.update_available);
        let nafnet_update_available = self
            .tool_updates
            .iter()
            .any(|i| i.tool == ManagedTool::NafnetDeblur && i.update_available);
        let dl_busy = self.tool_download.is_some();
        let active_dl_status = self.tool_download_status.clone();
        let ai_sr_preview_busy = self.ai_preview_in_flight.is_some();
        let project_loaded = self.project.is_loaded();
        let mut request_esrgan_dl = false;
        let mut cancel_esrgan_dl = false;
        let mut locate_esrgan = false;
        let mut request_waifu2x_dl = false;
        let mut cancel_waifu2x_dl = false;
        let mut locate_waifu2x = false;
        let mut request_onnx_dl: Option<ManagedTool> = None;
        let mut cancel_onnx_dl = false;
        let mut trigger_ai_sr_preview = false;
        let mut trigger_ai_denoise_preview = false;
        let mut trigger_onnx_preview = false;

        for (idx, instance) in self.filters.filters.iter_mut().enumerate() {
            let (in_w, in_h) = stage_dims.get(idx).copied().unwrap_or((src_w, src_h));
            let active_at_cur = instance.is_active_at_frame(cur_vf);
            let range_badge = instance.range_badge();
            ui.group(|ui| {
                ui.horizontal(|ui| {
                    ui.checkbox(&mut instance.enabled, "");

                    let arrow_text = if instance.is_open { "▼" } else { "▶" };
                    let arrow_tooltip = if instance.is_open {
                        "Collapse filter"
                    } else {
                        "Expand filter"
                    };
                    if ui.small_button(arrow_text).on_hover_text(arrow_tooltip).clicked() {
                        instance.is_open = !instance.is_open;
                    }

                    let title_text = RichText::new(instance.kind.title())
                        .strong()
                        .color(if instance.enabled {
                            ui.visuals().text_color()
                        } else {
                            ui.visuals().weak_text_color()
                        });
                    let title_resp = ui.add(egui::Label::new(title_text).sense(egui::Sense::click()));
                    if title_resp
                        .on_hover_text(if instance.is_open {
                            "Click to collapse"
                        } else {
                            "Click to expand"
                        })
                        .clicked()
                    {
                        instance.is_open = !instance.is_open;
                    }

                    if let Some(badge) = &range_badge {
                        let (lbl, col) = if !instance.enabled {
                            (format!("[{badge}]"), ui.visuals().weak_text_color())
                        } else if active_at_cur {
                            (format!("[{badge}]"), Color32::from_rgb(95, 225, 210))
                        } else {
                            (format!("[{badge} • off]"), Color32::from_rgb(215, 165, 95))
                        };
                        ui.label(RichText::new(lbl).monospace().size(10.5).color(col));
                    }

                    if !instance.is_open {
                        let summary = instance.kind.summary();
                        let summary_resp = ui.add(
                            egui::Label::new(
                                RichText::new(format!("— {summary}"))
                                    .size(11.5)
                                    .color(ui.visuals().weak_text_color()),
                            )
                            .sense(egui::Sense::click())
                            .truncate(),
                        );
                        if summary_resp.on_hover_text("Click to expand").clicked() {
                            instance.is_open = true;
                        }
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.small_button("✖").on_hover_text("Remove filter").clicked() {
                            action_remove = Some(idx);
                        }
                        if ui
                            .add_enabled(idx + 1 < filter_len, egui::Button::new("⬇").small())
                            .on_hover_text("Move filter down")
                            .clicked()
                        {
                            action_down = Some(idx);
                        }
                        if ui
                            .add_enabled(idx > 0, egui::Button::new("⬆").small())
                            .on_hover_text("Move filter up")
                            .clicked()
                        {
                            action_up = Some(idx);
                        }
                    });
                });

                if instance.is_open {
                    ui.add_space(3.0);
                    if instance.kind.supports_frame_range() {
                        ui.horizontal(|ui| {
                            let mut has_range =
                                instance.start_frame.is_some() || instance.end_frame.is_some();
                            if ui
                                .checkbox(&mut has_range, "Active Frame Range")
                                .on_hover_text(
                                    "Restrict this filter to apply only during a specific frame window",
                                )
                                .changed()
                            {
                                if has_range {
                                    if let Some((ss, se)) = sel_range {
                                        instance.start_frame = Some(ss);
                                        instance.end_frame = Some(se.saturating_sub(1));
                                    } else {
                                        instance.start_frame = Some(cur_vf);
                                        instance.end_frame = Some((cur_vf + 60).min(max_vf));
                                    }
                                } else {
                                    instance.start_frame = None;
                                    instance.end_frame = None;
                                }
                            }
                        });
                        if instance.start_frame.is_some() || instance.end_frame.is_some() {
                            ui.horizontal_wrapped(|ui| {
                                let mut s_val = instance.start_frame.unwrap_or(0).min(max_vf);
                                let mut e_val = instance.end_frame.unwrap_or(max_vf).min(max_vf);
                                ui.label("Start:");
                                if ui
                                    .add(egui::DragValue::new(&mut s_val).range(0..=max_vf).speed(1))
                                    .changed()
                                {
                                    instance.start_frame = Some(s_val);
                                }
                                if ui.small_button("[Set").on_hover_text("Set start to playhead").clicked() {
                                    instance.start_frame = Some(cur_vf.min(max_vf));
                                }
                                ui.label("End:");
                                if ui
                                    .add(egui::DragValue::new(&mut e_val).range(0..=max_vf).speed(1))
                                    .changed()
                                {
                                    instance.end_frame = Some(e_val);
                                }
                                if ui.small_button("Set]").on_hover_text("Set end to playhead").clicked() {
                                    instance.end_frame = Some(cur_vf.min(max_vf));
                                }
                                if let Some((ss, se)) = sel_range {
                                    if ui
                                        .small_button("Use Sel")
                                        .on_hover_text("Copy active timeline selection [In..Out]")
                                        .clicked()
                                    {
                                        instance.start_frame = Some(ss);
                                        instance.end_frame = Some(se.saturating_sub(1));
                                    }
                                }
                                if ui
                                    .small_button("Full")
                                    .on_hover_text("Apply filter to the entire clip")
                                    .clicked()
                                {
                                    instance.start_frame = None;
                                    instance.end_frame = None;
                                }
                            });
                        }
                    } else {
                        ui.label(
                            RichText::new("Full clip only (geometry / timing filter)")
                                .size(10.5)
                                .weak(),
                        );
                    }
                    ui.separator();
                    match &mut instance.kind {
                    FilterKind::Crop {
                        left,
                        top,
                        right,
                        bottom,
                    } => {
                        ui.horizontal(|ui| {
                            ui.label("Left:");
                            ui.add(egui::DragValue::new(left).range(0..=in_w / 2).speed(2));
                            ui.label("Right:");
                            ui.add(egui::DragValue::new(right).range(0..=in_w / 2).speed(2));
                        });
                        ui.horizontal(|ui| {
                            ui.label("Top:");
                            ui.add(egui::DragValue::new(top).range(0..=in_h / 2).speed(2));
                            ui.label("Bottom:");
                            ui.add(egui::DragValue::new(bottom).range(0..=in_h / 2).speed(2));
                        });
                        let cropped_w = in_w.saturating_sub(*left + *right).max(2) & !1;
                        let cropped_h = in_h.saturating_sub(*top + *bottom).max(2) & !1;
                        ui.label(
                            RichText::new(format!(
                                "Cropped Output: {cropped_w} × {cropped_h} (from {in_w} × {in_h})"
                            ))
                            .monospace()
                            .size(11.0)
                            .weak(),
                        );
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new("Aspect Crop:").size(11.0).weak());
                            for (label, num, den) in [
                                ("16:9", 16u32, 9u32),
                                ("9:16", 9, 16),
                                ("4:3", 4, 3),
                                ("1:1", 1, 1),
                                ("2.35:1", 235, 100),
                            ] {
                                if ui.small_button(label).clicked() {
                                    let target_aspect = num as f64 / den as f64;
                                    let cur_aspect = in_w as f64 / in_h.max(1) as f64;
                                    if cur_aspect > target_aspect {
                                        let keep_w = ((in_h as f64 * target_aspect).round() as u32)
                                            .min(in_w)
                                            & !1;
                                        let margin = (in_w.saturating_sub(keep_w)) / 2;
                                        *left = margin & !1;
                                        *right = margin & !1;
                                        *top = 0;
                                        *bottom = 0;
                                    } else {
                                        let keep_h = ((in_w as f64 / target_aspect).round() as u32)
                                            .min(in_h)
                                            & !1;
                                        let margin = (in_h.saturating_sub(keep_h)) / 2;
                                        *top = margin & !1;
                                        *bottom = margin & !1;
                                        *left = 0;
                                        *right = 0;
                                    }
                                }
                            }
                            if ui.small_button("Center").clicked() {
                                let sum_x = *left + *right;
                                let sum_y = *top + *bottom;
                                *left = (sum_x / 2) & !1;
                                *right = (sum_x / 2) & !1;
                                *top = (sum_y / 2) & !1;
                                *bottom = (sum_y / 2) & !1;
                            }
                            if ui.small_button("Reset").clicked() {
                                *left = 0;
                                *top = 0;
                                *right = 0;
                                *bottom = 0;
                            }
                        });
                    }
                    FilterKind::Resize {
                        width,
                        height,
                        algorithm,
                        spec_mode,
                        scale_percent,
                        aspect_mode,
                    } => {
                        ui.horizontal(|ui| {
                            ui.selectable_value(
                                spec_mode,
                                ResizeSpecMode::Dimensions,
                                "Dimensions (W × H)",
                            );
                            ui.selectable_value(
                                spec_mode,
                                ResizeSpecMode::Percentage,
                                "Percentage (%)",
                            );
                        });

                        match *spec_mode {
                            ResizeSpecMode::Percentage => {
                                ui.add(
                                    egui::Slider::new(scale_percent, 10.0..=400.0)
                                        .suffix("%")
                                        .text("Scale"),
                                );
                                ui.horizontal_wrapped(|ui| {
                                    for (lbl, pct) in [
                                        ("25%", 25.0f32),
                                        ("50%", 50.0),
                                        ("75%", 75.0),
                                        ("100%", 100.0),
                                        ("150%", 150.0),
                                        ("200% (2×)", 200.0),
                                        ("300% (3×)", 300.0),
                                        ("400% (4×)", 400.0),
                                    ] {
                                        if ui.small_button(lbl).clicked() {
                                            *scale_percent = pct;
                                        }
                                    }
                                });
                                let (eff_w, eff_h) = FilterKind::compute_resize_dimensions(
                                    in_w,
                                    in_h,
                                    *width,
                                    *height,
                                    *spec_mode,
                                    *scale_percent,
                                    *aspect_mode,
                                );
                                *width = eff_w;
                                *height = eff_h;
                                ui.label(
                                    RichText::new(format!(
                                        "Target Size: {eff_w} × {eff_h} (from {in_w} × {in_h})"
                                    ))
                                    .monospace()
                                    .size(11.0)
                                    .color(Color32::from_rgb(130, 210, 155)),
                                );
                            }
                            ResizeSpecMode::Dimensions => {
                                egui::ComboBox::from_id_salt(format!("aspect_mode_{}", instance.id))
                                    .selected_text(aspect_mode.label())
                                    .show_ui(ui, |ui| {
                                        for m in AspectRatioMode::ALL {
                                            ui.selectable_value(aspect_mode, m, m.label());
                                        }
                                    });

                                let prev_w = *width;
                                let prev_h = *height;
                                let aspect = in_w.max(1) as f64 / in_h.max(1) as f64;

                                ui.horizontal(|ui| {
                                    ui.label("W:");
                                    let w_changed = ui
                                        .add(
                                            egui::DragValue::new(width)
                                                .range(16..=7680)
                                                .speed(2)
                                                .suffix(" px"),
                                        )
                                        .changed();
                                    ui.label("H:");
                                    let h_changed = ui
                                        .add(
                                            egui::DragValue::new(height)
                                                .range(16..=4320)
                                                .speed(2)
                                                .suffix(" px"),
                                        )
                                        .changed();

                                    if *aspect_mode == AspectRatioMode::KeepAspect {
                                        if w_changed && *width != prev_w {
                                            *height = (((*width as f64) / aspect).round() as u32)
                                                .clamp(16, 4320)
                                                & !1;
                                        } else if h_changed && *height != prev_h {
                                            *width = (((*height as f64) * aspect).round() as u32)
                                                .clamp(16, 7680)
                                                & !1;
                                        }
                                    }
                                });

                                ui.horizontal_wrapped(|ui| {
                                    ui.label(RichText::new("Presets:").size(11.0).weak());
                                    for (label, pw, ph) in [
                                        ("4K", 3840u32, 2160u32),
                                        ("1440p", 2560, 1440),
                                        ("1080p", 1920, 1080),
                                        ("720p", 1280, 720),
                                        ("480p", 854, 480),
                                        ("9:16", 1080, 1920),
                                        ("1:1", 1080, 1080),
                                    ] {
                                        if ui.small_button(label).clicked() {
                                            if *aspect_mode == AspectRatioMode::KeepAspect {
                                                let (cw, ch) =
                                                    FilterKind::compute_resize_dimensions(
                                                        in_w,
                                                        in_h,
                                                        pw,
                                                        ph,
                                                        ResizeSpecMode::Dimensions,
                                                        100.0,
                                                        AspectRatioMode::KeepAspect,
                                                    );
                                                *width = cw;
                                                *height = ch;
                                            } else {
                                                *width = pw;
                                                *height = ph;
                                            }
                                        }
                                    }
                                    if ui.small_button("Source").clicked() {
                                        *width = in_w;
                                        *height = in_h;
                                    }
                                });
                            }
                        }

                        egui::ComboBox::from_id_salt(format!("scale_alg_{}", instance.id))
                            .selected_text(format!("Filter: {}", algorithm.label()))
                            .show_ui(ui, |ui| {
                                for alg in ScalingAlgorithm::ALL {
                                    ui.selectable_value(algorithm, alg, alg.label());
                                }
                            });

                        if algorithm.is_ai_super_res() {
                            let (eff_w, eff_h) = FilterKind::compute_resize_dimensions(
                                in_w,
                                in_h,
                                *width,
                                *height,
                                *spec_mode,
                                *scale_percent,
                                *aspect_mode,
                            );
                            let native_scale =
                                algorithm.realesrgan_native_scale(in_w, in_h, eff_w, eff_h);
                            let model = algorithm
                                .realesrgan_model_name()
                                .unwrap_or("realesr-animevideov3");
                            ui.label(
                                RichText::new(format!(
                                    "Real-ESRGAN {model} ({native_scale}× neural GPU upscale -> {eff_w}×{eff_h})"
                                ))
                                .small()
                                .color(Color32::from_rgb(130, 210, 255)),
                            );
                            if has_realesrgan {
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(
                                        RichText::new("[Real-ESRGAN Ready]")
                                            .small()
                                            .color(Color32::from_rgb(110, 225, 145)),
                                    );
                                    if esrgan_update_available
                                        && ui
                                            .add_enabled(
                                                !dl_busy,
                                                egui::Button::new("Update AI").small(),
                                            )
                                            .clicked()
                                    {
                                        request_esrgan_dl = true;
                                    }
                                });
                                if project_loaded {
                                    if ai_sr_preview_busy {
                                        ui.horizontal(|ui| {
                                            ui.spinner();
                                            ui.label(
                                                RichText::new("Running AI Super Resolution preview…")
                                                    .small(),
                                            );
                                        });
                                    } else if ui
                                        .button("Preview AI Upscale on Current Frame")
                                        .clicked()
                                    {
                                        trigger_ai_sr_preview = true;
                                    }
                                }
                            } else {
                                ui.horizontal_wrapped(|ui| {
                                    if ui
                                        .add_enabled(
                                            !dl_busy,
                                            egui::Button::new(
                                                "Download Real-ESRGAN AI (~50 MB)…",
                                            )
                                            .small(),
                                        )
                                        .clicked()
                                    {
                                        request_esrgan_dl = true;
                                    }
                                    if ui.small_button("Locate…").clicked() {
                                        locate_esrgan = true;
                                    }
                                });
                            }
                            if render_tool_download_progress(
                                ui,
                                ManagedTool::RealEsrgan,
                                active_dl_status.as_ref(),
                            ) {
                                cancel_esrgan_dl = true;
                            }
                        }
                    }
                    FilterKind::Rotate {
                        angle,
                        custom_degrees,
                        bilinear,
                    } => {
                        for rot in [
                            RotationAngle::Rotate90Cw,
                            RotationAngle::Rotate180,
                            RotationAngle::Rotate270Cw,
                            RotationAngle::CustomDegrees,
                        ] {
                            ui.radio_value(angle, rot, rot.label());
                        }
                        if *angle == RotationAngle::CustomDegrees {
                            ui.horizontal(|ui| {
                                ui.add(
                                    egui::Slider::new(custom_degrees, -45.0..=45.0)
                                        .suffix("°")
                                        .text("Angle"),
                                );
                                if ui.small_button("0°").clicked() {
                                    *custom_degrees = 0.0;
                                }
                            });
                            ui.checkbox(bilinear, "Bilinear Sub-pixel Interpolation");
                        }
                    }
                    FilterKind::Flip {
                        horizontal,
                        vertical,
                    } => {
                        ui.checkbox(horizontal, "Flip Horizontally (Mirror)");
                        ui.checkbox(vertical, "Flip Vertically");
                    }
                    FilterKind::BrightnessContrast {
                        brightness,
                        contrast,
                        gamma,
                    } => {
                        ui.add(egui::Slider::new(brightness, -0.5..=0.5).text("Brightness"));
                        ui.add(egui::Slider::new(contrast, 0.2..=2.5).text("Contrast"));
                        ui.add(egui::Slider::new(gamma, 0.2..=3.0).text("Midtone Gamma"));
                        if ui.small_button("Reset").clicked() {
                            *brightness = 0.0;
                            *contrast = 1.0;
                            *gamma = 1.0;
                        }
                    }
                    FilterKind::ColorAdjust {
                        saturation,
                        gamma,
                        hue_degrees,
                        temperature,
                        r_offset,
                        g_offset,
                        b_offset,
                        ai_low_light,
                        ai_low_light_strength,
                        ai_colorize,
                        ai_colorize_strength,
                    } => {
                        ui.add(egui::Slider::new(saturation, 0.0..=3.0).text("Saturation"));
                        ui.add(egui::Slider::new(gamma, 0.2..=3.0).text("Gamma"));
                        ui.add(egui::Slider::new(hue_degrees, -180.0..=180.0).text("Hue (°)"));
                        ui.add(
                            egui::Slider::new(temperature, -1.0..=1.0)
                                .text("Temp (Cool <-> Warm)"),
                        );
                        ui.collapsing("RGB Channel Balance", |ui| {
                            ui.add(egui::Slider::new(r_offset, -0.5..=0.5).text("Red Offset"));
                            ui.add(egui::Slider::new(g_offset, -0.5..=0.5).text("Green Offset"));
                            ui.add(egui::Slider::new(b_offset, -0.5..=0.5).text("Blue Offset"));
                        });
                        if ui.small_button("Reset Colour").clicked() {
                            *saturation = 1.0;
                            *gamma = 1.0;
                            *hue_degrees = 0.0;
                            *temperature = 0.0;
                            *r_offset = 0.0;
                            *g_offset = 0.0;
                            *b_offset = 0.0;
                        }
                        ui.separator();
                        ui.label(
                            RichText::new("AI Color Enhancement (ONNX In-Process)")
                                .small()
                                .strong(),
                        );
                        ui.checkbox(ai_low_light, "AI Low-Light Recovery (Zero-DCE++)");
                        if *ai_low_light {
                            ui.add(
                                egui::Slider::new(ai_low_light_strength, 0.0..=1.0)
                                    .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                                    .text("Low-Light Strength"),
                            );
                            if has_zero_dce_model {
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(
                                        RichText::new("[Zero-DCE++ Ready]")
                                            .small()
                                            .color(Color32::from_rgb(110, 225, 145)),
                                    );
                                    if zero_dce_update_available
                                        && ui
                                            .add_enabled(
                                                !dl_busy,
                                                egui::Button::new("Update Model").small(),
                                            )
                                            .clicked()
                                    {
                                        request_onnx_dl = Some(ManagedTool::ZeroDceLowLight);
                                    }
                                });
                                if render_tool_download_progress(
                                    ui,
                                    ManagedTool::ZeroDceLowLight,
                                    active_dl_status.as_ref(),
                                ) {
                                    cancel_onnx_dl = true;
                                }
                            } else {
                                if ui
                                    .add_enabled(
                                        !dl_busy,
                                        egui::Button::new("Download Zero-DCE++ (~52 KB)").small(),
                                    )
                                    .clicked()
                                {
                                    request_onnx_dl = Some(ManagedTool::ZeroDceLowLight);
                                }
                                if render_tool_download_progress(
                                    ui,
                                    ManagedTool::ZeroDceLowLight,
                                    active_dl_status.as_ref(),
                                ) {
                                    cancel_onnx_dl = true;
                                }
                            }
                        }
                        ui.checkbox(ai_colorize, "AI B&W Colorization (DDColor)");
                        if *ai_colorize {
                            ui.add(
                                egui::Slider::new(ai_colorize_strength, 0.0..=1.0)
                                    .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                                    .text("Colorization Strength"),
                            );
                            if has_ddcolor_model {
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(
                                        RichText::new("[DDColor Ready]")
                                            .small()
                                            .color(Color32::from_rgb(110, 225, 145)),
                                    );
                                    if ddcolor_update_available
                                        && ui
                                            .add_enabled(
                                                !dl_busy,
                                                egui::Button::new("Update Model").small(),
                                            )
                                            .clicked()
                                    {
                                        request_onnx_dl = Some(ManagedTool::DdColor);
                                    }
                                });
                                if render_tool_download_progress(
                                    ui,
                                    ManagedTool::DdColor,
                                    active_dl_status.as_ref(),
                                ) {
                                    cancel_onnx_dl = true;
                                }
                            } else {
                                if ui
                                    .add_enabled(
                                        !dl_busy,
                                        egui::Button::new("Download DDColor (~129 MB)").small(),
                                    )
                                    .clicked()
                                {
                                    request_onnx_dl = Some(ManagedTool::DdColor);
                                }
                                if render_tool_download_progress(
                                    ui,
                                    ManagedTool::DdColor,
                                    active_dl_status.as_ref(),
                                ) {
                                    cancel_onnx_dl = true;
                                }
                            }
                        }
                        let ready_any = (*ai_low_light && has_zero_dce_model)
                            || (*ai_colorize && has_ddcolor_model);
                        if ready_any && project_loaded {
                            if ai_sr_preview_busy {
                                ui.horizontal(|ui| {
                                    ui.spinner();
                                    ui.label(RichText::new("Running AI preview...").small());
                                });
                            } else if ui
                                .small_button("Preview AI Color on Current Frame")
                                .clicked()
                            {
                                trigger_onnx_preview = true;
                            }
                        }
                    }
                    FilterKind::Deinterlace {
                        mode,
                        engine,
                        parity,
                    } => {
                        egui::ComboBox::from_id_salt(format!("deint_eng_{}", instance.id))
                            .selected_text(engine.label())
                            .show_ui(ui, |ui| {
                                ui.selectable_value(
                                    engine,
                                    DeinterlaceEngine::Bwdif,
                                    DeinterlaceEngine::Bwdif.label(),
                                );
                                ui.selectable_value(
                                    engine,
                                    DeinterlaceEngine::Yadif,
                                    DeinterlaceEngine::Yadif.label(),
                                );
                            });
                        egui::ComboBox::from_id_salt(format!("deint_par_{}", instance.id))
                            .selected_text(parity.label())
                            .show_ui(ui, |ui| {
                                for p in [
                                    FieldParity::Auto,
                                    FieldParity::TopFieldFirst,
                                    FieldParity::BottomFieldFirst,
                                ] {
                                    ui.selectable_value(parity, p, p.label());
                                }
                            });
                        ui.radio_value(
                            mode,
                            DeinterlaceMode::SendFrame,
                            DeinterlaceMode::SendFrame.label(),
                        );
                        ui.radio_value(
                            mode,
                            DeinterlaceMode::SendField,
                            DeinterlaceMode::SendField.label(),
                        );
                    }
                    FilterKind::Sharpen {
                        amount,
                        mode,
                        radius,
                        chroma_amount,
                    } => {
                        ui.horizontal_wrapped(|ui| {
                            ui.selectable_value(
                                mode,
                                SharpenMode::UnsharpMask,
                                "Unsharp Mask",
                            );
                            ui.selectable_value(
                                mode,
                                SharpenMode::ContrastAdaptive,
                                "CAS (Adaptive)",
                            );
                            if ui
                                .selectable_value(
                                    mode,
                                    SharpenMode::AiDeblur,
                                    "AI Deblur (NAFNet)",
                                )
                                .clicked()
                            {
                                *amount = (*amount).clamp(0.0, 1.0);
                            }
                        });
                        if *mode == SharpenMode::AiDeblur {
                            *amount = (*amount).clamp(0.0, 1.0);
                            ui.add(
                                egui::Slider::new(amount, 0.0..=1.0)
                                    .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                                    .text("Deblur Strength"),
                            );
                            ui.label(
                                RichText::new(
                                    "Restores motion-blurred & soft frames using NAFNet (512x512 tiled ONNX).",
                                )
                                .small()
                                .color(Color32::from_rgb(130, 210, 255)),
                            );
                            if has_nafnet_model {
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(
                                        RichText::new("[NAFNet AI Ready]")
                                            .small()
                                            .color(Color32::from_rgb(110, 225, 145)),
                                    );
                                    if nafnet_update_available
                                        && ui
                                            .add_enabled(
                                                !dl_busy,
                                                egui::Button::new("Update Model").small(),
                                            )
                                            .clicked()
                                    {
                                        request_onnx_dl = Some(ManagedTool::NafnetDeblur);
                                    }
                                });
                                if render_tool_download_progress(
                                    ui,
                                    ManagedTool::NafnetDeblur,
                                    active_dl_status.as_ref(),
                                ) {
                                    cancel_onnx_dl = true;
                                }
                                if project_loaded {
                                    if ai_sr_preview_busy {
                                        ui.horizontal(|ui| {
                                            ui.spinner();
                                            ui.label(
                                                RichText::new("Running AI preview...").small(),
                                            );
                                        });
                                    } else if ui
                                        .small_button("Preview AI Deblur on Current Frame")
                                        .clicked()
                                    {
                                        trigger_onnx_preview = true;
                                    }
                                }
                            } else {
                                if ui
                                    .add_enabled(
                                        !dl_busy,
                                        egui::Button::new("Download NAFNet AI (~88 MB)").small(),
                                    )
                                    .clicked()
                                {
                                    request_onnx_dl = Some(ManagedTool::NafnetDeblur);
                                }
                                if render_tool_download_progress(
                                    ui,
                                    ManagedTool::NafnetDeblur,
                                    active_dl_status.as_ref(),
                                ) {
                                    cancel_onnx_dl = true;
                                }
                            }
                        } else {
                            ui.add(egui::Slider::new(amount, 0.0..=3.0).text("Luma Strength"));
                            if *mode == SharpenMode::UnsharpMask {
                                ui.add(
                                    egui::Slider::new(chroma_amount, -0.5..=1.5)
                                        .text("Chroma Strength"),
                                );
                                ui.horizontal(|ui| {
                                    ui.label("Kernel Radius:");
                                    for r in [3u32, 5, 7] {
                                        ui.selectable_value(radius, r, format!("{r}×{r}"));
                                    }
                                });
                            }
                        }
                    }
                    FilterKind::Denoise {
                        luma_spatial,
                        chroma_spatial,
                        luma_temporal,
                        chroma_temporal,
                        mode,
                        ai_level,
                    } => {
                        egui::ComboBox::from_id_salt(format!("denoise_mode_{}", instance.id))
                            .selected_text(mode.label())
                            .show_ui(ui, |ui| {
                                for m in DenoiseMode::ALL {
                                    ui.selectable_value(mode, m, m.label());
                                }
                            });
                        if *mode == DenoiseMode::Hqdn3d {
                            ui.add(
                                egui::Slider::new(luma_spatial, 0.0..=16.0).text("Luma Spatial"),
                            );
                            ui.add(
                                egui::Slider::new(chroma_spatial, 0.0..=16.0)
                                    .text("Chroma Spatial"),
                            );
                            ui.add(
                                egui::Slider::new(luma_temporal, 0.0..=24.0)
                                    .text("Luma Temporal"),
                            );
                            ui.add(
                                egui::Slider::new(chroma_temporal, 0.0..=24.0)
                                    .text("Chroma Temporal"),
                            );
                            ui.horizontal_wrapped(|ui| {
                                ui.label(RichText::new("Presets:").size(11.0).weak());
                                if ui.small_button("Light").clicked() {
                                    *luma_spatial = 2.0;
                                    *chroma_spatial = 1.5;
                                    *luma_temporal = 3.0;
                                    *chroma_temporal = 2.5;
                                }
                                if ui.small_button("Medium").clicked() {
                                    *luma_spatial = 4.0;
                                    *chroma_spatial = 3.0;
                                    *luma_temporal = 6.0;
                                    *chroma_temporal = 4.5;
                                }
                                if ui.small_button("Heavy").clicked() {
                                    *luma_spatial = 8.0;
                                    *chroma_spatial = 6.0;
                                    *luma_temporal = 12.0;
                                    *chroma_temporal = 9.0;
                                }
                            });
                        } else if mode.is_ai_denoise() {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(RichText::new("Strength:").size(11.0).strong());
                                for (lvl, lbl) in [
                                    (0u8, "0: Light"),
                                    (1, "1: Medium"),
                                    (2, "2: Strong"),
                                    (3, "3: Heavy"),
                                ] {
                                    ui.selectable_value(ai_level, lvl, lbl);
                                }
                            });
                            let model = mode.waifu2x_model_dir_name().unwrap_or("models-cunet");
                            let scale = mode.waifu2x_scale();
                            ui.label(
                                RichText::new(format!(
                                    "Waifu2x {model} ({scale}× GPU denoise, level {})",
                                    (*ai_level).min(3)
                                ))
                                .small()
                                .color(Color32::from_rgb(130, 210, 255)),
                            );
                            if has_waifu2x {
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(
                                        RichText::new("[Waifu2x AI Ready]")
                                            .small()
                                            .color(Color32::from_rgb(110, 225, 145)),
                                    );
                                    if waifu2x_update_available
                                        && ui
                                            .add_enabled(
                                                !dl_busy,
                                                egui::Button::new("Update AI").small(),
                                            )
                                            .clicked()
                                    {
                                        request_waifu2x_dl = true;
                                    }
                                });
                                if project_loaded {
                                    if ai_sr_preview_busy {
                                        ui.horizontal(|ui| {
                                            ui.spinner();
                                            ui.label(
                                                RichText::new("Running AI filter preview…").small(),
                                            );
                                        });
                                    } else if ui
                                        .button("Preview AI Denoise on Current Frame")
                                        .clicked()
                                    {
                                        trigger_ai_denoise_preview = true;
                                    }
                                }
                            } else {
                                ui.horizontal_wrapped(|ui| {
                                    if ui
                                        .add_enabled(
                                            !dl_busy,
                                            egui::Button::new("Download Waifu2x AI (~40 MB)…")
                                                .small(),
                                        )
                                        .clicked()
                                    {
                                        request_waifu2x_dl = true;
                                    }
                                    if ui.small_button("Locate…").clicked() {
                                        locate_waifu2x = true;
                                    }
                                });
                            }
                            if render_tool_download_progress(
                                ui,
                                ManagedTool::Waifu2x,
                                active_dl_status.as_ref(),
                            ) {
                                cancel_waifu2x_dl = true;
                            }
                        }
                    }
                    FilterKind::Vignette {
                        angle_rad,
                        backward,
                    } => {
                        ui.add(
                            egui::Slider::new(angle_rad, 0.1..=1.2)
                                .text("Vignette Angle (rad)"),
                        );
                        ui.checkbox(backward, "Brighten Corners (Reverse Vignette)");
                    }
                    FilterKind::TemporalSpeed {
                        speed_factor,
                        target_fps,
                    } => {
                        ui.add(
                            egui::Slider::new(speed_factor, 0.25..=4.0)
                                .suffix("×")
                                .text("Speed Multiplier"),
                        );
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new("Speed:").size(11.0).weak());
                            for spd in [0.25f32, 0.5, 1.0, 1.5, 2.0, 4.0] {
                                if ui.small_button(format!("{spd}×")).clicked() {
                                    *speed_factor = spd;
                                }
                            }
                        });
                        let mut convert_fps = target_fps.is_some();
                        if ui.checkbox(&mut convert_fps, "Convert Output Framerate (fps)").changed() {
                            *target_fps = if convert_fps { Some(30.0) } else { None };
                        }
                        if let Some(fps) = target_fps {
                            ui.add(
                                egui::Slider::new(fps, 10.0..=120.0)
                                    .suffix(" fps")
                                    .text("Target FPS"),
                            );
                            ui.horizontal_wrapped(|ui| {
                                for preset_fps in [23.976f32, 24.0, 25.0, 29.97, 30.0, 50.0, 59.94, 60.0] {
                                    if ui.small_button(format!("{preset_fps}")).clicked() {
                                        *fps = preset_fps;
                                    }
                                }
                            });
                        }
                        ui.label(
                            RichText::new(
                                "Note: Audio tracks are automatically pitch-compensated via FFmpeg atempo during export.",
                            )
                            .size(10.5)
                            .weak(),
                        );
                    }
                    FilterKind::Grayscale => {
                        ui.label(RichText::new("Converts frame to BT.709 monochrome").weak());
                    }
                    FilterKind::Levels {
                        input_black,
                        input_white,
                        gamma,
                        output_black,
                        output_white,
                        luma_only,
                    } => {
                        ui.horizontal(|ui| {
                            ui.label("Input Black:");
                            ui.add(egui::Slider::new(input_black, 0..=250));
                        });
                        ui.horizontal(|ui| {
                            ui.label("Input White:");
                            ui.add(egui::Slider::new(input_white, 5..=255));
                        });
                        if *input_white <= *input_black {
                            *input_white = input_black.saturating_add(1).max(1);
                        }
                        ui.add(egui::Slider::new(gamma, 0.2..=3.0).text("Gamma"));
                        ui.horizontal(|ui| {
                            ui.label("Output Black:");
                            ui.add(egui::Slider::new(output_black, 0..=255));
                        });
                        ui.horizontal(|ui| {
                            ui.label("Output White:");
                            ui.add(egui::Slider::new(output_white, 0..=255));
                        });
                        ui.checkbox(luma_only, "Operate on Luma (Y') Only (Preserve Chroma)");
                        ui.horizontal_wrapped(|ui| {
                            if ui.small_button("TV->PC (16..235 -> 0..255)").clicked() {
                                *input_black = 16;
                                *input_white = 235;
                                *output_black = 0;
                                *output_white = 255;
                            }
                            if ui.small_button("PC->TV (0..255 -> 16..235)").clicked() {
                                *input_black = 0;
                                *input_white = 255;
                                *output_black = 16;
                                *output_white = 235;
                            }
                            if ui.small_button("Reset").clicked() {
                                *input_black = 0;
                                *input_white = 255;
                                *gamma = 1.0;
                                *output_black = 0;
                                *output_white = 255;
                            }
                        });
                    }
                    FilterKind::HsvAdjust {
                        hue_degrees,
                        saturation,
                        value,
                    } => {
                        ui.add(
                            egui::Slider::new(hue_degrees, -180.0..=180.0)
                                .suffix("°")
                                .text("Hue Shift"),
                        );
                        ui.add(egui::Slider::new(saturation, 0.0..=3.0).text("Saturation"));
                        ui.add(egui::Slider::new(value, 0.0..=2.5).text("Value (Brightness)"));
                        if ui.small_button("Reset HSV").clicked() {
                            *hue_degrees = 0.0;
                            *saturation = 1.0;
                            *value = 1.0;
                        }
                    }
                    FilterKind::Blur { sigma, steps } => {
                        ui.add(egui::Slider::new(sigma, 0.5..=20.0).text("Blur Radius (Sigma)"));
                        ui.add(egui::Slider::new(steps, 1..=4).text("Gaussian Passes"));
                    }
                    FilterKind::Invert {
                        invert_r,
                        invert_g,
                        invert_b,
                    } => {
                        ui.horizontal(|ui| {
                            ui.checkbox(invert_r, "Red");
                            ui.checkbox(invert_g, "Green");
                            ui.checkbox(invert_b, "Blue");
                        });
                    }
                    FilterKind::Threshold { level } => {
                        ui.add(egui::Slider::new(level, 1..=254).text("Threshold Level (0..255)"));
                    }
                    FilterKind::EmbossEdge { preset, strength } => {
                        egui::ComboBox::from_id_salt(format!("conv_preset_{}", instance.id))
                            .selected_text(preset.label())
                            .show_ui(ui, |ui| {
                                for p in ConvolutionPreset::ALL {
                                    ui.selectable_value(preset, p, p.label());
                                }
                            });
                        ui.add(egui::Slider::new(strength, 0.2..=3.0).text("Kernel Strength"));
                    }
                    FilterKind::TwoToOneReduction { high_quality } => {
                        let nw = ((in_w / 2).max(2)) & !1;
                        let nh = ((in_h / 2).max(2)) & !1;
                        ui.label(
                            RichText::new(format!(
                                "Downsamples {in_w}×{in_h} -> {nw}×{nh} (Exact 2:1 half-size)"
                            ))
                            .monospace()
                            .size(11.0),
                        );
                        ui.checkbox(
                            high_quality,
                            "High-Quality 3-Tap Lanczos Kernel (Uncheck for classic 2×2 box)",
                        );
                    }
                    FilterKind::BorderFill {
                        left,
                        top,
                        right,
                        bottom,
                        color_rgb,
                        expand_canvas,
                    } => {
                        ui.horizontal(|ui| {
                            ui.label("Left:");
                            ui.add(egui::DragValue::new(left).range(0..=1024).speed(2));
                            ui.label("Right:");
                            ui.add(egui::DragValue::new(right).range(0..=1024).speed(2));
                        });
                        ui.horizontal(|ui| {
                            ui.label("Top:");
                            ui.add(egui::DragValue::new(top).range(0..=1024).speed(2));
                            ui.label("Bottom:");
                            ui.add(egui::DragValue::new(bottom).range(0..=1024).speed(2));
                        });
                        ui.horizontal(|ui| {
                            ui.label("Border Colour:");
                            ui.color_edit_button_srgb(color_rgb);
                        });
                        ui.checkbox(
                            expand_canvas,
                            "Expand Output Canvas (Pad) instead of Letterbox Overwrite",
                        );
                    }
                    FilterKind::FieldSwap => {
                        ui.label(
                            RichText::new(
                                "Swaps even and odd horizontal scanlines to repair reversed field dominance.",
                            )
                            .size(11.0)
                            .weak(),
                        );
                    }
                    FilterKind::TextOverlay {
                        text,
                        show_timecode,
                        show_frame_number,
                        position,
                        font_size,
                        box_opacity,
                    } => {
                        ui.horizontal(|ui| {
                            ui.label("Custom Text:");
                            ui.text_edit_singleline(text);
                        });
                        ui.horizontal(|ui| {
                            ui.checkbox(show_timecode, "Burn-In Timecode (HH:MM:SS)");
                            ui.checkbox(show_frame_number, "Burn-In Frame #");
                        });
                        egui::ComboBox::from_id_salt(format!("ov_pos_{}", instance.id))
                            .selected_text(format!("Position: {}", position.label()))
                            .show_ui(ui, |ui| {
                                for pos in OverlayPosition::ALL {
                                    ui.selectable_value(position, pos, pos.label());
                                }
                            });
                        ui.add(egui::Slider::new(font_size, 12..=72).suffix(" px").text("Font Size"));
                        ui.add(egui::Slider::new(box_opacity, 0.0..=1.0).text("Background Box Opacity"));
                    }
                    FilterKind::SubtitleBurnIn {
                        subtitle_path,
                        font_size,
                    } => {
                        ui.horizontal(|ui| {
                            if ui.button("📂 Choose .SRT / .ASS / .VTT...").clicked() {
                                if let Some(path) = rfd::FileDialog::new()
                                    .add_filter("Subtitle Files", &["srt", "ass", "ssa", "vtt"])
                                    .pick_file()
                                {
                                    *subtitle_path = path.display().to_string();
                                }
                            }
                            if !subtitle_path.is_empty() && ui.small_button("Clear").clicked() {
                                subtitle_path.clear();
                            }
                        });
                        ui.text_edit_singleline(subtitle_path);
                        ui.add(egui::Slider::new(font_size, 12..=56).suffix(" pt").text("Font Size"));
                    }
                    FilterKind::Delogo {
                        x,
                        y,
                        width,
                        height,
                        show_border,
                        use_ai_inpaint,
                    } => {
                        ui.label(
                            RichText::new("Drag the cyan box directly on the Source Preview (edges resize, center moves).")
                                .size(11.0)
                                .color(Color32::from_rgb(80, 225, 220)),
                        );
                        ui.horizontal(|ui| {
                            ui.label("X:");
                            ui.add(egui::DragValue::new(x).range(1..=src_w.saturating_sub(4).max(1)));
                            ui.label("Y:");
                            ui.add(egui::DragValue::new(y).range(1..=src_h.saturating_sub(4).max(1)));
                            ui.label("W:");
                            ui.add(egui::DragValue::new(width).range(4..=src_w.max(4)));
                            ui.label("H:");
                            ui.add(egui::DragValue::new(height).range(4..=src_h.max(4)));
                        });
                        ui.checkbox(
                            use_ai_inpaint,
                            "AI Inpainting (LaMa Neural - reconstructs background)",
                        );
                        if *use_ai_inpaint {
                            ui.label(
                                RichText::new(
                                    "Uses smart context-cropped 512x512 LaMa ONNX pass; pixels outside the box stay full-resolution.",
                                )
                                .small()
                                .color(Color32::from_rgb(130, 210, 255)),
                            );
                            if has_lama_model {
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(
                                        RichText::new("[LaMa AI Ready]")
                                            .small()
                                            .color(Color32::from_rgb(110, 225, 145)),
                                    );
                                    if lama_update_available
                                        && ui
                                            .add_enabled(
                                                !dl_busy,
                                                egui::Button::new("Update Model").small(),
                                            )
                                            .clicked()
                                    {
                                        request_onnx_dl = Some(ManagedTool::LamaInpaint);
                                    }
                                });
                                if render_tool_download_progress(
                                    ui,
                                    ManagedTool::LamaInpaint,
                                    active_dl_status.as_ref(),
                                ) {
                                    cancel_onnx_dl = true;
                                }
                                if project_loaded {
                                    if ai_sr_preview_busy {
                                        ui.horizontal(|ui| {
                                            ui.spinner();
                                            ui.label(
                                                RichText::new("Running AI preview...").small(),
                                            );
                                        });
                                    } else if ui
                                        .small_button("Preview AI Inpaint on Current Frame")
                                        .clicked()
                                    {
                                        trigger_onnx_preview = true;
                                    }
                                }
                            } else {
                                if ui
                                    .add_enabled(
                                        !dl_busy,
                                        egui::Button::new("Download LaMa AI (~198 MB)").small(),
                                    )
                                    .clicked()
                                {
                                    request_onnx_dl = Some(ManagedTool::LamaInpaint);
                                }
                                if render_tool_download_progress(
                                    ui,
                                    ManagedTool::LamaInpaint,
                                    active_dl_status.as_ref(),
                                ) {
                                    cancel_onnx_dl = true;
                                }
                            }
                        } else {
                            ui.checkbox(
                                show_border,
                                "Show diagnostic green border during FFmpeg export",
                            );
                        }
                    }
                    FilterKind::LogoOverlay {
                        image_path,
                        x,
                        y,
                        scale_pct,
                        opacity,
                        position,
                    } => {
                        ui.horizontal(|ui| {
                            if ui.button("📂 Choose Logo Image (.png / .jpg / .webp)...").clicked() {
                                if let Some(path) = rfd::FileDialog::new()
                                    .add_filter("Images", &["png", "jpg", "jpeg", "webp"])
                                    .pick_file()
                                {
                                    *image_path = path.display().to_string();
                                }
                            }
                            if !image_path.is_empty() && ui.small_button("Clear").clicked() {
                                image_path.clear();
                            }
                        });
                        ui.text_edit_singleline(image_path);
                        egui::ComboBox::from_id_salt(format!("logo_pos_{}", instance.id))
                            .selected_text(format!("Anchor: {}", position.label()))
                            .show_ui(ui, |ui| {
                                for pos in OverlayPosition::ALL {
                                    ui.selectable_value(position, pos, pos.label());
                                }
                            });
                        ui.horizontal(|ui| {
                            ui.label("Margin X:");
                            ui.add(egui::DragValue::new(x).range(-1000..=1000).suffix(" px"));
                            ui.label("Y:");
                            ui.add(egui::DragValue::new(y).range(-1000..=1000).suffix(" px"));
                        });
                        ui.add(
                            egui::Slider::new(scale_pct, 10.0..=300.0)
                                .suffix("%")
                                .text("Scale"),
                        );
                        ui.add(egui::Slider::new(opacity, 0.05..=1.0).text("Opacity"));
                    }
                    FilterKind::Lut3d { lut_path } => {
                        ui.horizontal(|ui| {
                            if ui.button("📂 Choose 3D LUT (.cube / .3dl)...").clicked() {
                                if let Some(path) = rfd::FileDialog::new()
                                    .add_filter("3D LUT", &["cube", "3dl"])
                                    .pick_file()
                                {
                                    *lut_path = path.display().to_string();
                                }
                            }
                            if !lut_path.is_empty() && ui.small_button("Clear").clicked() {
                                lut_path.clear();
                            }
                        });
                        ui.text_edit_singleline(lut_path);
                    }
                    FilterKind::Deshake {
                        rx,
                        ry,
                        edge_mirror,
                        blocksize,
                    } => {
                        ui.add(
                            egui::Slider::new(rx, 4..=64)
                                .suffix(" px")
                                .text("Max Horizontal Shift"),
                        );
                        ui.add(
                            egui::Slider::new(ry, 4..=64)
                                .suffix(" px")
                                .text("Max Vertical Shift"),
                        );
                        ui.add(
                            egui::Slider::new(blocksize, 4..=64)
                                .suffix(" px")
                                .text("Motion Block Size"),
                        );
                        ui.checkbox(edge_mirror, "Mirror borders to hide stabilization edges");
                    }
                    FilterKind::Vidstab {
                        shakiness,
                        accuracy,
                        smoothing,
                        zoom,
                        tripod,
                    } => {
                        if !self.capabilities.has_vidstab {
                            ui.label(
                                RichText::new("⚠ Installed FFmpeg lacks libvidstab — export falls back to built-in deshake.")
                                    .size(11.0)
                                    .color(Color32::from_rgb(235, 185, 95)),
                            );
                        }
                        ui.add(egui::Slider::new(shakiness, 1..=10).text("Shakiness"));
                        ui.add(egui::Slider::new(accuracy, 1..=15).text("Analysis Accuracy"));
                        ui.add(egui::Slider::new(smoothing, 0..=60).text("Motion Smoothing (frames)"));
                        ui.add(
                            egui::Slider::new(zoom, -10.0..=15.0)
                                .suffix("%")
                                .text("Extra Zoom"),
                        );
                        ui.checkbox(tripod, "Tripod Mode (lock camera frame)");
                    }
                }
            }
        });
        }

        if let Some(i) = action_up {
            self.filters.move_up(i);
        }
        if let Some(i) = action_down {
            self.filters.move_down(i);
        }
        if let Some(i) = action_remove {
            self.filters.remove(i);
        }
        if cancel_esrgan_dl {
            if let Some(h) = &self.tool_download {
                h.cancel();
            }
        }
        if request_esrgan_dl {
            self.start_managed_tool_download(ManagedTool::RealEsrgan);
            ui.ctx().request_repaint();
        }
        if cancel_waifu2x_dl {
            if let Some(h) = &self.tool_download {
                h.cancel();
            }
        }
        if request_waifu2x_dl {
            self.start_managed_tool_download(ManagedTool::Waifu2x);
            ui.ctx().request_repaint();
        }
        if locate_waifu2x {
            if let Some(path) = rfd::FileDialog::new()
                .set_title("Locate waifu2x-ncnn-vulkan executable")
                .pick_file()
            {
                self.settings.custom_waifu2x_path = Some(path.clone());
                let _ = self.settings.save(&self.paths);
                self.reload_toolchain();
                if self
                    .binaries
                    .as_ref()
                    .is_some_and(|b| b.waifu2x_path.is_some())
                {
                    self.set_status(
                        format!("Enabled Waifu2x AI Neural Denoising ({})", path.display()),
                        false,
                    );
                } else {
                    self.set_status(
                        format!(
                            "Selected binary '{}' did not respond as waifu2x-ncnn-vulkan",
                            path.display()
                        ),
                        true,
                    );
                }
            }
        }
        if locate_esrgan {
            if let Some(path) = rfd::FileDialog::new()
                .set_title("Locate realesrgan-ncnn-vulkan executable")
                .pick_file()
            {
                self.settings.custom_realesrgan_path = Some(path.clone());
                let _ = self.settings.save(&self.paths);
                self.reload_toolchain();
                if self
                    .binaries
                    .as_ref()
                    .is_some_and(|b| b.realesrgan_path.is_some())
                {
                    self.set_status(
                        format!(
                            "Enabled Real-ESRGAN AI Super Resolution ({})",
                            path.display()
                        ),
                        false,
                    );
                } else {
                    self.set_status(
                        format!(
                            "Selected binary '{}' did not respond as realesrgan-ncnn-vulkan",
                            path.display()
                        ),
                        true,
                    );
                }
            }
        }

        let (vf_str, out_w, out_h) = self.filters.to_ffmpeg_filtergraph(src_w, src_h);
        ui.add_space(8.0);
        ui.label(RichText::new(format!("Output Dimensions: {out_w} x {out_h}")).strong());
        if let Some(vf) = vf_str {
            ui.label(RichText::new("Compiled FFmpeg -vf filtergraph:").weak());
            ui.code(&vf);
            if self.project.is_loaded()
                && ui
                    .button("🔍 Render Exact FFmpeg -vf Frame to Output Preview")
                    .clicked()
            {
                if self.filters.has_ai_super_res() && has_realesrgan {
                    trigger_ai_sr_preview = true;
                } else if self.filters.has_ai_denoise() && has_waifu2x {
                    trigger_ai_denoise_preview = true;
                } else if self.filters.has_onnx_ai_filters() {
                    trigger_onnx_preview = true;
                } else if let (Some(bins), Some(resolved)) = (
                    self.binaries.clone(),
                    self.project.resolve_frame(self.project.current_frame),
                ) {
                    if let Some(clip) = self.project.source_by_id(resolved.source_id).cloned() {
                        let (frame_vf, exact_w, exact_h) =
                            self.filters.to_ffmpeg_filtergraph_for_range(
                                clip.width,
                                clip.height,
                                Some((resolved.virtual_frame, resolved.virtual_frame + 1)),
                            );
                        if let Some(fvf) = frame_vf {
                            let dec = FfmpegProcessDecoder::new(
                                bins,
                                self.settings.prefer_hardware_decode,
                            );
                            if let Ok(exact) = dec.decode_filtered_frame(
                                &clip,
                                resolved.source_frame,
                                &fvf,
                                exact_w,
                                exact_h,
                            ) {
                                let img = ColorImage::from_rgba_unmultiplied(
                                    [exact.width as usize, exact.height as usize],
                                    &exact.rgba,
                                );
                                self.output_texture = Some(ui.ctx().load_texture(
                                    "cutdub_output_exact",
                                    img,
                                    TextureOptions::LINEAR,
                                ));
                            }
                        } else {
                            self.output_texture = self.source_texture.clone();
                        }
                    }
                }
            }
        }
        if cancel_onnx_dl {
            if let Some(h) = &self.tool_download {
                h.cancel();
            }
            ui.ctx().request_repaint();
        }
        if let Some(tool) = request_onnx_dl {
            self.start_managed_tool_download(tool);
            ui.ctx().request_repaint();
        }

        if trigger_ai_sr_preview || trigger_ai_denoise_preview || trigger_onnx_preview {
            if let Some(resolved) = self.project.resolve_frame(self.project.current_frame) {
                let eff_mode = if self.settings.ai_preview_mode == AiPreviewMode::AutoFast {
                    AiPreviewMode::AutoFast
                } else {
                    AiPreviewMode::AutoFull
                };
                let label = if trigger_ai_sr_preview {
                    "AI Super Resolution"
                } else if trigger_ai_denoise_preview {
                    "AI Neural Denoise"
                } else {
                    "ONNX AI Filter"
                };
                self.dispatch_ai_preview_request(
                    resolved.source_id,
                    resolved.source_frame,
                    resolved.virtual_frame,
                    eff_mode,
                    label,
                );
                self.set_status(format!("Running {label} preview..."), false);
                ui.ctx().request_repaint();
            }
        }

        // Live Video Scopes: RGB+Luma Histogram, Luma Waveform Monitor & UV Vectorscope
        ui.add_space(10.0);
        ui.separator();
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.show_histogram, "Video Scopes:");
            if self.show_histogram {
                ui.selectable_value(&mut self.scope_mode, VideoScopeMode::Histogram, "Histogram");
                ui.selectable_value(
                    &mut self.scope_mode,
                    VideoScopeMode::LumaWaveform,
                    "Waveform",
                );
                ui.selectable_value(
                    &mut self.scope_mode,
                    VideoScopeMode::Vectorscope,
                    "Vectorscope",
                );
            }
        });
        if self.show_histogram {
            if let Some(hist) = &self.current_histogram {
                let scope_w = ui.available_width();
                let scope_h = match self.scope_mode {
                    VideoScopeMode::Histogram => 84.0,
                    VideoScopeMode::LumaWaveform => 96.0,
                    VideoScopeMode::Vectorscope => 128.0,
                };
                let (rect, _) = ui.allocate_exact_size(Vec2::new(scope_w, scope_h), Sense::hover());
                let painter = ui.painter_at(rect);
                painter.rect_filled(rect, 3.0, Color32::from_rgb(13, 15, 19));
                painter.rect_stroke(
                    rect,
                    3.0,
                    Stroke::new(1.0_f32, Color32::from_rgb(48, 54, 66)),
                    StrokeKind::Inside,
                );

                match self.scope_mode {
                    VideoScopeMode::Histogram => {
                        let col_w = (rect.width() / 64.0).max(1.0);
                        for i in 0..64 {
                            let x = rect.left() + i as f32 * col_w;
                            let bot = rect.bottom() - 2.0;
                            let max_h = rect.height() - 6.0;

                            let r_y = bot - hist.r_bins[i] * max_h;
                            let g_y = bot - hist.g_bins[i] * max_h;
                            let b_y = bot - hist.b_bins[i] * max_h;
                            let l_y = bot - hist.luma_bins[i] * max_h;

                            painter.line_segment(
                                [Pos2::new(x, bot), Pos2::new(x, r_y)],
                                Stroke::new(
                                    col_w * 0.85,
                                    Color32::from_rgba_unmultiplied(235, 75, 75, 85),
                                ),
                            );
                            painter.line_segment(
                                [Pos2::new(x, bot), Pos2::new(x, g_y)],
                                Stroke::new(
                                    col_w * 0.85,
                                    Color32::from_rgba_unmultiplied(75, 225, 110, 85),
                                ),
                            );
                            painter.line_segment(
                                [Pos2::new(x, bot), Pos2::new(x, b_y)],
                                Stroke::new(
                                    col_w * 0.85,
                                    Color32::from_rgba_unmultiplied(85, 145, 245, 85),
                                ),
                            );
                            painter.line_segment(
                                [Pos2::new(x, l_y), Pos2::new(x + col_w, l_y)],
                                Stroke::new(1.4_f32, Color32::from_rgb(230, 235, 245)),
                            );
                        }
                    }
                    VideoScopeMode::LumaWaveform => {
                        for pct in [0.25_f32, 0.5, 0.75] {
                            let gy = rect.bottom() - 3.0 - pct * (rect.height() - 6.0);
                            painter.line_segment(
                                [Pos2::new(rect.left() + 2.0, gy), Pos2::new(rect.right() - 2.0, gy)],
                                Stroke::new(0.8_f32, Color32::from_rgba_unmultiplied(90, 100, 120, 70)),
                            );
                        }
                        if hist.luma_waveform.len() == 64 * 32 {
                            let cell_w = (rect.width() - 4.0) / 64.0;
                            let cell_h = (rect.height() - 6.0) / 32.0;
                            for row in 0..32 {
                                for col in 0..64 {
                                    let val = hist.luma_waveform[row * 64 + col];
                                    if val == 0 {
                                        continue;
                                    }
                                    let x0 = rect.left() + 2.0 + col as f32 * cell_w;
                                    let y1 = rect.bottom() - 3.0 - row as f32 * cell_h;
                                    let y0 = y1 - cell_h;
                                    painter.rect_filled(
                                        Rect::from_min_max(
                                            Pos2::new(x0, y0),
                                            Pos2::new(x0 + cell_w + 0.5, y1 + 0.5),
                                        ),
                                        0.0,
                                        Color32::from_rgba_unmultiplied(85, 235, 170, val),
                                    );
                                }
                            }
                        }
                    }
                    VideoScopeMode::Vectorscope => {
                        let sq = rect.height().min(rect.width()) - 6.0;
                        let vs_rect = Rect::from_center_size(rect.center(), Vec2::splat(sq));
                        let radius = sq * 0.48;
                        painter.circle_stroke(
                            vs_rect.center(),
                            radius,
                            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(95, 110, 130, 100)),
                        );
                        painter.line_segment(
                            [
                                Pos2::new(vs_rect.center().x - radius, vs_rect.center().y),
                                Pos2::new(vs_rect.center().x + radius, vs_rect.center().y),
                            ],
                            Stroke::new(0.8_f32, Color32::from_rgba_unmultiplied(95, 110, 130, 75)),
                        );
                        painter.line_segment(
                            [
                                Pos2::new(vs_rect.center().x, vs_rect.center().y - radius),
                                Pos2::new(vs_rect.center().x, vs_rect.center().y + radius),
                            ],
                            Stroke::new(0.8_f32, Color32::from_rgba_unmultiplied(95, 110, 130, 75)),
                        );
                        if hist.vectorscope.len() == 48 * 48 {
                            let cw = sq / 48.0;
                            for vy in 0..48 {
                                for vx in 0..48 {
                                    let val = hist.vectorscope[vy * 48 + vx];
                                    if val == 0 {
                                        continue;
                                    }
                                    let x0 = vs_rect.left() + vx as f32 * cw;
                                    let y0 = vs_rect.top() + vy as f32 * cw;
                                    // Tint dot by quadrant angle (Cb/Cr)
                                    let r_c = ((47 - vy) * 255 / 47) as u8;
                                    let b_c = (vx * 255 / 47) as u8;
                                    let g_c = (255u16.saturating_sub((r_c as u16 + b_c as u16) / 2)) as u8;
                                    painter.rect_filled(
                                        Rect::from_min_size(Pos2::new(x0, y0), Vec2::splat(cw + 0.6)),
                                        0.0,
                                        Color32::from_rgba_unmultiplied(
                                            r_c.max(80),
                                            g_c.max(110),
                                            b_c.max(80),
                                            val,
                                        ),
                                    );
                                }
                            }
                        }
                    }
                }

                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "Avg Luma: {:.0}%  |  Shadows Clip: {:.1}%  |  Highlights Clip: {:.1}%",
                            hist.mean_luma * 100.0,
                            hist.shadow_clip_pct,
                            hist.highlight_clip_pct
                        ))
                        .monospace()
                        .size(10.5)
                        .weak(),
                    );
                });
            }
        }
    }

    fn render_export_panel(&mut self, ui: &mut Ui) {
        ui.heading("Export & Encoding");

        // Presets selector
        ui.group(|ui| {
            ui.label(RichText::new("Encoding Presets").strong());
            egui::ComboBox::from_id_salt("preset_selector")
                .selected_text(self.selected_preset.as_ref()
                    .filter(|(_, settings)| settings == &self.export_settings)
                    .map(|(name, _)| name.as_str()).unwrap_or("Custom"))
                .show_ui(ui, |ui| {
                    for preset in &self.presets {
                        if let Some(available) = preset.available_with(&self.capabilities) {
                            if ui.button(&available.name).clicked() {
                                self.selected_preset = Some((available.name, available.settings.clone()));
                                self.export_settings = available.settings;
                                ui.close_menu();
                            }
                        }
                    }
                });
            ui.horizontal(|ui| {
                ui.text_edit_singleline(&mut self.new_preset_name);
                if ui.button("Save Preset").clicked() && !self.new_preset_name.trim().is_empty() {
                    self.presets.push(EncodingPreset {
                        name: self.new_preset_name.trim().to_string(),
                        settings: self.export_settings.clone(),
                    });
                    match EncodingPreset::save_all(&self.paths.presets_file, &self.presets) {
                        Ok(()) => {
                            self.selected_preset = Some((self.new_preset_name.trim().to_string(), self.export_settings.clone()));
                            self.new_preset_name.clear();
                        }
                        Err(error) => {
                            self.presets.pop();
                            self.set_status(format!("Could not save preset: {error}"), true);
                        }
                    }
                }
            });
        });

        ui.add_space(6.0);
        ui.checkbox(
            &mut self.export_settings.export_selection_only,
            "Export Active Selection Only (when marked)",
        );
        ui.checkbox(
            &mut self.export_settings.preserve_metadata,
            "Preserve Container Metadata",
        );

        ui.add_space(6.0);
        ui.label(RichText::new("Processing Mode:").strong());
        ui.radio_value(
            &mut self.export_settings.processing_mode,
            VideoProcessingMode::DirectStreamCopy,
            "Direct Stream Copy (Lossless, No Re-encoding)",
        );
        ui.radio_value(
            &mut self.export_settings.processing_mode,
            VideoProcessingMode::SmartCopy,
            "Smart Cut / Smart Rendering (Re-encode GOP boundary + Lossless Stream Copy)",
        );
        ui.radio_value(
            &mut self.export_settings.processing_mode,
            VideoProcessingMode::FullProcessing,
            "Full Processing Mode (Frame-Exact + Filters + Re-encode)",
        );

        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Frame Rate:").strong());
            ui.label(self.export_settings.frame_rate.summary_label());
            if ui.button("Frame Rate / Slow-Mo / AI…").clicked() {
                self.open_frame_rate_dialog();
            }
        });

        ui.add_space(6.0);
        ui.label(RichText::new("Target Container:").strong());
        egui::ComboBox::from_id_salt("container_combo")
            .selected_text(self.export_settings.container.label())
            .show_ui(ui, |ui| {
                for c in ContainerFormat::ALL {
                    ui.selectable_value(&mut self.export_settings.container, c, c.label());
                }
            });

        match self.export_settings.processing_mode {
            VideoProcessingMode::DirectStreamCopy => {
                ui.add_space(8.0);
                ui.group(|ui| {
                    ui.label(RichText::new("Direct Stream Copy Keyframe Policy").strong());
                    ui.radio_value(
                        &mut self.export_settings.keyframe_policy,
                        KeyframeCutPolicy::SnapToPrecedingKeyframe,
                        "Snap start point to nearest preceding keyframe (Recommended)",
                    );
                    ui.radio_value(
                        &mut self.export_settings.keyframe_policy,
                        KeyframeCutPolicy::ExactTimestamp,
                        "Cut at exact requested timestamp (May include undecodable lead-in frames)",
                    );

                    if let Some(analysis) = self
                        .project
                        .analyze_stream_copy(self.export_settings.export_selection_only)
                    {
                        ui.separator();
                        if analysis.starts_on_keyframe && analysis.warning_message.is_none() {
                            ui.label(
                                RichText::new(format!(
                                    "✔ Cut starts cleanly on Keyframe #{}. Lossless stream copy will be frame-exact at the start.",
                                    analysis.requested_start_frame
                                ))
                                .color(Color32::from_rgb(110, 220, 140)),
                            );
                        } else if let Some(warn) = &analysis.warning_message {
                            ui.label(
                                RichText::new(format!("⚠ {warn}"))
                                    .color(Color32::from_rgb(245, 185, 80)),
                            );
                        }
                    }
                });
            }
            VideoProcessingMode::SmartCopy => {
                ui.add_space(8.0);
                ui.group(|ui| {
                    ui.label(RichText::new("Smart Cut / Hybrid GOP Rendering Analysis").strong());
                    if let Some(analysis) = self
                        .project
                        .analyze_stream_copy(self.export_settings.export_selection_only)
                    {
                        if analysis.starts_on_keyframe {
                            ui.label(
                                RichText::new(format!(
                                    "✔ Cut starts on Keyframe #{}. 100% of the video stream will be copied losslessly without re-encoding.",
                                    analysis.requested_start_frame
                                ))
                                .color(Color32::from_rgb(110, 220, 140)),
                            );
                        } else {
                            ui.label(
                                RichText::new(format!(
                                    "🧠 Cut starts at non-keyframe #{}. Smart Cut will frame-accurately re-encode only {} lead-in frame(s) (#{}..#{}) and lossless stream-copy the remaining video from Keyframe #{} onward.",
                                    analysis.requested_start_frame,
                                    analysis.smart_cut_reencode_frames,
                                    analysis.requested_start_frame,
                                    analysis.next_keyframe_after_start.saturating_sub(1),
                                    analysis.next_keyframe_after_start
                                ))
                                .color(Color32::from_rgb(125, 205, 255)),
                            );
                        }
                    }
                });
            }
            VideoProcessingMode::FullProcessing => {
                ui.add_space(8.0);
                ui.group(|ui| {
                    ui.label(RichText::new("Video Encoder & Quality").strong());
                    let encoders = self.capabilities.preferred_video_encoders();
                    let mut picked_encoder: Option<String> = None;
                    egui::ComboBox::from_id_salt("video_encoder_combo")
                        .selected_text(if self.capabilities.has_encoder(&self.export_settings.video_encoder) {
                            self.export_settings.video_encoder.clone()
                        } else { "Select an available encoder...".into() })
                        .show_ui(ui, |ui| {
                            for enc in &encoders {
                                let badge = if enc.is_hardware { " [HW]" } else { " [SW]" };
                                let selected = self.export_settings.video_encoder == enc.name;
                                if ui
                                    .selectable_label(
                                        selected,
                                        format!("{}{} — {}", enc.name, badge, enc.description),
                                    )
                                    .clicked()
                                {
                                    picked_encoder = Some(enc.name.clone());
                                }
                            }
                        });
                    if let Some(new_enc) = picked_encoder {
                        self.export_settings
                            .apply_recommended_defaults_for_encoder(&new_enc);
                        self.settings.last_video_encoder = Some(new_enc);
                        let _ = self.settings.save(&self.paths);
                    }

                    let has_svtav2 = self
                        .binaries
                        .as_ref()
                        .is_some_and(|b| b.svtav2_path.is_some());
                    let has_vvenc = self.capabilities.has_encoder("libvvenc");
                    if !has_svtav2 || !has_vvenc {
                        let dl_busy = self.tool_download.is_some();
                        let active_dl = self.tool_download_status.clone();
                        let mut req_codec_dl: Option<ManagedTool> = None;
                        let mut cancel_codec_dl = false;
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new("Optional Codecs:").small().weak());
                            if !has_svtav2
                                && ui
                                    .add_enabled(
                                        !dl_busy,
                                        egui::Button::new("Download SVT-AV2 (AV2)").small(),
                                    )
                                    .clicked()
                            {
                                req_codec_dl = Some(ManagedTool::SvtAv2);
                            }
                            if !has_vvenc
                                && ui
                                    .add_enabled(
                                        !dl_busy,
                                        egui::Button::new("Download VVenC (H.266/VVC)").small(),
                                    )
                                    .clicked()
                            {
                                req_codec_dl = Some(ManagedTool::Vvenc);
                            }
                        });
                        for tool in [ManagedTool::SvtAv2, ManagedTool::Vvenc] {
                            if render_tool_download_progress(ui, tool, active_dl.as_ref()) {
                                cancel_codec_dl = true;
                            }
                        }
                        if cancel_codec_dl {
                            if let Some(h) = &self.tool_download {
                                h.cancel();
                            }
                        }
                        if let Some(tool) = req_codec_dl {
                            self.start_managed_tool_download(tool);
                        }
                    }

                    let enc_name = self.export_settings.video_encoder.as_str();
                    if enc_name == "svtav2" {
                        ui.label(
                            RichText::new(
                                "AV2 exports a conformant .ivf video bitstream (libavm v1.0.0). Upstream FFmpeg does not yet mux AV2 into MP4/MKV, so audio is omitted.",
                            )
                            .small()
                            .color(Color32::from_rgb(245, 195, 95)),
                        );
                    }
                    let accel_label = if enc_name.ends_with("_amf") {
                        "⚡ Hardware-accelerated GPU encoding active (AMD AMF)".to_string()
                    } else if enc_name.ends_with("_nvenc") {
                        "⚡ Hardware-accelerated GPU encoding active (NVIDIA NVENC)".to_string()
                    } else if enc_name.ends_with("_qsv") {
                        "⚡ Hardware-accelerated GPU encoding active (Intel QuickSync QSV)"
                            .to_string()
                    } else if enc_name.ends_with("_videotoolbox") {
                        "⚡ Hardware-accelerated GPU encoding active (Apple VideoToolbox)"
                            .to_string()
                    } else if enc_name.ends_with("_vaapi") {
                        "⚡ Hardware-accelerated GPU encoding active (VA-API)".to_string()
                    } else {
                        let cpus = std::thread::available_parallelism()
                            .map(|n| n.get())
                            .unwrap_or(8);
                        format!("⚡ Multi-core parallel encoding active ({cpus} CPU threads)")
                    };
                    ui.label(
                        RichText::new(accel_label)
                            .size(11.0)
                            .color(Color32::from_rgb(125, 205, 160)),
                    );

                    ui.horizontal(|ui| {
                        ui.label("Rate Control:");
                        ui.selectable_value(
                            &mut self.export_settings.rate_control_mode,
                            VideoRateControlMode::Crf,
                            "CRF / Quality",
                        );
                        ui.selectable_value(
                            &mut self.export_settings.rate_control_mode,
                            VideoRateControlMode::TargetBitrateKbps,
                            "Target Bitrate",
                        );
                        ui.selectable_value(
                            &mut self.export_settings.rate_control_mode,
                            VideoRateControlMode::TargetFileSizeMb,
                            "Target Size (MB)",
                        );
                    });

                    match self.export_settings.rate_control_mode {
                        VideoRateControlMode::Crf => {
                            if enc_name == "svtav2" {
                                let q_idx = redub_export::map_svtav2_crf(self.export_settings.crf);
                                ui.add(
                                    egui::Slider::new(&mut self.export_settings.crf, 0..=63)
                                        .text(format!("CRF (SVT-AV2 q-index: {q_idx}/255)")),
                                );
                            } else {
                                ui.add(
                                    egui::Slider::new(&mut self.export_settings.crf, 0..=51)
                                        .text("CRF / Quality (lower = higher quality)"),
                                );
                            }
                        }
                        VideoRateControlMode::TargetBitrateKbps => {
                            ui.add(
                                egui::Slider::new(
                                    &mut self.export_settings.target_video_bitrate_kbps,
                                    250..=50_000,
                                )
                                .logarithmic(true)
                                .suffix(" kbps")
                                .text("Video Bitrate"),
                            );
                            ui.horizontal_wrapped(|ui| {
                                for (lbl, kbps) in [
                                    ("1M", 1000u32),
                                    ("2.5M", 2500),
                                    ("5M", 5000),
                                    ("8M", 8000),
                                    ("15M", 15_000),
                                    ("25M", 25_000),
                                ] {
                                    if ui.small_button(lbl).clicked() {
                                        self.export_settings.target_video_bitrate_kbps = kbps;
                                    }
                                }
                            });
                        }
                        VideoRateControlMode::TargetFileSizeMb => {
                            ui.add(
                                egui::Slider::new(
                                    &mut self.export_settings.target_file_size_mb,
                                    1.0..=500.0,
                                )
                                .logarithmic(true)
                                .clamping(egui::SliderClamping::Never)
                                .suffix(" MB")
                                .text("Target Size"),
                            );
                            self.export_settings.target_file_size_mb =
                                self.export_settings.target_file_size_mb.max(0.5);
                            ui.horizontal_wrapped(|ui| {
                                for (lbl, mb) in [
                                    ("8 MB", 8.0f32),
                                    ("25 MB", 25.0),
                                    ("100 MB", 100.0),
                                    ("250 MB", 250.0),
                                    ("700 MB", 700.0),
                                    ("1.5 GB", 1536.0),
                                    ("4 GB", 4096.0),
                                ] {
                                    if ui.small_button(lbl).clicked() {
                                        self.export_settings.target_file_size_mb = mb;
                                    }
                                }
                            });
                            let dur_secs = self
                                .project
                                .total_duration()
                                .as_seconds_f64()
                                .max(0.5);
                            let act_aud = self
                                .project
                                .audio_configs
                                .iter()
                                .filter(|a| a.mode != AudioExportMode::Disabled)
                                .count();
                            if let Some(calc_kbps) = self
                                .export_settings
                                .effective_video_bitrate_kbps(dur_secs, act_aud)
                            {
                                ui.label(
                                    RichText::new(format!(
                                        "Auto-calculated video bitrate: ~{calc_kbps} kbps"
                                    ))
                                    .monospace()
                                    .size(11.0)
                                    .color(Color32::from_rgb(135, 205, 250)),
                                );
                            }
                        }
                    }

                    if enc_name.ends_with("_videotoolbox") {
                        ui.label(
                            RichText::new("Speed Preset: Hardware-managed (VideoToolbox)")
                                .size(12.0)
                                .color(Color32::GRAY),
                        );
                    } else if enc_name.ends_with("_amf") {
                        let amf_label = match self.export_settings.encoder_preset.as_str() {
                            "ultrafast" | "superfast" | "veryfast" | "faster" | "fast" => "Speed",
                            "medium" => "Balanced",
                            _ => "Quality",
                        };
                        egui::ComboBox::from_id_salt("enc_preset_combo")
                            .selected_text(format!("Quality Preset: {amf_label}"))
                            .show_ui(ui, |ui| {
                                for (val, label) in [
                                    ("fast", "Speed (fastest)"),
                                    ("medium", "Balanced"),
                                    ("slow", "Quality (best)"),
                                ] {
                                    ui.selectable_value(
                                        &mut self.export_settings.encoder_preset,
                                        val.to_string(),
                                        label,
                                    );
                                }
                            });
                    } else if enc_name.ends_with("_nvenc") {
                        let nv_label = match self.export_settings.encoder_preset.as_str() {
                            "ultrafast" | "superfast" | "veryfast" | "faster" | "fast" => "Fast",
                            "medium" => "Medium",
                            _ => "Slow (Quality)",
                        };
                        egui::ComboBox::from_id_salt("enc_preset_combo")
                            .selected_text(format!("Quality Preset: {nv_label}"))
                            .show_ui(ui, |ui| {
                                for (val, label) in [
                                    ("fast", "Fast"),
                                    ("medium", "Medium"),
                                    ("slow", "Slow (Quality)"),
                                ] {
                                    ui.selectable_value(
                                        &mut self.export_settings.encoder_preset,
                                        val.to_string(),
                                        label,
                                    );
                                }
                            });
                    } else {
                        egui::ComboBox::from_id_salt("enc_preset_combo")
                            .selected_text(format!("Speed Preset: {}", self.export_settings.encoder_preset))
                            .show_ui(ui, |ui| {
                                for p in [
                                    "ultrafast",
                                    "superfast",
                                    "veryfast",
                                    "faster",
                                    "fast",
                                    "medium",
                                    "slow",
                                    "slower",
                                    "veryslow",
                                ] {
                                    ui.selectable_value(
                                        &mut self.export_settings.encoder_preset,
                                        p.to_string(),
                                        p,
                                    );
                                }
                            });
                    }

                    ui.add_space(4.0);
                    egui::ComboBox::from_id_salt("pix_fmt_combo")
                        .selected_text(format!(
                            "Pixel Format: {}",
                            self.export_settings.pixel_format.ffmpeg_name()
                        ))
                        .show_ui(ui, |ui| {
                            for pf in VideoPixelFormat::ALL {
                                ui.selectable_value(
                                    &mut self.export_settings.pixel_format,
                                    pf,
                                    pf.label(),
                                );
                            }
                        });

                    if self.export_settings.supports_two_pass() {
                        ui.checkbox(
                            &mut self.export_settings.two_pass,
                            "🎯 True 2-Pass Encoding (Pass 1 stats analysis + Pass 2 bitrate allocation)",
                        );
                    }

                    ui.checkbox(
                        &mut self.export_settings.use_hwaccel_decode,
                        "Use hardware acceleration for decoding (-hwaccel auto)",
                    );
                });
            }
        }

        ui.add_space(10.0);
        ui.separator();
        ui.label(RichText::new("Audio Processing & Encoding:").strong());
        self.render_audio_encoding_section(ui, "export_tab");

        ui.add_space(12.0);
        if ui
            .checkbox(
                &mut self.settings.show_export_live_preview,
                "Show live encoding preview in Output pane (~2 fps)",
            )
            .changed()
        {
            let _ = self.settings.save(&self.paths);
            if let Some(job) = &self.export_job {
                job.set_preview_enabled(self.settings.show_export_live_preview);
            }
            if !self.settings.show_export_live_preview {
                self.export_preview_texture = None;
                self.export_preview_time = None;
            }
        }
        if let Some(prog) = &self.export_progress {
            ui.group(|ui| {
                ui.label(RichText::new("Exporting Video...").strong());
                ui.add(
                    egui::ProgressBar::new(prog.fraction)
                        .show_percentage()
                        .animate(true),
                );
                ui.label(
                    RichText::new(format!(
                        "{} / {}  |  {:.1} fps ({})  |  {:.2} MB",
                        prog.encoded_time,
                        prog.total_duration,
                        prog.fps,
                        prog.speed,
                        prog.size_bytes as f64 / (1024.0 * 1024.0)
                    ))
                    .monospace()
                    .size(11.5),
                );
                if let Some(job) = &self.export_job {
                    if ui
                        .button(
                            RichText::new("⏹ Cancel Export")
                                .color(Color32::from_rgb(255, 110, 110)),
                        )
                        .clicked()
                    {
                        job.cancel();
                    }
                }
            });
        } else if ui
            .add_enabled(
                self.project.is_loaded() && self.export_settings.encoders_available(&self.capabilities),
                egui::Button::new(
                    RichText::new("💾 Export Video Now... (Cmd/Ctrl+E)")
                        .size(14.5)
                        .strong(),
                )
                .min_size(Vec2::new(ui.available_width(), 34.0)),
            )
            .clicked()
        {
            self.trigger_export_dialog();
        }

        ui.add_space(10.0);
        ui.group(|ui| {
            ui.label(RichText::new("Animated GIF / WebP & Image Sequence Export").strong());
            ui.add(
                egui::Slider::new(&mut self.gif_fps, 5..=30)
                    .suffix(" fps")
                    .text("GIF/WebP Frame Rate"),
            );
            ui.add(
                egui::Slider::new(&mut self.gif_max_width, 160..=1920)
                    .suffix(" px")
                    .text("Max Width"),
            );
            ui.checkbox(&mut self.gif_loop, "Loop infinitely");

            let can_special_export = self.project.is_loaded() && self.export_job.is_none();
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(
                        can_special_export,
                        egui::Button::new("🎞 Export Animated GIF / WebP..."),
                    )
                    .clicked()
                {
                    if let Some(bins) = self.binaries.clone() {
                        let stem = self
                            .project
                            .primary_source()
                            .and_then(|s| s.path.file_stem())
                            .and_then(|s| s.to_str())
                            .unwrap_or("clip");
                        if let Some(out_path) = rfd::FileDialog::new()
                            .set_file_name(format!("{stem}.gif"))
                            .add_filter("Animated Image", &["gif", "webp"])
                            .save_file()
                        {
                            match start_animated_gif_or_webp_export_job(
                                bins,
                                self.project.clone(),
                                self.filters.clone(),
                                self.export_settings.export_selection_only,
                                self.gif_fps,
                                self.gif_max_width,
                                self.gif_loop,
                                out_path,
                            ) {
                                Ok(handle) => {
                                    self.export_job = Some(handle);
                                    self.set_status("Exporting animated GIF / WebP...", false);
                                }
                                Err(e) => {
                                    self.set_status(format!("GIF/WebP export failed: {e}"), true);
                                }
                            }
                        }
                    }
                }

                for (btn_lbl, ext) in [
                    ("🖼 Export PNG Sequence...", "png"),
                    ("🖼 Export JPEG Sequence...", "jpg"),
                ] {
                    if ui
                        .add_enabled(can_special_export, egui::Button::new(btn_lbl))
                        .clicked()
                    {
                        if let Some(bins) = self.binaries.clone() {
                            let prefix = self
                                .project
                                .primary_source()
                                .and_then(|s| s.path.file_stem())
                                .and_then(|s| s.to_str())
                                .unwrap_or("frame")
                                .to_string();
                            if let Some(dir_path) = rfd::FileDialog::new().pick_folder() {
                                match start_image_sequence_export_job(
                                    bins,
                                    self.project.clone(),
                                    self.filters.clone(),
                                    self.export_settings.export_selection_only,
                                    ext.to_string(),
                                    dir_path,
                                    prefix,
                                ) {
                                    Ok(handle) => {
                                        self.export_job = Some(handle);
                                        self.set_status(
                                            format!(
                                                "Exporting {} image sequence...",
                                                ext.to_ascii_uppercase()
                                            ),
                                            false,
                                        );
                                    }
                                    Err(e) => {
                                        self.set_status(
                                            format!("Image sequence export failed: {e}"),
                                            true,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            });
        });
    }

    fn render_audio_encoding_section(&mut self, ui: &mut Ui, id_prefix: &str) {
        let prev_mode = self.export_settings.audio_processing_mode;
        ui.radio_value(
            &mut self.export_settings.audio_processing_mode,
            AudioProcessingMode::DirectStreamCopy,
            "Direct Stream Copy (Lossless Audio Copy / Per-Track Mode)",
        );
        ui.radio_value(
            &mut self.export_settings.audio_processing_mode,
            AudioProcessingMode::FullProcessing,
            "Full Audio Processing (Re-encode + Gain / Resample / Normalize)",
        );
        ui.radio_value(
            &mut self.export_settings.audio_processing_mode,
            AudioProcessingMode::NoAudio,
            "No Audio (Mute / Strip All Audio Tracks)",
        );

        let primary_audio = self
            .project
            .audio_configs
            .first()
            .map(|c| (c.info.channels, c.info.sample_rate));
        let (source_channels, source_sr) = match primary_audio {
            Some((ch, sr)) => (Some(ch), Some(sr)),
            None => (None, None),
        };
        let global_profile = self
            .export_settings
            .audio_bitrate_profile(source_channels, source_sr);

        if self.export_settings.audio_processing_mode != prev_mode {
            match self.export_settings.audio_processing_mode {
                AudioProcessingMode::DirectStreamCopy => {
                    for cfg in &mut self.project.audio_configs {
                        cfg.mode = AudioExportMode::DirectStreamCopy;
                    }
                }
                AudioProcessingMode::FullProcessing => {
                    self.export_settings
                        .clamp_audio_bitrate(source_channels, source_sr);
                    let enc = self.export_settings.audio_encoder.clone();
                    let br = self.export_settings.audio_bitrate_kbps;
                    for cfg in &mut self.project.audio_configs {
                        if cfg.mode != AudioExportMode::Disabled {
                            cfg.mode = AudioExportMode::ReEncode {
                                codec: enc.clone(),
                                bitrate_kbps: br,
                            };
                        }
                    }
                }
                AudioProcessingMode::NoAudio => {}
            }
        }

        let audio_encoders = self.capabilities.preferred_audio_encoders();
        if self.export_settings.audio_processing_mode == AudioProcessingMode::FullProcessing {
            ui.add_space(6.0);
            ui.group(|ui| {
                ui.label(RichText::new("Audio Encoder, Format & Filters").strong());

                let mut picked_audio_enc: Option<String> = None;
                egui::ComboBox::from_id_salt(format!("{id_prefix}_global_aud_enc"))
                    .selected_text(if self.capabilities.has_encoder(&self.export_settings.audio_encoder) {
                        self.export_settings.audio_encoder.clone()
                    } else { "Select an available audio encoder...".into() })
                    .show_ui(ui, |ui| {
                        for enc in &audio_encoders {
                            let badge = if enc.is_hardware { " [HW]" } else { " [SW]" };
                            let selected = self.export_settings.audio_encoder == enc.name;
                            if ui
                                .selectable_label(
                                    selected,
                                    format!("{}{} — {}", enc.name, badge, enc.description),
                                )
                                .clicked()
                            {
                                picked_audio_enc = Some(enc.name.clone());
                            }
                        }
                    });
                if let Some(new_aud) = picked_audio_enc {
                    self.export_settings
                        .apply_recommended_defaults_for_audio_encoder_with_format(
                            &new_aud,
                            source_channels,
                            source_sr,
                        );
                    let br = self.export_settings.audio_bitrate_kbps;
                    for cfg in &mut self.project.audio_configs {
                        if matches!(cfg.mode, AudioExportMode::ReEncode { .. }) {
                            cfg.mode = AudioExportMode::ReEncode {
                                codec: new_aud.clone(),
                                bitrate_kbps: br,
                            };
                        }
                    }
                }

                if global_profile.is_lossless {
                    ui.label(
                        RichText::new("✔ Lossless / Uncompressed PCM (Bitrate not applicable)")
                            .size(11.0)
                            .color(Color32::from_rgb(125, 205, 160)),
                    );
                } else {
                    if ui
                        .add(
                            egui::Slider::new(
                                &mut self.export_settings.audio_bitrate_kbps,
                                global_profile.min_kbps..=global_profile.max_kbps,
                            )
                            .suffix(" kbps")
                            .text("Bitrate"),
                        )
                        .changed()
                    {
                        let enc = self.export_settings.audio_encoder.clone();
                        let br = self.export_settings.audio_bitrate_kbps;
                        for cfg in &mut self.project.audio_configs {
                            if matches!(cfg.mode, AudioExportMode::ReEncode { .. }) {
                                cfg.mode = AudioExportMode::ReEncode {
                                    codec: enc.clone(),
                                    bitrate_kbps: br,
                                };
                            }
                        }
                    }
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Presets:").size(11.0).weak());
                        for &preset_br in &global_profile.presets {
                            let active = self.export_settings.audio_bitrate_kbps == preset_br;
                            if ui.selectable_label(active, format!("{preset_br}k")).clicked() {
                                self.export_settings.audio_bitrate_kbps = preset_br;
                                let enc = self.export_settings.audio_encoder.clone();
                                for cfg in &mut self.project.audio_configs {
                                    if matches!(cfg.mode, AudioExportMode::ReEncode { .. }) {
                                        cfg.mode = AudioExportMode::ReEncode {
                                            codec: enc.clone(),
                                            bitrate_kbps: preset_br,
                                        };
                                    }
                                }
                            }
                        }
                    });

                    if let Some(notice) = global_profile.notice {
                        ui.label(
                            RichText::new(format!("ℹ {notice}"))
                                .size(11.0)
                                .color(Color32::from_rgb(235, 185, 95)),
                        );
                    }
                }

                let prev_sr = self.export_settings.audio_sample_rate;
                ui.horizontal(|ui| {
                    ui.label("Sample Rate:");
                    let sr_label = match self.export_settings.audio_sample_rate {
                        None => "Keep Source".to_string(),
                        Some(sr) => format!("{sr} Hz"),
                    };
                    egui::ComboBox::from_id_salt(format!("{id_prefix}_aud_sr"))
                        .selected_text(sr_label)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut self.export_settings.audio_sample_rate,
                                None,
                                "Keep Source Sample Rate",
                            );
                            for (sr, desc) in [
                                (48_000u32, "48000 Hz (48 kHz Video Standard)"),
                                (44_100, "44100 Hz (44.1 kHz CD Audio)"),
                                (96_000, "96000 Hz (96 kHz Studio Hi-Res)"),
                                (32_000, "32000 Hz (32 kHz Broadcast)"),
                                (24_000, "24000 Hz (24 kHz Voice)"),
                            ] {
                                ui.selectable_value(
                                    &mut self.export_settings.audio_sample_rate,
                                    Some(sr),
                                    desc,
                                );
                            }
                        });
                });
                if self.export_settings.audio_sample_rate != prev_sr {
                    self.export_settings
                        .clamp_audio_bitrate(source_channels, source_sr);
                    let br = self.export_settings.audio_bitrate_kbps;
                    for cfg in &mut self.project.audio_configs {
                        if let AudioExportMode::ReEncode { bitrate_kbps, .. } = &mut cfg.mode {
                            *bitrate_kbps = br;
                        }
                    }
                }

                let prev_ch = self.export_settings.audio_channels;
                ui.horizontal(|ui| {
                    ui.label("Channels:");
                    egui::ComboBox::from_id_salt(format!("{id_prefix}_aud_ch"))
                        .selected_text(self.export_settings.audio_channels.label())
                        .show_ui(ui, |ui| {
                            for ch in AudioChannelMode::ALL {
                                ui.selectable_value(
                                    &mut self.export_settings.audio_channels,
                                    ch,
                                    ch.label(),
                                );
                            }
                        });
                });
                if self.export_settings.audio_channels != prev_ch {
                    self.export_settings
                        .clamp_audio_bitrate(source_channels, source_sr);
                    let br = self.export_settings.audio_bitrate_kbps;
                    for cfg in &mut self.project.audio_configs {
                        if let AudioExportMode::ReEncode { bitrate_kbps, .. } = &mut cfg.mode {
                            *bitrate_kbps = br;
                        }
                    }
                }

                ui.horizontal(|ui| {
                    ui.add(
                        egui::Slider::new(&mut self.export_settings.audio_volume_db, -20.0..=20.0)
                            .step_by(0.5)
                            .suffix(" dB")
                            .text("Gain"),
                    );
                    if self.export_settings.audio_volume_db.abs() > 0.05
                        && ui.small_button("0 dB").clicked()
                    {
                        self.export_settings.audio_volume_db = 0.0;
                    }
                });

                ui.checkbox(
                    &mut self.export_settings.audio_normalize_loudness,
                    "EBU R128 Loudness Normalization (-16 LUFS / -1.5 dBTP)",
                );
                ui.horizontal(|ui| {
                    ui.label("High-Pass Rumble Cut:");
                    ui.selectable_value(&mut self.export_settings.audio_highpass_hz, None, "Off");
                    ui.selectable_value(
                        &mut self.export_settings.audio_highpass_hz,
                        Some(80),
                        "80 Hz",
                    );
                    ui.selectable_value(
                        &mut self.export_settings.audio_highpass_hz,
                        Some(120),
                        "120 Hz",
                    );
                });
                ui.checkbox(
                    &mut self.export_settings.audio_denoise_afftdn,
                    "FFT Audio Denoise (afftdn hiss/hum reduction)",
                );
                ui.checkbox(
                    &mut self.export_settings.audio_ai_voice_isolate,
                    "AI Voice Isolation (RNNoise - Built-in Neural)",
                );
                if self.export_settings.audio_ai_voice_isolate {
                    ui.add(
                        egui::Slider::new(
                            &mut self.export_settings.audio_ai_voice_mix,
                            0.0..=1.0,
                        )
                        .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                        .text("Isolation Strength"),
                    );
                    ui.label(
                        RichText::new("Built-in 48 kHz pure-Rust RNNoise; no download required.")
                            .small()
                            .color(Color32::from_rgb(130, 210, 255)),
                    );
                }
                ui.checkbox(
                    &mut self.export_settings.audio_compressor,
                    "Dynamics Compressor (even out speech & peaks)",
                );

                ui.horizontal(|ui| {
                    let can_lufs = !self.is_measuring_loudness
                        && self
                            .project
                            .primary_source()
                            .map(|c| !c.audio_streams.is_empty())
                            .unwrap_or(false);
                    if ui
                        .add_enabled(can_lufs, egui::Button::new("📏 Measure LUFS & True Peak"))
                        .clicked()
                    {
                        if let (Some(bins), Some(clip)) = (
                            self.binaries.clone(),
                            self.project.primary_source().cloned(),
                        ) {
                            if let Some(a_stream) = clip.audio_streams.first() {
                                let a_idx = a_stream.stream_index;
                                let dur = self
                                    .project
                                    .total_duration()
                                    .as_seconds_f64()
                                    .clamp(0.5, 120.0);
                                let (tx, rx) = mpsc::channel();
                                self.loudness_rx = Some(rx);
                                self.is_measuring_loudness = true;
                                self.set_status("Scanning audio loudness (EBU R128)...", false);
                                thread::Builder::new()
                                    .name("cutdub-lufs-scan".into())
                                    .spawn(move || {
                                        let res = measure_audio_loudness(
                                            &bins,
                                            &clip.path,
                                            a_idx,
                                            TimestampUs::ZERO,
                                            dur,
                                        )
                                        .map_err(|e| e.to_string());
                                        let _ = tx.send(res);
                                    })
                                    .ok();
                            }
                        }
                    }
                    if self.is_measuring_loudness {
                        ui.spinner();
                    }
                });
                if let Some(rep) = &self.loudness_report {
                    ui.label(
                        RichText::new(format!(
                            "Measured: {:.1} LUFS  |  True Peak: {:.1} dBTP  |  LRA: {:.1} LU",
                            rep.integrated_lufs, rep.true_peak_dbtp, rep.lra_lu
                        ))
                        .monospace()
                        .size(11.0)
                        .color(Color32::from_rgb(130, 215, 185)),
                    );
                }
            });
        }

        if self.export_settings.audio_processing_mode != AudioProcessingMode::NoAudio {
            ui.add_space(4.0);
            if self.project.audio_configs.is_empty() {
                ui.label(RichText::new("No audio streams present in loaded source.").weak());
            } else {
                for (idx, cfg) in self.project.audio_configs.iter_mut().enumerate() {
                    ui.group(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "Track #{idx} (Stream #{}) — {} {}Hz {}ch {}",
                                cfg.info.stream_index,
                                cfg.info.codec_name.to_uppercase(),
                                cfg.info.sample_rate,
                                cfg.info.channels,
                                cfg.info.language.as_deref().unwrap_or("")
                            ))
                            .strong(),
                        );

                        ui.horizontal(|ui| {
                            let is_copy = matches!(cfg.mode, AudioExportMode::DirectStreamCopy);
                            let is_reenc = matches!(cfg.mode, AudioExportMode::ReEncode { .. });
                            let is_dis = matches!(cfg.mode, AudioExportMode::Disabled);

                            if ui.selectable_label(is_copy, "Stream Copy").clicked() {
                                cfg.mode = AudioExportMode::DirectStreamCopy;
                            }
                            if ui.selectable_label(is_reenc, "Re-encode").clicked() {
                                cfg.mode = AudioExportMode::ReEncode {
                                    codec: self.export_settings.audio_encoder.clone(),
                                    bitrate_kbps: self.export_settings.audio_bitrate_kbps,
                                };
                            }
                            if ui.selectable_label(is_dis, "Disable").clicked() {
                                cfg.mode = AudioExportMode::Disabled;
                            }
                        });

                        if let AudioExportMode::ReEncode {
                            codec,
                            bitrate_kbps,
                        } = &mut cfg.mode
                        {
                            let track_ch = self
                                .export_settings
                                .audio_channels
                                .channel_count()
                                .unwrap_or(cfg.info.channels);
                            let track_sr = self
                                .export_settings
                                .audio_sample_rate
                                .unwrap_or(cfg.info.sample_rate);
                            let mut track_profile = redub_export::audio_bitrate_profile(
                                codec,
                                Some(track_sr),
                                track_ch,
                            );

                            ui.horizontal(|ui| {
                                ui.label("Codec:");
                                let mut track_enc_changed = false;
                                egui::ComboBox::from_id_salt(format!("{id_prefix}_aud_enc_{idx}"))
                                    .selected_text(codec.clone())
                                    .show_ui(ui, |ui| {
                                        for enc in &audio_encoders {
                                            if ui
                                                .selectable_value(
                                                    codec,
                                                    enc.name.clone(),
                                                    &enc.name,
                                                )
                                                .clicked()
                                            {
                                                track_enc_changed = true;
                                            }
                                        }
                                    });
                                if track_enc_changed {
                                    track_profile = redub_export::audio_bitrate_profile(
                                        codec,
                                        Some(track_sr),
                                        track_ch,
                                    );
                                    if !track_profile.is_lossless {
                                        *bitrate_kbps = track_profile.default_kbps;
                                    }
                                }

                                if is_lossless_or_pcm_audio_encoder(codec) {
                                    ui.label(RichText::new("Lossless / PCM").size(11.0).weak());
                                } else {
                                    *bitrate_kbps = (*bitrate_kbps)
                                        .clamp(track_profile.min_kbps, track_profile.max_kbps);
                                    ui.add(
                                        egui::DragValue::new(bitrate_kbps)
                                            .range(track_profile.min_kbps..=track_profile.max_kbps)
                                            .speed(8)
                                            .suffix(" kbps"),
                                    );
                                    for &p_br in &track_profile.presets {
                                        if ui
                                            .selectable_label(
                                                *bitrate_kbps == p_br,
                                                format!("{p_br}k"),
                                            )
                                            .clicked()
                                        {
                                            *bitrate_kbps = p_br;
                                        }
                                    }
                                }
                            });

                            if let Some(notice) = track_profile.notice {
                                ui.label(
                                    RichText::new(format!("ℹ {notice}"))
                                        .size(10.5)
                                        .color(Color32::from_rgb(235, 185, 95)),
                                );
                            }
                        }

                        ui.horizontal(|ui| {
                            ui.label("Sync Delay:");
                            ui.add(
                                egui::DragValue::new(&mut cfg.delay_ms)
                                    .range(-5000..=5000)
                                    .speed(5)
                                    .suffix(" ms"),
                            );
                            if cfg.delay_ms != 0 && ui.small_button("Reset").clicked() {
                                cfg.delay_ms = 0;
                            }
                        });
                    });
                }
            }

            ui.add_space(4.0);
            ui.group(|ui| {
                ui.label(RichText::new("External Audio Track (Audio from Other File)").strong());
                if let Some(ext_path) = self.project.external_audio_path.clone() {
                    let fname = ext_path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("external_audio");
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!("🎵 {fname}"))
                                .monospace()
                                .color(Color32::from_rgb(125, 215, 165)),
                        );
                        if ui.small_button("✖ Remove").clicked() {
                            self.project.external_audio_path = None;
                        }
                    });
                    ui.checkbox(
                        &mut self.project.replace_source_audio_with_external,
                        "Replace source audio track(s) (uncheck to mux as an additional track)",
                    );
                } else if ui.button("📂 Load External Audio File (.wav / .mp3 / .flac / .m4a)...").clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter(
                            "Audio Files",
                            &["wav", "mp3", "flac", "m4a", "aac", "opus", "ogg", "ac3"],
                        )
                        .pick_file()
                    {
                        self.project.external_audio_path = Some(path);
                    }
                }
            });

            if self.project.is_loaded() && self.export_job.is_none() {
                ui.add_space(4.0);
                if ui
                    .button("🎧 Export Audio Only (.wav / .mp3 / .flac / .opus / .m4a)...")
                    .on_hover_text("Extract or transcode audio from the active selection/timeline without video")
                    .clicked()
                {
                    if let (Some(bins), Some(src)) =
                        (self.binaries.clone(), self.project.primary_source().cloned())
                    {
                        let stem = src
                            .path
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("audio");
                        if let Some(out_path) = rfd::FileDialog::new()
                            .set_file_name(format!("{stem}_audio.mp3"))
                            .add_filter("MP3 Audio (.mp3)", &["mp3"])
                            .add_filter("WAV Uncompressed (.wav)", &["wav"])
                            .add_filter("FLAC Lossless (.flac)", &["flac"])
                            .add_filter("Opus Audio (.opus)", &["opus"])
                            .add_filter("AAC / M4A (.m4a)", &["m4a"])
                            .save_file()
                        {
                            match start_audio_only_export_job(
                                bins,
                                self.project.clone(),
                                self.filters.clone(),
                                self.export_settings.clone(),
                                out_path,
                            ) {
                                Ok(handle) => {
                                    self.export_job = Some(handle);
                                    self.set_status("Started audio-only export...", false);
                                }
                                Err(e) => {
                                    self.set_status(format!("Audio export failed: {e}"), true);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn render_batch_panel(&mut self, ui: &mut Ui) {
        ui.heading("Batch Processing Queue");
        ui.label(
            RichText::new(
                "Process multiple video files through the active Filter Pipeline and Export Settings.",
            )
            .weak()
            .size(12.0),
        );
        ui.add_space(6.0);

        ui.horizontal(|ui| {
            if ui.button("➕ Add Video Files...").clicked() {
                if let Some(files) = rfd::FileDialog::new()
                    .add_filter("Video Files", &["mp4", "mkv", "mov", "avi", "webm"])
                    .pick_files()
                {
                    let ext = self.export_settings.container.extension();
                    for path in files {
                        let out_dir = self
                            .batch_output_dir
                            .clone()
                            .or_else(|| path.parent().map(|p| p.to_path_buf()))
                            .unwrap_or_else(|| self.paths.cache_dir.clone());
                        let stem = path
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("video");
                        let out_path = out_dir.join(format!("{stem}_batch.{ext}"));
                        let next_id = self.batch_items.len() + 1;
                        self.batch_items.push(BatchJobItem {
                            id: next_id,
                            input_path: path,
                            output_path: out_path,
                            status: BatchItemStatus::Pending,
                        });
                    }
                }
            }
            if ui.button("📁 Output Folder...").clicked() {
                if let Some(folder) = rfd::FileDialog::new().pick_folder() {
                    let ext = self.export_settings.container.extension();
                    for item in &mut self.batch_items {
                        let stem = item
                            .input_path
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("video");
                        item.output_path = folder.join(format!("{stem}_batch.{ext}"));
                    }
                    self.batch_output_dir = Some(folder);
                }
            }
            if !self.batch_items.is_empty()
                && self.batch_job.is_none()
                && ui.button("🗑 Clear").clicked()
            {
                self.batch_items.clear();
            }
        });

        if let Some(dir) = &self.batch_output_dir {
            ui.label(RichText::new(format!("Output dir: {}", dir.display())).monospace().size(11.0));
        }

        ui.add_space(6.0);
        if self.batch_items.is_empty() {
            ui.label(RichText::new("Queue is empty. Add video files above to begin.").weak());
        } else {
            let mut remove_idx = None;
            for (idx, item) in self.batch_items.iter().enumerate() {
                ui.group(|ui| {
                    ui.horizontal(|ui| {
                        let name = item
                            .input_path
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("file");
                        ui.label(RichText::new(format!("#{} {name}", idx + 1)).strong());
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if self.batch_job.is_none() && ui.small_button("✖").clicked() {
                                remove_idx = Some(idx);
                            }
                        });
                    });
                    match &item.status {
                        BatchItemStatus::Pending => {
                            ui.label(RichText::new("Status: Queued").weak());
                        }
                        BatchItemStatus::Running { fraction } => {
                            ui.add(egui::ProgressBar::new(*fraction).show_percentage());
                        }
                        BatchItemStatus::Completed { duration } => {
                            ui.label(
                                RichText::new(format!("✔ Completed ({duration})"))
                                    .color(Color32::from_rgb(110, 220, 140)),
                            );
                        }
                        BatchItemStatus::Failed(err) => {
                            ui.label(
                                RichText::new(format!("✖ Failed: {err}"))
                                    .color(Color32::from_rgb(255, 110, 110)),
                            );
                        }
                        BatchItemStatus::Cancelled => {
                            ui.label(RichText::new("Cancelled").weak());
                        }
                    }
                });
            }
            if let Some(i) = remove_idx {
                self.batch_items.remove(i);
            }

            ui.add_space(8.0);
            if let Some(job) = &self.batch_job {
                if ui
                    .button(
                        RichText::new("⏹ Cancel Batch Queue")
                            .color(Color32::from_rgb(255, 110, 110)),
                    )
                    .clicked()
                {
                    job.cancel();
                }
            } else if ui
                .button(
                    RichText::new(format!(
                        "▶ Start Batch Processing ({} file(s))",
                        self.batch_items.len()
                    ))
                    .strong(),
                )
                .clicked()
            {
                if let Some(bins) = self.binaries.clone() {
                    for item in &mut self.batch_items {
                        item.status = BatchItemStatus::Pending;
                    }
                    match start_batch_queue(
                        bins,
                        self.batch_items.clone(),
                        self.filters.clone(),
                        self.export_settings.clone(),
                    ) {
                        Ok(handle) => {
                            self.batch_job = Some(handle);
                            self.set_status("Started batch processing queue...", false);
                        }
                        Err(e) => {
                            self.set_status(format!("Failed to start batch queue: {e}"), true);
                        }
                    }
                }
            }
        }
    }

    fn render_edl_panel(&mut self, ui: &mut Ui) {
        ui.heading("Edit Decision List (EDL)");
        ui.label(
            RichText::new(
                "Non-destructive timeline segments referencing underlying source media.",
            )
            .weak()
            .size(12.0),
        );
        ui.add_space(6.0);

        if self.project.segments.is_empty() {
            ui.label("No active segments.");
            return;
        }

        ui.horizontal(|ui| {
            if ui
                .add_enabled(self.project.is_loaded(), egui::Button::new("✂ Split Segment at Playhead (S)"))
                .clicked()
            {
                match self.project.split_at_current_frame() {
                    Ok(()) => self.set_status(
                        format!("Split segment at frame #{}", self.project.current_frame),
                        false,
                    ),
                    Err(e) => self.set_status(format!("Split: {e}"), true),
                }
            }
        });
        ui.add_space(4.0);

        let mut v_cursor = 0u64;
        let mut jump_to = None;
        let mut seg_action: Option<(usize, &str)> = None;
        let seg_count = self.project.segments.len();
        for (idx, seg) in self.project.segments.iter().enumerate() {
            let count = seg.frame_count();
            let v_start = v_cursor;
            let v_end = v_cursor + count;
            v_cursor = v_end;

            let src_name = self
                .project
                .source_by_id(seg.source_id)
                .and_then(|s| s.path.file_name())
                .and_then(|s| s.to_str())
                .unwrap_or("source");

            ui.group(|ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("Segment #{idx}")).strong());
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui
                            .add_enabled(seg_count > 1, egui::Button::new("✖").small())
                            .on_hover_text("Remove segment (Undoable)")
                            .clicked()
                        {
                            seg_action = Some((idx, "remove"));
                        }
                        if ui
                            .small_button("📋")
                            .on_hover_text("Duplicate segment")
                            .clicked()
                        {
                            seg_action = Some((idx, "dup"));
                        }
                        if ui
                            .add_enabled(idx + 1 < seg_count, egui::Button::new("⬇").small())
                            .on_hover_text("Move segment later")
                            .clicked()
                        {
                            seg_action = Some((idx, "down"));
                        }
                        if ui
                            .add_enabled(idx > 0, egui::Button::new("⬆").small())
                            .on_hover_text("Move segment earlier")
                            .clicked()
                        {
                            seg_action = Some((idx, "up"));
                        }
                        if ui.small_button("Seek").clicked() {
                            jump_to = Some(v_start);
                        }
                    });
                });
                ui.label(format!("Source: {src_name} (ID #{})", seg.source_id));
                ui.label(
                    RichText::new(format!(
                        "Source Frames: {}..{} ({} frames)",
                        seg.start_frame,
                        seg.end_frame.saturating_sub(1),
                        count
                    ))
                    .monospace()
                    .size(11.5),
                );
                ui.label(
                    RichText::new(format!(
                        "Timeline Frames: {}..{}",
                        v_start,
                        v_end.saturating_sub(1)
                    ))
                    .monospace()
                    .size(11.5)
                    .weak(),
                );
            });
        }

        if let Some((idx, act)) = seg_action {
            let res = match act {
                "up" => self.project.move_segment(idx, -1),
                "down" => self.project.move_segment(idx, 1),
                "dup" => self.project.duplicate_segment(idx),
                "remove" => self.project.remove_segment(idx),
                _ => Ok(()),
            };
            match res {
                Ok(()) => self.displayed_frame_key = None,
                Err(e) => self.set_status(format!("Segment edit: {e}"), true),
            }
        }
        if let Some(target) = jump_to {
            self.playback.pause();
            self.project.current_frame = target;
        }

        ui.add_space(12.0);
        ui.separator();
        ui.heading("Timeline Markers & Split Export");
        ui.label(
            RichText::new(
                "Press 'M' on the timeline to place bookmarks, or split & export the timeline into numbered sub-clips at every marker.",
            )
            .weak()
            .size(11.5),
        );
        ui.horizontal_wrapped(|ui| {
            if ui.button("🔖 Toggle Marker Here (M)").clicked() {
                self.project.toggle_marker_at_current();
            }
            if !self.scene_markers.is_empty()
                && ui
                    .button("Convert Detected Scene Cuts -> Markers")
                    .clicked()
            {
                for (i, sm) in self.scene_markers.iter().enumerate() {
                    let f = self.project.virtual_timestamp_to_frame(sm.timestamp);
                    self.project
                        .add_or_update_marker(f, format!("Scene_{:02}", i + 1));
                }
            }
            if !self.project.markers.is_empty() && ui.small_button("Clear Markers").clicked() {
                self.project.markers.clear();
            }
        });

        if !self.project.markers.is_empty() {
            let mut seek_m = None;
            let mut del_m = None;
            for (idx, bm) in self.project.markers.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!("#{} (F:{})", idx + 1, bm.frame))
                            .monospace()
                            .color(Color32::from_rgb(80, 235, 195)),
                    );
                    ui.text_edit_singleline(&mut bm.label);
                    if ui.small_button("Seek").clicked() {
                        seek_m = Some(bm.frame);
                    }
                    if ui.small_button("✖").clicked() {
                        del_m = Some(idx);
                    }
                });
            }
            if let Some(f) = seek_m {
                self.playback.pause();
                self.project.current_frame = f;
            }
            if let Some(i) = del_m {
                self.project.markers.remove(i);
            }

            let clip_ranges = self.project.split_clip_ranges();
            if clip_ranges.len() > 1 && self.export_job.is_none() {
                ui.add_space(4.0);
                if ui
                    .button(
                        RichText::new(format!(
                            "✂ Split & Export {} Sub-Clips by Markers...",
                            clip_ranges.len()
                        ))
                        .strong()
                        .color(Color32::from_rgb(130, 225, 165)),
                    )
                    .clicked()
                {
                    if let (Some(bins), Some(src)) =
                        (self.binaries.clone(), self.project.primary_source().cloned())
                    {
                        let ext = self.export_settings.container.extension();
                        let stem = src
                            .path
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("clip");
                        if let Some(base_out) = rfd::FileDialog::new()
                            .set_file_name(format!("{stem}.{ext}"))
                            .add_filter("Video", &[ext])
                            .save_file()
                        {
                            match start_split_by_markers_export_job(
                                bins,
                                self.project.clone(),
                                self.filters.clone(),
                                self.export_settings.clone(),
                                base_out,
                            ) {
                                Ok(handle) => {
                                    self.export_job = Some(handle);
                                    self.set_status(
                                        format!(
                                            "Splitting & exporting {} sub-clips by markers...",
                                            clip_ranges.len()
                                        ),
                                        false,
                                    );
                                }
                                Err(e) => {
                                    self.set_status(format!("Split export failed: {e}"), true);
                                }
                            }
                        }
                    }
                }
            }
        }

        ui.add_space(12.0);
        ui.separator();
        ui.heading("Scene Change & Black-Frame Detector");
        ui.label(
            RichText::new(
                "Uses FFmpeg scdet & blackdetect on a fast 160×90 proxy stream to locate cuts and commercial fades.",
            )
            .weak()
            .size(11.5),
        );
        ui.add_space(4.0);
        ui.add(
            egui::Slider::new(&mut self.scene_threshold, 5.0..=35.0)
                .text("Scene Cut Threshold"),
        );
        ui.add(
            egui::Slider::new(&mut self.min_black_duration, 0.10..=2.0)
                .suffix(" s")
                .text("Min Black Duration"),
        );

        ui.horizontal(|ui| {
            let can_scan = self.project.is_loaded() && !self.is_scanning_scenes;
            if ui
                .add_enabled(
                    can_scan,
                    egui::Button::new("🔍 Scan Selection / 60s Window"),
                )
                .on_hover_text("Scan the active selection (or a 60s window around the playhead)")
                .clicked()
            {
                if let (Some(bins), Some(clip)) = (
                    self.binaries.clone(),
                    self.project.primary_source().cloned(),
                ) {
                    let (start_pts, dur_secs) = if let Some((s, e)) = self.project.selection_range()
                    {
                        let sp = self
                            .project
                            .resolve_frame(s)
                            .map(|r| r.source_pts)
                            .unwrap_or(TimestampUs::ZERO);
                        let ep = self
                            .project
                            .resolve_frame(e.saturating_sub(1))
                            .map(|r| r.source_pts)
                            .unwrap_or(TimestampUs(sp.0 + 60_000_000));
                        (sp, ((ep.0 - sp.0).max(1_000_000) as f64) / 1_000_000.0)
                    } else {
                        let cur = self
                            .project
                            .resolve_frame(self.project.current_frame)
                            .map(|r| r.source_pts)
                            .unwrap_or(TimestampUs::ZERO);
                        (cur, 60.0)
                    };
                    let thresh = self.scene_threshold;
                    let b_dur = self.min_black_duration;
                    let (tx, rx) = mpsc::channel();
                    self.scene_scan_rx = Some(rx);
                    self.is_scanning_scenes = true;
                    self.set_status("Scanning for scene cuts and black frames...", false);
                    thread::Builder::new()
                        .name("cutdub-scene-detector".into())
                        .spawn(move || {
                            if let Ok(markers) = detect_scenes_and_black_frames(
                                &bins,
                                &clip.path,
                                clip.video_stream_index,
                                start_pts,
                                dur_secs,
                                thresh,
                                b_dur,
                            ) {
                                let _ = tx.send(markers);
                            } else {
                                let _ = tx.send(Vec::new());
                            }
                        })
                        .ok();
                }
            }

            if !self.scene_markers.is_empty() && ui.small_button("Clear").clicked() {
                self.scene_markers.clear();
            }
        });

        ui.add_space(6.0);
        ui.separator();
        ui.heading("Audio Silence Detector & Auto-Ripple Cut");
        ui.add(
            egui::Slider::new(&mut self.silence_noise_db, -60.0..=-15.0)
                .suffix(" dB")
                .text("Silence Floor"),
        );
        ui.add(
            egui::Slider::new(&mut self.min_silence_duration, 0.15..=5.0)
                .suffix(" s")
                .text("Min Silence Duration"),
        );
        ui.horizontal_wrapped(|ui| {
            let can_scan_audio = self.project.is_loaded()
                && !self.is_scanning_scenes
                && self
                    .project
                    .primary_source()
                    .map(|c| !c.audio_streams.is_empty())
                    .unwrap_or(false);
            if ui
                .add_enabled(can_scan_audio, egui::Button::new("🔇 Scan Audio Silence"))
                .on_hover_text("Scan the active selection (or up to 300s / 60s window) for silent passages")
                .clicked()
            {
                if let (Some(bins), Some(clip)) = (
                    self.binaries.clone(),
                    self.project.primary_source().cloned(),
                ) {
                    if let Some(a_stream) = clip.audio_streams.first() {
                        let audio_idx = a_stream.stream_index;
                        let (start_pts, dur_secs) =
                            if let Some((s, e)) = self.project.selection_range() {
                                let sp = self
                                    .project
                                    .resolve_frame(s)
                                    .map(|r| r.source_pts)
                                    .unwrap_or(TimestampUs::ZERO);
                                let ep = self
                                    .project
                                    .resolve_frame(e.saturating_sub(1))
                                    .map(|r| r.source_pts)
                                    .unwrap_or(TimestampUs(sp.0 + 60_000_000));
                                (sp, ((ep.0 - sp.0).max(1_000_000) as f64) / 1_000_000.0)
                            } else {
                                let total_s = self.project.total_duration().as_seconds_f64();
                                if total_s <= 300.0 {
                                    (TimestampUs::ZERO, total_s.max(0.5))
                                } else {
                                    let cur = self
                                        .project
                                        .resolve_frame(self.project.current_frame)
                                        .map(|r| r.source_pts)
                                        .unwrap_or(TimestampUs::ZERO);
                                    (cur, 60.0)
                                }
                            };
                        let noise_db = self.silence_noise_db;
                        let min_sil = self.min_silence_duration;
                        let (tx, rx) = mpsc::channel();
                        self.scene_scan_rx = Some(rx);
                        self.is_scanning_scenes = true;
                        self.set_status("Scanning audio stream for silent passages...", false);
                        thread::Builder::new()
                            .name("cutdub-silence-detector".into())
                            .spawn(move || {
                                if let Ok(markers) = detect_audio_silence(
                                    &bins,
                                    &clip.path,
                                    audio_idx,
                                    start_pts,
                                    dur_secs,
                                    noise_db,
                                    min_sil,
                                ) {
                                    let _ = tx.send(markers);
                                } else {
                                    let _ = tx.send(Vec::new());
                                }
                            })
                            .ok();
                    }
                }
            }

            let cuttable_count = self
                .scene_markers
                .iter()
                .filter(|m| {
                    matches!(
                        m.kind,
                        SceneMarkerKind::BlackSegment { .. } | SceneMarkerKind::AudioSilence { .. }
                    )
                })
                .count();
            if ui
                .add_enabled(
                    self.project.is_loaded() && cuttable_count > 0,
                    egui::Button::new(format!(
                        "✂ Auto-Cut {cuttable_count} Black/Silent Segment(s) (Undoable)"
                    )),
                )
                .on_hover_text("Ripple-delete all detected Black Segments and Audio Silences (Cmd/Ctrl+Z to undo)")
                .clicked()
            {
                let ranges: Vec<(TimestampUs, TimestampUs)> = self
                    .scene_markers
                    .iter()
                    .filter_map(|m| match m.kind {
                        SceneMarkerKind::BlackSegment { duration_secs }
                        | SceneMarkerKind::AudioSilence { duration_secs } => {
                            let end_us =
                                m.timestamp.0 + (duration_secs as f64 * 1_000_000.0).round() as i64;
                            Some((m.timestamp, TimestampUs(end_us)))
                        }
                        SceneMarkerKind::SceneCut { .. } => None,
                    })
                    .collect();
                match self.project.remove_virtual_time_ranges(&ranges) {
                    Ok(removed_frames) => {
                        self.scene_markers.clear();
                        self.playback.pause();
                        self.source_texture = None;
                self.output_texture = None;
                self.displayed_frame_key = None;
                        self.set_status(
                            format!(
                                "Ripple-cut {removed_frames} frames across {} black/silent segment(s) (Cmd/Ctrl+Z to Undo).",
                                ranges.len()
                            ),
                            false,
                        );
                    }
                    Err(e) => {
                        self.set_status(format!("Auto-cut failed: {e}"), true);
                    }
                }
            }
        });

        if self.is_scanning_scenes {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Analyzing media stream for scene cuts, black frames & silences...");
            });
        } else if !self.scene_markers.is_empty() {
            ui.add_space(4.0);
            ui.label(
                RichText::new(format!(
                    "Detected {} marker(s) (shown on timeline):",
                    self.scene_markers.len()
                ))
                .strong()
                .size(12.0),
            );
            let mut seek_ts = None;
            let mut mark_in_ts = None;
            let mut mark_out_ts = None;
            for (m_idx, marker) in self.scene_markers.iter().enumerate() {
                ui.group(|ui| {
                    ui.horizontal(|ui| {
                        match marker.kind {
                            SceneMarkerKind::SceneCut { score } => {
                                ui.label(
                                    RichText::new(format!(
                                        "🎬 #{} Scene Cut (Score {:.1})",
                                        m_idx + 1,
                                        score
                                    ))
                                    .color(Color32::from_rgb(235, 130, 230))
                                    .strong(),
                                );
                            }
                            SceneMarkerKind::BlackSegment { duration_secs } => {
                                ui.label(
                                    RichText::new(format!(
                                        "⬛ #{} Black Segment ({:.2}s)",
                                        m_idx + 1,
                                        duration_secs
                                    ))
                                    .color(Color32::from_rgb(100, 220, 240))
                                    .strong(),
                                );
                            }
                            SceneMarkerKind::AudioSilence { duration_secs } => {
                                ui.label(
                                    RichText::new(format!(
                                        "🔇 #{} Audio Silence ({:.2}s)",
                                        m_idx + 1,
                                        duration_secs
                                    ))
                                    .color(Color32::from_rgb(250, 185, 75))
                                    .strong(),
                                );
                            }
                        }
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui.small_button("Out ]").clicked() {
                                mark_out_ts = Some(marker.timestamp);
                            }
                            if ui.small_button("[ In").clicked() {
                                mark_in_ts = Some(marker.timestamp);
                            }
                            if ui.small_button("Seek").clicked() {
                                seek_ts = Some(marker.timestamp);
                            }
                        });
                    });
                    let f_num = self.project.virtual_timestamp_to_frame(marker.timestamp);
                    ui.label(
                        RichText::new(format!("Frame #{f_num}  |  {}", marker.timestamp))
                            .monospace()
                            .size(11.0)
                            .weak(),
                    );
                });
            }
            if let Some(ts) = seek_ts {
                self.playback.pause();
                self.project.current_frame = self.project.virtual_timestamp_to_frame(ts);
            }
            if let Some(ts) = mark_in_ts {
                self.playback.pause();
                self.project.current_frame = self.project.virtual_timestamp_to_frame(ts);
                self.project.set_mark_in();
            }
            if let Some(ts) = mark_out_ts {
                self.playback.pause();
                self.project.current_frame = self.project.virtual_timestamp_to_frame(ts);
                self.project.set_mark_out();
            }
        }
    }

    fn render_dialogs(&mut self, ctx: &Context) {
        // 1. Go to Frame / Timestamp
        if self.show_goto_dialog {
            let mut open = self.show_goto_dialog;
            let mut jump_frame = false;
            let mut jump_time = false;
            let mut render_goto_body = |ui: &mut Ui| {
                ui.horizontal(|ui| {
                    ui.label("Frame Number:");
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut self.goto_frame_input).desired_width(140.0),
                    );
                    let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                    if ui.button("Jump to Frame").clicked() || enter {
                        jump_frame = true;
                    }
                });
                ui.separator();
                ui.horizontal(|ui| {
                    ui.label("Timestamp (HH:MM:SS.mmm):");
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut self.goto_time_input).desired_width(140.0),
                    );
                    let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                    if ui.button("Jump to Time").clicked() || enter {
                        jump_time = true;
                    }
                });
            };

            let vp_id = egui::ViewportId::from_hash_of("cutdub_dialog_goto");
            let builder = egui::ViewportBuilder::default()
                .with_title("Go to Frame / Timestamp")
                .with_inner_size([460.0, 128.0])
                .with_min_inner_size([360.0, 112.0])
                .with_resizable(true);
            ctx.show_viewport_immediate(vp_id, builder, |vp_ctx, class| {
                if class == egui::ViewportClass::Embedded {
                    egui::Window::new("Go to Frame / Timestamp")
                        .open(&mut open)
                        .collapsible(false)
                        .resizable(true)
                        .default_width(440.0)
                        .show(vp_ctx, |ui| render_goto_body(ui));
                } else {
                    if vp_ctx.input(|i| i.viewport().close_requested() || i.key_pressed(Key::Escape))
                    {
                        open = false;
                    }
                    egui::CentralPanel::default().show(vp_ctx, |ui| {
                        render_goto_body(ui);
                    });
                }
            });

            if jump_frame {
                if let Ok(f) = self.goto_frame_input.trim().parse::<u64>() {
                    self.playback.pause();
                    self.project.current_frame =
                        f.min(self.project.total_frames().saturating_sub(1));
                    open = false;
                    ctx.request_repaint();
                }
            }
            if jump_time {
                if let Some(ts) = TimestampUs::parse_str(&self.goto_time_input) {
                    self.playback.pause();
                    self.project.current_frame = self.project.virtual_timestamp_to_frame(ts);
                    open = false;
                    ctx.request_repaint();
                }
            }
            self.show_goto_dialog = open;
        }

        // 2. Keyboard Shortcuts Dialog
        if self.show_shortcuts_dialog {
            let mut open = self.show_shortcuts_dialog;
            let render_shortcuts_body = |ui: &mut Ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        egui::Grid::new("shortcuts_grid")
                            .num_columns(2)
                            .spacing([24.0, 6.0])
                            .striped(true)
                            .show(ui, |ui| {
                                let pairs = [
                                    ("Space", "Play / Pause"),
                                    (
                                        "J / K / L",
                                        "Shuttle: Slow down (J), Pause/1x (K), Speed up 0.25x..4x (L)",
                                    ),
                                    ("Left / Right Arrow", "Step backward / forward 1 frame"),
                                    (
                                        "Shift + Left / Right (or PgUp/PgDn)",
                                        "Jump to previous / next keyframe",
                                    ),
                                    ("Alt + Left / Right", "Step backward / forward 10 frames"),
                                    ("Home / End", "Jump to beginning / end of timeline"),
                                    ("[ or I", "Set selection start (Mark In)"),
                                    ("] or O", "Set selection end (Mark Out)"),
                                    (
                                        "Delete / Backspace",
                                        "Delete selected frames, or current frame if none selected",
                                    ),
                                    ("Cmd/Ctrl + T", "Trim timeline to selection"),
                                    ("Cmd/Ctrl + Z", "Undo last edit operation"),
                                    ("Cmd/Ctrl + Y (or Cmd+Shift+Z)", "Redo edit operation"),
                                    ("Cmd/Ctrl + O", "Open video file"),
                                    ("Cmd/Ctrl + E", "Export video"),
                                    (
                                        "Cmd/Ctrl + Shift + S",
                                        "Save full-resolution frame snapshot (PNG/JPG)",
                                    ),
                                    ("Cmd/Ctrl + G", "Go to exact frame or timestamp"),
                                    ("Cmd/Ctrl + F", "Open Video Filters panel"),
                                    (
                                        "Cmd/Ctrl + R",
                                        "Open Frame Rate, Slow Motion & AI Frame Gen dialog",
                                    ),
                                    (
                                        "Cmd/Ctrl + ,",
                                        "Open Settings & Managed Component Updates",
                                    ),
                                ];
                                for (k, desc) in pairs {
                                    ui.label(RichText::new(k).monospace().strong());
                                    ui.label(desc);
                                    ui.end_row();
                                }
                            });
                    });
            };

            let vp_id = egui::ViewportId::from_hash_of("cutdub_dialog_shortcuts");
            let builder = egui::ViewportBuilder::default()
                .with_title("Keyboard Shortcuts Reference")
                .with_inner_size([620.0, 480.0])
                .with_min_inner_size([440.0, 280.0])
                .with_resizable(true);
            ctx.show_viewport_immediate(vp_id, builder, |vp_ctx, class| {
                if class == egui::ViewportClass::Embedded {
                    egui::Window::new("Keyboard Shortcuts Reference")
                        .open(&mut open)
                        .resizable(true)
                        .default_width(600.0)
                        .default_height(460.0)
                        .show(vp_ctx, |ui| render_shortcuts_body(ui));
                } else {
                    if vp_ctx.input(|i| i.viewport().close_requested() || i.key_pressed(Key::Escape))
                    {
                        open = false;
                    }
                    egui::CentralPanel::default().show(vp_ctx, |ui| {
                        render_shortcuts_body(ui);
                    });
                }
            });
            self.show_shortcuts_dialog = open;
        }

        // 3. FFmpeg Capabilities & Paths Dialog
        if self.show_ffmpeg_dialog {
            let mut open = self.show_ffmpeg_dialog;
            let mut request_download: Option<ManagedTool> = None;
            let mut cancel_download = false;
            let mut check_updates_now = false;
            let mut open_settings = false;
            let active_dl_status = self.tool_download_status.clone();
            let dl_busy = self.tool_download.is_some();
            let checking_updates = self.tool_update_check.is_some();
            let updates_snapshot = self.tool_updates.clone();
            let update_err = self.last_update_check_error.clone();

            let mut render_ffmpeg_body = |ui: &mut Ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if let Some(bins) = &self.binaries {
                            ui.label(RichText::new("Discovered Binaries:").strong());
                            ui.monospace(format!("ffmpeg:     {}", bins.ffmpeg_path.display()));
                            ui.monospace(format!("version:    {}", bins.ffmpeg_version));
                            ui.monospace(format!("ffprobe:    {}", bins.ffprobe_path.display()));
                            if let Some(vvenc_path) = &bins.vvencapp_path {
                                ui.monospace(format!("vvencapp:   {}", vvenc_path.display()));
                                if let Some(vvenc_ver) = &bins.vvencapp_version {
                                    ui.monospace(format!("vvc ver:    {vvenc_ver}"));
                                }
                            } else {
                                ui.horizontal_wrapped(|ui| {
                                    ui.monospace("vvencapp:   Not installed (optional H.266/VVC)");
                                    if ui
                                        .add_enabled(
                                            !dl_busy,
                                            egui::Button::new("Download VVenC (H.266/VVC)"),
                                        )
                                        .clicked()
                                    {
                                        request_download = Some(ManagedTool::Vvenc);
                                    }
                                });
                                if render_tool_download_progress(
                                    ui,
                                    ManagedTool::Vvenc,
                                    active_dl_status.as_ref(),
                                ) {
                                    cancel_download = true;
                                }
                            }
                            if let Some(svt_path) = &bins.svtav2_path {
                                ui.monospace(format!("svtav2:     {}", svt_path.display()));
                                if let Some(svt_ver) = &bins.svtav2_version {
                                    ui.monospace(format!("av2 ver:    {svt_ver}"));
                                }
                            } else {
                                ui.horizontal_wrapped(|ui| {
                                    ui.monospace("svtav2:     Not installed (optional AV2 encoder)");
                                    if ui
                                        .add_enabled(
                                            !dl_busy,
                                            egui::Button::new("Download SVT-AV2 + avmdec (AV2)"),
                                        )
                                        .clicked()
                                    {
                                        request_download = Some(ManagedTool::SvtAv2);
                                    }
                                });
                                if render_tool_download_progress(
                                    ui,
                                    ManagedTool::SvtAv2,
                                    active_dl_status.as_ref(),
                                ) {
                                    cancel_download = true;
                                }
                            }
                            if let Some(avm_path) = &bins.avmdec_path {
                                ui.monospace(format!("avmdec:     {}", avm_path.display()));
                                if let Some(avm_ver) = &bins.avmdec_version {
                                    ui.monospace(format!("av2 dec:    {avm_ver}"));
                                }
                            }
                            if let Some(rife_path) = &bins.rife_path {
                                ui.monospace(format!("rife gpu:   {}", rife_path.display()));
                                if let Some(rife_ver) = &bins.rife_version {
                                    ui.monospace(format!("rife ver:   {rife_ver}"));
                                }
                            } else {
                                ui.horizontal_wrapped(|ui| {
                                    ui.monospace("rife gpu:   Not installed (optional AI framegen)");
                                    if ui
                                        .add_enabled(
                                            !dl_busy,
                                            egui::Button::new("Download RIFE AI Engine (GPU)"),
                                        )
                                        .clicked()
                                    {
                                        request_download = Some(ManagedTool::Rife);
                                    }
                                });
                                if render_tool_download_progress(
                                    ui,
                                    ManagedTool::Rife,
                                    active_dl_status.as_ref(),
                                ) {
                                    cancel_download = true;
                                }
                            }
                            if let Some(esrgan_path) = &bins.realesrgan_path {
                                ui.monospace(format!("realesrgan: {}", esrgan_path.display()));
                                if let Some(esrgan_ver) = &bins.realesrgan_version {
                                    ui.monospace(format!("esrgan ver: {esrgan_ver}"));
                                }
                            } else {
                                ui.horizontal_wrapped(|ui| {
                                    ui.monospace("realesrgan: Not installed (optional AI Super Resolution)");
                                    if ui
                                        .add_enabled(
                                            !dl_busy,
                                            egui::Button::new("Download Real-ESRGAN AI Engine (GPU)"),
                                        )
                                        .clicked()
                                    {
                                        request_download = Some(ManagedTool::RealEsrgan);
                                    }
                                });
                                if render_tool_download_progress(
                                    ui,
                                    ManagedTool::RealEsrgan,
                                    active_dl_status.as_ref(),
                                ) {
                                    cancel_download = true;
                                }
                            }
                            if let Some(w2x_path) = &bins.waifu2x_path {
                                ui.monospace(format!("waifu2x:    {}", w2x_path.display()));
                                if let Some(w2x_ver) = &bins.waifu2x_version {
                                    ui.monospace(format!("w2x ver:    {w2x_ver}"));
                                }
                            } else {
                                ui.horizontal_wrapped(|ui| {
                                    ui.monospace("waifu2x:    Not installed (optional AI Denoise)");
                                    if ui
                                        .add_enabled(
                                            !dl_busy,
                                            egui::Button::new("Download Waifu2x AI Engine (GPU)"),
                                        )
                                        .clicked()
                                    {
                                        request_download = Some(ManagedTool::Waifu2x);
                                    }
                                });
                                if render_tool_download_progress(
                                    ui,
                                    ManagedTool::Waifu2x,
                                    active_dl_status.as_ref(),
                                ) {
                                    cancel_download = true;
                                }
                            }
                            if let Some(gpu_name) = &self.gpu_framegen_device {
                                ui.monospace(format!("gpu flow:   {gpu_name}"));
                            } else {
                                ui.monospace("gpu flow:   No compute adapter detected");
                            }
                            ui.separator();
                            ui.label(
                                RichText::new("AI ONNX Filter Models (In-Process CoreML/DirectML/CPU):")
                                    .strong(),
                            );
                            for (tool, path_opt, label) in [
                                (
                                    ManagedTool::LamaInpaint,
                                    bins.lama_model_path.as_deref(),
                                    "lama:       ",
                                ),
                                (
                                    ManagedTool::ZeroDceLowLight,
                                    bins.zero_dce_model_path.as_deref(),
                                    "zero-dce++: ",
                                ),
                                (
                                    ManagedTool::DdColor,
                                    bins.ddcolor_model_path.as_deref(),
                                    "ddcolor:    ",
                                ),
                                (
                                    ManagedTool::NafnetDeblur,
                                    bins.nafnet_model_path.as_deref(),
                                    "nafnet:     ",
                                ),
                            ] {
                                if let Some(p) = path_opt {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.monospace(format!("{label}{}", p.display()));
                                        ui.label(
                                            RichText::new("[Ready]")
                                                .small()
                                                .color(Color32::from_rgb(110, 225, 145)),
                                        );
                                    });
                                } else {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.monospace(format!("{label}Not installed"));
                                        if ui
                                            .add_enabled(
                                                !dl_busy,
                                                egui::Button::new(format!(
                                                    "Download {}",
                                                    tool.display_name()
                                                ))
                                                .small(),
                                            )
                                            .clicked()
                                        {
                                            request_download = Some(tool);
                                        }
                                    });
                                    if render_tool_download_progress(
                                        ui,
                                        tool,
                                        active_dl_status.as_ref(),
                                    ) {
                                        cancel_download = true;
                                    }
                                }
                            }
                            ui.separator();
                            ui.label(
                                RichText::new(format!(
                                    "Hardware Accelerators: {}",
                                    self.capabilities.hwaccels.join(", ")
                                ))
                                .strong(),
                            );
                            ui.label(format!(
                                "Detected {} video encoders and {} audio encoders.",
                                self.capabilities.video_encoders.len(),
                                self.capabilities.audio_encoders.len()
                            ));
                            ui.separator();
                            ui.label(
                                RichText::new("Preview Frame Cache & Decoding Telemetry:").strong(),
                            );
                            if let Some(sample) = &self.preview_latency {
                                ui.monospace(format!(
                                    "Preview ready: {:.1} ms | wait {:.1} | filters {:.1} | scope {:.1} | texture prep {:.1}",
                                    sample.total_ms,
                                    sample.wait_ms,
                                    sample.filters_ms,
                                    sample.histogram_ms,
                                    sample.texture_ms
                                ));
                                ui.label("CPU timings include polling and preparation; GPU upload/presentation is not measured.");
                            }
                            if let Some(engine) = &self.preview_engine {
                                let c = &engine.cache;
                                ui.monospace(format!(
                                    "Cached frames: {} / {}  ({:.1} MB)",
                                    c.len(),
                                    c.capacity(),
                                    c.memory_bytes() as f64 / (1024.0 * 1024.0)
                                ));
                                ui.monospace(format!(
                                    "Cache hits:    {}  |  Misses: {}  |  Hit rate: {:.1}%",
                                    c.hits,
                                    c.misses,
                                    c.hit_rate_percent()
                                ));
                            }
                            if ui
                                .checkbox(
                                    &mut self.settings.prefer_hardware_decode,
                                    "Prefer Hardware-Accelerated Decoding (-hwaccel auto)",
                                )
                                .changed()
                            {
                                let _ = self.settings.save(&self.paths);
                            }
                            ui.separator();
                            ui.label(RichText::new("Managed Tool Updates:").strong());
                            ui.horizontal_wrapped(|ui| {
                                if checking_updates {
                                    ui.spinner();
                                    ui.label("Checking for updates…");
                                } else if ui.button("Check for Updates").clicked() {
                                    check_updates_now = true;
                                }
                                if ui.button("Open Settings...").clicked() {
                                    open_settings = true;
                                }
                                if let Some(err) = &update_err {
                                    ui.label(
                                        RichText::new(err)
                                            .small()
                                            .color(Color32::from_rgb(245, 165, 95)),
                                    );
                                }
                            });
                            for info in &updates_snapshot {
                                ui.horizontal_wrapped(|ui| {
                                    ui.monospace(format!("{}:", info.tool.display_name()));
                                    match &info.installed_version {
                                        Some(inst) if info.update_available => {
                                            ui.label(
                                                RichText::new(format!(
                                                    "{inst} -> {} (update available)",
                                                    info.latest_display_version
                                                ))
                                                .small()
                                                .color(Color32::from_rgb(245, 195, 95)),
                                            );
                                            if ui
                                                .add_enabled(
                                                    !dl_busy,
                                                    egui::Button::new("Update Now").small(),
                                                )
                                                .clicked()
                                            {
                                                request_download = Some(info.tool);
                                            }
                                        }
                                        Some(inst) => {
                                            ui.label(
                                                RichText::new(format!("{inst} (up to date)"))
                                                    .small()
                                                    .color(Color32::from_rgb(110, 225, 145)),
                                            );
                                        }
                                        None => {
                                            ui.label(
                                                RichText::new(format!(
                                                    "latest: {} (system/not managed)",
                                                    info.latest_display_version
                                                ))
                                                .small()
                                                .weak(),
                                            );
                                        }
                                    }
                                });
                                if render_tool_download_progress(
                                    ui,
                                    info.tool,
                                    active_dl_status.as_ref(),
                                ) {
                                    cancel_download = true;
                                }
                            }
                            if ui
                                .checkbox(
                                    &mut self.settings.auto_check_tool_updates,
                                    "Check for managed tool updates daily on startup",
                                )
                                .changed()
                            {
                                let _ = self.settings.save(&self.paths);
                            }
                            if ui
                                .checkbox(
                                    &mut self.settings.auto_update_managed_tools,
                                    "Automatically install updates for CutDub-managed tools",
                                )
                                .changed()
                            {
                                let _ = self.settings.save(&self.paths);
                            }
                        } else {
                            ui.label(
                                RichText::new("FFmpeg setup required")
                                    .color(Color32::from_rgb(255, 110, 110)),
                            );
                            if let Some(error) = &self.toolchain_error {
                                ui.label(error);
                            }
                            ui.add_space(8.0);
                            if ui
                                .add_enabled(
                                    !dl_busy,
                                    egui::Button::new("Download & Install FFmpeg Automatically"),
                                )
                                .clicked()
                            {
                                request_download = Some(ManagedTool::Ffmpeg);
                            }
                            if render_tool_download_progress(
                                ui,
                                ManagedTool::Ffmpeg,
                                active_dl_status.as_ref(),
                            ) {
                                cancel_download = true;
                            }
                            ui.add_space(10.0);
                            ui.label("Or install FFmpeg manually, including ffprobe, and restart CutDub:");
                            #[cfg(target_os = "macos")]
                            ui.monospace("brew install ffmpeg");
                            #[cfg(target_os = "linux")]
                            ui.label("On Debian / Ubuntu: sudo apt install ffmpeg");
                            #[cfg(target_os = "windows")]
                            ui.monospace("winget install Gyan.FFmpeg");
                            ui.add_space(8.0);
                            ui.label("Already installed? Make sure both executables are on PATH, or set their full paths before launching CutDub:");
                            ui.monospace("CUTDUB_FFMPEG=/path/to/ffmpeg");
                            ui.monospace("CUTDUB_FFPROBE=/path/to/ffprobe");
                            ui.label("If an executable was found but could not run, check its permissions and required libraries.");
                        }
                    });
            };

            let vp_id = egui::ViewportId::from_hash_of("cutdub_dialog_ffmpeg");
            let builder = egui::ViewportBuilder::default()
                .with_title("FFmpeg Toolchain & Capabilities")
                .with_inner_size([640.0, 560.0])
                .with_min_inner_size([480.0, 360.0])
                .with_resizable(true);
            ctx.show_viewport_immediate(vp_id, builder, |vp_ctx, class| {
                if dl_busy || checking_updates {
                    vp_ctx.request_repaint_after(Duration::from_millis(50));
                }
                if class == egui::ViewportClass::Embedded {
                    egui::Window::new("FFmpeg Toolchain & Capabilities")
                        .open(&mut open)
                        .resizable(true)
                        .default_width(620.0)
                        .default_height(520.0)
                        .show(vp_ctx, |ui| render_ffmpeg_body(ui));
                } else {
                    if vp_ctx.input(|i| i.viewport().close_requested() || i.key_pressed(Key::Escape))
                    {
                        open = false;
                    }
                    egui::CentralPanel::default().show(vp_ctx, |ui| {
                        render_ffmpeg_body(ui);
                    });
                }
            });

            if cancel_download {
                if let Some(h) = &self.tool_download {
                    h.cancel();
                }
                ctx.request_repaint();
            }
            if check_updates_now {
                self.trigger_tool_update_check(true);
                ctx.request_repaint();
            }
            if let Some(tool) = request_download {
                self.start_managed_tool_download(tool);
                ctx.request_repaint();
            }
            if open_settings {
                self.open_settings_dialog(ctx);
            }
            self.show_ffmpeg_dialog = open;
        }

        // 3b. CutDub Settings Dialog (Updates, Managed Components, Preview & Hardware)
        if self.show_settings_dialog {
            let mut open = self.show_settings_dialog;
            let mut request_download: Option<ManagedTool> = None;
            let mut cancel_download = false;
            let mut check_updates_now = false;
            let mut update_all_tools: Vec<ManagedTool> = Vec::new();
            let active_dl_status = self.tool_download_status.clone();
            let dl_busy = self.tool_download.is_some();
            let checking_updates = self.tool_update_check.is_some();
            let updates_snapshot = self.tool_updates.clone();
            let update_err = self.last_update_check_error.clone();
            let paths_snapshot = self.paths.clone();
            let mut updatable_tools: Vec<ManagedTool> = updates_snapshot
                .iter()
                .filter(|i| i.update_available)
                .map(|i| i.tool)
                .collect();
            for tool in ManagedTool::ALL {
                if tool.is_incomplete_install(&paths_snapshot) && !updatable_tools.contains(&tool) {
                    updatable_tools.push(tool);
                }
            }
            let last_check_unix = self.settings.last_tool_update_check_unix;
            let has_sys_ffmpeg = self.binaries.is_some();
            let has_sys_vvenc = self
                .binaries
                .as_ref()
                .is_some_and(|b| b.vvencapp_path.is_some());
            let has_sys_svtav2 = self
                .binaries
                .as_ref()
                .is_some_and(|b| b.svtav2_path.is_some());
            let has_sys_rife = self
                .binaries
                .as_ref()
                .is_some_and(|b| b.rife_path.is_some());
            let has_sys_esrgan = self
                .binaries
                .as_ref()
                .is_some_and(|b| b.realesrgan_path.is_some());
            let has_sys_waifu2x = self
                .binaries
                .as_ref()
                .is_some_and(|b| b.waifu2x_path.is_some());
            let mut settings_changed = false;
            let mut ai_preview_mode_changed = false;

            let mut render_settings_body = |ui: &mut Ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.heading("Automatic Updates");
                        ui.add_space(4.0);
                        if ui
                            .checkbox(
                                &mut self.settings.auto_check_tool_updates,
                                "Automatically check for updates on startup (FFmpeg, codecs, AI engines & AI models)",
                            )
                            .changed()
                        {
                            settings_changed = true;
                        }
                        if ui
                            .checkbox(
                                &mut self.settings.auto_update_managed_tools,
                                "Automatically install updates for CutDub-managed components",
                            )
                            .changed()
                        {
                            settings_changed = true;
                        }
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            if checking_updates {
                                ui.spinner();
                                ui.label("Checking for updates...");
                            } else if ui.button("Check for Updates Now").clicked() {
                                check_updates_now = true;
                            }
                            if !updatable_tools.is_empty()
                                && ui
                                    .add_enabled(
                                        !dl_busy,
                                        egui::Button::new(format!(
                                            "Update All ({})",
                                            updatable_tools.len()
                                        )),
                                    )
                                    .clicked()
                            {
                                update_all_tools = updatable_tools.clone();
                            }
                            if last_check_unix > 0 && !checking_updates {
                                let now = std::time::SystemTime::now()
                                    .duration_since(std::time::UNIX_EPOCH)
                                    .map(|d| d.as_secs())
                                    .unwrap_or(0);
                                let age_secs = now.saturating_sub(last_check_unix);
                                let age_text = if age_secs < 60 {
                                    "Last checked just now".to_string()
                                } else if age_secs < 3600 {
                                    format!("Last checked {} min ago", age_secs / 60)
                                } else {
                                    format!("Last checked {} hr ago", age_secs / 3600)
                                };
                                ui.label(RichText::new(age_text).small().weak());
                            }
                        });
                        if let Some(err) = &update_err {
                            ui.label(
                                RichText::new(err)
                                    .small()
                                    .color(Color32::from_rgb(245, 165, 95)),
                            );
                        }

                        ui.add_space(8.0);
                        ui.separator();
                        ui.heading("Managed Components (Toolchain, Codecs & AI Models)");
                        ui.add_space(4.0);

                        let groups: [(&str, &[ManagedTool]); 3] = [
                            (
                                "Core Toolchain & Codecs",
                                &[ManagedTool::Ffmpeg, ManagedTool::Vvenc, ManagedTool::SvtAv2],
                            ),
                            (
                                "GPU AI Engines",
                                &[
                                    ManagedTool::Rife,
                                    ManagedTool::RealEsrgan,
                                    ManagedTool::Waifu2x,
                                ],
                            ),
                            (
                                "AI Filter Models (ONNX)",
                                &[
                                    ManagedTool::LamaInpaint,
                                    ManagedTool::ZeroDceLowLight,
                                    ManagedTool::DdColor,
                                    ManagedTool::NafnetDeblur,
                                ],
                            ),
                        ];

                        for (group_title, tools) in groups {
                            ui.add_space(4.0);
                            ui.label(RichText::new(group_title).strong());
                            for &tool in tools {
                                let managed_present = tool.primary_binary_present(&paths_snapshot);
                                let incomplete = tool.is_incomplete_install(&paths_snapshot);
                                let system_present = match tool {
                                    ManagedTool::Ffmpeg => has_sys_ffmpeg,
                                    ManagedTool::Vvenc => has_sys_vvenc,
                                    ManagedTool::SvtAv2 => has_sys_svtav2,
                                    ManagedTool::Rife => has_sys_rife,
                                    ManagedTool::RealEsrgan => has_sys_esrgan,
                                    ManagedTool::Waifu2x => has_sys_waifu2x,
                                    _ => false,
                                };
                                let manifest = read_installed_manifest(&paths_snapshot, tool);
                                let update_info =
                                    updates_snapshot.iter().find(|i| i.tool == tool);

                                ui.horizontal_wrapped(|ui| {
                                    ui.monospace(format!("{:<40}", tool.display_name()));
                                    if let Some(info) = update_info.filter(|i| i.update_available) {
                                        let inst = info
                                            .installed_version
                                            .as_deref()
                                            .unwrap_or("installed");
                                        ui.label(
                                            RichText::new(format!(
                                                "{inst} -> {} (Update available)",
                                                info.latest_display_version
                                            ))
                                            .small()
                                            .color(Color32::from_rgb(245, 195, 95)),
                                        );
                                        if ui
                                            .add_enabled(
                                                !dl_busy,
                                                egui::Button::new("Update Now").small(),
                                            )
                                            .clicked()
                                        {
                                            request_download = Some(tool);
                                        }
                                    } else if incomplete {
                                        let ver_label = manifest
                                            .as_ref()
                                            .map(|m| m.display_version.as_str())
                                            .unwrap_or("installed");
                                        ui.label(
                                            RichText::new(format!(
                                                "Managed ({ver_label} - missing avmdec decoder)"
                                            ))
                                            .small()
                                            .color(Color32::from_rgb(245, 195, 95)),
                                        );
                                        if ui
                                            .add_enabled(
                                                !dl_busy,
                                                egui::Button::new("Update Now").small(),
                                            )
                                            .clicked()
                                        {
                                            request_download = Some(tool);
                                        }
                                    } else if managed_present {
                                        let ver_label = manifest
                                            .as_ref()
                                            .map(|m| m.display_version.as_str())
                                            .unwrap_or("Installed");
                                        let suffix = if update_info.is_some() {
                                            " - Up to date"
                                        } else {
                                            ""
                                        };
                                        ui.label(
                                            RichText::new(format!(
                                                "Managed ({ver_label}){suffix}"
                                            ))
                                            .small()
                                            .color(Color32::from_rgb(110, 225, 145)),
                                        );
                                        if ui
                                            .add_enabled(
                                                !dl_busy,
                                                egui::Button::new("Reinstall").small(),
                                            )
                                            .clicked()
                                        {
                                            request_download = Some(tool);
                                        }
                                    } else if system_present {
                                        ui.label(
                                            RichText::new("System install (external)")
                                                .small()
                                                .color(Color32::from_rgb(145, 195, 245)),
                                        );
                                        if ui
                                            .add_enabled(
                                                !dl_busy,
                                                egui::Button::new("Install Managed").small(),
                                            )
                                            .clicked()
                                        {
                                            request_download = Some(tool);
                                        }
                                    } else {
                                        ui.label(RichText::new("Not installed").small().weak());
                                        if ui
                                            .add_enabled(
                                                !dl_busy,
                                                egui::Button::new("Download").small(),
                                            )
                                            .clicked()
                                        {
                                            request_download = Some(tool);
                                        }
                                    }
                                });
                                if render_tool_download_progress(
                                    ui,
                                    tool,
                                    active_dl_status.as_ref(),
                                ) {
                                    cancel_download = true;
                                }
                            }
                        }

                        ui.add_space(6.0);
                        ui.label(
                            RichText::new(
                                "Built-in engines (GPU Compute Optical Flow and AI Voice Isolation / RNNoise) are compiled into CutDub and update with CutDub releases. System binaries installed via Homebrew/apt/winget are never overwritten.",
                            )
                            .small()
                            .weak(),
                        );

                        ui.add_space(10.0);
                        ui.separator();
                        ui.heading("Preview & Hardware");
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.label("AI Preview Mode:");
                            egui::ComboBox::from_id_salt("settings_ai_preview_mode_combo")
                                .selected_text(self.settings.ai_preview_mode.label())
                                .show_ui(ui, |ui| {
                                    for m in AiPreviewMode::ALL {
                                        if ui
                                            .selectable_value(
                                                &mut self.settings.ai_preview_mode,
                                                m,
                                                m.label(),
                                            )
                                            .changed()
                                        {
                                            ai_preview_mode_changed = true;
                                            settings_changed = true;
                                        }
                                    }
                                });
                        });
                        if ui
                            .checkbox(
                                &mut self.settings.prefer_hardware_decode,
                                "Prefer hardware-accelerated decoding (-hwaccel auto)",
                            )
                            .changed()
                        {
                            settings_changed = true;
                        }
                        if ui
                            .checkbox(
                                &mut self.settings.show_export_live_preview,
                                "Show live encoding preview in Output pane (~2 fps)",
                            )
                            .changed()
                        {
                            settings_changed = true;
                        }
                    });
            };

            let vp_id = egui::ViewportId::from_hash_of("cutdub_dialog_settings");
            let builder = egui::ViewportBuilder::default()
                .with_title("CutDub Settings")
                .with_inner_size([680.0, 620.0])
                .with_min_inner_size([520.0, 400.0])
                .with_resizable(true);
            ctx.show_viewport_immediate(vp_id, builder, |vp_ctx, class| {
                if dl_busy || checking_updates {
                    vp_ctx.request_repaint_after(Duration::from_millis(50));
                }
                if class == egui::ViewportClass::Embedded {
                    egui::Window::new("CutDub Settings")
                        .open(&mut open)
                        .resizable(true)
                        .default_width(660.0)
                        .default_height(600.0)
                        .show(vp_ctx, |ui| render_settings_body(ui));
                } else {
                    if vp_ctx.input(|i| i.viewport().close_requested() || i.key_pressed(Key::Escape))
                    {
                        open = false;
                    }
                    egui::CentralPanel::default().show(vp_ctx, |ui| {
                        render_settings_body(ui);
                    });
                }
            });

            if ai_preview_mode_changed {
                self.ai_preview_applied_key = None;
                self.ai_preview_debounce = None;
                self.ai_preview_generation = self.ai_preview_generation.wrapping_add(1);
                self.ai_preview_in_flight = None;
            }
            if settings_changed {
                let _ = self.settings.save(&self.paths);
            }
            if cancel_download {
                if let Some(h) = &self.tool_download {
                    h.cancel();
                }
                ctx.request_repaint();
            }
            if check_updates_now {
                self.trigger_tool_update_check(true);
                ctx.request_repaint();
            }
            if !update_all_tools.is_empty() {
                for t in update_all_tools {
                    if !self.pending_auto_updates.contains(&t) {
                        self.pending_auto_updates.push(t);
                    }
                }
                ctx.request_repaint();
            }
            if let Some(tool) = request_download {
                self.start_managed_tool_download(tool);
                ctx.request_repaint();
            }
            self.show_settings_dialog = open;
        }

        // 4. About Dialog
        if self.show_about_dialog {
            let mut open = self.show_about_dialog;
            let render_about_body = |ui: &mut Ui| {
                ui.heading(format!("CutDub (ReDub) v{}", env!("CARGO_PKG_VERSION")));
                ui.label("Modern Cross-Platform Precision Video Processor & VirtualDub2 Successor");
                ui.add_space(6.0);
                ui.label("Built with Rust, egui/eframe (wgpu), and FFmpeg.");
                ui.label("Features frame-accurate VFR/CFR navigation, lossless Direct Stream Copy with keyframe analysis, non-destructive EDL editing, real-time video filters, and asynchronous export.");
            };

            let vp_id = egui::ViewportId::from_hash_of("cutdub_dialog_about");
            let builder = egui::ViewportBuilder::default()
                .with_title("About CutDub")
                .with_inner_size([460.0, 190.0])
                .with_min_inner_size([360.0, 160.0])
                .with_resizable(true);
            ctx.show_viewport_immediate(vp_id, builder, |vp_ctx, class| {
                if class == egui::ViewportClass::Embedded {
                    egui::Window::new("About CutDub")
                        .open(&mut open)
                        .collapsible(false)
                        .resizable(true)
                        .default_width(440.0)
                        .show(vp_ctx, |ui| render_about_body(ui));
                } else {
                    if vp_ctx.input(|i| i.viewport().close_requested() || i.key_pressed(Key::Escape))
                    {
                        open = false;
                    }
                    egui::CentralPanel::default().show(vp_ctx, |ui| {
                        render_about_body(ui);
                    });
                }
            });
            self.show_about_dialog = open;
        }

        // 5. Frame Rate, Slow Motion & AI Frame Generation Dialog
        if self.show_framerate_dialog {
            let mut open = self.show_framerate_dialog;
            let mut close_dialog = false;
            let mut apply_settings = false;
            let mut reset_settings = false;
            let mut locate_rife = false;
            let mut download_rife = false;
            let mut cancel_rife_dl = false;
            let active_dl_status = self.tool_download_status.clone();
            let dl_busy = self.tool_download.is_some();

            let src_fps = self
                .project
                .primary_source()
                .map(|s| s.timing.nominal_fps.as_f64())
                .filter(|&f| f.is_finite() && f > 0.01)
                .unwrap_or(30.0);
            let video_dur_secs = self
                .project
                .total_duration()
                .as_seconds_f64()
                .max(0.0);

            // Sync draft numeric values while editing
            if matches!(self.framerate_draft.source_mode, SourceFpsMode::AssumeFps(_)) {
                if let Ok(v) = self.framerate_assume_input.trim().parse::<f64>() {
                    if v.is_finite() && v > 0.0 {
                        self.framerate_draft.source_mode =
                            SourceFpsMode::AssumeFps(v.clamp(0.1, 1000.0));
                    }
                }
            }
            if matches!(
                self.framerate_draft.source_mode,
                SourceFpsMode::SpeedMultiplier(_)
            ) {
                if let Ok(v) = self.framerate_speed_input.trim().parse::<f64>() {
                    if v.is_finite() && v > 0.0 {
                        self.framerate_draft.source_mode =
                            SourceFpsMode::SpeedMultiplier(v.clamp(0.05, 8.0));
                    }
                }
            }
            if matches!(
                self.framerate_draft.conversion_mode,
                FrameRateConversionMode::ConvertToFps(_)
            ) {
                if let Ok(v) = self.framerate_convert_input.trim().parse::<f64>() {
                    if v.is_finite() && v > 0.0 {
                        self.framerate_draft.conversion_mode =
                            FrameRateConversionMode::ConvertToFps(v.clamp(0.1, 1000.0));
                    }
                }
            }

            let resolved =
                self.framerate_draft
                    .resolve(src_fps, video_dur_secs, None, None);
            let has_gpu = self.gpu_framegen_device.is_some();
            let has_rife = self
                .binaries
                .as_ref()
                .is_some_and(|b| b.rife_path.is_some());
            let rife_update_available = self
                .tool_updates
                .iter()
                .any(|i| i.tool == ManagedTool::Rife && i.update_available);
            let active_sel = self.project.selection_range();

            let mut render_fr_body = |ui: &mut Ui| {
                // Live Summary Banner
                egui::Frame::group(ui.style())
                    .fill(Color32::from_rgb(20, 28, 38))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        let frame_mult = resolved.output_fps / resolved.assumed_fps.max(0.01);
                        let new_dur = if resolved.assume_speed_factor > 0.0 {
                            video_dur_secs / resolved.assume_speed_factor
                        } else {
                            video_dur_secs
                        };
                        ui.horizontal_wrapped(|ui| {
                            if (resolved.assume_speed_factor - 1.0).abs() > 0.005 {
                                ui.label(
                                    RichText::new(format!(
                                        "{:.3}× {}",
                                        resolved.assume_speed_factor,
                                        if resolved.assume_speed_factor < 1.0 {
                                            "Slow-Mo"
                                        } else {
                                            "Speed"
                                        }
                                    ))
                                    .strong()
                                    .size(15.0)
                                    .color(Color32::from_rgb(255, 205, 115)),
                                );
                                ui.separator();
                            }
                            ui.label(
                                RichText::new(format!(
                                    "{:.3} fps -> {:.3} fps",
                                    resolved.src_fps, resolved.output_fps
                                ))
                                .strong()
                                .size(15.0)
                                .color(Color32::from_rgb(130, 200, 255)),
                            );
                            ui.separator();
                            ui.label(format!("Frames: {frame_mult:.2}×"));
                            if video_dur_secs > 0.01 {
                                ui.separator();
                                ui.label(format!(
                                    "Duration: {video_dur_secs:.2}s -> {new_dur:.2}s"
                                ));
                            }
                            if resolved.has_conversion && resolved.decimate_factor.is_none() {
                                ui.separator();
                                ui.label(
                                    RichText::new(resolved.interpolation.short_label())
                                        .color(Color32::from_rgb(110, 225, 155)),
                                );
                            }
                        });
                    });

                ui.add_space(6.0);
                // AI Slow Motion Quick Presets
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("AI Slow Motion:").strong());
                    for (label, speed) in [
                        ("Normal (1×)", 1.0f64),
                        ("0.5× Slow-Mo (2× slower)", 0.5),
                        ("0.25× Cinema (4× slower)", 0.25),
                        ("0.125× Ultra (8× slower)", 0.125),
                    ] {
                        let is_active = match self.framerate_draft.source_mode {
                            SourceFpsMode::NoChange => (speed - 1.0).abs() < 1e-4,
                            SourceFpsMode::SpeedMultiplier(m) => (m - speed).abs() < 1e-4,
                            _ => false,
                        };
                        if ui.selectable_label(is_active, label).clicked() {
                            if (speed - 1.0).abs() < 1e-4 {
                                self.framerate_draft.source_mode = SourceFpsMode::NoChange;
                                self.framerate_speed_input = "1.000".to_string();
                            } else {
                                self.framerate_draft.source_mode =
                                    SourceFpsMode::SpeedMultiplier(speed);
                                self.framerate_speed_input = format!("{speed:.3}");
                                if matches!(
                                    self.framerate_draft.conversion_mode,
                                    FrameRateConversionMode::NoConversion
                                        | FrameRateConversionMode::DecimateBy(_)
                                ) {
                                    self.framerate_draft.conversion_mode =
                                        FrameRateConversionMode::ConvertToFps(src_fps);
                                    self.framerate_convert_input = format!("{src_fps:.3}");
                                }
                                if matches!(
                                    self.framerate_draft.interpolation,
                                    FrameInterpolationMethod::DropDuplicate
                                        | FrameInterpolationMethod::FrameBlend
                                ) {
                                    self.framerate_draft.interpolation = if has_rife {
                                        FrameInterpolationMethod::AiRifeGpu
                                    } else if has_gpu {
                                        FrameInterpolationMethod::GpuOpticalFlow
                                    } else {
                                        FrameInterpolationMethod::OpticalFlowBalanced
                                    };
                                }
                                if speed <= 0.25 {
                                    self.framerate_draft.mute_audio_on_speed_change = true;
                                }
                            }
                        }
                    }
                });

                ui.add_space(6.0);

                // 1. Source Rate Adjustment (Assume FPS / Playback Speed)
                ui.group(|ui| {
                    ui.set_width(ui.available_width());
                    ui.label(
                        RichText::new("1. Source Rate Adjustment (Assume FPS / Speed)").strong(),
                    );
                    let is_no_change =
                        matches!(self.framerate_draft.source_mode, SourceFpsMode::NoChange);
                    if ui
                        .radio(
                            is_no_change,
                            format!("No change (source: {src_fps:.3} fps)"),
                        )
                        .clicked()
                    {
                        self.framerate_draft.source_mode = SourceFpsMode::NoChange;
                    }

                    let is_speed = matches!(
                        self.framerate_draft.source_mode,
                        SourceFpsMode::SpeedMultiplier(_)
                    );
                    ui.horizontal(|ui| {
                        if ui.radio(is_speed, "Playback speed multiplier:").clicked() {
                            let v = self
                                .framerate_speed_input
                                .trim()
                                .parse::<f64>()
                                .unwrap_or(0.5)
                                .clamp(0.05, 8.0);
                            self.framerate_draft.source_mode = SourceFpsMode::SpeedMultiplier(v);
                        }
                        if ui
                            .add(
                                egui::TextEdit::singleline(&mut self.framerate_speed_input)
                                    .desired_width(64.0),
                            )
                            .changed()
                            && is_speed
                        {
                            if let Ok(v) = self.framerate_speed_input.trim().parse::<f64>() {
                                if v.is_finite() && v > 0.0 {
                                    self.framerate_draft.source_mode =
                                        SourceFpsMode::SpeedMultiplier(v.clamp(0.05, 8.0));
                                }
                            }
                        }
                        ui.label("×");
                    });

                    let is_assume =
                        matches!(self.framerate_draft.source_mode, SourceFpsMode::AssumeFps(_));
                    ui.horizontal(|ui| {
                        if ui.radio(is_assume, "Assume FPS:").clicked() {
                            let v = self
                                .framerate_assume_input
                                .trim()
                                .parse::<f64>()
                                .unwrap_or(src_fps)
                                .clamp(0.1, 1000.0);
                            self.framerate_draft.source_mode = SourceFpsMode::AssumeFps(v);
                        }
                        ui.add(
                            egui::TextEdit::singleline(&mut self.framerate_assume_input)
                                .desired_width(72.0),
                        );
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.add_space(20.0);
                        for preset in [23.976f64, 24.0, 25.0, 29.97, 30.0, 50.0, 59.94, 60.0, 120.0] {
                            let label = if (preset - preset.round()).abs() < 0.01 {
                                format!("{}", preset as u32)
                            } else {
                                format!("{preset:.3}")
                            };
                            if ui.small_button(label).clicked() {
                                self.framerate_assume_input = format!("{preset:.3}");
                                self.framerate_draft.source_mode =
                                    SourceFpsMode::AssumeFps(preset);
                            }
                        }
                    });

                    let is_match = matches!(
                        self.framerate_draft.source_mode,
                        SourceFpsMode::MatchAudioDuration
                    );
                    if ui.radio(is_match, "Match audio duration").clicked() {
                        self.framerate_draft.source_mode = SourceFpsMode::MatchAudioDuration;
                    }

                    ui.checkbox(
                        &mut self.framerate_draft.sync_audio_tempo,
                        "Sync audio tempo (atempo) when changing source rate",
                    );
                    ui.checkbox(
                        &mut self.framerate_draft.mute_audio_on_speed_change,
                        "Mute audio when changing speed (recommended for 0.25× / 0.125× slow-mo)",
                    );
                    if let Some((in_f, out_f)) = active_sel {
                        let mut sel_only = self.framerate_draft.active_frame_range.is_some();
                        if ui
                            .checkbox(
                                &mut sel_only,
                                format!(
                                    "Apply slow-motion / speed change only to active selection ({in_f}..{out_f})"
                                ),
                            )
                            .changed()
                        {
                            self.framerate_draft.active_frame_range = if sel_only {
                                Some((in_f, out_f))
                            } else {
                                None
                            };
                        }
                    } else if let Some((r0, r1)) = self.framerate_draft.active_frame_range {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(format!(
                                    "Speed-ramp range active: frames {r0}..{r1}"
                                ))
                                .small()
                                .color(Color32::from_rgb(245, 200, 110)),
                            );
                            if ui.small_button("Clear range").clicked() {
                                self.framerate_draft.active_frame_range = None;
                            }
                        });
                    }
                });

                ui.add_space(6.0);

                // 2. Frame Rate Conversion (Change FPS)
                ui.group(|ui| {
                    ui.set_width(ui.available_width());
                    ui.label(
                        RichText::new("2. Frame Rate Conversion (Preserves Duration)").strong(),
                    );
                    let is_no_conv = matches!(
                        self.framerate_draft.conversion_mode,
                        FrameRateConversionMode::NoConversion
                    );
                    if ui
                        .radio(is_no_conv, "Process all frames (no conversion)")
                        .clicked()
                    {
                        self.framerate_draft.conversion_mode =
                            FrameRateConversionMode::NoConversion;
                    }

                    let mut decimate_n = match self.framerate_draft.conversion_mode {
                        FrameRateConversionMode::DecimateBy(n) => n.clamp(2, 16),
                        _ => 2,
                    };
                    let is_decimate = matches!(
                        self.framerate_draft.conversion_mode,
                        FrameRateConversionMode::DecimateBy(_)
                    );
                    ui.horizontal(|ui| {
                        if ui.radio(is_decimate, "Decimate by N:").clicked() {
                            self.framerate_draft.conversion_mode =
                                FrameRateConversionMode::DecimateBy(decimate_n);
                        }
                        if ui
                            .add(egui::DragValue::new(&mut decimate_n).range(2..=16))
                            .changed()
                        {
                            self.framerate_draft.conversion_mode =
                                FrameRateConversionMode::DecimateBy(decimate_n);
                        }
                        for (n, lbl) in [(2, "2 (Every 2nd)"), (3, "3"), (4, "4")] {
                            if ui.small_button(lbl).clicked() {
                                self.framerate_draft.conversion_mode =
                                    FrameRateConversionMode::DecimateBy(n);
                            }
                        }
                    });

                    let is_convert = matches!(
                        self.framerate_draft.conversion_mode,
                        FrameRateConversionMode::ConvertToFps(_)
                    );
                    ui.horizontal(|ui| {
                        if ui.radio(is_convert, "Convert to target FPS:").clicked() {
                            let v = self
                                .framerate_convert_input
                                .trim()
                                .parse::<f64>()
                                .unwrap_or((resolved.assumed_fps * 2.0).min(240.0))
                                .clamp(0.1, 1000.0);
                            self.framerate_draft.conversion_mode =
                                FrameRateConversionMode::ConvertToFps(v);
                        }
                        ui.add(
                            egui::TextEdit::singleline(&mut self.framerate_convert_input)
                                .desired_width(72.0),
                        );
                        for mult in [2u32, 3, 4] {
                            if ui.small_button(format!("{mult}×")).clicked() {
                                let v = (resolved.assumed_fps * mult as f64).min(1000.0);
                                self.framerate_convert_input = format!("{v:.3}");
                                self.framerate_draft.conversion_mode =
                                    FrameRateConversionMode::ConvertToFps(v);
                            }
                        }
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.add_space(20.0);
                        for preset in [
                            23.976f64, 24.0, 25.0, 29.97, 30.0, 50.0, 59.94, 60.0, 120.0, 144.0,
                            240.0,
                        ] {
                            let label = if (preset - preset.round()).abs() < 0.01 {
                                format!("{}", preset as u32)
                            } else {
                                format!("{preset:.3}")
                            };
                            if ui.small_button(label).clicked() {
                                self.framerate_convert_input = format!("{preset:.3}");
                                self.framerate_draft.conversion_mode =
                                    FrameRateConversionMode::ConvertToFps(preset);
                            }
                        }
                    });
                });

                ui.add_space(6.0);

                // 3. Frame Generation & Interpolation Engine
                let interp_active = matches!(
                    self.framerate_draft.conversion_mode,
                    FrameRateConversionMode::ConvertToFps(_)
                );
                ui.add_enabled_ui(interp_active, |ui| {
                    ui.group(|ui| {
                        ui.set_width(ui.available_width());
                        ui.label(
                            RichText::new("3. Frame Generation & Interpolation Engine").strong(),
                        );
                        for method in FrameInterpolationMethod::ALL {
                            let available = match method {
                                FrameInterpolationMethod::GpuOpticalFlow => has_gpu,
                                FrameInterpolationMethod::AiRifeGpu => has_rife,
                                _ => true,
                            };
                            ui.horizontal_wrapped(|ui| {
                                ui.add_enabled_ui(available, |ui| {
                                    let selected = self.framerate_draft.interpolation == method;
                                    if ui.radio(selected, method.label()).clicked() {
                                        self.framerate_draft.interpolation = method;
                                    }
                                });
                                match method {
                                    FrameInterpolationMethod::GpuOpticalFlow => {
                                        if let Some(dev) = &self.gpu_framegen_device {
                                            ui.label(
                                                RichText::new(format!("[{dev}]"))
                                                    .small()
                                                    .color(Color32::from_rgb(110, 225, 145)),
                                            );
                                        } else {
                                            ui.label(
                                                RichText::new("[No GPU adapter]")
                                                    .small()
                                                    .color(Color32::from_rgb(240, 170, 90)),
                                            );
                                        }
                                    }
                                    FrameInterpolationMethod::AiRifeGpu => {
                                        if has_rife {
                                            ui.label(
                                                RichText::new("[Ready]")
                                                    .small()
                                                    .color(Color32::from_rgb(110, 225, 145)),
                                            );
                                            if rife_update_available
                                                && ui
                                                    .add_enabled(
                                                        !dl_busy,
                                                        egui::Button::new("Update RIFE").small(),
                                                    )
                                                    .clicked()
                                            {
                                                download_rife = true;
                                            }
                                        } else {
                                            if ui
                                                .add_enabled(
                                                    !dl_busy,
                                                    egui::Button::new("Download RIFE AI…").small(),
                                                )
                                                .clicked()
                                            {
                                                download_rife = true;
                                            }
                                            if ui.small_button("Locate…").clicked() {
                                                locate_rife = true;
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            });
                            ui.horizontal(|ui| {
                                ui.add_space(22.0);
                                ui.label(RichText::new(method.description()).small().weak());
                            });
                            if method == FrameInterpolationMethod::AiRifeGpu
                                && (!has_rife
                                    || rife_update_available
                                    || active_dl_status
                                        .as_ref()
                                        .is_some_and(|(t, _, _, _)| *t == ManagedTool::Rife))
                            {
                                ui.horizontal(|ui| {
                                    ui.add_space(22.0);
                                    if render_tool_download_progress(
                                        ui,
                                        ManagedTool::Rife,
                                        active_dl_status.as_ref(),
                                    ) {
                                        cancel_rife_dl = true;
                                    }
                                });
                            }
                            if method == FrameInterpolationMethod::GpuOpticalFlow
                                && self.framerate_draft.interpolation
                                    == FrameInterpolationMethod::GpuOpticalFlow
                                && has_gpu
                            {
                                ui.add_space(3.0);
                                ui.horizontal_wrapped(|ui| {
                                    ui.add_space(22.0);
                                    ui.label(
                                        RichText::new("GPU Optical Flow Quality:")
                                            .small()
                                            .strong(),
                                    );
                                    egui::ComboBox::from_id_salt("gpu_flow_quality_combo")
                                        .selected_text(self.framerate_draft.gpu_quality.label())
                                        .show_ui(ui, |ui| {
                                            for q in GpuOpticalFlowQuality::ALL {
                                                ui.selectable_value(
                                                    &mut self.framerate_draft.gpu_quality,
                                                    q,
                                                    q.label(),
                                                );
                                            }
                                        });
                                    if self.framerate_draft.gpu_quality
                                        == GpuOpticalFlowQuality::Auto
                                    {
                                        if let Some((rec, ms)) = self.gpu_auto_recommendation {
                                            let note = if ms <= 0.0 {
                                                format!(
                                                    "(Auto -> {} · software GPU)",
                                                    rec.short_label()
                                                )
                                            } else {
                                                format!(
                                                    "(Auto -> {} · {ms:.1} ms probe)",
                                                    rec.short_label()
                                                )
                                            };
                                            ui.label(
                                                RichText::new(note)
                                                    .small()
                                                    .color(Color32::from_rgb(125, 205, 255)),
                                            );
                                        }
                                    }
                                });
                                ui.horizontal(|ui| {
                                    ui.add_space(22.0);
                                    ui.label(
                                        RichText::new(
                                            self.framerate_draft.gpu_quality.description(),
                                        )
                                        .small()
                                        .weak(),
                                    );
                                });
                            }
                        }
                        ui.add_space(4.0);
                        ui.checkbox(
                            &mut self.framerate_draft.scene_cut_detection,
                            "Scene-cut detection (prevent morphing across hard cuts)",
                        );
                    });
                });

                if self.framerate_draft.requires_reencode()
                    && self.export_settings.processing_mode != VideoProcessingMode::FullProcessing
                {
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(
                            "Note: Applying a frame rate conversion will switch export mode to Full Processing Mode.",
                        )
                        .small()
                        .color(Color32::from_rgb(245, 195, 100)),
                    );
                }
            };

            let mut render_fr_footer = |ui: &mut Ui| {
                ui.horizontal(|ui| {
                    if ui.button("Reset").clicked() {
                        reset_settings = true;
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.button("Apply").clicked() {
                            apply_settings = true;
                            close_dialog = true;
                        }
                        if ui.button("Cancel").clicked() {
                            close_dialog = true;
                        }
                    });
                });
            };

            let vp_id = egui::ViewportId::from_hash_of("cutdub_dialog_framerate");
            let builder = egui::ViewportBuilder::default()
                .with_title("Frame Rate, Slow Motion & AI Frame Generation")
                .with_inner_size([660.0, 680.0])
                .with_min_inner_size([520.0, 420.0])
                .with_resizable(true);
            ctx.show_viewport_immediate(vp_id, builder, |vp_ctx, class| {
                if dl_busy {
                    vp_ctx.request_repaint_after(Duration::from_millis(50));
                }
                if class == egui::ViewportClass::Embedded {
                    egui::Window::new("Frame Rate, Slow Motion & AI Frame Generation")
                        .open(&mut open)
                        .collapsible(false)
                        .resizable(true)
                        .default_width(640.0)
                        .max_width(720.0)
                        .default_height(640.0)
                        .show(vp_ctx, |ui| {
                            egui::ScrollArea::vertical()
                                .max_height(560.0)
                                .auto_shrink([false, true])
                                .show(ui, |ui| render_fr_body(ui));
                            ui.separator();
                            render_fr_footer(ui);
                        });
                } else {
                    if vp_ctx.input(|i| i.viewport().close_requested() || i.key_pressed(Key::Escape))
                    {
                        open = false;
                    }
                    egui::TopBottomPanel::bottom("cutdub_fr_footer")
                        .show_separator_line(true)
                        .show(vp_ctx, |ui| {
                            ui.add_space(4.0);
                            render_fr_footer(ui);
                            ui.add_space(4.0);
                        });
                    egui::CentralPanel::default().show(vp_ctx, |ui| {
                        egui::ScrollArea::vertical()
                            .auto_shrink([false, false])
                            .show(ui, |ui| render_fr_body(ui));
                    });
                }
            });

            if cancel_rife_dl {
                if let Some(h) = &self.tool_download {
                    h.cancel();
                }
                ctx.request_repaint();
            }
            if download_rife {
                self.start_managed_tool_download(ManagedTool::Rife);
                ctx.request_repaint();
            }
            if locate_rife {
                if let Some(path) = rfd::FileDialog::new()
                    .set_title("Locate rife-ncnn-vulkan executable")
                    .pick_file()
                {
                    self.settings.custom_rife_path = Some(path.clone());
                    let _ = self.settings.save(&self.paths);
                    if let Ok(new_bins) = FfmpegBinaries::discover_all(
                        self.settings.custom_ffmpeg_path.as_deref(),
                        self.settings.custom_ffprobe_path.as_deref(),
                        self.settings.custom_rife_path.as_deref(),
                        self.settings.custom_realesrgan_path.as_deref(),
                        self.settings.custom_waifu2x_path.as_deref(),
                    ) {
                        if new_bins.rife_path.is_some() {
                            self.framerate_draft.interpolation = FrameInterpolationMethod::AiRifeGpu;
                            self.set_status(
                                format!("Enabled RIFE AI GPU frame generation ({})", path.display()),
                                false,
                            );
                        } else {
                            self.set_status(
                                format!(
                                    "Selected binary '{}' did not respond as rife-ncnn-vulkan",
                                    path.display()
                                ),
                                true,
                            );
                        }
                        self.binaries = Some(new_bins);
                    }
                }
                ctx.request_repaint();
            }

            if reset_settings {
                self.framerate_draft = FrameRateSettings::default();
                self.framerate_assume_input = format!("{src_fps:.3}");
                self.framerate_speed_input = "1.000".to_string();
                self.framerate_convert_input = format!("{:.3}", (src_fps * 2.0).min(240.0));
                ctx.request_repaint();
            }
            if apply_settings {
                if matches!(self.framerate_draft.source_mode, SourceFpsMode::AssumeFps(_)) {
                    if let Ok(v) = self.framerate_assume_input.trim().parse::<f64>() {
                        if v.is_finite() && v > 0.0 {
                            self.framerate_draft.source_mode =
                                SourceFpsMode::AssumeFps(v.clamp(0.1, 1000.0));
                        }
                    }
                }
                if matches!(
                    self.framerate_draft.source_mode,
                    SourceFpsMode::SpeedMultiplier(_)
                ) {
                    if let Ok(v) = self.framerate_speed_input.trim().parse::<f64>() {
                        if v.is_finite() && v > 0.0 {
                            self.framerate_draft.source_mode =
                                SourceFpsMode::SpeedMultiplier(v.clamp(0.05, 8.0));
                        }
                    }
                }
                if matches!(
                    self.framerate_draft.conversion_mode,
                    FrameRateConversionMode::ConvertToFps(_)
                ) {
                    if let Ok(v) = self.framerate_convert_input.trim().parse::<f64>() {
                        if v.is_finite() && v > 0.0 {
                            self.framerate_draft.conversion_mode =
                                FrameRateConversionMode::ConvertToFps(v.clamp(0.1, 1000.0));
                        }
                    }
                }
                self.export_settings.frame_rate = self.framerate_draft.clone();
                self.export_settings.custom_fps = None;
                if self.export_settings.frame_rate.requires_reencode()
                    && self.export_settings.processing_mode != VideoProcessingMode::FullProcessing
                {
                    self.export_settings.processing_mode = VideoProcessingMode::FullProcessing;
                }
                self.set_status(
                    format!(
                        "Frame rate updated: {}",
                        self.export_settings.frame_rate.summary_label()
                    ),
                    false,
                );
                ctx.request_repaint();
            }
            self.show_framerate_dialog = open && !close_dialog;
        }
    }
}

fn focus_dialog_viewport(ctx: &Context, id: &'static str) {
    ctx.send_viewport_cmd_to(
        egui::ViewportId::from_hash_of(id),
        egui::ViewportCommand::Focus,
    );
}

impl eframe::App for CutDubApp {
    fn update(&mut self, ctx: &Context, _frame: &mut eframe::Frame) {
        self.handle_dropped_files(ctx);
        self.handle_keyboard_shortcuts(ctx);
        self.poll_background_tasks(ctx);

        #[cfg(target_os = "macos")]
        if let Some(mut menu) = self.native_menu.take() {
            for cmd in menu.drain_commands() {
                self.execute_menu_command(ctx, cmd);
            }
            self.native_menu = Some(menu);
        }

        egui::TopBottomPanel::top("cutdub_top_bar").show(ctx, |ui| {
            if !self.native_menu_active() {
                self.render_menu_bar(ui);
                ui.separator();
            }
            self.render_toolbar(ui);
        });

        egui::TopBottomPanel::bottom("cutdub_status_bar")
            .exact_height(26.0)
            .show(ctx, |ui| {
                self.render_status_bar(ui);
            });

        egui::TopBottomPanel::bottom("cutdub_timeline_panel")
            .min_height(88.0)
            .show(ctx, |ui| {
                ui.add_space(4.0);
                self.render_timeline_and_transport(ui);
                ui.add_space(2.0);
            });

        if self.show_right_sidebar {
            egui::SidePanel::right("cutdub_right_sidebar")
                .default_width(350.0)
                .width_range(280.0..=520.0)
                .show(ctx, |ui| {
                    self.render_right_sidebar(ui);
                });
        }

        egui::CentralPanel::default().show(ctx, |ui| {
            self.render_preview_area(ui);
        });

        self.render_dialogs(ctx);

        #[cfg(target_os = "macos")]
        if let Some(mut menu) = self.native_menu.take() {
            let undo_label = match self.project.undo_description() {
                Some(d) => format!("Undo: {d}"),
                None => "Undo".to_string(),
            };
            let redo_label = match self.project.redo_description() {
                Some(d) => format!("Redo: {d}"),
                None => "Redo".to_string(),
            };
            let delete_label = if self.project.selection_range().is_some() {
                "Delete Selected Frames (⌫)".to_string()
            } else {
                "Delete Current Frame (⌫)".to_string()
            };
            let state = crate::native_menu::NativeMenuState {
                is_loaded: self.project.is_loaded(),
                can_export: self.project.is_loaded() && self.export_job.is_none(),
                has_selection: self.project.selection_range().is_some(),
                delete_label,
                can_undo: self.project.can_undo(),
                can_redo: self.project.can_redo(),
                undo_label,
                redo_label,
                keyboard_focus: ctx.wants_keyboard_input(),
                can_scan: self.project.is_loaded() && !self.is_scanning_timing,
                preview_layout: self.preview_layout,
                preview_zoom: self.preview_zoom,
                show_inspector: self.show_right_sidebar,
                processing_mode: self.export_settings.processing_mode,
                recent_files: &self.settings.recent_files,
                recent_projects: &self.settings.recent_projects,
            };
            menu.sync(&state);
            self.native_menu = Some(menu);
        }
    }
}

fn render_tool_download_progress(
    ui: &mut Ui,
    tool: ManagedTool,
    status: Option<&(ManagedTool, String, u64, Option<u64>)>,
) -> bool {
    let Some((active_tool, stage, downloaded, total)) = status else {
        return false;
    };
    if *active_tool != tool {
        return false;
    }
    let mut cancelled = false;
    ui.add_space(4.0);
    let dl_mb = (*downloaded as f64) / (1024.0 * 1024.0);
    if let Some(t) = total.filter(|&v| v > 0) {
        let frac = (*downloaded as f32 / t as f32).clamp(0.0, 1.0);
        let pct = (frac * 100.0).round();
        let tot_mb = (t as f64) / (1024.0 * 1024.0);
        ui.add(
            egui::ProgressBar::new(frac)
                .text(format!("{stage}  {pct:.0}% ({dl_mb:.1} / {tot_mb:.1} MB)")),
        );
    } else {
        ui.horizontal(|ui| {
            ui.spinner();
            ui.label(if *downloaded > 0 {
                format!("{stage}  ({dl_mb:.1} MB)")
            } else {
                stage.clone()
            });
        });
    }
    if ui.small_button("Cancel Download").clicked() {
        cancelled = true;
    }
    cancelled
}

fn configure_dark_theme(ctx: &Context) {
    // The custom preview and status colors are designed for a dark surface.
    ctx.set_theme(egui::Theme::Dark);
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = Color32::from_rgb(24, 27, 34);
    visuals.panel_fill = Color32::from_rgb(24, 27, 34);
    visuals.extreme_bg_color = Color32::from_rgb(14, 16, 20);
    visuals.widgets.noninteractive.bg_fill = Color32::from_rgb(32, 36, 44);
    visuals.widgets.inactive.bg_fill = Color32::from_rgb(38, 43, 54);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(52, 60, 76);
    visuals.widgets.active.bg_fill = Color32::from_rgb(65, 130, 215);
    visuals.selection.bg_fill = Color32::from_rgb(55, 125, 210);
    visuals.window_corner_radius = CornerRadius::same(6);
    ctx.set_visuals(visuals);
}

// OS key repeat can outrun decoding by hundreds of frames per second when each
// event jumps ten frames or a GOP. Never queue repeats behind an unseen image.
fn navigation_repeat_ready(events: &[egui::Event], preview_ready: bool) -> bool {
    preview_ready || !events.iter().any(|event| matches!(event,
        egui::Event::Key {
            key: Key::ArrowLeft | Key::ArrowRight | Key::PageUp | Key::PageDown,
            pressed: true, repeat: true, ..
        }
    ))
}

#[cfg(test)]
mod navigation_tests {
    use super::*;

    fn arrow_event(repeat: bool, modifiers: Modifiers) -> egui::Event {
        egui::Event::Key {
            key: Key::ArrowRight, physical_key: None,
            pressed: true, repeat, modifiers,
        }
    }

    #[test]
    fn held_navigation_waits_for_visible_target_without_blocking_fresh_presses() {
        for modifiers in [Modifiers::NONE, Modifiers::ALT, Modifiers::SHIFT] {
            let repeat = [arrow_event(true, modifiers)];
            assert!(!navigation_repeat_ready(&repeat, false));
            assert!(navigation_repeat_ready(&repeat, true));
            let press = [arrow_event(false, modifiers)];
            assert!(navigation_repeat_ready(&press, false));
        }
    }
}
