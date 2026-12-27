//! Cross-platform OS integration, application configuration directories,
//! and FFmpeg/ffprobe binary discovery for CutDub.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use directories::ProjectDirs;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tracing::{debug, info, warn};

mod downloader;
pub use downloader::{
    read_installed_manifest, start_tool_download, start_tool_update_check, InstalledToolManifest,
    ManagedTool, ToolDownloadEvent, ToolDownloadHandle, ToolUpdateCheckHandle, ToolUpdateInfo,
    DDCOLOR_MODEL_FILENAME, LAMA_MODEL_FILENAME, NAFNET_MODEL_FILENAME, ZERO_DCE_MODEL_FILENAME,
};

#[derive(Debug, Error)]
pub enum PlatformError {
    #[error("FFmpeg binary not found. Looked in PATH and standard system directories.")]
    FfmpegNotFound,
    #[error("ffprobe binary not found. Looked in PATH and standard system directories.")]
    FfprobeNotFound,
    #[error("Failed to execute binary '{path}': {source}")]
    ExecutionFailed {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("Binary '{path}' exited with non-zero status")]
    NonZeroExit { path: PathBuf },
    #[error("Configuration error: {0}")]
    Config(String),
}

/// Discovered and verified paths + versions for `ffmpeg`, `ffprobe`, and optional external tools
/// (such as `vvencapp`, `rife-ncnn-vulkan`, and `realesrgan-ncnn-vulkan`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FfmpegBinaries {
    pub ffmpeg_path: PathBuf,
    pub ffprobe_path: PathBuf,
    pub ffmpeg_version: String,
    pub ffprobe_version: String,
    #[serde(default)]
    pub vvencapp_path: Option<PathBuf>,
    #[serde(default)]
    pub vvencapp_version: Option<String>,
    #[serde(default)]
    pub svtav2_path: Option<PathBuf>,
    #[serde(default)]
    pub svtav2_version: Option<String>,
    #[serde(default)]
    pub avmdec_path: Option<PathBuf>,
    #[serde(default)]
    pub avmdec_version: Option<String>,
    #[serde(default)]
    pub rife_path: Option<PathBuf>,
    #[serde(default)]
    pub rife_version: Option<String>,
    #[serde(default)]
    pub realesrgan_path: Option<PathBuf>,
    #[serde(default)]
    pub realesrgan_version: Option<String>,
    #[serde(default)]
    pub waifu2x_path: Option<PathBuf>,
    #[serde(default)]
    pub waifu2x_version: Option<String>,
    #[serde(default)]
    pub lama_model_path: Option<PathBuf>,
    #[serde(default)]
    pub zero_dce_model_path: Option<PathBuf>,
    #[serde(default)]
    pub ddcolor_model_path: Option<PathBuf>,
    #[serde(default)]
    pub nafnet_model_path: Option<PathBuf>,
}

impl FfmpegBinaries {
    /// Discover `ffmpeg`, `ffprobe`, and optional `vvencapp` / `rife-ncnn-vulkan` /
    /// `realesrgan-ncnn-vulkan` / `waifu2x-ncnn-vulkan` using user-configured overrides,
    /// environment variables, `PATH`, and standard platform locations.
    pub fn discover(
        explicit_ffmpeg: Option<&Path>,
        explicit_ffprobe: Option<&Path>,
    ) -> Result<Self, PlatformError> {
        Self::discover_all(explicit_ffmpeg, explicit_ffprobe, None, None, None)
    }

    /// Same as [`Self::discover`], also accepting an explicit path override for `rife-ncnn-vulkan`.
    pub fn discover_with_rife(
        explicit_ffmpeg: Option<&Path>,
        explicit_ffprobe: Option<&Path>,
        explicit_rife: Option<&Path>,
    ) -> Result<Self, PlatformError> {
        Self::discover_all(explicit_ffmpeg, explicit_ffprobe, explicit_rife, None, None)
    }

    /// Same as [`Self::discover`], also accepting explicit path overrides for `rife-ncnn-vulkan`,
    /// `realesrgan-ncnn-vulkan`, and `waifu2x-ncnn-vulkan`.
    pub fn discover_all(
        explicit_ffmpeg: Option<&Path>,
        explicit_ffprobe: Option<&Path>,
        explicit_rife: Option<&Path>,
        explicit_realesrgan: Option<&Path>,
        explicit_waifu2x: Option<&Path>,
    ) -> Result<Self, PlatformError> {
        let paths = AppPaths::resolve();
        let managed_ffmpeg = paths.managed_ffmpeg_dir();
        let managed_vvenc = paths.managed_vvenc_dir();
        let managed_svtav2 = paths.managed_svtav2_dir();
        let managed_rife = paths.managed_rife_dir();
        let managed_realesrgan = paths.managed_realesrgan_dir();
        let managed_waifu2x = paths.managed_waifu2x_dir();

        let ffmpeg_path = resolve_binary(
            "ffmpeg",
            "CUTDUB_FFMPEG",
            explicit_ffmpeg,
            Some(&managed_ffmpeg),
        )
        .ok_or(PlatformError::FfmpegNotFound)?;
        let ffprobe_path = resolve_binary(
            "ffprobe",
            "CUTDUB_FFPROBE",
            explicit_ffprobe,
            Some(&managed_ffmpeg),
        )
        .ok_or(PlatformError::FfprobeNotFound)?;

        let ffmpeg_version = query_version(&ffmpeg_path)?;
        let ffprobe_version = query_version(&ffprobe_path)?;

        let mut vvencapp_path =
            resolve_binary("vvencapp", "CUTDUB_VVENCAPP", None, Some(&managed_vvenc));
        if vvencapp_path.is_none() {
            if let Some(parent) = ffmpeg_path.parent() {
                let sibling = parent.join(binary_executable_name("vvencapp"));
                if is_executable_file(&sibling) {
                    vvencapp_path = Some(sibling);
                }
            }
        }
        let vvencapp_version = vvencapp_path
            .as_deref()
            .and_then(|p| query_version_flag(p, "--version").ok());
        // A file on PATH can have missing shared libraries or be non-functional.
        if vvencapp_version.is_none() {
            vvencapp_path = None;
        }

        let mut svtav2_path =
            resolve_binary("svtav2", "CUTDUB_SVTAV2", None, Some(&managed_svtav2));
        if svtav2_path.is_none() {
            if let Some(parent) = ffmpeg_path.parent() {
                let sibling = parent.join(binary_executable_name("svtav2"));
                if is_executable_file(&sibling) {
                    svtav2_path = Some(sibling);
                }
            }
        }
        let svtav2_version = svtav2_path.as_deref().and_then(probe_svtav2_binary);
        if svtav2_version.is_none() {
            svtav2_path = None;
        }

        let mut avmdec_path =
            resolve_binary("avmdec", "CUTDUB_AVMDEC", None, Some(&managed_svtav2));
        if avmdec_path.is_none() {
            if let Some(parent) = svtav2_path.as_deref().and_then(Path::parent) {
                let sibling = parent.join(binary_executable_name("avmdec"));
                if is_executable_file(&sibling) {
                    avmdec_path = Some(sibling);
                }
            }
        }
        if avmdec_path.is_none() {
            if let Some(parent) = ffmpeg_path.parent() {
                let sibling = parent.join(binary_executable_name("avmdec"));
                if is_executable_file(&sibling) {
                    avmdec_path = Some(sibling);
                }
            }
        }
        let avmdec_version = avmdec_path.as_deref().and_then(probe_avmdec_binary);
        if avmdec_version.is_none() {
            avmdec_path = None;
        }

        let mut rife_path = resolve_binary(
            "rife-ncnn-vulkan",
            "CUTDUB_RIFE",
            explicit_rife,
            Some(&managed_rife),
        );
        if rife_path.is_none() {
            if let Some(parent) = ffmpeg_path.parent() {
                let sibling = parent.join(binary_executable_name("rife-ncnn-vulkan"));
                if is_executable_file(&sibling) {
                    rife_path = Some(sibling);
                }
            }
        }
        let rife_version = rife_path.as_deref().and_then(probe_rife_binary);
        if rife_version.is_none() {
            rife_path = None;
        }

        let mut realesrgan_path = resolve_binary(
            "realesrgan-ncnn-vulkan",
            "CUTDUB_REALESRGAN",
            explicit_realesrgan,
            Some(&managed_realesrgan),
        );
        if realesrgan_path.is_none() {
            if let Some(parent) = ffmpeg_path.parent() {
                let sibling = parent.join(binary_executable_name("realesrgan-ncnn-vulkan"));
                if is_executable_file(&sibling) {
                    realesrgan_path = Some(sibling);
                }
            }
        }
        let realesrgan_version = realesrgan_path
            .as_deref()
            .and_then(probe_realesrgan_binary);
        if realesrgan_version.is_none() {
            realesrgan_path = None;
        }

        let mut waifu2x_path = resolve_binary(
            "waifu2x-ncnn-vulkan",
            "CUTDUB_WAIFU2X",
            explicit_waifu2x,
            Some(&managed_waifu2x),
        );
        if waifu2x_path.is_none() {
            if let Some(parent) = ffmpeg_path.parent() {
                let sibling = parent.join(binary_executable_name("waifu2x-ncnn-vulkan"));
                if is_executable_file(&sibling) {
                    waifu2x_path = Some(sibling);
                }
            }
        }
        let waifu2x_version = waifu2x_path.as_deref().and_then(probe_waifu2x_binary);
        if waifu2x_version.is_none() {
            waifu2x_path = None;
        }

        let lama_model_path = resolve_managed_onnx_model(&paths, LAMA_MODEL_FILENAME);
        let zero_dce_model_path = resolve_managed_onnx_model(&paths, ZERO_DCE_MODEL_FILENAME);
        let ddcolor_model_path = resolve_managed_onnx_model(&paths, DDCOLOR_MODEL_FILENAME);
        let nafnet_model_path = resolve_managed_onnx_model(&paths, NAFNET_MODEL_FILENAME);

        info!(
            ffmpeg = %ffmpeg_path.display(),
            ffprobe = %ffprobe_path.display(),
            vvencapp = ?vvencapp_path,
            svtav2 = ?svtav2_path,
            rife = ?rife_path,
            realesrgan = ?realesrgan_path,
            waifu2x = ?waifu2x_path,
            lama_model = ?lama_model_path,
            zero_dce_model = ?zero_dce_model_path,
            ddcolor_model = ?ddcolor_model_path,
            nafnet_model = ?nafnet_model_path,
            version = %ffmpeg_version,
            "Discovered FFmpeg toolchain"
        );

        Ok(Self {
            ffmpeg_path,
            ffprobe_path,
            ffmpeg_version,
            ffprobe_version,
            vvencapp_path,
            vvencapp_version,
            svtav2_path,
            svtav2_version,
            avmdec_path,
            avmdec_version,
            rife_path,
            rife_version,
            realesrgan_path,
            realesrgan_version,
            waifu2x_path,
            waifu2x_version,
            lama_model_path,
            zero_dce_model_path,
            ddcolor_model_path,
            nafnet_model_path,
        })
    }
}

/// Probes `svtav2 --version`, returning its first non-empty version line when executable.
pub fn probe_svtav2_binary(binary_path: &Path) -> Option<String> {
    let mut cmd = Command::new(binary_path);
    cmd.arg("--version");
    configure_background_command(&mut cmd);
    let output = cmd.output().ok()?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let combined = format!("{stdout}\n{stderr}");
    let first_line = combined
        .lines()
        .find(|l| !l.trim().is_empty())
        .map(|l| l.trim().to_string())?;
    let lower = combined.to_ascii_lowercase();
    if output.status.success() || lower.contains("svt-av2") || lower.contains("svtav2") {
        Some(first_line)
    } else {
        None
    }
}

/// Probes `avmdec --help`, accepting either zero or non-zero exit codes as long as the
/// binary executes and prints usage text mentioning `avmdec` or `usage`.
pub fn probe_avmdec_binary(binary_path: &Path) -> Option<String> {
    let mut cmd = Command::new(binary_path);
    cmd.arg("--help");
    configure_background_command(&mut cmd);
    let output = cmd.output().ok()?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let combined = format!("{stdout}\n{stderr}");
    let lower = combined.to_ascii_lowercase();
    if output.status.success() || lower.contains("avmdec") || lower.contains("usage:") {
        let first_line = combined
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty() && l.to_ascii_lowercase().contains("avmdec"))
            .unwrap_or("avmdec (AV2 v1.0.0)");
        Some(first_line.to_string())
    } else {
        None
    }
}

/// Probes `waifu2x-ncnn-vulkan -h`, accepting either zero or non-zero exit codes as long as
/// the binary executes and prints usage text mentioning `waifu2x` or `usage`.
pub(crate) fn probe_waifu2x_binary(binary_path: &Path) -> Option<String> {
    let mut cmd = Command::new(binary_path);
    cmd.arg("-h");
    configure_background_command(&mut cmd);
    let output = cmd.output().ok()?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let combined = format!("{stdout}\n{stderr}");
    let lower = combined.to_lowercase();
    if lower.contains("waifu2x") || lower.contains("usage") {
        let first_line = combined
            .lines()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("waifu2x-ncnn-vulkan")
            .trim()
            .to_string();
        Some(first_line)
    } else {
        None
    }
}

/// Probes `realesrgan-ncnn-vulkan -h`, accepting either zero or non-zero exit codes as long as
/// the binary executes and prints usage text mentioning `realesrgan` or `usage`.
pub(crate) fn probe_realesrgan_binary(binary_path: &Path) -> Option<String> {
    let mut cmd = Command::new(binary_path);
    cmd.arg("-h");
    configure_background_command(&mut cmd);
    let output = cmd.output().ok()?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let combined = format!("{stdout}\n{stderr}");
    let lower = combined.to_lowercase();
    if lower.contains("realesrgan") || lower.contains("usage") {
        let first_line = combined
            .lines()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("realesrgan-ncnn-vulkan")
            .trim()
            .to_string();
        Some(first_line)
    } else {
        None
    }
}

/// Probes `rife-ncnn-vulkan -h`, accepting either zero or non-zero exit codes as long as the
/// binary executes and prints usage text mentioning `rife` or `usage`.
pub(crate) fn probe_rife_binary(binary_path: &Path) -> Option<String> {
    let mut cmd = Command::new(binary_path);
    cmd.arg("-h");
    configure_background_command(&mut cmd);
    let output = cmd.output().ok()?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let combined = format!("{stdout}\n{stderr}");
    let lower = combined.to_lowercase();
    if lower.contains("rife") || lower.contains("usage") {
        let first_line = combined
            .lines()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("rife-ncnn-vulkan")
            .trim()
            .to_string();
        Some(first_line)
    } else {
        None
    }
}

fn binary_executable_name(base: &str) -> String {
    if cfg!(windows) {
        format!("{base}.exe")
    } else {
        base.to_string()
    }
}

fn resolve_binary(
    base_name: &str,
    env_var: &str,
    explicit: Option<&Path>,
    managed_dir: Option<&Path>,
) -> Option<PathBuf> {
    // 1. Explicit user-configured override
    if let Some(p) = explicit {
        if is_executable_file(p) {
            return Some(p.to_path_buf());
        }
        warn!(path = %p.display(), "Explicit binary path does not exist or is not a file");
    }

    // 2. Environment variable override
    if let Ok(val) = env::var(env_var) {
        let p = PathBuf::from(val);
        if is_executable_file(&p) {
            return Some(p);
        }
    }

    let exe_name = binary_executable_name(base_name);

    // 3. CutDub managed tools directory (downloaded in-app)
    if let Some(dir) = managed_dir {
        let candidate = dir.join(&exe_name);
        if is_executable_file(&candidate) {
            debug!(candidate = %candidate.display(), "Found binary in managed tools directory");
            return Some(candidate);
        }
    }

    // 4. Sibling to current CutDub executable (supports portable/bundled layouts)
    if let Ok(cur_exe) = env::current_exe() {
        if let Some(exe_dir) = cur_exe.parent() {
            let candidate = exe_dir.join(&exe_name);
            if is_executable_file(&candidate) {
                debug!(candidate = %candidate.display(), "Found binary next to CutDub executable");
                return Some(candidate);
            }
        }
    }

    // 5. Search PATH
    if let Some(path_os) = env::var_os("PATH") {
        for dir in env::split_paths(&path_os) {
            let candidate = dir.join(&exe_name);
            if is_executable_file(&candidate) {
                debug!(candidate = %candidate.display(), "Found binary in PATH");
                return Some(candidate);
            }
        }
    }

    // 6. Search common platform-specific fallback locations (important when launched as a GUI bundle)
    let fallback_dirs: &[&str] = if cfg!(target_os = "macos") {
        &[
            "/opt/homebrew/bin",
            "/usr/local/bin",
            "/opt/local/bin",
            "/usr/bin",
        ]
    } else if cfg!(target_os = "windows") {
        &[
            r"C:\ffmpeg\bin",
            r"C:\Program Files\ffmpeg\bin",
            r"C:\ProgramData\chocolatey\bin",
        ]
    } else {
        &["/usr/local/bin", "/usr/bin", "/snap/bin"]
    };

    for dir in fallback_dirs {
        let candidate = Path::new(dir).join(&exe_name);
        if is_executable_file(&candidate) {
            debug!(candidate = %candidate.display(), "Found binary in fallback directory");
            return Some(candidate);
        }
    }

    None
}

fn is_executable_file(path: &Path) -> bool {
    path.is_file()
}

/// Runs `<binary> -version` and returns the first line of output.
pub fn query_version(binary_path: &Path) -> Result<String, PlatformError> {
    query_version_flag(binary_path, "-version")
}

/// Runs `<binary> <flag>` and returns the first non-empty line of output.
pub fn query_version_flag(binary_path: &Path, flag: &str) -> Result<String, PlatformError> {
    let mut cmd = Command::new(binary_path);
    cmd.arg(flag);
    configure_background_command(&mut cmd);

    let output = cmd
        .output()
        .map_err(|source| PlatformError::ExecutionFailed {
            path: binary_path.to_path_buf(),
            source,
        })?;

    if !output.status.success() {
        return Err(PlatformError::NonZeroExit {
            path: binary_path.to_path_buf(),
        });
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let first_line = stdout
        .lines()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("Unknown version")
        .trim();
    Ok(first_line.to_string())
}

/// Applies platform-neutral command flags (such as hiding console windows on Windows).
pub fn configure_background_command(_cmd: &mut Command) {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        _cmd.creation_flags(CREATE_NO_WINDOW);
    }
}

/// Platform-independent paths for CutDub configuration, presets, and caches.
#[derive(Debug, Clone)]
pub struct AppPaths {
    pub config_dir: PathBuf,
    pub cache_dir: PathBuf,
    pub settings_file: PathBuf,
    pub presets_file: PathBuf,
}

impl AppPaths {
    pub fn resolve() -> Self {
        if let Some(proj_dirs) = ProjectDirs::from("org", "CutDub", "CutDub") {
            let config_dir = proj_dirs.config_dir().to_path_buf();
            let cache_dir = proj_dirs.cache_dir().to_path_buf();
            Self::from_dirs(config_dir, cache_dir)
        } else {
            let fallback = env::temp_dir().join("cutdub");
            Self::from_dirs(fallback.join("config"), fallback.join("cache"))
        }
    }

    pub fn from_dirs(config_dir: PathBuf, cache_dir: PathBuf) -> Self {
        let settings_file = config_dir.join("settings.json");
        let presets_file = config_dir.join("encoding_presets.json");
        Self {
            config_dir,
            cache_dir,
            settings_file,
            presets_file,
        }
    }

    pub fn ensure_dirs(&self) -> std::io::Result<()> {
        fs::create_dir_all(&self.config_dir)?;
        fs::create_dir_all(&self.cache_dir)?;
        Ok(())
    }

    pub fn tools_dir(&self) -> PathBuf {
        self.config_dir.join("tools")
    }

    pub fn managed_ffmpeg_dir(&self) -> PathBuf {
        self.tools_dir().join("ffmpeg")
    }

    pub fn managed_vvenc_dir(&self) -> PathBuf {
        self.tools_dir().join("vvenc")
    }

    pub fn managed_svtav2_dir(&self) -> PathBuf {
        self.tools_dir().join("svtav2")
    }

    pub fn managed_rife_dir(&self) -> PathBuf {
        self.tools_dir().join("rife")
    }

    pub fn managed_realesrgan_dir(&self) -> PathBuf {
        self.tools_dir().join("realesrgan")
    }

    pub fn managed_waifu2x_dir(&self) -> PathBuf {
        self.tools_dir().join("waifu2x")
    }

    pub fn managed_onnx_models_dir(&self) -> PathBuf {
        self.tools_dir().join("models")
    }
}

/// Checks whether a managed ONNX model file exists in CutDub's `tools/models/` directory
/// with a non-trivial size (> 1024 bytes).
pub fn resolve_managed_onnx_model(paths: &AppPaths, filename: &str) -> Option<PathBuf> {
    let candidate = paths.managed_onnx_models_dir().join(filename);
    let meta = fs::metadata(&candidate).ok()?;
    if meta.is_file() && meta.len() > 1024 {
        Some(candidate)
    } else {
        None
    }
}

fn default_true() -> bool {
    true
}

/// Controls automatic background AI preview rendering in the Output pane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum AiPreviewMode {
    Off,
    #[default]
    AutoFast,
    AutoFull,
}

impl AiPreviewMode {
    pub const ALL: [Self; 3] = [Self::AutoFast, Self::AutoFull, Self::Off];

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::AutoFast => "Auto (Fast Proxy)",
            Self::AutoFull => "Auto (Full Res)",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::AutoFast => "Auto (Fast)",
            Self::AutoFull => "Auto (Full)",
        }
    }

    pub fn proxy_max_dim(self) -> Option<u32> {
        match self {
            Self::AutoFast => Some(768),
            Self::AutoFull | Self::Off => None,
        }
    }
}

/// Persistent user settings for CutDub.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppSettings {
    pub custom_ffmpeg_path: Option<PathBuf>,
    pub custom_ffprobe_path: Option<PathBuf>,
    #[serde(default)]
    pub custom_rife_path: Option<PathBuf>,
    #[serde(default)]
    pub custom_realesrgan_path: Option<PathBuf>,
    #[serde(default)]
    pub custom_waifu2x_path: Option<PathBuf>,
    #[serde(default)]
    pub custom_vvenc_path: Option<PathBuf>,
    #[serde(default)]
    pub custom_svtav2_path: Option<PathBuf>,
    pub frame_cache_capacity: usize,
    pub prefer_hardware_decode: bool,
    #[serde(default)]
    pub last_video_encoder: Option<String>,
    pub recent_files: Vec<PathBuf>,
    #[serde(default)]
    pub recent_projects: Vec<PathBuf>,
    pub max_recent_files: usize,
    #[serde(default = "default_true")]
    pub auto_check_tool_updates: bool,
    #[serde(default = "default_true")]
    pub auto_update_managed_tools: bool,
    #[serde(default)]
    pub last_tool_update_check_unix: u64,
    #[serde(default = "default_true")]
    pub show_export_live_preview: bool,
    #[serde(default)]
    pub ai_preview_mode: AiPreviewMode,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            custom_ffmpeg_path: None,
            custom_ffprobe_path: None,
            custom_rife_path: None,
            custom_realesrgan_path: None,
            custom_waifu2x_path: None,
            custom_vvenc_path: None,
            custom_svtav2_path: None,
            frame_cache_capacity: 48,
            prefer_hardware_decode: true,
            last_video_encoder: None,
            recent_files: Vec::new(),
            recent_projects: Vec::new(),
            max_recent_files: 10,
            auto_check_tool_updates: true,
            auto_update_managed_tools: true,
            last_tool_update_check_unix: 0,
            show_export_live_preview: true,
            ai_preview_mode: AiPreviewMode::AutoFast,
        }
    }
}

impl AppSettings {
    pub fn load(paths: &AppPaths) -> Self {
        if let Ok(bytes) = fs::read(&paths.settings_file) {
            if let Ok(settings) = serde_json::from_slice::<Self>(&bytes) {
                return settings;
            }
        }
        Self::default()
    }

    pub fn save(&self, paths: &AppPaths) -> Result<(), PlatformError> {
        paths
            .ensure_dirs()
            .map_err(|e| PlatformError::Config(e.to_string()))?;
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| PlatformError::Config(e.to_string()))?;
        fs::write(&paths.settings_file, json)
            .map_err(|e| PlatformError::Config(e.to_string()))?;
        Ok(())
    }

    pub fn add_recent_file(&mut self, path: PathBuf) {
        self.recent_files.retain(|p| p != &path);
        self.recent_files.insert(0, path);
        if self.recent_files.len() > self.max_recent_files {
            self.recent_files.truncate(self.max_recent_files);
        }
    }

    pub fn add_recent_project(&mut self, path: PathBuf) {
        self.recent_projects.retain(|p| p != &path);
        self.recent_projects.insert(0, path);
        if self.recent_projects.len() > self.max_recent_files {
            self.recent_projects.truncate(self.max_recent_files);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn test_settings_roundtrip_and_recent_files() {
        let tmp = TempDir::new().unwrap();
        let paths = AppPaths::from_dirs(tmp.path().join("cfg"), tmp.path().join("cache"));
        let mut settings = AppSettings::default();
        settings.add_recent_file(PathBuf::from("/tmp/a.mp4"));
        settings.add_recent_file(PathBuf::from("/tmp/b.mp4"));
        settings.add_recent_file(PathBuf::from("/tmp/a.mp4"));
        assert_eq!(settings.recent_files.len(), 2);
        assert_eq!(settings.recent_files[0], PathBuf::from("/tmp/a.mp4"));

        settings.save(&paths).unwrap();
        let loaded = AppSettings::load(&paths);
        assert_eq!(loaded.recent_files, settings.recent_files);
        assert_eq!(loaded.frame_cache_capacity, 48);
    }

    #[test]
    fn test_discover_ffmpeg_binaries() {
        // On the dev machine ffmpeg and ffprobe are installed in /opt/homebrew/bin
        let discovered = FfmpegBinaries::discover(None, None);
        assert!(discovered.is_ok(), "Expected ffmpeg and ffprobe to be discovered");
        let bins = discovered.unwrap();
        assert!(bins.ffmpeg_version.to_lowercase().contains("ffmpeg"));
        assert!(bins.ffprobe_version.to_lowercase().contains("ffprobe"));
    }
}
