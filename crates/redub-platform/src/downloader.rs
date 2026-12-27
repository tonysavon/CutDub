//! Cross-platform in-app downloader and installer for managed external tools (`FFmpeg` / `ffprobe`
//! and `rife-ncnn-vulkan` AI frame generation).

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tempfile::TempDir;
use tracing::{info, warn};
use zip::ZipArchive;

use crate::{
    binary_executable_name, configure_background_command, probe_realesrgan_binary,
    probe_rife_binary, probe_svtav2_binary, probe_waifu2x_binary, query_version,
    query_version_flag, AppPaths,
};

const MANIFEST_FILE: &str = "installed.json";

pub const LAMA_MODEL_FILENAME: &str = "lama_fp32.onnx";
pub const ZERO_DCE_MODEL_FILENAME: &str = "zero-dce-pp.onnx";
pub const DDCOLOR_MODEL_FILENAME: &str = "ddcolor-tiny-fp16.onnx";
pub const NAFNET_MODEL_FILENAME: &str = "deblurring_nafnet_2025may.onnx";

const CODECS_RELEASE_BASE: &str =
    "https://github.com/tonysavon/CutDub/releases/download/codecs-latest";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ManagedTool {
    Ffmpeg,
    Vvenc,
    SvtAv2,
    Rife,
    RealEsrgan,
    Waifu2x,
    LamaInpaint,
    ZeroDceLowLight,
    DdColor,
    NafnetDeblur,
}

impl ManagedTool {
    pub const ALL: [Self; 10] = [
        Self::Ffmpeg,
        Self::Vvenc,
        Self::SvtAv2,
        Self::Rife,
        Self::RealEsrgan,
        Self::Waifu2x,
        Self::LamaInpaint,
        Self::ZeroDceLowLight,
        Self::DdColor,
        Self::NafnetDeblur,
    ];

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Ffmpeg => "FFmpeg + ffprobe",
            Self::Vvenc => "VVenC H.266/VVC (vvencapp)",
            Self::SvtAv2 => "SVT-AV2 + avmdec (AV2 Encode & Decode)",
            Self::Rife => "RIFE AI (rife-ncnn-vulkan)",
            Self::RealEsrgan => "Real-ESRGAN AI (realesrgan-ncnn-vulkan)",
            Self::Waifu2x => "Waifu2x AI Denoise (waifu2x-ncnn-vulkan)",
            Self::LamaInpaint => "LaMa AI Inpainting (~198 MB)",
            Self::ZeroDceLowLight => "Zero-DCE++ AI Low-Light (~52 KB)",
            Self::DdColor => "DDColor AI Colorization (~129 MB)",
            Self::NafnetDeblur => "NAFNet AI Deblur (~88 MB)",
        }
    }

    pub fn is_onnx_model(self) -> bool {
        self.onnx_model_filename().is_some()
    }

    pub fn onnx_model_filename(self) -> Option<&'static str> {
        match self {
            Self::LamaInpaint => Some(LAMA_MODEL_FILENAME),
            Self::ZeroDceLowLight => Some(ZERO_DCE_MODEL_FILENAME),
            Self::DdColor => Some(DDCOLOR_MODEL_FILENAME),
            Self::NafnetDeblur => Some(NAFNET_MODEL_FILENAME),
            _ => None,
        }
    }

    fn onnx_model_source(self) -> Option<(&'static str, &'static str, &'static str)> {
        match self {
            Self::LamaInpaint => Some((
                LAMA_MODEL_FILENAME,
                "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx",
                "fp32-v1",
            )),
            Self::ZeroDceLowLight => Some((
                ZERO_DCE_MODEL_FILENAME,
                "https://huggingface.co/Hawkynt/photomanager-models/resolve/main/zero-dce-pp.onnx",
                "v1",
            )),
            Self::DdColor => Some((
                DDCOLOR_MODEL_FILENAME,
                "https://huggingface.co/edgetools/ddcolor/resolve/main/ddcolor-tiny-fp16.onnx",
                "tiny-fp16-v1",
            )),
            Self::NafnetDeblur => Some((
                NAFNET_MODEL_FILENAME,
                "https://huggingface.co/opencv/deblurring_nafnet/resolve/main/deblurring_nafnet_2025may.onnx",
                "2025may",
            )),
            _ => None,
        }
    }

    pub fn manifest_path(self, paths: &AppPaths) -> PathBuf {
        let dir = self.install_dir(paths);
        if let Some(filename) = self.onnx_model_filename() {
            dir.join(format!("{filename}.installed.json"))
        } else {
            dir.join(MANIFEST_FILE)
        }
    }

    pub fn install_dir(self, paths: &AppPaths) -> PathBuf {
        match self {
            Self::Ffmpeg => paths.managed_ffmpeg_dir(),
            Self::Vvenc => paths.managed_vvenc_dir(),
            Self::SvtAv2 => paths.managed_svtav2_dir(),
            Self::Rife => paths.managed_rife_dir(),
            Self::RealEsrgan => paths.managed_realesrgan_dir(),
            Self::Waifu2x => paths.managed_waifu2x_dir(),
            Self::LamaInpaint | Self::ZeroDceLowLight | Self::DdColor | Self::NafnetDeblur => {
                paths.managed_onnx_models_dir()
            }
        }
    }

    pub fn primary_binary_present(self, paths: &AppPaths) -> bool {
        let dir = self.install_dir(paths);
        match self {
            Self::Ffmpeg => {
                dir.join(binary_executable_name("ffmpeg")).is_file()
                    && dir.join(binary_executable_name("ffprobe")).is_file()
            }
            Self::Vvenc => dir.join(binary_executable_name("vvencapp")).is_file(),
            Self::SvtAv2 => dir.join(binary_executable_name("svtav2")).is_file(),
            Self::Rife => dir
                .join(binary_executable_name("rife-ncnn-vulkan"))
                .is_file(),
            Self::RealEsrgan => dir
                .join(binary_executable_name("realesrgan-ncnn-vulkan"))
                .is_file(),
            Self::Waifu2x => dir
                .join(binary_executable_name("waifu2x-ncnn-vulkan"))
                .is_file(),
            Self::LamaInpaint | Self::ZeroDceLowLight | Self::DdColor | Self::NafnetDeblur => {
                let Some(filename) = self.onnx_model_filename() else {
                    return false;
                };
                fs::metadata(dir.join(filename))
                    .map(|m| m.is_file() && m.len() > 1024)
                    .unwrap_or(false)
            }
        }
    }

    /// Returns `true` when the primary binary is installed inside CutDub's managed directory
    /// but a required companion binary added in a newer CutDub release (such as `avmdec` for
    /// `SVT-AV2`) is still missing.
    pub fn is_incomplete_install(self, paths: &AppPaths) -> bool {
        match self {
            Self::SvtAv2 => {
                self.primary_binary_present(paths)
                    && !self
                        .install_dir(paths)
                        .join(binary_executable_name("avmdec"))
                        .is_file()
            }
            _ => false,
        }
    }
}

/// Version metadata saved in `<managed_tool_dir>/installed.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledToolManifest {
    pub tool: ManagedTool,
    pub version_id: String,
    pub display_version: String,
    pub installed_at_unix: u64,
}

/// Result of comparing an installed managed tool against the latest upstream release.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolUpdateInfo {
    pub tool: ManagedTool,
    /// `Some(...)` only when the tool is installed inside CutDub's managed tools directory.
    pub installed_version: Option<String>,
    pub latest_version_id: String,
    pub latest_display_version: String,
    pub update_available: bool,
}

pub struct ToolUpdateCheckHandle {
    pub receiver: Receiver<Result<Vec<ToolUpdateInfo>, String>>,
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Reads the installed manifest for a CutDub-managed tool (only if its binary/model still exists).
pub fn read_installed_manifest(paths: &AppPaths, tool: ManagedTool) -> Option<InstalledToolManifest> {
    if !tool.primary_binary_present(paths) {
        return None;
    }
    let path = tool.manifest_path(paths);
    let data = fs::read(&path).ok()?;
    serde_json::from_slice(&data).ok()
}

fn write_installed_manifest(dir: &Path, manifest: &InstalledToolManifest) -> Result<(), String> {
    let file_name = if let Some(model_file) = manifest.tool.onnx_model_filename() {
        format!("{model_file}.installed.json")
    } else {
        MANIFEST_FILE.to_string()
    };
    let json = serde_json::to_string_pretty(manifest).map_err(|e| e.to_string())?;
    fs::write(dir.join(file_name), json)
        .map_err(|e| format!("Failed to write tool version manifest: {e}"))
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RemoteRelease {
    version_id: String,
    display_version: String,
    primary_url: String,
    secondary_url: Option<String>,
    expected_size_bytes: Option<u64>,
}

fn clean_hf_version_token(raw: &str) -> Option<String> {
    let s = raw.trim();
    let s = s.strip_prefix("W/").unwrap_or(s);
    let s = s.trim_matches('"').trim();
    if s.is_empty() {
        None
    } else {
        Some(s.to_string())
    }
}

fn parse_hf_head_version(
    linked_etag: Option<&str>,
    etag: Option<&str>,
    repo_commit: Option<&str>,
) -> Option<(String, String)> {
    let version_id = linked_etag
        .and_then(clean_hf_version_token)
        .or_else(|| etag.and_then(clean_hf_version_token))
        .or_else(|| repo_commit.and_then(clean_hf_version_token))?;
    let display_version = if version_id.len() > 10 {
        version_id.chars().take(10).collect()
    } else {
        version_id.clone()
    };
    Some((version_id, display_version))
}

fn resolve_latest_onnx_model(tool: ManagedTool) -> Result<RemoteRelease, String> {
    let (_, url, fallback_ver) = tool
        .onnx_model_source()
        .ok_or_else(|| format!("{} is not an ONNX model", tool.display_name()))?;
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .max_redirects(0)
        .max_redirects_will_error(false)
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_secs(10)))
        .build()
        .into();
    let resp = agent
        .head(url)
        .header("User-Agent", "CutDub")
        .call()
        .map_err(|e| format!("Failed checking latest {}: {e}", tool.display_name()))?;
    let status = resp.status().as_u16();
    if !(200..400).contains(&status) {
        return Err(format!(
            "Failed checking latest {}: HTTP {status}",
            tool.display_name()
        ));
    }
    let linked_etag = resp
        .headers()
        .get("x-linked-etag")
        .and_then(|v| v.to_str().ok());
    let etag = resp.headers().get("etag").and_then(|v| v.to_str().ok());
    let repo_commit = resp
        .headers()
        .get("x-repo-commit")
        .and_then(|v| v.to_str().ok());
    let expected_size_bytes = resp
        .headers()
        .get("x-linked-size")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        .or_else(|| {
            if (200..300).contains(&status) {
                resp.headers()
                    .get("content-length")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.parse::<u64>().ok())
            } else {
                None
            }
        });
    let (version_id, display_version) = parse_hf_head_version(linked_etag, etag, repo_commit)
        .unwrap_or_else(|| (fallback_ver.to_string(), fallback_ver.to_string()));
    Ok(RemoteRelease {
        version_id,
        display_version,
        primary_url: url.to_string(),
        secondary_url: None,
        expected_size_bytes,
    })
}

fn parse_martin_riedl_location(location: &str) -> Option<(String, String)> {
    // Example: /download/macos/arm64/1797088830_N-129895-g2e35c08f41/ffmpeg.zip
    let trimmed = location.trim();
    let segments: Vec<&str> = trimmed.split('/').filter(|s| !s.is_empty()).collect();
    if segments.len() < 2 {
        return None;
    }
    let version_id = segments[segments.len() - 2].to_string();
    if version_id.is_empty() || version_id == "snapshot" || version_id == "release" {
        return None;
    }
    let display_version = version_id
        .split_once('_')
        .map(|(_, rest)| rest.to_string())
        .unwrap_or_else(|| version_id.clone());
    Some((version_id, display_version))
}

fn parse_github_release_asset(json_text: &str, asset_match: &str) -> Result<(String, String), String> {
    let val: serde_json::Value =
        serde_json::from_str(json_text).map_err(|e| format!("Invalid GitHub API JSON: {e}"))?;
    let tag = val
        .get("tag_name")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "Missing tag_name in GitHub release JSON".to_string())?
        .to_string();
    let assets = val
        .get("assets")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "Missing assets array in GitHub release JSON".to_string())?;
    for asset in assets {
        let name = asset.get("name").and_then(|v| v.as_str()).unwrap_or("");
        if name.contains(asset_match) && !name.contains("shared") {
            if let Some(url) = asset.get("browser_download_url").and_then(|v| v.as_str()) {
                return Ok((tag, url.to_string()));
            }
        }
    }
    Err(format!(
        "No matching release asset containing '{asset_match}' found in tag '{tag}'"
    ))
}

fn parse_github_releases_asset(
    json_text: &str,
    name_prefix: &str,
    asset_suffix: &str,
) -> Result<(String, String), String> {
    let val: serde_json::Value =
        serde_json::from_str(json_text).map_err(|e| format!("Invalid GitHub API JSON: {e}"))?;
    let releases = val
        .as_array()
        .ok_or_else(|| "Expected GitHub releases JSON array".to_string())?;
    let prefix_lower = name_prefix.to_ascii_lowercase();
    let suffix_lower = asset_suffix.to_ascii_lowercase();
    for rel in releases {
        if rel.get("draft").and_then(|v| v.as_bool()).unwrap_or(false) {
            continue;
        }
        let Some(tag) = rel.get("tag_name").and_then(|v| v.as_str()) else {
            continue;
        };
        let Some(assets) = rel.get("assets").and_then(|v| v.as_array()) else {
            continue;
        };
        for asset in assets {
            let name = asset
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if name.contains(&prefix_lower)
                && name.ends_with(&suffix_lower)
                && !name.contains("shared")
            {
                if let Some(url) = asset.get("browser_download_url").and_then(|v| v.as_str()) {
                    return Ok((tag.to_string(), url.to_string()));
                }
            }
        }
    }
    Err(format!(
        "No matching release asset ('{name_prefix}*{asset_suffix}') found in recent GitHub releases"
    ))
}

fn query_agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(10)))
        .build()
        .into()
}

fn resolve_latest_ffmpeg() -> Result<RemoteRelease, String> {
    if cfg!(all(target_os = "macos", target_arch = "aarch64"))
        || cfg!(all(target_os = "macos", target_arch = "x86_64"))
    {
        let arch = if cfg!(target_arch = "aarch64") {
            "arm64"
        } else {
            "amd64"
        };
        let ffmpeg_url = format!("https://ffmpeg.martin-riedl.de/redirect/latest/macos/{arch}/snapshot/ffmpeg.zip");
        let ffprobe_url = format!("https://ffmpeg.martin-riedl.de/redirect/latest/macos/{arch}/snapshot/ffprobe.zip");
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .max_redirects(0)
            .max_redirects_will_error(false)
            .http_status_as_error(false)
            .timeout_global(Some(Duration::from_secs(10)))
            .build()
            .into();
        let resp = agent
            .get(&ffmpeg_url)
            .header("User-Agent", "CutDub")
            .call()
            .map_err(|e| format!("Failed checking latest FFmpeg build: {e}"))?;
        let location = resp
            .headers()
            .get("location")
            .and_then(|v| v.to_str().ok())
            .ok_or_else(|| "FFmpeg redirect response did not include Location header".to_string())?;
        let (version_id, display_version) = parse_martin_riedl_location(location)
            .ok_or_else(|| format!("Could not parse FFmpeg version from redirect '{location}'"))?;
        Ok(RemoteRelease {
            version_id,
            display_version,
            primary_url: ffmpeg_url,
            secondary_url: Some(ffprobe_url),
            expected_size_bytes: None,
        })
    } else if cfg!(all(target_os = "windows", target_arch = "x86_64"))
        || cfg!(all(target_os = "linux", target_arch = "x86_64"))
        || cfg!(all(target_os = "linux", target_arch = "aarch64"))
    {
        let asset_match = if cfg!(target_os = "windows") {
            "win64-gpl.zip"
        } else if cfg!(target_arch = "aarch64") {
            "linuxarm64-gpl.tar.xz"
        } else {
            "linux64-gpl.tar.xz"
        };
        let resp = query_agent()
            .get("https://api.github.com/repos/BtbN/FFmpeg-Builds/releases/latest")
            .header("User-Agent", "CutDub")
            .call()
            .map_err(|e| format!("Failed checking latest FFmpeg release: {e}"))?;
        let body = resp
            .into_body()
            .read_to_string()
            .map_err(|e| format!("Failed reading FFmpeg release JSON: {e}"))?;
        let (tag, url) = parse_github_release_asset(&body, asset_match)?;
        Ok(RemoteRelease {
            version_id: tag.clone(),
            display_version: tag,
            primary_url: url,
            secondary_url: None,
            expected_size_bytes: None,
        })
    } else {
        Err("Automatic FFmpeg update checks are not supported on this OS/architecture.".into())
    }
}

fn resolve_latest_rife() -> Result<RemoteRelease, String> {
    let asset_match = if cfg!(target_os = "macos") {
        "-macos.zip"
    } else if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
        "-windows.zip"
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        "-ubuntu.zip"
    } else {
        return Err("Automatic RIFE update checks are not supported on this OS/architecture.".into());
    };
    let resp = query_agent()
        .get("https://api.github.com/repos/nihui/rife-ncnn-vulkan/releases/latest")
        .header("User-Agent", "CutDub")
        .call()
        .map_err(|e| format!("Failed checking latest RIFE release: {e}"))?;
    let body = resp
        .into_body()
        .read_to_string()
        .map_err(|e| format!("Failed reading RIFE release JSON: {e}"))?;
    let (tag, url) = parse_github_release_asset(&body, asset_match)?;
    Ok(RemoteRelease {
        version_id: tag.clone(),
        display_version: tag,
        primary_url: url,
        secondary_url: None,
        expected_size_bytes: None,
    })
}

fn resolve_latest_realesrgan() -> Result<RemoteRelease, String> {
    let asset_suffix = if cfg!(target_os = "macos") {
        "-macos.zip"
    } else if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
        "-windows.zip"
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        "-ubuntu.zip"
    } else {
        return Err(
            "Automatic Real-ESRGAN update checks are not supported on this OS/architecture.".into(),
        );
    };
    let resp = query_agent()
        .get("https://api.github.com/repos/xinntao/Real-ESRGAN/releases?per_page=10")
        .header("User-Agent", "CutDub")
        .call()
        .map_err(|e| format!("Failed checking latest Real-ESRGAN release: {e}"))?;
    let body = resp
        .into_body()
        .read_to_string()
        .map_err(|e| format!("Failed reading Real-ESRGAN release JSON: {e}"))?;
    let (tag, url) = parse_github_releases_asset(&body, "realesrgan-ncnn-vulkan", asset_suffix)?;
    Ok(RemoteRelease {
        version_id: tag.clone(),
        display_version: tag,
        primary_url: url,
        secondary_url: None,
        expected_size_bytes: None,
    })
}

fn resolve_latest_waifu2x() -> Result<RemoteRelease, String> {
    let asset_match = if cfg!(target_os = "macos") {
        "-macos.zip"
    } else if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
        "-windows.zip"
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        "-linux.zip"
    } else {
        return Err(
            "Automatic Waifu2x update checks are not supported on this OS/architecture.".into(),
        );
    };
    let resp = query_agent()
        .get("https://api.github.com/repos/nihui/waifu2x-ncnn-vulkan/releases/latest")
        .header("User-Agent", "CutDub")
        .call()
        .map_err(|e| format!("Failed checking latest Waifu2x release: {e}"))?;
    let body = resp
        .into_body()
        .read_to_string()
        .map_err(|e| format!("Failed reading Waifu2x release JSON: {e}"))?;
    let (tag, url) = parse_github_release_asset(&body, asset_match)?;
    Ok(RemoteRelease {
        version_id: tag.clone(),
        display_version: tag,
        primary_url: url,
        secondary_url: None,
        expected_size_bytes: None,
    })
}

/// Checks upstream releases in the background for the specified managed tools.
/// Only marks `update_available = true` when the tool is installed inside CutDub's managed
/// tools directory (system binaries installed via Homebrew/apt/winget are never overwritten).
pub fn start_tool_update_check(paths: AppPaths, tools: Vec<ManagedTool>) -> ToolUpdateCheckHandle {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let mut results = Vec::with_capacity(tools.len());
        let mut errors = Vec::new();
        for tool in tools {
            let remote = match tool {
                ManagedTool::Ffmpeg => resolve_latest_ffmpeg(),
                ManagedTool::Vvenc => resolve_latest_codec_plugin("vvenc", "vvencapp", "v1.14.0"),
                ManagedTool::SvtAv2 => {
                    resolve_latest_codec_plugin("svtav2", "svtav2", "v0.1+avmdec-v1.0.0")
                }
                ManagedTool::Rife => resolve_latest_rife(),
                ManagedTool::RealEsrgan => resolve_latest_realesrgan(),
                ManagedTool::Waifu2x => resolve_latest_waifu2x(),
                ManagedTool::LamaInpaint
                | ManagedTool::ZeroDceLowLight
                | ManagedTool::DdColor
                | ManagedTool::NafnetDeblur => resolve_latest_onnx_model(tool),
            };
            match remote {
                Ok(rel) => {
                    let managed_present = tool.primary_binary_present(&paths);
                    let incomplete = tool.is_incomplete_install(&paths);
                    let manifest = read_installed_manifest(&paths, tool);
                    let (installed_version, mut update_available) = if !managed_present {
                        (None, false)
                    } else if let Some(m) = manifest {
                        let mut avail = m.version_id != rel.version_id;
                        let mut inst_ver = m.display_version;
                        if avail {
                            if let Some((filename, _, static_ver)) = tool.onnx_model_source() {
                                if m.version_id == static_ver {
                                    let local_size = fs::metadata(tool.install_dir(&paths).join(filename))
                                        .ok()
                                        .map(|meta| meta.len());
                                    if local_size.is_some() && local_size == rel.expected_size_bytes {
                                        let migrated = InstalledToolManifest {
                                            tool,
                                            version_id: rel.version_id.clone(),
                                            display_version: rel.display_version.clone(),
                                            installed_at_unix: m.installed_at_unix,
                                        };
                                        let _ = write_installed_manifest(
                                            &tool.install_dir(&paths),
                                            &migrated,
                                        );
                                        inst_ver = rel.display_version.clone();
                                        avail = false;
                                    }
                                }
                            }
                        }
                        (Some(inst_ver), avail)
                    } else {
                        (Some("unknown".into()), true)
                    };
                    if incomplete {
                        update_available = true;
                    }
                    results.push(ToolUpdateInfo {
                        tool,
                        installed_version,
                        latest_version_id: rel.version_id,
                        latest_display_version: rel.display_version,
                        update_available,
                    });
                }
                Err(e) => {
                    errors.push(format!("{}: {e}", tool.display_name()));
                }
            }
        }
        if results.is_empty() && !errors.is_empty() {
            let _ = tx.send(Err(errors.join(" | ")));
        } else {
            let _ = tx.send(Ok(results));
        }
    });
    ToolUpdateCheckHandle { receiver: rx }
}

#[derive(Debug, Clone)]
pub enum ToolDownloadEvent {
    Progress {
        stage: String,
        downloaded_bytes: u64,
        total_bytes: Option<u64>,
    },
    Completed {
        tool: ManagedTool,
        install_dir: PathBuf,
    },
    Failed(String),
    Cancelled,
}

pub struct ToolDownloadHandle {
    pub tool: ManagedTool,
    pub receiver: Receiver<ToolDownloadEvent>,
    pub cancel_flag: Arc<AtomicBool>,
}

impl ToolDownloadHandle {
    pub fn cancel(&self) {
        self.cancel_flag.store(true, Ordering::SeqCst);
    }
}

/// Starts a background download and installation of `tool` into `paths.tools_dir()`.
pub fn start_tool_download(paths: AppPaths, tool: ManagedTool) -> ToolDownloadHandle {
    let (tx, rx) = mpsc::channel();
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let cancel_clone = Arc::clone(&cancel_flag);

    thread::spawn(move || {
        let res = match tool {
            ManagedTool::Ffmpeg => install_ffmpeg(&paths, &cancel_clone, &tx),
            ManagedTool::Vvenc => install_codec_plugin(ManagedTool::Vvenc, &paths, &cancel_clone, &tx),
            ManagedTool::SvtAv2 => install_codec_plugin(ManagedTool::SvtAv2, &paths, &cancel_clone, &tx),
            ManagedTool::Rife => install_rife(&paths, &cancel_clone, &tx),
            ManagedTool::RealEsrgan => install_realesrgan(&paths, &cancel_clone, &tx),
            ManagedTool::Waifu2x => install_waifu2x(&paths, &cancel_clone, &tx),
            ManagedTool::LamaInpaint
            | ManagedTool::ZeroDceLowLight
            | ManagedTool::DdColor
            | ManagedTool::NafnetDeblur => install_onnx_model(tool, &paths, &cancel_clone, &tx),
        };
        match res {
            Ok(install_dir) => {
                let _ = tx.send(ToolDownloadEvent::Completed { tool, install_dir });
            }
            Err(e) if cancel_clone.load(Ordering::SeqCst) || e == "__CANCELLED__" => {
                let _ = tx.send(ToolDownloadEvent::Cancelled);
            }
            Err(e) => {
                let _ = tx.send(ToolDownloadEvent::Failed(e));
            }
        }
    });

    ToolDownloadHandle {
        tool,
        receiver: rx,
        cancel_flag,
    }
}

fn download_file_with_progress(
    url: &str,
    dest_path: &Path,
    stage: &str,
    cancel_flag: &AtomicBool,
    tx: &Sender<ToolDownloadEvent>,
) -> Result<(), String> {
    if cancel_flag.load(Ordering::SeqCst) {
        return Err("__CANCELLED__".into());
    }
    let _ = tx.send(ToolDownloadEvent::Progress {
        stage: stage.to_string(),
        downloaded_bytes: 0,
        total_bytes: None,
    });

    let response = ureq::get(url)
        .header("User-Agent", "CutDub")
        .call()
        .map_err(|e| format!("Download failed ({url}): {e}"))?;

    let total_bytes = response
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok());

    let _ = tx.send(ToolDownloadEvent::Progress {
        stage: stage.to_string(),
        downloaded_bytes: 0,
        total_bytes,
    });

    let mut reader = response.into_body().into_reader();
    let mut file = File::create(dest_path)
        .map_err(|e| format!("Failed to create temp file '{}': {e}", dest_path.display()))?;

    let mut buf = vec![0u8; 64 * 1024];
    let mut downloaded = 0u64;
    let mut last_emit = Instant::now();

    loop {
        if cancel_flag.load(Ordering::SeqCst) {
            return Err("__CANCELLED__".into());
        }
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("Network read error: {e}"))?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])
            .map_err(|e| format!("Disk write error: {e}"))?;
        downloaded += n as u64;

        if last_emit.elapsed() >= Duration::from_millis(60) {
            let _ = tx.send(ToolDownloadEvent::Progress {
                stage: stage.to_string(),
                downloaded_bytes: downloaded,
                total_bytes,
            });
            last_emit = Instant::now();
        }
    }
    file.flush()
        .map_err(|e| format!("Failed to flush downloaded file: {e}"))?;

    let _ = tx.send(ToolDownloadEvent::Progress {
        stage: stage.to_string(),
        downloaded_bytes: downloaded,
        total_bytes: total_bytes.or(Some(downloaded)),
    });
    Ok(())
}

fn set_executable_if_unix(_path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = fs::metadata(_path) {
            let mut perms = meta.permissions();
            perms.set_mode(0o755);
            let _ = fs::set_permissions(_path, perms);
        }
    }
}

fn clear_macos_quarantine(_dir: &Path) {
    #[cfg(target_os = "macos")]
    {
        let mut cmd = Command::new("xattr");
        cmd.args(["-dr", "com.apple.quarantine"]).arg(_dir);
        let _ = cmd.output();
    }
}

fn replace_dir_contents(staging_dir: &Path, target_dir: &Path) -> Result<(), String> {
    if let Some(parent) = target_dir.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create tools directory '{}': {e}", parent.display()))?;
    }
    let backup_dir = target_dir.with_extension("old");
    if backup_dir.exists() {
        let _ = fs::remove_dir_all(&backup_dir);
    }
    if target_dir.exists() {
        fs::rename(target_dir, &backup_dir).map_err(|e| {
            format!(
                "Failed to move existing directory '{}': {e}",
                target_dir.display()
            )
        })?;
    }
    if let Err(e) = copy_dir_recursive(staging_dir, target_dir) {
        let _ = fs::remove_dir_all(target_dir);
        if backup_dir.exists() {
            let _ = fs::rename(&backup_dir, target_dir);
        }
        return Err(e);
    }
    if backup_dir.exists() {
        let _ = fs::remove_dir_all(&backup_dir);
    }
    Ok(())
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst)
        .map_err(|e| format!("Failed to create '{}': {e}", dst.display()))?;
    for entry in fs::read_dir(src)
        .map_err(|e| format!("Failed to read '{}': {e}", src.display()))?
    {
        let entry = entry.map_err(|e| format!("Directory entry error: {e}"))?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        if src_path.is_dir() {
            copy_dir_recursive(&src_path, &dst_path)?;
        } else {
            fs::copy(&src_path, &dst_path).map_err(|e| {
                format!(
                    "Failed to copy '{}' to '{}': {e}",
                    src_path.display(),
                    dst_path.display()
                )
            })?;
            #[cfg(unix)]
            if let Ok(meta) = fs::metadata(&src_path) {
                let _ = fs::set_permissions(&dst_path, meta.permissions());
            }
        }
    }
    Ok(())
}

fn find_file_recursive(dir: &Path, target_name: &str) -> Option<PathBuf> {
    let entries = fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            if let Some(found) = find_file_recursive(&p, target_name) {
                return Some(found);
            }
        } else if p
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n == target_name)
        {
            return Some(p);
        }
    }
    None
}

/// Extracts matching binaries by basename (flattening nested `bin/` directories) from a zip file.
fn extract_named_binaries_from_zip(
    zip_path: &Path,
    dest_dir: &Path,
    wanted_names: &[&str],
) -> Result<(), String> {
    fs::create_dir_all(dest_dir)
        .map_err(|e| format!("Failed to create '{}': {e}", dest_dir.display()))?;
    let file = File::open(zip_path)
        .map_err(|e| format!("Failed to open archive '{}': {e}", zip_path.display()))?;
    let mut archive = ZipArchive::new(file)
        .map_err(|e| format!("Invalid zip archive '{}': {e}", zip_path.display()))?;

    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| format!("Zip entry read error: {e}"))?;
        if entry.is_dir() {
            continue;
        }
        let Some(safe_path) = entry.enclosed_name() else {
            continue;
        };
        let Some(name) = safe_path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !wanted_names.contains(&name) {
            continue;
        }
        let out_path = dest_dir.join(name);
        let mut out_file = File::create(&out_path)
            .map_err(|e| format!("Failed to write '{}': {e}", out_path.display()))?;
        std::io::copy(&mut entry, &mut out_file)
            .map_err(|e| format!("Failed to extract '{}': {e}", out_path.display()))?;
        set_executable_if_unix(&out_path);
    }
    Ok(())
}

/// Strips a single top-level directory component from a relative archive path when present.
fn strip_first_component(path: &Path) -> PathBuf {
    let mut comps = path.components();
    let first = comps.next();
    if matches!(first, Some(Component::Normal(_))) {
        let rest: PathBuf = comps.collect();
        if !rest.as_os_str().is_empty() {
            return rest;
        }
    }
    path.to_path_buf()
}

/// Filters RIFE archive entries to keep only the executable, runtime libs, license/readme,
/// and the best `rife-v4.6` / `rife-v4` models (skipping older models to keep install lean).
fn should_extract_rife_entry(raw_rel_path: &Path) -> Option<PathBuf> {
    if raw_rel_path.is_absolute()
        || raw_rel_path
            .components()
            .any(|c| matches!(c, Component::ParentDir | Component::RootDir | Component::Prefix(_)))
    {
        return None;
    }
    let rel = strip_first_component(raw_rel_path);
    let components: Vec<String> = rel
        .components()
        .filter_map(|c| c.as_os_str().to_str().map(str::to_string))
        .collect();
    if components.is_empty() {
        return None;
    }

    if components.len() == 1 {
        let lower = components[0].to_ascii_lowercase();
        let keep = lower == "rife-ncnn-vulkan"
            || lower == "rife-ncnn-vulkan.exe"
            || lower.ends_with(".dylib")
            || lower.ends_with(".dll")
            || lower.contains(".so")
            || lower.starts_with("license")
            || lower.starts_with("readme");
        return keep.then_some(rel);
    }

    let top = components[0].to_ascii_lowercase();
    if top == "rife-v4.6" || top == "rife-v4" {
        return Some(rel);
    }
    None
}

fn extract_rife_zip(
    zip_path: &Path,
    dest_dir: &Path,
    cancel_flag: &AtomicBool,
) -> Result<(), String> {
    fs::create_dir_all(dest_dir)
        .map_err(|e| format!("Failed to create '{}': {e}", dest_dir.display()))?;
    let file = File::open(zip_path)
        .map_err(|e| format!("Failed to open archive '{}': {e}", zip_path.display()))?;
    let mut archive = ZipArchive::new(file)
        .map_err(|e| format!("Invalid zip archive '{}': {e}", zip_path.display()))?;

    for i in 0..archive.len() {
        if cancel_flag.load(Ordering::SeqCst) {
            return Err("__CANCELLED__".into());
        }
        let mut entry = archive
            .by_index(i)
            .map_err(|e| format!("Zip entry read error: {e}"))?;
        if entry.is_dir() {
            continue;
        }
        let Some(safe_path) = entry.enclosed_name() else {
            continue;
        };
        let Some(target_rel) = should_extract_rife_entry(&safe_path) else {
            continue;
        };
        let out_path = dest_dir.join(&target_rel);
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create '{}': {e}", parent.display()))?;
        }
        let mut out_file = File::create(&out_path)
            .map_err(|e| format!("Failed to write '{}': {e}", out_path.display()))?;
        std::io::copy(&mut entry, &mut out_file)
            .map_err(|e| format!("Failed to extract '{}': {e}", out_path.display()))?;

        let lower_name = out_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if lower_name == "rife-ncnn-vulkan"
            || lower_name.ends_with(".dylib")
            || lower_name.contains(".so")
        {
            set_executable_if_unix(&out_path);
        }
    }
    Ok(())
}

fn install_ffmpeg(
    paths: &AppPaths,
    cancel_flag: &AtomicBool,
    tx: &Sender<ToolDownloadEvent>,
) -> Result<PathBuf, String> {
    let tmp = TempDir::new().map_err(|e| format!("Failed to create temp directory: {e}"))?;
    let staging = tmp.path().join("staging");
    fs::create_dir_all(&staging).map_err(|e| e.to_string())?;

    let ffmpeg_name = binary_executable_name("ffmpeg");
    let ffprobe_name = binary_executable_name("ffprobe");

    // Resolve latest version metadata (non-fatal fallback to redirect/latest URL if rate-limited)
    let resolved = resolve_latest_ffmpeg().ok();
    let (manifest_version_id, manifest_display_version) = match &resolved {
        Some(r) => (r.version_id.clone(), r.display_version.clone()),
        None => ("latest".to_string(), "latest".to_string()),
    };

    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        let z1 = tmp.path().join("ffmpeg.zip");
        let z2 = tmp.path().join("ffprobe.zip");
        let f_url = resolved
            .as_ref()
            .map(|r| r.primary_url.as_str())
            .unwrap_or("https://ffmpeg.martin-riedl.de/redirect/latest/macos/arm64/snapshot/ffmpeg.zip");
        let p_url = resolved
            .as_ref()
            .and_then(|r| r.secondary_url.as_deref())
            .unwrap_or("https://ffmpeg.martin-riedl.de/redirect/latest/macos/arm64/snapshot/ffprobe.zip");
        download_file_with_progress(
            f_url,
            &z1,
            "Downloading FFmpeg (macOS arm64)…",
            cancel_flag,
            tx,
        )?;
        download_file_with_progress(
            p_url,
            &z2,
            "Downloading ffprobe (macOS arm64)…",
            cancel_flag,
            tx,
        )?;
        let _ = tx.send(ToolDownloadEvent::Progress {
            stage: "Extracting FFmpeg & ffprobe…".into(),
            downloaded_bytes: 0,
            total_bytes: None,
        });
        extract_named_binaries_from_zip(&z1, &staging, &["ffmpeg"])?;
        extract_named_binaries_from_zip(&z2, &staging, &["ffprobe"])?;
    } else if cfg!(all(target_os = "macos", target_arch = "x86_64")) {
        let z1 = tmp.path().join("ffmpeg.zip");
        let z2 = tmp.path().join("ffprobe.zip");
        let f_url = resolved
            .as_ref()
            .map(|r| r.primary_url.as_str())
            .unwrap_or("https://ffmpeg.martin-riedl.de/redirect/latest/macos/amd64/snapshot/ffmpeg.zip");
        let p_url = resolved
            .as_ref()
            .and_then(|r| r.secondary_url.as_deref())
            .unwrap_or("https://ffmpeg.martin-riedl.de/redirect/latest/macos/amd64/snapshot/ffprobe.zip");
        download_file_with_progress(
            f_url,
            &z1,
            "Downloading FFmpeg (macOS x86_64)…",
            cancel_flag,
            tx,
        )?;
        download_file_with_progress(
            p_url,
            &z2,
            "Downloading ffprobe (macOS x86_64)…",
            cancel_flag,
            tx,
        )?;
        let _ = tx.send(ToolDownloadEvent::Progress {
            stage: "Extracting FFmpeg & ffprobe…".into(),
            downloaded_bytes: 0,
            total_bytes: None,
        });
        extract_named_binaries_from_zip(&z1, &staging, &["ffmpeg"])?;
        extract_named_binaries_from_zip(&z2, &staging, &["ffprobe"])?;
    } else if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
        let archive = tmp.path().join("ffmpeg-win64.zip");
        let url = resolved
            .as_ref()
            .map(|r| r.primary_url.as_str())
            .unwrap_or("https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip");
        download_file_with_progress(
            url,
            &archive,
            "Downloading FFmpeg (Windows x64)…",
            cancel_flag,
            tx,
        )?;
        let _ = tx.send(ToolDownloadEvent::Progress {
            stage: "Extracting FFmpeg & ffprobe…".into(),
            downloaded_bytes: 0,
            total_bytes: None,
        });
        extract_named_binaries_from_zip(&archive, &staging, &["ffmpeg.exe", "ffprobe.exe"])?;
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64"))
        || cfg!(all(target_os = "linux", target_arch = "aarch64"))
    {
        let (fallback_url, label) = if cfg!(target_arch = "aarch64") {
            (
                "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linuxarm64-gpl.tar.xz",
                "Downloading FFmpeg (Linux arm64)…",
            )
        } else {
            (
                "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz",
                "Downloading FFmpeg (Linux x64)…",
            )
        };
        let url = resolved
            .as_ref()
            .map(|r| r.primary_url.as_str())
            .unwrap_or(fallback_url);
        let archive = tmp.path().join("ffmpeg.tar.xz");
        download_file_with_progress(url, &archive, label, cancel_flag, tx)?;
        let _ = tx.send(ToolDownloadEvent::Progress {
            stage: "Extracting FFmpeg & ffprobe…".into(),
            downloaded_bytes: 0,
            total_bytes: None,
        });
        let extract_dir = tmp.path().join("extracted");
        fs::create_dir_all(&extract_dir).map_err(|e| e.to_string())?;
        let mut tar_cmd = Command::new("tar");
        configure_background_command(&mut tar_cmd);
        tar_cmd.arg("-xJf").arg(&archive).arg("-C").arg(&extract_dir);
        let out = tar_cmd
            .output()
            .map_err(|e| format!("Failed to invoke tar to extract FFmpeg archive: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "Failed to extract FFmpeg archive: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        let found_ffmpeg = find_file_recursive(&extract_dir, "ffmpeg")
            .ok_or_else(|| "Extracted archive did not contain 'ffmpeg'".to_string())?;
        let found_ffprobe = find_file_recursive(&extract_dir, "ffprobe")
            .ok_or_else(|| "Extracted archive did not contain 'ffprobe'".to_string())?;
        fs::copy(&found_ffmpeg, staging.join("ffmpeg")).map_err(|e| e.to_string())?;
        fs::copy(&found_ffprobe, staging.join("ffprobe")).map_err(|e| e.to_string())?;
        set_executable_if_unix(&staging.join("ffmpeg"));
        set_executable_if_unix(&staging.join("ffprobe"));
    } else {
        return Err(
            "Automatic FFmpeg download is not available for this OS/architecture. Please install FFmpeg manually or set CUTDUB_FFMPEG / CUTDUB_FFPROBE."
                .into(),
        );
    }

    clear_macos_quarantine(&staging);

    let ffmpeg_bin = staging.join(&ffmpeg_name);
    let ffprobe_bin = staging.join(&ffprobe_name);
    if !ffmpeg_bin.is_file() || !ffprobe_bin.is_file() {
        return Err("Downloaded FFmpeg archive was missing ffmpeg or ffprobe".into());
    }

    let _ = tx.send(ToolDownloadEvent::Progress {
        stage: "Verifying FFmpeg installation…".into(),
        downloaded_bytes: 0,
        total_bytes: None,
    });
    let fver = query_version(&ffmpeg_bin)
        .map_err(|e| format!("Downloaded ffmpeg failed verification: {e}"))?;
    let pver = query_version(&ffprobe_bin)
        .map_err(|e| format!("Downloaded ffprobe failed verification: {e}"))?;
    info!(ffmpeg = %fver, ffprobe = %pver, "Verified downloaded FFmpeg toolchain");

    write_installed_manifest(
        &staging,
        &InstalledToolManifest {
            tool: ManagedTool::Ffmpeg,
            version_id: manifest_version_id,
            display_version: manifest_display_version,
            installed_at_unix: now_unix_secs(),
        },
    )?;

    let target_dir = paths.managed_ffmpeg_dir();
    replace_dir_contents(&staging, &target_dir)?;
    Ok(target_dir)
}

fn install_rife(
    paths: &AppPaths,
    cancel_flag: &AtomicBool,
    tx: &Sender<ToolDownloadEvent>,
) -> Result<PathBuf, String> {
    let (fallback_url, label) = if cfg!(target_os = "macos") {
        (
            "https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-macos.zip",
            "Downloading RIFE AI (macOS)…",
        )
    } else if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
        (
            "https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-windows.zip",
            "Downloading RIFE AI (Windows x64)…",
        )
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        (
            "https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-ubuntu.zip",
            "Downloading RIFE AI (Linux x64)…",
        )
    } else {
        return Err(
            "Automatic RIFE AI download is not available for this OS/architecture. Please install rife-ncnn-vulkan manually or set CUTDUB_RIFE."
                .into(),
        );
    };

    let resolved = resolve_latest_rife().ok();
    let url = resolved
        .as_ref()
        .map(|r| r.primary_url.as_str())
        .unwrap_or(fallback_url);
    let (manifest_version_id, manifest_display_version) = match &resolved {
        Some(r) => (r.version_id.clone(), r.display_version.clone()),
        None => ("20221029".to_string(), "20221029".to_string()),
    };

    let tmp = TempDir::new().map_err(|e| format!("Failed to create temp directory: {e}"))?;
    let archive = tmp.path().join("rife.zip");
    download_file_with_progress(url, &archive, label, cancel_flag, tx)?;

    let _ = tx.send(ToolDownloadEvent::Progress {
        stage: "Extracting RIFE AI engine & rife-v4.6 model…".into(),
        downloaded_bytes: 0,
        total_bytes: None,
    });
    let staging = tmp.path().join("staging");
    extract_rife_zip(&archive, &staging, cancel_flag)?;
    clear_macos_quarantine(&staging);

    let rife_name = binary_executable_name("rife-ncnn-vulkan");
    let rife_bin = staging.join(&rife_name);
    if !rife_bin.is_file() {
        return Err(format!(
            "Downloaded archive did not contain '{rife_name}'"
        ));
    }

    let _ = tx.send(ToolDownloadEvent::Progress {
        stage: "Verifying RIFE AI binary…".into(),
        downloaded_bytes: 0,
        total_bytes: None,
    });
    if probe_rife_binary(&rife_bin).is_none() {
        warn!(path = %rife_bin.display(), "Downloaded rife-ncnn-vulkan failed -h probe");
        return Err(
            "Downloaded rife-ncnn-vulkan failed to execute (on Linux/macOS, ensure Vulkan/MoltenVK runtime is available)."
                .into(),
        );
    }

    write_installed_manifest(
        &staging,
        &InstalledToolManifest {
            tool: ManagedTool::Rife,
            version_id: manifest_version_id,
            display_version: manifest_display_version,
            installed_at_unix: now_unix_secs(),
        },
    )?;

    let target_dir = paths.managed_rife_dir();
    replace_dir_contents(&staging, &target_dir)?;
    info!(dir = %target_dir.display(), "Installed managed RIFE AI engine");
    Ok(target_dir)
}

/// Filters Real-ESRGAN archive entries (both flat and wrapped zip layouts), keeping only the
/// executable, runtime libraries, license/readme, and `models/` weights.
fn should_extract_realesrgan_entry(raw_rel_path: &Path) -> Option<PathBuf> {
    if raw_rel_path.is_absolute()
        || raw_rel_path
            .components()
            .any(|c| matches!(c, Component::ParentDir | Component::RootDir | Component::Prefix(_)))
    {
        return None;
    }
    let raw_components: Vec<String> = raw_rel_path
        .components()
        .filter_map(|c| c.as_os_str().to_str().map(str::to_string))
        .collect();
    if raw_components.is_empty() {
        return None;
    }

    let rel = if raw_components.len() >= 2
        && raw_components[0].to_ascii_lowercase().starts_with("realesrgan")
    {
        strip_first_component(raw_rel_path)
    } else {
        raw_rel_path.to_path_buf()
    };

    let components: Vec<String> = rel
        .components()
        .filter_map(|c| c.as_os_str().to_str().map(str::to_string))
        .collect();
    if components.is_empty() {
        return None;
    }

    if components.len() == 1 {
        let lower = components[0].to_ascii_lowercase();
        let keep = lower == "realesrgan-ncnn-vulkan"
            || lower == "realesrgan-ncnn-vulkan.exe"
            || lower.ends_with(".dylib")
            || lower.ends_with(".dll")
            || lower.contains(".so")
            || lower.starts_with("license")
            || lower.starts_with("readme");
        return keep.then_some(rel);
    }

    if components[0].eq_ignore_ascii_case("models") {
        let file_lower = components
            .last()
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        if file_lower.ends_with(".bin") || file_lower.ends_with(".param") {
            return Some(rel);
        }
    }
    None
}

fn extract_realesrgan_zip(
    zip_path: &Path,
    dest_dir: &Path,
    cancel_flag: &AtomicBool,
) -> Result<(), String> {
    fs::create_dir_all(dest_dir)
        .map_err(|e| format!("Failed to create '{}': {e}", dest_dir.display()))?;
    let file = File::open(zip_path)
        .map_err(|e| format!("Failed to open archive '{}': {e}", zip_path.display()))?;
    let mut archive = ZipArchive::new(file)
        .map_err(|e| format!("Invalid zip archive '{}': {e}", zip_path.display()))?;

    for i in 0..archive.len() {
        if cancel_flag.load(Ordering::SeqCst) {
            return Err("__CANCELLED__".into());
        }
        let mut entry = archive
            .by_index(i)
            .map_err(|e| format!("Zip entry read error: {e}"))?;
        if entry.is_dir() {
            continue;
        }
        let Some(safe_path) = entry.enclosed_name() else {
            continue;
        };
        let Some(target_rel) = should_extract_realesrgan_entry(&safe_path) else {
            continue;
        };
        let out_path = dest_dir.join(&target_rel);
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create '{}': {e}", parent.display()))?;
        }
        let mut out_file = File::create(&out_path)
            .map_err(|e| format!("Failed to write '{}': {e}", out_path.display()))?;
        std::io::copy(&mut entry, &mut out_file)
            .map_err(|e| format!("Failed to extract '{}': {e}", out_path.display()))?;

        let lower_name = out_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if lower_name == "realesrgan-ncnn-vulkan"
            || lower_name.ends_with(".dylib")
            || lower_name.contains(".so")
        {
            set_executable_if_unix(&out_path);
        }
    }
    Ok(())
}

fn install_realesrgan(
    paths: &AppPaths,
    cancel_flag: &AtomicBool,
    tx: &Sender<ToolDownloadEvent>,
) -> Result<PathBuf, String> {
    let (fallback_url, label) = if cfg!(target_os = "macos") {
        (
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-macos.zip",
            "Downloading Real-ESRGAN AI (macOS)…",
        )
    } else if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
        (
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-windows.zip",
            "Downloading Real-ESRGAN AI (Windows x64)…",
        )
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        (
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-ubuntu.zip",
            "Downloading Real-ESRGAN AI (Linux x64)…",
        )
    } else {
        return Err(
            "Automatic Real-ESRGAN download is not available for this OS/architecture. Please install realesrgan-ncnn-vulkan manually or set CUTDUB_REALESRGAN."
                .into(),
        );
    };

    let resolved = resolve_latest_realesrgan().ok();
    let url = resolved
        .as_ref()
        .map(|r| r.primary_url.as_str())
        .unwrap_or(fallback_url);
    let (manifest_version_id, manifest_display_version) = match &resolved {
        Some(r) => (r.version_id.clone(), r.display_version.clone()),
        None => ("v0.2.5.0".to_string(), "v0.2.5.0".to_string()),
    };

    let tmp = TempDir::new().map_err(|e| format!("Failed to create temp directory: {e}"))?;
    let archive = tmp.path().join("realesrgan.zip");
    download_file_with_progress(url, &archive, label, cancel_flag, tx)?;

    let _ = tx.send(ToolDownloadEvent::Progress {
        stage: "Extracting Real-ESRGAN AI engine & models…".into(),
        downloaded_bytes: 0,
        total_bytes: None,
    });
    let staging = tmp.path().join("staging");
    extract_realesrgan_zip(&archive, &staging, cancel_flag)?;
    clear_macos_quarantine(&staging);

    let bin_name = binary_executable_name("realesrgan-ncnn-vulkan");
    let bin_path = staging.join(&bin_name);
    if !bin_path.is_file() {
        return Err(format!("Downloaded archive did not contain '{bin_name}'"));
    }

    let _ = tx.send(ToolDownloadEvent::Progress {
        stage: "Verifying Real-ESRGAN AI binary…".into(),
        downloaded_bytes: 0,
        total_bytes: None,
    });
    if probe_realesrgan_binary(&bin_path).is_none() {
        warn!(path = %bin_path.display(), "Downloaded realesrgan-ncnn-vulkan failed -h probe");
        return Err(
            "Downloaded realesrgan-ncnn-vulkan failed to execute (on Linux/macOS, ensure Vulkan/MoltenVK runtime is available)."
                .into(),
        );
    }

    write_installed_manifest(
        &staging,
        &InstalledToolManifest {
            tool: ManagedTool::RealEsrgan,
            version_id: manifest_version_id,
            display_version: manifest_display_version,
            installed_at_unix: now_unix_secs(),
        },
    )?;

    let target_dir = paths.managed_realesrgan_dir();
    replace_dir_contents(&staging, &target_dir)?;
    info!(dir = %target_dir.display(), "Installed managed Real-ESRGAN AI engine");
    Ok(target_dir)
}

/// Filters Waifu2x archive entries to keep only the executable, runtime libs, license/readme,
/// native 1x CUNet denoise weights (`models-cunet/noise*_model.*`), and live-action photo
/// denoise weights (`models-upconv_7_photo/noise*_scale2.0x_model.*`).
fn should_extract_waifu2x_entry(raw_rel_path: &Path) -> Option<PathBuf> {
    if raw_rel_path.is_absolute()
        || raw_rel_path
            .components()
            .any(|c| matches!(c, Component::ParentDir | Component::RootDir | Component::Prefix(_)))
    {
        return None;
    }
    let raw_components: Vec<String> = raw_rel_path
        .components()
        .filter_map(|c| c.as_os_str().to_str().map(str::to_string))
        .collect();
    if raw_components.is_empty() {
        return None;
    }
    let rel = if raw_components.len() >= 2
        && raw_components[0].to_ascii_lowercase().starts_with("waifu2x")
    {
        strip_first_component(raw_rel_path)
    } else {
        raw_rel_path.to_path_buf()
    };

    let components: Vec<String> = rel
        .components()
        .filter_map(|c| c.as_os_str().to_str().map(str::to_string))
        .collect();
    if components.is_empty() {
        return None;
    }

    if components.len() == 1 {
        let lower = components[0].to_ascii_lowercase();
        let keep = lower == "waifu2x-ncnn-vulkan"
            || lower == "waifu2x-ncnn-vulkan.exe"
            || lower.ends_with(".dylib")
            || lower.ends_with(".dll")
            || lower.contains(".so")
            || lower.starts_with("license")
            || lower.starts_with("readme");
        return keep.then_some(rel);
    }

    if components.len() == 2 {
        let dir_lower = components[0].to_ascii_lowercase();
        let file_lower = components[1].to_ascii_lowercase();
        let is_weight = file_lower.ends_with(".bin") || file_lower.ends_with(".param");
        if dir_lower == "models-cunet"
            && is_weight
            && file_lower.starts_with("noise")
            && !file_lower.contains("scale2.0x")
        {
            return Some(rel);
        }
        if dir_lower == "models-upconv_7_photo"
            && is_weight
            && file_lower.starts_with("noise")
        {
            return Some(rel);
        }
    }
    None
}

fn extract_waifu2x_zip(
    zip_path: &Path,
    dest_dir: &Path,
    cancel_flag: &AtomicBool,
) -> Result<(), String> {
    fs::create_dir_all(dest_dir)
        .map_err(|e| format!("Failed to create '{}': {e}", dest_dir.display()))?;
    let file = File::open(zip_path)
        .map_err(|e| format!("Failed to open archive '{}': {e}", zip_path.display()))?;
    let mut archive = ZipArchive::new(file)
        .map_err(|e| format!("Invalid zip archive '{}': {e}", zip_path.display()))?;

    for i in 0..archive.len() {
        if cancel_flag.load(Ordering::SeqCst) {
            return Err("__CANCELLED__".into());
        }
        let mut entry = archive
            .by_index(i)
            .map_err(|e| format!("Zip entry read error: {e}"))?;
        if entry.is_dir() {
            continue;
        }
        let Some(safe_path) = entry.enclosed_name() else {
            continue;
        };
        let Some(target_rel) = should_extract_waifu2x_entry(&safe_path) else {
            continue;
        };
        let out_path = dest_dir.join(&target_rel);
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create '{}': {e}", parent.display()))?;
        }
        let mut out_file = File::create(&out_path)
            .map_err(|e| format!("Failed to write '{}': {e}", out_path.display()))?;
        std::io::copy(&mut entry, &mut out_file)
            .map_err(|e| format!("Failed to extract '{}': {e}", out_path.display()))?;

        let lower_name = out_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if lower_name == "waifu2x-ncnn-vulkan"
            || lower_name.ends_with(".dylib")
            || lower_name.contains(".so")
        {
            set_executable_if_unix(&out_path);
        }
    }
    Ok(())
}

fn install_waifu2x(
    paths: &AppPaths,
    cancel_flag: &AtomicBool,
    tx: &Sender<ToolDownloadEvent>,
) -> Result<PathBuf, String> {
    let (fallback_url, label) = if cfg!(target_os = "macos") {
        (
            "https://github.com/nihui/waifu2x-ncnn-vulkan/releases/download/20250915/waifu2x-ncnn-vulkan-20250915-macos.zip",
            "Downloading Waifu2x AI Denoise (macOS)…",
        )
    } else if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
        (
            "https://github.com/nihui/waifu2x-ncnn-vulkan/releases/download/20250915/waifu2x-ncnn-vulkan-20250915-windows.zip",
            "Downloading Waifu2x AI Denoise (Windows x64)…",
        )
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        (
            "https://github.com/nihui/waifu2x-ncnn-vulkan/releases/download/20250915/waifu2x-ncnn-vulkan-20250915-linux.zip",
            "Downloading Waifu2x AI Denoise (Linux x64)…",
        )
    } else {
        return Err(
            "Automatic Waifu2x download is not available for this OS/architecture. Please install waifu2x-ncnn-vulkan manually or set CUTDUB_WAIFU2X."
                .into(),
        );
    };

    let resolved = resolve_latest_waifu2x().ok();
    let url = resolved
        .as_ref()
        .map(|r| r.primary_url.as_str())
        .unwrap_or(fallback_url);
    let (manifest_version_id, manifest_display_version) = match &resolved {
        Some(r) => (r.version_id.clone(), r.display_version.clone()),
        None => ("20250915".to_string(), "20250915".to_string()),
    };

    let tmp = TempDir::new().map_err(|e| format!("Failed to create temp directory: {e}"))?;
    let archive = tmp.path().join("waifu2x.zip");
    download_file_with_progress(url, &archive, label, cancel_flag, tx)?;

    let _ = tx.send(ToolDownloadEvent::Progress {
        stage: "Extracting Waifu2x AI Denoise engine & models…".into(),
        downloaded_bytes: 0,
        total_bytes: None,
    });
    let staging = tmp.path().join("staging");
    extract_waifu2x_zip(&archive, &staging, cancel_flag)?;
    clear_macos_quarantine(&staging);

    let bin_name = binary_executable_name("waifu2x-ncnn-vulkan");
    let bin_path = staging.join(&bin_name);
    if !bin_path.is_file() {
        return Err(format!("Downloaded archive did not contain '{bin_name}'"));
    }

    let _ = tx.send(ToolDownloadEvent::Progress {
        stage: "Verifying Waifu2x AI binary…".into(),
        downloaded_bytes: 0,
        total_bytes: None,
    });
    if probe_waifu2x_binary(&bin_path).is_none() {
        warn!(path = %bin_path.display(), "Downloaded waifu2x-ncnn-vulkan failed -h probe");
        return Err(
            "Downloaded waifu2x-ncnn-vulkan failed to execute (on Linux/macOS, ensure Vulkan/MoltenVK runtime is available)."
                .into(),
        );
    }

    write_installed_manifest(
        &staging,
        &InstalledToolManifest {
            tool: ManagedTool::Waifu2x,
            version_id: manifest_version_id,
            display_version: manifest_display_version,
            installed_at_unix: now_unix_secs(),
        },
    )?;

    let target_dir = paths.managed_waifu2x_dir();
    replace_dir_contents(&staging, &target_dir)?;
    info!(dir = %target_dir.display(), "Installed managed Waifu2x AI Denoise engine");
    Ok(target_dir)
}

fn install_onnx_model(
    tool: ManagedTool,
    paths: &AppPaths,
    cancel_flag: &AtomicBool,
    tx: &Sender<ToolDownloadEvent>,
) -> Result<PathBuf, String> {
    let (filename, url, fallback_version) = tool
        .onnx_model_source()
        .ok_or_else(|| format!("{} is not an ONNX model", tool.display_name()))?;
    let resolved = resolve_latest_onnx_model(tool).ok();
    let (manifest_version_id, manifest_display_version) = match &resolved {
        Some(r) => (r.version_id.clone(), r.display_version.clone()),
        None => (fallback_version.to_string(), fallback_version.to_string()),
    };

    let tmp = TempDir::new().map_err(|e| format!("Failed to create temp directory: {e}"))?;
    let tmp_file = tmp.path().join(filename);
    let stage = format!("Downloading {}...", tool.display_name());
    download_file_with_progress(url, &tmp_file, &stage, cancel_flag, tx)?;

    let meta = fs::metadata(&tmp_file)
        .map_err(|e| format!("Failed to inspect downloaded model file: {e}"))?;
    if !meta.is_file() || meta.len() <= 1024 {
        return Err(format!(
            "Downloaded model '{}' is unexpectedly small ({} bytes)",
            filename,
            meta.len()
        ));
    }

    let target_dir = paths.managed_onnx_models_dir();
    fs::create_dir_all(&target_dir)
        .map_err(|e| format!("Failed to create '{}': {e}", target_dir.display()))?;
    let dest_path = target_dir.join(filename);
    let part_path = target_dir.join(format!("{filename}.part"));
    fs::copy(&tmp_file, &part_path)
        .map_err(|e| format!("Failed to stage model '{}': {e}", dest_path.display()))?;
    if dest_path.exists() {
        let _ = fs::remove_file(&dest_path);
    }
    fs::rename(&part_path, &dest_path)
        .map_err(|e| format!("Failed to finalize model '{}': {e}", dest_path.display()))?;

    write_installed_manifest(
        &target_dir,
        &InstalledToolManifest {
            tool,
            version_id: manifest_version_id,
            display_version: manifest_display_version,
            installed_at_unix: now_unix_secs(),
        },
    )?;

    info!(model = %dest_path.display(), bytes = meta.len(), "Installed managed ONNX model");
    Ok(dest_path)
}

fn codec_platform_slug() -> Result<&'static str, String> {
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        Ok("macos-arm64")
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        Ok("linux-x86_64")
    } else if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
        Ok("windows-x86_64")
    } else {
        Err("Prebuilt CutDub codec plugin binaries are not available for this OS/architecture.".into())
    }
}

fn parse_codecs_manifest_version(json_text: &str, tool_key: &str) -> Option<String> {
    let val: serde_json::Value = serde_json::from_str(json_text).ok()?;
    val.get(tool_key)?
        .get("version")?
        .as_str()
        .map(str::to_string)
}

fn resolve_latest_codec_plugin(
    tool_key: &str,
    asset_prefix: &str,
    fallback_version: &str,
) -> Result<RemoteRelease, String> {
    let slug = codec_platform_slug()?;
    let manifest_url = format!("{CODECS_RELEASE_BASE}/codecs-manifest.json");
    let version = query_agent()
        .get(&manifest_url)
        .header("User-Agent", "CutDub")
        .call()
        .ok()
        .and_then(|r| r.into_body().read_to_string().ok())
        .and_then(|body| parse_codecs_manifest_version(&body, tool_key))
        .unwrap_or_else(|| fallback_version.to_string());
    let primary_url = format!("{CODECS_RELEASE_BASE}/{asset_prefix}-{slug}.zip");
    Ok(RemoteRelease {
        version_id: version.clone(),
        display_version: version,
        primary_url,
        secondary_url: None,
        expected_size_bytes: None,
    })
}

fn install_codec_plugin(
    tool: ManagedTool,
    paths: &AppPaths,
    cancel_flag: &AtomicBool,
    tx: &Sender<ToolDownloadEvent>,
) -> Result<PathBuf, String> {
    let (tool_key, asset_prefix, base_bin_name, fallback_ver) = match tool {
        ManagedTool::Vvenc => ("vvenc", "vvencapp", "vvencapp", "v1.14.0"),
        ManagedTool::SvtAv2 => ("svtav2", "svtav2", "svtav2", "v0.1+avmdec-v1.0.0"),
        _ => return Err(format!("{} is not a codec plugin", tool.display_name())),
    };
    let rel = resolve_latest_codec_plugin(tool_key, asset_prefix, fallback_ver)?;
    let bin_filename = binary_executable_name(base_bin_name);
    let avmdec_filename = binary_executable_name("avmdec");

    let tmp = TempDir::new().map_err(|e| format!("Failed to create temp directory: {e}"))?;
    let archive = tmp.path().join(format!("{asset_prefix}.zip"));
    let stage = format!("Downloading {} ({})...", tool.display_name(), rel.display_version);
    download_file_with_progress(&rel.primary_url, &archive, &stage, cancel_flag, tx)?;

    let _ = tx.send(ToolDownloadEvent::Progress {
        stage: format!("Extracting {}...", tool.display_name()),
        downloaded_bytes: 0,
        total_bytes: None,
    });
    let staging = tmp.path().join("staging");
    if tool == ManagedTool::SvtAv2 {
        extract_named_binaries_from_zip(&archive, &staging, &[&bin_filename, &avmdec_filename])?;
    } else {
        extract_named_binaries_from_zip(&archive, &staging, &[&bin_filename])?;
    }
    clear_macos_quarantine(&staging);

    let bin_path = staging.join(&bin_filename);
    if !bin_path.is_file() {
        return Err(format!("Downloaded archive did not contain '{bin_filename}'"));
    }
    if tool == ManagedTool::SvtAv2 {
        let avmdec_path = staging.join(&avmdec_filename);
        if avmdec_path.is_file() && crate::probe_avmdec_binary(&avmdec_path).is_none() {
            warn!(path = %avmdec_path.display(), "Downloaded avmdec failed --help probe");
            let _ = fs::remove_file(&avmdec_path);
        }
    }

    let _ = tx.send(ToolDownloadEvent::Progress {
        stage: format!("Verifying {}...", tool.display_name()),
        downloaded_bytes: 0,
        total_bytes: None,
    });
    let verified = match tool {
        ManagedTool::Vvenc => query_version_flag(&bin_path, "--version").ok(),
        ManagedTool::SvtAv2 => probe_svtav2_binary(&bin_path),
        _ => None,
    };
    if verified.is_none() {
        return Err(format!(
            "Downloaded {} failed verification on this system.",
            tool.display_name()
        ));
    }

    write_installed_manifest(
        &staging,
        &InstalledToolManifest {
            tool,
            version_id: rel.version_id,
            display_version: rel.display_version,
            installed_at_unix: now_unix_secs(),
        },
    )?;

    let target_dir = tool.install_dir(paths);
    replace_dir_contents(&staging, &target_dir)?;
    info!(dir = %target_dir.display(), tool = ?tool, "Installed managed codec plugin");
    Ok(target_dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use zip::write::SimpleFileOptions;
    use zip::ZipWriter;

    #[test]
    fn rife_zip_filter_keeps_runtime_and_v4_models_only() {
        assert_eq!(
            should_extract_rife_entry(Path::new("rife-ncnn-vulkan-20221029-macos/rife-ncnn-vulkan")),
            Some(PathBuf::from("rife-ncnn-vulkan"))
        );
        assert_eq!(
            should_extract_rife_entry(Path::new("rife-ncnn-vulkan-20221029-windows/vcomp140.dll")),
            Some(PathBuf::from("vcomp140.dll"))
        );
        assert_eq!(
            should_extract_rife_entry(Path::new("rife-ncnn-vulkan-20221029-macos/LICENSE")),
            Some(PathBuf::from("LICENSE"))
        );
        assert_eq!(
            should_extract_rife_entry(Path::new(
                "rife-ncnn-vulkan-20221029-macos/rife-v4.6/flownet.bin"
            )),
            Some(PathBuf::from("rife-v4.6/flownet.bin"))
        );
        assert_eq!(
            should_extract_rife_entry(Path::new(
                "rife-ncnn-vulkan-20221029-macos/rife-v4/flownet.param"
            )),
            Some(PathBuf::from("rife-v4/flownet.param"))
        );

        // Older models and path traversal must be rejected
        assert_eq!(
            should_extract_rife_entry(Path::new(
                "rife-ncnn-vulkan-20221029-macos/rife-HD/flownet.bin"
            )),
            None
        );
        assert_eq!(
            should_extract_rife_entry(Path::new(
                "rife-ncnn-vulkan-20221029-macos/rife-v2.3/flownet.bin"
            )),
            None
        );
        assert_eq!(
            should_extract_rife_entry(Path::new("../evil")),
            None
        );
    }

    #[test]
    fn extract_named_binaries_flattens_nested_bin_dir() {
        let tmp = TempDir::new().unwrap();
        let zip_path = tmp.path().join("fake_ffmpeg.zip");
        {
            let file = File::create(&zip_path).unwrap();
            let mut zw = ZipWriter::new(file);
            let opts = SimpleFileOptions::default();
            zw.start_file("ffmpeg-build/bin/ffmpeg", opts).unwrap();
            zw.write_all(b"#!/bin/sh\necho ffmpeg\n").unwrap();
            zw.start_file("ffmpeg-build/bin/ffprobe", opts).unwrap();
            zw.write_all(b"#!/bin/sh\necho ffprobe\n").unwrap();
            zw.start_file("ffmpeg-build/README.txt", opts).unwrap();
            zw.write_all(b"ignore me").unwrap();
            zw.finish().unwrap();
        }

        let out_dir = tmp.path().join("out");
        extract_named_binaries_from_zip(&zip_path, &out_dir, &["ffmpeg", "ffprobe"]).unwrap();
        assert!(out_dir.join("ffmpeg").is_file());
        assert!(out_dir.join("ffprobe").is_file());
        assert!(!out_dir.join("README.txt").exists());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(out_dir.join("ffmpeg"))
                .unwrap()
                .permissions()
                .mode();
            assert_ne!(mode & 0o111, 0, "Expected extracted binary to be executable");
        }
    }

    #[test]
    fn parse_martin_riedl_location_extracts_version_id_and_display() {
        assert_eq!(
            parse_martin_riedl_location(
                "/download/macos/arm64/1797088830_N-129895-g2e35c08f41/ffmpeg.zip"
            ),
            Some((
                "1797088830_N-129895-g2e35c08f41".into(),
                "N-129895-g2e35c08f41".into()
            ))
        );
        assert_eq!(parse_martin_riedl_location("/snapshot/ffmpeg.zip"), None);
    }

    #[test]
    fn parse_github_release_asset_matches_platform_and_skips_shared() {
        let json = r#"{
            "tag_name": "autobuild-2026-12-25",
            "assets": [
                {"name": "ffmpeg-N-130-win64-gpl-shared.zip", "browser_download_url": "https://example.com/shared.zip"},
                {"name": "ffmpeg-N-130-win64-gpl.zip", "browser_download_url": "https://example.com/static.zip"},
                {"name": "rife-ncnn-vulkan-20221029-macos.zip", "browser_download_url": "https://example.com/rife-mac.zip"}
            ]
        }"#;
        let (tag, url) = parse_github_release_asset(json, "win64-gpl.zip").unwrap();
        assert_eq!(tag, "autobuild-2026-12-25");
        assert_eq!(url, "https://example.com/static.zip");

        let (_, rurl) = parse_github_release_asset(json, "-macos.zip").unwrap();
        assert_eq!(rurl, "https://example.com/rife-mac.zip");
    }

    #[test]
    fn installed_manifest_roundtrip_requires_binary() {
        let tmp = TempDir::new().unwrap();
        let paths = AppPaths::from_dirs(tmp.path().join("cfg"), tmp.path().join("cache"));
        let rife_dir = paths.managed_rife_dir();
        fs::create_dir_all(&rife_dir).unwrap();
        let manifest = InstalledToolManifest {
            tool: ManagedTool::Rife,
            version_id: "20221029".into(),
            display_version: "20221029".into(),
            installed_at_unix: 1_700_000_000,
        };
        write_installed_manifest(&rife_dir, &manifest).unwrap();
        // Without the binary, manifest read returns None
        assert!(read_installed_manifest(&paths, ManagedTool::Rife).is_none());

        fs::write(rife_dir.join(binary_executable_name("rife-ncnn-vulkan")), b"bin").unwrap();
        let loaded = read_installed_manifest(&paths, ManagedTool::Rife).unwrap();
        assert_eq!(loaded, manifest);
    }

    #[test]
    fn test_parse_realesrgan_releases_skips_python_only_release() {
        let json = r#"[
            {
                "tag_name": "v0.3.0",
                "draft": false,
                "assets": []
            },
            {
                "tag_name": "v0.2.5.0",
                "draft": false,
                "assets": [
                    {"name": "realesrgan-ncnn-vulkan-20220424-macos.zip", "browser_download_url": "https://example.com/esr-mac.zip"},
                    {"name": "realesrgan-ncnn-vulkan-20220424-windows.zip", "browser_download_url": "https://example.com/esr-win.zip"}
                ]
            }
        ]"#;
        let (tag, url) =
            parse_github_releases_asset(json, "realesrgan-ncnn-vulkan", "-macos.zip").unwrap();
        assert_eq!(tag, "v0.2.5.0");
        assert_eq!(url, "https://example.com/esr-mac.zip");
    }

    #[test]
    fn test_should_extract_realesrgan_entry_flat_and_wrapped() {
        assert_eq!(
            should_extract_realesrgan_entry(Path::new("realesrgan-ncnn-vulkan")),
            Some(PathBuf::from("realesrgan-ncnn-vulkan"))
        );
        assert_eq!(
            should_extract_realesrgan_entry(Path::new("models/realesrgan-x4plus.bin")),
            Some(PathBuf::from("models/realesrgan-x4plus.bin"))
        );
        assert_eq!(
            should_extract_realesrgan_entry(Path::new("models/realesr-animevideov3-x2.param")),
            Some(PathBuf::from("models/realesr-animevideov3-x2.param"))
        );
        assert_eq!(
            should_extract_realesrgan_entry(Path::new(
                "realesrgan-ncnn-vulkan-20220424-macos/realesrgan-ncnn-vulkan"
            )),
            Some(PathBuf::from("realesrgan-ncnn-vulkan"))
        );
        assert_eq!(
            should_extract_realesrgan_entry(Path::new(
                "realesrgan-ncnn-vulkan-20220424-macos/models/realesrgan-x4plus-anime.bin"
            )),
            Some(PathBuf::from("models/realesrgan-x4plus-anime.bin"))
        );
        assert_eq!(
            should_extract_realesrgan_entry(Path::new("input.jpg")),
            None
        );
        assert_eq!(
            should_extract_realesrgan_entry(Path::new("onepiece_demo.mp4")),
            None
        );
        assert_eq!(
            should_extract_realesrgan_entry(Path::new("../evil")),
            None
        );
    }

    #[test]
    fn test_extract_realesrgan_zip_roundtrip() {
        let tmp = TempDir::new().unwrap();
        let zip_path = tmp.path().join("fake_esrgan.zip");
        {
            let file = File::create(&zip_path).unwrap();
            let mut zw = ZipWriter::new(file);
            let opts = SimpleFileOptions::default();
            zw.start_file("realesrgan-ncnn-vulkan", opts).unwrap();
            zw.write_all(b"#!/bin/sh\necho realesrgan\n").unwrap();
            zw.start_file("models/realesrgan-x4plus.bin", opts).unwrap();
            zw.write_all(b"weights").unwrap();
            zw.start_file("models/realesrgan-x4plus.param", opts)
                .unwrap();
            zw.write_all(b"param").unwrap();
            zw.start_file("onepiece_demo.mp4", opts).unwrap();
            zw.write_all(b"skip").unwrap();
            zw.finish().unwrap();
        }
        let out_dir = tmp.path().join("out");
        let cancel = AtomicBool::new(false);
        extract_realesrgan_zip(&zip_path, &out_dir, &cancel).unwrap();
        assert!(out_dir.join("realesrgan-ncnn-vulkan").is_file());
        assert!(out_dir.join("models/realesrgan-x4plus.bin").is_file());
        assert!(out_dir.join("models/realesrgan-x4plus.param").is_file());
        assert!(!out_dir.join("onepiece_demo.mp4").exists());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(out_dir.join("realesrgan-ncnn-vulkan"))
                .unwrap()
                .permissions()
                .mode();
            assert_ne!(mode & 0o111, 0, "Expected extracted binary to be executable");
        }
    }

    #[test]
    fn test_should_extract_waifu2x_entry_keeps_denoise_models() {
        assert_eq!(
            should_extract_waifu2x_entry(Path::new(
                "waifu2x-ncnn-vulkan-20250915-macos/waifu2x-ncnn-vulkan"
            )),
            Some(PathBuf::from("waifu2x-ncnn-vulkan"))
        );
        assert_eq!(
            should_extract_waifu2x_entry(Path::new(
                "waifu2x-ncnn-vulkan-20250915-macos/models-cunet/noise1_model.bin"
            )),
            Some(PathBuf::from("models-cunet/noise1_model.bin"))
        );
        assert_eq!(
            should_extract_waifu2x_entry(Path::new(
                "waifu2x-ncnn-vulkan-20250915-macos/models-upconv_7_photo/noise2_scale2.0x_model.param"
            )),
            Some(PathBuf::from(
                "models-upconv_7_photo/noise2_scale2.0x_model.param"
            ))
        );
        // Skip unneeded scale-only / anime-only weights
        assert_eq!(
            should_extract_waifu2x_entry(Path::new(
                "waifu2x-ncnn-vulkan-20250915-macos/models-cunet/noise1_scale2.0x_model.bin"
            )),
            None
        );
        assert_eq!(
            should_extract_waifu2x_entry(Path::new(
                "waifu2x-ncnn-vulkan-20250915-macos/models-upconv_7_photo/scale2.0x_model.bin"
            )),
            None
        );
        assert_eq!(
            should_extract_waifu2x_entry(Path::new(
                "waifu2x-ncnn-vulkan-20250915-macos/models-upconv_7_anime_style_art_rgb/noise1_scale2.0x_model.bin"
            )),
            None
        );
        assert_eq!(should_extract_waifu2x_entry(Path::new("../evil")), None);
    }

    #[test]
    fn test_extract_waifu2x_zip_roundtrip() {
        let tmp = TempDir::new().unwrap();
        let zip_path = tmp.path().join("fake_waifu2x.zip");
        {
            let file = File::create(&zip_path).unwrap();
            let mut zw = ZipWriter::new(file);
            let opts = SimpleFileOptions::default();
            zw.start_file("waifu2x-ncnn-vulkan-20250915-macos/waifu2x-ncnn-vulkan", opts)
                .unwrap();
            zw.write_all(b"#!/bin/sh\necho waifu2x\n").unwrap();
            zw.start_file(
                "waifu2x-ncnn-vulkan-20250915-macos/models-cunet/noise0_model.bin",
                opts,
            )
            .unwrap();
            zw.write_all(b"cunet").unwrap();
            zw.start_file(
                "waifu2x-ncnn-vulkan-20250915-macos/models-upconv_7_photo/noise2_scale2.0x_model.bin",
                opts,
            )
            .unwrap();
            zw.write_all(b"photo").unwrap();
            zw.start_file(
                "waifu2x-ncnn-vulkan-20250915-macos/models-cunet/scale2.0x_model.bin",
                opts,
            )
            .unwrap();
            zw.write_all(b"skip").unwrap();
            zw.finish().unwrap();
        }
        let out_dir = tmp.path().join("out");
        let cancel = AtomicBool::new(false);
        extract_waifu2x_zip(&zip_path, &out_dir, &cancel).unwrap();
        assert!(out_dir.join("waifu2x-ncnn-vulkan").is_file());
        assert!(out_dir.join("models-cunet/noise0_model.bin").is_file());
        assert!(out_dir
            .join("models-upconv_7_photo/noise2_scale2.0x_model.bin")
            .is_file());
        assert!(!out_dir.join("models-cunet/scale2.0x_model.bin").exists());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(out_dir.join("waifu2x-ncnn-vulkan"))
                .unwrap()
                .permissions()
                .mode();
            assert_ne!(mode & 0o111, 0, "Expected extracted binary to be executable");
        }
    }

    #[test]
    fn onnx_model_manifest_and_presence_coexist_in_models_dir() {
        let tmp = TempDir::new().unwrap();
        let paths = AppPaths::from_dirs(tmp.path().join("cfg"), tmp.path().join("cache"));
        let models_dir = paths.managed_onnx_models_dir();
        fs::create_dir_all(&models_dir).unwrap();

        let lama_manifest = InstalledToolManifest {
            tool: ManagedTool::LamaInpaint,
            version_id: "fp32-v1".into(),
            display_version: "fp32-v1".into(),
            installed_at_unix: 1_700_000_001,
        };
        let dce_manifest = InstalledToolManifest {
            tool: ManagedTool::ZeroDceLowLight,
            version_id: "v1".into(),
            display_version: "v1".into(),
            installed_at_unix: 1_700_000_002,
        };
        write_installed_manifest(&models_dir, &lama_manifest).unwrap();
        write_installed_manifest(&models_dir, &dce_manifest).unwrap();

        assert!(!ManagedTool::LamaInpaint.primary_binary_present(&paths));
        assert!(read_installed_manifest(&paths, ManagedTool::LamaInpaint).is_none());

        fs::write(models_dir.join(LAMA_MODEL_FILENAME), vec![1u8; 2048]).unwrap();
        fs::write(models_dir.join(ZERO_DCE_MODEL_FILENAME), vec![2u8; 2048]).unwrap();

        assert!(ManagedTool::LamaInpaint.primary_binary_present(&paths));
        assert!(ManagedTool::ZeroDceLowLight.primary_binary_present(&paths));
        assert_eq!(
            read_installed_manifest(&paths, ManagedTool::LamaInpaint),
            Some(lama_manifest)
        );
        assert_eq!(
            read_installed_manifest(&paths, ManagedTool::ZeroDceLowLight),
            Some(dce_manifest)
        );
        assert!(!ManagedTool::DdColor.primary_binary_present(&paths));
        assert!(!ManagedTool::NafnetDeblur.primary_binary_present(&paths));
    }

    #[test]
    fn codec_plugin_manifest_and_presence_helpers() {
        let json = r#"{"svtav2":{"version":"v0.1"},"vvenc":{"version":"v1.14.0"}}"#;
        assert_eq!(parse_codecs_manifest_version(json, "svtav2").as_deref(), Some("v0.1"));
        assert_eq!(parse_codecs_manifest_version(json, "vvenc").as_deref(), Some("v1.14.0"));
        assert_eq!(parse_codecs_manifest_version(json, "missing"), None);

        let tmp = TempDir::new().unwrap();
        let paths = AppPaths::from_dirs(tmp.path().join("cfg"), tmp.path().join("cache"));
        let svt_dir = paths.managed_svtav2_dir();
        let vvc_dir = paths.managed_vvenc_dir();
        fs::create_dir_all(&svt_dir).unwrap();
        fs::create_dir_all(&vvc_dir).unwrap();
        assert!(!ManagedTool::SvtAv2.primary_binary_present(&paths));
        assert!(!ManagedTool::Vvenc.primary_binary_present(&paths));

        fs::write(svt_dir.join(binary_executable_name("svtav2")), b"bin").unwrap();
        fs::write(vvc_dir.join(binary_executable_name("vvencapp")), b"bin").unwrap();
        assert!(ManagedTool::SvtAv2.primary_binary_present(&paths));
        assert!(ManagedTool::Vvenc.primary_binary_present(&paths));
    }

    #[test]
    fn managed_tool_all_contains_all_ten_components() {
        assert_eq!(ManagedTool::ALL.len(), 10);
        for expected in [
            ManagedTool::Ffmpeg,
            ManagedTool::Vvenc,
            ManagedTool::SvtAv2,
            ManagedTool::Rife,
            ManagedTool::RealEsrgan,
            ManagedTool::Waifu2x,
            ManagedTool::LamaInpaint,
            ManagedTool::ZeroDceLowLight,
            ManagedTool::DdColor,
            ManagedTool::NafnetDeblur,
        ] {
            assert!(
                ManagedTool::ALL.contains(&expected),
                "Missing {:?} from ManagedTool::ALL",
                expected
            );
        }
    }

    #[test]
    fn parse_hf_head_version_extracts_and_prioritizes_headers() {
        assert_eq!(
            parse_hf_head_version(
                Some("\"1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6\""),
                Some("\"ignored\""),
                Some("c3c0c9e468934d62e79c329e35d82dd09ff8c444"),
            ),
            Some((
                "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6".to_string(),
                "1faef5301d".to_string(),
            ))
        );
        assert_eq!(
            parse_hf_head_version(None, Some("W/\"abcdef123456\""), Some("fallbackcommit")),
            Some(("abcdef123456".to_string(), "abcdef1234".to_string()))
        );
        assert_eq!(
            parse_hf_head_version(Some("\"\""), None, Some("c3c0c9e468934d62e79c329e35d82dd0")),
            Some((
                "c3c0c9e468934d62e79c329e35d82dd0".to_string(),
                "c3c0c9e468".to_string(),
            ))
        );
        assert_eq!(parse_hf_head_version(None, None, None), None);
        assert_eq!(parse_hf_head_version(Some("  "), Some("\"\""), Some("")), None);
    }

    #[test]
    fn svtav2_incomplete_install_detects_missing_avmdec() {
        let tmp = TempDir::new().unwrap();
        let paths = AppPaths::from_dirs(tmp.path().join("cfg"), tmp.path().join("cache"));
        let svt_dir = paths.managed_svtav2_dir();
        fs::create_dir_all(&svt_dir).unwrap();

        assert!(!ManagedTool::SvtAv2.is_incomplete_install(&paths));

        fs::write(svt_dir.join(binary_executable_name("svtav2")), b"enc").unwrap();
        assert!(ManagedTool::SvtAv2.is_incomplete_install(&paths));

        fs::write(svt_dir.join(binary_executable_name("avmdec")), b"dec").unwrap();
        assert!(!ManagedTool::SvtAv2.is_incomplete_install(&paths));
    }
}
