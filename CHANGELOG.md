# Changelog

## Unreleased

- Added **AV2** video encoding & decoding support:
  - Encoding powered by **AOMedia SVT-AV2** (`svtav2` -> `.ivf` bitstream, 8-bit/10-bit, CRF & VBR target bitrate/size, real-time progress parsing with ANSI stripping & `\r` handling, live ~2 fps Y4M encoding preview, built-in `AV2 — Next-Gen High Efficiency` preset).
  - Native **`.ivf` AV2** playback/probing/snapshots powered by AOMedia's official **`avmdec`** reference decoder (`v1.0.0`) bundled inside the managed `SVT-AV2 + avmdec` plugin, with accurate frame count detection across temporal-unit IVF packets.
- Fixed stale preview frames remaining visible when opening a new video file that fails to decode.
- Made both **SVT-AV2 (AV2)** and **VVenC (H.266/VVC `vvencapp`)** one-click downloadable managed codec plugins (with automated cross-platform CI builds via `.github/workflows/build-codecs.yml` published to `codecs-latest` and daily update checks), alongside FFmpeg/ffprobe, RIFE AI, Real-ESRGAN AI, Waifu2x AI, and all 4 ONNX AI models.
- Extended automatic & manual update checking to **all 10 CutDub-managed components** — including all 4 ONNX AI filter models (**LaMa**, **Zero-DCE++**, **DDColor**, and **NAFNet**) via exact HuggingFace SHA-256 `HEAD` checks with automatic migration from legacy static manifests.
- Added a dedicated, native resizable **Settings (`Cmd/Ctrl+,`)** window (`CutDub -> Settings…` on macOS, `Tools -> Settings…` on Windows/Linux) with on-by-default update checking and auto-update toggles, **Check for Updates Now**, **Update All**, per-component download/update status, and Preview & Hardware settings.

## 0.2.0

- Fixed **DeLogo** native-to-preview coordinate scaling (for both standard CPU and AI LaMa previews) and switched LaMa AI Inpainting on macOS to exact FP32 CPU execution to eliminate CoreML FP16 FFT dark-box collapse and context leaks.
- Added **Automatic Warm AI Filter Preview** across all 6 AI video filters (LaMa Inpaint, Zero-DCE++ Low-Light, DDColor Colorization, NAFNet Deblur, Waifu2x Denoise, and Real-ESRGAN Super Resolution):
  - Persistent warm background worker keeps loaded ONNX sessions cached in memory with latest-wins coalescing and a 250 ms pause/scrub debounce.
  - Fast `768px` proxy inference mode (`AI Preview: Auto (Fast) | Auto (Full) | Off` in the preview toolbar when any AI filter is active), defaulting to `Auto (Fast)`.
  - 24-frame LRU preview cache plus real-time 60 fps strength-slider blending against cached 100%-AI output for single-op Low-Light, Colorization, and Deblur.
  - Live `OUTPUT (AI PREVIEWING...)` / `OUTPUT (AI · Proxy ...)` / `OUTPUT (AI · Full Res)` status badges in Dual View and Output View.
- Added unified in-process **ONNX Runtime AI Video Filter Engine** (`ort` with CoreML on macOS, DirectML on Windows, CPU fallback on Linux) plus one-click managed model downloads in each filter card and **Tools -> FFmpeg Toolchain**:
  - **DeLogo -> AI Inpainting (`LaMa`)**: smart context-cropped 512×512 reconstruction with feathered paste-back that keeps pixels outside the logo region full-resolution.
  - **Colour & White Balance -> AI Low-Light Recovery (`Zero-DCE++`, ~52 KB) & AI B&W Colorization (`DDColor`, ~129 MB)**: full-resolution CIE-Lab `L` preservation with upscaled predicted chroma, adjustable strength sliders, and composable manual FFmpeg grading.
  - **Sharpen -> AI Deblur (`NAFNet`, ~88 MB)**: tiled 512×512 overlapped motion-deblurring for arbitrary resolutions (480p, 1080p, 4K) with adjustable strength.
- Added **AI Voice Isolation (RNNoise - Built-in Neural)** inside the Export tab's audio filters powered by pure-Rust `nnnoiseless` (zero external download required, 48 kHz constant-memory streaming, adjustable isolation mix/strength slider).
- Added a toggleable **Show live encoding preview in Output pane (~2 fps)** option on the Export tab (live-toggleable mid-export) that displays the throttled frame currently being encoded across standard FFmpeg, GPU Optical Flow, AI RIFE, AI Super Resolution, AI Denoise, and ONNX AI exports without blocking encoding or disturbing timeline scrubbing.
- Added **AI Neural Denoising** directly inside the **Denoise** filter powered by `waifu2x-ncnn-vulkan` (`models-cunet` native 1× compression cleanup and `models-upconv_7_photo` live-action/photo 2× denoise, strength levels `0–3`), including one-click cross-platform download & daily auto-updates, single-frame Dual View / Split Wipe live preview, chunked `image2pipe` export, and seamless multi-stage stacking with AI Super Resolution and GPU Optical Flow / AI RIFE.
- Added **AI Super Resolution** directly inside the **Resize / Scale** filter powered by `realesrgan-ncnn-vulkan` (`realesrgan-x4plus` Live-Action/Photo, `realesr-animevideov3` Fast 2×/3×/4×, and `realesrgan-x4plus-anime`), including one-click cross-platform download & daily auto-updates, single-frame Dual View / Split Wipe live preview, chunked `image2pipe` export, and seamless chaining with GPU Optical Flow / AI RIFE frame generation.
- Added **AI Smooth Slow Motion** & selective **Speed-Ramp** support to **Video → Frame Rate, Slow Motion & AI Frame Gen… (`Cmd/Ctrl+R`)** with `0.5× / 0.25× / 0.125×` quick presets, arbitrary speed multiplier, automatic AI RIFE / GPU Optical Flow selection, mute-audio option (keeping concat stream compatibility on selection speed-ramps), and active `[Mark In .. Mark Out]` range-only slow motion.
- macOS: menus now live in the native system menu bar.
- Added **Video → Frame Rate & Frame Generation… (`Cmd/Ctrl+R`)** with VirtualDub-style Assume FPS, Match Audio Duration, Decimate by N, Change FPS, audio tempo sync (`atempo`), Frame Blending, FFmpeg Optical Flow (`minterpolate` Balanced & Ultra), built-in GPU Compute Optical Flow Frame Generation (`wgpu` Metal/Vulkan/DX12) with selectable `Auto / Fast / Balanced / High / Ultra` quality presets and one-time GPU probe, and optional AI RIFE GPU (`rife-ncnn-vulkan`) support.
- Added cross-platform one-click in-app automatic download, daily version checking, and optional background auto-updating for CutDub-managed **FFmpeg + ffprobe** and **RIFE AI GPU (`rife-ncnn-vulkan` + `rife-v4.6`)** tools (system installs are never overwritten), plus automatic `-u` UHD mode and chunked `image2pipe` streaming for 4K RIFE exports.
- Pressing `Delete` / `Backspace` (or using **Edit → Delete Current Frame** / timeline delete button) now deletes the single frame at the playhead when no range is selected, matching VirtualDub behavior.

## 0.1.1

- Smoother forward frame stepping with a persistent decoder and bounded rolling buffer.
- Fixed navigation freezes when reversing direction after cached frames were evicted.
- Held arrow, 10-frame, and keyframe navigation waits for the requested preview.
- Shared timing indexes reduce copying during navigation; upcoming navigation targets are prefetched.
- Added preview latency diagnostics in Tools → FFmpeg Capabilities & Cache Telemetry.
- Export presets are grouped by codec, including high-quality HEVC and additional H.264/AV1 options.
- Replaced the bundled VP9 preset with AV1 + Opus WebM; unavailable encoder presets are hidden.
- Added startup guidance when FFmpeg/ffprobe is missing or cannot run, and verified external VVC discovery.
- Added the CutDub Split Play icon to app windows, macOS bundles, Windows executables, and Linux launchers.
- Added collapsible filters and improved audio encoding controls and bitrate defaults.
- The preset selector shows the selected preset, switches to Custom after changes, and reports save failures.
- Fixed low-contrast controls when the operating system uses a light appearance.
- Added Linux release packaging, automatic checksums, and ad-hoc macOS bundle signing.

FFmpeg and ffprobe are required separately. Optional VVC encoding requires native
FFmpeg libvvenc support or a working vvencapp installation. macOS packages are
ad-hoc signed and are not notarized. Linux binaries are built on Ubuntu 24.04.
