//! Built-in pure-Rust AI Voice Isolation powered by RNNoise (`nnnoiseless`).
//! Requires zero external binary or model downloads and runs cross-platform at 48 kHz.

use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};

use nnnoiseless::DenoiseState;
use redub_platform::configure_background_command;

use crate::ExportError;

pub const RNNOISE_SAMPLE_RATE: u32 = 48_000;
const FRAME_SIZE: usize = DenoiseState::FRAME_SIZE; // 480 samples (10 ms @ 48 kHz)
const PCM_SCALE: f32 = 32_767.0;

/// Denoises interleaved `f32` PCM samples (normalized in `[-1.0, 1.0]`) at 48 kHz in-place
/// using one RNNoise `DenoiseState` per channel and blends with the original signal via `mix` (`0.0..=1.0`).
pub fn denoise_pcm_interleaved_f32(samples: &mut [f32], channels: usize, mix: f32) {
    let ch = channels.max(1);
    let total_frames = samples.len() / ch;
    if total_frames == 0 {
        return;
    }
    let mix = mix.clamp(0.0, 1.0);
    if mix <= 1e-4 {
        return;
    }

    let mut states: Vec<Box<DenoiseState<'static>>> =
        (0..ch).map(|_| DenoiseState::new()).collect();
    let mut in_buf = [0.0f32; FRAME_SIZE];
    let mut out_buf = [0.0f32; FRAME_SIZE];

    let mut offset = 0usize;
    while offset < total_frames {
        let count = (total_frames - offset).min(FRAME_SIZE);
        for (c, state) in states.iter_mut().enumerate() {
            for i in 0..count {
                in_buf[i] = samples[(offset + i) * ch + c] * PCM_SCALE;
            }
            for slot in &mut in_buf[count..] {
                *slot = 0.0;
            }
            state.process_frame(&mut out_buf, &in_buf);
            for (i, &out_sample) in out_buf.iter().enumerate().take(count) {
                let idx = (offset + i) * ch + c;
                let orig = samples[idx];
                let clean = (out_sample / PCM_SCALE).clamp(-1.0, 1.0);
                samples[idx] = (orig * (1.0 - mix) + clean * mix).clamp(-1.0, 1.0);
            }
        }
        offset += count;
    }
}

fn write_wav_header(writer: &mut impl Write, sample_rate: u32, channels: u16, data_bytes: u32) -> std::io::Result<()> {
    let bits_per_sample: u16 = 16;
    let block_align = channels * (bits_per_sample / 8);
    let byte_rate = sample_rate * block_align as u32;
    let riff_size = 36u32.saturating_add(data_bytes);

    writer.write_all(b"RIFF")?;
    writer.write_all(&riff_size.to_le_bytes())?;
    writer.write_all(b"WAVE")?;
    writer.write_all(b"fmt ")?;
    writer.write_all(&16u32.to_le_bytes())?; // PCM fmt chunk size
    writer.write_all(&1u16.to_le_bytes())?; // PCM format = 1
    writer.write_all(&channels.to_le_bytes())?;
    writer.write_all(&sample_rate.to_le_bytes())?;
    writer.write_all(&byte_rate.to_le_bytes())?;
    writer.write_all(&block_align.to_le_bytes())?;
    writer.write_all(&bits_per_sample.to_le_bytes())?;
    writer.write_all(b"data")?;
    writer.write_all(&data_bytes.to_le_bytes())?;
    Ok(())
}

/// Decodes an audio stream from `input_path` using FFmpeg as 48 kHz `f32le` PCM, processes it
/// through RNNoise in constant-memory 10 ms chunks, and writes a clean 16-bit PCM WAV to `out_wav`.
#[allow(clippy::too_many_arguments)]
pub fn run_ai_voice_isolation_to_wav(
    ffmpeg_path: &Path,
    input_path: &Path,
    stream_map_spec: &str,
    start_secs: Option<f64>,
    duration_secs: Option<f64>,
    channels: u32,
    mix: f32,
    out_wav: &Path,
    cancel_flag: &AtomicBool,
) -> Result<(), ExportError> {
    let ch = channels.clamp(1, 2) as usize;
    let mix = mix.clamp(0.0, 1.0);

    let mut cmd = Command::new(ffmpeg_path);
    configure_background_command(&mut cmd);
    cmd.args(["-hide_banner", "-loglevel", "error", "-y"]);
    if let Some(ss) = start_secs {
        if ss > 0.001 {
            cmd.args(["-ss", &format!("{ss:.3}")]);
        }
    }
    if let Some(dur) = duration_secs {
        if dur > 0.01 {
            cmd.args(["-t", &format!("{dur:.3}")]);
        }
    }
    cmd.arg("-i").arg(input_path);
    cmd.args(["-map", stream_map_spec, "-vn", "-sn", "-dn"]);
    cmd.args([
        "-ar",
        &RNNOISE_SAMPLE_RATE.to_string(),
        "-ac",
        &ch.to_string(),
        "-f",
        "f32le",
        "pipe:1",
    ]);
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());

    let mut child = cmd.spawn().map_err(|e| {
        ExportError::FfmpegFailed(format!("Failed to start FFmpeg for AI Voice Isolation: {e}"))
    })?;
    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| ExportError::FfmpegFailed("Missing FFmpeg audio stdout pipe".into()))?;
    let mut stderr = child.stderr.take();

    let file = File::create(out_wav)?;
    let mut writer = BufWriter::with_capacity(64 * 1024, file);
    write_wav_header(&mut writer, RNNOISE_SAMPLE_RATE, ch as u16, 0)?;

    let mut states: Vec<Box<DenoiseState<'static>>> =
        (0..ch).map(|_| DenoiseState::new()).collect();
    let chunk_samples = FRAME_SIZE * ch;
    let chunk_bytes = chunk_samples * 4;
    let mut raw_buf = vec![0u8; chunk_bytes];
    let mut pcm_f32 = vec![0.0f32; chunk_samples];
    let mut in_frame = [0.0f32; FRAME_SIZE];
    let mut out_frame = [0.0f32; FRAME_SIZE];
    let mut pcm_i16_bytes = Vec::with_capacity(chunk_samples * 2);

    let mut total_data_bytes: u64 = 0;
    let mut frame_counter: u64 = 0;

    loop {
        if frame_counter.is_multiple_of(100) && cancel_flag.load(Ordering::SeqCst) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(ExportError::Cancelled);
        }

        let mut read_total = 0usize;
        while read_total < chunk_bytes {
            let n = stdout.read(&mut raw_buf[read_total..])?;
            if n == 0 {
                break;
            }
            read_total += n;
        }
        if read_total == 0 {
            break;
        }
        let sample_count = read_total / 4;
        let frames_in_chunk = sample_count / ch;
        if frames_in_chunk == 0 {
            break;
        }
        let valid_samples = frames_in_chunk * ch;
        for (slot, chunk) in pcm_f32[..valid_samples]
            .iter_mut()
            .zip(raw_buf.chunks_exact(4))
        {
            *slot = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }

        pcm_i16_bytes.clear();
        for c in 0..ch {
            for i in 0..frames_in_chunk {
                in_frame[i] = pcm_f32[i * ch + c] * PCM_SCALE;
            }
            for slot in &mut in_frame[frames_in_chunk..] {
                *slot = 0.0;
            }
            if mix > 1e-4 {
                states[c].process_frame(&mut out_frame, &in_frame);
                for i in 0..frames_in_chunk {
                    let orig = pcm_f32[i * ch + c];
                    let clean = (out_frame[i] / PCM_SCALE).clamp(-1.0, 1.0);
                    pcm_f32[i * ch + c] = (orig * (1.0 - mix) + clean * mix).clamp(-1.0, 1.0);
                }
            }
        }

        for &s in &pcm_f32[..valid_samples] {
            let q = (s * 32_767.0).round().clamp(-32_768.0, 32_767.0) as i16;
            pcm_i16_bytes.extend_from_slice(&q.to_le_bytes());
        }
        writer.write_all(&pcm_i16_bytes)?;
        total_data_bytes += pcm_i16_bytes.len() as u64;
        frame_counter += 1;
    }

    writer.flush()?;
    let mut inner_file = writer
        .into_inner()
        .map_err(|e| std::io::Error::other(e.to_string()))?;
    let clamped_bytes = total_data_bytes.min(u32::MAX as u64) as u32;
    inner_file.seek(SeekFrom::Start(0))?;
    write_wav_header(&mut inner_file, RNNOISE_SAMPLE_RATE, ch as u16, clamped_bytes)?;
    inner_file.flush()?;

    let status = child.wait()?;
    if !status.success() {
        let mut err_text = String::new();
        if let Some(mut se) = stderr.take() {
            let _ = se.read_to_string(&mut err_text);
        }
        return Err(ExportError::FfmpegFailed(format!(
            "AI Voice Isolation audio decode failed: {}",
            err_text.trim()
        )));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(samples: &[f32]) -> f32 {
        let sum: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
        ((sum / samples.len().max(1) as f64).sqrt()) as f32
    }

    #[test]
    fn test_rnnoise_reduces_stationary_white_noise() {
        // 1 second of 48 kHz deterministic pseudo-random white noise (amplitude 0.08)
        let mut seed: u64 = 0x1234_5678_9abc_def0;
        let mut samples = Vec::with_capacity(RNNOISE_SAMPLE_RATE as usize);
        for _ in 0..RNNOISE_SAMPLE_RATE {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 33) as f32) / (u32::MAX as f32 / 2.0) - 1.0;
            samples.push(u * 0.08);
        }
        let half = samples.len() / 2;
        let before_rms = rms(&samples[half..]);
        denoise_pcm_interleaved_f32(&mut samples, 1, 1.0);
        let after_rms = rms(&samples[half..]);
        assert!(
            after_rms < before_rms * 0.5,
            "Expected RNNoise to cut white noise RMS by >50%, got before={before_rms:.5} after={after_rms:.5}"
        );
    }

    #[test]
    fn test_rnnoise_mix_zero_preserves_signal() {
        let orig: Vec<f32> = (0..1024).map(|i| (i as f32 * 0.01).sin() * 0.3).collect();
        let mut buf = orig.clone();
        denoise_pcm_interleaved_f32(&mut buf, 2, 0.0);
        assert_eq!(buf, orig);
    }

    #[test]
    fn test_wav_header_roundtrip() {
        let mut out = Vec::new();
        write_wav_header(&mut out, 48_000, 2, 1920).unwrap();
        assert_eq!(out.len(), 44);
        assert_eq!(&out[0..4], b"RIFF");
        assert_eq!(&out[8..12], b"WAVE");
        assert_eq!(&out[12..16], b"fmt ");
        assert_eq!(&out[36..40], b"data");
        assert_eq!(u32::from_le_bytes(out[40..44].try_into().unwrap()), 1920);
        assert_eq!(u32::from_le_bytes(out[4..8].try_into().unwrap()), 1956);
    }
}
