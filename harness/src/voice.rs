//! Local microphone capture, RMS VAD, WAV encoding, and OpenAI /audio/transcriptions client.

use std::fs;
use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde_json::Value;

use crate::daemon;

pub struct VoiceConfig {
    pub stt_endpoint: String,
    pub stt_model: String,
    pub stt_api_key: Option<String>,
    pub file: Option<PathBuf>,
    pub vad: bool,
    pub silence_ms: u64,
    pub max_seconds: f64,
    pub send: bool,
    pub steer_if_busy: bool,
    pub early_start: bool,
    pub stream_events: bool,
    pub live: bool,
    pub socket: Option<PathBuf>,
}

/// Write a standard 44-byte RIFF/WAVE header around 16-bit mono signed PCM bytes.
pub fn encode_wav_pcm16(pcm: &[u8], sample_rate: u32) -> Vec<u8> {
    let data_len = pcm.len() as u32;
    let byte_rate = sample_rate * 2;
    let mut out = Vec::with_capacity(44 + pcm.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36u32.saturating_add(data_len)).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(pcm);
    out
}

/// Normalized root-mean-square amplitude in `[0.0, 1.0]` for little-endian i16 samples.
pub fn pcm16_rms(chunk: &[u8]) -> f32 {
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for pair in chunk.chunks_exact(2) {
        let s = i16::from_le_bytes([pair[0], pair[1]]) as f64 / 32768.0;
        sum += s * s;
        count += 1;
    }
    if count == 0 {
        return 0.0;
    }
    (sum / count as f64).sqrt() as f32
}

/// Simple energy-based endpointer: detects speech onset, then fires after `silence_limit` of quiet.
pub struct VadState {
    threshold: f32,
    silence_limit: Duration,
    idle_limit: Duration,
    speech_seen: bool,
    speech_dur: Duration,
    silence_dur: Duration,
    total_dur: Duration,
}

impl VadState {
    pub fn new(silence_ms: u64, idle_timeout_ms: u64) -> Self {
        Self {
            threshold: 0.015,
            silence_limit: Duration::from_millis(silence_ms.max(200)),
            idle_limit: Duration::from_millis(idle_timeout_ms.max(1000)),
            speech_seen: false,
            speech_dur: Duration::ZERO,
            silence_dur: Duration::ZERO,
            total_dur: Duration::ZERO,
        }
    }

    /// Feed one PCM chunk of duration `dt`; returns `true` when recording should stop.
    pub fn push(&mut self, rms: f32, dt: Duration) -> bool {
        self.total_dur += dt;
        if rms >= self.threshold {
            self.speech_seen = true;
            self.speech_dur += dt;
            self.silence_dur = Duration::ZERO;
        } else if self.speech_seen {
            self.silence_dur += dt;
            if self.silence_dur >= self.silence_limit {
                return true;
            }
        } else if self.total_dur >= self.idle_limit {
            return true;
        }
        false
    }

    pub fn has_speech(&self) -> bool {
        self.speech_seen
    }

    pub fn ready_for_early_partial(&self) -> bool {
        self.speech_seen
            && ((self.speech_dur >= Duration::from_millis(800)
                && self.silence_dur >= Duration::from_millis(250))
                || self.speech_dur >= Duration::from_millis(1800))
    }
}

fn emit_event(stream_events: bool, kind: &str, text: &str) {
    let clean: String = text
        .chars()
        .map(|c| match c {
            '\r' | '\n' | '\t' => ' ',
            _ => c,
        })
        .collect();
    let clean = clean.trim();
    if stream_events {
        println!("{kind}\t{clean}");
        let _ = std::io::stdout().flush();
    } else if kind == "FINAL" {
        println!("{clean}");
        let _ = std::io::stdout().flush();
    }
}

/// With `--stream-events`: how loud the microphone is right now, for the on-screen meter.
/// Written without `println!`, which panics when the reader of the pipe has gone.
fn emit_level(rms: f32) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "LEVEL\t{rms:.3}");
    let _ = out.flush();
}

/// Extract raw 16 kHz mono 16-bit signed PCM payload from a RIFF/WAVE buffer.
pub fn extract_wav_pcm16_16k(wav: &[u8]) -> Option<&[u8]> {
    if wav.len() < 12 || &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        return None;
    }
    let mut fmt_ok = false;
    let mut off = 12usize;
    while off + 8 <= wav.len() {
        let id = &wav[off..off + 4];
        let size = u32::from_le_bytes(wav[off + 4..off + 8].try_into().ok()?) as usize;
        let data_start = off + 8;
        let data_end = data_start.checked_add(size)?.min(wav.len());
        if id == b"fmt " && data_end - data_start >= 16 {
            let fmt = &wav[data_start..data_end];
            let audio_format = u16::from_le_bytes([fmt[0], fmt[1]]);
            let channels = u16::from_le_bytes([fmt[2], fmt[3]]);
            let sample_rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
            let bits = u16::from_le_bytes([fmt[14], fmt[15]]);
            fmt_ok = audio_format == 1 && channels == 1 && sample_rate == 16000 && bits == 16;
        } else if id == b"data" && fmt_ok {
            return Some(&wav[data_start..data_end]);
        }
        let padded = size + (size & 1);
        off = data_start.checked_add(padded)?;
    }
    None
}

pub fn transcribe_wav(endpoint: &str, api_key: Option<&str>, model: &str, wav: &[u8]) -> Result<String> {
    let url = format!("{}/audio/transcriptions", endpoint.trim_end_matches('/'));
    let boundary = "----OpenSkydiveVoiceBoundary7f9a3e21";
    let mut body = Vec::with_capacity(wav.len() + 512);
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n\
             --{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\n\
             Content-Type: audio/wav\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(wav);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

    let agent = ureq::Agent::new_with_config(
        ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(60)))
            .http_status_as_error(false)
            .build(),
    );
    let mut req = agent
        .post(&url)
        .header("Content-Type", &format!("multipart/form-data; boundary={boundary}"));
    if let Some(key) = api_key.filter(|k| !k.trim().is_empty()) {
        req = req.header("Authorization", &format!("Bearer {key}"));
    }
    let mut resp = req.send(&body[..]).with_context(|| format!("STT request to {url} failed"))?;
    let status = resp.status();
    if !status.is_success() {
        let err_body = resp.body_mut().read_to_string().unwrap_or_default();
        bail!("STT server answered {status}: {err_body}");
    }
    let json: Value = resp.body_mut().read_json().context("invalid JSON from STT server")?;
    Ok(json["text"].as_str().unwrap_or("").trim().to_string())
}

/// macOS has no recorder of its own on the command line: use ffmpeg, or sox.
/// The microphone permission is asked for the terminal that runs the harness.
#[cfg(target_os = "macos")]
fn spawn_pcm_recorder() -> Result<Child> {
    let ffmpeg = Command::new("ffmpeg")
        .args(["-loglevel", "error", "-f", "avfoundation", "-i", ":default"])
        .args(["-ar", "16000", "-ac", "1", "-f", "s16le", "-"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn();
    if let Ok(child) = ffmpeg {
        return Ok(child);
    }
    Command::new("sox")
        .args(["-q", "-d", "-t", "raw", "-r", "16000", "-c", "1", "-b", "16", "-e", "signed-integer", "-"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .context("cannot start ffmpeg or sox to capture microphone audio; install one (brew install ffmpeg)")
}

#[cfg(not(target_os = "macos"))]
fn spawn_pcm_recorder() -> Result<Child> {
    let pw = Command::new("pw-record")
        .args(["--rate", "16000", "--channels", "1", "--format", "s16", "--raw", "-"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn();
    if let Ok(child) = pw {
        return Ok(child);
    }
    Command::new("parecord")
        .args(["--raw", "--rate=16000", "--channels=1", "--format=s16le"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .context("cannot start pw-record or parecord to capture microphone audio")
}

/// Record 16 kHz mono s16le PCM until `stop_flag` is set, VAD ends speech, or `max_seconds` elapses.
#[allow(dead_code)]
pub fn record_mic(vad: bool, silence_ms: u64, max_seconds: f64, stop_flag: Arc<AtomicBool>) -> Result<Vec<u8>> {
    let mut child = spawn_pcm_recorder()?;
    let mut stdout = child.stdout.take().context("recorder stdout was not piped")?;
    let pcm = Arc::new(Mutex::new(Vec::<u8>::new()));
    let pcm_writer = Arc::clone(&pcm);
    let vad_stop = Arc::clone(&stop_flag);
    let max_dur = Duration::from_secs_f64(max_seconds.clamp(0.5, 120.0));
    let reader = thread::spawn(move || {
        let mut chunk = vec![0u8; 1600]; // 50 ms at 16 kHz mono s16le
        let chunk_dt = Duration::from_millis(50);
        let mut vad_state = VadState::new(silence_ms, 8000);
        while !vad_stop.load(Ordering::Relaxed) {
            match stdout.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let slice = &chunk[..n];
                    pcm_writer.lock().unwrap().extend_from_slice(slice);
                    if vad && vad_state.push(pcm16_rms(slice), chunk_dt) {
                        vad_stop.store(true, Ordering::Relaxed);
                        break;
                    }
                }
            }
        }
    });

    let started = Instant::now();
    while !stop_flag.load(Ordering::Relaxed) && started.elapsed() < max_dur {
        thread::sleep(Duration::from_millis(25));
    }
    stop_flag.store(true, Ordering::Relaxed);
    let _ = child.kill();
    let _ = child.wait();
    let _ = reader.join();

    let raw_pcm = pcm.lock().unwrap().clone();
    Ok(encode_wav_pcm16(&raw_pcm, 16000))
}

fn find_early_split_byte(pcm: &[u8], silence_ms: u64) -> Option<usize> {
    let mut vad = VadState::new(silence_ms, 8000);
    let dt = Duration::from_millis(50);
    let mut off = 0usize;
    while off + 1600 <= pcm.len() {
        let chunk = &pcm[off..off + 1600];
        vad.push(pcm16_rms(chunk), dt);
        off += 1600;
        if vad.ready_for_early_partial() && pcm.len().saturating_sub(off) >= 16000 {
            return Some(off);
        }
    }
    None
}

fn spawn_early_send(sock: &Path, partial: String, steer_if_busy: bool) -> thread::JoinHandle<Result<()>> {
    let s_sock = sock.to_path_buf();
    eprintln!("early-start: {partial:?}");
    thread::spawn(move || daemon::send(&s_sock, &partial, None, None, steer_if_busy))
}

fn run_file(cfg: &VoiceConfig, sock: &Path, path: &Path) -> Result<()> {
    let wav = fs::read(path).with_context(|| format!("cannot read audio file {}", path.display()))?;
    let mut sent_early = false;
    let mut early_text = String::new();
    let mut bg_send: Option<thread::JoinHandle<Result<()>>> = None;

    if cfg.early_start {
        if let Some(pcm) = extract_wav_pcm16_16k(&wav) {
            if let Some(split) = find_early_split_byte(pcm, cfg.silence_ms) {
                let prefix_wav = encode_wav_pcm16(&pcm[..split], 16000);
                if let Ok(partial) = transcribe_wav(&cfg.stt_endpoint, cfg.stt_api_key.as_deref(), &cfg.stt_model, &prefix_wav) {
                    if !partial.is_empty() {
                        emit_event(cfg.stream_events, "PARTIAL", &partial);
                        early_text = partial.clone();
                        sent_early = true;
                        if cfg.send {
                            bg_send = Some(spawn_early_send(sock, partial, cfg.steer_if_busy));
                            thread::sleep(Duration::from_millis(900));
                        }
                    }
                }
            }
        }
    }

    let final_text = transcribe_wav(&cfg.stt_endpoint, cfg.stt_api_key.as_deref(), &cfg.stt_model, &wav)?;
    emit_event(cfg.stream_events, "FINAL", &final_text);

    if cfg.send && !final_text.is_empty() {
        if sent_early && final_text != early_text {
            let _ = daemon::steer(sock, &final_text, true);
        } else if !sent_early {
            daemon::send(sock, &final_text, None, None, cfg.steer_if_busy)?;
        }
    }
    if let Some(handle) = bg_send {
        let _ = handle.join();
    }
    Ok(())
}

pub fn run(cfg: &VoiceConfig) -> Result<()> {
    let sock = match &cfg.socket {
        Some(p) => p.clone(),
        None => daemon::default_socket_path(cfg.live)?,
    };

    if let Some(path) = &cfg.file {
        return run_file(cfg, &sock, path);
    }

    let stop_flag = Arc::new(AtomicBool::new(false));
    let stdin_flag = Arc::clone(&stop_flag);
    thread::spawn(move || {
        let mut line = String::new();
        let _ = std::io::stdin().lock().read_line(&mut line);
        stdin_flag.store(true, Ordering::Relaxed);
    });

    let mut child = spawn_pcm_recorder()?;
    let mut stdout = child.stdout.take().context("recorder stdout was not piped")?;
    let pcm = Arc::new(Mutex::new(Vec::<u8>::new()));
    let pcm_writer = Arc::clone(&pcm);
    let vad_stop = Arc::clone(&stop_flag);
    let vad_enabled = cfg.vad;
    let silence_ms = cfg.silence_ms;
    let early_flag = Arc::new(AtomicBool::new(false));
    let early_writer = Arc::clone(&early_flag);
    let stream_events = cfg.stream_events;

    let reader = thread::spawn(move || {
        let mut chunk = vec![0u8; 1600];
        let chunk_dt = Duration::from_millis(50);
        let mut vad_state = VadState::new(silence_ms, 8000);
        let mut chunks = 0u32;
        let mut loudest = 0.0f32;
        while !vad_stop.load(Ordering::Relaxed) {
            match stdout.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let slice = &chunk[..n];
                    pcm_writer.lock().unwrap().extend_from_slice(slice);
                    let rms = pcm16_rms(slice);
                    // About ten levels a second: the loudest of every two 50 ms chunks.
                    loudest = loudest.max(rms);
                    chunks += 1;
                    if stream_events && chunks % 2 == 0 {
                        emit_level(loudest);
                        loudest = 0.0;
                    }
                    if vad_state.push(rms, chunk_dt) && vad_enabled {
                        vad_stop.store(true, Ordering::Relaxed);
                        break;
                    }
                    if vad_state.ready_for_early_partial() {
                        early_writer.store(true, Ordering::Relaxed);
                    }
                }
            }
        }
        let _ = vad_state.has_speech();
    });

    let started = Instant::now();
    let max_dur = Duration::from_secs_f64(cfg.max_seconds.clamp(0.5, 120.0));
    let mut sent_early = false;
    let mut last_partial = String::new();
    let mut last_partial_len = 0usize;
    let mut last_partial_at: Option<Instant> = None;
    let mut bg_send: Option<thread::JoinHandle<Result<()>>> = None;

    while !stop_flag.load(Ordering::Relaxed) && started.elapsed() < max_dur {
        let due = last_partial_at.map_or(true, |t| t.elapsed() >= Duration::from_millis(900));
        if cfg.early_start && due && early_flag.load(Ordering::Relaxed) {
            let snapshot = pcm.lock().unwrap().clone();
            if snapshot.len() >= 16000 && snapshot.len().saturating_sub(last_partial_len) >= 16000 {
                last_partial_len = snapshot.len();
                last_partial_at = Some(Instant::now());
                let wav = encode_wav_pcm16(&snapshot, 16000);
                if let Ok(partial) = transcribe_wav(&cfg.stt_endpoint, cfg.stt_api_key.as_deref(), &cfg.stt_model, &wav) {
                    if !partial.is_empty() && partial != last_partial {
                        emit_event(cfg.stream_events, "PARTIAL", &partial);
                        last_partial = partial.clone();
                        if cfg.send {
                            if !sent_early {
                                sent_early = true;
                                bg_send = Some(spawn_early_send(&sock, partial, cfg.steer_if_busy));
                            } else {
                                let _ = daemon::steer(&sock, &partial, true);
                            }
                        }
                    }
                }
            }
        }
        thread::sleep(Duration::from_millis(30));
    }

    stop_flag.store(true, Ordering::Relaxed);
    let _ = child.kill();
    let _ = child.wait();
    let _ = reader.join();

    let final_pcm = pcm.lock().unwrap().clone();
    let final_wav = encode_wav_pcm16(&final_pcm, 16000);
    let text = transcribe_wav(&cfg.stt_endpoint, cfg.stt_api_key.as_deref(), &cfg.stt_model, &final_wav)?;
    emit_event(cfg.stream_events, "FINAL", &text);

    if cfg.send && !text.is_empty() {
        if sent_early && text != last_partial {
            let _ = daemon::steer(&sock, &text, true);
        } else if !sent_early {
            daemon::send(&sock, &text, None, None, cfg.steer_if_busy)?;
        }
    }
    if let Some(handle) = bg_send {
        let _ = handle.join();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    #[test]
    fn encodes_valid_wav_header() {
        let pcm = vec![0u8; 320];
        let wav = encode_wav_pcm16(&pcm, 16000);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(u32::from_le_bytes(wav[4..8].try_into().unwrap()), 36 + 320);
        assert_eq!(u32::from_le_bytes(wav[40..44].try_into().unwrap()), 320);
        assert_eq!(wav.len(), 44 + 320);
    }

    #[test]
    fn vad_detects_speech_then_silence() {
        let silent = vec![0u8; 1600];
        let mut loud = Vec::with_capacity(1600);
        for _ in 0..800 {
            loud.extend_from_slice(&4000i16.to_le_bytes());
        }
        assert!(pcm16_rms(&silent) < 0.001);
        assert!(pcm16_rms(&loud) > 0.1);

        let mut vad = VadState::new(300, 5000);
        let dt = Duration::from_millis(50);
        assert!(!vad.push(pcm16_rms(&silent), dt));
        assert!(!vad.has_speech());
        for _ in 0..5 {
            assert!(!vad.push(pcm16_rms(&loud), dt));
        }
        assert!(vad.has_speech());
        for _ in 0..5 {
            assert!(!vad.push(pcm16_rms(&silent), dt));
        }
        assert!(vad.push(pcm16_rms(&silent), dt));
    }

    #[test]
    fn extracts_wav_pcm16_16k_and_detects_early_partial() {
        let pcm = vec![42u8; 3200];
        let wav = encode_wav_pcm16(&pcm, 16000);
        assert_eq!(extract_wav_pcm16_16k(&wav), Some(pcm.as_slice()));
        let wrong_rate = encode_wav_pcm16(&pcm, 48000);
        assert_eq!(extract_wav_pcm16_16k(&wrong_rate), None);

        let loud = 4000i16.to_le_bytes().repeat(800);
        let silent = vec![0u8; 1600];
        let dt = Duration::from_millis(50);

        // Clause pause trigger: >= 800 ms speech + >= 250 ms silence
        let mut vad1 = VadState::new(900, 8000);
        for _ in 0..16 {
            vad1.push(pcm16_rms(&loud), dt);
        }
        assert!(!vad1.ready_for_early_partial());
        for _ in 0..5 {
            vad1.push(pcm16_rms(&silent), dt);
        }
        assert!(vad1.ready_for_early_partial());

        // Continuous speech trigger: >= 1800 ms speech without pause
        let mut vad2 = VadState::new(900, 8000);
        for _ in 0..36 {
            vad2.push(pcm16_rms(&loud), dt);
        }
        assert!(vad2.ready_for_early_partial());
    }

    #[test]
    fn posts_multipart_wav_and_parses_transcript() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            let mut data = Vec::new();
            let mut tmp = [0u8; 2048];
            loop {
                let n = conn.read(&mut tmp).unwrap();
                if n == 0 {
                    break;
                }
                data.extend_from_slice(&tmp[..n]);
                let text = String::from_utf8_lossy(&data);
                if text.contains("name=\"file\"; filename=\"audio.wav\"") && text.contains("OpenSkydiveVoiceBoundary7f9a3e21--") {
                    break;
                }
            }
            let req = String::from_utf8_lossy(&data);
            assert!(req.starts_with("POST /v1/audio/transcriptions HTTP/1.1"));
            assert!(req.contains("multipart/form-data"));
            assert!(req.contains("name=\"file\"; filename=\"audio.wav\""));
            let body = "{\"text\":\"Click Save\"}";
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            );
            conn.write_all(resp.as_bytes()).unwrap();
        });

        let wav = encode_wav_pcm16(&[0u8; 64], 16000);
        let text = transcribe_wav(&format!("http://{addr}/v1"), None, "parakeet-tdt-0.6b-v3", &wav).unwrap();
        assert_eq!(text, "Click Save");
        handle.join().unwrap();
    }
}
