//! Isolated, interruptible bash command execution for hybrid long-horizon tasks.

use std::io::Read;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};

use crate::desktop::Target;

const PIPE_CAP_BYTES: usize = 32_768;

pub struct ShellResult {
    pub exit_code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    pub timed_out: bool,
    pub interrupted: bool,
    #[allow(dead_code)]
    pub elapsed: Duration,
}

impl ShellResult {
    /// Compact status + stdout/stderr summary bounded cleanly at UTF-8 char boundaries.
    pub fn format_for_model(&self, max_chars: usize) -> String {
        let status = if self.interrupted {
            "interrupted".to_string()
        } else if self.timed_out {
            "timed out".to_string()
        } else {
            match self.exit_code {
                Some(code) => format!("exit {code}"),
                None => "terminated by signal".to_string(),
            }
        };
        let mut out = format!("shell ({status})");
        let stdout_trim = self.stdout.trim();
        let stderr_trim = self.stderr.trim();
        if !stdout_trim.is_empty() {
            out.push_str("\nstdout:\n");
            out.push_str(stdout_trim);
        }
        if !stderr_trim.is_empty() {
            out.push_str("\nstderr:\n");
            out.push_str(stderr_trim);
        }
        truncate_utf8(&out, max_chars)
    }
}

pub fn truncate_utf8(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let suffix = "\n...[truncated]";
    let keep = max_chars.saturating_sub(suffix.chars().count());
    let mut end = 0usize;
    for (count, (idx, _)) in s.char_indices().enumerate() {
        if count == keep {
            end = idx;
            break;
        }
        end = s.len();
    }
    format!("{}{}", &s[..end], suffix)
}

fn spawn_capped_reader<R: Read + Send + 'static>(
    mut reader: R,
    buf: Arc<Mutex<Vec<u8>>>,
    done: Arc<AtomicBool>,
) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        let mut chunk = [0u8; 4096];
        loop {
            match reader.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let mut guard = buf.lock().unwrap();
                    let rem = PIPE_CAP_BYTES.saturating_sub(guard.len());
                    if rem > 0 {
                        let take = n.min(rem);
                        guard.extend_from_slice(&chunk[..take]);
                    }
                }
            }
        }
        done.store(true, Ordering::Relaxed);
    })
}

pub fn run_command(
    command: &str,
    target: &Target,
    timeout: Duration,
    is_interrupted: impl Fn() -> bool,
) -> Result<ShellResult> {
    let mut cmd = Command::new("bash");
    cmd.args(["-lc", command])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    if matches!(target, Target::Test) {
        if let Ok(runtime) = std::env::var("XDG_RUNTIME_DIR") {
            let name = std::env::var("OPENSKYDIVE_TEST_NAME").unwrap_or_else(|_| "openskydive-test".into());
            let rt = PathBuf::from(&runtime).join(&name);
            let home = rt.join("home");
            let bus = format!("unix:path={}/bus", rt.display());
            cmd.env("XDG_RUNTIME_DIR", &rt)
                .env("DBUS_SESSION_BUS_ADDRESS", bus)
                .env("HOME", &home)
                .env("WAYLAND_DISPLAY", "wayland-0")
                .env("XDG_SESSION_TYPE", "wayland")
                .env("GDK_BACKEND", "wayland")
                .env_remove("DISPLAY")
                .env_remove("XAUTHORITY")
                .env_remove("DESKTOP_STARTUP_ID")
                .env_remove("XDG_ACTIVATION_TOKEN");
            if home.is_dir() {
                cmd.current_dir(&home);
            }
        }
    }

    let started = Instant::now();
    let mut child = cmd.spawn().context("cannot start bash for run_shell")?;
    let stdout_buf = Arc::new(Mutex::new(Vec::new()));
    let stderr_buf = Arc::new(Mutex::new(Vec::new()));
    let out_done = Arc::new(AtomicBool::new(false));
    let err_done = Arc::new(AtomicBool::new(false));
    let out_handle = child
        .stdout
        .take()
        .map(|s| spawn_capped_reader(s, Arc::clone(&stdout_buf), Arc::clone(&out_done)));
    let err_handle = child
        .stderr
        .take()
        .map(|s| spawn_capped_reader(s, Arc::clone(&stderr_buf), Arc::clone(&err_done)));

    let mut exit_code = None;
    let mut timed_out = false;
    let mut interrupted = false;

    loop {
        if let Some(status) = child.try_wait()? {
            exit_code = status.code();
            break;
        }
        if is_interrupted() {
            interrupted = true;
            let _ = child.kill();
            let _ = child.wait();
            break;
        }
        if started.elapsed() >= timeout {
            timed_out = true;
            let _ = child.kill();
            let _ = child.wait();
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }

    // Give reader threads up to 100 ms to flush without stalling on backgrounded children holding pipes.
    let flush_deadline = Instant::now() + Duration::from_millis(100);
    while !(out_done.load(Ordering::Relaxed) && err_done.load(Ordering::Relaxed)) {
        if Instant::now() >= flush_deadline {
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }
    if out_done.load(Ordering::Relaxed) {
        if let Some(h) = out_handle {
            let _ = h.join();
        }
    }
    if err_done.load(Ordering::Relaxed) {
        if let Some(h) = err_handle {
            let _ = h.join();
        }
    }

    let stdout = String::from_utf8_lossy(&stdout_buf.lock().unwrap()).into_owned();
    let stderr = String::from_utf8_lossy(&stderr_buf.lock().unwrap()).into_owned();
    Ok(ShellResult {
        exit_code,
        stdout,
        stderr,
        timed_out,
        interrupted,
        elapsed: started.elapsed(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_basic_command_and_captures_stdout_stderr() {
        let res = run_command("echo hello-out; echo hello-err >&2; exit 3", &Target::Live, Duration::from_secs(3), || false).unwrap();
        assert_eq!(res.exit_code, Some(3));
        assert!(!res.timed_out);
        assert!(!res.interrupted);
        assert_eq!(res.stdout.trim(), "hello-out");
        assert_eq!(res.stderr.trim(), "hello-err");
        let text = res.format_for_model(500);
        assert!(text.contains("shell (exit 3)"));
        assert!(text.contains("hello-out"));
        assert!(text.contains("hello-err"));
    }

    #[test]
    fn kills_timed_out_command() {
        let res = run_command("sleep 5", &Target::Live, Duration::from_millis(150), || false).unwrap();
        assert!(res.timed_out);
        assert!(!res.interrupted);
        assert!(res.elapsed < Duration::from_secs(2));
        assert!(res.format_for_model(200).contains("timed out"));
    }

    #[test]
    fn kills_interrupted_command() {
        let flag = Arc::new(AtomicBool::new(false));
        let trigger = Arc::clone(&flag);
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(80));
            trigger.store(true, Ordering::Relaxed);
        });
        let res = run_command("sleep 5", &Target::Live, Duration::from_secs(5), || flag.load(Ordering::Relaxed)).unwrap();
        assert!(res.interrupted);
        assert!(!res.timed_out);
        assert!(res.elapsed < Duration::from_secs(2));
        assert!(res.format_for_model(200).contains("interrupted"));
    }

    #[test]
    fn truncates_long_output_cleanly_at_utf8_boundaries() {
        let long = "é".repeat(100);
        let cut = truncate_utf8(&long, 30);
        assert!(cut.chars().count() <= 30);
        assert!(cut.ends_with("...[truncated]"));
    }
}
