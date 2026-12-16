//! Persistent daemon mode: keeps Mutter RemoteDesktop, PipeWire capture, and
//! primed virtual input warm across tasks over a local Unix socket.

use std::collections::VecDeque;
use std::fs;
use std::io::{self, BufRead, BufReader, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::agent::{self, Outcome, ThinkMode};
use crate::capture::FrameSource;
use crate::desktop::Desktop;
use crate::model::Model;
use crate::plan_loop::{self, PlanLoopOptions};

/// Coordinates live steering messages and immediate stop requests for an active daemon task.
#[derive(Default)]
pub struct SteeringHub {
    active: AtomicBool,
    has_pending: AtomicBool,
    stop_requested: AtomicBool,
    queue: Mutex<VecDeque<String>>,
}

impl SteeringHub {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn start_task(&self) {
        self.queue.lock().unwrap().clear();
        self.has_pending.store(false, Ordering::Relaxed);
        self.stop_requested.store(false, Ordering::Relaxed);
        self.active.store(true, Ordering::Relaxed);
    }

    pub fn finish_task(&self) {
        self.active.store(false, Ordering::Relaxed);
        self.has_pending.store(false, Ordering::Relaxed);
        self.stop_requested.store(false, Ordering::Relaxed);
        self.queue.lock().unwrap().clear();
    }

    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }

    pub fn push(&self, msg: String) -> bool {
        if !self.is_active() {
            return false;
        }
        self.queue.lock().unwrap().push_back(msg);
        self.has_pending.store(true, Ordering::Relaxed);
        true
    }

    pub fn has_pending(&self) -> bool {
        self.has_pending.load(Ordering::Relaxed)
    }

    pub fn drain(&self) -> Vec<String> {
        let mut guard = self.queue.lock().unwrap();
        let items: Vec<String> = guard.drain(..).collect();
        self.has_pending.store(false, Ordering::Relaxed);
        items
    }

    pub fn request_stop(&self) -> bool {
        if !self.is_active() {
            return false;
        }
        self.stop_requested.store(true, Ordering::Relaxed);
        true
    }

    pub fn is_stop_requested(&self) -> bool {
        self.stop_requested.load(Ordering::Relaxed)
    }
}

fn default_kind() -> String {
    "run".to_string()
}

pub struct DaemonConfig {
    pub max_steps: u32,
    pub keep_images: usize,
    pub max_images: usize,
    pub think: ThinkMode,
    pub compact_tools: bool,
    pub aim_pause: Duration,
    pub allow_shell: bool,
    pub reflect_every: u32,
    pub confirm: bool,
    pub wait_after_confirm: Duration,
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
struct DaemonRequest {
    #[serde(default = "default_kind")]
    kind: String,
    #[serde(default)]
    task: String,
    #[serde(default)]
    steer_if_busy: bool,
    #[serde(default)]
    start_if_idle: bool,
    #[serde(default)]
    max_steps: Option<u32>,
    #[serde(default)]
    trace: Option<PathBuf>,
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
struct DaemonReply {
    ok: bool,
    text: String,
    elapsed_ms: u64,
}

/// The user's private directory for sockets: XDG_RUNTIME_DIR, or on macOS the per-user TMPDIR.
fn runtime_dir() -> Result<String> {
    if let Ok(dir) = std::env::var("XDG_RUNTIME_DIR") {
        return Ok(dir);
    }
    if cfg!(target_os = "macos") {
        if let Ok(dir) = std::env::var("TMPDIR") {
            return Ok(dir);
        }
    }
    anyhow::bail!("XDG_RUNTIME_DIR is not set")
}

pub fn default_socket_path(live: bool) -> Result<PathBuf> {
    let runtime = runtime_dir()?;
    if live {
        Ok(PathBuf::from(runtime).join("openskydive-live.sock"))
    } else {
        let name = std::env::var("OPENSKYDIVE_TEST_NAME").unwrap_or_else(|_| "openskydive-test".into());
        Ok(PathBuf::from(runtime).join(name).join("openskydive.sock"))
    }
}

pub fn serve(
    socket_path: &Path,
    desktop: &Desktop,
    frames: &FrameSource,
    model: &Model,
    grounder: Option<&Model>,
    planner: Option<&Model>,
    cfg: &DaemonConfig,
) -> Result<()> {
    // Prime virtual mouse/keyboard and warm the PipeWire reader before the first task arrives.
    desktop.prime()?;
    let _ = frames.settled_fast(Duration::ZERO, Duration::ZERO, Duration::from_secs(5))?;

    if let Some(parent) = socket_path.parent() {
        fs::create_dir_all(parent)?;
    }
    if socket_path.exists() {
        let _ = fs::remove_file(socket_path);
    }
    let listener = UnixListener::bind(socket_path)
        .with_context(|| format!("cannot bind daemon socket {}", socket_path.display()))?;
    listener.set_nonblocking(true)?;
    eprintln!("daemon ready on {}", socket_path.display());

    let steering = Arc::new(SteeringHub::new());
    let shutdown = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel::<(UnixStream, DaemonRequest)>();

    let listener_steering = Arc::clone(&steering);
    let listener_shutdown = Arc::clone(&shutdown);
    let listener_handle = thread::spawn(move || {
        while !listener_shutdown.load(Ordering::Relaxed) {
            let mut stream = match listener.accept() {
                Ok((s, _)) => {
                    if s.set_nonblocking(false).is_err() {
                        continue;
                    }
                    s
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(30));
                    continue;
                }
                Err(e) => {
                    eprintln!("daemon accept error: {e:#}");
                    continue;
                }
            };
            let mut line = String::new();
            let read_res = {
                let mut reader = BufReader::new(&stream);
                reader.read_line(&mut line)
            };
            if let Err(e) = read_res {
                eprintln!("daemon read error: {e:#}");
                continue;
            }
            if line.trim().is_empty() {
                continue;
            }
            let req: DaemonRequest = match serde_json::from_str(line.trim()) {
                Ok(r) => r,
                Err(e) => {
                    let _ = write_reply(&mut stream, false, format!("invalid daemon JSON request: {e:#}"), 0);
                    continue;
                }
            };
            match req.kind.as_str() {
                "status" => {
                    let status = if listener_steering.is_active() { "busy" } else { "idle" };
                    let _ = write_reply(&mut stream, true, status, 0);
                }
                "stop" => {
                    let text = if listener_steering.request_stop() { "stopping" } else { "idle" };
                    let _ = write_reply(&mut stream, true, text, 0);
                }
                "steer" => {
                    if listener_steering.push(req.task.clone()) {
                        let _ = write_reply(&mut stream, true, "steered", 0);
                    } else if req.start_if_idle && !req.task.trim().is_empty() {
                        if tx.send((stream, req)).is_err() {
                            break;
                        }
                    } else {
                        let _ = write_reply(&mut stream, false, "no task is currently running", 0);
                    }
                }
                _ => {
                    if req.steer_if_busy
                        && listener_steering.is_active()
                        && listener_steering.push(req.task.clone())
                    {
                        let _ = write_reply(&mut stream, true, "steered", 0);
                    } else if tx.send((stream, req)).is_err() {
                        break;
                    }
                }
            }
        }
    });

    let res = (|| -> Result<()> {
        loop {
            if desktop.is_closed() {
                break;
            }
            match rx.recv_timeout(Duration::from_millis(50)) {
                Ok((stream, req)) => {
                    steering.start_task();
                    let client_res = handle_task(stream, req, desktop, frames, model, grounder, planner, cfg, &steering);
                    steering.finish_task();
                    if let Err(e) = client_res {
                        eprintln!("daemon client error: {e:#}");
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        Ok(())
    })();

    shutdown.store(true, Ordering::Relaxed);
    let _ = listener_handle.join();
    let _ = fs::remove_file(socket_path);
    res
}

fn write_reply(stream: &mut UnixStream, ok: bool, text: impl Into<String>, elapsed_ms: u64) -> Result<()> {
    let reply = DaemonReply {
        ok,
        text: text.into(),
        elapsed_ms,
    };
    writeln!(stream, "{}", serde_json::to_string(&reply)?)?;
    stream.flush()?;
    Ok(())
}

fn handle_task(
    mut stream: UnixStream,
    req: DaemonRequest,
    desktop: &Desktop,
    frames: &FrameSource,
    model: &Model,
    grounder: Option<&Model>,
    planner: Option<&Model>,
    cfg: &DaemonConfig,
    steering: &SteeringHub,
) -> Result<()> {
    let max_steps = req.max_steps.unwrap_or(cfg.max_steps);
    let started = Instant::now();

    let overlay = desktop.begin_overlay(&req.task);
    let outcome = match grounder {
        Some(g) => {
            let fallback = if g.base_url() == model.base_url() && g.name() == model.name() {
                None
            } else {
                Some(model)
            };
            let opts = PlanLoopOptions {
                max_steps,
                keep_images: cfg.keep_images,
                max_images: cfg.max_images,
                think: cfg.think,
                aim_pause: cfg.aim_pause,
                allow_shell: cfg.allow_shell,
                reflect_every: cfg.reflect_every,
                shell_timeout: Duration::from_secs(20),
                confirm: cfg.confirm,
                wait_after_confirm: cfg.wait_after_confirm,
                trace: req.trace,
            };
            plan_loop::run(
                &req.task,
                desktop,
                frames,
                model,
                g,
                fallback,
                planner,
                &overlay,
                &opts,
                Some(steering),
            )
        }
        None => {
            let opts = agent::Options {
                max_steps,
                keep_images: cfg.keep_images,
                max_images: cfg.max_images,
                think: cfg.think,
                compact_tools: cfg.compact_tools,
                confirm: cfg.confirm,
                wait_after_confirm: cfg.wait_after_confirm,
                trace: req.trace,
            };
            agent::run(&req.task, desktop, frames, model, planner, &overlay, &opts, Some(steering))
        }
    };

    let (ok, text) = match outcome {
        Ok(Outcome::Answered(text)) => {
            overlay.end(true, &text);
            (true, text)
        }
        Ok(Outcome::StepLimit) => {
            let text = format!("stopped after {max_steps} steps without an answer");
            overlay.end(false, &text);
            (false, text)
        }
        Ok(Outcome::Stopped(why)) => {
            let text = format!("stopped: {why}");
            overlay.end(false, &text);
            (false, text)
        }
        Err(e) => {
            let text = format!("{e:#}");
            overlay.end(false, &text);
            (false, text)
        }
    };

    write_reply(&mut stream, ok, text, started.elapsed().as_millis() as u64)
}

fn send_request(socket_path: &Path, req: &DaemonRequest) -> Result<DaemonReply> {
    let mut stream = UnixStream::connect(socket_path).with_context(|| {
        format!("cannot connect to daemon at {}; start it with `openskydive daemon`", socket_path.display())
    })?;
    writeln!(stream, "{}", serde_json::to_string(req)?)?;
    stream.flush()?;

    let mut line = String::new();
    BufReader::new(&stream)
        .read_line(&mut line)
        .context("cannot read reply from daemon")?;
    serde_json::from_str(line.trim()).context("invalid reply from daemon")
}

pub fn send(
    socket_path: &Path,
    task: &str,
    max_steps: Option<u32>,
    trace: Option<PathBuf>,
    steer_if_busy: bool,
) -> Result<()> {
    let req = DaemonRequest {
        kind: "run".into(),
        task: task.to_string(),
        steer_if_busy,
        start_if_idle: false,
        max_steps,
        trace,
    };
    let reply = send_request(socket_path, &req)?;
    if reply.ok {
        println!("{}", reply.text);
        eprintln!("done in {} ms", reply.elapsed_ms);
        Ok(())
    } else {
        bail!("{} ({} ms)", reply.text, reply.elapsed_ms);
    }
}

pub fn steer(socket_path: &Path, guidance: &str, start_if_idle: bool) -> Result<()> {
    let req = DaemonRequest {
        kind: "steer".into(),
        task: guidance.to_string(),
        steer_if_busy: false,
        start_if_idle,
        max_steps: None,
        trace: None,
    };
    let reply = send_request(socket_path, &req)?;
    if reply.ok {
        println!("{}", reply.text);
        Ok(())
    } else {
        bail!("{}", reply.text);
    }
}

#[allow(dead_code)]
pub fn stop(socket_path: &Path) -> Result<()> {
    let req = DaemonRequest {
        kind: "stop".into(),
        task: String::new(),
        steer_if_busy: false,
        start_if_idle: false,
        max_steps: None,
        trace: None,
    };
    let reply = send_request(socket_path, &req)?;
    if reply.ok {
        println!("{}", reply.text);
        Ok(())
    } else {
        bail!("{}", reply.text);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_default_socket_paths() {
        // Test only when XDG_RUNTIME_DIR is available or set locally for the assertion.
        let dir = PathBuf::from("/tmp/openskydive-test-rt");
        unsafe { std::env::set_var("XDG_RUNTIME_DIR", &dir) };
        assert_eq!(default_socket_path(true).unwrap(), dir.join("openskydive-live.sock"));
        unsafe { std::env::remove_var("OPENSKYDIVE_TEST_NAME") };
        assert_eq!(
            default_socket_path(false).unwrap(),
            dir.join("openskydive-test").join("openskydive.sock")
        );
    }

    #[test]
    fn roundtrips_request_and_reply_json_over_unix_socket() {
        let dir = std::env::temp_dir().join(format!("openskydive-sock-test-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let sock = dir.join("test.sock");
        let _ = fs::remove_file(&sock);

        let listener = UnixListener::bind(&sock).unwrap();
        let handle = std::thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            let mut line = String::new();
            BufReader::new(&conn).read_line(&mut line).unwrap();
            let req: DaemonRequest = serde_json::from_str(line.trim()).unwrap();
            assert_eq!(req.task, "Click Save");
            assert_eq!(req.max_steps, Some(5));
            let reply = DaemonReply { ok: true, text: "Saved".into(), elapsed_ms: 240 };
            writeln!(conn, "{}", serde_json::to_string(&reply).unwrap()).unwrap();
        });

        send(&sock, "Click Save", Some(5), None, false).unwrap();
        handle.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn steering_hub_queues_only_while_active() {
        let hub = SteeringHub::new();
        assert!(!hub.is_active());
        assert!(!hub.push("ignored".into()));
        assert!(!hub.request_stop());

        hub.start_task();
        assert!(hub.is_active());
        assert!(hub.push("first".into()));
        assert!(hub.push("second".into()));
        assert!(hub.has_pending());
        assert_eq!(hub.drain(), vec!["first".to_string(), "second".to_string()]);
        assert!(!hub.has_pending());
        assert!(hub.request_stop());
        assert!(hub.is_stop_requested());

        hub.finish_task();
        assert!(!hub.is_active());
        assert!(!hub.is_stop_requested());
        assert!(!hub.push("after".into()));
    }

    #[test]
    fn roundtrips_steer_and_stop_requests_over_unix_socket() {
        let dir = std::env::temp_dir().join(format!("openskydive-steer-test-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let sock = dir.join("steer.sock");
        let _ = fs::remove_file(&sock);

        let listener = UnixListener::bind(&sock).unwrap();
        let handle = std::thread::spawn(move || {
            for expected_kind in ["steer", "stop"] {
                let (mut conn, _) = listener.accept().unwrap();
                let mut line = String::new();
                BufReader::new(&conn).read_line(&mut line).unwrap();
                let req: DaemonRequest = serde_json::from_str(line.trim()).unwrap();
                assert_eq!(req.kind, expected_kind);
                let reply = DaemonReply { ok: true, text: expected_kind.into(), elapsed_ms: 0 };
                writeln!(conn, "{}", serde_json::to_string(&reply).unwrap()).unwrap();
            }
        });

        steer(&sock, "click Cancel instead", true).unwrap();
        stop(&sock).unwrap();
        handle.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }
}
