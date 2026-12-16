//! The on-screen layer on GNOME: the OpenSkydive Shell extension, reached over D-Bus.
//!
//! The extension shows what the harness is doing and where it will click, and
//! it decides whether the harness may act: it pauses the run as soon as the
//! user touches the mouse or keyboard and stops it on request. Without the
//! extension every call here does nothing and the harness may always act.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use futures_lite::StreamExt;
use zbus::{Connection, proxy};

use super::Permission;

#[proxy(
    interface = "dev.openskydive.Overlay",
    default_service = "org.gnome.Shell",
    default_path = "/dev/openskydive/Overlay"
)]
trait OverlayApi {
    fn begin(&self, task: &str) -> zbus::Result<()>;
    fn status(&self, text: &str) -> zbus::Result<()>;
    fn aim(&self, x: f64, y: f64) -> zbus::Result<()>;
    fn may_act(&self) -> zbus::Result<String>;
    fn acted(&self) -> zbus::Result<()>;
    fn end(&self, ok: bool, text: &str) -> zbus::Result<()>;
    fn annotate(&self, x: f64, y: f64, label: &str, duration_ms: u32) -> zbus::Result<()>;
    fn clear_annotations(&self) -> zbus::Result<()>;
    #[zbus(signal)]
    fn stop_requested(&self) -> zbus::Result<()>;
}

pub struct StopWatcher {
    stopped: Arc<AtomicBool>,
}

impl StopWatcher {
    pub fn start(conn: &Connection) -> Self {
        let stopped = Arc::new(AtomicBool::new(false));
        let stream = zbus::block_on(async {
            let api = OverlayApiProxy::new(conn).await.ok()?;
            api.receive_stop_requested().await.ok()
        });
        if let Some(mut stream) = stream {
            let flag = Arc::clone(&stopped);
            thread::spawn(move || {
                zbus::block_on(async {
                    while stream.next().await.is_some() {
                        flag.store(true, Ordering::Relaxed);
                    }
                });
            });
        }
        Self { stopped }
    }

    pub fn reset(&self) {
        self.stopped.store(false, Ordering::Relaxed);
    }
}

pub struct Overlay {
    api: Option<OverlayApiProxy<'static>>,
    stopped: Arc<AtomicBool>,
}

impl Overlay {
    /// Tell the extension a run starts. If it does not answer, there is no layer.
    pub fn begin_with_watcher(conn: &Connection, task: &str, watcher: &StopWatcher) -> Self {
        watcher.reset();
        let api = zbus::block_on(async {
            let api = OverlayApiProxy::new(conn).await.ok()?;
            api.begin(task).await.ok()?;
            Some(api)
        });
        Self {
            api,
            stopped: Arc::clone(&watcher.stopped),
        }
    }

    pub fn is_present(&self) -> bool {
        self.api.is_some()
    }

    pub fn is_stopped(&self) -> bool {
        self.api.is_some() && self.stopped.load(Ordering::Relaxed)
    }

    /// One line about what is happening. Best effort.
    pub fn status(&self, text: &str) {
        if let Some(api) = &self.api {
            let _ = zbus::block_on(api.status(text));
        }
    }

    /// Show where the next click lands, as fractions of the monitor, and pause for `pause`.
    pub fn aim_for(&self, x: f64, y: f64, pause: Duration) {
        if let Some(api) = &self.api {
            if zbus::block_on(api.aim(x, y)).is_ok() && !pause.is_zero() {
                thread::sleep(pause);
            }
        }
    }

    /// Show where the next click lands, as fractions of the monitor, and leave
    /// it up long enough to be seen.
    pub fn aim(&self, x: f64, y: f64) {
        self.aim_for(x, y, Duration::from_millis(150));
    }

    /// Ask before an action. Blocks while the run is paused.
    ///
    /// After `Go` the extension treats input on the desktop as ours until
    /// [`Overlay::acted`] is called.
    pub fn permission(&self) -> Permission {
        let Some(api) = &self.api else { return Permission::Go };
        let mut was_paused = false;
        loop {
            match zbus::block_on(api.may_act()).as_deref() {
                Ok("go") if was_paused => return Permission::GoAfterPause,
                Ok("go") => return Permission::Go,
                Ok("paused") => {
                    was_paused = true;
                    thread::sleep(Duration::from_millis(200));
                }
                // "stop", or the layer is gone: without it nothing guards the run.
                _ => return Permission::Stop,
            }
        }
    }

    /// The action is over; input on the desktop is the user's again.
    pub fn acted(&self) {
        if let Some(api) = &self.api {
            let _ = zbus::block_on(api.acted());
        }
    }

    /// Draw a non-blocking highlight and callout at `(x, y)` fractions of the monitor.
    pub fn annotate(&self, x: f64, y: f64, label: &str, duration_ms: u32) {
        if let Some(api) = &self.api {
            let _ = zbus::block_on(api.annotate(x, y, label, duration_ms));
        }
    }

    #[allow(dead_code)]
    pub fn clear_annotations(&self) {
        if let Some(api) = &self.api {
            let _ = zbus::block_on(api.clear_annotations());
        }
    }

    /// The run is over.
    pub fn end(&self, ok: bool, text: &str) {
        if let Some(api) = &self.api {
            let _ = zbus::block_on(api.end(ok, text));
        }
    }
}
