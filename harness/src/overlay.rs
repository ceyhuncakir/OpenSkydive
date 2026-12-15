//! The on-screen layer: the OpenSkydive GNOME Shell extension, reached over D-Bus.
//!
//! The extension shows what the harness is doing and where it will click, and
//! it decides whether the harness may act: it pauses the run as soon as the
//! user touches the mouse or keyboard and stops it on request. Without the
//! extension every call here does nothing and the harness may always act.

use std::thread;
use std::time::Duration;

use zbus::{Connection, proxy};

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
}

/// The extension's answer to "may I act now?", after any pause has ended.
#[derive(Debug, PartialEq)]
pub enum Permission {
    Go,
    /// The user took over and then pressed Resume. The screen may have changed
    /// in between, so the action that was about to happen is out of date.
    GoAfterPause,
    Stop,
}

pub struct Overlay {
    api: Option<OverlayApiProxy<'static>>,
}

impl Overlay {
    /// Tell the extension a run starts. If it does not answer, there is no layer.
    pub fn begin(conn: &Connection, task: &str) -> Self {
        let api = zbus::block_on(async {
            let api = OverlayApiProxy::new(conn).await.ok()?;
            api.begin(task).await.ok()?;
            Some(api)
        });
        Self { api }
    }

    pub fn is_present(&self) -> bool {
        self.api.is_some()
    }

    /// One line about what is happening. Best effort.
    pub fn status(&self, text: &str) {
        if let Some(api) = &self.api {
            let _ = zbus::block_on(api.status(text));
        }
    }

    /// Show where the next click lands, as fractions of the monitor, and leave
    /// it up long enough to be seen.
    pub fn aim(&self, x: f64, y: f64) {
        if let Some(api) = &self.api {
            if zbus::block_on(api.aim(x, y)).is_ok() {
                thread::sleep(Duration::from_millis(450));
            }
        }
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

    /// The run is over.
    pub fn end(&self, ok: bool, text: &str) {
        if let Some(api) = &self.api {
            let _ = zbus::block_on(api.end(ok, text));
        }
    }
}
