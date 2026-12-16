//! The desktop on GNOME.
//!
//! One Mutter remote-desktop session carries both halves: a screen-cast stream
//! for looking (a PipeWire node) and input injection for acting. This is the
//! D-Bus API GNOME's own remote desktop uses, so it needs GNOME on Wayland.
//! While a session is open GNOME shows its orange sharing indicator, and
//! stopping the sharing there ends the session.

use std::collections::HashMap;
use std::io::Write;
use std::os::fd::OwnedFd;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};
use futures_lite::StreamExt;
use zbus::{Connection, OwnedObjectPath, OwnedVariant, Variant, proxy};

use super::{Button, Direction, MonitorInfo, Target, should_paste};
use crate::keys;
use crate::overlay::{Overlay, StopWatcher};

#[proxy(
    interface = "org.gnome.Mutter.RemoteDesktop",
    default_service = "org.gnome.Mutter.RemoteDesktop",
    default_path = "/org/gnome/Mutter/RemoteDesktop"
)]
trait RemoteDesktop {
    fn create_session(&self) -> zbus::Result<OwnedObjectPath>;
}

#[proxy(
    interface = "org.gnome.Mutter.RemoteDesktop.Session",
    default_service = "org.gnome.Mutter.RemoteDesktop"
)]
trait RemoteSession {
    fn start(&self) -> zbus::Result<()>;
    fn stop(&self) -> zbus::Result<()>;
    fn notify_keyboard_keysym(&self, keysym: u32, pressed: bool) -> zbus::Result<()>;
    fn notify_pointer_button(&self, button: i32, pressed: bool) -> zbus::Result<()>;
    fn notify_pointer_axis_discrete(&self, axis: u32, steps: i32) -> zbus::Result<()>;
    fn notify_pointer_motion_absolute(&self, stream: &str, x: f64, y: f64) -> zbus::Result<()>;
    fn notify_pointer_motion_relative(&self, dx: f64, dy: f64) -> zbus::Result<()>;
    fn enable_clipboard(&self, options: HashMap<&str, Variant<'_>>) -> zbus::Result<()>;
    fn set_selection(&self, options: HashMap<&str, Variant<'_>>) -> zbus::Result<()>;
    fn selection_write(&self, serial: u32) -> zbus::Result<zbus::OwnedFd>;
    fn selection_write_done(&self, serial: u32, success: bool) -> zbus::Result<()>;
    #[zbus(property)]
    fn session_id(&self) -> zbus::Result<String>;
    /// Mutter ended the session, for example because the user stopped the sharing.
    #[zbus(signal)]
    fn closed(&self) -> zbus::Result<()>;
    #[zbus(signal)]
    fn selection_transfer(&self, mime_type: String, serial: u32) -> zbus::Result<()>;
}

#[proxy(
    interface = "org.gnome.Mutter.ScreenCast",
    default_service = "org.gnome.Mutter.ScreenCast",
    default_path = "/org/gnome/Mutter/ScreenCast"
)]
trait ScreenCast {
    fn create_session(&self, properties: HashMap<&str, Variant<'_>>) -> zbus::Result<OwnedObjectPath>;
}

#[proxy(
    interface = "org.gnome.Mutter.ScreenCast.Session",
    default_service = "org.gnome.Mutter.ScreenCast"
)]
trait ScreenCastSession {
    fn record_monitor(&self, connector: &str, properties: HashMap<&str, Variant<'_>>) -> zbus::Result<OwnedObjectPath>;
}

#[proxy(
    interface = "org.gnome.Mutter.ScreenCast.Stream",
    default_service = "org.gnome.Mutter.ScreenCast"
)]
trait ScreenCastStream {
    #[zbus(signal, name = "PipeWireStreamAdded")]
    fn pipewire_stream_added(&self, node_id: u32) -> zbus::Result<()>;
    #[zbus(property)]
    fn parameters(&self) -> zbus::Result<HashMap<String, OwnedVariant>>;
}

type MonitorSpec = (String, String, String, String);
type ModeInfo = (String, i32, i32, f64, f64, Vec<f64>, HashMap<String, OwnedVariant>);
type RawMonitor = (MonitorSpec, Vec<ModeInfo>, HashMap<String, OwnedVariant>);
type LogicalMonitor = (i32, i32, f64, u32, bool, Vec<MonitorSpec>, HashMap<String, OwnedVariant>);
type DisplayState = (u32, Vec<RawMonitor>, Vec<LogicalMonitor>, HashMap<String, OwnedVariant>);

#[proxy(
    interface = "org.gnome.Mutter.DisplayConfig",
    default_service = "org.gnome.Mutter.DisplayConfig",
    default_path = "/org/gnome/Mutter/DisplayConfig"
)]
trait DisplayConfig {
    fn get_current_state(&self) -> zbus::Result<DisplayState>;
}

/// Keysym of the left Shift key.
const SHIFT: u32 = 0xffe1;

#[derive(Default)]
struct ClipboardState {
    payload: Option<Vec<u8>>,
    transfers: u64,
}

/// An open session on one monitor of a desktop.
pub struct Desktop {
    target: Target,
    session: RemoteSessionProxy<'static>,
    stream_path: String,
    /// PipeWire node that carries the monitor's frames.
    pub node_id: u32,
    /// Size of the monitor in pixels. Pointer coordinates use this space.
    pub width: u32,
    pub height: u32,
    closed: Arc<AtomicBool>,
    primed: AtomicBool,
    clipboard_enabled: bool,
    clipboard: Arc<(Mutex<ClipboardState>, Condvar)>,
    stop_watcher: OnceLock<StopWatcher>,
    // Mutter closes the session when this connection goes away.
    conn: Connection,
}

/// Address of the test desktop's private D-Bus session. OPENSKYDIVE_TEST_NAME
/// picks another instance than the default, as in `harness/test-desktop.sh`.
fn test_bus_address() -> Result<String> {
    let runtime = std::env::var("XDG_RUNTIME_DIR").context("XDG_RUNTIME_DIR is not set")?;
    let name = std::env::var("OPENSKYDIVE_TEST_NAME").unwrap_or_else(|_| "openskydive-test".into());
    Ok(format!("unix:path={runtime}/{name}/bus"))
}

impl Desktop {
    /// Open a session on `monitor` (or primary monitor when `None`) and start its screen-cast stream.
    pub fn open(target: Target, monitor: Option<&str>) -> Result<Self> {
        let monitor = monitor.map(str::to_string);
        // Opening waits for a signal from Mutter. Do it on a helper thread so
        // a desktop that never answers becomes an error instead of a hang.
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let _ = tx.send(zbus::block_on(open(target, monitor)));
        });
        rx.recv_timeout(Duration::from_secs(10))
            .map_err(|_| anyhow!("the desktop did not answer within 10 seconds"))?
    }

    /// Open an on-screen overlay session bound to a cached StopRequested signal watcher.
    pub fn begin_overlay(&self, task: &str) -> Overlay {
        let watcher = self.stop_watcher.get_or_init(|| StopWatcher::start(&self.conn));
        Overlay::begin_with_watcher(&self.conn, task, watcher)
    }

    /// Whether this session controls the test desktop or live desktop.
    pub fn target(&self) -> &Target {
        &self.target
    }

    /// The D-Bus connection to this desktop's session bus.
    #[allow(dead_code)]
    pub fn connection(&self) -> &Connection {
        &self.conn
    }

    /// Apps lose the first event that comes from a session's new virtual mouse
    /// and from its new virtual keyboard (seen on GNOME 48). Before the first
    /// real input, spend a harmless one on each: a pointer move of zero and a
    /// tap on Shift. Done lazily so that only looking never sends any input.
    pub fn prime(&self) -> Result<()> {
        if self.primed.swap(true, Ordering::Relaxed) {
            return Ok(());
        }
        zbus::block_on(self.session.notify_pointer_motion_relative(0.0, 0.0))?;
        zbus::block_on(self.session.notify_keyboard_keysym(SHIFT, true))?;
        zbus::block_on(self.session.notify_keyboard_keysym(SHIFT, false))?;
        pause(100);
        Ok(())
    }

    /// True once the desktop has ended the session. The user does this by
    /// clicking GNOME's orange sharing indicator; nothing can be injected after it.
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Relaxed)
    }

    pub fn pointer_move(&self, x: f64, y: f64) -> Result<()> {
        self.prime()?;
        zbus::block_on(self.session.notify_pointer_motion_absolute(&self.stream_path, x, y))?;
        Ok(())
    }

    /// Click at a pixel position, `count` times (2 for a double click).
    pub fn click(&self, x: f64, y: f64, button: Button, count: u32) -> Result<()> {
        self.pointer_move(x, y)?;
        pause(5);
        for i in 0..count {
            if i > 0 {
                pause(45);
            }
            zbus::block_on(self.session.notify_pointer_button(button_code(button), true))?;
            pause(8);
            zbus::block_on(self.session.notify_pointer_button(button_code(button), false))?;
        }
        Ok(())
    }

    /// Type text at the keyboard focus, pasting long or non-ASCII strings via Mutter's clipboard.
    pub fn type_text(&self, text: &str) -> Result<()> {
        if should_paste(text) && self.paste_text(text)? {
            return Ok(());
        }
        self.type_keysym(text)
    }

    fn type_keysym(&self, text: &str) -> Result<()> {
        self.prime()?;
        for c in text.chars() {
            let sym = keys::keysym_for_char(c);
            zbus::block_on(self.session.notify_keyboard_keysym(sym, true))?;
            zbus::block_on(self.session.notify_keyboard_keysym(sym, false))?;
            pause(3);
        }
        Ok(())
    }

    fn paste_text(&self, text: &str) -> Result<bool> {
        if !self.clipboard_enabled {
            return Ok(false);
        }
        self.prime()?;
        {
            let mut guard = self.clipboard.0.lock().unwrap();
            guard.payload = Some(text.as_bytes().to_vec());
        }
        let mimes = vec!["text/plain;charset=utf-8", "text/plain", "UTF8_STRING"];
        if zbus::block_on(
            self.session
                .set_selection(HashMap::from([("mime-types", Variant::from(mimes))])),
        )
        .is_err()
        {
            return Ok(false);
        }
        // Let GNOME Shell's clipboard watcher finish its eager serial=1 read.
        pause(15);
        let before_paste = self.clipboard.0.lock().unwrap().transfers;
        self.press_key("ctrl+v")?;
        let deadline = Instant::now() + Duration::from_millis(120);
        let mut guard = self.clipboard.0.lock().unwrap();
        while guard.transfers == before_paste {
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            let (next_guard, res) = self.clipboard.1.wait_timeout(guard, rem).unwrap();
            guard = next_guard;
            if res.timed_out() {
                break;
            }
        }
        drop(guard);
        pause(15);
        Ok(true)
    }

    /// Press a key or a shortcut such as "Enter" or "ctrl+s".
    pub fn press_key(&self, combo: &str) -> Result<()> {
        let syms = keys::parse_combo(combo)?;
        self.prime()?;
        for sym in &syms {
            zbus::block_on(self.session.notify_keyboard_keysym(*sym, true))?;
            pause(10);
        }
        for sym in syms.iter().rev() {
            zbus::block_on(self.session.notify_keyboard_keysym(*sym, false))?;
            pause(10);
        }
        Ok(())
    }

    /// Scroll the wheel `steps` notches at a pixel position.
    pub fn scroll(&self, x: f64, y: f64, direction: Direction, steps: u32) -> Result<()> {
        self.pointer_move(x, y)?;
        pause(15);
        // Axis 0 is vertical, 1 is horizontal; positive is down or right.
        let (axis, sign) = match direction {
            Direction::Up => (0, -1),
            Direction::Down => (0, 1),
            Direction::Left => (1, -1),
            Direction::Right => (1, 1),
        };
        for _ in 0..steps {
            zbus::block_on(self.session.notify_pointer_axis_discrete(axis, sign))?;
            pause(12);
        }
        Ok(())
    }
}

impl Drop for Desktop {
    fn drop(&mut self) {
        let _ = zbus::block_on(self.session.stop());
    }
}

/// Linux input event code of a mouse button.
fn button_code(button: Button) -> i32 {
    match button {
        Button::Left => 0x110,
        Button::Right => 0x111,
    }
}

fn pause(ms: u64) {
    thread::sleep(Duration::from_millis(ms));
}

async fn connect_bus(target: Target) -> Result<Connection> {
    match target {
        Target::Live => Connection::session().await.context("cannot reach the session bus"),
        Target::Test => {
            let address = test_bus_address()?;
            zbus::connection::Builder::address(address.as_str())
                .build()
                .await
                .context("cannot reach the test desktop; start it with harness/test-desktop.sh start")
        }
    }
}

/// Query Mutter's active monitors without starting a screen-cast or sharing indicator.
pub fn list_monitors(target: Target) -> Result<Vec<MonitorInfo>> {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let _ = tx.send(zbus::block_on(list_monitors_async(target)));
    });
    rx.recv_timeout(Duration::from_secs(10))
        .map_err(|_| anyhow!("the desktop did not answer within 10 seconds"))?
}

async fn list_monitors_async(target: Target) -> Result<Vec<MonitorInfo>> {
    let conn = connect_bus(target).await?;
    let (_, raw_monitors, logical_monitors, _) = DisplayConfigProxy::new(&conn)
        .await?
        .get_current_state()
        .await
        .context("cannot query Mutter DisplayConfig; this needs GNOME on Wayland")?;

    let mut logical_by_conn: HashMap<String, (i32, i32, f64, bool)> = HashMap::new();
    for (x, y, scale, _transform, primary, specs, _props) in logical_monitors {
        for (conn_name, _, _, _) in specs {
            logical_by_conn.insert(conn_name, (x, y, scale, primary));
        }
    }

    let mut out = Vec::new();
    for ((connector, vendor, product, _serial), modes, _props) in raw_monitors {
        let cur_mode = modes
            .iter()
            .find(|(_, _, _, _, _, _, mprops)| {
                mprops
                    .get("is-current")
                    .and_then(|v| v.try_clone().ok())
                    .and_then(|v| bool::try_from(v).ok())
                    == Some(true)
            })
            .or_else(|| modes.first());
        let (width, height, refresh_hz) = cur_mode
            .map(|(_, w, h, hz, _, _, _)| (*w, *h, *hz))
            .unwrap_or((0, 0, 0.0));
        let (x, y, scale, primary) = logical_by_conn
            .get(&connector)
            .copied()
            .unwrap_or((0, 0, 1.0, false));
        out.push(MonitorInfo {
            connector,
            vendor,
            product,
            width,
            height,
            refresh_hz,
            x,
            y,
            scale,
            primary,
        });
    }
    out.sort_by(|a, b| b.primary.cmp(&a.primary).then_with(|| a.connector.cmp(&b.connector)));
    Ok(out)
}

async fn open(target: Target, monitor: Option<String>) -> Result<Desktop> {
    let conn = connect_bus(target.clone()).await?;

    let session_path = RemoteDesktopProxy::new(&conn)
        .await?
        .create_session()
        .await
        .context("Mutter refused a remote-desktop session; this needs GNOME on Wayland")?;
    let session = RemoteSessionProxy::builder(&conn).path(session_path).build().await?;
    let session_id = session.session_id().await?;

    // A screen-cast session tied to the remote-desktop session shares its
    // lifetime, and its stream gives absolute pointer positions a meaning.
    let cast_path = ScreenCastProxy::new(&conn)
        .await?
        .create_session(HashMap::from([("remote-desktop-session-id", Variant::from(session_id))]))
        .await?;
    let cast = ScreenCastSessionProxy::builder(&conn).path(cast_path).build().await?;
    // "" is the primary monitor. cursor-mode 1 draws the pointer into the frames.
    let connector = monitor.as_deref().unwrap_or("").trim();
    let stream_path = cast
        .record_monitor(connector, HashMap::from([("cursor-mode", Variant::from(1u32))]))
        .await
        .with_context(|| {
            format!("cannot record monitor {connector:?}; run `openskydive monitors` to list available connectors")
        })?;
    let stream = ScreenCastStreamProxy::builder(&conn).path(stream_path.clone()).build().await?;

    let mut added = stream.receive_pipewire_stream_added().await?;
    // Watch for the desktop ending the session, on a thread of its own.
    let closed = Arc::new(AtomicBool::new(false));
    let mut closed_signal = session.receive_closed().await?;
    let flag = Arc::clone(&closed);
    thread::spawn(move || {
        zbus::block_on(closed_signal.next());
        flag.store(true, Ordering::Relaxed);
    });
    let mut clipboard_enabled = session.enable_clipboard(HashMap::new()).await.is_ok();
    let clipboard = Arc::new((Mutex::new(ClipboardState::default()), Condvar::new()));
    if clipboard_enabled {
        match session.receive_selection_transfer().await {
            Ok(mut transfers) => {
                let sess = session.clone();
                let state = Arc::clone(&clipboard);
                thread::spawn(move || {
                    zbus::block_on(async move {
                        while let Some(sig) = transfers.next().await {
                            let Ok(args) = sig.args() else { continue };
                            let payload = state.0.lock().unwrap().payload.clone();
                            let ok = match payload {
                                Some(data) => match sess.selection_write(args.serial).await {
                                    Ok(fd) => {
                                        let std_fd: OwnedFd = fd.into();
                                        let mut file = std::fs::File::from(std_fd);
                                        let res = file.write_all(&data).is_ok() && file.flush().is_ok();
                                        drop(file);
                                        res
                                    }
                                    Err(_) => false,
                                },
                                None => false,
                            };
                            let _ = sess.selection_write_done(args.serial, ok).await;
                            if ok {
                                let mut guard = state.0.lock().unwrap();
                                guard.transfers += 1;
                                state.1.notify_all();
                            }
                        }
                    });
                });
            }
            Err(_) => clipboard_enabled = false,
        }
    }

    session.start().await?;
    let signal = added.next().await.ok_or_else(|| anyhow!("the screen-cast stream closed before it started"))?;
    let node_id = signal.args()?.node_id;

    let parameters = stream.parameters().await?;
    let size = parameters.get("size").ok_or_else(|| anyhow!("the stream did not report its size"))?;
    let (width, height) = <(i32, i32)>::try_from(size.try_clone()?).context("unexpected stream size format")?;

    Ok(Desktop {
        target,
        session,
        stream_path: stream_path.to_string(),
        node_id,
        width: width as u32,
        height: height as u32,
        closed,
        primed: AtomicBool::new(false),
        clipboard_enabled,
        clipboard,
        stop_watcher: OnceLock::new(),
        conn,
    })
}
