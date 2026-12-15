//! The desktop the agent works on.
//!
//! One Mutter remote-desktop session carries both halves: a screen-cast stream
//! for looking (a PipeWire node) and input injection for acting. This is the
//! D-Bus API GNOME's own remote desktop uses, so it needs GNOME on Wayland.
//! While a session is open GNOME shows its orange sharing indicator, and
//! stopping the sharing there ends the session.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use futures_lite::StreamExt;
use zbus::{Connection, OwnedObjectPath, OwnedVariant, Variant, proxy};

use crate::keys;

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
    #[zbus(property)]
    fn session_id(&self) -> zbus::Result<String>;
    /// Mutter ended the session, for example because the user stopped the sharing.
    #[zbus(signal)]
    fn closed(&self) -> zbus::Result<()>;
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

/// Keysym of the left Shift key.
const SHIFT: u32 = 0xffe1;

/// Which desktop to connect to.
#[derive(Clone, Debug)]
pub enum Target {
    /// The hidden desktop started by `harness/test-desktop.sh`.
    Test,
    /// The desktop the user is sitting at.
    Live,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Button {
    Left,
    Right,
}

impl Button {
    /// Linux input event code.
    fn code(self) -> i32 {
        match self {
            Button::Left => 0x110,
            Button::Right => 0x111,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Direction {
    Up,
    Down,
    Left,
    Right,
}

/// An open session on one monitor of a desktop.
pub struct Desktop {
    session: RemoteSessionProxy<'static>,
    stream_path: String,
    /// PipeWire node that carries the monitor's frames.
    pub node_id: u32,
    /// Size of the monitor in pixels. Pointer coordinates use this space.
    pub width: u32,
    pub height: u32,
    closed: Arc<AtomicBool>,
    primed: AtomicBool,
    // Mutter closes the session when this connection goes away.
    conn: Connection,
}

/// Address of the test desktop's private D-Bus session. OPENSKYDIVE_TEST_NAME
/// picks another instance than the default, as in `harness/test-desktop.sh`.
pub fn test_bus_address() -> Result<String> {
    let runtime = std::env::var("XDG_RUNTIME_DIR").context("XDG_RUNTIME_DIR is not set")?;
    let name = std::env::var("OPENSKYDIVE_TEST_NAME").unwrap_or_else(|_| "openskydive-test".into());
    Ok(format!("unix:path={runtime}/{name}/bus"))
}

impl Desktop {
    /// Open a session on the primary monitor and start its screen-cast stream.
    pub fn open(target: Target) -> Result<Self> {
        // Opening waits for a signal from Mutter. Do it on a helper thread so
        // a desktop that never answers becomes an error instead of a hang.
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let _ = tx.send(zbus::block_on(open(target)));
        });
        rx.recv_timeout(Duration::from_secs(10))
            .map_err(|_| anyhow!("the desktop did not answer within 10 seconds"))?
    }

    /// The D-Bus connection to this desktop's session bus.
    pub fn connection(&self) -> &Connection {
        &self.conn
    }

    /// Apps lose the first event that comes from a session's new virtual mouse
    /// and from its new virtual keyboard (seen on GNOME 48). Before the first
    /// real input, spend a harmless one on each: a pointer move of zero and a
    /// tap on Shift. Done lazily so that only looking never sends any input.
    fn prime(&self) -> Result<()> {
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
        pause(30);
        for i in 0..count {
            if i > 0 {
                pause(80);
            }
            zbus::block_on(self.session.notify_pointer_button(button.code(), true))?;
            pause(40);
            zbus::block_on(self.session.notify_pointer_button(button.code(), false))?;
        }
        Ok(())
    }

    /// Type text at the keyboard focus, one key press per character.
    pub fn type_text(&self, text: &str) -> Result<()> {
        self.prime()?;
        for c in text.chars() {
            let sym = keys::keysym_for_char(c);
            zbus::block_on(self.session.notify_keyboard_keysym(sym, true))?;
            zbus::block_on(self.session.notify_keyboard_keysym(sym, false))?;
            pause(8);
        }
        Ok(())
    }

    /// Press a key or a shortcut such as "Enter" or "ctrl+s".
    pub fn press_key(&self, combo: &str) -> Result<()> {
        let syms = keys::parse_combo(combo)?;
        self.prime()?;
        for sym in &syms {
            zbus::block_on(self.session.notify_keyboard_keysym(*sym, true))?;
            pause(15);
        }
        for sym in syms.iter().rev() {
            zbus::block_on(self.session.notify_keyboard_keysym(*sym, false))?;
            pause(15);
        }
        Ok(())
    }

    /// Scroll the wheel `steps` notches at a pixel position.
    pub fn scroll(&self, x: f64, y: f64, direction: Direction, steps: u32) -> Result<()> {
        self.pointer_move(x, y)?;
        pause(30);
        // Axis 0 is vertical, 1 is horizontal; positive is down or right.
        let (axis, sign) = match direction {
            Direction::Up => (0, -1),
            Direction::Down => (0, 1),
            Direction::Left => (1, -1),
            Direction::Right => (1, 1),
        };
        for _ in 0..steps {
            zbus::block_on(self.session.notify_pointer_axis_discrete(axis, sign))?;
            pause(20);
        }
        Ok(())
    }
}

impl Drop for Desktop {
    fn drop(&mut self) {
        let _ = zbus::block_on(self.session.stop());
    }
}

fn pause(ms: u64) {
    thread::sleep(Duration::from_millis(ms));
}

async fn open(target: Target) -> Result<Desktop> {
    let conn = match target {
        Target::Live => Connection::session().await.context("cannot reach the session bus")?,
        Target::Test => {
            let address = test_bus_address()?;
            zbus::connection::Builder::address(address.as_str())
                .build()
                .await
                .context("cannot reach the test desktop; start it with harness/test-desktop.sh start")?
        }
    };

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
    let stream_path = cast.record_monitor("", HashMap::from([("cursor-mode", Variant::from(1u32))])).await?;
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
    session.start().await?;
    let signal = added.next().await.ok_or_else(|| anyhow!("the screen-cast stream closed before it started"))?;
    let node_id = signal.args()?.node_id;

    let parameters = stream.parameters().await?;
    let size = parameters.get("size").ok_or_else(|| anyhow!("the stream did not report its size"))?;
    let (width, height) = <(i32, i32)>::try_from(size.try_clone()?).context("unexpected stream size format")?;

    Ok(Desktop {
        session,
        stream_path: stream_path.to_string(),
        node_id,
        width: width as u32,
        height: height as u32,
        closed,
        primed: AtomicBool::new(false),
        conn,
    })
}
