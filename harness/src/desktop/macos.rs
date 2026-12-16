//! The desktop on macOS.
//!
//! Looking is ScreenCaptureKit's job (`capture/macos.rs`). Acting is done here, with
//! Quartz events: the same synthetic mouse and keyboard events that accessibility tools
//! post. macOS lets a program do that only after the user has allowed it under
//! Privacy & Security > Accessibility, for the terminal or app that runs the harness.
//!
//! Positions are in points, the unit pointer events use, not in Retina pixels.
//! There is no session to open and none that the desktop can end: the way to stop a
//! run is the on-screen layer, its shortcut, or Ctrl+C.

use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use anyhow::{Result, anyhow, bail};
use objc2_core_foundation::{CFRetained, CGPoint};
use objc2_core_graphics::{
    CGDirectDisplayID, CGDisplayBounds, CGEvent, CGEventField, CGEventFlags, CGEventSource,
    CGEventSourceStateID, CGEventTapLocation, CGEventType, CGGetActiveDisplayList, CGMainDisplayID,
    CGMouseButton, CGPreflightPostEventAccess, CGRequestPostEventAccess, CGScrollEventUnit,
};

use super::mac_keys;
use super::{Button, Direction, MonitorInfo, Target};
use crate::overlay::{DisplayRect, Overlay};

/// Written into every event the harness posts, so the on-screen layer can tell the
/// harness's input from yours. ("OSKY")
pub const EVENT_TAG: i64 = 0x4f53_4b59;

/// One monitor of the desktop you are sitting at.
pub struct Desktop {
    target: Target,
    /// The monitor's number in Quartz. ScreenCaptureKit finds it by this.
    pub display_id: CGDirectDisplayID,
    /// Where the monitor sits among all monitors, in points, origin top left.
    bounds: DisplayRect,
    /// Size of the monitor in points. Pointer coordinates use this space.
    pub width: u32,
    pub height: u32,
    source: Option<CFRetained<CGEventSource>>,
    may_post: AtomicBool,
}

impl Desktop {
    /// `monitor` is a display number from `openskydive --live monitors`; `None` is the main display.
    pub fn open(target: Target, monitor: Option<&str>) -> Result<Self> {
        let display_id = match monitor.map(str::trim).filter(|m| !m.is_empty()) {
            None => CGMainDisplayID(),
            Some(name) => {
                let wanted: CGDirectDisplayID = name.parse().map_err(|_| {
                    anyhow!("on macOS a monitor is named by its number; run `openskydive --live monitors` to list them")
                })?;
                if !active_displays()?.contains(&wanted) {
                    bail!("there is no monitor {wanted}; run `openskydive --live monitors` to list them");
                }
                wanted
            }
        };
        let rect = CGDisplayBounds(display_id);
        let bounds = DisplayRect {
            x: rect.origin.x,
            y: rect.origin.y,
            w: rect.size.width,
            h: rect.size.height,
        };
        if bounds.w < 1.0 || bounds.h < 1.0 {
            bail!("macOS reports no size for monitor {display_id}");
        }
        let source = CGEventSource::new(CGEventSourceStateID::HIDSystemState);
        if let Some(source) = &source {
            // By default macOS holds your own mouse and keys back for a quarter of a second
            // after a posted event. You must be able to take over at once.
            CGEventSource::set_local_events_suppression_interval(Some(source), 0.0);
        }
        Ok(Self {
            target,
            display_id,
            bounds,
            width: bounds.w.round() as u32,
            height: bounds.h.round() as u32,
            source,
            may_post: AtomicBool::new(false),
        })
    }

    /// Tell the on-screen layer a run starts on this monitor.
    pub fn begin_overlay(&self, task: &str) -> Overlay {
        Overlay::begin(task, self.bounds)
    }

    pub fn target(&self) -> &Target {
        &self.target
    }

    /// Before the first input: check that macOS lets this program post events at all.
    /// Only looking never gets here, so it never asks.
    pub fn prime(&self) -> Result<()> {
        if self.may_post.load(Ordering::Relaxed) {
            return Ok(());
        }
        if !CGPreflightPostEventAccess() {
            // Shows the system's own dialog the first time.
            CGRequestPostEventAccess();
            bail!(
                "macOS has not allowed this program to use the mouse and keyboard. Allow the terminal \
                 (or app) that runs openskydive under System Settings > Privacy & Security > \
                 Accessibility, then run it again."
            );
        }
        self.may_post.store(true, Ordering::Relaxed);
        Ok(())
    }

    /// macOS has no sharing session that the desktop could end.
    pub fn is_closed(&self) -> bool {
        false
    }

    /// Click at a position on the monitor, in points, `count` times (2 for a double click).
    pub fn click(&self, x: f64, y: f64, button: Button, count: u32) -> Result<()> {
        self.prime()?;
        let at = self.global(x, y);
        let (down, up, which) = match button {
            Button::Left => (CGEventType::LeftMouseDown, CGEventType::LeftMouseUp, CGMouseButton::Left),
            Button::Right => (CGEventType::RightMouseDown, CGEventType::RightMouseUp, CGMouseButton::Right),
        };
        self.mouse(CGEventType::MouseMoved, at, CGMouseButton::Left, 0)?;
        pause(8);
        for click in 1..=count.max(1) {
            if click > 1 {
                pause(45);
            }
            // The click state is what makes the second press a double click.
            self.mouse(down, at, which, click as i64)?;
            pause(8);
            self.mouse(up, at, which, click as i64)?;
        }
        Ok(())
    }

    /// Type text at the keyboard focus. Any character goes, whatever the keyboard layout:
    /// the text travels inside the key events as Unicode. Your clipboard is not touched.
    pub fn type_text(&self, text: &str) -> Result<()> {
        self.prime()?;
        let mut run = String::new();
        for c in text.chars() {
            match c {
                // Line breaks and tabs are keys, not text, to the apps that receive them.
                '\n' | '\t' => {
                    self.type_run(&run)?;
                    run.clear();
                    self.key(if c == '\n' { mac_keys::RETURN } else { mac_keys::TAB }, 0)?;
                }
                '\r' => {}
                _ => run.push(c),
            }
        }
        self.type_run(&run)
    }

    /// Press a key or a shortcut such as "Enter" or "cmd+s".
    pub fn press_key(&self, combo: &str) -> Result<()> {
        let (code, flags) = mac_keys::parse_combo(combo)?;
        self.prime()?;
        self.key(code, flags)
    }

    /// Scroll the wheel `steps` notches at a position on the monitor.
    pub fn scroll(&self, x: f64, y: f64, direction: Direction, steps: u32) -> Result<()> {
        self.prime()?;
        self.mouse(CGEventType::MouseMoved, self.global(x, y), CGMouseButton::Left, 0)?;
        pause(15);
        // Three lines a notch, as a wheel does. Positive is up, and left.
        let (vertical, horizontal) = match direction {
            Direction::Up => (3, 0),
            Direction::Down => (-3, 0),
            Direction::Left => (0, 3),
            Direction::Right => (0, -3),
        };
        for _ in 0..steps {
            let event =
                CGEvent::new_scroll_wheel_event2(self.source.as_deref(), CGScrollEventUnit::Line, 2, vertical, horizontal, 0)
                    .ok_or_else(|| anyhow!("macOS did not make a scroll event"))?;
            self.post(&event);
            pause(12);
        }
        Ok(())
    }

    /// A position on this monitor as a position among all monitors.
    fn global(&self, x: f64, y: f64) -> CGPoint {
        CGPoint::new(self.bounds.x + x, self.bounds.y + y)
    }

    fn post(&self, event: &CGEvent) {
        CGEvent::set_integer_value_field(Some(event), CGEventField::EventSourceUserData, EVENT_TAG);
        CGEvent::post(CGEventTapLocation::HIDEventTap, Some(event));
    }

    fn mouse(&self, kind: CGEventType, at: CGPoint, button: CGMouseButton, click: i64) -> Result<()> {
        let event = CGEvent::new_mouse_event(self.source.as_deref(), kind, at, button)
            .ok_or_else(|| anyhow!("macOS did not make a mouse event"))?;
        if click > 0 {
            CGEvent::set_integer_value_field(Some(&event), CGEventField::MouseEventClickState, click);
        }
        // Whatever modifier you happen to hold must not turn a click into a shift-click.
        CGEvent::set_flags(Some(&event), CGEventFlags(0));
        self.post(&event);
        Ok(())
    }

    fn key(&self, code: u16, flags: u64) -> Result<()> {
        for down in [true, false] {
            let event = CGEvent::new_keyboard_event(self.source.as_deref(), code, down)
                .ok_or_else(|| anyhow!("macOS did not make a key event"))?;
            CGEvent::set_flags(Some(&event), CGEventFlags(flags));
            self.post(&event);
            pause(10);
        }
        Ok(())
    }

    fn type_run(&self, run: &str) -> Result<()> {
        let units: Vec<u16> = run.encode_utf16().collect();
        let mut start = 0;
        while start < units.len() {
            // A key event carries at most 20 UTF-16 units. Never cut a surrogate pair in two.
            let mut end = (start + 20).min(units.len());
            if end < units.len() && (0xD800..0xDC00).contains(&units[end - 1]) {
                end -= 1;
            }
            let chunk = &units[start..end];
            for down in [true, false] {
                let event = CGEvent::new_keyboard_event(self.source.as_deref(), 0, down)
                    .ok_or_else(|| anyhow!("macOS did not make a key event"))?;
                CGEvent::set_flags(Some(&event), CGEventFlags(0));
                // SAFETY: `chunk` is a live slice of exactly `chunk.len()` UTF-16 units.
                unsafe { CGEvent::keyboard_set_unicode_string(Some(&event), chunk.len() as _, chunk.as_ptr()) };
                self.post(&event);
            }
            pause(4);
            start = end;
        }
        Ok(())
    }
}

fn pause(ms: u64) {
    thread::sleep(Duration::from_millis(ms));
}

fn active_displays() -> Result<Vec<CGDirectDisplayID>> {
    let mut ids = [0 as CGDirectDisplayID; 16];
    let mut count = 0u32;
    // SAFETY: the buffer holds 16 ids and macOS is told so.
    let error = unsafe { CGGetActiveDisplayList(ids.len() as u32, ids.as_mut_ptr(), &mut count) };
    if error.0 != 0 {
        bail!("macOS did not list the monitors (error {})", error.0);
    }
    Ok(ids[..(count as usize).min(ids.len())].to_vec())
}

/// The monitors, the main one first. A monitor's "connector" on macOS is its display number.
pub fn list_monitors(_target: Target) -> Result<Vec<MonitorInfo>> {
    let main = CGMainDisplayID();
    let mut out: Vec<MonitorInfo> = active_displays()?
        .into_iter()
        .map(|id| {
            let rect = CGDisplayBounds(id);
            MonitorInfo {
                connector: id.to_string(),
                vendor: String::new(),
                product: String::new(),
                width: rect.size.width.round() as i32,
                height: rect.size.height.round() as i32,
                refresh_hz: 0.0,
                x: rect.origin.x.round() as i32,
                y: rect.origin.y.round() as i32,
                scale: 1.0,
                primary: id == main,
            }
        })
        .collect();
    out.sort_by(|a, b| b.primary.cmp(&a.primary).then_with(|| a.connector.cmp(&b.connector)));
    Ok(out)
}
