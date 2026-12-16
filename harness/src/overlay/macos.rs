//! The on-screen layer on macOS, drawn by the harness itself.
//!
//! Two windows above everything else:
//!   - the canvas covers the monitor being worked on, lets every click through, and
//!     shows where the harness aims, what it points out, and a frame around the screen
//!     for as long as a task runs;
//!   - the bar, top centre, is the one part you can click: the status pill (click to
//!     stop), the pause notice with Resume and Stop, how a run ended, and the palette
//!     to type a task into.
//!
//! The screen capture leaves this program's windows out, so unlike on GNOME the model
//! never sees the layer and nothing here has to hide before the harness looks.
//!
//! "You touched something" comes from an event tap. The harness tags the events it
//! posts (`EVENT_TAG`); any other mouse or key event while a task runs is yours and
//! pauses it. The same tap gives the shortcut, ctrl+option+space: stop a run, or open
//! the palette when a daemon is there to take the task.
//!
//! AppKit wants the main thread. `run_app` keeps it and runs the harness's own work on
//! a second thread; that thread reaches the layer through `ui`, which hops to the main
//! thread. Pause and stop travel the other way through a few atomics.

use std::cell::RefCell;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::Result;
use dispatch2::DispatchQueue;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject, Sel};
use objc2::{DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, sel};
use objc2_app_kit::{
    NSApplication, NSApplicationActivationPolicy, NSBackingStoreType, NSBezierPath, NSColor, NSControl,
    NSControlTextEditingDelegate, NSEvent, NSFocusRingType, NSFont, NSFontAttributeName,
    NSForegroundColorAttributeName, NSPanel, NSResponder, NSTextField, NSTextFieldDelegate, NSTextView, NSView,
    NSWindow, NSWindowCollectionBehavior, NSWindowSharingType, NSWindowStyleMask,
};
use objc2_core_foundation::{CFMachPort, CFRunLoop, kCFRunLoopCommonModes};
use objc2_core_graphics::{
    CGDisplayBounds, CGEvent, CGEventField, CGEventTapLocation, CGEventTapOptions, CGEventTapPlacement,
    CGEventTapProxy, CGEventType, CGMainDisplayID,
};
use objc2_foundation::{NSMutableDictionary, NSObject, NSObjectProtocol, NSPoint, NSRect, NSSize, NSString, ns_string};

use super::Permission;
use crate::desktop::EVENT_TAG;

// ---- what both threads share -------------------------------------------------------

/// A task is running: input that is not the harness's own pauses it.
static RUNNING: AtomicBool = AtomicBool::new(false);
/// You took over. The harness waits at its next action until you press Resume.
static PAUSED: AtomicBool = AtomicBool::new(false);
/// Stop was asked for.
static STOP: AtomicBool = AtomicBool::new(false);
/// The harness is in the middle of an action of its own.
static ACTING: AtomicBool = AtomicBool::new(false);
/// Input before this moment does not count as yours: an action just ended, or you just pressed Resume.
static QUIET_UNTIL_MS: AtomicU64 = AtomicU64::new(0);
/// `run_app` has put the layer up.
static LAYER_UP: AtomicBool = AtomicBool::new(false);
/// The event tap, so that it can be switched back on when macOS switches it off.
static TAP: AtomicPtr<CFMachPort> = AtomicPtr::new(std::ptr::null_mut());
/// How the palette starts a task. Set by the daemon; without it there is no palette.
static TASK_STARTER: Mutex<Option<Box<dyn Fn(String) + Send>>> = Mutex::new(None);

const GRACE_AFTER_ACTION_MS: u64 = 250;
const GRACE_AFTER_RESUME_MS: u64 = 1500;

fn now_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

fn quiet_for(ms: u64) {
    QUIET_UNTIL_MS.store(now_ms() + ms, Ordering::Relaxed);
}

/// A monitor's place among all monitors, in points, origin top left: Quartz's way of counting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DisplayRect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

/// Whether this process has the layer on screen (and so has windows the capture should skip).
pub fn layer_is_up() -> bool {
    LAYER_UP.load(Ordering::Relaxed)
}

/// Let the layer's palette start tasks: `start` gets what was typed.
pub fn set_task_starter(start: impl Fn(String) + Send + 'static) {
    if let Ok(mut slot) = TASK_STARTER.lock() {
        *slot = Some(Box::new(start));
    }
}

fn has_task_starter() -> bool {
    TASK_STARTER.lock().map(|slot| slot.is_some()).unwrap_or(false)
}

// ---- the harness's handle ------------------------------------------------------------

pub struct Overlay {
    present: bool,
}

impl Overlay {
    /// A run starts on the monitor at `display`.
    pub(crate) fn begin(task: &str, display: DisplayRect) -> Self {
        let present = LAYER_UP.load(Ordering::Relaxed);
        STOP.store(false, Ordering::Relaxed);
        PAUSED.store(false, Ordering::Relaxed);
        ACTING.store(false, Ordering::Relaxed);
        quiet_for(GRACE_AFTER_ACTION_MS);
        RUNNING.store(present, Ordering::Relaxed);
        ui(Cmd::Begin { task: task.to_string(), display });
        Self { present }
    }

    pub fn is_present(&self) -> bool {
        self.present
    }

    pub fn is_stopped(&self) -> bool {
        self.present && STOP.load(Ordering::Relaxed)
    }

    /// One line about what is happening, in the user's words.
    pub fn status(&self, text: &str) {
        ui(Cmd::Status(text.to_string()));
    }

    /// Show where the next click lands, as fractions of the monitor, and pause for `pause`.
    pub fn aim_for(&self, x: f64, y: f64, pause: Duration) {
        if self.present {
            ui(Cmd::Aim { x, y });
            if !pause.is_zero() {
                thread::sleep(pause);
            }
        }
    }

    pub fn aim(&self, x: f64, y: f64) {
        self.aim_for(x, y, Duration::from_millis(150));
    }

    /// Ask before an action. Blocks while the run is paused.
    pub fn permission(&self) -> Permission {
        if !self.present {
            return Permission::Go;
        }
        let mut was_paused = false;
        loop {
            if STOP.load(Ordering::Relaxed) {
                return Permission::Stop;
            }
            if PAUSED.load(Ordering::Relaxed) {
                was_paused = true;
                thread::sleep(Duration::from_millis(100));
                continue;
            }
            // From here until `acted`, input on the desktop is the harness's own.
            ACTING.store(true, Ordering::Relaxed);
            return if was_paused { Permission::GoAfterPause } else { Permission::Go };
        }
    }

    /// The action is over; input on the desktop is yours again.
    pub fn acted(&self) {
        ACTING.store(false, Ordering::Relaxed);
        quiet_for(GRACE_AFTER_ACTION_MS);
        ui(Cmd::Acted);
    }

    /// "Look here": a ring and a callout at `(x, y)`, fractions of the monitor. Nothing is clicked.
    pub fn annotate(&self, x: f64, y: f64, label: &str, duration_ms: u32) {
        ui(Cmd::Annotate { x, y, label: label.to_string(), ms: duration_ms as u64 });
    }

    #[allow(dead_code)]
    pub fn clear_annotations(&self) {
        ui(Cmd::ClearAnnotations);
    }

    /// The run is over.
    pub fn end(&self, ok: bool, text: &str) {
        RUNNING.store(false, Ordering::Relaxed);
        ui(Cmd::End { ok, text: text.to_string() });
    }
}

// ---- messages to the main thread -----------------------------------------------------

enum Cmd {
    Begin { task: String, display: DisplayRect },
    Status(String),
    Aim { x: f64, y: f64 },
    Acted,
    Annotate { x: f64, y: f64, label: String, ms: u64 },
    ClearAnnotations,
    End { ok: bool, text: String },
    /// You touched the mouse or keyboard while a task ran.
    UserInput,
    /// ctrl+option+space.
    Shortcut,
    Stop,
    Resume,
    Submit,
    ClosePalette,
    DropMarker(u64),
    DropPin(u64),
    DropMessage(u64),
}

thread_local! {
    /// The layer lives on the main thread and nowhere else.
    static LAYER: RefCell<Option<Layer>> = const { RefCell::new(None) };
}

/// Run `cmd` on the layer, from the main thread itself.
fn apply_here(cmd: Cmd) {
    LAYER.with(|slot| {
        // Busy means AppKit called back in the middle of another change; that change wins.
        if let Ok(mut slot) = slot.try_borrow_mut() {
            if let Some(layer) = slot.as_mut() {
                layer.apply(cmd);
            }
        }
    });
}

/// Run `cmd` on the layer, from any thread.
fn ui(cmd: Cmd) {
    if LAYER_UP.load(Ordering::Relaxed) {
        DispatchQueue::main().exec_async(move || apply_here(cmd));
    }
}

/// Run `cmd` on the layer after `ms`.
fn later(ms: u64, cmd: Cmd) {
    thread::spawn(move || {
        thread::sleep(Duration::from_millis(ms));
        ui(cmd);
    });
}

// ---- what the layer shows ------------------------------------------------------------

type Rgb = (f64, f64, f64);
/// The same six colours as the GNOME layer's stylesheet.
const INK: Rgb = (0.071, 0.145, 0.290);
const SURFACE: Rgb = (0.086, 0.176, 0.357);
const CLOUD: Rgb = (0.957, 0.969, 0.988);
const HAZE: Rgb = (0.616, 0.698, 0.839);
const CANOPY: Rgb = (1.0, 0.698, 0.141);
const CONTRAIL: Rgb = (0.498, 0.831, 1.0);
const FLARE: Rgb = (1.0, 0.365, 0.302);
const FLARE_SOFT: Rgb = (1.0, 0.561, 0.514);

#[derive(Clone, Copy, PartialEq)]
enum Tone {
    /// The agent is at work.
    Run,
    /// It waits for you.
    Wait,
    /// Stopping, or it failed.
    Stop,
}

impl Tone {
    fn rgb(self) -> Rgb {
        match self {
            Tone::Run => CANOPY,
            Tone::Wait => CONTRAIL,
            Tone::Stop => FLARE,
        }
    }
}

enum Bar {
    Hidden,
    /// The status pill while a task runs. A click on it stops the run.
    Pill,
    Paused,
    Message { tone: Tone, lead: String, text: String, serial: u64 },
    Palette,
}

struct Marker {
    x: f64,
    y: f64,
    label: String,
    serial: u64,
}

struct Scene {
    display: DisplayRect,
    running: bool,
    tone: Tone,
    status: String,
    bar: Bar,
    marker: Option<Marker>,
    pins: Vec<Marker>,
    serial: u64,
}

impl Scene {
    fn next_serial(&mut self) -> u64 {
        self.serial += 1;
        self.serial
    }
}

/// How far below the top of the monitor the bar sits: clear of the menu bar and of a notch.
const BAR_TOP: f64 = 44.0;
const PALETTE_W: f64 = 640.0;
const PALETTE_ROW_H: f64 = 62.0;
const PALETTE_H: f64 = 98.0;

fn one_line(text: &str, max: usize) -> String {
    let line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if line.chars().count() <= max {
        return line;
    }
    let cut: String = line.chars().take(max.saturating_sub(1)).collect();
    format!("{}…", cut.trim_end())
}

fn rect(x: f64, y: f64, w: f64, h: f64) -> NSRect {
    NSRect::new(NSPoint::new(x, y), NSSize::new(w, h))
}

fn inside(area: Option<NSRect>, x: f64, y: f64) -> bool {
    area.is_some_and(|r| {
        x >= r.origin.x && x <= r.origin.x + r.size.width && y >= r.origin.y && y <= r.origin.y + r.size.height
    })
}

/// A rectangle in Quartz's space (origin top left of the main display) in AppKit's (origin bottom left).
fn appkit_rect(r: DisplayRect) -> NSRect {
    let main_height = CGDisplayBounds(CGMainDisplayID()).size.height;
    rect(r.x, main_height - r.y - r.h, r.w, r.h)
}

// ---- drawing: every view here is flipped, so y grows downwards as on GNOME ----------------

fn colour(rgb: Rgb, alpha: f64) -> Retained<NSColor> {
    NSColor::colorWithSRGBRed_green_blue_alpha(rgb.0, rgb.1, rgb.2, alpha)
}

fn disc(cx: f64, cy: f64, r: f64, rgb: Rgb, alpha: f64) {
    colour(rgb, alpha).setFill();
    NSBezierPath::bezierPathWithOvalInRect(rect(cx - r, cy - r, 2.0 * r, 2.0 * r)).fill();
}

fn ring(cx: f64, cy: f64, r: f64, width: f64, rgb: Rgb, alpha: f64) {
    colour(rgb, alpha).setStroke();
    let path = NSBezierPath::bezierPathWithOvalInRect(rect(cx - r, cy - r, 2.0 * r, 2.0 * r));
    path.setLineWidth(width);
    path.stroke();
}

fn ticks(cx: f64, cy: f64, from: f64, to: f64, width: f64, rgb: Rgb, alpha: f64) {
    colour(rgb, alpha).setStroke();
    for (dx, dy) in [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)] {
        let path = NSBezierPath::bezierPath();
        path.moveToPoint(NSPoint::new(cx + dx * from, cy + dy * from));
        path.lineToPoint(NSPoint::new(cx + dx * to, cy + dy * to));
        path.setLineWidth(width);
        path.stroke();
    }
}

fn fill_round(area: NSRect, radius: f64, rgb: Rgb, alpha: f64) {
    colour(rgb, alpha).setFill();
    NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(area, radius, radius).fill();
}

fn stroke_round(area: NSRect, radius: f64, width: f64, rgb: Rgb, alpha: f64) {
    colour(rgb, alpha).setStroke();
    let path = NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(area, radius, radius);
    path.setLineWidth(width);
    path.stroke();
}

fn text_attributes(size: f64, bold: bool, rgb: Rgb) -> Retained<NSMutableDictionary<NSString, AnyObject>> {
    let font = if bold { NSFont::boldSystemFontOfSize(size) } else { NSFont::systemFontOfSize(size) };
    let ink = colour(rgb, 1.0);
    let attributes = NSMutableDictionary::<NSString, AnyObject>::new();
    // SAFETY: setObject:forKey: with an object and a string key, which is what it takes.
    unsafe {
        let _: () = msg_send![&*attributes, setObject: &*font, forKey: NSFontAttributeName];
        let _: () = msg_send![&*attributes, setObject: &*ink, forKey: NSForegroundColorAttributeName];
    }
    attributes
}

fn measure(text: &str, size: f64, bold: bool) -> NSSize {
    let string = NSString::from_str(text);
    let attributes = text_attributes(size, bold, CLOUD);
    // SAFETY: sizeWithAttributes: takes an attribute dictionary and returns an NSSize.
    unsafe { msg_send![&*string, sizeWithAttributes: &*attributes] }
}

/// Draw one line of text with its top left corner at `(x, y)`.
fn draw_text(text: &str, x: f64, y: f64, size: f64, bold: bool, rgb: Rgb) {
    let string = NSString::from_str(text);
    let attributes = text_attributes(size, bold, rgb);
    // SAFETY: drawAtPoint:withAttributes: takes a point and an attribute dictionary.
    let _: () = unsafe { msg_send![&*string, drawAtPoint: NSPoint::new(x, y), withAttributes: &*attributes] };
}

/// Draw one line of text centred on the height `cy`, starting at `x`. Returns its width.
fn draw_text_mid(text: &str, x: f64, cy: f64, size: f64, bold: bool, rgb: Rgb) -> f64 {
    let extent = measure(text, size, bold);
    draw_text(text, x, cy - extent.height / 2.0, size, bold, rgb);
    extent.width
}

/// The landing target: where the next click lands. The same drawing as on GNOME, on a 56-point grid.
fn draw_target(cx: f64, cy: f64, rgb: Rgb) {
    disc(cx, cy, 27.0, rgb, 0.14);
    // A dark stroke under the bright one, so the mark reads on light and on dark windows.
    ring(cx, cy, 18.0, 5.5, INK, 0.55);
    ticks(cx, cy, 18.0, 26.5, 5.5, INK, 0.55);
    ring(cx, cy, 18.0, 2.5, rgb, 1.0);
    ticks(cx, cy, 18.0, 26.0, 2.5, rgb, 1.0);
    disc(cx, cy, 4.8, INK, 0.9);
    disc(cx, cy, 2.8, rgb, 1.0);
}

/// The same target, small: the mark of the palette and of the status pill.
fn draw_glyph(cx: f64, cy: f64, size: f64, rgb: Rgb) {
    let u = size / 16.0;
    ring(cx, cy, 5.8 * u, 1.7 * u, rgb, 1.0);
    disc(cx, cy, 2.2 * u, rgb, 1.0);
}

/// What the canvas shows: the frame around the screen, what is pointed out, and where the harness aims.
fn draw_canvas(scene: &Scene, bounds: NSRect) {
    let (w, h) = (bounds.size.width, bounds.size.height);
    if scene.running {
        // "The agent has the controls": a frame around the monitor, in its colour.
        let rgb = scene.tone.rgb();
        stroke_round(rect(4.0, 4.0, w - 8.0, h - 8.0), 12.0, 8.0, rgb, 0.16);
        stroke_round(rect(1.5, 1.5, w - 3.0, h - 3.0), 10.0, 3.0, rgb, 0.9);
    }
    for pin in &scene.pins {
        let (cx, cy) = (pin.x * w, pin.y * h);
        // A ring with an open centre, so it does not cover what it points at.
        disc(cx, cy, 31.0, CANOPY, 0.10);
        ring(cx, cy, 24.0, 6.5, INK, 0.5);
        ring(cx, cy, 24.0, 3.0, CANOPY, 1.0);
        let label = one_line(&pin.label, 60);
        if !label.is_empty() {
            let extent = measure(&label, 13.0, true);
            let (bw, bh) = (extent.width + 22.0, extent.height + 10.0);
            let bx = (cx - bw / 2.0).clamp(8.0, (w - bw - 8.0).max(8.0));
            let above = cy - 32.0 - bh - 6.0;
            let by = if above >= BAR_TOP { above } else { cy + 32.0 + 6.0 };
            fill_round(rect(bx, by, bw, bh), 10.0, INK, 1.0);
            stroke_round(rect(bx + 0.5, by + 0.5, bw - 1.0, bh - 1.0), 10.0, 1.0, CANOPY, 1.0);
            draw_text(&label, bx + 11.0, by + 5.0, 13.0, true, CLOUD);
        }
    }
    if let Some(marker) = &scene.marker {
        let (cx, cy) = (marker.x * w, marker.y * h);
        draw_target(cx, cy, CANOPY);
        let label = one_line(&marker.label, 60);
        if !label.is_empty() {
            // What the click is for: above and to the right, mirrored at the edges.
            let extent = measure(&label, 13.0, true);
            let (bw, bh) = (extent.width + 20.0, extent.height + 6.0);
            let right = cx + 14.0;
            let bx = if right + bw <= w - 8.0 { right } else { cx - 14.0 - bw };
            let above = cy - 28.0 - bh + 2.0;
            let by = if above >= 4.0 { above } else { cy + 26.0 };
            fill_round(rect(bx, by, bw, bh), 9.0, CANOPY, 1.0);
            draw_text(&label, bx + 10.0, by + 3.0, 13.0, true, INK);
        }
    }
}

/// Where the parts of the bar are. The same layout draws the bar, sizes its window and takes its clicks.
struct BarLayout {
    w: f64,
    h: f64,
    text: String,
    /// A click here stops the run.
    stop: Option<NSRect>,
    /// A click here resumes it.
    resume: Option<NSRect>,
}

const PAUSED_TEXT: &str = "Paused. You have the mouse and keyboard.";

fn button_width(label: &str) -> f64 {
    measure(label, 13.0, true).width + 28.0
}

fn bar_layout(scene: &Scene) -> BarLayout {
    match &scene.bar {
        Bar::Hidden => BarLayout { w: 1.0, h: 1.0, text: String::new(), stop: None, resume: None },
        Bar::Pill => {
            let text = one_line(&scene.status, 60);
            let chip = measure("Stop", 12.0, true).width + 16.0;
            let w = 10.0 + 14.0 + 8.0 + measure(&text, 13.0, true).width + 10.0 + chip + 5.0;
            BarLayout { w: w.ceil(), h: 30.0, text, stop: Some(rect(0.0, 0.0, w.ceil(), 30.0)), resume: None }
        }
        Bar::Paused => {
            let h = 44.0;
            let mut x = 16.0 + 8.0 + 10.0 + measure(PAUSED_TEXT, 14.0, false).width + 12.0;
            let resume = rect(x, 8.0, button_width("Resume"), h - 16.0);
            x += resume.size.width + 8.0;
            let stop = rect(x, 8.0, button_width("Stop"), h - 16.0);
            x += stop.size.width + 9.0;
            BarLayout { w: x.ceil(), h, text: PAUSED_TEXT.to_string(), stop: Some(stop), resume: Some(resume) }
        }
        Bar::Message { lead, text, .. } => {
            let text = one_line(text, 96);
            let lead_w = if lead.is_empty() { 0.0 } else { measure(lead, 14.0, false).width + 8.0 };
            let w = 16.0 + 8.0 + 10.0 + lead_w + measure(&text, 14.0, false).width + 18.0;
            BarLayout { w: w.ceil(), h: 36.0, text, stop: None, resume: None }
        }
        Bar::Palette => BarLayout { w: PALETTE_W, h: PALETTE_H, text: String::new(), stop: None, resume: None },
    }
}

fn draw_button(area: NSRect, label: &str, fill: Rgb, fill_alpha: f64, ink: Rgb, border: Option<Rgb>) {
    fill_round(area, 10.0, fill, fill_alpha);
    if let Some(rgb) = border {
        let inset = rect(area.origin.x + 0.5, area.origin.y + 0.5, area.size.width - 1.0, area.size.height - 1.0);
        stroke_round(inset, 10.0, 1.0, rgb, 0.55);
    }
    draw_text_mid(label, area.origin.x + 14.0, area.origin.y + area.size.height / 2.0, 13.0, true, ink);
}

/// A key and what it does, as in the palette's bottom row. Returns where the next one starts.
fn draw_hint(x: f64, cy: f64, key: &str, what: &str) -> f64 {
    let extent = measure(key, 11.0, true);
    let cap = rect(x, cy - 9.0, extent.width + 14.0, 18.0);
    fill_round(cap, 6.0, HAZE, 0.16);
    stroke_round(rect(cap.origin.x + 0.5, cap.origin.y + 0.5, cap.size.width - 1.0, 17.0), 6.0, 1.0, HAZE, 0.34);
    draw_text_mid(key, x + 7.0, cy, 11.0, true, CLOUD);
    let after = x + cap.size.width + 7.0;
    after + draw_text_mid(what, after, cy, 12.0, false, HAZE) + 19.0
}

fn draw_bar(scene: &Scene, bounds: NSRect) {
    let (w, h) = (bounds.size.width, bounds.size.height);
    if matches!(scene.bar, Bar::Hidden) {
        return;
    }
    let layout = bar_layout(scene);
    let radius = if matches!(scene.bar, Bar::Palette) { 20.0 } else { (h / 2.0).min(16.0) };
    fill_round(rect(0.0, 0.0, w, h), radius, SURFACE, 1.0);
    stroke_round(rect(0.5, 0.5, w - 1.0, h - 1.0), radius, 1.0, HAZE, 0.30);
    let mid = h / 2.0;
    match &scene.bar {
        Bar::Hidden => {}
        Bar::Pill => {
            draw_glyph(17.0, mid, 14.0, scene.tone.rgb());
            let text_w = draw_text_mid(&layout.text, 32.0, mid, 13.0, true, CLOUD);
            // The whole pill stops the run; this says so.
            let chip_w = measure("Stop", 12.0, true).width + 16.0;
            let chip = rect(32.0 + text_w + 10.0, 5.0, chip_w, h - 10.0);
            fill_round(chip, 8.0, FLARE, 0.18);
            draw_text_mid("Stop", chip.origin.x + 8.0, mid, 12.0, true, FLARE_SOFT);
        }
        Bar::Paused => {
            disc(20.0, mid, 4.0, CONTRAIL, 1.0);
            draw_text_mid(&layout.text, 34.0, mid, 14.0, false, CLOUD);
            if let Some(area) = layout.resume {
                draw_button(area, "Resume", CANOPY, 1.0, INK, None);
            }
            if let Some(area) = layout.stop {
                draw_button(area, "Stop", FLARE, 0.14, FLARE_SOFT, Some(FLARE));
            }
        }
        Bar::Message { tone, lead, .. } => {
            disc(20.0, mid, 4.0, tone.rgb(), 1.0);
            let mut x = 34.0;
            if !lead.is_empty() {
                x += draw_text_mid(lead, x, mid, 14.0, false, HAZE) + 8.0;
            }
            draw_text_mid(&layout.text, x, mid, 14.0, false, CLOUD);
        }
        Bar::Palette => {
            draw_glyph(33.0, PALETTE_ROW_H / 2.0, 26.0, CANOPY);
            // The text field sits to the right of the mark; under it, what the keys do.
            colour(HAZE, 0.20).setFill();
            NSBezierPath::bezierPathWithRect(rect(0.0, PALETTE_ROW_H, w, 1.0)).fill();
            let cy = PALETTE_ROW_H + (h - PALETTE_ROW_H) / 2.0;
            let x = draw_hint(20.0, cy, "return", "start");
            draw_hint(x, cy, "esc", "close");
        }
    }
}

// ---- the views and the windows -------------------------------------------------------------

struct ViewIvars {
    scene: Rc<RefCell<Scene>>,
}

define_class!(
    // SAFETY: NSView allows subclassing, the class is used on the main thread only, and it has no Drop.
    #[unsafe(super(NSView, NSResponder, NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = ViewIvars]
    struct CanvasView;

    impl CanvasView {
        #[unsafe(method(isFlipped))]
        fn is_flipped(&self) -> bool {
            true
        }

        #[unsafe(method(drawRect:))]
        fn draw_rect(&self, _dirty: NSRect) {
            if let Ok(scene) = self.ivars().scene.try_borrow() {
                draw_canvas(&scene, self.bounds());
            }
        }
    }
);

define_class!(
    // SAFETY: as for CanvasView.
    #[unsafe(super(NSView, NSResponder, NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = ViewIvars]
    struct BarView;

    impl BarView {
        #[unsafe(method(isFlipped))]
        fn is_flipped(&self) -> bool {
            true
        }

        #[unsafe(method(drawRect:))]
        fn draw_rect(&self, _dirty: NSRect) {
            if let Ok(scene) = self.ivars().scene.try_borrow() {
                draw_bar(&scene, self.bounds());
            }
        }

        /// The bar must react to the first click, without being clicked "awake" first.
        #[unsafe(method(acceptsFirstMouse:))]
        fn accepts_first_mouse(&self, _event: Option<&NSEvent>) -> bool {
            true
        }

        #[unsafe(method(mouseDown:))]
        fn mouse_down(&self, event: &NSEvent) {
            let at = event.locationInWindow();
            // The view fills its window and counts from the top.
            let y = self.bounds().size.height - at.y;
            let hit = self.ivars().scene.try_borrow().ok().and_then(|scene| {
                let layout = bar_layout(&scene);
                if inside(layout.resume, at.x, y) {
                    Some(Cmd::Resume)
                } else if inside(layout.stop, at.x, y) {
                    Some(Cmd::Stop)
                } else {
                    None
                }
            });
            if let Some(cmd) = hit {
                apply_here(cmd);
            }
        }
    }

    unsafe impl NSObjectProtocol for BarView {}

    /// The palette's text field asks here what Return and Esc mean. (It has no action of its
    /// own: an action also fires when the field loses the keyboard, and a click elsewhere must
    /// not start a half-typed task.)
    unsafe impl NSControlTextEditingDelegate for BarView {
        #[unsafe(method(control:textView:doCommandBySelector:))]
        fn do_command(&self, _control: &NSControl, _editor: &NSTextView, command: Sel) -> bool {
            if command == sel!(insertNewline:) {
                apply_here(Cmd::Submit);
                true
            } else if command == sel!(cancelOperation:) {
                apply_here(Cmd::ClosePalette);
                true
            } else {
                false
            }
        }
    }

    unsafe impl NSTextFieldDelegate for BarView {}
);

define_class!(
    // SAFETY: NSPanel allows subclassing, the class is used on the main thread only, and it has no Drop.
    #[unsafe(super(NSPanel, NSWindow, NSResponder, NSObject))]
    #[thread_kind = MainThreadOnly]
    struct BarPanel;

    impl BarPanel {
        /// A window without a title bar does not take the keyboard unless it says it can;
        /// the palette has to.
        #[unsafe(method(canBecomeKeyWindow))]
        fn can_become_key(&self) -> bool {
            true
        }

        /// Esc.
        #[unsafe(method(cancelOperation:))]
        fn cancel(&self, _sender: Option<&AnyObject>) {
            apply_here(Cmd::ClosePalette);
        }
    }
);

impl CanvasView {
    fn new(mtm: MainThreadMarker, scene: &Rc<RefCell<Scene>>) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(ViewIvars { scene: Rc::clone(scene) });
        // SAFETY: NSView's designated initializer, on an object whose ivars are set.
        unsafe { msg_send![super(this), initWithFrame: rect(0.0, 0.0, 10.0, 10.0)] }
    }
}

impl BarView {
    fn new(mtm: MainThreadMarker, scene: &Rc<RefCell<Scene>>) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(ViewIvars { scene: Rc::clone(scene) });
        // SAFETY: as for CanvasView.
        unsafe { msg_send![super(this), initWithFrame: rect(0.0, 0.0, 10.0, 10.0)] }
    }
}

struct Layer {
    scene: Rc<RefCell<Scene>>,
    canvas_window: Retained<NSWindow>,
    canvas: Retained<CanvasView>,
    bar_window: Retained<BarPanel>,
    bar: Retained<BarView>,
    field: Retained<NSTextField>,
}

/// Above menus and full-screen apps.
const CANVAS_LEVEL: isize = 1000;

impl Layer {
    fn new(mtm: MainThreadMarker) -> Self {
        let main = CGDisplayBounds(CGMainDisplayID());
        let display = DisplayRect { x: main.origin.x, y: main.origin.y, w: main.size.width, h: main.size.height };
        let scene = Rc::new(RefCell::new(Scene {
            display,
            running: false,
            tone: Tone::Run,
            status: String::new(),
            bar: Bar::Hidden,
            marker: None,
            pins: Vec::new(),
            serial: 0,
        }));
        let everywhere = NSWindowCollectionBehavior::CanJoinAllSpaces
            | NSWindowCollectionBehavior::FullScreenAuxiliary
            | NSWindowCollectionBehavior::Stationary
            | NSWindowCollectionBehavior::IgnoresCycle;

        // The canvas: transparent, as large as the monitor, and not there for the mouse.
        // SAFETY: NSWindow's designated initializer with a valid frame and style.
        let canvas_window = unsafe {
            NSWindow::initWithContentRect_styleMask_backing_defer(
                NSWindow::alloc(mtm),
                appkit_rect(display),
                NSWindowStyleMask::Borderless,
                NSBackingStoreType::Buffered,
                false,
            )
        };
        // SAFETY: the window is kept in `Layer` for the life of the process and never closed.
        unsafe { canvas_window.setReleasedWhenClosed(false) };
        canvas_window.setOpaque(false);
        canvas_window.setBackgroundColor(Some(&NSColor::clearColor()));
        canvas_window.setHasShadow(false);
        canvas_window.setIgnoresMouseEvents(true);
        canvas_window.setLevel(CANVAS_LEVEL);
        canvas_window.setCollectionBehavior(everywhere);
        // Belt and braces: the capture is also told to skip this program's windows.
        canvas_window.setSharingType(NSWindowSharingType::None);
        let canvas = CanvasView::new(mtm, &scene);
        canvas_window.setContentView(Some(&canvas));
        canvas_window.orderFrontRegardless();

        // The bar: a panel that can take the keyboard without making this program the active app,
        // so the app you are working in stays in front while you type a task.
        let bar_window: Retained<BarPanel> = {
            let this = BarPanel::alloc(mtm).set_ivars(());
            // SAFETY: NSPanel's designated initializer with a valid frame and style.
            unsafe {
                msg_send![
                    super(this),
                    initWithContentRect: rect(0.0, 0.0, 10.0, 10.0),
                    styleMask: NSWindowStyleMask::Borderless | NSWindowStyleMask::NonactivatingPanel,
                    backing: NSBackingStoreType::Buffered,
                    defer: false,
                ]
            }
        };
        // SAFETY: as for the canvas window.
        unsafe { bar_window.setReleasedWhenClosed(false) };
        bar_window.setOpaque(false);
        bar_window.setBackgroundColor(Some(&NSColor::clearColor()));
        bar_window.setHasShadow(true);
        bar_window.setLevel(CANVAS_LEVEL + 1);
        bar_window.setCollectionBehavior(everywhere);
        bar_window.setSharingType(NSWindowSharingType::None);
        let bar = BarView::new(mtm, &scene);
        bar_window.setContentView(Some(&bar));

        // The palette's text field. Plain: the bar draws everything around it.
        let field = NSTextField::initWithFrame(
            NSTextField::alloc(mtm),
            rect(62.0, (PALETTE_ROW_H - 28.0) / 2.0, PALETTE_W - 62.0 - 20.0, 28.0),
        );
        field.setBezeled(false);
        field.setBordered(false);
        field.setDrawsBackground(false);
        field.setFocusRingType(NSFocusRingType::None);
        field.setFont(Some(&NSFont::systemFontOfSize(20.0)));
        field.setTextColor(Some(&colour(CLOUD, 1.0)));
        field.setPlaceholderString(Some(ns_string!("What should I do?")));
        // SAFETY: the delegate is a weak reference; the bar lives in `Layer` as long as the field does.
        unsafe { field.setDelegate(Some(ProtocolObject::from_ref(&*bar))) };
        field.setHidden(true);
        bar.addSubview(&field);

        Self { scene, canvas_window, canvas, bar_window, bar, field }
    }

    fn apply(&mut self, cmd: Cmd) {
        let mut start: Option<String> = None;
        {
            let Ok(mut s) = self.scene.try_borrow_mut() else { return };
            match cmd {
                Cmd::Begin { task, display } => {
                    s.display = display;
                    s.running = true;
                    s.tone = Tone::Run;
                    s.status = task;
                    s.marker = None;
                    s.pins.clear();
                    s.bar = Bar::Pill;
                }
                Cmd::Status(text) => {
                    if s.running && s.tone == Tone::Run {
                        s.status = text;
                    }
                }
                Cmd::Aim { x, y } => {
                    if s.running {
                        let serial = s.next_serial();
                        let label = s.status.clone();
                        s.marker = Some(Marker { x, y, label, serial });
                        // If no action follows, do not leave it on the screen.
                        later(1500, Cmd::DropMarker(serial));
                    }
                }
                Cmd::Acted => {
                    // The model cannot see the layer here, so the target may stay a moment:
                    // long enough to see where the click went.
                    if let Some(marker) = &s.marker {
                        later(450, Cmd::DropMarker(marker.serial));
                    }
                }
                Cmd::DropMarker(serial) => {
                    if s.marker.as_ref().is_some_and(|m| m.serial == serial) {
                        s.marker = None;
                    }
                }
                Cmd::Annotate { x, y, label, ms } => {
                    let serial = s.next_serial();
                    s.pins.push(Marker { x, y, label, serial });
                    later(ms.clamp(1000, 30_000), Cmd::DropPin(serial));
                }
                Cmd::DropPin(serial) => s.pins.retain(|pin| pin.serial != serial),
                Cmd::ClearAnnotations => s.pins.clear(),
                Cmd::End { ok, text } => {
                    let stopped = s.tone == Tone::Stop;
                    s.running = false;
                    s.marker = None;
                    let serial = s.next_serial();
                    // "Finished" and not a tick: the text is the model's own report, which nobody has checked.
                    let (tone, lead, text, ms) = if stopped {
                        (Tone::Wait, "", "Stopped.".to_string(), 3000)
                    } else if ok {
                        (Tone::Run, "Finished", text, 10_000)
                    } else {
                        (Tone::Stop, "", text, 12_000)
                    };
                    s.bar = Bar::Message { tone, lead: lead.to_string(), text, serial };
                    s.tone = Tone::Run;
                    later(ms, Cmd::DropMessage(serial));
                }
                Cmd::DropMessage(serial) => {
                    if matches!(&s.bar, Bar::Message { serial: shown, .. } if *shown == serial) {
                        s.bar = Bar::Hidden;
                    }
                }
                Cmd::UserInput => {
                    if s.running && s.tone == Tone::Run {
                        s.tone = Tone::Wait;
                        s.marker = None;
                        s.bar = Bar::Paused;
                    }
                }
                Cmd::Resume => {
                    if matches!(s.bar, Bar::Paused) {
                        // Your hand is still on the mouse; give it time to leave.
                        quiet_for(GRACE_AFTER_RESUME_MS);
                        PAUSED.store(false, Ordering::Relaxed);
                        s.tone = Tone::Run;
                        s.status = "Resuming".to_string();
                        s.bar = Bar::Pill;
                    }
                }
                Cmd::Stop => stop(&mut s),
                Cmd::Shortcut => {
                    if s.running {
                        stop(&mut s);
                    } else if matches!(s.bar, Bar::Palette) {
                        s.bar = Bar::Hidden;
                    } else if has_task_starter() {
                        s.bar = Bar::Palette;
                    }
                }
                Cmd::ClosePalette => {
                    if matches!(s.bar, Bar::Palette) {
                        s.bar = Bar::Hidden;
                    }
                }
                Cmd::Submit => {
                    if matches!(s.bar, Bar::Palette) {
                        let task = self.field.stringValue().to_string();
                        let task = task.trim();
                        s.bar = Bar::Hidden;
                        if !task.is_empty() {
                            start = Some(task.to_string());
                        }
                    }
                }
            }
        }
        self.sync();
        if let Some(task) = start {
            if let Ok(slot) = TASK_STARTER.lock() {
                if let Some(starter) = slot.as_ref() {
                    starter(task);
                }
            }
        }
    }

    /// Make the windows match the scene.
    fn sync(&self) {
        let Ok(s) = self.scene.try_borrow() else { return };
        self.canvas_window.setFrame_display(appkit_rect(s.display), false);
        self.canvas.setNeedsDisplay(true);

        if matches!(s.bar, Bar::Hidden) {
            self.field.setHidden(true);
            self.bar_window.orderOut(None);
            return;
        }
        let layout = bar_layout(&s);
        let palette = matches!(s.bar, Bar::Palette);
        let x = (s.display.x + (s.display.w - layout.w) / 2.0).round();
        let y = s.display.y + if palette { (s.display.h * 0.22).round() } else { BAR_TOP };
        self.bar_window.setFrame_display(appkit_rect(DisplayRect { x, y, w: layout.w, h: layout.h }), false);
        self.bar.setNeedsDisplay(true);
        if palette {
            if self.field.isHidden() {
                self.field.setStringValue(ns_string!(""));
                self.field.setHidden(false);
                self.bar_window.makeKeyAndOrderFront(None);
                self.bar_window.makeFirstResponder(Some(&self.field));
            }
        } else {
            self.field.setHidden(true);
            self.bar_window.orderFrontRegardless();
        }
    }
}

fn stop(s: &mut Scene) {
    if !s.running {
        return;
    }
    STOP.store(true, Ordering::Relaxed);
    s.tone = Tone::Stop;
    s.status = "Stopping".to_string();
    s.marker = None;
    s.bar = Bar::Pill;
}

// ---- the event tap: your input, and the shortcut --------------------------------------------

const KEY_SPACE: i64 = 49;
const FLAG_SHIFT: u64 = 1 << 17;
const FLAG_CONTROL: u64 = 1 << 18;
const FLAG_OPTION: u64 = 1 << 19;
const FLAG_COMMAND: u64 = 1 << 20;

/// Called by macOS for every mouse and key event of the session, before any app gets it.
/// It must be quick: all it does is read a few fields and set a few flags.
unsafe extern "C-unwind" fn on_event(
    _proxy: CGEventTapProxy,
    kind: CGEventType,
    event: NonNull<CGEvent>,
    _info: *mut c_void,
) -> *mut CGEvent {
    let pass = event.as_ptr();
    if kind == CGEventType::TapDisabledByTimeout || kind == CGEventType::TapDisabledByUserInput {
        // macOS switches a tap off when it thinks it is too slow. Switch it back on.
        // SAFETY: the pointer is the tap's own port, kept alive by the tap's thread.
        if let Some(port) = unsafe { TAP.load(Ordering::Relaxed).as_ref() } {
            CGEvent::tap_enable(port, true);
        }
        return pass;
    }
    // SAFETY: macOS passes a valid event for the length of this call.
    let event = unsafe { event.as_ref() };
    if CGEvent::integer_value_field(Some(event), CGEventField::EventSourceUserData) == EVENT_TAG {
        return pass; // the harness's own
    }
    if kind == CGEventType::KeyDown {
        let code = CGEvent::integer_value_field(Some(event), CGEventField::KeyboardEventKeycode);
        let held = CGEvent::flags(Some(event)).0 & (FLAG_SHIFT | FLAG_CONTROL | FLAG_OPTION | FLAG_COMMAND);
        if code == KEY_SPACE && held == FLAG_CONTROL | FLAG_OPTION {
            // A key held down repeats; only the first press counts.
            if CGEvent::integer_value_field(Some(event), CGEventField::KeyboardEventAutorepeat) == 0 {
                ui(Cmd::Shortcut);
            }
            return std::ptr::null_mut(); // the shortcut is ours; no app gets it
        }
    }
    if RUNNING.load(Ordering::Relaxed)
        && !PAUSED.load(Ordering::Relaxed)
        && !STOP.load(Ordering::Relaxed)
        && !ACTING.load(Ordering::Relaxed)
        && now_ms() >= QUIET_UNTIL_MS.load(Ordering::Relaxed)
    {
        PAUSED.store(true, Ordering::Relaxed);
        ui(Cmd::UserInput);
    }
    pass
}

/// Watch the session's mouse and key events on a thread of its own.
fn start_tap() {
    thread::spawn(|| {
        let mask = [
            CGEventType::KeyDown,
            CGEventType::LeftMouseDown,
            CGEventType::RightMouseDown,
            CGEventType::MouseMoved,
            CGEventType::LeftMouseDragged,
            CGEventType::ScrollWheel,
        ]
        .iter()
        .fold(0u64, |mask, kind| mask | 1u64 << kind.0);
        // SAFETY: `on_event` has the signature a tap callback needs and uses no user info.
        let port = unsafe {
            CGEvent::tap_create(
                CGEventTapLocation::SessionEventTap,
                CGEventTapPlacement::HeadInsertEventTap,
                CGEventTapOptions::Default,
                mask,
                Some(on_event),
                std::ptr::null_mut(),
            )
        };
        let Some(port) = port else {
            eprintln!(
                "macOS did not let this program watch the mouse and keyboard, so touching them will \
                 not pause a run and ctrl+option+space will not work. Allow the terminal (or app) that \
                 runs openskydive under System Settings > Privacy & Security > Accessibility."
            );
            return;
        };
        let (Some(source), Some(run_loop)) = (CFMachPort::new_run_loop_source(None, Some(&port), 0), CFRunLoop::current())
        else {
            return;
        };
        // SAFETY: reading a constant that CoreFoundation exports.
        run_loop.add_source(Some(&source), unsafe { kCFRunLoopCommonModes });
        TAP.store(&*port as *const CFMachPort as *mut CFMachPort, Ordering::Relaxed);
        CGEvent::tap_enable(&port, true);
        // Never returns; `port` and `source` stay alive with it.
        CFRunLoop::run();
    });
}

// ---- the way in -------------------------------------------------------------------------

/// Put the layer up and run `work` next to it. Does not return: the process ends when `work` does.
pub fn run_app(work: impl FnOnce() -> Result<()> + Send + 'static) -> Result<()> {
    let Some(mtm) = MainThreadMarker::new() else {
        // Not the main thread: there can be no layer. Work without one.
        return work();
    };
    let app = NSApplication::sharedApplication(mtm);
    // No Dock icon, no menu bar of its own.
    app.setActivationPolicy(NSApplicationActivationPolicy::Accessory);
    let layer = Layer::new(mtm);
    LAYER.with(|slot| *slot.borrow_mut() = Some(layer));
    LAYER_UP.store(true, Ordering::Relaxed);
    start_tap();

    thread::spawn(move || {
        let code = match work() {
            Ok(()) => 0,
            Err(error) => {
                eprintln!("Error: {error:?}");
                1
            }
        };
        std::process::exit(code);
    });
    app.run();
    Ok(())
}
