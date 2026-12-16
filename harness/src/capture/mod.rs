//! Frames from the desktop.
//!
//! Each system has a feed that delivers the monitor's picture (`linux.rs`: a GStreamer
//! child process on Mutter's PipeWire stream; `macos.rs`: ScreenCaptureKit). Here the
//! newest frame is kept, and the loop is told when the screen has stopped changing.
//! Both feeds send a frame only when the screen changed, so "a new frame arrived" also
//! means "the screen changed".

use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};

use crate::desktop::Desktop;

#[cfg(target_os = "linux")]
#[path = "linux.rs"]
mod feed;
#[cfg(target_os = "macos")]
#[path = "macos.rs"]
mod feed;

/// One screen image, 8-bit RGB, rows top to bottom with no padding.
pub struct Frame {
    pub rgb: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

impl Frame {
    /// Encode as PNG. Fast compression: this runs once per model call.
    pub fn to_png(&self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        let mut encoder = png::Encoder::new(&mut out, self.width, self.height);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        encoder.write_header()?.write_image_data(&self.rgb)?;
        Ok(out)
    }
}

/// True when two frames differ beyond tiny regions (e.g. GNOME top panel updates or a blinking cursor).
pub fn frames_meaningfully_differ(a: &Frame, b: &Frame) -> bool {
    if a.width != b.width || a.height != b.height || a.rgb.len() != b.rgb.len() {
        return true;
    }
    let w = a.width as usize;
    let h = a.height as usize;
    if w == 0 || h == 0 {
        return false;
    }
    // Skip the top panel strip so GNOME's clock and our own status indicator do not look like app changes.
    let top_margin = (h / 20).min(40);
    let step = 8usize;
    let mut sampled = 0usize;
    let mut changed = 0usize;
    let mut y = top_margin;
    while y < h {
        let row_off = y * w * 3;
        let mut x = 0usize;
        while x < w {
            let idx = row_off + x * 3;
            let dr = (a.rgb[idx] as i32 - b.rgb[idx] as i32).abs();
            let dg = (a.rgb[idx + 1] as i32 - b.rgb[idx + 1] as i32).abs();
            let db = (a.rgb[idx + 2] as i32 - b.rgb[idx + 2] as i32).abs();
            if dr + dg + db > 24 {
                changed += 1;
            }
            sampled += 1;
            x += step;
        }
        y += step;
    }
    if sampled == 0 {
        return false;
    }
    // Require >0.08% of sampled pixels (and at least 6 samples) to ignore blinking carets while catching ~30x30 UI controls.
    changed >= 6 && changed * 2500 > sampled * 2
}

#[derive(Default)]
struct Shared {
    latest: Option<Arc<Frame>>,
    latest_at: Option<Instant>,
    last_major_change: Option<Instant>,
    ended: bool,
}

/// Where a feed puts its frames.
pub struct FrameSink(Arc<(Mutex<Shared>, Condvar)>);

impl FrameSink {
    /// A new picture of the screen.
    pub fn push(&self, frame: Frame) {
        push_frame(&self.0, Arc::new(frame), Instant::now());
    }

    /// The feed is over; whoever waits for a frame gets an error instead.
    pub fn end(&self) {
        let (lock, changed) = &*self.0;
        lock.lock().unwrap().ended = true;
        changed.notify_all();
    }
}

pub struct FrameSource {
    shared: Arc<(Mutex<Shared>, Condvar)>,
    // Stops the feed when dropped.
    _feed: feed::Feed,
}

impl FrameSource {
    /// Start reading the desktop's monitor, scaled to `width` x `height`, at most `max_fps` frames a second.
    pub fn start(desktop: &Desktop, width: u32, height: u32, max_fps: u32) -> Result<Self> {
        let shared = Arc::new((Mutex::new(Shared::default()), Condvar::new()));
        let feed = feed::Feed::start(desktop, width, height, max_fps, FrameSink(Arc::clone(&shared)))?;
        Ok(Self { shared, _feed: feed })
    }

    /// The newest frame, once meaningful UI changes have stayed still for `quiet`.
    ///
    /// Waits at most `max`, so a screen that never stops changing (a video, a
    /// spinner) still returns its newest frame.
    pub fn settled(&self, quiet: Duration, max: Duration) -> Result<Arc<Frame>> {
        let (lock, changed) = &*self.shared;
        let start = Instant::now();
        let deadline = start + max;
        let mut state = lock.lock().unwrap();
        loop {
            if state.ended {
                bail!("the screen capture stopped; was the sharing session closed?");
            }
            let now = Instant::now();
            match &state.latest {
                Some(frame) if quiet.is_zero() => return Ok(Arc::clone(frame)),
                Some(frame) => {
                    let anchor = state.last_major_change.map_or(start, |t| t.max(start));
                    if now.duration_since(anchor) >= quiet || now >= deadline {
                        return Ok(Arc::clone(frame));
                    }
                    let wake = (anchor + quiet).min(deadline);
                    state = changed.wait_timeout(state, wake.saturating_duration_since(now)).unwrap().0;
                }
                None if now >= deadline => bail!("no frame arrived from the screen capture"),
                None => {
                    state = changed.wait_timeout(state, deadline.saturating_duration_since(now)).unwrap().0;
                }
            }
        }
    }

    /// Fast settle for queued actions: waits only `min_wait` if the screen stays unchanged,
    /// or `quiet` after a meaningful visual change arrives after the call starts (capped at `max`).
    pub fn settled_fast(&self, min_wait: Duration, quiet: Duration, max: Duration) -> Result<Arc<Frame>> {
        wait_settled_fast(&self.shared, min_wait, quiet, max)
    }

    /// Newest captured frame, if any has arrived.
    pub fn latest(&self) -> Option<Arc<Frame>> {
        self.shared.0.lock().unwrap().latest.clone()
    }

    /// Wait until a frame arriving strictly after `after` meaningfully differs from `prev`,
    /// or `max_wait` elapses.
    pub fn wait_for_change(&self, prev: &Frame, after: Instant, max_wait: Duration) -> Result<Arc<Frame>> {
        wait_for_change_inner(&self.shared, prev, after, max_wait)
    }
}

fn push_frame(shared: &(Mutex<Shared>, Condvar), frame: Arc<Frame>, now: Instant) {
    let (lock, changed) = shared;
    let mut state = lock.lock().unwrap();
    let major = match &state.latest {
        None => true,
        Some(prev) => frames_meaningfully_differ(prev, &frame),
    };
    state.latest = Some(frame);
    state.latest_at = Some(now);
    if major {
        state.last_major_change = Some(now);
    }
    changed.notify_all();
}

fn wait_settled_fast(
    shared: &(Mutex<Shared>, Condvar),
    min_wait: Duration,
    quiet: Duration,
    max: Duration,
) -> Result<Arc<Frame>> {
    let (lock, changed) = shared;
    let start = Instant::now();
    let min_deadline = start + min_wait;
    let deadline = start + max;
    let mut state = lock.lock().unwrap();
    loop {
        if state.ended {
            bail!("the screen capture stopped; was the sharing session closed?");
        }
        let now = Instant::now();
        match &state.latest {
            Some(frame) if min_wait.is_zero() && quiet.is_zero() => return Ok(Arc::clone(frame)),
            Some(frame) => {
                if let Some(change) = state.last_major_change.filter(|&t| t >= start) {
                    if now.duration_since(change) >= quiet || now >= deadline {
                        return Ok(Arc::clone(frame));
                    }
                    let wake = (change + quiet).min(deadline);
                    state = changed.wait_timeout(state, wake.saturating_duration_since(now)).unwrap().0;
                } else {
                    if now >= min_deadline || now >= deadline {
                        return Ok(Arc::clone(frame));
                    }
                    let wake = min_deadline.min(deadline);
                    state = changed.wait_timeout(state, wake.saturating_duration_since(now)).unwrap().0;
                }
            }
            None if now >= deadline => bail!("no frame arrived from the screen capture"),
            None => {
                state = changed.wait_timeout(state, deadline.saturating_duration_since(now)).unwrap().0;
            }
        }
    }
}

fn wait_for_change_inner(
    shared: &(Mutex<Shared>, Condvar),
    prev: &Frame,
    after: Instant,
    max_wait: Duration,
) -> Result<Arc<Frame>> {
    let (lock, changed) = shared;
    let deadline = Instant::now() + max_wait;
    let mut state = lock.lock().unwrap();
    loop {
        if state.ended {
            bail!("the screen capture stopped; was the sharing session closed?");
        }
        let now = Instant::now();
        match &state.latest {
            Some(frame)
                if (state.latest_at.is_some_and(|at| at > after) && frames_meaningfully_differ(prev, frame))
                    || now >= deadline =>
            {
                return Ok(Arc::clone(frame));
            }
            Some(_) => {
                state = changed.wait_timeout(state, deadline.saturating_duration_since(now)).unwrap().0;
            }
            None if now >= deadline => bail!("no frame arrived from the screen capture"),
            None => {
                state = changed.wait_timeout(state, deadline.saturating_duration_since(now)).unwrap().0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blank_frame(width: u32, height: u32, fill: u8) -> Frame {
        Frame {
            rgb: vec![fill; (width * height * 3) as usize],
            width,
            height,
        }
    }

    fn paint_rect(frame: &mut Frame, x0: u32, y0: u32, x1: u32, y1: u32, color: [u8; 3]) {
        for y in y0..y1.min(frame.height) {
            for x in x0..x1.min(frame.width) {
                let idx = ((y * frame.width + x) * 3) as usize;
                frame.rgb[idx..idx + 3].copy_from_slice(&color);
            }
        }
    }

    #[test]
    fn identical_frames_do_not_differ() {
        let a = blank_frame(1280, 720, 40);
        let b = blank_frame(1280, 720, 40);
        assert!(!frames_meaningfully_differ(&a, &b));
    }

    #[test]
    fn top_panel_change_is_ignored() {
        let a = blank_frame(1280, 720, 40);
        let mut b = blank_frame(1280, 720, 40);
        paint_rect(&mut b, 0, 0, 1280, 32, [255, 255, 255]);
        assert!(!frames_meaningfully_differ(&a, &b));
    }

    #[test]
    fn tiny_cursor_blink_is_ignored() {
        let a = blank_frame(1280, 720, 40);
        let mut b = blank_frame(1280, 720, 40);
        paint_rect(&mut b, 400, 300, 402, 316, [255, 255, 255]);
        assert!(!frames_meaningfully_differ(&a, &b));
    }

    #[test]
    fn real_region_change_is_detected() {
        let a = blank_frame(1280, 720, 40);
        let mut b = blank_frame(1280, 720, 40);
        paint_rect(&mut b, 300, 200, 520, 260, [240, 240, 240]);
        assert!(frames_meaningfully_differ(&a, &b));
    }

    #[test]
    fn different_dimensions_differ() {
        let a = blank_frame(1280, 720, 40);
        let b = blank_frame(640, 360, 40);
        assert!(frames_meaningfully_differ(&a, &b));
    }

    #[test]
    fn settled_fast_waits_min_when_unchanged_and_extends_on_major_change() {
        let shared = Arc::new((Mutex::new(Shared::default()), Condvar::new()));
        push_frame(&shared, Arc::new(blank_frame(1280, 720, 40)), Instant::now());

        // Unchanged screen (and top-panel-only updates) return near min_wait (25 ms), not 150 ms.
        let writer = Arc::clone(&shared);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(10));
            let mut panel = blank_frame(1280, 720, 40);
            paint_rect(&mut panel, 0, 0, 1280, 32, [255, 255, 255]);
            push_frame(&writer, Arc::new(panel), Instant::now());
        });
        let t0 = Instant::now();
        let _ = wait_settled_fast(&shared, Duration::from_millis(25), Duration::from_millis(80), Duration::from_millis(300)).unwrap();
        let elapsed = t0.elapsed();
        assert!(elapsed >= Duration::from_millis(20) && elapsed < Duration::from_millis(75), "elapsed={elapsed:?}");

        // Major change arriving at 15 ms extends wait until change + quiet (80 ms).
        let writer2 = Arc::clone(&shared);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(15));
            let mut changed = blank_frame(1280, 720, 40);
            paint_rect(&mut changed, 200, 200, 500, 400, [220, 220, 220]);
            push_frame(&writer2, Arc::new(changed), Instant::now());
        });
        let t1 = Instant::now();
        let _ = wait_settled_fast(&shared, Duration::from_millis(30), Duration::from_millis(70), Duration::from_millis(300)).unwrap();
        let elapsed2 = t1.elapsed();
        assert!(elapsed2 >= Duration::from_millis(75), "elapsed2={elapsed2:?}");
    }

    #[test]
    fn wait_for_change_returns_immediately_or_on_arrival() {
        let prev = blank_frame(1280, 720, 40);
        let shared = Arc::new((Mutex::new(Shared::default()), Condvar::new()));

        // Case 1: latest already differs AND arrived strictly after `after` -> returns immediately.
        let after1 = Instant::now();
        let mut already = blank_frame(1280, 720, 40);
        paint_rect(&mut already, 300, 300, 340, 340, [59, 130, 246]);
        push_frame(&shared, Arc::new(already), after1 + Duration::from_millis(1));
        let t0 = Instant::now();
        let got = wait_for_change_inner(&shared, &prev, after1, Duration::from_millis(200)).unwrap();
        assert!(t0.elapsed() < Duration::from_millis(20));
        assert!(frames_meaningfully_differ(&prev, &got));

        // Case 2: stale frame (arrived <= after) differs from older `prev` -> does NOT satisfy until a newer frame arrives.
        let shared_stale = Arc::new((Mutex::new(Shared::default()), Condvar::new()));
        let mut stale = blank_frame(1280, 720, 40);
        paint_rect(&mut stale, 200, 200, 240, 240, [255, 255, 255]);
        let stale_at = Instant::now();
        push_frame(&shared_stale, Arc::new(stale), stale_at);
        let after_stale = stale_at + Duration::from_millis(1);
        let writer_stale = Arc::clone(&shared_stale);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(25));
            let mut fresh = blank_frame(1280, 720, 40);
            paint_rect(&mut fresh, 500, 400, 533, 433, [59, 130, 246]);
            push_frame(&writer_stale, Arc::new(fresh), Instant::now());
        });
        let ts = Instant::now();
        let got_stale = wait_for_change_inner(&shared_stale, &prev, after_stale, Duration::from_millis(250)).unwrap();
        assert!(ts.elapsed() >= Duration::from_millis(20) && ts.elapsed() < Duration::from_millis(100));
        assert!(frames_meaningfully_differ(&prev, &got_stale));

        // Case 3: ignores cursor blink and wakes promptly when major change arrives at 20 ms > after.
        let shared2 = Arc::new((Mutex::new(Shared::default()), Condvar::new()));
        let t_init = Instant::now();
        push_frame(&shared2, Arc::new(blank_frame(1280, 720, 40)), t_init);
        let after2 = t_init + Duration::from_millis(1);
        let writer = Arc::clone(&shared2);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(8));
            let mut blink = blank_frame(1280, 720, 40);
            paint_rect(&mut blink, 400, 300, 402, 316, [255, 255, 255]);
            push_frame(&writer, Arc::new(blink), Instant::now());

            std::thread::sleep(Duration::from_millis(12));
            let mut square = blank_frame(1280, 720, 40);
            paint_rect(&mut square, 500, 400, 533, 433, [59, 130, 246]);
            push_frame(&writer, Arc::new(square), Instant::now());
        });
        let t1 = Instant::now();
        let got2 = wait_for_change_inner(&shared2, &prev, after2, Duration::from_millis(250)).unwrap();
        assert!(t1.elapsed() < Duration::from_millis(100), "elapsed={:?}", t1.elapsed());
        assert!(frames_meaningfully_differ(&prev, &got2));

        // Case 4: no meaningful change -> times out cleanly at max_wait.
        let shared3 = Arc::new((Mutex::new(Shared::default()), Condvar::new()));
        let t3_init = Instant::now();
        push_frame(&shared3, Arc::new(blank_frame(1280, 720, 40)), t3_init);
        let t2 = Instant::now();
        let got3 = wait_for_change_inner(&shared3, &prev, t3_init, Duration::from_millis(30)).unwrap();
        assert!(t2.elapsed() >= Duration::from_millis(25));
        assert!(!frames_meaningfully_differ(&prev, &got3));
    }
}
