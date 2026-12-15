//! Frames from the desktop's PipeWire stream.
//!
//! A `gst-launch-1.0` child process reads the stream and writes raw RGB frames
//! to a pipe; a thread here keeps only the newest one. Mutter sends a frame
//! only when the screen changed, so "a new frame arrived" also means "the
//! screen changed". (A child process instead of a PipeWire library keeps the
//! build free of system development packages.)

use std::io::Read;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};

/// One screen image, 8-bit RGB, rows top to bottom with no padding.
pub struct Frame {
    pub rgb: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub at: Instant,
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

#[derive(Default)]
struct Shared {
    latest: Option<Arc<Frame>>,
    ended: bool,
}

pub struct FrameSource {
    shared: Arc<(Mutex<Shared>, Condvar)>,
    child: Child,
}

impl FrameSource {
    /// Start reading the PipeWire node, scaled to `width` x `height`, at most `max_fps` frames a second.
    pub fn start(node_id: u32, width: u32, height: u32, max_fps: u32) -> Result<Self> {
        let pipeline = format!(
            "pipewiresrc path={node_id} always-copy=true \
             ! videorate drop-only=true max-rate={max_fps} \
             ! videoconvert ! videoscale \
             ! video/x-raw,format=RGB,width={width},height={height} \
             ! fdsink fd=1"
        );
        let mut child = Command::new("gst-launch-1.0")
            .arg("-q")
            .args(pipeline.split_whitespace())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .context("cannot start gst-launch-1.0; install GStreamer and its PipeWire plugin")?;
        let mut pipe = child.stdout.take().expect("stdout was piped");

        let shared = Arc::new((Mutex::new(Shared::default()), Condvar::new()));
        let writer = Arc::clone(&shared);
        thread::spawn(move || {
            // GStreamer pads each RGB row to a multiple of 4 bytes.
            let row = (width * 3) as usize;
            let stride = (row + 3) & !3;
            let mut raw = vec![0u8; stride * height as usize];
            while pipe.read_exact(&mut raw).is_ok() {
                let rgb = if stride == row {
                    raw.clone()
                } else {
                    raw.chunks_exact(stride).flat_map(|r| &r[..row]).copied().collect()
                };
                let frame = Arc::new(Frame { rgb, width, height, at: Instant::now() });
                let (lock, changed) = &*writer;
                lock.lock().unwrap().latest = Some(frame);
                changed.notify_all();
            }
            let (lock, changed) = &*writer;
            lock.lock().unwrap().ended = true;
            changed.notify_all();
        });

        Ok(Self { shared, child })
    }

    /// The newest frame, once the screen has been still for `quiet`.
    ///
    /// Waits at most `max`, so a screen that never stops changing (a video, a
    /// spinner) still returns its newest frame.
    pub fn settled(&self, quiet: Duration, max: Duration) -> Result<Arc<Frame>> {
        let (lock, changed) = &*self.shared;
        let deadline = Instant::now() + max;
        let mut state = lock.lock().unwrap();
        loop {
            if state.ended {
                bail!("the screen capture stopped; was the sharing session closed?");
            }
            let now = Instant::now();
            match &state.latest {
                Some(frame) if now.duration_since(frame.at) >= quiet || now >= deadline => {
                    return Ok(Arc::clone(frame));
                }
                // Wake when the frame would count as settled, or at the deadline.
                Some(frame) => {
                    let wake = (frame.at + quiet).min(deadline);
                    state = changed.wait_timeout(state, wake - now).unwrap().0;
                }
                None if now >= deadline => bail!("no frame arrived from the screen capture"),
                None => state = changed.wait_timeout(state, deadline - now).unwrap().0,
            }
        }
    }
}

impl Drop for FrameSource {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
