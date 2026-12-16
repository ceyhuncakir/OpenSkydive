//! The feed on GNOME: a `gst-launch-1.0` child process reads Mutter's PipeWire stream and
//! writes raw RGB frames to a pipe. Mutter sends a frame only when the screen changed.
//! (A child process instead of a PipeWire library keeps the build free of system
//! development packages.)

use std::io::Read;
use std::process::{Child, Command, Stdio};
use std::thread;

use anyhow::{Context, Result};

use super::{Frame, FrameSink};
use crate::desktop::Desktop;

pub struct Feed {
    child: Child,
}

impl Feed {
    pub fn start(desktop: &Desktop, width: u32, height: u32, max_fps: u32, sink: FrameSink) -> Result<Self> {
        let pipeline = format!(
            "pipewiresrc path={} always-copy=true \
             ! videorate drop-only=true max-rate={max_fps} \
             ! videoconvert ! videoscale \
             ! video/x-raw,format=RGB,width={width},height={height} \
             ! fdsink fd=1",
            desktop.node_id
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
                sink.push(Frame { rgb, width, height });
            }
            sink.end();
        });

        Ok(Self { child })
    }
}

impl Drop for Feed {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
