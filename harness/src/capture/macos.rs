//! The feed on macOS: a ScreenCaptureKit stream of one monitor.
//!
//! The stream hands over a picture when the screen changed and an empty sample when it
//! did not, which is what the rest of the harness expects of a feed. It scales the
//! picture itself, and it leaves the harness's own windows out: the on-screen layer is
//! for you, and the model never sees it.
//!
//! macOS allows this only after the user has agreed under Privacy & Security > Screen &
//! System Audio Recording, for the terminal or app that runs the harness.

use std::sync::mpsc;
use std::time::Duration;

use anyhow::{Result, anyhow, bail};
use block2::RcBlock;
use dispatch2::{DispatchQueue, DispatchRetained};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::{AnyThread, DefinedClass, define_class, msg_send};
use objc2_core_graphics::{CGPreflightScreenCaptureAccess, CGRequestScreenCaptureAccess};
use objc2_core_media::{CMSampleBuffer, CMTime};
use objc2_core_video::{
    CVPixelBufferGetBaseAddress, CVPixelBufferGetBytesPerRow, CVPixelBufferGetHeight, CVPixelBufferGetWidth,
    CVPixelBufferLockBaseAddress, CVPixelBufferLockFlags, CVPixelBufferUnlockBaseAddress, kCVPixelFormatType_32BGRA,
};
use objc2_foundation::{NSArray, NSError, NSObject, NSObjectProtocol};
use objc2_screen_capture_kit::{
    SCContentFilter, SCRunningApplication, SCShareableContent, SCStream, SCStreamConfiguration, SCStreamDelegate,
    SCStreamOutput, SCStreamOutputType,
};

use super::{Frame, FrameSink};
use crate::desktop::Desktop;

struct OutputIvars {
    sink: FrameSink,
}

define_class!(
    // SAFETY: NSObject has no subclassing requirements, and StreamOutput does not implement Drop.
    #[unsafe(super(NSObject))]
    #[ivars = OutputIvars]
    struct StreamOutput;

    unsafe impl NSObjectProtocol for StreamOutput {}

    unsafe impl SCStreamOutput for StreamOutput {
        #[unsafe(method(stream:didOutputSampleBuffer:ofType:))]
        fn did_output(&self, _stream: &SCStream, sample: &CMSampleBuffer, kind: SCStreamOutputType) {
            if kind != SCStreamOutputType::Screen {
                return;
            }
            if let Some(frame) = frame_from(sample) {
                self.ivars().sink.push(frame);
            }
        }
    }

    unsafe impl SCStreamDelegate for StreamOutput {
        /// macOS ended the stream: the monitor went away, or the permission was taken back.
        #[unsafe(method(stream:didStopWithError:))]
        fn did_stop(&self, _stream: &SCStream, _error: &NSError) {
            self.ivars().sink.end();
        }
    }
);

impl StreamOutput {
    fn new(sink: FrameSink) -> Retained<Self> {
        let this = Self::alloc().set_ivars(OutputIvars { sink });
        // SAFETY: NSObject's init, on an object whose ivars are set.
        unsafe { msg_send![super(this), init] }
    }
}

/// The picture in a sample, as RGB. `None` for a sample without one: the screen did not change.
fn frame_from(sample: &CMSampleBuffer) -> Option<Frame> {
    // SAFETY: `sample` is a valid sample buffer for the length of this call.
    let buffer = unsafe { sample.image_buffer() }?;
    // SAFETY: the buffer is locked for reading before its memory is read, and unlocked after.
    unsafe {
        if CVPixelBufferLockBaseAddress(&buffer, CVPixelBufferLockFlags::ReadOnly) != 0 {
            return None;
        }
        let base = CVPixelBufferGetBaseAddress(&buffer) as *const u8;
        let stride = CVPixelBufferGetBytesPerRow(&buffer);
        let width = CVPixelBufferGetWidth(&buffer);
        let height = CVPixelBufferGetHeight(&buffer);
        let mut rgb = Vec::new();
        if !base.is_null() && width > 0 && height > 0 && stride >= width * 4 {
            rgb.reserve_exact(width * height * 3);
            for row in 0..height {
                // Rows are BGRA, and may be padded to `stride` bytes.
                let pixels = std::slice::from_raw_parts(base.add(row * stride), width * 4);
                for px in pixels.chunks_exact(4) {
                    rgb.extend_from_slice(&[px[2], px[1], px[0]]);
                }
            }
        }
        CVPixelBufferUnlockBaseAddress(&buffer, CVPixelBufferLockFlags::ReadOnly);
        if rgb.is_empty() {
            return None;
        }
        Some(Frame { rgb, width: width as u32, height: height as u32 })
    }
}

/// Lets a ScreenCaptureKit object out of the callback that delivers it.
struct Carry<T>(T);
// SAFETY: the objects carried are ScreenCaptureKit's own results (the shareable content),
// which the framework hands out on a queue of its choosing for use elsewhere.
unsafe impl<T> Send for Carry<T> {}

fn describe(error: *mut NSError) -> Option<String> {
    // SAFETY: ScreenCaptureKit passes a valid error or null.
    unsafe { error.as_ref() }.map(|e| e.localizedDescription().to_string())
}

/// What can be captured right now: the monitors, and the running applications.
fn shareable_content() -> Result<Retained<SCShareableContent>> {
    let (tx, rx) = mpsc::channel();
    let handler = RcBlock::new(move |content: *mut SCShareableContent, error: *mut NSError| {
        // SAFETY: `content` is a valid object or null, as ScreenCaptureKit documents.
        let result = match unsafe { Retained::retain(content) } {
            Some(content) => Ok(Carry(content)),
            None => Err(describe(error).unwrap_or_else(|| "no reason given".into())),
        };
        let _ = tx.send(result);
    });
    // SAFETY: the handler has the signature the method asks for.
    unsafe { SCShareableContent::getShareableContentWithCompletionHandler(&handler) };
    match rx.recv_timeout(Duration::from_secs(10)) {
        Ok(Ok(content)) => Ok(content.0),
        Ok(Err(why)) => bail!("macOS did not say what is on the screen: {why}"),
        Err(_) => bail!("macOS did not say what is on the screen within 10 seconds"),
    }
}

pub struct Feed {
    stream: Retained<SCStream>,
    // The stream does not keep these alive.
    _output: Retained<StreamOutput>,
    _queue: DispatchRetained<DispatchQueue>,
}

impl Feed {
    pub fn start(desktop: &Desktop, width: u32, height: u32, max_fps: u32, sink: FrameSink) -> Result<Self> {
        if !CGPreflightScreenCaptureAccess() {
            // Shows the system's own dialog the first time.
            CGRequestScreenCaptureAccess();
            bail!(
                "macOS has not allowed this program to record the screen. Allow the terminal (or app) \
                 that runs openskydive under System Settings > Privacy & Security > Screen & System \
                 Audio Recording, then run it again."
            );
        }

        let content = shareable_content()?;
        // SAFETY (all blocks below): plain ScreenCaptureKit calls on valid objects, with
        // arguments of the types the methods declare.
        let display = unsafe { content.displays() }
            .iter()
            .find(|d| unsafe { d.displayID() } == desktop.display_id)
            .ok_or_else(|| anyhow!("ScreenCaptureKit does not offer monitor {}", desktop.display_id))?;

        // Leave this program's own windows out of the picture.
        let me = std::process::id() as i32;
        let own: Vec<Retained<SCRunningApplication>> =
            unsafe { content.applications() }.iter().filter(|app| unsafe { app.processID() } == me).collect();
        if own.is_empty() && crate::overlay::layer_is_up() {
            eprintln!("note: macOS does not list this program's windows, so the model will see the on-screen layer");
        }
        let own = NSArray::from_retained_slice(&own);
        let filter = unsafe {
            SCContentFilter::initWithDisplay_excludingApplications_exceptingWindows(
                SCContentFilter::alloc(),
                &display,
                &own,
                &NSArray::new(),
            )
        };

        let config = unsafe { SCStreamConfiguration::new() };
        unsafe {
            config.setWidth(width as usize);
            config.setHeight(height as usize);
            config.setPixelFormat(kCVPixelFormatType_32BGRA);
            config.setMinimumFrameInterval(CMTime::new(1, max_fps.max(1) as i32));
            config.setShowsCursor(true);
            config.setQueueDepth(3);
        }

        let output = StreamOutput::new(sink);
        let queue = DispatchQueue::new("dev.openskydive.capture", None);
        let stream = unsafe {
            SCStream::initWithFilter_configuration_delegate(
                SCStream::alloc(),
                &filter,
                &config,
                Some(ProtocolObject::from_ref(&*output)),
            )
        };
        unsafe {
            stream.addStreamOutput_type_sampleHandlerQueue_error(
                ProtocolObject::from_ref(&*output),
                SCStreamOutputType::Screen,
                Some(&queue),
            )
        }
        .map_err(|e| anyhow!("cannot attach to the screen capture: {}", e.localizedDescription()))?;

        let (tx, rx) = mpsc::channel();
        let started = RcBlock::new(move |error: *mut NSError| {
            let _ = tx.send(describe(error));
        });
        unsafe { stream.startCaptureWithCompletionHandler(Some(&started)) };
        match rx.recv_timeout(Duration::from_secs(10)) {
            Ok(None) => {}
            Ok(Some(why)) => bail!("the screen capture did not start: {why}"),
            Err(_) => bail!("the screen capture did not start within 10 seconds"),
        }

        Ok(Self { stream, _output: output, _queue: queue })
    }
}

impl Drop for Feed {
    fn drop(&mut self) {
        // SAFETY: stopping a stream that is running or already stopped is allowed.
        unsafe { self.stream.stopCaptureWithCompletionHandler(None) };
    }
}
