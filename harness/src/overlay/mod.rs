//! The on-screen layer: what the harness is doing, where it is about to click, and whether
//! it may. The layer pauses the run as soon as the user touches the mouse or keyboard and
//! stops it on request.
//!
//! On GNOME the layer is the OpenSkydive Shell extension, reached over D-Bus (`linux.rs`).
//! On macOS the harness draws it itself, in windows that the screen capture leaves out
//! (`macos.rs`). Both are driven through the same `Overlay`.

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
pub use linux::{Overlay, StopWatcher};

#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
pub use macos::{DisplayRect, Overlay, layer_is_up, run_app, set_task_starter};

/// The layer's answer to "may I act now?", after any pause has ended.
#[derive(Debug, PartialEq)]
pub enum Permission {
    Go,
    /// The user took over and then pressed Resume. The screen may have changed
    /// in between, so the action that was about to happen is out of date.
    GoAfterPause,
    Stop,
}

