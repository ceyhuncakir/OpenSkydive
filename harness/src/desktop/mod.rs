//! The desktop the agent works on: one monitor to look at, and a mouse and keyboard to use on it.
//!
//! Each system has its own way in. On GNOME it is a Mutter remote-desktop session
//! (`linux.rs`); on macOS it is ScreenCaptureKit and Quartz events (`macos.rs`).
//! Both give the same `Desktop`, and the rest of the harness does not know which.

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
pub use linux::{Desktop, list_monitors};

#[cfg(any(target_os = "macos", test))]
mod mac_keys;
#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
pub use macos::{Desktop, EVENT_TAG, list_monitors};

/// Added to the model's instructions where the system differs from what it assumes.
#[cfg(target_os = "macos")]
pub const PLATFORM_NOTE: &str = " This computer is a Mac: shortcuts use cmd where other systems \
use ctrl (cmd+s, cmd+c, cmd+v, cmd+a), and cmd+space opens Spotlight to start an app.";
#[cfg(not(target_os = "macos"))]
pub const PLATFORM_NOTE: &str = "";

#[derive(Clone, Debug, PartialEq)]
pub struct MonitorInfo {
    pub connector: String,
    pub vendor: String,
    pub product: String,
    pub width: i32,
    pub height: i32,
    pub refresh_hz: f64,
    pub x: i32,
    pub y: i32,
    pub scale: f64,
    pub primary: bool,
}

impl MonitorInfo {
    pub fn format_row(&self) -> String {
        let model = [self.vendor.trim(), self.product.trim()]
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        let primary_tag = if self.primary { " [primary]" } else { "" };
        let desc = if model.is_empty() { String::new() } else { format!(" ({model})") };
        format!(
            "{}: {}x{}@{:.0}Hz at ({}, {}) scale {:.2}{}{}",
            self.connector, self.width, self.height, self.refresh_hz, self.x, self.y, self.scale, primary_tag, desc
        )
    }
}

/// Which desktop to connect to.
#[derive(Clone, Debug)]
pub enum Target {
    /// The hidden desktop started by `harness/test-desktop.sh`. GNOME only.
    Test,
    /// The desktop the user is sitting at.
    Live,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Button {
    Left,
    Right,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Direction {
    Up,
    Down,
    Left,
    Right,
}

#[cfg(any(target_os = "linux", test))]
pub(crate) fn should_paste(text: &str) -> bool {
    if text.is_empty() {
        return false;
    }
    text.chars().any(|c| !matches!(c, ' '..='~' | '\n' | '\r' | '\t'))
        || text.chars().count() >= 12
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn should_paste_selects_long_and_non_ascii() {
        assert!(!should_paste(""));
        assert!(!should_paste("hello"));
        assert!(should_paste("Ada Lovelace"));
        assert!(should_paste("café"));
        assert!(should_paste("€"));
        assert!(!should_paste("line1\nline2"));
        assert!(should_paste("hello world!"));
    }

    #[test]
    fn formats_monitor_row() {
        let m = MonitorInfo {
            connector: "DP-3".into(),
            vendor: "BNQ".into(),
            product: "ZOWIE XL LCD".into(),
            width: 1920,
            height: 1080,
            refresh_hz: 239.76,
            x: 1080,
            y: 449,
            scale: 1.0,
            primary: true,
        };
        assert_eq!(
            m.format_row(),
            "DP-3: 1920x1080@240Hz at (1080, 449) scale 1.00 [primary] (BNQ ZOWIE XL LCD)"
        );
    }
}
