//! Shortcuts on macOS: "cmd+s" as a virtual key code and modifier flags.
//!
//! The codes are those of the US keyboard layout, which is what shortcuts are
//! defined by on a Mac whatever layout is in use. Plain text never comes
//! through here: it is typed as Unicode, with no key codes at all.
//!
//! Nothing in this file touches the system, so its tests run on every platform.

use anyhow::{Result, bail};

pub const SHIFT: u64 = 1 << 17;
pub const CONTROL: u64 = 1 << 18;
pub const OPTION: u64 = 1 << 19;
pub const COMMAND: u64 = 1 << 20;

pub const RETURN: u16 = 36;
pub const TAB: u16 = 48;
pub const SPACE: u16 = 49;

/// A modifier's flag, and the code of its own key for when it is pressed alone.
fn modifier(name: &str) -> Option<(u64, u16)> {
    match name {
        "cmd" | "command" | "super" | "meta" | "win" | "windows" => Some((COMMAND, 55)),
        "shift" => Some((SHIFT, 56)),
        "alt" | "option" | "opt" => Some((OPTION, 58)),
        "ctrl" | "control" => Some((CONTROL, 59)),
        _ => None,
    }
}

fn named_key(name: &str) -> Option<u16> {
    Some(match name {
        "enter" | "return" => RETURN,
        "tab" => TAB,
        "space" | "spacebar" => SPACE,
        "backspace" => 51,
        "delete" | "del" => 117,
        "esc" | "escape" => 53,
        "up" | "arrowup" => 126,
        "down" | "arrowdown" => 125,
        "left" | "arrowleft" => 123,
        "right" | "arrowright" => 124,
        "home" => 115,
        "end" => 119,
        "pageup" | "page_up" | "pgup" => 116,
        "pagedown" | "page_down" | "pgdn" => 121,
        "f1" => 122,
        "f2" => 120,
        "f3" => 99,
        "f4" => 118,
        "f5" => 96,
        "f6" => 97,
        "f7" => 98,
        "f8" => 100,
        "f9" => 101,
        "f10" => 109,
        "f11" => 103,
        "f12" => 111,
        _ => return None,
    })
}

/// The key that carries a character, and whether Shift is needed to get it.
fn char_key(c: char) -> Option<(u16, bool)> {
    let plain = |code: u16| Some((code, false));
    let shifted = |code: u16| Some((code, true));
    match c.to_ascii_lowercase() {
        'a' => plain(0),
        's' => plain(1),
        'd' => plain(2),
        'f' => plain(3),
        'h' => plain(4),
        'g' => plain(5),
        'z' => plain(6),
        'x' => plain(7),
        'c' => plain(8),
        'v' => plain(9),
        'b' => plain(11),
        'q' => plain(12),
        'w' => plain(13),
        'e' => plain(14),
        'r' => plain(15),
        'y' => plain(16),
        't' => plain(17),
        '1' => plain(18),
        '2' => plain(19),
        '3' => plain(20),
        '4' => plain(21),
        '6' => plain(22),
        '5' => plain(23),
        '=' => plain(24),
        '9' => plain(25),
        '7' => plain(26),
        '-' => plain(27),
        '8' => plain(28),
        '0' => plain(29),
        ']' => plain(30),
        'o' => plain(31),
        'u' => plain(32),
        '[' => plain(33),
        'i' => plain(34),
        'p' => plain(35),
        'l' => plain(37),
        'j' => plain(38),
        '\'' => plain(39),
        'k' => plain(40),
        ';' => plain(41),
        '\\' => plain(42),
        ',' => plain(43),
        '/' => plain(44),
        'n' => plain(45),
        'm' => plain(46),
        '.' => plain(47),
        '`' => plain(50),
        '+' => shifted(24),
        '_' => shifted(27),
        '?' => shifted(44),
        ':' => shifted(41),
        _ => None,
    }
}

/// "cmd+shift+t" as `(key code, modifier flags)`.
pub fn parse_combo(combo: &str) -> Result<(u16, u64)> {
    let trimmed = combo.trim();
    if trimmed.is_empty() {
        bail!("empty key combination");
    }
    // "+" is also a key: "ctrl++" is Control and plus.
    let (mods, key) = if trimmed == "+" {
        ("", "+")
    } else if let Some(rest) = trimmed.strip_suffix("++") {
        (rest, "+")
    } else {
        match trimmed.rsplit_once('+') {
            Some((mods, key)) => (mods, key.trim()),
            None => ("", trimmed),
        }
    };

    let mut flags = 0u64;
    for name in mods.split('+').map(str::trim).filter(|m| !m.is_empty()) {
        match modifier(&name.to_ascii_lowercase()) {
            Some((flag, _)) => flags |= flag,
            None => bail!("unknown modifier {name:?} in {combo:?}"),
        }
    }

    let lower = key.to_ascii_lowercase();
    if let Some(code) = named_key(&lower) {
        return Ok((code, flags));
    }
    if let Some((flag, code)) = modifier(&lower) {
        return Ok((code, flags | flag));
    }
    let mut chars = key.chars();
    if let (Some(c), None) = (chars.next(), chars.next()) {
        if let Some((code, shift)) = char_key(c) {
            return Ok((code, if shift { flags | SHIFT } else { flags }));
        }
    }
    bail!("unknown key {key:?} in {combo:?}; a Mac has no such key")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_shortcuts_into_code_and_flags() {
        assert_eq!(parse_combo("cmd+s").unwrap(), (1, COMMAND));
        assert_eq!(parse_combo("Ctrl + Shift + T").unwrap(), (17, CONTROL | SHIFT));
        assert_eq!(parse_combo("Enter").unwrap(), (RETURN, 0));
        assert_eq!(parse_combo("F5").unwrap(), (96, 0));
        assert_eq!(parse_combo("super+space").unwrap(), (SPACE, COMMAND));
        assert_eq!(parse_combo("option+left").unwrap(), (123, OPTION));
        assert_eq!(parse_combo("S").unwrap(), (1, 0));
        // "+" is a key of its own, reached with Shift.
        assert_eq!(parse_combo("ctrl++").unwrap(), (24, CONTROL | SHIFT));
        assert_eq!(parse_combo("+").unwrap(), (24, SHIFT));
        // A modifier alone presses its own key.
        assert_eq!(parse_combo("shift").unwrap(), (56, SHIFT));
    }

    #[test]
    fn refuses_what_a_mac_cannot_press() {
        assert!(parse_combo("").is_err());
        assert!(parse_combo("ctrl+nosuchkey").is_err());
        assert!(parse_combo("hyper+s").is_err());
        assert!(parse_combo("insert").is_err());
    }
}
