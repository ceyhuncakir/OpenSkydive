//! Names and characters to X11 keysyms, the unit Mutter's keyboard injection takes.

use anyhow::{Result, bail};

/// The keysym that types this character. Mutter finds the key and presses
/// Shift (or AltGr) itself; a character the active layout cannot produce is
/// dropped by Mutter.
pub fn keysym_for_char(c: char) -> u32 {
    match c {
        '\n' | '\r' => 0xff0d, // Return
        '\t' => 0xff09,        // Tab
        // Latin-1 keysyms equal their code points.
        ' '..='~' | '\u{a0}'..='\u{ff}' => c as u32,
        // Everything else uses the Unicode keysym range.
        _ => 0x0100_0000 + c as u32,
    }
}

/// The keysym for a key name such as "Enter", "ctrl" or "F5", or for a single character.
pub fn keysym_for_name(name: &str) -> Result<u32> {
    let lower = name.trim().to_ascii_lowercase();
    let sym = match lower.as_str() {
        "enter" | "return" => 0xff0d,
        "tab" => 0xff09,
        "esc" | "escape" => 0xff1b,
        "backspace" => 0xff08,
        "delete" | "del" => 0xffff,
        "insert" | "ins" => 0xff63,
        "space" | "spacebar" => 0x20,
        "up" | "arrowup" => 0xff52,
        "down" | "arrowdown" => 0xff54,
        "left" | "arrowleft" => 0xff51,
        "right" | "arrowright" => 0xff53,
        "home" => 0xff50,
        "end" => 0xff57,
        "pageup" | "page_up" | "pgup" => 0xff55,
        "pagedown" | "page_down" | "pgdn" => 0xff56,
        "menu" => 0xff67,
        "print" | "printscreen" => 0xff61,
        "ctrl" | "control" => 0xffe3,
        "shift" => 0xffe1,
        "alt" | "option" => 0xffe9,
        "super" | "meta" | "win" | "windows" | "cmd" | "command" => 0xffeb,
        _ => {
            if let Some(n) = lower.strip_prefix('f').and_then(|n| n.parse::<u32>().ok()) {
                if (1..=12).contains(&n) {
                    return Ok(0xffbe + n - 1);
                }
            }
            let mut chars = name.trim().chars();
            match (chars.next(), chars.next()) {
                (Some(c), None) => keysym_for_char(c),
                _ => bail!("unknown key name: {name:?}"),
            }
        }
    };
    Ok(sym)
}

/// Split a shortcut such as "ctrl+shift+t" into keysyms, in the order to press them.
pub fn parse_combo(combo: &str) -> Result<Vec<u32>> {
    let combo = combo.trim();
    if combo == "+" {
        return Ok(vec!['+' as u32]);
    }
    // "ctrl++" means Ctrl and the plus key.
    let (body, plus) = match combo.strip_suffix("++") {
        Some(rest) => (rest, true),
        None => (combo, false),
    };
    let mut syms = Vec::new();
    for part in body.split('+').filter(|p| !p.trim().is_empty()) {
        syms.push(keysym_for_name(part)?);
    }
    if plus {
        syms.push('+' as u32);
    }
    if syms.is_empty() {
        bail!("empty key combination");
    }
    Ok(syms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn characters() {
        assert_eq!(keysym_for_char('a'), 0x61);
        assert_eq!(keysym_for_char('A'), 0x41);
        assert_eq!(keysym_for_char('é'), 0xe9);
        assert_eq!(keysym_for_char('€'), 0x0100_20ac);
        assert_eq!(keysym_for_char('\n'), 0xff0d);
    }

    #[test]
    fn names_and_combos() {
        assert_eq!(keysym_for_name("Enter").unwrap(), 0xff0d);
        assert_eq!(keysym_for_name("F5").unwrap(), 0xffc2);
        assert_eq!(keysym_for_name("s").unwrap(), 0x73);
        assert_eq!(parse_combo("ctrl+s").unwrap(), vec![0xffe3, 0x73]);
        assert_eq!(parse_combo("Ctrl + Shift + T").unwrap(), vec![0xffe3, 0xffe1, 0x54]);
        assert_eq!(parse_combo("ctrl++").unwrap(), vec![0xffe3, 0x2b]);
        assert!(parse_combo("ctrl+nosuchkey").is_err());
        assert!(parse_combo("").is_err());
    }
}
