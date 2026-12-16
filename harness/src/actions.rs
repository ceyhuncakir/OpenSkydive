//! What the model can do: the tool list it is shown, and the actions its tool calls become.
//!
//! Coordinates follow the convention Holo models are trained on: integers in
//! [0, 1000], relative to the screenshot, origin top-left.

use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

use crate::desktop::{Button, Desktop, Direction};

#[derive(Debug, PartialEq)]
pub enum Action {
    Click { x: f64, y: f64, button: Button, count: u32 },
    /// Click the field at (x, y), then type (and optionally press Enter). The click is part of the
    /// action because models otherwise type without checking where the keyboard focus is, and the
    /// keys land on whatever has it: a focused Delete button takes a space as a press.
    TypeText { x: f64, y: f64, text: String, press_enter: bool },
    /// Type into the currently focused element immediately after a preceding click in a plan.
    TypeFocused { text: String, press_enter: bool },
    PressKey { key: String },
    Scroll { x: f64, y: f64, direction: Direction, steps: u32 },
    Wait { seconds: f64 },
    /// Show a visual highlight + callout without clicking.
    Annotate { x: f64, y: f64, label: String },
    /// The model says the task is done.
    Answer { content: String },
}

/// The tool schemas sent with every request.
///
/// When `compact` is true, omit `element` descriptions from pointer tools to save decode tokens.
pub fn tools(compact: bool) -> Value {
    let x = json!({"type": "integer", "description": "X coordinate as integer in [0, 1000]"});
    let y = json!({"type": "integer", "description": "Y coordinate as integer in [0, 1000]"});
    let element = json!({"type": "string", "description": "Short label of the target UI element"});
    let tool = |name: &str, description: &str, properties: Value, required: &[&str]| {
        json!({"type": "function", "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        }})
    };
    let (point, point_req): (Value, &[&str]) = if compact {
        (json!({"x": x, "y": y}), &["x", "y"])
    } else {
        (json!({"element": element, "x": x, "y": y}), &["element", "x", "y"])
    };
    let (type_props, type_req): (Value, &[&str]) = if compact {
        (
            json!({
                "x": x,
                "y": y,
                "text": {"type": "string", "description": "The text to type"},
                "press_enter": {"type": "boolean", "description": "Press Enter after typing"},
            }),
            &["x", "y", "text"],
        )
    } else {
        (
            json!({
                "element": element,
                "x": x,
                "y": y,
                "text": {"type": "string", "description": "The text to type"},
                "press_enter": {"type": "boolean", "description": "Press Enter after typing"},
            }),
            &["element", "x", "y", "text"],
        )
    };
    json!([
        tool("click", "Click at (x, y) coordinates", point.clone(), point_req),
        tool("double_click", "Double-click at (x, y) coordinates", point.clone(), point_req),
        tool("right_click", "Right-click at (x, y) coordinates", point, point_req),
        tool("type_text", "Click the text field at (x, y), then type the text into it", type_props, type_req),
        tool(
            "press_key",
            "Press a key or shortcut, such as Enter, Escape or ctrl+s",
            json!({"key": {"type": "string"}}),
            &["key"],
        ),
        tool(
            "scroll",
            "Scroll the mouse wheel at (x, y)",
            json!({"x": x, "y": y, "direction": {"type": "string", "enum": ["up", "down", "left", "right"]}}),
            &["x", "y", "direction"],
        ),
        tool(
            "wait",
            "Wait for the screen to finish loading",
            json!({"seconds": {"type": "number", "description": "How long to wait, at most 10"}}),
            &["seconds"],
        ),
        tool(
            "answer",
            "Provide a final answer",
            json!({"content": {"type": "string", "description": "The answer content"}}),
            &["content"],
        ),
    ])
}

pub(crate) fn parse_optional_bool(args: &Value, name: &str, key: &str) -> Result<bool> {
    let Some(v) = args.get(key) else { return Ok(false) };
    if v.is_null() {
        return Ok(false);
    }
    if let Some(b) = v.as_bool() {
        return Ok(b);
    }
    if let Some(s) = v.as_str() {
        if s.trim().eq_ignore_ascii_case("true") {
            return Ok(true);
        }
        if s.trim().eq_ignore_ascii_case("false") {
            return Ok(false);
        }
    }
    bail!("{name}: argument {key:?} is not a boolean");
}

/// Turn one tool call into an action. Errors describe what the model got wrong.
pub fn parse(name: &str, args: &Value) -> Result<Action> {
    // Small models sometimes send numbers as strings.
    let number = |key: &str| -> Result<f64> {
        let v = args.get(key).with_context(|| format!("{name}: missing argument {key:?}"))?;
        v.as_f64()
            .or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
            .with_context(|| format!("{name}: argument {key:?} is not a number"))
    };
    let text = |key: &str| -> Result<String> {
        Ok(args
            .get(key)
            .and_then(Value::as_str)
            .with_context(|| format!("{name}: missing text argument {key:?}"))?
            .to_string())
    };
    let coordinate = |key: &str| -> Result<f64> {
        let v = number(key)?;
        if !(0.0..=1000.0).contains(&v) {
            bail!("{name}: {key} = {v} is outside [0, 1000]");
        }
        Ok(v)
    };
    let click = |button, count| -> Result<Action> {
        Ok(Action::Click { x: coordinate("x")?, y: coordinate("y")?, button, count })
    };
    match name {
        "click" => click(Button::Left, 1),
        "double_click" => click(Button::Left, 2),
        "right_click" => click(Button::Right, 1),
        "type_text" => Ok(Action::TypeText {
            x: coordinate("x")?,
            y: coordinate("y")?,
            text: text("text")?,
            press_enter: parse_optional_bool(args, name, "press_enter")?,
        }),
        "press_key" => Ok(Action::PressKey { key: text("key")? }),
        "scroll" => {
            let direction = match text("direction")?.to_ascii_lowercase().as_str() {
                "up" => Direction::Up,
                "down" => Direction::Down,
                "left" => Direction::Left,
                "right" => Direction::Right,
                other => bail!("scroll: unknown direction {other:?}"),
            };
            Ok(Action::Scroll { x: coordinate("x")?, y: coordinate("y")?, direction, steps: 3 })
        }
        "wait" => Ok(Action::Wait { seconds: number("seconds")?.clamp(0.0, 10.0) }),
        "annotate" => {
            let label = args
                .get("label")
                .or_else(|| args.get("text"))
                .or_else(|| args.get("element"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("here")
                .to_string();
            Ok(Action::Annotate { x: coordinate("x")?, y: coordinate("y")?, label })
        }
        "answer" => Ok(Action::Answer { content: text("content")? }),
        other => bail!("unknown tool {other:?}"),
    }
}

impl Action {
    /// Carry the action out on the desktop. `Answer` does nothing here.
    pub fn execute(&self, desktop: &Desktop) -> Result<()> {
        // Model coordinates are relative to the screenshot; the pointer works in monitor pixels.
        let px = |x: f64| x / 1000.0 * desktop.width as f64;
        let py = |y: f64| y / 1000.0 * desktop.height as f64;
        match self {
            Action::Click { x, y, button, count } => desktop.click(px(*x), py(*y), *button, *count),
            Action::TypeText { x, y, text, press_enter } => {
                desktop.click(px(*x), py(*y), Button::Left, 1)?;
                // Let the field take the focus before the keys arrive.
                std::thread::sleep(Duration::from_millis(80));
                desktop.type_text(text)?;
                if *press_enter {
                    std::thread::sleep(Duration::from_millis(30));
                    desktop.press_key("Enter")?;
                }
                Ok(())
            }
            Action::TypeFocused { text, press_enter } => {
                std::thread::sleep(Duration::from_millis(80));
                desktop.type_text(text)?;
                if *press_enter {
                    std::thread::sleep(Duration::from_millis(30));
                    desktop.press_key("Enter")?;
                }
                Ok(())
            }
            Action::PressKey { key } => desktop.press_key(key),
            Action::Scroll { x, y, direction, steps } => desktop.scroll(px(*x), py(*y), *direction, *steps),
            Action::Wait { seconds } => {
                std::thread::sleep(Duration::from_secs_f64(*seconds));
                Ok(())
            }
            Action::Answer { .. } | Action::Annotate { .. } => Ok(()),
        }
    }

    /// How long to wait for the screen to settle after this action: `(quiet, max)`.
    pub fn settle_timings(&self) -> (Duration, Duration) {
        match self {
            Action::Wait { .. } | Action::Answer { .. } => {
                (Duration::ZERO, Duration::from_millis(500))
            }
            Action::Annotate { .. } => (Duration::ZERO, Duration::from_millis(300)),
            Action::TypeText { press_enter: false, .. }
            | Action::TypeFocused { press_enter: false, .. } => {
                (Duration::from_millis(100), Duration::from_millis(800))
            }
            Action::Scroll { .. } => (Duration::from_millis(150), Duration::from_millis(1200)),
            Action::PressKey { key } => {
                let lower = key.to_ascii_lowercase();
                if lower == "enter" || lower == "return" || lower.contains('+') {
                    (Duration::from_millis(180), Duration::from_millis(1500))
                } else {
                    (Duration::from_millis(150), Duration::from_millis(1200))
                }
            }
            Action::Click { .. }
            | Action::TypeText { press_enter: true, .. }
            | Action::TypeFocused { press_enter: true, .. } => {
                (Duration::from_millis(180), Duration::from_millis(1500))
            }
        }
    }

    /// Where a pointer action lands, in the model's [0, 1000] coordinates.
    pub fn point(&self) -> Option<(f64, f64)> {
        match self {
            Action::Click { x, y, .. } | Action::Scroll { x, y, .. } | Action::TypeText { x, y, .. } => Some((*x, *y)),
            _ => None,
        }
    }

    /// What the action is, in the user's words, for the on-screen layer: "Clicking Save button".
    /// `label` names the thing acted on, when the model gave it a name. No coordinates:
    /// the layer shows the place itself.
    pub fn headline(&self, label: Option<&str>) -> String {
        let label = label.map(|l| shorten(l, 40)).filter(|l| !l.is_empty());
        let with = |verb: &str, joiner: &str| match &label {
            Some(l) => format!("{verb}{joiner}{l}"),
            None => verb.to_string(),
        };
        match self {
            Action::Click { button: Button::Right, .. } => with("Right-clicking", " "),
            Action::Click { count: 2, .. } => with("Double-clicking", " "),
            Action::Click { .. } => with("Clicking", " "),
            Action::TypeText { text, .. } => with(&format!("Typing “{}”", shorten(text, 28)), " into "),
            Action::TypeFocused { text, .. } => format!("Typing “{}”", shorten(text, 28)),
            Action::PressKey { key } => format!("Pressing {}", pretty_key(key)),
            Action::Scroll { direction, .. } => {
                with(&format!("Scrolling {}", format!("{direction:?}").to_lowercase()), " in ")
            }
            Action::Wait { seconds } => format!("Waiting {seconds:.0} s"),
            Action::Annotate { label: callout, .. } => match &label {
                Some(l) => format!("Pointing at {l}"),
                None => format!("Pointing at {}", shorten(callout, 40)),
            },
            Action::Answer { .. } => "Finishing".to_string(),
        }
    }

    /// One line for the log and the confirmation prompt.
    pub fn describe(&self) -> String {
        match self {
            Action::Click { x, y, button, count } => {
                let kind = match (button, count) {
                    (Button::Right, _) => "right-click",
                    (_, 2) => "double-click",
                    _ => "click",
                };
                format!("{kind} at ({x:.0}, {y:.0})")
            }
            Action::TypeText { x, y, text, press_enter: true } => {
                format!("click ({x:.0}, {y:.0}), type {text:?}, and press Enter")
            }
            Action::TypeText { x, y, text, press_enter: false } => {
                format!("click ({x:.0}, {y:.0}) and type {text:?}")
            }
            Action::TypeFocused { text, press_enter: true } => {
                format!("type {text:?} and press Enter")
            }
            Action::TypeFocused { text, press_enter: false } => {
                format!("type {text:?}")
            }
            Action::PressKey { key } => format!("press {key}"),
            Action::Scroll { x, y, direction, .. } => format!("scroll {direction:?} at ({x:.0}, {y:.0})").to_lowercase(),
            Action::Wait { seconds } => format!("wait {seconds:.1} s"),
            Action::Annotate { x, y, label } => format!("annotate ({x:.0}, {y:.0}): {label}"),
            Action::Answer { content } => format!("answer: {content}"),
        }
    }
}

/// One line, at most `max` characters, cut with an ellipsis.
fn shorten(text: &str, max: usize) -> String {
    let line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if line.chars().count() <= max {
        return line;
    }
    let cut: String = line.chars().take(max.saturating_sub(1)).collect();
    format!("{}…", cut.trim_end())
}

/// "ctrl+s" as "Ctrl+S": each part of a shortcut with a capital.
fn pretty_key(combo: &str) -> String {
    combo
        .split('+')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().chain(chars).collect::<String>(),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join("+")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headlines_read_like_a_person_wrote_them() {
        let click = Action::Click { x: 1.0, y: 2.0, button: Button::Left, count: 1 };
        assert_eq!(click.headline(Some("Save button")), "Clicking Save button");
        assert_eq!(click.headline(None), "Clicking");
        assert_eq!(click.headline(Some("   ")), "Clicking");
        let double = Action::Click { x: 1.0, y: 2.0, button: Button::Left, count: 2 };
        assert_eq!(double.headline(Some("report.pdf")), "Double-clicking report.pdf");
        let right = Action::Click { x: 1.0, y: 2.0, button: Button::Right, count: 1 };
        assert_eq!(right.headline(Some("Click pad")), "Right-clicking Click pad");
        let typed = Action::TypeText { x: 1.0, y: 2.0, text: "Grace Hopper".into(), press_enter: true };
        assert_eq!(typed.headline(Some("Name field")), "Typing “Grace Hopper” into Name field");
        let long = Action::TypeFocused { text: "a ".repeat(40), press_enter: false };
        assert!(long.headline(None).chars().count() <= 28 + "Typing “”".chars().count());
        assert!(long.headline(None).ends_with("…”"));
        assert_eq!(Action::PressKey { key: "ctrl+shift+s".into() }.headline(None), "Pressing Ctrl+Shift+S");
        assert_eq!(Action::PressKey { key: "Enter".into() }.headline(None), "Pressing Enter");
        let scroll = Action::Scroll { x: 1.0, y: 2.0, direction: Direction::Down, steps: 3 };
        assert_eq!(scroll.headline(Some("item list")), "Scrolling down in item list");
        let pin = Action::Annotate { x: 1.0, y: 2.0, label: "Click here to save".into() };
        assert_eq!(pin.headline(Some("Save button")), "Pointing at Save button");
        assert_eq!(pin.headline(None), "Pointing at Click here to save");
    }

    #[test]
    fn parses_tool_calls() {
        let a = parse("click", &json!({"element": "Save", "x": 500, "y": 250})).unwrap();
        assert_eq!(a, Action::Click { x: 500.0, y: 250.0, button: Button::Left, count: 1 });
        let a = parse("double_click", &json!({"element": "file", "x": "10", "y": "20"})).unwrap();
        assert_eq!(a, Action::Click { x: 10.0, y: 20.0, button: Button::Left, count: 2 });
        let a = parse("type_text", &json!({"element": "Name field", "x": 300, "y": 200, "text": "hello"})).unwrap();
        assert_eq!(a, Action::TypeText { x: 300.0, y: 200.0, text: "hello".into(), press_enter: false });
        let a = parse("type_text", &json!({"x": 300, "y": 200, "text": "hello", "press_enter": true})).unwrap();
        assert_eq!(a, Action::TypeText { x: 300.0, y: 200.0, text: "hello".into(), press_enter: true });
        let a = parse("type_text", &json!({"x": 300, "y": 200, "text": "hello", "press_enter": "true"})).unwrap();
        assert_eq!(a, Action::TypeText { x: 300.0, y: 200.0, text: "hello".into(), press_enter: true });
        // Typing without saying where is refused, so the model has to aim.
        assert!(parse("type_text", &json!({"text": "hello"})).is_err());
        let a = parse("scroll", &json!({"x": 1, "y": 2, "direction": "Down"})).unwrap();
        assert_eq!(a, Action::Scroll { x: 1.0, y: 2.0, direction: Direction::Down, steps: 3 });
    }

    #[test]
    fn rejects_bad_tool_calls() {
        assert!(parse("click", &json!({"x": 1500, "y": 10})).is_err()); // outside [0, 1000]
        assert!(parse("click", &json!({"x": 10})).is_err()); // y missing
        assert!(parse("scroll", &json!({"x": 1, "y": 2, "direction": "sideways"})).is_err());
        assert!(parse("type_text", &json!({"x": 1, "y": 2, "text": "a", "press_enter": "maybe"})).is_err());
        assert!(parse("launch_missiles", &json!({})).is_err());
    }

    #[test]
    fn every_tool_in_the_list_parses() {
        // The list shown to the model and the parser must not drift apart.
        for compact in [false, true] {
            for tool in tools(compact).as_array().unwrap() {
                let name = tool["function"]["name"].as_str().unwrap();
                let args = json!({"element": "e", "x": 1, "y": 1, "text": "t", "key": "Enter",
                                  "direction": "up", "seconds": 1, "content": "c"});
                assert!(parse(name, &args).is_ok(), "tool {name} (compact={compact}) does not parse");
            }
        }
    }

    #[test]
    fn compact_tools_omit_element() {
        let standard = tools(false);
        let compact = tools(true);
        assert!(standard[0]["function"]["parameters"]["properties"].get("element").is_some());
        assert!(compact[0]["function"]["parameters"]["properties"].get("element").is_none());
        assert!(compact[3]["function"]["parameters"]["properties"].get("element").is_none());
        assert!(compact[3]["function"]["parameters"]["properties"].get("press_enter").is_some());
    }
}
