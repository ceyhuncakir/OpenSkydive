//! What the model can do: the tool list it is shown, and the actions its tool calls become.
//!
//! Coordinates follow the convention Holo models are trained on: integers in
//! [0, 1000], relative to the screenshot, origin top-left.

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

use crate::desktop::{Button, Desktop, Direction};

#[derive(Debug, PartialEq)]
pub enum Action {
    Click { x: f64, y: f64, button: Button, count: u32 },
    TypeText { text: String },
    PressKey { key: String },
    Scroll { x: f64, y: f64, direction: Direction, steps: u32 },
    Wait { seconds: f64 },
    /// The model says the task is done.
    Answer { content: String },
}

/// The tool schemas sent with every request.
pub fn tools() -> Value {
    let x = json!({"type": "integer", "description": "X coordinate as integer in [0, 1000]"});
    let y = json!({"type": "integer", "description": "Y coordinate as integer in [0, 1000]"});
    let element = json!({"type": "string", "description": "Detailed description of the target UI element"});
    let tool = |name: &str, description: &str, properties: Value, required: &[&str]| {
        json!({"type": "function", "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        }})
    };
    let point = json!({"element": element, "x": x, "y": y});
    json!([
        tool("click", "Click at (x, y) coordinates", point.clone(), &["element", "x", "y"]),
        tool("double_click", "Double-click at (x, y) coordinates", point.clone(), &["element", "x", "y"]),
        tool("right_click", "Right-click at (x, y) coordinates", point, &["element", "x", "y"]),
        tool("type_text", "Type text at the keyboard focus", json!({"text": {"type": "string"}}), &["text"]),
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
        "type_text" => Ok(Action::TypeText { text: text("text")? }),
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
            Action::TypeText { text } => desktop.type_text(text),
            Action::PressKey { key } => desktop.press_key(key),
            Action::Scroll { x, y, direction, steps } => desktop.scroll(px(*x), py(*y), *direction, *steps),
            Action::Wait { seconds } => {
                std::thread::sleep(std::time::Duration::from_secs_f64(*seconds));
                Ok(())
            }
            Action::Answer { .. } => Ok(()),
        }
    }

    /// Where a pointer action lands, in the model's [0, 1000] coordinates.
    pub fn point(&self) -> Option<(f64, f64)> {
        match self {
            Action::Click { x, y, .. } | Action::Scroll { x, y, .. } => Some((*x, *y)),
            _ => None,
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
            Action::TypeText { text } => format!("type {text:?}"),
            Action::PressKey { key } => format!("press {key}"),
            Action::Scroll { x, y, direction, .. } => format!("scroll {direction:?} at ({x:.0}, {y:.0})").to_lowercase(),
            Action::Wait { seconds } => format!("wait {seconds:.1} s"),
            Action::Answer { content } => format!("answer: {content}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_tool_calls() {
        let a = parse("click", &json!({"element": "Save", "x": 500, "y": 250})).unwrap();
        assert_eq!(a, Action::Click { x: 500.0, y: 250.0, button: Button::Left, count: 1 });
        let a = parse("double_click", &json!({"element": "file", "x": "10", "y": "20"})).unwrap();
        assert_eq!(a, Action::Click { x: 10.0, y: 20.0, button: Button::Left, count: 2 });
        let a = parse("type_text", &json!({"text": "hello"})).unwrap();
        assert_eq!(a, Action::TypeText { text: "hello".into() });
        let a = parse("scroll", &json!({"x": 1, "y": 2, "direction": "Down"})).unwrap();
        assert_eq!(a, Action::Scroll { x: 1.0, y: 2.0, direction: Direction::Down, steps: 3 });
    }

    #[test]
    fn rejects_bad_tool_calls() {
        assert!(parse("click", &json!({"x": 1500, "y": 10})).is_err()); // outside [0, 1000]
        assert!(parse("click", &json!({"x": 10})).is_err()); // y missing
        assert!(parse("scroll", &json!({"x": 1, "y": 2, "direction": "sideways"})).is_err());
        assert!(parse("launch_missiles", &json!({})).is_err());
    }

    #[test]
    fn every_tool_in_the_list_parses() {
        // The list shown to the model and the parser must not drift apart.
        for tool in tools().as_array().unwrap() {
            let name = tool["function"]["name"].as_str().unwrap();
            let args = json!({"element": "e", "x": 1, "y": 1, "text": "t", "key": "Enter",
                              "direction": "up", "seconds": 1, "content": "c"});
            assert!(parse(name, &args).is_ok(), "tool {name} is listed but does not parse");
        }
    }
}
