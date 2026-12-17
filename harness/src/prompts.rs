//! Everything the harness tells a model, as one JSON document.
//!
//! Training data has to carry the same instructions, word for word, that the model is given
//! when it runs. So the data builder (`train/build.py`) does not keep its own copy: it reads
//! what `openskydive prompts` prints. The files `train/prompts.linux.json` and
//! `train/prompts.macos.json` are that output, and a test fails when they fall behind.

use serde_json::{Value, json};

use crate::{actions, agent, model, plan_loop};

/// Stands in for the element description in the grounding prompt.
pub const TARGET_PLACEHOLDER: &str = "{target}";

/// The prompts and tool lists for a Mac (`mac`) or for any other system.
pub fn export(mac: bool) -> Value {
    json!({
        "platform": if mac { "macos" } else { "linux" },
        "coordinates": "integers in [0, 1000], relative to the image that was sent, origin top-left",
        "ground": {
            "prompt": model::ground_prompt(TARGET_PLACEHOLDER),
            "placeholder": TARGET_PLACEHOLDER,
            "answer_schema": model::xy_schema(),
            "thinking": false,
            "max_tokens": 32,
        },
        "agent": {
            "system": agent::system_prompt(mac),
            "observation_prefix": agent::OBSERVATION_PREFIX,
            "tools": actions::tools(false),
            "tools_compact": actions::tools(true),
        },
        "planner": {
            "system": plan_loop::planner_system_prompt_for(mac, false),
            "system_with_shell": plan_loop::planner_system_prompt_for(mac, true),
            "observation_prefix": agent::OBSERVATION_PREFIX,
            "tools": plan_loop::semantic_tools(false),
            "tools_with_shell": plan_loop::semantic_tools(true),
        },
    })
}

/// The exported document as the text that is written to the files under `train/`.
pub fn export_text(mac: bool) -> String {
    let mut text = serde_json::to_string_pretty(&export(mac)).expect("prompts are plain JSON");
    text.push('\n');
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    const REFRESH: &str = "the harness prompts changed: run \
        `openskydive prompts --platform linux > train/prompts.linux.json` and \
        `openskydive prompts --platform macos > train/prompts.macos.json`, \
        then rebuild the training data";

    #[test]
    fn exported_files_match_the_harness() {
        assert_eq!(export_text(false), include_str!("../../train/prompts.linux.json"), "{REFRESH}");
        assert_eq!(export_text(true), include_str!("../../train/prompts.macos.json"), "{REFRESH}");
    }

    #[test]
    fn only_the_mac_export_mentions_cmd() {
        let linux = export_text(false);
        let mac = export_text(true);
        assert!(!linux.contains("This computer is a Mac"));
        assert!(mac.contains("This computer is a Mac"));
        assert!(!mac.contains("a Linux desktop"));
    }

    #[test]
    fn the_grounding_prompt_ends_with_the_target() {
        let prompt = model::ground_prompt("Save button");
        assert!(prompt.ends_with("Your target is:\nSave button"));
        let exported = export(false);
        let template = exported["ground"]["prompt"].as_str().unwrap();
        assert_eq!(template.replace(TARGET_PLACEHOLDER, "Save button"), prompt);
    }
}
