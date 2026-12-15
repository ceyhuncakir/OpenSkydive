//! Client for the model server: any OpenAI-compatible chat endpoint that serves a Holo model.

use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

pub struct Reply {
    /// Text the model wrote next to its tool calls. Often a short note.
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
    pub elapsed: Duration,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
}

pub struct Model {
    agent: ureq::Agent,
    base_url: String,
    name: String,
    /// Leave the model's reasoning on. Slower, but what H Company recommends for agent loops.
    pub think: bool,
    /// "required" (the model must call a tool; what H Company documents) or "auto".
    pub tool_choice: String,
}

impl Model {
    /// `name` is the served model name; `None` takes the first one the server lists.
    pub fn connect(base_url: &str, name: Option<String>, think: bool, tool_choice: String) -> Result<Self> {
        let config = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(600)))
            .http_status_as_error(false)
            .build();
        let agent = ureq::Agent::new_with_config(config);
        let base_url = base_url.trim_end_matches('/').to_string();
        let name = match name {
            Some(name) => name,
            None => {
                let listing: Value = agent
                    .get(&format!("{base_url}/models"))
                    .call()
                    .with_context(|| format!("cannot reach the model server at {base_url}"))?
                    .body_mut()
                    .read_json()?;
                listing["data"][0]["id"].as_str().context("the model server lists no models")?.to_string()
            }
        };
        Ok(Self { agent, base_url, name, think, tool_choice })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// One chat call for the next action.
    pub fn step(&self, messages: &[Value], tools: &Value) -> Result<Reply> {
        let body = json!({
            "model": self.name,
            "messages": messages,
            "tools": tools,
            "tool_choice": self.tool_choice,
            "max_tokens": if self.think { 2048 } else { 512 },
            // The settings H Company documents: 0.8 with reasoning, 0 for direct answers.
            "temperature": if self.think { 0.8 } else { 0.0 },
            "chat_template_kwargs": {"enable_thinking": self.think},
        });
        let started = Instant::now();
        let mut response = self
            .agent
            .post(&format!("{}/chat/completions", self.base_url))
            .send_json(&body)
            .context("the request to the model server failed")?;
        let status = response.status();
        let text = response.body_mut().read_to_string().context("cannot read the model server's answer")?;
        let elapsed = started.elapsed();
        let preview: String = text.chars().take(300).collect();
        if !status.is_success() {
            bail!("the model server answered {status}: {preview}");
        }
        let reply: Value = serde_json::from_str(&text)
            .with_context(|| format!("the model server's answer is not JSON: {preview}"))?;

        let message = &reply["choices"][0]["message"];
        let mut tool_calls = Vec::new();
        for (i, call) in message["tool_calls"].as_array().into_iter().flatten().enumerate() {
            let function = &call["function"];
            // Arguments arrive as a JSON string; some servers send an object.
            let arguments = match &function["arguments"] {
                Value::String(s) => serde_json::from_str(s).unwrap_or(Value::Null),
                other => other.clone(),
            };
            tool_calls.push(ToolCall {
                id: call["id"].as_str().map(str::to_string).unwrap_or_else(|| format!("call_{i}")),
                name: function["name"].as_str().unwrap_or_default().to_string(),
                arguments,
            });
        }
        Ok(Reply {
            content: message["content"].as_str().unwrap_or_default().trim().to_string(),
            tool_calls,
            elapsed,
            prompt_tokens: reply["usage"]["prompt_tokens"].as_u64(),
            completion_tokens: reply["usage"]["completion_tokens"].as_u64(),
        })
    }
}
