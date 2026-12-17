//! Client for the model server: any OpenAI-compatible chat endpoint.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

#[derive(Debug)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

#[derive(Debug)]
pub struct Reply {
    /// Text the model wrote next to its tool calls. Often a short note.
    pub content: String,
    /// Model reasoning text when thinking is enabled.
    pub reasoning: String,
    pub tool_calls: Vec<ToolCall>,
    pub elapsed: Duration,
    pub ttft: Option<Duration>,
    #[allow(dead_code)]
    pub prompt_tokens: Option<u64>,
    #[allow(dead_code)]
    pub completion_tokens: Option<u64>,
    pub cached_tokens: Option<u64>,
}

#[derive(Debug)]
pub enum StepResult {
    Reply(Reply),
    Cancelled,
}

#[derive(Debug)]
pub struct GroundReply {
    pub x: f64,
    pub y: f64,
    pub elapsed: Duration,
    pub ttft: Option<Duration>,
    #[allow(dead_code)]
    pub prompt_tokens: Option<u64>,
    #[allow(dead_code)]
    pub completion_tokens: Option<u64>,
}

#[derive(Debug)]
pub enum GroundResult {
    Point(GroundReply),
    Cancelled,
}

pub struct ModelConfig {
    pub base_url: String,
    pub name: Option<String>,
    pub api_key: Option<String>,
    pub tool_choice: String,
    pub max_tokens: Option<u32>,
    pub send_chat_template_kwargs: bool,
}

pub struct Model {
    agent: ureq::Agent,
    base_url: String,
    name: String,
    api_key: Option<String>,
    /// "required" (the model must call a tool; what H Company documents) or "auto".
    pub tool_choice: String,
    max_tokens: Option<u32>,
    send_chat_template_kwargs: AtomicBool,
    send_structured_outputs: AtomicBool,
}

impl Model {
    /// Connect to an OpenAI-compatible endpoint. `cfg.name == None` picks the first listed model.
    pub fn connect(cfg: ModelConfig) -> Result<Self> {
        let config = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(600)))
            .http_status_as_error(false)
            .build();
        let agent = ureq::Agent::new_with_config(config);
        let base_url = cfg.base_url.trim_end_matches('/').to_string();
        let api_key = cfg.api_key.filter(|k| !k.trim().is_empty());
        let name = match cfg.name {
            Some(name) => name,
            None => {
                let mut req = agent.get(&format!("{base_url}/models"));
                if let Some(key) = &api_key {
                    req = req.header("Authorization", &format!("Bearer {key}"));
                }
                let mut resp = req
                    .call()
                    .with_context(|| format!("cannot reach the model server at {base_url}"))?;
                let status = resp.status();
                if !status.is_success() {
                    let body = resp.body_mut().read_to_string().unwrap_or_default();
                    let preview: String = body.chars().take(300).collect();
                    bail!("the model server answered {status} on /models: {preview}");
                }
                let listing: Value = resp.body_mut().read_json()?;
                listing["data"][0]["id"]
                    .as_str()
                    .context("the model server lists no models")?
                    .to_string()
            }
        };
        Ok(Self {
            agent,
            base_url,
            name,
            api_key,
            tool_choice: cfg.tool_choice,
            max_tokens: cfg.max_tokens,
            send_chat_template_kwargs: AtomicBool::new(cfg.send_chat_template_kwargs),
            send_structured_outputs: AtomicBool::new(true),
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    fn build_payload(&self, messages: &[Value], tools: &Value, think: bool, with_kwargs: bool) -> Value {
        let max_tokens = self.max_tokens.unwrap_or(if think { 1024 } else { 512 });
        let mut body = json!({
            "model": self.name,
            "messages": messages,
            "tools": tools,
            "tool_choice": self.tool_choice,
            "max_tokens": max_tokens,
            // The settings H Company documents: 0.8 with reasoning, 0 for direct answers.
            "temperature": if think { 0.8 } else { 0.0 },
            "stream": true,
            "stream_options": {"include_usage": true},
        });
        if with_kwargs {
            body["chat_template_kwargs"] = json!({"enable_thinking": think});
        }
        body
    }

    /// One streaming chat call for the next action. Checks `is_cancelled` between streamed chunks.
    pub fn step(
        &self,
        messages: &[Value],
        tools: &Value,
        think: bool,
        is_cancelled: impl Fn() -> bool,
    ) -> Result<StepResult> {
        self.send_chat_request(
            |with_kwargs, _| self.build_payload(messages, tools, think, with_kwargs),
            is_cancelled,
        )
    }

    /// Single-shot visual grounding: locate `target` on `image_data_uri` and return `[0, 1000]` coordinates.
    pub fn ground(
        &self,
        image_data_uri: &str,
        target: &str,
        is_cancelled: impl Fn() -> bool,
    ) -> Result<GroundResult> {
        let schema = xy_schema();
        let prompt = ground_prompt(target);
        let messages = vec![json!({
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_data_uri}},
                {"type": "text", "text": prompt},
            ],
        })];
        let step_result = self.send_chat_request(
            |with_kwargs, with_structured| {
                let mut body = json!({
                    "model": self.name,
                    "messages": messages,
                    "max_tokens": 32,
                    "temperature": 0.0,
                    "stream": true,
                    "stream_options": {"include_usage": true},
                });
                if with_kwargs {
                    body["chat_template_kwargs"] = json!({"enable_thinking": false});
                }
                if with_structured {
                    body["structured_outputs"] = json!({"json": schema});
                }
                body
            },
            is_cancelled,
        )?;
        match step_result {
            StepResult::Cancelled => Ok(GroundResult::Cancelled),
            StepResult::Reply(reply) => {
                let (x, y) = parse_ground_point(&reply.content)?;
                Ok(GroundResult::Point(GroundReply {
                    x,
                    y,
                    elapsed: reply.elapsed,
                    ttft: reply.ttft,
                    prompt_tokens: reply.prompt_tokens,
                    completion_tokens: reply.completion_tokens,
                }))
            }
        }
    }

    fn send_chat_request(
        &self,
        build_body: impl Fn(bool, bool) -> Value,
        is_cancelled: impl Fn() -> bool,
    ) -> Result<StepResult> {
        if is_cancelled() {
            return Ok(StepResult::Cancelled);
        }
        let started = Instant::now();
        let mut with_kwargs = self.send_chat_template_kwargs.load(Ordering::Relaxed);
        let mut with_structured = self.send_structured_outputs.load(Ordering::Relaxed);
        let mut response = loop {
            let body = build_body(with_kwargs, with_structured);
            let mut req = self.agent.post(&format!("{}/chat/completions", self.base_url));
            if let Some(key) = &self.api_key {
                req = req.header("Authorization", &format!("Bearer {key}"));
            }
            let mut resp = req.send_json(&body).context("the request to the model server failed")?;
            let status = resp.status();
            if status.is_success() {
                break resp;
            }
            let text = resp.body_mut().read_to_string().unwrap_or_default();
            if status.as_u16() == 400 {
                if with_kwargs && rejects_field(&text, "chat_template_kwargs") {
                    self.send_chat_template_kwargs.store(false, Ordering::Relaxed);
                    with_kwargs = false;
                    continue;
                }
                if with_structured && rejects_field(&text, "structured_outputs") {
                    self.send_structured_outputs.store(false, Ordering::Relaxed);
                    with_structured = false;
                    continue;
                }
            }
            let preview: String = text.chars().take(300).collect();
            bail!("the model server answered {status}: {preview}");
        };

        let is_sse = response
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|ct| ct.to_ascii_lowercase().contains("text/event-stream"));

        if !is_sse {
            let mut text = String::new();
            response
                .body_mut()
                .as_reader()
                .read_to_string(&mut text)
                .context("cannot read the model server's answer")?;
            if is_cancelled() {
                return Ok(StepResult::Cancelled);
            }
            // Some servers omit text/event-stream even when sending SSE; handle both.
            if text.trim_start().starts_with("data:") {
                return parse_sse_reader(text.as_bytes(), started, is_cancelled);
            }
            return Ok(StepResult::Reply(parse_json_reply(&text, started.elapsed())?));
        }

        parse_sse_reader(response.into_body().into_reader(), started, is_cancelled)
    }
}

/// The text of a "where is this element" request. Training data is built from this same text
/// (see `openskydive prompts`), so a change here means the grounder's training data is rebuilt.
pub fn ground_prompt(target: &str) -> String {
    format!(
        "Localize an element on the GUI image according to the provided target \
         and output a click position.\n * You must output a valid JSON following the format: {}\n Your target is:\n{}",
        xy_schema(),
        target
    )
}

pub fn xy_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "x": {"type": "integer", "minimum": 0, "maximum": 1000, "description": "X coordinate as integer in [0, 1000]"},
            "y": {"type": "integer", "minimum": 0, "maximum": 1000, "description": "Y coordinate as integer in [0, 1000]"},
        },
        "required": ["x", "y"],
    })
}

fn parse_ground_point(text: &str) -> Result<(f64, f64)> {
    let start = text.find('{').context("grounding answer did not contain JSON")?;
    let end = text[start..].find('}').map(|i| start + i).context("grounding JSON was incomplete")?;
    let obj: Value = serde_json::from_str(&text[start..=end])
        .with_context(|| format!("invalid grounding JSON: {}", &text[start..=end]))?;
    let coord = |key: &str| -> Result<f64> {
        let v = obj.get(key).with_context(|| format!("grounding JSON missing {key:?}"))?;
        let n = v
            .as_f64()
            .or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
            .with_context(|| format!("grounding {key:?} is not a number"))?;
        if !(0.0..=1000.0).contains(&n) {
            bail!("grounding {key} = {n} is outside [0, 1000]");
        }
        Ok(n)
    };
    Ok((coord("x")?, coord("y")?))
}

fn rejects_field(body: &str, field: &str) -> bool {
    let lower = body.to_ascii_lowercase();
    if lower.contains(field) {
        return true;
    }
    let mentions_other = (field != "chat_template_kwargs" && lower.contains("chat_template_kwargs"))
        || (field != "structured_outputs" && lower.contains("structured_outputs"));
    !mentions_other
        && (lower.contains("extra_forbidden")
            || lower.contains("unrecognized")
            || lower.contains("unknown field"))
}

#[derive(Default)]
struct PartialToolCall {
    id: String,
    name: String,
    arguments_text: String,
    arguments_value: Option<Value>,
}

fn parse_sse_reader(
    reader: impl Read,
    started: Instant,
    is_cancelled: impl Fn() -> bool,
) -> Result<StepResult> {
    let mut buf_reader = BufReader::new(reader);
    let mut line = String::new();
    let mut ttft = None;
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_slots: BTreeMap<usize, PartialToolCall> = BTreeMap::new();
    let mut prompt_tokens = None;
    let mut completion_tokens = None;
    let mut cached_tokens = None;

    loop {
        if is_cancelled() {
            return Ok(StepResult::Cancelled);
        }
        line.clear();
        let n = buf_reader
            .read_line(&mut line)
            .context("cannot read streamed chunk from the model server")?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        let Some(data) = trimmed.strip_prefix("data:") else { continue };
        let data = data.trim();
        if data.is_empty() {
            continue;
        }
        if data == "[DONE]" {
            break;
        }
        let chunk: Value = serde_json::from_str(data)
            .with_context(|| format!("invalid SSE JSON chunk: {}", &data[..data.len().min(200)]))?;

        if let Some(usage) = chunk.get("usage").filter(|u| !u.is_null()) {
            if let Some(p) = usage["prompt_tokens"].as_u64() {
                prompt_tokens = Some(p);
            }
            if let Some(c) = usage["completion_tokens"].as_u64() {
                completion_tokens = Some(c);
            }
            if let Some(cached) = usage["prompt_tokens_details"]["cached_tokens"].as_u64() {
                cached_tokens = Some(cached);
            }
        }

        for choice in chunk["choices"].as_array().into_iter().flatten() {
            let delta = &choice["delta"];
            if delta.is_null() {
                continue;
            }
            let piece_reasoning = delta["reasoning"]
                .as_str()
                .or_else(|| delta["reasoning_content"].as_str())
                .unwrap_or_default();
            let piece_content = delta["content"].as_str().unwrap_or_default();
            let piece_tools = delta["tool_calls"].as_array();

            let has_output = !piece_reasoning.is_empty()
                || !piece_content.is_empty()
                || piece_tools.is_some_and(|arr| !arr.is_empty());
            if ttft.is_none() && has_output {
                ttft = Some(started.elapsed());
            }

            reasoning.push_str(piece_reasoning);
            content.push_str(piece_content);

            for tc in piece_tools.into_iter().flatten() {
                let idx = tc["index"].as_u64().unwrap_or(0) as usize;
                let slot = tool_slots.entry(idx).or_default();
                if let Some(id) = tc["id"].as_str() {
                    slot.id.push_str(id);
                }
                let function = &tc["function"];
                if let Some(name) = function["name"].as_str() {
                    slot.name.push_str(name);
                }
                match &function["arguments"] {
                    Value::String(s) => slot.arguments_text.push_str(s),
                    Value::Object(_) | Value::Array(_) => {
                        slot.arguments_value = Some(function["arguments"].clone());
                    }
                    _ => {}
                }
            }
        }
    }

    let tool_calls = tool_slots
        .into_iter()
        .map(|(i, slot)| {
            let arguments = match slot.arguments_value {
                Some(v) => v,
                None => serde_json::from_str(&slot.arguments_text).unwrap_or(Value::Null),
            };
            ToolCall {
                id: if slot.id.is_empty() { format!("call_{i}") } else { slot.id },
                name: slot.name,
                arguments,
            }
        })
        .collect();

    Ok(StepResult::Reply(Reply {
        content: content.trim().to_string(),
        reasoning: reasoning.trim().to_string(),
        tool_calls,
        elapsed: started.elapsed(),
        ttft,
        prompt_tokens,
        completion_tokens,
        cached_tokens,
    }))
}

fn parse_json_reply(text: &str, elapsed: Duration) -> Result<Reply> {
    let preview: String = text.chars().take(300).collect();
    let reply: Value = serde_json::from_str(text)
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
    let reasoning = message["reasoning"]
        .as_str()
        .or_else(|| message["reasoning_content"].as_str())
        .unwrap_or_default()
        .trim()
        .to_string();
    Ok(Reply {
        content: message["content"].as_str().unwrap_or_default().trim().to_string(),
        reasoning,
        tool_calls,
        elapsed,
        ttft: Some(elapsed),
        prompt_tokens: reply["usage"]["prompt_tokens"].as_u64(),
        completion_tokens: reply["usage"]["completion_tokens"].as_u64(),
        cached_tokens: reply["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::thread;

    fn spawn_mock_server(
        handler: impl Fn(String, String) -> (String, Vec<Vec<u8>>) + Send + Sync + 'static,
    ) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handler = Arc::new(handler);
        thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let handler = Arc::clone(&handler);
                thread::spawn(move || {
                    let mut stream = stream;
                    let mut buf = Vec::new();
                    let mut tmp = [0u8; 4096];
                    let header_end;
                    loop {
                        let n = stream.read(&mut tmp).unwrap_or(0);
                        if n == 0 {
                            return;
                        }
                        buf.extend_from_slice(&tmp[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = pos + 4;
                            break;
                        }
                    }
                    let headers_str = String::from_utf8_lossy(&buf[..header_end]).to_string();
                    let content_len: usize = headers_str
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            k.eq_ignore_ascii_case("content-length").then(|| v.trim().parse().ok())?
                        })
                        .unwrap_or(0);
                    while buf.len() - header_end < content_len {
                        let n = stream.read(&mut tmp).unwrap_or(0);
                        if n == 0 {
                            break;
                        }
                        buf.extend_from_slice(&tmp[..n]);
                    }
                    let body_str = String::from_utf8_lossy(&buf[header_end..]).to_string();
                    let (head, chunks) = handler(headers_str, body_str);
                    let _ = stream.write_all(head.as_bytes());
                    for chunk in chunks {
                        if stream.write_all(&chunk).is_err() || stream.flush().is_err() {
                            break;
                        }
                        thread::sleep(Duration::from_millis(5));
                    }
                });
            }
        });
        format!("http://{addr}/v1")
    }

    fn connect_mock(base_url: String, api_key: Option<&str>) -> Model {
        Model::connect(ModelConfig {
            base_url,
            name: Some("test-model".into()),
            api_key: api_key.map(str::to_string),
            tool_choice: "required".into(),
            max_tokens: None,
            send_chat_template_kwargs: true,
        })
        .unwrap()
    }

    #[test]
    fn parses_multichunk_sse_with_interleaved_tools_and_usage() {
        let sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"reasoning\":\"checking \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"screen\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"Clicking and typing\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_a\",\"function\":{\"name\":\"click\",\"arguments\":\"{\\\"x\\\":10\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"call_b\",\"function\":{\"name\":\"press_key\",\"arguments\":\"{\\\"key\\\":\\\"Enter\\\"}\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\",\\\"y\\\":20}\"}}]}}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1500,\"completion_tokens\":30,\"prompt_tokens_details\":{\"cached_tokens\":1152}}}\n\n",
            "data: [DONE]\n\n"
        );
        let StepResult::Reply(reply) =
            parse_sse_reader(sse.as_bytes(), Instant::now(), || false).unwrap()
        else {
            panic!("expected Reply");
        };
        assert_eq!(reply.reasoning, "checking screen");
        assert_eq!(reply.content, "Clicking and typing");
        assert_eq!(reply.tool_calls.len(), 2);
        assert_eq!(reply.tool_calls[0].id, "call_a");
        assert_eq!(reply.tool_calls[0].name, "click");
        assert_eq!(reply.tool_calls[0].arguments, json!({"x": 10, "y": 20}));
        assert_eq!(reply.tool_calls[1].id, "call_b");
        assert_eq!(reply.tool_calls[1].name, "press_key");
        assert_eq!(reply.tool_calls[1].arguments, json!({"key": "Enter"}));
        assert_eq!(reply.prompt_tokens, Some(1500));
        assert_eq!(reply.completion_tokens, Some(30));
        assert_eq!(reply.cached_tokens, Some(1152));
        assert!(reply.ttft.is_some());
    }

    #[test]
    fn parses_serve_cpu_single_chunk_sse() {
        let sse = concat!(
            "data: {\"choices\": [{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"reasoning\": \"ok\", \"content\": \"note\", \"tool_calls\": [{\"index\": 0, \"id\": \"call_0\", \"type\": \"function\", \"function\": {\"name\": \"click\", \"arguments\": \"{\\\"x\\\": 50, \\\"y\\\": 60}\"}}]}}]}\n\n",
            "data: {\"choices\": [], \"usage\": {\"prompt_tokens\": 1042, \"completion_tokens\": 18}}\n\n",
            "data: [DONE]\n\n"
        );
        let StepResult::Reply(reply) =
            parse_sse_reader(sse.as_bytes(), Instant::now(), || false).unwrap()
        else {
            panic!("expected Reply");
        };
        assert_eq!(reply.reasoning, "ok");
        assert_eq!(reply.content, "note");
        assert_eq!(reply.tool_calls.len(), 1);
        assert_eq!(reply.tool_calls[0].arguments, json!({"x": 50, "y": 60}));
        assert_eq!(reply.cached_tokens, None);
    }

    #[test]
    fn handles_non_streaming_json_fallback_and_auth_header() {
        let seen_auth = Arc::new(AtomicBool::new(false));
        let seen_auth_srv = Arc::clone(&seen_auth);
        let url = spawn_mock_server(move |headers, _body| {
            if headers.to_ascii_lowercase().contains("authorization: bearer secret-key") {
                seen_auth_srv.store(true, Ordering::Relaxed);
            }
            let json_body = json!({
                "choices": [{
                    "message": {
                        "content": "Done",
                        "tool_calls": [{
                            "id": "tc_1",
                            "function": {"name": "answer", "arguments": "{\"content\":\"ok\"}"}
                        }]
                    }
                }],
                "usage": {"prompt_tokens": 100, "completion_tokens": 12}
            })
            .to_string();
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                json_body.len()
            );
            (head, vec![json_body.into_bytes()])
        });

        let model = connect_mock(url, Some("secret-key"));
        let StepResult::Reply(reply) = model.step(&[], &json!([]), false, || false).unwrap() else {
            panic!("expected Reply");
        };
        assert!(seen_auth.load(Ordering::Relaxed));
        assert_eq!(reply.content, "Done");
        assert_eq!(reply.tool_calls[0].name, "answer");
        assert_eq!(reply.tool_calls[0].arguments, json!({"content": "ok"}));
    }

    #[test]
    fn retries_without_chat_template_kwargs_on_400() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let attempts_srv = Arc::clone(&attempts);
        let url = spawn_mock_server(move |_headers, body| {
            let n = attempts_srv.fetch_add(1, Ordering::Relaxed);
            let parsed: Value = serde_json::from_str(&body).unwrap();
            if n == 0 {
                assert!(parsed.get("chat_template_kwargs").is_some());
                let err = "{\"error\":\"Extra inputs are not permitted: chat_template_kwargs\"}";
                let head = format!(
                    "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    err.len()
                );
                (head, vec![err.as_bytes().to_vec()])
            } else {
                assert!(parsed.get("chat_template_kwargs").is_none());
                let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n";
                let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
                    .to_string();
                (head, vec![sse.as_bytes().to_vec()])
            }
        });

        let model = connect_mock(url, None);
        let StepResult::Reply(reply) = model.step(&[], &json!([]), false, || false).unwrap() else {
            panic!("expected Reply");
        };
        assert_eq!(attempts.load(Ordering::Relaxed), 2);
        assert_eq!(reply.content, "hi");
        assert!(!model.send_chat_template_kwargs.load(Ordering::Relaxed));
    }

    #[test]
    fn cancels_mid_stream() {
        let url = spawn_mock_server(|_headers, _body| {
            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
                .to_string();
            let c1 = b"data: {\"choices\":[{\"delta\":{\"content\":\"one\"}}]}\n\n".to_vec();
            let c2 = b"data: {\"choices\":[{\"delta\":{\"content\":\"two\"}}]}\n\n".to_vec();
            let c3 = b"data: [DONE]\n\n".to_vec();
            (head, vec![c1, c2, c3])
        });

        let model = connect_mock(url, None);
        let checks = AtomicUsize::new(0);
        let res = model
            .step(&[], &json!([]), false, || checks.fetch_add(1, Ordering::Relaxed) >= 2)
            .unwrap();
        assert!(matches!(res, StepResult::Cancelled));
    }

    #[test]
    fn ground_parses_sse_and_embedded_json() {
        let url = spawn_mock_server(|_headers, body| {
            let parsed: Value = serde_json::from_str(&body).unwrap();
            assert!(parsed.get("structured_outputs").is_some());
            assert_eq!(parsed["max_tokens"], 32);
            let sse = concat!(
                "data: {\"choices\":[{\"delta\":{\"content\":\"{\\\"x\\\": 245\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\", \\\"y\\\": 612}\"}}]}\n\n",
                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1042,\"completion_tokens\":14}}\n\n",
                "data: [DONE]\n\n"
            );
            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
                .to_string();
            (head, vec![sse.as_bytes().to_vec()])
        });

        let model = connect_mock(url, None);
        let GroundResult::Point(p) = model.ground("data:image/png;base64,AA==", "the Save button", || false).unwrap() else {
            panic!("expected Point");
        };
        assert_eq!((p.x, p.y), (245.0, 612.0));
        assert_eq!(p.prompt_tokens, Some(1042));
        assert_eq!(p.completion_tokens, Some(14));
        assert!(p.ttft.is_some());

        assert_eq!(parse_ground_point("Click at {\"x\": \"12\", \"y\": 345}.").unwrap(), (12.0, 345.0));
        assert!(parse_ground_point("{\"x\": 1500, \"y\": 10}").is_err());
    }

    #[test]
    fn ground_retries_without_structured_outputs_on_400() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let attempts_srv = Arc::clone(&attempts);
        let url = spawn_mock_server(move |_headers, body| {
            let n = attempts_srv.fetch_add(1, Ordering::Relaxed);
            let parsed: Value = serde_json::from_str(&body).unwrap();
            if n == 0 {
                assert!(parsed.get("structured_outputs").is_some());
                let err = "{\"error\":\"Unknown field: structured_outputs\"}";
                let head = format!(
                    "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    err.len()
                );
                (head, vec![err.as_bytes().to_vec()])
            } else {
                assert!(parsed.get("structured_outputs").is_none());
                let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"{\\\"x\\\": 500, \\\"y\\\": 250}\"}}]}\n\ndata: [DONE]\n\n";
                let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
                    .to_string();
                (head, vec![sse.as_bytes().to_vec()])
            }
        });

        let model = connect_mock(url, None);
        let GroundResult::Point(p) = model.ground("data:image/png;base64,AA==", "Save", || false).unwrap() else {
            panic!("expected Point");
        };
        assert_eq!(attempts.load(Ordering::Relaxed), 2);
        assert_eq!((p.x, p.y), (500.0, 250.0));
        assert!(!model.send_structured_outputs.load(Ordering::Relaxed));
    }
}
