use super::stream::{
    anthropic_finish_reason, push_chunk, push_done, push_error, role_delta, SseEvent,
};
use axum::body::Bytes;
use serde_json::{json, Map, Value};
use std::collections::HashMap;

fn part_text(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| {
                if p.get("type").and_then(Value::as_str) == Some("text") || p.get("text").is_some()
                {
                    p.get("text").and_then(Value::as_str)
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

pub fn anthropic_image_from_url(url: &str) -> Option<Value> {
    if let Some(rest) = url.strip_prefix("data:") {
        let (meta, data) = rest.split_once(";base64,")?;
        let media_type = if meta.is_empty() { "image/png" } else { meta };
        if data.is_empty() {
            return None;
        }
        return Some(
            json!({"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}}),
        );
    }
    if url.starts_with("http://") || url.starts_with("https://") {
        return Some(json!({"type": "image", "source": {"type": "url", "url": url}}));
    }
    None
}

fn user_blocks(content: &Value) -> Vec<Value> {
    match content {
        Value::String(s) => {
            if s.is_empty() {
                Vec::new()
            } else {
                vec![json!({"type": "text", "text": s})]
            }
        }
        Value::Array(parts) => {
            let mut out = Vec::new();
            for p in parts {
                match p.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        if let Some(t) = p
                            .get("text")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            out.push(json!({"type": "text", "text": t}));
                        }
                    }
                    Some("image_url") => {
                        let url = p
                            .pointer("/image_url/url")
                            .and_then(Value::as_str)
                            .or_else(|| p.get("image_url").and_then(Value::as_str));
                        if let Some(u) = url.and_then(anthropic_image_from_url) {
                            out.push(u);
                        }
                    }
                    Some("image") => {
                        if let Some(src) = p.get("source") {
                            out.push(json!({"type": "image", "source": src}));
                        } else if let Some(u) = p
                            .get("url")
                            .and_then(Value::as_str)
                            .and_then(anthropic_image_from_url)
                        {
                            out.push(u);
                        }
                    }
                    _ => {}
                }
            }
            out
        }
        _ => Vec::new(),
    }
}

pub fn build_request(chat: &Value, upstream_model: &str, ceiling: Option<u64>) -> Value {
    let mut max_tokens = chat
        .get("max_tokens")
        .or_else(|| chat.get("max_completion_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(4096)
        .max(1);
    if let Some(limit) = ceiling {
        max_tokens = max_tokens.min(limit).max(1);
    }
    let stream = chat.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let mut system_parts = Vec::new();
    let mut out_msgs: Vec<Value> = Vec::new();
    let mut last_tool_batch = false;

    for m in chat
        .get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("");
        match role {
            "system" | "developer" => {
                let text = part_text(m.get("content").unwrap_or(&Value::Null));
                if !text.trim().is_empty() {
                    system_parts.push(text);
                }
                last_tool_batch = false;
            }
            "tool" => {
                let tool_use_id = m.get("tool_call_id").and_then(Value::as_str).unwrap_or("");
                let content = m.get("content").unwrap_or(&Value::Null);
                let cval = match content {
                    Value::String(s) => Value::String(s.clone()),
                    Value::Array(_) => {
                        let blocks = user_blocks(content);
                        if blocks.is_empty() {
                            Value::String(content.to_string())
                        } else {
                            Value::Array(blocks)
                        }
                    }
                    Value::Null => Value::String(String::new()),
                    other => Value::String(other.to_string()),
                };
                let block =
                    json!({"type": "tool_result", "tool_use_id": tool_use_id, "content": cval});
                if last_tool_batch {
                    if let Some(arr) = out_msgs
                        .last_mut()
                        .and_then(|u| u.get_mut("content"))
                        .and_then(Value::as_array_mut)
                    {
                        arr.push(block);
                        continue;
                    }
                }
                out_msgs.push(json!({"role": "user", "content": [block]}));
                last_tool_batch = true;
            }
            "user" => {
                let blocks = user_blocks(m.get("content").unwrap_or(&Value::Null));
                if blocks.is_empty() {
                    continue;
                }
                if let Some(last) = out_msgs
                    .last_mut()
                    .filter(|u| u.get("role").and_then(Value::as_str) == Some("user"))
                {
                    if let Some(arr) = last.get_mut("content").and_then(Value::as_array_mut) {
                        arr.extend(blocks);
                        last_tool_batch = false;
                        continue;
                    }
                }
                out_msgs.push(json!({"role": "user", "content": blocks}));
                last_tool_batch = false;
            }
            "assistant" => {
                let mut blocks = Vec::new();
                match m.get("content") {
                    Some(Value::String(s)) if !s.is_empty() => {
                        blocks.push(json!({"type": "text", "text": s}))
                    }
                    Some(Value::Array(parts)) => {
                        for p in parts {
                            if p.get("type").and_then(Value::as_str) == Some("text") {
                                if let Some(t) = p
                                    .get("text")
                                    .and_then(Value::as_str)
                                    .filter(|s| !s.is_empty())
                                {
                                    blocks.push(json!({"type": "text", "text": t}));
                                }
                            }
                        }
                    }
                    _ => {}
                }
                for tc in m
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    let id = tc.get("id").and_then(Value::as_str).unwrap_or("");
                    let name = tc
                        .pointer("/function/name")
                        .and_then(Value::as_str)
                        .or_else(|| tc.get("name").and_then(Value::as_str))
                        .unwrap_or("");
                    let args_str = tc
                        .pointer("/function/arguments")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let input = if args_str.trim().is_empty() {
                        json!({})
                    } else {
                        serde_json::from_str::<Value>(args_str)
                            .ok()
                            .filter(Value::is_object)
                            .unwrap_or_else(|| json!({}))
                    };
                    blocks
                        .push(json!({"type": "tool_use", "id": id, "name": name, "input": input}));
                }
                if !blocks.is_empty() {
                    out_msgs.push(json!({"role": "assistant", "content": blocks}));
                }
                last_tool_batch = false;
            }
            _ => {
                last_tool_batch = false;
            }
        }
    }

    let mut body = json!({
        "model": upstream_model,
        "max_tokens": max_tokens,
        "messages": out_msgs,
        "stream": stream,
    }); // thinking intentionally omitted by default: chat clients do not echo Anthropic thinking signatures back on tool turns
    if !system_parts.is_empty() {
        body["system"] = Value::from(system_parts.join("\n\n"));
    }
    let tools: Vec<Value> = chat
        .get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|t| {
            let f = t.get("function").unwrap_or(t);
            let name = f.get("name").and_then(Value::as_str)?;
            let schema = f
                .get("parameters")
                .filter(|p| p.is_object())
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            let mut tool = json!({"name": name, "input_schema": schema});
            if let Some(d) = f.get("description").and_then(Value::as_str) {
                tool["description"] = Value::from(d);
            }
            Some(tool)
        })
        .collect();
    if !tools.is_empty() {
        body["tools"] = Value::Array(tools);
    }
    if let Some(choice) = chat.get("tool_choice") {
        let mapped = match choice {
            Value::String(s) => match s.as_str() {
                "auto" => Some(json!({"type": "auto"})),
                "required" | "any" => Some(json!({"type": "any"})),
                "none" => Some(json!({"type": "none"})),
                _ => None,
            },
            Value::Object(o) => {
                if o.get("type").and_then(Value::as_str) == Some("function") {
                    choice
                        .pointer("/function/name")
                        .and_then(Value::as_str)
                        .map(|n| json!({"type": "tool", "name": n}))
                } else if o.get("type").and_then(Value::as_str) == Some("tool") {
                    Some(choice.clone())
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(tc) = mapped {
            body["tool_choice"] = tc;
        }
    }
    for key in ["temperature", "top_p", "top_k"] {
        if let Some(v) = chat.get(key).filter(|v| !v.is_null()) {
            body[key] = v.clone();
        }
    }
    if let Some(stop) = chat.get("stop").and_then(|s| {
        s.as_array()
            .cloned()
            .or_else(|| s.as_str().map(|x| vec![Value::from(x)]))
    }) {
        body["stop_sequences"] = Value::Array(stop);
    }
    body
}

pub fn anthropic_usage_json(u: &Value) -> Value {
    let n = |k: &str| u.get(k).and_then(Value::as_i64).unwrap_or(0).max(0);
    let cache_read = n("cache_read_input_tokens");
    let cache_write = n("cache_creation_input_tokens");
    let prompt = n("input_tokens") + cache_read + cache_write;
    let completion = n("output_tokens");
    json!({
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": cache_read},
        "cache_creation_input_tokens": cache_write,
    })
}

pub fn response_json(v: &Value) -> Value {
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut tools = Vec::new();
    for b in v
        .get("content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        match b.get("type").and_then(Value::as_str) {
            Some("text") => {
                if let Some(t) = b.get("text").and_then(Value::as_str) {
                    text.push_str(t);
                }
            }
            Some("thinking") => {
                if let Some(t) = b.get("thinking").and_then(Value::as_str) {
                    reasoning.push_str(t);
                }
            }
            Some("tool_use") => {
                let id = b.get("id").and_then(Value::as_str).unwrap_or("");
                let name = b.get("name").and_then(Value::as_str).unwrap_or("");
                let args = serde_json::to_string(b.get("input").unwrap_or(&json!({})))
                    .unwrap_or_else(|_| "{}".to_owned());
                tools.push(json!({"id": id, "type": "function", "function": {"name": name, "arguments": args}}));
            }
            _ => {}
        }
    }
    let mut msg = Map::new();
    msg.insert("role".to_owned(), Value::from("assistant"));
    if text.is_empty() && !tools.is_empty() {
        msg.insert("content".to_owned(), Value::Null);
    } else {
        msg.insert("content".to_owned(), Value::from(text));
    }
    if !reasoning.is_empty() {
        msg.insert("reasoning_content".to_owned(), Value::from(reasoning));
    }
    if !tools.is_empty() {
        msg.insert("tool_calls".to_owned(), Value::Array(tools.clone()));
    }
    let finish = match v.get("stop_reason").and_then(Value::as_str) {
        Some(s) => anthropic_finish_reason(Some(s)),
        None if !tools.is_empty() => "tool_calls",
        None => "stop",
    };
    let mut out = json!({
        "id": v.get("id").and_then(Value::as_str).unwrap_or("chatcmpl-copilot"),
        "object": "chat.completion",
        "created": crate::db::now(),
        "model": v.get("model").and_then(Value::as_str).unwrap_or("copilot"),
        "choices": [{"index": 0, "message": Value::Object(msg), "finish_reason": finish}],
    });
    if let Some(u) = v.get("usage").filter(|u| u.is_object()) {
        out["usage"] = anthropic_usage_json(u);
    }
    out
}

pub fn normalize_error_body(status: u16, bytes: &[u8]) -> Value {
    let fallback = String::from_utf8_lossy(bytes).to_string();
    if let Ok(v) = serde_json::from_slice::<Value>(bytes) {
        if let Some(err) = v.get("error") {
            let message = err
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or(&fallback)
                .to_owned();
            let etype = err
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("upstream_error");
            let mapped_type = match status {
                429 => "rate_limit_error",
                401 => "authentication_error",
                _ => etype,
            };
            return json!({"error": {"message": if message.is_empty() { err.to_string() } else { message }, "type": mapped_type, "code": status}});
        }
    }
    json!({"error": {"message": if fallback.is_empty() { format!("upstream HTTP {status}") } else { fallback }, "type": if status == 429 { "rate_limit_error" } else { "upstream_error" }, "code": status}})
}

pub struct MessagesStream {
    pub id: String,
    pub model: String,
    pub created: i64,
    role_sent: bool,
    tool_blocks: HashMap<u64, usize>,
    next_tool: usize,
    stop_reason: Option<String>,
    input_tokens: i64,
    cache_read: i64,
    cache_write: i64,
    output_tokens: i64,
    finished: bool,
}

impl MessagesStream {
    pub fn new() -> Self {
        Self {
            id: "chatcmpl-copilot".to_owned(),
            model: "copilot".to_owned(),
            created: crate::db::now(),
            role_sent: false,
            tool_blocks: HashMap::new(),
            next_tool: 0,
            stop_reason: None,
            input_tokens: 0,
            cache_read: 0,
            cache_write: 0,
            output_tokens: 0,
            finished: false,
        }
    }

    fn usage(&self) -> Value {
        let prompt = self.input_tokens + self.cache_read + self.cache_write;
        json!({
            "prompt_tokens": prompt,
            "completion_tokens": self.output_tokens,
            "total_tokens": prompt + self.output_tokens,
            "prompt_tokens_details": {"cached_tokens": self.cache_read},
            "cache_creation_input_tokens": self.cache_write,
        })
    }

    fn read_usage(&mut self, u: &Value) {
        for (key, slot) in [
            ("input_tokens", &mut self.input_tokens),
            ("cache_read_input_tokens", &mut self.cache_read),
            ("cache_creation_input_tokens", &mut self.cache_write),
            ("output_tokens", &mut self.output_tokens),
        ] {
            if let Some(n) = u.get(key).and_then(Value::as_i64) {
                *slot = n;
            }
        }
    }

    fn close(&mut self, out: &mut Vec<Bytes>) {
        if self.finished {
            return;
        }
        self.finished = true;
        let default_reason = if self.next_tool > 0 {
            "tool_calls"
        } else {
            "stop"
        };
        let finish = self
            .stop_reason
            .as_deref()
            .map(|s| anthropic_finish_reason(Some(s)))
            .unwrap_or(default_reason);
        let delta = role_delta(&mut self.role_sent, Map::new());
        push_chunk(
            out,
            &self.id,
            self.created,
            &self.model,
            delta,
            Some(finish),
            Some(self.usage()),
        );
        push_done(out);
    }

    pub fn on_event(&mut self, ev: &SseEvent, out: &mut Vec<Bytes>) {
        if self.finished || ev.data.trim() == "[DONE]" {
            return;
        }
        let Ok(v) = serde_json::from_str::<Value>(&ev.data) else {
            return;
        };
        let kind = v
            .get("type")
            .and_then(Value::as_str)
            .or(ev.event.as_deref())
            .unwrap_or("");
        match kind {
            "message_start" => {
                if let Some(id) = v.pointer("/message/id").and_then(Value::as_str) {
                    self.id = id.to_owned();
                }
                if let Some(m) = v.pointer("/message/model").and_then(Value::as_str) {
                    self.model = m.to_owned();
                }
                if let Some(u) = v.pointer("/message/usage") {
                    self.read_usage(u);
                }
            }
            "content_block_start" => {
                let index = v.get("index").and_then(Value::as_u64).unwrap_or(0);
                let block = v.get("content_block").cloned().unwrap_or_else(|| json!({}));
                if block.get("type").and_then(Value::as_str) == Some("tool_use") {
                    let chat_index = self.next_tool;
                    self.next_tool += 1;
                    self.tool_blocks.insert(index, chat_index);
                    let id = block.get("id").and_then(Value::as_str).unwrap_or("");
                    let name = block.get("name").and_then(Value::as_str).unwrap_or("");
                    let initial_args = block
                        .get("input")
                        .filter(|i| i.is_object() && i.as_object().is_some_and(|m| !m.is_empty()))
                        .and_then(|i| serde_json::to_string(i).ok())
                        .unwrap_or_default();
                    let delta = json!({"tool_calls": [{"index": chat_index, "id": id, "type": "function", "function": {"name": name, "arguments": initial_args}}]});
                    let delta = role_delta(
                        &mut self.role_sent,
                        delta.as_object().cloned().unwrap_or_default(),
                    );
                    push_chunk(out, &self.id, self.created, &self.model, delta, None, None);
                }
            }
            "content_block_delta" => {
                let index = v.get("index").and_then(Value::as_u64).unwrap_or(0);
                let delta = v.get("delta").cloned().unwrap_or_else(|| json!({}));
                match delta.get("type").and_then(Value::as_str) {
                    Some("text_delta") => {
                        if let Some(t) = delta
                            .get("text")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            let d = role_delta(
                                &mut self.role_sent,
                                Map::from_iter([(String::from("content"), Value::from(t))]),
                            );
                            push_chunk(out, &self.id, self.created, &self.model, d, None, None);
                        }
                    }
                    Some("input_json_delta") => {
                        if let Some(&chat_index) = self.tool_blocks.get(&index) {
                            let part = delta
                                .get("partial_json")
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            if !part.is_empty() {
                                let d = json!({"tool_calls": [{"index": chat_index, "function": {"arguments": part}}]});
                                let d = role_delta(
                                    &mut self.role_sent,
                                    d.as_object().cloned().unwrap_or_default(),
                                );
                                push_chunk(out, &self.id, self.created, &self.model, d, None, None);
                            }
                        }
                    }
                    Some("thinking_delta") => {
                        if let Some(t) = delta
                            .get("thinking")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            let d = role_delta(
                                &mut self.role_sent,
                                Map::from_iter([(
                                    String::from("reasoning_content"),
                                    Value::from(t),
                                )]),
                            );
                            push_chunk(out, &self.id, self.created, &self.model, d, None, None);
                        }
                    }
                    _ => {}
                }
            }
            "message_delta" => {
                if let Some(r) = v
                    .pointer("/delta/stop_reason")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    self.stop_reason = Some(r.to_owned());
                }
                if let Some(u) = v.get("usage") {
                    self.read_usage(u);
                }
            }
            "message_stop" => self.close(out),
            "error" => {
                self.finished = true;
                let err = v.get("error").unwrap_or(&v);
                let msg = err
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("anthropic stream error");
                let et = err
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("upstream_error");
                push_error(out, msg, et);
            }
            _ => {}
        }
    }

    pub fn finish(&mut self, out: &mut Vec<Bytes>) {
        self.close(out);
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use crate::copilot::stream::SseDecoder;

    fn parse_sse(out: &[Bytes]) -> (Vec<Value>, bool) {
        let mut raw = Vec::new();
        for b in out {
            raw.extend_from_slice(b);
        }
        let mut dec = SseDecoder::default();
        let mut evs = dec.push(&raw);
        evs.extend(dec.finish());
        let mut vals = Vec::new();
        let mut done = false;
        for e in evs {
            if e.data.trim() == "[DONE]" {
                done = true;
            } else if let Ok(v) = serde_json::from_str(&e.data) {
                vals.push(v);
            }
        }
        (vals, done)
    }

    #[test]
    fn tool_results_coalesced_images_and_limits_applied() {
        let chat = json!({
            "model": "copilot/claude",
            "stream": true,
            "max_tokens": 9999,
            "reasoning_effort": "high",
            "stream_options": {"include_usage": true},
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": [{"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "t1", "type": "function", "function": {"name": "f1", "arguments": "{\"a\":1}"}},
                    {"id": "t2", "type": "function", "function": {"name": "f2", "arguments": ""}},
                    {"id": "t3", "type": "function", "function": {"name": "f3", "arguments": "{broken"}}
                ]},
                {"role": "tool", "tool_call_id": "t1", "content": "r1"},
                {"role": "tool", "tool_call_id": "t2", "content": "r2"},
                {"role": "user", "content": "after"}
            ],
            "tools": [{"type": "function", "function": {"name": "f1", "description": "d"}}],
            "tool_choice": {"type": "function", "function": {"name": "f1"}}
        });
        let b = build_request(&chat, "claude-up", Some(512));
        assert_eq!(b["model"], "claude-up");
        assert_eq!(b["max_tokens"], 512);
        assert_eq!(b["stream"], true);
        assert_eq!(b["system"], "be brief");
        assert!(
            b.get("thinking").is_none()
                && b.get("stream_options").is_none()
                && b.get("reasoning_effort").is_none()
        );
        let msgs = b["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 3, "{msgs:?}");
        assert_eq!(msgs[0]["content"][1]["source"]["media_type"], "image/png");
        assert_eq!(msgs[0]["content"][1]["source"]["data"], "AAAA");
        let at = &msgs[1]["content"];
        assert_eq!(at.as_array().unwrap().len(), 3);
        assert_eq!(at[0]["input"], json!({"a": 1}));
        assert_eq!(at[1]["input"], json!({}));
        assert_eq!(at[2]["input"], json!({}));
        assert_eq!(msgs[2]["role"], "user");
        assert_eq!(
            msgs[2]["content"].as_array().unwrap().len(),
            3,
            "two tool_results then user text merged in one user turn: {:?}",
            msgs[2]
        );
        assert_eq!(msgs[2]["content"][0]["type"], "tool_result");
        assert_eq!(msgs[2]["content"][1]["tool_use_id"], "t2");
        assert_eq!(b["tools"][0]["input_schema"]["type"], "object");
        assert_eq!(b["tool_choice"], json!({"type": "tool", "name": "f1"}));
    }

    #[test]
    fn non_stream_mapping_null_content_and_cached_usage() {
        let v = json!({
            "id": "msg_9", "type": "message", "model": "claude-up", "stop_reason": "tool_use",
            "content": [{"type": "tool_use", "id": "tu1", "name": "go", "input": {"x": 2}}],
            "usage": {"input_tokens": 10, "cache_read_input_tokens": 4, "cache_creation_input_tokens": 2, "output_tokens": 7}
        });
        let r = response_json(&v);
        assert!(r["choices"][0]["message"]["content"].is_null());
        assert_eq!(r["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(
            r["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
            "{\"x\":2}"
        );
        let u = crate::proxy::usage_from_json(&r).unwrap();
        assert_eq!(
            (u.prompt, u.completion, u.cache_read, u.cache_write),
            (Some(16), Some(7), Some(4), Some(2))
        );
    }

    #[test]
    fn stream_interleaved_blocks_map_to_consecutive_tool_indices() {
        let mut s = MessagesStream::new();
        let events = [
            r#"{"type":"message_start","message":{"id":"m1","model":"claude","usage":{"input_tokens":5,"cache_read_input_tokens":2}}}"#,
            r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#,
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}"#,
            r#"{"type":"content_block_start","index":3,"content_block":{"type":"tool_use","id":"tA","name":"fA","input":{}}}"#,
            r#"{"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":"{\"a\":"}}"#,
            r#"{"type":"content_block_start","index":7,"content_block":{"type":"text","text":""}}"#,
            r#"{"type":"content_block_delta","index":7,"delta":{"type":"text_delta","text":"between"}}"#,
            r#"{"type":"content_block_start","index":9,"content_block":{"type":"tool_use","id":"tB","name":"fB","input":{}}}"#,
            r#"{"type":"content_block_delta","index":9,"delta":{"type":"input_json_delta","partial_json":"{\"b\":2}"}}"#,
            r#"{"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":"1}"}}"#,
            r#"{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":6}}"#,
            r#"{"type":"message_stop"}"#,
        ];
        let mut out = Vec::new();
        for e in events {
            s.on_event(
                &SseEvent {
                    event: None,
                    data: e.to_owned(),
                },
                &mut out,
            );
        }
        s.finish(&mut out);
        let (vals, done) = parse_sse(&out);
        assert!(done);
        let mut indices = Vec::new();
        let mut args0 = String::new();
        let mut args1 = String::new();
        for v in &vals {
            for tc in v
                .pointer("/choices/0/delta/tool_calls")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                let i = tc["index"].as_u64().unwrap();
                indices.push(i);
                let a = tc
                    .pointer("/function/arguments")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if i == 0 {
                    args0.push_str(a)
                } else {
                    args1.push_str(a)
                }
            }
        }
        assert!(
            indices.iter().all(|i| *i == 0 || *i == 1),
            "non-contiguous anthropic block indices 3,9 became chat indices: {indices:?}"
        );
        assert_eq!(args0, "{\"a\":1}");
        assert_eq!(args1, "{\"b\":2}");
        let last = vals.last().unwrap();
        assert_eq!(last["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(
            last.pointer("/usage/prompt_tokens").and_then(Value::as_i64),
            Some(7)
        );
    }

    #[test]
    fn error_event_and_cut_mid_stream_close_cleanly() {
        let mut s = MessagesStream::new();
        let mut out = Vec::new();
        s.on_event(
            &SseEvent {
                event: Some("error".into()),
                data:
                    r#"{"type":"error","error":{"type":"overloaded_error","message":"overloaded"}}"#
                        .into(),
            },
            &mut out,
        );
        let before = out.len();
        s.finish(&mut out);
        assert_eq!(out.len(), before);
        let (vals, done) = parse_sse(&out);
        assert!(
            done && vals
                .iter()
                .any(|v| v.pointer("/error/type") == Some(&Value::from("overloaded_error")))
        );

        let mut s2 = MessagesStream::new();
        let mut out2 = Vec::new();
        s2.on_event(
            &SseEvent {
                event: None,
                data: r#"{"type":"message_start","message":{"id":"m","usage":{"input_tokens":3}}}"#
                    .into(),
            },
            &mut out2,
        );
        s2.on_event(&SseEvent { event: None, data: r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"part"}}"#.into() }, &mut out2);
        s2.finish(&mut out2);
        let (vals2, done2) = parse_sse(&out2);
        assert!(
            done2
                && vals2
                    .last()
                    .is_some_and(|v| v["choices"][0]["finish_reason"].is_string())
        );
    }
}
