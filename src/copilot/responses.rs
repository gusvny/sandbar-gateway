use super::stream::{push_chunk, push_done, push_error, role_delta, SseEvent};
use crate::config::Provider;
use axum::body::Bytes;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};

const RESPONSES_MIN_OUTPUT_TOKENS: u64 = 16; // pi-ai OPENAI_RESPONSES_MIN_OUTPUT_TOKENS

fn output_text_of(content: &Value) -> String {
    let mut out = String::new();
    for p in content.as_array().into_iter().flatten() {
        if matches!(
            p.get("type").and_then(Value::as_str),
            Some("output_text") | Some("text")
        ) {
            if let Some(t) = p.get("text").and_then(Value::as_str) {
                out.push_str(t);
            }
        }
    }
    out
}

fn tool_output_string(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        Value::Array(parts) => {
            let texts: Vec<&str> = parts
                .iter()
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .collect();
            if texts.is_empty() {
                content.to_string()
            } else {
                texts.join("\n")
            }
        }
        other => other.to_string(),
    }
}

pub fn build_request(chat: &Value, upstream_model: &str, provider: &Provider) -> Value {
    let raw_max = chat
        .get("max_tokens")
        .or_else(|| chat.get("max_completion_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(4096);
    let mut max_out = raw_max.max(RESPONSES_MIN_OUTPUT_TOKENS);
    if let Some(limit) = provider.max_output_tokens {
        max_out = max_out.min(limit).max(1);
    }
    let stream = chat.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let mut instructions = Vec::new();
    let mut input = Vec::new();

    for m in chat
        .get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("");
        match role {
            "system" | "developer" => {
                let text = match m.get("content") {
                    Some(Value::String(s)) => s.clone(),
                    Some(c) => c
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(|p| p.get("text").and_then(Value::as_str))
                        .collect::<Vec<_>>()
                        .join("\n"),
                    None => String::new(),
                };
                if !text.trim().is_empty() {
                    instructions.push(text);
                }
            }
            "user" => {
                let content = match m.get("content") {
                    Some(Value::String(s)) => vec![json!({"type": "input_text", "text": s})],
                    Some(Value::Array(parts)) => {
                        let mut items = Vec::new();
                        for p in parts {
                            match p.get("type").and_then(Value::as_str) {
                                Some("text") => {
                                    if let Some(t) = p.get("text").and_then(Value::as_str) {
                                        items.push(json!({"type": "input_text", "text": t}));
                                    }
                                }
                                Some("image_url") => {
                                    if let Some(url) = p
                                        .pointer("/image_url/url")
                                        .and_then(Value::as_str)
                                        .or_else(|| p.get("image_url").and_then(Value::as_str))
                                    {
                                        items.push(json!({"type": "input_image", "detail": "auto", "image_url": url}));
                                    }
                                }
                                _ => {}
                            }
                        }
                        items
                    }
                    _ => Vec::new(),
                };
                if !content.is_empty() {
                    input.push(json!({"role": "user", "content": content}));
                }
            }
            "assistant" => {
                let mut text = String::new();
                match m.get("content") {
                    Some(Value::String(s)) => text.push_str(s),
                    Some(Value::Array(parts)) => {
                        for p in parts {
                            if p.get("type").and_then(Value::as_str) == Some("text") {
                                if let Some(t) = p.get("text").and_then(Value::as_str) {
                                    text.push_str(t);
                                }
                            }
                        }
                    }
                    _ => {}
                }
                if !text.is_empty() {
                    input.push(json!({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text, "annotations": []}], "status": "completed"}));
                }
                for tc in m
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    let call_id = tc.get("id").and_then(Value::as_str).unwrap_or("");
                    let name = tc
                        .pointer("/function/name")
                        .and_then(Value::as_str)
                        .or_else(|| tc.get("name").and_then(Value::as_str))
                        .unwrap_or("");
                    let arguments = tc
                        .pointer("/function/arguments")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                        .unwrap_or_else(|| "{}".to_owned());
                    input.push(json!({"type": "function_call", "call_id": call_id, "name": name, "arguments": if arguments.is_empty() { "{}" } else { &arguments }, "status": "completed"}));
                }
            }
            "tool" => {
                let call_id = m.get("tool_call_id").and_then(Value::as_str).unwrap_or("");
                let output = tool_output_string(m.get("content").unwrap_or(&Value::Null));
                input.push(
                    json!({"type": "function_call_output", "call_id": call_id, "output": output}),
                );
            }
            _ => {}
        }
    }

    let mut body = json!({
        "model": upstream_model,
        "store": false, // required by GitHub Copilot Responses (pi-ai openai-responses.js sets store: false and OpenAI client baseURL + /responses)
        "stream": stream,
        "input": input,
    });
    if !instructions.is_empty() {
        body["instructions"] = Value::from(instructions.join("\n\n"));
    }
    body["max_output_tokens"] = Value::from(max_out);
    let tools: Vec<Value> = chat
        .get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|t| {
            let f = t.get("function").unwrap_or(t);
            let name = f.get("name").and_then(Value::as_str)?;
            let params = f
                .get("parameters")
                .filter(|p| p.is_object())
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            let mut tool = json!({"type": "function", "name": name, "parameters": params});
            if let Some(d) = f.get("description").and_then(Value::as_str) {
                tool["description"] = Value::from(d);
            }
            if let Some(s) = f.get("strict") {
                tool["strict"] = s.clone();
            }
            Some(tool)
        })
        .collect();
    if !tools.is_empty() {
        body["tools"] = Value::Array(tools);
    }
    if let Some(choice) = chat.get("tool_choice") {
        match choice {
            Value::String(_) => body["tool_choice"] = choice.clone(),
            Value::Object(o)
                if o.get("type").and_then(Value::as_str) == Some("function")
                    && o.get("function").is_some() =>
            {
                if let Some(name) = choice.pointer("/function/name").and_then(Value::as_str) {
                    body["tool_choice"] = json!({"type": "function", "name": name});
                }
            }
            Value::Object(_) => body["tool_choice"] = choice.clone(),
            _ => {}
        }
    }
    let effort = chat
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .or_else(|| chat.pointer("/reasoning/effort").and_then(Value::as_str));
    if let Some(e) = effort.filter(|e| !e.is_empty() && *e != "off") {
        let mapped = provider
            .reasoning_efforts
            .get(e)
            .filter(|m| !m.is_empty())
            .map(String::as_str)
            .unwrap_or(e);
        body["reasoning"] = json!({"effort": mapped});
    }
    if !provider.responses_omit_sampling {
        for key in ["temperature", "top_p"] {
            if let Some(v) = chat.get(key).filter(|v| !v.is_null()) {
                body[key] = v.clone();
            }
        }
    }
    body
}

pub fn responses_usage_json(u: &Value) -> Value {
    let prompt = u
        .get("input_tokens")
        .and_then(Value::as_i64)
        .unwrap_or(0)
        .max(0);
    let completion = u
        .get("output_tokens")
        .and_then(Value::as_i64)
        .unwrap_or(0)
        .max(0);
    let total = u
        .get("total_tokens")
        .and_then(Value::as_i64)
        .unwrap_or(prompt + completion);
    let cached = u
        .pointer("/input_tokens_details/cached_tokens")
        .and_then(Value::as_i64)
        .unwrap_or(0);
    json!({
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
        "prompt_tokens_details": {"cached_tokens": cached},
    })
}

fn finish_reason_of(
    status: Option<&str>,
    incomplete_reason: Option<&str>,
    has_tools: bool,
) -> &'static str {
    if matches!(
        incomplete_reason,
        Some("max_output_tokens") | Some("max_tokens")
    ) {
        "length"
    } else if has_tools {
        "tool_calls"
    } else {
        let _ = status;
        "stop"
    }
}

pub fn response_json(v: &Value) -> Value {
    let mut text = String::new();
    let mut tools = Vec::new();
    for item in v
        .get("output")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        match item.get("type").and_then(Value::as_str) {
            Some("message") => {
                text.push_str(&output_text_of(item.get("content").unwrap_or(&Value::Null)))
            }
            Some("function_call") => {
                let call_id = item.get("call_id").and_then(Value::as_str).unwrap_or("");
                let name = item.get("name").and_then(Value::as_str).unwrap_or("");
                let args = item
                    .get("arguments")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .unwrap_or_else(|| "{}".to_owned());
                tools.push(json!({"id": call_id, "type": "function", "function": {"name": name, "arguments": args}}));
            }
            _ => {}
        }
    }
    let has_tools = !tools.is_empty();
    let mut msg = Map::new();
    msg.insert("role".to_owned(), Value::from("assistant"));
    msg.insert(
        "content".to_owned(),
        if text.is_empty() && has_tools {
            Value::Null
        } else {
            Value::from(text)
        },
    );
    if has_tools {
        msg.insert("tool_calls".to_owned(), Value::Array(tools));
    }
    let status = v.get("status").and_then(Value::as_str);
    let incomplete = v
        .pointer("/incomplete_details/reason")
        .and_then(Value::as_str);
    let finish = finish_reason_of(status, incomplete, has_tools);
    let mut out = json!({
        "id": v.get("id").and_then(Value::as_str).unwrap_or("chatcmpl-copilot"),
        "object": "chat.completion",
        "created": v.get("created_at").and_then(Value::as_i64).unwrap_or_else(crate::db::now),
        "model": v.get("model").and_then(Value::as_str).unwrap_or("copilot"),
        "choices": [{"index": 0, "message": Value::Object(msg), "finish_reason": finish}],
    });
    if let Some(u) = v.get("usage").filter(|u| u.is_object()) {
        out["usage"] = responses_usage_json(u);
    }
    out
}

struct ToolItem {
    chat_index: usize,
    call_id: String,
    name: String,
    header_sent: bool,
    args_sent: String,
}

enum Tracked {
    Text { text_sent: bool },
    Tool(ToolItem),
}

pub struct ResponsesStream {
    pub id: String,
    pub model: String,
    pub created: i64,
    role_sent: bool,
    items: BTreeMap<u64, Tracked>,
    item_ids: HashMap<String, u64>,
    next_tool: usize,
    usage: Option<Value>,
    incomplete_reason: Option<String>,
    finished: bool,
}

impl ResponsesStream {
    pub fn new() -> Self {
        Self {
            id: "chatcmpl-copilot".to_owned(),
            model: "copilot".to_owned(),
            created: crate::db::now(),
            role_sent: false,
            items: BTreeMap::new(),
            item_ids: HashMap::new(),
            next_tool: 0,
            usage: None,
            incomplete_reason: None,
            finished: false,
        }
    }

    fn resolve_index(&self, v: &Value) -> u64 {
        if let Some(i) = v.get("output_index").and_then(Value::as_u64) {
            return i;
        }
        if let Some(id) = v
            .get("item_id")
            .and_then(Value::as_str)
            .or_else(|| v.pointer("/item/id").and_then(Value::as_str))
        {
            if let Some(&i) = self.item_ids.get(id) {
                return i;
            }
        }
        0
    }

    fn register_item(&mut self, idx: u64, item: &Value) {
        if let Some(id) = item
            .get("id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            self.item_ids.insert(id.to_owned(), idx);
        }
        let is_tool = item.get("type").and_then(Value::as_str) == Some("function_call");
        if !is_tool {
            self.items
                .entry(idx)
                .or_insert(Tracked::Text { text_sent: false });
            return;
        }
        if !self.items.contains_key(&idx) {
            let chat_index = self.next_tool;
            self.next_tool += 1;
            self.items.insert(
                idx,
                Tracked::Tool(ToolItem {
                    chat_index,
                    call_id: item
                        .get("call_id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned(),
                    name: item
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned(),
                    header_sent: false,
                    args_sent: String::new(),
                }),
            );
        } else if let Some(Tracked::Tool(t)) = self.items.get_mut(&idx) {
            if let Some(c) = item
                .get("call_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                t.call_id = c.to_owned();
            }
            if let Some(n) = item
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                t.name = n.to_owned();
            }
        }
    }

    fn ensure_tool_at(&mut self, idx: u64) {
        if !matches!(self.items.get(&idx), Some(Tracked::Tool(_))) {
            let chat_index = self.next_tool;
            self.next_tool += 1;
            self.items.insert(
                idx,
                Tracked::Tool(ToolItem {
                    chat_index,
                    call_id: String::new(),
                    name: String::new(),
                    header_sent: false,
                    args_sent: String::new(),
                }),
            );
        }
    }

    fn header_for(&mut self, idx: u64, out: &mut Vec<Bytes>) {
        self.ensure_tool_at(idx);
        let mut emit: Option<(usize, String, String)> = None;
        if let Some(Tracked::Tool(t)) = self.items.get_mut(&idx) {
            if !t.header_sent {
                t.header_sent = true;
                emit = Some((t.chat_index, t.call_id.clone(), t.name.clone()));
            }
        }
        if let Some((chat_index, id, name)) = emit {
            let d = json!({"tool_calls": [{"index": chat_index, "id": id, "type": "function", "function": {"name": name, "arguments": ""}}]});
            let delta = role_delta(
                &mut self.role_sent,
                d.as_object().cloned().unwrap_or_default(),
            );
            push_chunk(out, &self.id, self.created, &self.model, delta, None, None);
        }
    }

    fn emit_args(&mut self, idx: u64, piece: &str, out: &mut Vec<Bytes>) {
        if piece.is_empty() {
            return;
        }
        self.header_for(idx, out);
        let chat_index = match self.items.get(&idx) {
            Some(Tracked::Tool(t)) => t.chat_index,
            _ => return,
        };
        if let Some(Tracked::Tool(t)) = self.items.get_mut(&idx) {
            t.args_sent.push_str(piece);
        }
        let d = json!({"tool_calls": [{"index": chat_index, "function": {"arguments": piece}}]});
        let delta = role_delta(
            &mut self.role_sent,
            d.as_object().cloned().unwrap_or_default(),
        );
        push_chunk(out, &self.id, self.created, &self.model, delta, None, None);
    }

    fn fallback_args(&mut self, idx: u64, full: &str, out: &mut Vec<Bytes>) {
        self.ensure_tool_at(idx);
        let remainder = match self.items.get(&idx) {
            Some(Tracked::Tool(t)) if !t.args_sent.is_empty() && full.starts_with(&t.args_sent) => {
                full[t.args_sent.len()..].to_owned()
            }
            Some(Tracked::Tool(t)) if t.args_sent.is_empty() => full.to_owned(),
            _ => String::new(),
        };
        self.emit_args(idx, &remainder, out);
    }

    fn emit_text(&mut self, idx: u64, text: &str, force_fallback: bool, out: &mut Vec<Bytes>) {
        if text.is_empty() {
            return;
        }
        self.items
            .entry(idx)
            .or_insert(Tracked::Text { text_sent: false });
        if force_fallback {
            if let Some(Tracked::Text { text_sent }) = self.items.get(&idx) {
                if *text_sent {
                    return;
                }
            }
        }
        if let Some(Tracked::Text { text_sent }) = self.items.get_mut(&idx) {
            *text_sent = true;
        }
        let d = role_delta(
            &mut self.role_sent,
            Map::from_iter([(String::from("content"), Value::from(text))]),
        );
        push_chunk(out, &self.id, self.created, &self.model, d, None, None);
    }

    fn close(&mut self, out: &mut Vec<Bytes>) {
        if self.finished {
            return;
        }
        self.finished = true;
        let finish = finish_reason_of(None, self.incomplete_reason.as_deref(), self.next_tool > 0);
        let delta = role_delta(&mut self.role_sent, Map::new());
        push_chunk(
            out,
            &self.id,
            self.created,
            &self.model,
            delta,
            Some(finish),
            self.usage.clone(),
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
            "response.created" => {
                if let Some(id) = v.pointer("/response/id").and_then(Value::as_str) {
                    self.id = id.to_owned();
                }
                if let Some(m) = v.pointer("/response/model").and_then(Value::as_str) {
                    self.model = m.to_owned();
                }
            }
            "response.output_item.added" => {
                let idx = self.resolve_index(&v);
                let item = v.get("item").cloned().unwrap_or_else(|| json!({}));
                self.register_item(idx, &item);
                if item.get("type").and_then(Value::as_str) == Some("function_call") {
                    self.header_for(idx, out);
                }
            }
            "response.output_text.delta" => {
                let idx = self.resolve_index(&v);
                if let Some(d) = v.get("delta").and_then(Value::as_str) {
                    self.emit_text(idx, d, false, out);
                }
            }
            "response.function_call_arguments.delta" => {
                let idx = self.resolve_index(&v);
                if let Some(d) = v.get("delta").and_then(Value::as_str) {
                    self.emit_args(idx, d, out);
                }
            }
            "response.function_call_arguments.done" => {
                let idx = self.resolve_index(&v);
                self.ensure_tool_at(idx);
                if let Some(Tracked::Tool(t)) = self.items.get_mut(&idx) {
                    if let Some(c) = v
                        .get("call_id")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        t.call_id = c.to_owned();
                    }
                    if let Some(n) = v
                        .get("name")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        t.name = n.to_owned();
                    }
                }
                self.header_for(idx, out);
                if let Some(full) = v.get("arguments").and_then(Value::as_str) {
                    self.fallback_args(idx, full, out);
                }
            }
            "response.output_item.done" => {
                let idx = self.resolve_index(&v);
                let item = v.get("item").cloned().unwrap_or_else(|| json!({}));
                self.register_item(idx, &item);
                match item.get("type").and_then(Value::as_str) {
                    Some("function_call") => {
                        self.header_for(idx, out);
                        if let Some(full) = item.get("arguments").and_then(Value::as_str) {
                            self.fallback_args(idx, full, out);
                        }
                    }
                    Some("message") => {
                        let text = output_text_of(item.get("content").unwrap_or(&Value::Null));
                        self.emit_text(idx, &text, true, out);
                    }
                    _ => {}
                }
            }
            "response.reasoning_text.delta" | "response.reasoning_summary_text.delta" => {
                if let Some(t) = v
                    .get("delta")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    let d = role_delta(
                        &mut self.role_sent,
                        Map::from_iter([(String::from("reasoning_content"), Value::from(t))]),
                    );
                    push_chunk(out, &self.id, self.created, &self.model, d, None, None);
                }
            }
            "response.completed" | "response.incomplete" => {
                if let Some(r) = v.get("response") {
                    if let Some(u) = r.get("usage").filter(|u| u.is_object()) {
                        self.usage = Some(responses_usage_json(u));
                    }
                    self.incomplete_reason = r
                        .pointer("/incomplete_details/reason")
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                    for item in r
                        .get("output")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                    {
                        if item.get("type").and_then(Value::as_str) == Some("function_call") {
                            let cid = item.get("call_id").and_then(Value::as_str).unwrap_or("");
                            let known = self.items.values().any(|t| matches!(t, Tracked::Tool(x) if x.call_id == cid && !cid.is_empty()));
                            if !known {
                                let slot =
                                    self.items.keys().next_back().map(|k| k + 1).unwrap_or(0);
                                self.register_item(slot, item);
                                self.header_for(slot, out);
                                if let Some(full) = item.get("arguments").and_then(Value::as_str) {
                                    self.fallback_args(slot, full, out);
                                }
                            }
                        }
                    }
                }
                self.close(out);
            }
            "response.failed" | "error" => {
                self.finished = true;
                let err = v
                    .get("error")
                    .or_else(|| v.pointer("/response/error"))
                    .unwrap_or(&v);
                let msg = err
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("responses stream error");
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

    fn provider_with_ceiling() -> Provider {
        toml::from_str("name = \"copilot\"\nkind = \"copilot\"\nmax_output_tokens = 40\nresponses_omit_sampling = true\n").unwrap()
    }

    #[test]
    fn request_shape_call_id_store_and_tool_choice() {
        let p = provider_with_ceiling();
        let chat = json!({
            "model": "gpt-up", "max_tokens": 5, "temperature": 0.2, "stream_options": {"include_usage": true},
            "reasoning_effort": "high",
            "messages": [
                {"role": "system", "content": "sys text"},
                {"role": "user", "content": [{"type": "text", "text": "see"}, {"type": "image_url", "image_url": {"url": "https://x/img.png"}}]},
                {"role": "assistant", "content": "hi", "tool_calls": [{"id": "call_abc", "type": "function", "function": {"name": "fn", "arguments": "{\"a\":1}"}}]},
                {"role": "tool", "tool_call_id": "call_abc", "content": [{"type": "text", "text": "out"}]}
            ],
            "tools": [{"type": "function", "function": {"name": "fn", "parameters": {"type": "object"}}}],
            "tool_choice": {"type": "function", "function": {"name": "fn"}}
        });
        let b = build_request(&chat, "gpt-up", &p);
        assert_eq!(b["store"], false);
        assert_eq!(b["max_output_tokens"], 16);
        assert_eq!(
            build_request(&json!({"max_tokens": 100}), "m", &p)["max_output_tokens"],
            40
        );
        assert_eq!(b["instructions"], "sys text");
        assert!(
            b.get("stream_options").is_none()
                && b.get("temperature").is_none()
                && b.get("include").is_none()
        );
        assert_eq!(b["reasoning"], json!({"effort": "high"}));
        assert_eq!(b["tools"][0]["type"], "function");
        assert!(b["tools"][0].get("function").is_none());
        assert_eq!(b["tool_choice"], json!({"type": "function", "name": "fn"}));
        let input = b["input"].as_array().unwrap();
        assert_eq!(input[0]["content"][1]["type"], "input_image");
        assert_eq!(input[0]["content"][1]["image_url"], "https://x/img.png");
        let fc = input.iter().find(|i| i["type"] == "function_call").unwrap();
        assert_eq!(fc["call_id"], "call_abc");
        let out = input
            .iter()
            .find(|i| i["type"] == "function_call_output")
            .unwrap();
        assert_eq!(out["call_id"], "call_abc");
        assert_eq!(out["output"], "out");
        let off = json!({"reasoning_effort": "off"});
        assert!(build_request(&off, "m", &p).get("reasoning").is_none());
    }

    #[test]
    fn response_usage_and_finish_mapping() {
        let v = json!({
            "id": "r1", "status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"},
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "Hel"}, {"type": "output_text", "text": "lo"}]}],
            "usage": {"input_tokens": 12, "output_tokens": 4, "total_tokens": 16, "input_tokens_details": {"cached_tokens": 5}}
        });
        let r = response_json(&v);
        assert_eq!(r["choices"][0]["message"]["content"], "Hello");
        assert_eq!(r["choices"][0]["finish_reason"], "length");
        let u = crate::proxy::usage_from_json(&r).unwrap();
        assert_eq!(
            (u.prompt, u.completion, u.cache_read),
            (Some(12), Some(4), Some(5))
        );
    }

    #[test]
    fn stream_parallel_calls_call_id_roundtrip_no_double_done_args() {
        let mut s = ResponsesStream::new();
        let mut out = Vec::new();
        let events = [
            r#"{"type":"response.created","response":{"id":"resp_1","model":"gpt"}}"#,
            r#"{"type":"response.output_text.delta","output_index":0,"delta":"Hello "}"#,
            r#"{"type":"response.output_item.added","output_index":1,"item":{"type":"function_call","id":"fc_1","call_id":"call_A","name":"f1"}}"#,
            r#"{"type":"response.output_item.added","output_index":3,"item":{"type":"function_call","id":"fc_2","call_id":"call_B","name":"f2"}}"#,
            r#"{"type":"response.function_call_arguments.delta","output_index":1,"item_id":"fc_1","delta":"{\"x\":"}"#,
            r#"{"type":"response.output_text.delta","output_index":2,"delta":"mid"}"#,
            r#"{"type":"response.function_call_arguments.delta","output_index":1,"item_id":"fc_1","delta":"1}"}"#,
            r#"{"type":"response.function_call_arguments.done","output_index":1,"item_id":"fc_1","arguments":"{\"x\":1}"}"#,
            r#"{"type":"response.function_call_arguments.done","output_index":3,"item_id":"fc_2","call_id":"call_B","arguments":"{\"y\":2}"}"#,
            r#"{"type":"response.output_item.done","output_index":0,"item":{"type":"message","content":[{"type":"output_text","text":"Hello mid"}]}}"#,
            r#"{"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":20,"output_tokens":9,"total_tokens":29,"input_tokens_details":{"cached_tokens":6}}}}"#,
        ];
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
        let mut raw = Vec::new();
        for b in &out {
            raw.extend_from_slice(b);
        }
        let mut dec = SseDecoder::default();
        let mut evs = dec.push(&raw);
        evs.extend(dec.finish());
        let mut ids = Vec::new();
        let mut args: std::collections::BTreeMap<u64, String> = Default::default();
        let mut text = String::new();
        let mut last = None;
        let mut done_count = 0;
        for e in evs {
            if e.data == "[DONE]" {
                done_count += 1;
                continue;
            }
            let v: Value = serde_json::from_str(&e.data).unwrap();
            if v["choices"][0]["finish_reason"].is_string() {
                last = Some(v.clone());
            }
            for tc in v
                .pointer("/choices/0/delta/tool_calls")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                let idx = tc["index"].as_u64().unwrap();
                if let Some(id) = tc["id"].as_str().filter(|s| !s.is_empty()) {
                    ids.push((idx, id.to_owned()));
                }
                args.entry(idx).or_default().push_str(
                    tc.pointer("/function/arguments")
                        .and_then(Value::as_str)
                        .unwrap_or(""),
                );
            }
            if let Some(t) = v
                .pointer("/choices/0/delta/content")
                .and_then(Value::as_str)
            {
                text.push_str(t);
            }
        }
        assert_eq!(
            ids,
            vec![(0, "call_A".to_owned()), (1, "call_B".to_owned())],
            "ids use call_id unchanged and indices 0,1 despite output_index 1,3"
        );
        assert_eq!(args.get(&0).map(String::as_str), Some("{\"x\":1}"));
        assert_eq!(args.get(&1).map(String::as_str), Some("{\"y\":2}"));
        assert_eq!(text, "Hello mid");
        assert_eq!(done_count, 1);
        let last = last.unwrap();
        assert_eq!(last["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(
            last.pointer("/usage/prompt_tokens_details/cached_tokens")
                .and_then(Value::as_i64),
            Some(6)
        );
    }
}
