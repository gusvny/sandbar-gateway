use axum::body::Bytes;
use futures::stream::Stream;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::pin::Pin;
use std::task::{Context, Poll};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: String,
}

#[derive(Default)]
pub struct SseDecoder {
    buf: Vec<u8>,
    data_lines: Vec<String>,
    event_name: Option<String>,
}

impl SseDecoder {
    pub fn push(&mut self, bytes: &[u8]) -> Vec<SseEvent> {
        self.buf.extend_from_slice(bytes);
        let mut out = Vec::new();
        let mut pos = 0usize;
        while let Some(rel) = self.buf[pos..].iter().position(|b| *b == b'\n') {
            let end = pos + rel;
            let mut line = self.buf[pos..end].to_vec();
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            self.line(&line, &mut out);
            pos = end + 1;
        }
        if pos > 0 {
            self.buf.drain(..pos);
        }
        out
    }

    pub fn finish(&mut self) -> Vec<SseEvent> {
        let mut out = Vec::new();
        if !self.buf.is_empty() {
            let mut tail = std::mem::take(&mut self.buf);
            if tail.last() == Some(&b'\r') {
                tail.pop();
            }
            self.line(&tail, &mut out);
        }
        self.dispatch(&mut out);
        out
    }

    fn line(&mut self, line: &[u8], out: &mut Vec<SseEvent>) {
        if line.is_empty() {
            self.dispatch(out);
            return;
        }
        if line.starts_with(b":") {
            return;
        }
        let (field, value) = match line.iter().position(|b| *b == b':') {
            Some(i) => {
                let mut v = &line[i + 1..];
                if v.first() == Some(&b' ') {
                    v = &v[1..];
                }
                (&line[..i], v)
            }
            None => (line, &line[line.len()..]),
        };
        let value_str = String::from_utf8_lossy(value).into_owned();
        match field {
            b"data" => self.data_lines.push(value_str),
            b"event" => self.event_name = Some(value_str),
            _ => {}
        }
    }

    fn dispatch(&mut self, out: &mut Vec<SseEvent>) {
        if self.data_lines.is_empty() {
            self.event_name = None;
            return;
        }
        let data = self.data_lines.join("\n");
        self.data_lines.clear();
        let event = self.event_name.take();
        out.push(SseEvent { event, data });
    }
}

pub fn chat_chunk(
    id: &str,
    created: i64,
    model: &str,
    delta: Value,
    finish_reason: Option<&str>,
    usage: Option<Value>,
) -> Value {
    let mut v = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    });
    if let Some(u) = usage {
        v["usage"] = u;
    }
    v
}

pub fn push_chunk(
    out: &mut Vec<Bytes>,
    id: &str,
    created: i64,
    model: &str,
    delta: Value,
    finish_reason: Option<&str>,
    usage: Option<Value>,
) {
    let v = chat_chunk(id, created, model, delta, finish_reason, usage);
    if let Ok(mut s) = serde_json::to_vec(&v) {
        let mut frame = b"data: ".to_vec();
        frame.append(&mut s);
        frame.extend_from_slice(b"\n\n");
        out.push(Bytes::from(frame));
    }
}

pub fn push_done(out: &mut Vec<Bytes>) {
    out.push(Bytes::from_static(b"data: [DONE]\n\n"));
}

pub fn push_error(out: &mut Vec<Bytes>, message: &str, err_type: &str) {
    let v = json!({"error": {"message": message, "type": err_type}});
    if let Ok(s) = serde_json::to_vec(&v) {
        let mut frame = b"data: ".to_vec();
        let mut s = s;
        frame.append(&mut s);
        frame.extend_from_slice(b"\n\n");
        out.push(Bytes::from(frame));
    }
    push_done(out);
}

pub fn anthropic_finish_reason(reason: Option<&str>) -> &'static str {
    match reason.unwrap_or("") {
        "end_turn" | "stop_sequence" | "pause_turn" => "stop",
        "tool_use" => "tool_calls",
        "max_tokens" | "model_context_window_exceeded" => "length",
        _ => "stop",
    }
}

pub fn role_delta(role_sent: &mut bool, mut delta: serde_json::Map<String, Value>) -> Value {
    if !*role_sent {
        delta.insert("role".to_owned(), Value::from("assistant"));
        *role_sent = true;
    }
    Value::Object(delta)
}

pub enum Bridge {
    Messages(crate::copilot::messages::MessagesStream),
    Responses(crate::copilot::responses::ResponsesStream),
}

impl Bridge {
    fn on_event(&mut self, ev: &SseEvent, out: &mut Vec<Bytes>) {
        match self {
            Bridge::Messages(b) => b.on_event(ev, out),
            Bridge::Responses(b) => b.on_event(ev, out),
        }
    }

    fn finish(&mut self, out: &mut Vec<Bytes>) {
        match self {
            Bridge::Messages(b) => b.finish(out),
            Bridge::Responses(b) => b.finish(out),
        }
    }
}

struct Driver {
    upstream: Pin<Box<dyn Stream<Item = Result<Bytes, reqwest::Error>> + Send>>,
    decoder: SseDecoder,
    bridge: Bridge,
    queue: VecDeque<Bytes>,
    ended: bool,
}

impl Stream for Driver {
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let st = self.get_mut();
        loop {
            if let Some(b) = st.queue.pop_front() {
                return Poll::Ready(Some(Ok(b)));
            }
            if st.ended {
                return Poll::Ready(None);
            }
            match Pin::new(&mut st.upstream).poll_next(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(Some(Ok(bytes))) => {
                    let events = st.decoder.push(&bytes);
                    let mut produced = Vec::new();
                    for ev in events {
                        st.bridge.on_event(&ev, &mut produced);
                    }
                    st.queue.extend(produced);
                }
                Poll::Ready(Some(Err(_))) | Poll::Ready(None) => {
                    st.ended = true;
                    let tail = st.decoder.finish();
                    let mut produced = Vec::new();
                    for ev in tail {
                        st.bridge.on_event(&ev, &mut produced);
                    }
                    st.bridge.finish(&mut produced);
                    st.queue.extend(produced);
                }
            }
        }
    }
}

pub fn translate_sse_stream<S>(
    upstream: S,
    bridge: Bridge,
) -> impl Stream<Item = Result<Bytes, std::io::Error>> + Send
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static,
{
    Driver {
        upstream: Box::pin(upstream),
        decoder: SseDecoder::default(),
        bridge,
        queue: VecDeque::new(),
        ended: false,
    }
}

pub fn chat_json_to_sse_bytes(chat: &Value) -> Bytes {
    let id = chat
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("chatcmpl-bridge");
    let created = chat
        .get("created")
        .and_then(Value::as_i64)
        .unwrap_or_else(crate::db::now);
    let model = chat
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("copilot");
    let msg = chat
        .pointer("/choices/0/message")
        .cloned()
        .unwrap_or_else(|| json!({"role": "assistant"}));
    let finish = chat
        .pointer("/choices/0/finish_reason")
        .and_then(Value::as_str)
        .unwrap_or("stop");
    let usage = chat.get("usage").cloned();
    let mut out = Vec::new();
    push_chunk(&mut out, id, created, model, msg, None, None);
    push_chunk(&mut out, id, created, model, json!({}), Some(finish), usage);
    push_done(&mut out);
    let mut acc = Vec::new();
    for b in out {
        acc.extend_from_slice(&b);
    }
    acc.into()
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn sse_decoder_handles_byte_splits_comments_multiline_and_trailing_event() {
        let payload = b": ping\r\nevent: message\r\ndata: {\"a\":\ndata: \"\xE4\xBD\xA0\xE5\xA5\xBD\"}\n\n\ndata: {\"tail\":1}";
        let mut dec = SseDecoder::default();
        let mut got = Vec::new();
        for b in payload {
            got.extend(dec.push(std::slice::from_ref(b)));
        }
        assert_eq!(
            got.len(),
            1,
            "trailing event without blank line dispatches on finish"
        );
        assert_eq!(got[0].event.as_deref(), Some("message"));
        let v: Value = serde_json::from_str(&got[0].data).unwrap();
        assert_eq!(v, json!({"a": "你好"}));
        let tail = dec.finish();
        assert_eq!(tail.len(), 1);
        assert_eq!(tail[0].data, "{\"tail\":1}");
    }

    #[tokio::test]
    async fn translate_sse_driver_flushes_cut_upstream_and_finishes_once() {
        use futures::StreamExt;
        let part1 = b"data: {\"type\":\"message_start\",\"message\":{\"id\":\"m\",\"usage\":{\"input_tokens\":4}}\n\n";
        let part2 = b"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"abc\"}}\n\ndata: {\"type\":\"content_block_del";
        let chunks = vec![
            Ok(axum::body::Bytes::copy_from_slice(part1)),
            Ok(axum::body::Bytes::copy_from_slice(part2)),
        ];
        let upstream = futures::stream::iter(chunks);
        let bridge = Bridge::Messages(crate::copilot::messages::MessagesStream::new());
        let collected: Vec<axum::body::Bytes> = translate_sse_stream(upstream, bridge)
            .map(|r| r.unwrap())
            .collect()
            .await;
        let mut all = Vec::new();
        for b in collected {
            all.extend_from_slice(&b);
        }
        let text = String::from_utf8(all).unwrap();
        assert!(
            text.contains("\"content\":\"abc\""),
            "translated content survived TCP splits: {text}"
        );
        assert!(text.ends_with("data: [DONE]\n\n"));
        assert!(crate::proxy::usage_from_bytes(text.as_bytes(), true).is_some());
    }

    #[test]
    fn json_to_sse_carries_usage_for_recorder() {
        let v = json!({"id": "x", "model": "m", "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}});
        let bytes = chat_json_to_sse_bytes(&v);
        let u = crate::proxy::usage_from_bytes(&bytes, true).unwrap();
        assert_eq!((u.prompt, u.completion), (Some(3), Some(1)));
    }
}
