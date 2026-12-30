//! OpenAI-compatible proxy: `/v1/*` with a task-bound bearer token.
//!
//! Request bytes pass through untouched except for two allowed edits: a streaming
//! chat-completions request gets `stream_options: {include_usage: true}` spliced in
//! when the provider accepts it, and a `max_tokens` above the output-token limit the
//! provider declares is clamped to that limit. Response bytes are streamed back as they
//! arrive; the gateway only reads them to take the provider's `usage` object (last SSE
//! frame that carries one, as llm-gateway-rs does).
//!
//! The shape of the stream tap and the list of upstream headers worth copying are
//! derived from llm-gateway-rs `src/routes/proxy.rs` (MIT, poly-workshop), see NOTICE.

use crate::config::Route;
use crate::db::{self, Class, Db, Move, NewUsage, TokenRow, Usage};
use crate::{App, error_json};
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::body::Bytes;
use axum::Json;
use futures::{Stream, StreamExt};
use serde_json::Value;
use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

const UPSTREAM_REQUEST_HEADERS: &[&str] =
    &["content-type", "accept", "openai-organization", "openai-beta", "http-referer", "x-title"];
const UPSTREAM_RESPONSE_HEADERS: &[&str] = &[
    "x-ratelimit-limit-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-requests",
    "x-ratelimit-reset-tokens",
    "x-request-id",
    "openai-processing-ms",
    "openai-organization",
];
const CALLER_CLOSE_GRACE_S: i64 = 5;
const CALLER_CLOSE_TICK: Duration = Duration::from_millis(100);
const CLIENT_CLOSED_NOTE: &str = "client closed before the response ended";
const CALLER_CLOSED_AFTER_ANSWER: &str = "caller closed after the answer; stream read to its end";

pub fn bearer(headers: &HeaderMap) -> Option<String> {
    let v = headers.get(header::AUTHORIZATION)?.to_str().ok()?;
    let t = v.strip_prefix("Bearer ")?.trim();
    (!t.is_empty()).then(|| t.to_string())
}

/// Everything known about one proxied request, filled in as it goes, written once.
struct Record {
    token: TokenRow,
    requested_model: String,
    provider: String,
    model: String,
    path: String,
    stream: bool,
    status: u16,
    class: Class,
    usage: Usage,
    usage_source: String,
    note: Option<String>,
    moves: Vec<Move>,
    started: Instant,
    first_byte: Option<Instant>,
    last_sent: Option<Instant>,
    longest_silence: Option<Duration>,
    first_byte_ms: Option<i64>,
    longest_silence_ms: Option<i64>,
    latency_ms: i64,
    written: bool,
    served_for: Option<Duration>,
}

impl Record {
    fn sent(&mut self, at: Instant) {
        if self.first_byte.is_none() {
            self.first_byte = Some(at);
        }
        if let Some(last) = self.last_sent.replace(at) {
            let silence = at.duration_since(last);
            if self.longest_silence.is_none_or(|longest| silence > longest) {
                self.longest_silence = Some(silence);
            }
        }
    }

    fn settle_moves(&mut self) {
        let context_tokens = self.usage.prompt;
        for moved in &mut self.moves {
            moved.context_tokens = context_tokens;
        }
        if let Some(last) = self.moves.last_mut() {
            last.cached_tokens = self.usage.cache_read;
        }
    }

    fn finish(&mut self, buffer: Option<&[u8]>, note: Option<String>) {
        if self.written {
            return;
        }
        self.written = true;
        if let Some(b) = buffer {
            if let Some(u) = usage_from_bytes(b, self.stream) {
                self.usage = u;
                self.usage_source = "provider".into();
            }
        }
        if note.is_some() {
            self.note = note;
        }
        self.settle_moves();
        self.latency_ms = self.served_for.unwrap_or_else(|| self.started.elapsed()).as_millis() as i64;
        self.first_byte_ms = self.first_byte.map(|at| at.duration_since(self.started).as_millis() as i64);
        self.longest_silence_ms = self.stream.then(|| self.longest_silence.map_or(0, |silence| silence.as_millis() as i64));
        tracing::info!(
            "req token={} task={} project={} requested={} model={} provider={} stream={} status={} class={} in={:?} out={:?} cache={:?} cache_write={:?} total={:?} usage={} moves={} first_byte_ms={} latency_ms={} longest_silence_ms={} note={}",
            &self.token.id[..8.min(self.token.id.len())],
            self.token.task_id,
            self.token.project,
            self.requested_model,
            self.model,
            self.provider,
            self.stream,
            self.status,
            self.class.name(),
            self.usage.prompt,
            self.usage.completion,
            self.usage.cache_read,
            self.usage.cache_write,
            self.usage.total,
            self.usage_source,
            self.moves.len(),
            self.first_byte_ms.map(|v| v.to_string()).unwrap_or_default(),
            self.latency_ms,
            self.longest_silence_ms.map(|v| v.to_string()).unwrap_or_default(),
            self.note.clone().unwrap_or_default()
        );
    }
}

/// Writes the record when the stream ends; if the client goes away first, Drop still
/// records what was seen (with a note), so a token's usage never silently vanishes.
struct Writer {
    db: Db,
    rec: Option<Record>,
}

impl Writer {
    fn new(db: Db, rec: Record) -> Writer {
        Writer { db, rec: Some(rec) }
    }

    fn write(&mut self, buffer: Option<&[u8]>, note: Option<String>) {
        if let Some(mut r) = self.rec.take() {
            r.finish(buffer, note);
            let new = NewUsage {
                token_id: r.token.id,
                task_id: r.token.task_id,
                project: r.token.project,
                bot: r.token.bot,
                requested_model: r.requested_model,
                provider: r.provider,
                model: r.model,
                path: r.path,
                stream: r.stream,
                status: r.status,
                class: r.class,
                usage: r.usage,
                usage_source: r.usage_source,
                note: r.note,
                first_byte_ms: r.first_byte_ms,
                longest_silence_ms: r.longest_silence_ms,
                latency_ms: r.latency_ms,
                moves: r.moves,
            };
            let _ = db::insert_usage(&self.db, &new);
        }
    }

    fn client_closed(&mut self, served_for: Option<Duration>) {
        if let Some(r) = self.rec.as_mut() {
            r.class = Class::Transport;
            r.served_for = served_for;
        }
        self.write(None, Some(CLIENT_CLOSED_NOTE.into()));
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        self.client_closed(None);
    }
}

/// The listener is bound to 127.0.0.1; peers seen as non-loopback are containers
/// reaching it through the host's docker gateway, which is the intended callers.
pub async fn proxy(State(app): State<Arc<App>>, req: axum::extract::Request) -> Response {
    let started = Instant::now();
    let path = req.uri().path().to_string();
    let Some(token_plain) = bearer(req.headers()) else {
        return error_json(StatusCode::UNAUTHORIZED, "missing bearer token");
    };
    let db = app.db.clone();
    let lookup = tokio::task::spawn_blocking(move || db::lookup_token(&db, &token_plain)).await;
    let Ok(Ok(Some(token))) = lookup else {
        tracing::warn!("req path={path} status=401 reason=token unknown, revoked or expired");
        return error_json(StatusCode::UNAUTHORIZED, "token is unknown, revoked or expired");
    };

    let (parts, body) = req.into_parts();
    let body_bytes = match axum::body::to_bytes(body, 64 << 20).await {
        Ok(b) => b,
        Err(e) => return error_json(StatusCode::BAD_REQUEST, &format!("cannot read request body: {e}")),
    };
    // One configuration snapshot per request: the file is statted here, so a provider added
    // or removed since the last request is honoured without a restart.
    let snap = app.cfg.snapshot();

    // The model catalogue is the gateway's own configuration, not the provider's: the
    // configured models are exactly what this gateway serves, in the configured order.
    if parts.method == Method::GET && path == "/v1/models" {
        return Json(models_json(&snap.cfg, &app.marks.standing_marks())).into_response();
    }
    // Other GETs pass through (e.g. /v1/models on a provider that has more metadata): nothing
    // to account.
    if parts.method == Method::GET {
        return passthrough_get(&app, &snap, &token, &parts.headers, &path, &body_bytes).await;
    }
    if parts.method != Method::POST {
        return error_json(StatusCode::METHOD_NOT_ALLOWED, "only GET and POST are proxied");
    }

    let json: Value = match serde_json::from_slice(&body_bytes) {
        Ok(v) => v,
        Err(e) => return error_json(StatusCode::BAD_REQUEST, &format!("request body is not JSON: {e}")),
    };
    let Some(model) = json.get("model").and_then(|m| m.as_str()).map(str::to_owned) else {
        return error_json(StatusCode::BAD_REQUEST, "\"model\" is required");
    };
    let sources = snap.cfg.sources(&model);
    if sources.is_empty() {
        return error_json(StatusCode::BAD_REQUEST, &format!("model \"{model}\" is not served by this gateway"));
    }
    if let Some(marked) = routes_all_marked(&app.marks, &sources) {
        tracing::warn!(
            "req path={path} model={model} status=429 reason=provider quota; every source is marked: {}; the gateway probes each of them every three minutes",
            marked.join(", ")
        );
        return error_json(StatusCode::TOO_MANY_REQUESTS, &all_marked_message(&model, &marked));
    }
    let stream = json.get("stream").and_then(|s| s.as_bool()).unwrap_or(false);
    let sources = begin_on_the_last_source(&app, &token, &model, sources).await;
    let mut index = sources
        .iter()
        .position(|source| app.marks.standing(&source.name()).is_none())
        .expect("a call whose every source is marked was refused above");
    let output_limit = json.get("max_tokens").and_then(Value::as_u64).map(|asked| sources[index].provider.max_output_tokens.map_or(asked, |own| asked.min(own)));
    let mut record = Record {
        token,
        requested_model: model.clone(),
        provider: String::new(),
        model: String::new(),
        path: path.clone(),
        stream,
        status: 0,
        class: Class::Transport,
        usage: Usage::default(),
        usage_source: "none".into(),
        note: None,
        moves: Vec::new(),
        started,
        first_byte: None,
        last_sent: None,
        longest_silence: None,
        first_byte_ms: None,
        longest_silence_ms: None,
        latency_ms: 0,
        written: false,
        served_for: None,
    };
    let failure = loop {
        let source = &sources[index];
        let provider = source.provider;
        let route_name = source.name();
        let idle = Duration::from_secs(provider.idle_timeout_s(snap.cfg.idle_timeout_s()));
        let ceiling = output_limit.map_or(provider.max_output_tokens, |decided| Some(provider.max_output_tokens.map_or(decided, |own| decided.min(own))));
        let (upstream_body, edits) = upstream_body(&json, &body_bytes, source, &model, stream, &path, ceiling);
        let name_attempt = |record: &mut Record, event_stream: bool| {
            record.provider = provider.name.clone();
            record.model = source.model.clone();
            record.stream = stream || event_stream;
            record.note = edits.note();
        };
        let key = snap.keys.get(&provider.name).cloned().unwrap_or_default();
        let url = format!("{}{}", provider.base_url, path.strip_prefix("/v1").unwrap_or(&path));
        let attempt_started = Instant::now();
        let upstream = if provider.is_copilot() {
            let cred_path = provider.credentials_path(Some(&snap.path), &app.state_dir);
            match crate::copilot::send_and_translate(&app.http, &app.tokens, &cred_path, crate::copilot::PlanRequest { provider, chat: &json, upstream_model: &source.upstream, stream, ceiling }).await {
                Ok(u) => u,
                Err(e) => {
                    tracing::error!("upstream {} copilot request failed: {}", provider.name, e);
                    name_attempt(&mut record, false);
                    return unanswered(&app, record, format!("copilot upstream failed: {e}"), "copilot upstream failed");
                }
            }
        } else {
            match send_upstream(&app.http, &url, &key, &parts.headers, upstream_body, stream, &model).await {
                Ok(upstream) => upstream,
                Err(e) => {
                    let cause = e.without_url().to_string();
                    tracing::error!("upstream {} connection failed: {}", provider.name, cause);
                    name_attempt(&mut record, false);
                    return unanswered(&app, record, format!("upstream connection failed: {cause}"), "upstream connection failed");
                }
            }
        };
        let status = upstream.status().as_u16();
        let upstream_headers = upstream.headers().clone();
        let is_event_stream = event_stream_answer(&upstream_headers);
        let failure = if (200..300).contains(&status) {
            let head = if is_event_stream {
                read_head(upstream, &route_name, idle).await
            } else if stream {
                Head::Serving { held: Vec::new(), rest: Box::pin(upstream.bytes_stream()) }
            } else {
                let bytes = match upstream.bytes().await {
                    Ok(bytes) => bytes,
                    Err(e) => {
                        name_attempt(&mut record, false);
                        return unanswered(&app, record, format!("upstream body failed: {}", e.without_url()), "upstream body failed");
                    }
                };
                app.marks.served(&route_name);
                name_attempt(&mut record, false);
                return respond(&app, record, status, Class::Succeeded, response_headers_of(&upstream_headers), bytes, None);
            };
            match head {
                Head::Serving { held, rest } => {
                    app.marks.served(&route_name);
                    name_attempt(&mut record, is_event_stream);
                    record.status = status;
                    record.class = Class::Succeeded;
                    let tap = TapStream::new(rest, held, Writer::new(app.db.clone(), record), route_name.clone(), idle, is_event_stream, app.clock.clone());
                    let mut response = Response::builder()
                        .status(StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY))
                        .body(Body::from_stream(tap))
                        .unwrap();
                    copy_headers(stream_headers(&upstream_headers), response.headers_mut());
                    return response;
                }
                Head::Refused { held, message, class } => {
                    name_attempt(&mut record, is_event_stream);
                    let note = format!("upstream error: {message}");
                    return respond(&app, record, status, class, stream_headers(&upstream_headers), Bytes::from(held), Some(note));
                }
                Head::Empty { held } => {
                    app.marks.served(&route_name);
                    name_attempt(&mut record, is_event_stream);
                    if is_event_stream {
                        record.status = status;
                        record.class = Class::Succeeded;
                        let mut tap = TapStream::new(Box::pin(futures::stream::empty()), held, Writer::new(app.db.clone(), record), route_name.clone(), idle, is_event_stream, app.clock.clone());
                        tap.ended = true;
                        let mut response = Response::builder()
                            .status(StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY))
                            .body(Body::from_stream(tap))
                            .unwrap();
                        copy_headers(stream_headers(&upstream_headers), response.headers_mut());
                        return response;
                    }
                    return respond(&app, record, status, Class::Succeeded, stream_headers(&upstream_headers), Bytes::from(held), None);
                }
                Head::Failed { note } => {
                    name_attempt(&mut record, is_event_stream);
                    return unanswered(&app, record, note, "upstream body failed");
                }
                Head::CannotServe { body, note } => Failure {
                    provider: provider.name.clone(),
                    route: route_name.clone(),
                    model: source.model.clone(),
                    status: StatusCode::TOO_MANY_REQUESTS.as_u16(),
                    headers: json_headers(),
                    body,
                    note,
                    stream: true,
                    answer_ms: attempt_started.elapsed().as_millis() as i64,
                },
            }
        } else if matches!(status, 429 | 402) {
            let bytes = match upstream.bytes().await {
                Ok(bytes) => bytes,
                Err(e) => {
                    name_attempt(&mut record, false);
                    return unanswered(&app, record, format!("upstream body failed: {}", e.without_url()), "upstream body failed");
                }
            };
            let note = format!("upstream error: {}", error_message(&bytes));
            Failure {
                provider: provider.name.clone(),
                route: route_name.clone(),
                model: source.model.clone(),
                status,
                headers: response_headers_of(&upstream_headers),
                body: bytes,
                note,
                stream,
                answer_ms: attempt_started.elapsed().as_millis() as i64,
            }
        } else {
            let bytes = match upstream.bytes().await {
                Ok(bytes) => bytes,
                Err(e) => {
                    name_attempt(&mut record, false);
                    return unanswered(&app, record, format!("upstream body failed: {}", e.without_url()), "upstream body failed");
                }
            };
            name_attempt(&mut record, false);
            let note = format!("upstream error: {}", error_message(&bytes));
            return respond(&app, record, status, Class::of_status(status), response_headers_of(&upstream_headers), bytes, Some(note));
        };
        let marked = app.marks.cannot_serve(&failure.route, app.clock.now());
        let next = sources[index + 1..].iter().position(|source| app.marks.standing(&source.name()).is_none());
        match next {
            Some(offset) => {
                index += 1 + offset;
                tracing::warn!(
                    "req path={path} model={model} moved from {} ({}) to {}: it cannot serve, counted{}; nothing of that answer reaches the caller",
                    failure.route,
                    failure.status,
                    sources[index].name(),
                    if marked { " and the route is marked" } else { "" }
                );
                record.moves.push(failure.a_move());
            }
            None => break failure,
        }
    };
    end_with_failure(&app, record, failure)
}

async fn begin_on_the_last_source<'a>(app: &Arc<App>, token: &TokenRow, model: &str, sources: Vec<Route<'a>>) -> Vec<Route<'a>> {
    let Some(last) = last_source_of(app, token, model, sources.len()).await else {
        return sources;
    };
    let Some(at) = sources.iter().position(|source| source.provider.name == last) else {
        return sources;
    };
    if app.marks.standing(&sources[at].name()).is_some() {
        return sources;
    }
    let mut begun = vec![sources[at].clone()];
    begun.extend(sources.iter().enumerate().filter(|(i, _)| *i != at).map(|(_, source)| source.clone()));
    begun
}

async fn last_source_of(app: &Arc<App>, token: &TokenRow, model: &str, candidates: usize) -> Option<String> {
    if candidates < 2 {
        return None;
    }
    let db = app.db.clone();
    let task_id = token.task_id.clone();
    let model = model.to_owned();
    match tokio::task::spawn_blocking(move || db::last_source(&db, &task_id, &model)).await {
        Ok(Ok(last)) => last,
        Ok(Err(e)) => {
            tracing::warn!("the last source of the task could not be read: {e:#}");
            None
        }
        Err(e) => {
            tracing::warn!("the last source of the task could not be read: {e}");
            None
        }
    }
}

struct Failure {
    provider: String,
    route: String,
    model: String,
    status: u16,
    headers: HeaderMap,
    body: Bytes,
    note: String,
    stream: bool,
    answer_ms: i64,
}

impl Failure {
    fn a_move(&self) -> Move {
        Move { from: self.route.clone(), why: Class::Quota.name(), status: self.status, answer_ms: self.answer_ms, context_tokens: None, cached_tokens: None }
    }
}

fn routes_all_marked(marks: &crate::marks::Marks, sources: &[Route<'_>]) -> Option<Vec<String>> {
    sources.iter().map(|source| marks.standing(&source.name()).map(|_| source.name())).collect::<Option<Vec<_>>>()
}

fn all_marked_message(model: &str, marked: &[String]) -> String {
    format!("model \"{model}\" has every source marked (provider quota): {}; the gateway probes each of them every three minutes, and calls pass again when a probe is answered", marked.join(", "))
}

type ByteStream = Pin<Box<dyn Stream<Item = Result<Bytes, reqwest::Error>> + Send>>;

struct Edits {
    sent_as: Option<String>,
    injected: bool,
}

impl Edits {
    fn note(&self) -> Option<String> {
        match (self.sent_as.clone(), self.injected) {
            (Some(sent_as), true) => Some(format!("{sent_as}; stream_options.include_usage injected")),
            (Some(sent_as), false) => Some(sent_as),
            (None, true) => Some("stream_options.include_usage injected".to_owned()),
            (None, false) => None,
        }
    }
}

fn upstream_body(json: &Value, body_bytes: &[u8], source: &Route<'_>, requested: &str, stream: bool, path: &str, ceiling: Option<u64>) -> (Bytes, Edits) {
    let provider = source.provider;
    let mut request = json.clone();
    let mut model_rewritten = false;
    if source.upstream != requested {
        if let Some(obj) = request.as_object_mut() {
            obj.insert("model".into(), Value::from(source.upstream.clone()));
            model_rewritten = true;
        }
    }
    let inject = stream
        && path.ends_with("/chat/completions")
        && provider.stream_usage == crate::config::StreamUsage::IncludeUsage
        && request.as_object().is_some_and(|o| !o.contains_key("stream_options"));
    let mut upstream_body = Bytes::copy_from_slice(body_bytes);
    let mut injected = false;
    if let Some((mut edited, requested_tokens, sent)) = clamp_max_tokens(&request, ceiling) {
        tracing::debug!("clamped max_tokens {requested_tokens} -> {sent} for model {} on provider {} (the call's output limit and the provider's own, whichever is smaller)", source.name(), provider.name);
        if inject {
            if let Some(obj) = edited.as_object_mut() {
                obj.insert("stream_options".into(), serde_json::json!({"include_usage": true}));
                injected = true;
            }
        }
        upstream_body = Bytes::from(serde_json::to_vec(&edited).unwrap_or_else(|_| body_bytes.to_vec()));
    } else if inject && !model_rewritten {
        let mut edited = Vec::with_capacity(body_bytes.len() + 48);
        edited.extend_from_slice(b"{\"stream_options\":{\"include_usage\":true}");
        if body_bytes.len() > 2 {
            edited.extend_from_slice(b",");
            edited.extend_from_slice(&body_bytes[1..]);
        } else {
            edited.extend_from_slice(b"}");
        }
        upstream_body = Bytes::from(edited);
        injected = true;
    } else if model_rewritten {
        if inject {
            if let Some(obj) = request.as_object_mut() {
                obj.insert("stream_options".into(), serde_json::json!({"include_usage": true}));
                injected = true;
            }
        }
        upstream_body = Bytes::from(serde_json::to_vec(&request).unwrap_or_else(|_| body_bytes.to_vec()));
    }
    let sent_as = (source.model != source.upstream).then(|| format!("sent as {}", source.upstream));
    (upstream_body, Edits { sent_as, injected })
}

async fn send_upstream(http: &reqwest::Client, url: &str, key: &str, headers: &HeaderMap, body: Bytes, stream: bool, model: &str) -> Result<reqwest::Response, reqwest::Error> {
    let build = || {
        let mut r = http.post(url).header(header::AUTHORIZATION, format!("Bearer {key}"));
        for h in UPSTREAM_REQUEST_HEADERS {
            if let Some(v) = headers.get(*h) {
                r = r.header(HeaderName::from_static(h), v.clone());
            }
        }
        if !headers.contains_key(header::CONTENT_TYPE) {
            r = r.header(header::CONTENT_TYPE, "application/json");
        }
        r.body(body.clone())
    };
    let mut attempts = 0u32;
    loop {
        attempts += 1;
        let upstream = build().send().await?;
        if !stream && upstream.status().is_server_error() && attempts < 2 {
            tracing::warn!("upstream {model} server error status, retrying once on the same source");
            continue;
        }
        return Ok(upstream);
    }
}

fn event_stream_answer(headers: &HeaderMap) -> bool {
    headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).map(|c| c.starts_with("text/event-stream")).unwrap_or(false)
}

fn response_headers_of(upstream_headers: &HeaderMap) -> HeaderMap {
    let mut headers = HeaderMap::new();
    for h in UPSTREAM_RESPONSE_HEADERS {
        if let Some(v) = upstream_headers.get(*h) {
            headers.insert(HeaderName::from_static(h), v.clone());
        }
    }
    if let Some(ct) = upstream_headers.get(header::CONTENT_TYPE) {
        headers.insert(header::CONTENT_TYPE, ct.clone());
    }
    headers
}

fn stream_headers(upstream_headers: &HeaderMap) -> HeaderMap {
    let mut headers = response_headers_of(upstream_headers);
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    headers
}

fn json_headers() -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
    headers
}

fn error_bytes(msg: &str) -> Bytes {
    Bytes::from(serde_json::json!({ "error": { "message": msg, "type": "gateway_error" } }).to_string())
}

fn respond(app: &Arc<App>, mut record: Record, status: u16, class: Class, headers: HeaderMap, bytes: Bytes, note: Option<String>) -> Response {
    record.status = status;
    record.class = class;
    if let Some(u) = usage_from_bytes(&bytes, record.stream) {
        record.usage = u;
        record.usage_source = "provider".into();
    }
    record.sent(Instant::now());
    record.finish(Some(&bytes), note);
    if let Some(dir) = &app.bodies_dir {
        let _ = std::fs::write(dir.join(format!("{}-{}.resp", now_stamp(), &record.token.id[..8.min(record.token.id.len())])), &bytes);
    }
    let mut writer = Writer::new(app.db.clone(), record);
    writer.write(Some(&bytes), None);
    let mut response = Response::builder().status(StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY)).body(Body::from(bytes)).unwrap();
    copy_headers(headers, response.headers_mut());
    response
}

fn unanswered(app: &Arc<App>, mut record: Record, note: String, message: &'static str) -> Response {
    record.status = StatusCode::BAD_GATEWAY.as_u16();
    record.class = Class::Transport;
    record.sent(Instant::now());
    record.finish(None, Some(note));
    let mut writer = Writer::new(app.db.clone(), record);
    writer.write(None, None);
    error_json(StatusCode::BAD_GATEWAY, message)
}

fn end_with_failure(app: &Arc<App>, mut record: Record, failure: Failure) -> Response {
    record.provider = failure.provider.clone();
    record.model = failure.model.clone();
    record.stream = failure.stream;
    respond(app, record, failure.status, Class::Quota, failure.headers, failure.body, Some(failure.note))
}

const AUTHENTICATION_WORDS: &[&str] = &["unauthorized", "invalid api key", "authentication", "permission denied", "forbidden"];
const BAD_REQUEST_WORDS: &[&str] = &["bad request", "context length", "max_tokens", "invalid_request"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Refusal {
    Authentication,
    BadRequest,
    CannotServe,
}

impl Refusal {
    fn class(self) -> Class {
        match self {
            Refusal::Authentication => Class::Authentication,
            Refusal::BadRequest => Class::BadRequest,
            Refusal::CannotServe => Class::Quota,
        }
    }

    fn of_frame(frame: &Value) -> Refusal {
        let text = frame.to_string().to_ascii_lowercase();
        if AUTHENTICATION_WORDS.iter().any(|word| text.contains(word)) {
            return Refusal::Authentication;
        }
        let invalid_request_type = frame.pointer("/error/type").and_then(Value::as_str) == Some("invalid_request_error");
        if invalid_request_type || BAD_REQUEST_WORDS.iter().any(|word| text.contains(word)) {
            return Refusal::BadRequest;
        }
        Refusal::CannotServe
    }
}

enum Head {
    Serving { held: Vec<u8>, rest: ByteStream },
    Refused { held: Vec<u8>, message: String, class: Class },
    CannotServe { body: Bytes, note: String },
    Empty { held: Vec<u8> },
    Failed { note: String },
}

fn next_event(bytes: &[u8]) -> Option<(usize, Option<String>)> {
    let mut data: Vec<&[u8]> = Vec::new();
    let mut start = 0;
    while let Some(offset) = bytes[start..].iter().position(|b| *b == b'\n') {
        let end = start + offset;
        let line = &bytes[start..end];
        let line = line.strip_suffix(&b"\r"[..]).unwrap_or(line);
        if line.is_empty() {
            let payload = (!data.is_empty()).then(|| data.iter().map(|part| String::from_utf8_lossy(part).into_owned()).collect::<Vec<_>>().join("\n"));
            return Some((end + 1, payload));
        }
        if let Some(value) = line.strip_prefix(&b"data:"[..]) {
            data.push(value.strip_prefix(&b" "[..]).unwrap_or(value));
        }
        start = end + 1;
    }
    None
}

async fn read_head(resp: reqwest::Response, route: &str, idle: Duration) -> Head {
    let seconds = idle.as_secs();
    let mut rest: ByteStream = Box::pin(resp.bytes_stream());
    let mut held: Vec<u8> = Vec::new();
    let mut examined = 0usize;
    loop {
        let chunk = tokio::time::timeout(idle, rest.next()).await;
        match chunk {
            Ok(Some(Ok(chunk))) => {
                held.extend_from_slice(&chunk);
                while let Some((len, payload)) = next_event(&held[examined..]) {
                    examined += len;
                    let Some(payload) = payload else { continue };
                    let Ok(frame) = serde_json::from_str::<Value>(&payload) else {
                        return Head::Serving { held, rest };
                    };
                    if !frame.get("error").is_some_and(Value::is_object) {
                        return Head::Serving { held, rest };
                    }
                    let message = error_message(payload.as_bytes());
                    return match Refusal::of_frame(&frame) {
                        Refusal::CannotServe => Head::CannotServe { body: Bytes::from(payload), note: format!("upstream error: {message}") },
                        refusal @ (Refusal::Authentication | Refusal::BadRequest) => Head::Refused { held, message, class: refusal.class() },
                    };
                }
            }
            Ok(Some(Err(e))) => return Head::Failed { note: format!("upstream stream error: {}", e.without_url()) },
            Ok(None) => return Head::Empty { held },
            Err(_) => {
                let message = format!("model route {route} cannot serve (provider quota): no frame arrived before the idle deadline of {seconds} s");
                let note = format!("provider_quota: upstream idle timeout after {seconds} s from {route}: no frame arrived");
                return Head::CannotServe { body: error_bytes(&message), note };
            }
        }
    }
}

pub fn models_json(cfg: &crate::config::Config, marks: &BTreeMap<String, crate::marks::Mark>) -> Value {
    let facts = |p: &crate::config::Provider, m: &str| {
        serde_json::json!({
            "object": "model",
            "owned_by": p.name,
            "vision": p.sees_images(m),
            "max_output_tokens": p.max_output_tokens,
            "thinking_format": p.thinking_format,
            "reasoning_efforts": if p.reasoning_efforts.is_empty() { Value::Null } else { serde_json::json!(p.reasoning_efforts) },
        })
    };
    let mut data: Vec<Value> = Vec::new();
    for p in &cfg.providers {
        for m in &p.models {
            let route = format!("{}/{}", p.name, m);
            let mut entry = facts(p, m);
            entry["id"] = serde_json::json!(route);
            if let Some(mark) = marks.get(&route) {
                entry["exhausted_until"] = serde_json::json!(mark.until);
            }
            data.push(entry);
        }
    }
    let mut bare: Vec<&str> = Vec::new();
    for p in &cfg.providers {
        for m in &p.models {
            if bare.contains(&m.as_str()) {
                continue;
            }
            bare.push(m.as_str());
            let sources = cfg.sources(m);
            let first = &sources[0];
            let mut entry = facts(first.provider, m);
            entry["id"] = serde_json::json!(m);
            entry["resolves_to"] = serde_json::json!(sources.iter().map(|source| source.name()).collect::<Vec<_>>());
            if let Some(until) = exhausted_only_when_every_source_is_marked(marks, &sources) {
                entry["exhausted_until"] = serde_json::json!(until);
            }
            data.push(entry);
        }
    }
    serde_json::json!({"object": "list", "data": data})
}

fn exhausted_only_when_every_source_is_marked(marks: &BTreeMap<String, crate::marks::Mark>, sources: &[Route<'_>]) -> Option<i64> {
    sources.iter().map(|source| marks.get(&source.name()).map(|mark| mark.until)).collect::<Option<Vec<i64>>>()?.into_iter().min()
}

/// A request body with the provider's output-token limit applied: `None` sends the caller's
/// bytes as they are — no limit is declared, the request carries no `max_tokens`, or its
/// value is already within the limit. `Some((body, requested, sent))` is the request to
/// send instead, with the value the caller asked for and the one that goes upstream (for
/// the debug log). Only a positive integer `max_tokens` is clamped: a value of another shape
/// is the provider's business, as it was before the limit existed.
pub fn clamp_max_tokens(body: &Value, limit: Option<u64>) -> Option<(Value, u64, u64)> {
    let limit = limit?;
    let requested = body.get("max_tokens").and_then(Value::as_u64)?;
    if requested <= limit {
        return None;
    }
    let mut edited = body.clone();
    edited.as_object_mut()?.insert("max_tokens".into(), Value::from(limit));
    Some((edited, requested, limit))
}

async fn passthrough_get(app: &Arc<App>, snap: &crate::config::Snapshot, token: &TokenRow, headers: &HeaderMap, path: &str, body: &Bytes) -> Response {
    let started = Instant::now();
    let url_base = snap.cfg.providers[0].base_url.as_str();
    let url = format!("{url_base}{}", path.strip_prefix("/v1").unwrap_or(path));
    let key = snap.keys.get(&snap.cfg.providers[0].name).cloned().unwrap_or_default();
    let mut r = app.http.get(&url).header(header::AUTHORIZATION, format!("Bearer {key}"));
    for h in UPSTREAM_REQUEST_HEADERS {
        if let Some(v) = headers.get(*h) {
            r = r.header(HeaderName::from_static(h), v.clone());
        }
    }
    let _ = body;
    let upstream = match r.send().await {
        Ok(u) => u,
        Err(e) => {
            tracing::error!("upstream GET {path} failed: {}", e.without_url());
            return error_json(StatusCode::BAD_GATEWAY, "upstream connection failed");
        }
    };
    let status = StatusCode::from_u16(upstream.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let mut rh = HeaderMap::new();
    for h in UPSTREAM_RESPONSE_HEADERS {
        if let Some(v) = upstream.headers().get(*h) {
            rh.insert(HeaderName::from_static(h), v.clone());
        }
    }
    if let Some(ct) = upstream.headers().get(header::CONTENT_TYPE) {
        rh.insert(header::CONTENT_TYPE, ct.clone());
    }
    let bytes = upstream.bytes().await.unwrap_or_default();
    tracing::info!(
        "req token={} task={} model=- stream=false status={} path={} latency_ms={}",
        &token.id[..8],
        token.task_id,
        status.as_u16(),
        path,
        started.elapsed().as_millis()
    );
    let mut response = Response::builder().status(status).body(Body::from(bytes)).unwrap();
    copy_headers(rh, response.headers_mut());
    response
}

/// Wraps the upstream byte stream; every chunk is handed on at once and copied into
/// a buffer that is scanned for usage when the stream ends.
struct TapStream {
    inner: ByteStream,
    held: Option<Bytes>,
    frames: Frames,
    writer: Writer,
    deadline: Pin<Box<tokio::time::Sleep>>,
    idle: Duration,
    route: String,
    sse: bool,
    filter_events: bool,
    filter: SseFilter,
    ended: bool,
    pending_err: Option<std::io::Error>,
    finished: bool,
    clock: crate::clock::Clock,
}

impl TapStream {
    fn new(inner: ByteStream, held: Vec<u8>, writer: Writer, route: String, idle: Duration, sse: bool, clock: crate::clock::Clock) -> TapStream {
        let filter_events = sse && writer.rec.as_ref().is_some_and(|r| r.path.ends_with("/chat/completions"));
        TapStream {
            inner,
            held: Some(Bytes::from(held)),
            frames: Frames::default(),
            writer,
            deadline: Box::pin(tokio::time::sleep(idle)),
            idle,
            route,
            sse,
            filter_events,
            filter: SseFilter::default(),
            ended: false,
            pending_err: None,
            finished: false,
            clock,
        }
    }

    fn sent(&mut self, at: Instant) {
        if let Some(r) = self.writer.rec.as_mut() {
            r.sent(at);
        }
    }

    fn note(&self, extra: Option<String>) -> Option<String> {
        let mut parts: Vec<String> = Vec::new();
        if let Some(existing) = self.writer.rec.as_ref().and_then(|r| r.note.clone()) {
            parts.push(existing);
        }
        if self.filter.dropped > 0 {
            parts.push(format!("dropped {} non-JSON SSE data events from upstream", self.filter.dropped));
        }
        if let Some(extra) = extra {
            parts.push(extra);
        }
        (!parts.is_empty()).then(|| parts.join("; "))
    }
}

#[derive(Default)]
struct SseFilter {
    pending: Vec<u8>,
    ready: std::collections::VecDeque<Bytes>,
    dropped: usize,
}

impl SseFilter {
    fn push(&mut self, chunk: &[u8], route: &str) {
        self.pending.extend_from_slice(chunk);
        while let Some((len, payload)) = next_event(&self.pending) {
            let event: Vec<u8> = self.pending.drain(..len).collect();
            let error = payload.as_ref().and_then(|payload| {
                let text = payload.trim();
                if text == "[DONE]" {
                    return None;
                }
                match serde_json::from_str::<Value>(text) {
                    Ok(value) if value.is_object() => None,
                    Ok(_) => Some("JSON value is not an object".to_owned()),
                    Err(e) => Some(e.to_string()),
                }
            });
            match error {
                None => self.ready.push_back(Bytes::from(event)),
                Some(error) => {
                    self.dropped += 1;
                    if self.dropped <= 2 {
                        let payload = payload.unwrap_or_default();
                        let snippet: String = payload.trim().chars().take(120).collect();
                        tracing::warn!(route = %route, count = self.dropped, error = %error, snippet = %snippet, "dropping non-JSON SSE data event from upstream");
                    }
                }
            }
        }
    }
}

impl Drop for TapStream {
    fn drop(&mut self) {
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let Some(rec) = self.writer.rec.take() else {
            return;
        };
        let served_for = rec.started.elapsed();
        let drain = Drain {
            inner: std::mem::replace(&mut self.inner, Box::pin(futures::stream::empty())),
            frames: std::mem::take(&mut self.frames),
            writer: Writer::new(self.writer.db.clone(), rec),
            closed_at: self.clock.now(),
            served_for,
            clock: self.clock.clone(),
        };
        runtime.spawn(drain.run());
    }
}

#[derive(Default)]
struct Frames {
    buffer: Vec<u8>,
    examined: usize,
    finished: bool,
    done: bool,
}

impl Frames {
    fn take(&mut self, chunk: &[u8]) -> bool {
        self.buffer.extend_from_slice(chunk);
        let mut done = false;
        while let Some((len, payload)) = next_event(&self.buffer[self.examined..]) {
            self.examined += len;
            let Some(payload) = payload else { continue };
            if payload.trim() == "[DONE]" {
                self.done = true;
                done = true;
            } else if !self.finished && is_finish_frame(&payload) {
                self.finished = true;
            }
        }
        done
    }
}

fn is_finish_frame(payload: &str) -> bool {
    let Ok(frame) = serde_json::from_str::<Value>(payload) else {
        return false;
    };
    frame.pointer("/choices/0/finish_reason").is_some_and(|reason| !reason.is_null())
        || matches!(frame.get("type").and_then(Value::as_str), Some("message_stop" | "response.completed"))
}

fn caller_closed_upstream_released_note() -> String {
    format!("caller closed after the answer; the stream had not ended {CALLER_CLOSE_GRACE_S} s after the close, the upstream was released")
}

struct Drain {
    inner: ByteStream,
    frames: Frames,
    writer: Writer,
    closed_at: i64,
    served_for: Duration,
    clock: crate::clock::Clock,
}

enum End {
    Stream,
    Grace,
    Failed(reqwest::Error),
}

impl Drain {
    async fn run(mut self) {
        match self.read().await {
            End::Failed(e) => {
                if let Some(r) = self.writer.rec.as_mut() {
                    r.class = Class::Transport;
                }
                let buffer = self.frames.buffer.clone();
                self.writer.write(Some(&buffer), Some(format!("upstream stream error: {}", e.without_url())));
            }
            End::Stream | End::Grace if !self.frames.finished => self.writer.client_closed(Some(self.served_for)),
            ended => {
                let buffer = self.frames.buffer.clone();
                let note = if matches!(ended, End::Grace) { caller_closed_upstream_released_note() } else { CALLER_CLOSED_AFTER_ANSWER.to_owned() };
                self.writer.write(Some(&buffer), Some(note));
            }
        }
    }

    async fn read(&mut self) -> End {
        if self.frames.done {
            return End::Stream;
        }
        let mut tick = tokio::time::interval(CALLER_CLOSE_TICK);
        loop {
            let ended = tokio::select! {
                biased;
                chunk = self.inner.next() => match chunk {
                    Some(Ok(chunk)) => self.frames.take(&chunk).then_some(End::Stream),
                    Some(Err(e)) => Some(End::Failed(e)),
                    None => Some(End::Stream),
                },
                _ = tick.tick() => (self.clock.now() >= self.closed_at + CALLER_CLOSE_GRACE_S).then_some(End::Grace),
            };
            if let Some(ended) = ended {
                return ended;
            }
        }
    }
}

fn idle_quota_word(text: &str) -> Option<&'static str> {
    let lower = text.to_ascii_lowercase();
    ["usage limit", "rate limit", "quota", "too many requests"]
        .into_iter()
        .find(|word| lower.contains(word))
}

fn error_payload_of(value: &Value) -> Option<String> {
    value.get("error").map(|err| match err {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    })
}

fn provider_error_payload(buffer: &[u8], sse: bool) -> Option<String> {
    let text = String::from_utf8_lossy(buffer);
    if sse {
        let mut named: Vec<String> = Vec::new();
        for line in text.lines() {
            let Some(rest) = line.trim_start().strip_prefix("data:") else { continue };
            let rest = rest.trim();
            if rest.is_empty() || rest == "[DONE]" {
                continue;
            }
            let Ok(value) = serde_json::from_str::<Value>(rest) else { continue };
            if let Some(err) = error_payload_of(&value) {
                named.push(err);
            }
        }
        return (!named.is_empty()).then(|| named.join("; "));
    }
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    match serde_json::from_str::<Value>(trimmed) {
        Ok(value) => error_payload_of(&value),
        Err(_) if trimmed.starts_with(['{', '[']) => None,
        Err(_) => Some(trimmed.to_owned()),
    }
}

fn idle_message(route: &str, seconds: u64, error: Option<&str>) -> String {
    if let Some(error) = error {
        if let Some(word) = idle_quota_word(error) {
            return format!("provider_quota: upstream idle timeout after {seconds} s from {route}: 429 {word}");
        }
    }
    format!("transport timeout: upstream idle timeout after {seconds} s from {route}: no bytes arrived")
}

impl Stream for TapStream {
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = &mut *self;
        if let Some(err) = this.pending_err.take() {
            this.finished = true;
            return Poll::Ready(Some(Err(err)));
        }
        if this.finished {
            return Poll::Ready(None);
        }
        if let Some(held) = this.held.take() {
            if !held.is_empty() {
                this.sent(Instant::now());
                this.frames.take(&held);
                if this.filter_events {
                    this.filter.push(&held, &this.route);
                } else {
                    return Poll::Ready(Some(Ok(held)));
                }
            }
        }
        loop {
            if let Some(bytes) = this.filter.ready.pop_front() {
                return Poll::Ready(Some(Ok(bytes)));
            }
            let next = if this.ended { Poll::Ready(None) } else { this.inner.as_mut().poll_next(cx) };
            match next {
                Poll::Ready(Some(Ok(chunk))) => {
                    this.deadline.as_mut().reset(tokio::time::Instant::now() + this.idle);
                    this.sent(Instant::now());
                    this.frames.take(&chunk);
                    if this.filter_events {
                        this.filter.push(&chunk, &this.route);
                        continue;
                    }
                    return Poll::Ready(Some(Ok(chunk)));
                }
                Poll::Ready(Some(Err(e))) => {
                    this.finished = true;
                    if let Some(r) = this.writer.rec.as_mut() {
                        r.class = Class::Transport;
                    }
                    let note = this.note(Some(format!("upstream stream error: {}", e.without_url())));
                    this.writer.write(Some(&this.frames.buffer.clone()), note);
                    return Poll::Ready(Some(Err(std::io::Error::other("upstream stream error"))));
                }
                Poll::Ready(None) => {
                    this.finished = true;
                    this.filter.pending.clear();
                    let premature = this.filter_events && !this.frames.done && !this.frames.finished;
                    if premature {
                        if let Some(r) = this.writer.rec.as_mut() {
                            r.class = Class::Transport;
                        }
                        let note = this.note(Some("upstream stream ended cleanly before [DONE]/finish_reason".to_owned()));
                        this.writer.write(Some(&this.frames.buffer.clone()), note);
                        return Poll::Ready(Some(Err(std::io::Error::other("upstream stream ended prematurely"))));
                    }
                    let note = this.note(None);
                    this.writer.write(Some(&this.frames.buffer.clone()), note);
                    return Poll::Ready(None);
                }
                Poll::Pending => match this.deadline.as_mut().poll(cx) {
                    Poll::Ready(()) => {
                        this.finished = true;
                        let error = provider_error_payload(&this.frames.buffer, this.sse);
                        let message = idle_message(&this.route, this.idle.as_secs(), error.as_deref());
                        if let Some(r) = this.writer.rec.as_mut() {
                            r.status = StatusCode::GATEWAY_TIMEOUT.as_u16();
                            r.class = Class::TimedOut;
                        }
                        this.sent(Instant::now());
                        let note = this.note(Some(message.clone()));
                        this.writer.write(Some(&this.frames.buffer.clone()), note);
                        let kind = if message.starts_with("provider_quota") { "provider_quota" } else { "transport_timeout" };
                        let bytes = if this.sse {
                            let frame = serde_json::json!({"error": {"message": message, "type": kind}});
                            Bytes::from(format!("data: {frame}\n\n"))
                        } else {
                            Bytes::from(format!("{message}\n"))
                        };
                        this.pending_err = Some(std::io::Error::other("upstream idle timeout"));
                        return Poll::Ready(Some(Ok(bytes)));
                    }
                    Poll::Pending => return Poll::Pending,
                },
            }
        }
    }
}

fn copy_headers(from: HeaderMap, to: &mut HeaderMap) {
    for (k, v) in from.iter() {
        to.insert(k.clone(), v.clone());
    }
}

fn now_stamp() -> String {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_millis().to_string()
}

fn error_message(bytes: &[u8]) -> String {
    serde_json::from_slice::<Value>(bytes)
        .ok()
        .and_then(|v| v.pointer("/error/message").and_then(|m| m.as_str()).map(|s| s.to_string()))
        .unwrap_or_else(|| String::from_utf8_lossy(&bytes[..bytes.len().min(200)]).to_string())
}

/// Usage from a response: plain JSON body, or an SSE buffer (last frame carrying usage).
pub fn usage_from_bytes(bytes: &[u8], sse: bool) -> Option<Usage> {
    if !sse {
        return serde_json::from_slice::<Value>(bytes).ok().as_ref().and_then(usage_from_json);
    }
    let text = String::from_utf8_lossy(bytes);
    let mut found = None;
    for line in text.lines() {
        let Some(data) = line.trim().strip_prefix("data:") else { continue };
        let data = data.trim();
        if data == "[DONE]" || data.is_empty() {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<Value>(data) {
            if let Some(u) = usage_from_json(&v) {
                found = Some(u);
            }
        }
    }
    found
}

/// Chat Completions (`usage.prompt_tokens`), DeepSeek (`prompt_cache_hit_tokens`) and
/// Responses (`usage.input_tokens`, or `response.usage` inside `response.completed`).
pub fn usage_from_json(v: &Value) -> Option<Usage> {
    let u = v
        .get("usage")
        .filter(|u| u.is_object())
        .or_else(|| v.pointer("/response/usage").filter(|u| u.is_object()))?;
    let num = |k: &str| u.get(k).and_then(|x| x.as_i64());
    let prompt = num("prompt_tokens").or_else(|| num("input_tokens"))?;
    let completion = num("completion_tokens").or_else(|| num("output_tokens"));
    let cache_read = num("prompt_cache_hit_tokens")
        .or_else(|| u.pointer("/prompt_tokens_details/cached_tokens").and_then(|x| x.as_i64()))
        .or_else(|| u.pointer("/input_tokens_details/cached_tokens").and_then(|x| x.as_i64()));
    let cache_write = num("cache_creation_input_tokens");
    Some(Usage { prompt: Some(prompt), completion, cache_read, cache_write, total: num("total_tokens") })
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::StreamExt;

    #[test]
    fn chat_usage_with_deepseek_cache_fields() {
        let v = serde_json::json!({"usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13,
            "prompt_cache_hit_tokens": 7, "prompt_cache_miss_tokens": 3}});
        let u = usage_from_json(&v).unwrap();
        assert_eq!((u.prompt, u.completion, u.cache_read, u.total), (Some(10), Some(3), Some(7), Some(13)));
    }

    #[test]
    fn openai_cached_tokens_in_details() {
        let v = serde_json::json!({"usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12,
            "prompt_tokens_details": {"cached_tokens": 4}}});
        assert_eq!(usage_from_json(&v).unwrap().cache_read, Some(4));
    }

    #[test]
    fn responses_completed_frame() {
        let v = serde_json::json!({"type": "response.completed", "response": {"usage":
            {"input_tokens": 9, "output_tokens": 5, "total_tokens": 14, "input_tokens_details": {"cached_tokens": 1}}}});
        let u = usage_from_json(&v).unwrap();
        assert_eq!((u.prompt, u.completion, u.cache_read), (Some(9), Some(5), Some(1)));
    }

    #[test]
    fn sse_takes_the_last_frame_with_usage_and_ignores_null() {
        let sse = "data: {\"usage\":null,\"choices\":[]}\n\ndata: {\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1},\"choices\":[]}\n\ndata: [DONE]\n\n";
        let u = usage_from_bytes(sse.as_bytes(), true).unwrap();
        assert_eq!((u.prompt, u.completion), (Some(1), Some(1)));
        assert!(usage_from_bytes(b"data: {\"usage\":null}\n\ndata: [DONE]\n\n", true).is_none());
    }

    fn no_marks() -> BTreeMap<String, crate::marks::Mark> {
        Default::default()
    }

    #[test]
    fn the_model_list_names_every_route_and_keeps_the_bare_names_it_listed_before() {
        let cfg: crate::config::Config = toml::from_str(
            r#"
listen_proxy = "127.0.0.1:8793"
listen_admin = "127.0.0.1:8794"
[[provider]]
name = "deepseek"
base_url = "https://api.deepseek.com/v1"
models = ["deepseek-flash", "deepseek-v4-flash", "deepseek-v4-pro", "deepseek-reasoner"]
vision_models = ["deepseek-v4-flash"]
[[provider]]
name = "zai-coding-cn"
base_url = "https://open.bigmodel.cn/api/coding/paas/v4"
models = ["glm-5.4", "glm-5.3-flash"]
max_output_tokens = 131072
"#,
        )
        .unwrap();
        let list = models_json(&cfg, &no_marks());
        let entries = list["data"].as_array().unwrap();
        let ids: Vec<&str> = entries.iter().map(|m| m["id"].as_str().unwrap()).collect();
        assert_eq!(
            ids,
            [
                "deepseek/deepseek-flash",
                "deepseek/deepseek-v4-flash",
                "deepseek/deepseek-v4-pro",
                "deepseek/deepseek-reasoner",
                "zai-coding-cn/glm-5.4",
                "zai-coding-cn/glm-5.3-flash",
                "deepseek-flash",
                "deepseek-v4-flash",
                "deepseek-v4-pro",
                "deepseek-reasoner",
                "glm-5.4",
                "glm-5.3-flash",
            ]
        );
        let entry = |id: &str| entries.iter().find(|m| m["id"] == id).cloned().unwrap();
        assert_eq!(entry("deepseek/deepseek-v4-flash")["owned_by"], "deepseek");
        assert_eq!(entry("deepseek/deepseek-v4-flash")["vision"], true);
        assert_eq!(entry("deepseek/deepseek-v4-pro")["vision"], false);
        assert_eq!(entry("zai-coding-cn/glm-5.4")["max_output_tokens"], 131072);
        assert_eq!(entry("deepseek-flash")["resolves_to"], serde_json::json!(["deepseek/deepseek-flash"]), "a bare name lists the route of every source that declares it");
        assert_eq!(entry("glm-5.4")["resolves_to"], serde_json::json!(["zai-coding-cn/glm-5.4"]));
        assert_eq!(entry("glm-5.4")["max_output_tokens"], 131072);
        assert_eq!(entry("glm-5.4")["vision"], false);
        assert!(entry("deepseek-flash").get("exhausted_until").is_none(), "no mark: no field");
    }

    #[test]
    fn two_accounts_of_one_model_are_listed_as_two_routes_with_their_own_facts() {
        let cfg: crate::config::Config = toml::from_str(
            r#"
listen_proxy = "127.0.0.1:8793"
listen_admin = "127.0.0.1:8794"
[[provider]]
name = "zai-a"
base_url = "https://a.example/v4"
models = ["glm-5.4"]
vision_models = ["glm-5.4"]
max_output_tokens = 131072
[provider.reasoning_efforts]
low = "high"
max = "max"
[[provider]]
name = "zai-b"
base_url = "https://b.example/v4"
models = ["glm-5.4"]
max_output_tokens = 65536
"#,
        )
        .unwrap();
        let list = models_json(&cfg, &no_marks());
        let entry = |id: &str| list["data"].as_array().unwrap().iter().find(|m| m["id"] == id).cloned().unwrap();
        assert_eq!(entry("zai-a/glm-5.4")["max_output_tokens"], 131072);
        assert_eq!(entry("zai-b/glm-5.4")["max_output_tokens"], 65536);
        assert_eq!(entry("zai-a/glm-5.4")["vision"], true);
        assert_eq!(entry("zai-b/glm-5.4")["vision"], false);
        assert_eq!(entry("zai-a/glm-5.4")["reasoning_efforts"], serde_json::json!({"low": "high", "max": "max"}));
        assert_eq!(entry("zai-b/glm-5.4")["reasoning_efforts"], Value::Null);
        assert_eq!(entry("glm-5.4")["resolves_to"], serde_json::json!(["zai-a/glm-5.4", "zai-b/glm-5.4"]), "the bare name says which routes it resolves to, in configuration order");
        assert_eq!(entry("glm-5.4")["max_output_tokens"], 131072, "and carries the first source's facts");
    }

    #[test]
    fn a_declared_max_output_tokens_is_reported_on_every_entry_of_its_provider_and_null_elsewhere() {
        let cfg: crate::config::Config = toml::from_str(
            r#"
listen_proxy = "127.0.0.1:8793"
listen_admin = "127.0.0.1:8794"
[[provider]]
name = "capped"
base_url = "https://example.invalid/v1"
models = ["one", "two"]
max_output_tokens = 131072
[[provider]]
name = "uncapped"
base_url = "https://example.invalid/v1"
models = ["three"]
"#,
        )
        .unwrap();
        let list = models_json(&cfg, &no_marks());
        let entry = |id: &str| list["data"].as_array().unwrap().iter().find(|m| m["id"] == id).cloned().unwrap();
        assert_eq!(entry("capped/one")["max_output_tokens"], 131072);
        assert_eq!(entry("capped/two")["max_output_tokens"], 131072);
        assert_eq!(entry("uncapped/three")["max_output_tokens"], Value::Null, "no limit declared: reported as null");
        assert_eq!(entry("one")["max_output_tokens"], 131072, "the bare name carries the facts of the provider it resolves to");
        assert_eq!(entry("three")["max_output_tokens"], Value::Null);
    }

    #[test]
    fn a_max_tokens_over_the_providers_limit_is_clamped_and_the_rest_of_the_request_kept() {
        let body = serde_json::json!({"model": "glm-5.3-flash", "max_tokens": 384000, "messages": [{"role": "user", "content": "a,} b"}]});
        let (edited, requested, sent) = clamp_max_tokens(&body, Some(131_072)).expect("384000 is over the limit");
        assert_eq!((requested, sent), (384_000, 131_072));
        assert_eq!(edited["max_tokens"], 131_072);
        assert_eq!(edited["model"], "glm-5.3-flash");
        assert_eq!(edited["messages"][0]["content"], "a,} b");
    }

    #[test]
    fn a_request_within_the_limit_or_under_no_limit_is_sent_as_written() {
        let at = serde_json::json!({"model": "glm-5.3-flash", "max_tokens": 131072});
        assert!(clamp_max_tokens(&at, Some(131_072)).is_none(), "exactly the limit is legal");
        let over = serde_json::json!({"model": "deepseek-flash", "max_tokens": 384000});
        assert!(clamp_max_tokens(&over, None).is_none(), "a provider that declares no limit is not clamped");
        let absent = serde_json::json!({"model": "glm-5.3-flash"});
        assert!(clamp_max_tokens(&absent, Some(131_072)).is_none(), "a request that asks for no max_tokens is left alone");
        let other_shape = serde_json::json!({"model": "glm-5.3-flash", "max_tokens": "384000"});
        assert!(clamp_max_tokens(&other_shape, Some(131_072)).is_none(), "only an integer max_tokens is clamped");
    }

    /// The proxy applies the clamp: what goes upstream is the provider's limit, and a request
    /// already within it is untouched. The control plane asks for 384000 on every model, so
    /// this is the Z.ai error 1210 case ("range [1,131072]").
    #[tokio::test]
    async fn the_proxy_sends_the_clamped_max_tokens_upstream() {
        use std::sync::{Arc as StdArc, Mutex as StdMutex};

        async fn upstream(State(seen): State<StdArc<StdMutex<Vec<Value>>>>, body: Bytes) -> Json<Value> {
            seen.lock().unwrap().push(serde_json::from_slice(&body).unwrap());
            Json(serde_json::json!({"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}))
        }

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let seen: StdArc<StdMutex<Vec<Value>>> = StdArc::default();
        let captured = seen.clone();
        tokio::spawn(async move {
            let app = axum::Router::new().route("/chat/completions", axum::routing::post(upstream)).with_state(captured);
            axum::serve(listener, app).await.unwrap();
        });

        let dir = std::env::temp_dir().join(format!("sandbar-gateway-clamp-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("gateway.toml");
        std::fs::write(
            &cfg_path,
            format!("listen_proxy = \"127.0.0.1:8793\"\nlisten_admin = \"127.0.0.1:8794\"\n\n[[provider]]\nname = \"zai-coding-cn\"\nbase_url = \"http://{addr}\"\napi_key = \"test-key\"\nmodels = [\"glm-5.3-flash\"]\nmax_output_tokens = 131072\nstream_usage = \"none\"\n"),
        )
        .unwrap();
        let app = Arc::new(crate::App {
            cfg: Arc::new(crate::config::SharedConfig::open(cfg_path).unwrap()),
            db: crate::db::Db::open_in_dir(&dir).unwrap(),
            http: reqwest::Client::new(),
            bodies_dir: None,
            marks: crate::marks::Marks::default(),
            clock: crate::clock::Clock::default(),
            tokens: crate::copilot::auth::TokenManager::default(),
            state_dir: dir.clone(),
        });
        let (_row, plain) = crate::db::issue_token(&app.db, "261203-fnff", "sandbar", 60).unwrap();
        let send = |body: &'static str| {
            let app = app.clone();
            let plain = plain.clone();
            async move {
                let req = axum::http::Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header(header::AUTHORIZATION, format!("Bearer {plain}"))
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body))
                    .unwrap();
                let resp = proxy(State(app), req).await;
                assert!(resp.status().is_success(), "the proxied request succeeds: {}", resp.status());
            }
        };
        send(r#"{"model":"glm-5.3-flash","max_tokens":384000,"messages":[{"role":"user","content":"hi"}]}"#).await;
        send(r#"{"model":"glm-5.3-flash","max_tokens":1024,"messages":[{"role":"user","content":"hi"}]}"#).await;

        let seen = seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0]["max_tokens"], 131_072, "over the limit: the provider's limit goes upstream, the rest of the request stays");
        assert_eq!(seen[0]["messages"][0]["content"], "hi");
        assert_eq!(seen[0]["model"], "glm-5.3-flash");
        assert_eq!(seen[1]["max_tokens"], 1024, "within the limit: the caller's value goes upstream as written");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn the_example_config_lists_its_models_in_order_with_the_zai_limit() {
        let cfg: crate::config::Config = toml::from_str(include_str!("../gateway.example.toml")).unwrap();
        let list = models_json(&cfg, &no_marks());
        let entries = list["data"].as_array().unwrap();
        let ids: Vec<&str> = entries.iter().map(|m| m["id"].as_str().unwrap()).collect();
        assert_eq!(
            ids,
            [
                "deepseek/deepseek-flash",
                "deepseek/deepseek-v4-flash",
                "deepseek/deepseek-v4-pro",
                "deepseek/deepseek-reasoner",
                "zai-coding-cn/glm-5.4",
                "zai-coding-cn/glm-5.3-flash",
                "zai-coding-cn-b/glm-5.4",
                "zai-coding-cn-b/glm-5.3-flash",
                "deepseek-flash",
                "deepseek-v4-flash",
                "deepseek-v4-pro",
                "deepseek-reasoner",
                "glm-5.4",
                "glm-5.3-flash",
            ]
        );
        let limits: Vec<Option<u64>> = entries.iter().map(|m| m["max_output_tokens"].as_u64()).collect();
        assert_eq!(limits, [None, None, None, None, Some(131_072), Some(131_072), Some(131_072), Some(131_072), None, None, None, None, Some(131_072), Some(131_072)], "the example declares no deepseek limit and Z.ai's 131072 (both accounts)");
        let entry = |id: &str| entries.iter().find(|m| m["id"] == id).cloned().unwrap();
        assert_eq!(entry("deepseek/deepseek-v4-flash")["thinking_format"], "deepseek");
        assert_eq!(entry("zai-coding-cn/glm-5.4")["thinking_format"], "zai");
        assert_eq!(entry("zai-coding-cn-b/glm-5.4")["thinking_format"], "zai");
        assert_eq!(entry("zai-coding-cn/glm-5.4")["reasoning_efforts"], serde_json::json!({"low": "high", "medium": "high", "high": "high", "max": "max"}));
        assert_eq!(entry("zai-coding-cn-b/glm-5.4")["reasoning_efforts"], serde_json::json!({"low": "high", "medium": "high", "high": "high", "max": "max"}));
        assert_eq!(entry("deepseek/deepseek-v4-flash")["reasoning_efforts"], Value::Null, "DeepSeek keeps the caller's own mapping");
        assert_eq!(entry("glm-5.4")["resolves_to"], serde_json::json!(["zai-coding-cn/glm-5.4", "zai-coding-cn-b/glm-5.4"]), "the bare name reaches both accounts, the first one first");
        assert_eq!(entry("glm-5.3-flash")["resolves_to"], serde_json::json!(["zai-coding-cn/glm-5.3-flash", "zai-coding-cn-b/glm-5.3-flash"]));
    }

    #[test]
    fn stream_options_is_spliced_without_touching_the_rest() {
        // the splice is done inline in proxy(); mirror it here to pin the shape
        let body = br#"{"model":"m","stream":true,"messages":[{"role":"user","content":"a,} b"}]}"#;
        let mut edited = Vec::new();
        edited.extend_from_slice(b"{\"stream_options\":{\"include_usage\":true}");
        edited.extend_from_slice(b",");
        edited.extend_from_slice(&body[1..]);
        let v: Value = serde_json::from_slice(&edited).unwrap();
        assert_eq!(v["stream_options"]["include_usage"], true);
        assert_eq!(v["messages"][0]["content"], "a,} b");
        assert!(edited.ends_with(&body[body.len() - 20..]));
    }

    type Seen = std::sync::Arc<std::sync::Mutex<Vec<(String, Value)>>>;

    const ANSWERED: &str = r#"{"choices":[{"message":{"role":"assistant","content":"hi"}}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}"#;

    async fn answer(State((status, reply, seen)): State<(u16, &'static str, Seen)>, headers: HeaderMap, body: Bytes) -> Response {
        let key = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()).unwrap_or_default().to_owned();
        seen.lock().unwrap().push((key, serde_json::from_slice(&body).unwrap_or(Value::Null)));
        Response::builder()
            .status(StatusCode::from_u16(status).unwrap())
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(reply))
            .unwrap()
    }

    async fn provider(status: u16, reply: &'static str, seen: Seen) -> u16 {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let app = axum::Router::new().route("/chat/completions", axum::routing::post(answer)).with_state((status, reply, seen));
            axum::serve(listener, app).await.unwrap();
        });
        port
    }

    fn two_accounts(a: u16, b: u16) -> String {
        format!(
            "listen_proxy = \"127.0.0.1:8793\"\nlisten_admin = \"127.0.0.1:8794\"\n\n[[provider]]\nname = \"zai-a\"\nbase_url = \"http://127.0.0.1:{a}\"\napi_key = \"key-a\"\nmodels = [\"glm-5.4\", \"glm-5.3-flash\"]\nvision_models = [\"glm-5.4\"]\nmax_output_tokens = 131072\n\n[[provider]]\nname = \"zai-b\"\nbase_url = \"http://127.0.0.1:{b}\"\napi_key = \"key-b\"\nmodels = [\"glm-5.4\"]\nmax_output_tokens = 65536\nstream_usage = \"none\"\n"
        )
    }

    const TASK: &str = "261207-EQ7b";

    fn gateway(tag: &str, text: &str) -> (std::path::PathBuf, Arc<crate::App>, String) {
        let dir = std::env::temp_dir().join(format!("sandbar-gateway-routes-{tag}-{}", uuid::Uuid::new_v4()));
        let app = gateway_in(&dir, text);
        let (_row, plain) = crate::db::issue_token(&app.db, TASK, "sandbar", 3600).unwrap();
        (dir, app, plain)
    }

    fn gateway_in(dir: &std::path::Path, text: &str) -> Arc<crate::App> {
        std::fs::create_dir_all(dir).unwrap();
        let cfg_path = dir.join("gateway.toml");
        std::fs::write(&cfg_path, text).unwrap();
        Arc::new(crate::App {
            cfg: Arc::new(crate::config::SharedConfig::open(cfg_path).unwrap()),
            db: crate::db::Db::open_in_dir(dir).unwrap(),
            http: reqwest::Client::builder().no_proxy().build().unwrap(),
            bodies_dir: None,
            marks: crate::marks::Marks::default(),
            clock: crate::clock::Clock::default(),
            tokens: crate::copilot::auth::TokenManager::default(),
            state_dir: dir.to_path_buf(),
        })
    }

    async fn admin_api(app: &Arc<crate::App>, dir: &std::path::Path) -> String {
        let router = crate::admin::router(app.db.clone(), app.cfg.clone(), dir.to_path_buf(), 0, app.marks.clone(), app.clock.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, router.into_make_service_with_connect_info::<std::net::SocketAddr>()).await.unwrap();
        });
        format!("http://{addr}")
    }

    async fn admin_get(base: &str, path: &str) -> (StatusCode, Value) {
        let http = reqwest::Client::builder().no_proxy().build().unwrap();
        let resp = http.get(format!("{base}{path}")).send().await.unwrap();
        let status = resp.status();
        let bytes = resp.bytes().await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
    }

    async fn call(app: &Arc<crate::App>, plain: &str, method: &str, path: &str, body: Option<&str>) -> (StatusCode, Value) {
        let mut req = axum::http::Request::builder()
            .method(method)
            .uri(path)
            .header(header::AUTHORIZATION, format!("Bearer {plain}"));
        let body = match body {
            Some(b) => {
                req = req.header(header::CONTENT_TYPE, "application/json");
                Body::from(b.to_owned())
            }
            None => Body::empty(),
        };
        let resp = proxy(State(app.clone()), req.body(body).unwrap()).await;
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
    }

    #[tokio::test]
    async fn a_route_name_reaches_its_own_base_url_and_key_and_a_bare_name_the_first() {
        let a_seen: Seen = Default::default();
        let b_seen: Seen = Default::default();
        let a = provider(200, ANSWERED, a_seen.clone()).await;
        let b = provider(200, ANSWERED, b_seen.clone()).await;
        let (dir, app, plain) = gateway("two-accounts", &two_accounts(a, b));

        let (status, _) = call(&app, &plain, "POST", "/v1/chat/completions", Some(r#"{"model":"zai-a/glm-5.4","messages":[{"role":"user","content":"hi"}]}"#)).await;
        assert_eq!(status, StatusCode::OK);
        assert!(b_seen.lock().unwrap().is_empty(), "zai-a/glm-5.4 never reaches b");
        {
            let seen = a_seen.lock().unwrap();
            assert_eq!(seen.len(), 1);
            assert_eq!(seen[0].0, "Bearer key-a", "a's own key goes upstream");
            assert_eq!(seen[0].1["model"], "glm-5.4", "the provider gets the model, not the route");
        }

        let (status, _) = call(&app, &plain, "POST", "/v1/chat/completions", Some(r#"{"model":"glm-5.4","max_tokens":384000,"messages":[{"role":"user","content":"hi"}]}"#)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(b_seen.lock().unwrap().len(), 0, "the bare name does not reach b");
        {
            let seen = a_seen.lock().unwrap();
            assert_eq!(seen.len(), 2, "the bare name goes to the first provider that lists it: the source the task last used for that model is a, which is also the first");
            assert_eq!(seen[1].0, "Bearer key-a");
            assert_eq!(seen[1].1["max_tokens"], 131_072, "and is clamped with a's limit");
        }

        let (status, _) = call(&app, &plain, "POST", "/v1/chat/completions", Some(r#"{"model":"zai-b/glm-5.4","max_tokens":384000,"messages":[{"role":"user","content":"hi"}]}"#)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(a_seen.lock().unwrap().len(), 2, "zai-b/glm-5.4 never reaches a");
        {
            let seen = b_seen.lock().unwrap();
            assert_eq!(seen.len(), 1);
            assert_eq!(seen[0].0, "Bearer key-b", "b's own key goes upstream");
            assert_eq!(seen[0].1["max_tokens"], 65_536, "the clamp follows b's own limit");
        }

        let (status, _) = call(&app, &plain, "POST", "/v1/chat/completions", Some(r#"{"model":"glm-5.4","max_tokens":384000,"messages":[{"role":"user","content":"hi"}]}"#)).await;
        assert_eq!(status, StatusCode::OK);
        {
            let seen = b_seen.lock().unwrap();
            assert_eq!(seen.len(), 2, "once the task used b for that model, a bare name begins on b: a task keeps the source it last used");
            assert_eq!(seen[1].1["max_tokens"], 65_536);
        }
        assert_eq!(a_seen.lock().unwrap().len(), 2, "and a receives nothing");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn the_recorded_usage_names_the_route() {
        let a = provider(200, ANSWERED, Default::default()).await;
        let b = provider(200, ANSWERED, Default::default()).await;
        let (dir, app, plain) = gateway("usage-route", &two_accounts(a, b));
        call(&app, &plain, "POST", "/v1/chat/completions", Some(r#"{"model":"zai-a/glm-5.4","messages":[{"role":"user","content":"hi"}]}"#)).await;
        call(&app, &plain, "POST", "/v1/chat/completions", Some(r#"{"model":"zai-b/glm-5.4","messages":[{"role":"user","content":"hi"}]}"#)).await;
        let rows = usage_details(&app);
        assert_eq!(
            rows.iter().map(|row| (row.provider.as_str(), row.model.as_str(), row.requested_model.as_str())).collect::<Vec<_>>(),
            [("zai-a", "glm-5.4", "zai-a/glm-5.4"), ("zai-b", "glm-5.4", "zai-b/glm-5.4")],
            "each request is recorded with the source that answered beside the model's name, which together name the route it used, so the two accounts' spending is never merged"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn stream_usage_follows_the_routes_provider() {
        let a_seen: Seen = Default::default();
        let b_seen: Seen = Default::default();
        let a = provider(200, ANSWERED, a_seen.clone()).await;
        let b = provider(200, ANSWERED, b_seen.clone()).await;
        let (dir, app, plain) = gateway("stream-usage", &two_accounts(a, b));
        let (status, _) = call(&app, &plain, "POST", "/v1/chat/completions", Some(r#"{"model":"zai-a/glm-5.4","stream":true,"messages":[{"role":"user","content":"hi"}]}"#)).await;
        assert_eq!(status, StatusCode::OK);
        let (status, _) = call(&app, &plain, "POST", "/v1/chat/completions", Some(r#"{"model":"zai-b/glm-5.4","stream":true,"messages":[{"role":"user","content":"hi"}]}"#)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(a_seen.lock().unwrap()[0].1["stream_options"]["include_usage"], true, "a accepts the option, so it is spliced");
        assert!(b_seen.lock().unwrap()[0].1.get("stream_options").is_none(), "b rejects the option, so nothing is spliced for it");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn the_provider_is_sent_the_model_it_knows_not_the_route() {
        let a_seen: Seen = Default::default();
        let a = provider(200, ANSWERED, a_seen.clone()).await;
        let text = format!("listen_proxy = \"127.0.0.1:8793\"\nlisten_admin = \"127.0.0.1:8794\"\n\n[[provider]]\nname = \"zai-a\"\nbase_url = \"http://127.0.0.1:{a}\"\napi_key = \"key-a\"\nmodels = [\"glm-5.4\"]\n[provider.rename]\n\"glm-5.4\" = \"glm-5.4-2512\"\n");
        let (dir, app, plain) = gateway("rename", &text);
        let (status, _) = call(&app, &plain, "POST", "/v1/chat/completions", Some(r#"{"model":"zai-a/glm-5.4","messages":[{"role":"user","content":"hi"}]}"#)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(a_seen.lock().unwrap()[0].1["model"], "glm-5.4-2512", "the provider gets its own name for the model, never the route");
        let _ = std::fs::remove_dir_all(dir);
    }

    const QUOTA: &str = r#"{"error":{"code":"1308","message":"Usage limit reached for 5 hour. Your limit will reset at 2999-01-01 00:00:00"}}"#;
    const QUOTA_B: &str = r#"{"error":{"code":"1308","message":"Usage limit reached for the second account"}}"#;
    const QUOTA_RESET_PAST: &str = r#"{"error":{"message":"Rate limit exceeded. Your limit will reset at 1999-01-01 00:00:00"}}"#;
    const QUOTA_BEIJING: &str = r#"{"error":{"code":"1308","message":"Usage limit reached for 5 hour. Your limit will reset at 2026-12-04 06:26:18"}}"#;
    const THROTTLED: &str = r#"{"error":{"message":"Too many requests"}}"#;
    const UNAUTHORIZED: &str = r#"{"error":{"message":"Incorrect key provided","type":"invalid_authentication"}}"#;
    const BAD_REQUEST: &str = r#"{"error":{"message":"messages: field required","type":"invalid_request_error"}}"#;
    const SERVER_ERROR: &str = r#"{"error":{"message":"internal error"}}"#;
    const ROUTE: &str = "zai-a/glm-5.4";

    const ANSWERED_B: &str = r#"{"choices":[{"message":{"role":"assistant","content":"from b"}}],"usage":{"prompt_tokens":5,"completion_tokens":4,"total_tokens":9}}"#;
    const QUOTA_FRAME: &str = "data: {\"error\":{\"code\":\"1308\",\"message\":\"Usage limit reached for 5 hour. Your limit will reset at 2999-01-01 00:00:00\"}}\n\n";
    const AUTH_FRAME: &str = "data: {\"error\":{\"type\":\"authentication_error\",\"message\":\"Invalid API key\"}}\n\n";
    const INVALID_REQUEST_FRAME: &str = "data: {\"error\":{\"type\":\"invalid_request_error\",\"message\":\"messages: field required\"}}\n\n";
    const CONTENT_FRAME: &str = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n";
    const PLAIN_ASK: &str = r#"{"model":"zai-a/glm-5.4","messages":[{"role":"user","content":"hi"}]}"#;
    const CONTENT_THEN_ERROR_FRAMES: &str = "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"},\"finish_reason\":null}]}\n\ndata: {\"error\":{\"code\":\"1308\",\"message\":\"Usage limit reached for 5 hour\"}}\n\n";
    const NORMAL_FRAMES: &str = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\ndata: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2,\"total_tokens\":5}}\n\ndata: [DONE]\n\n";
    const BARE_ASK: &str = r#"{"model":"glm-5.4","stream":true,"messages":[{"role":"user","content":"hi"}]}"#;

    fn one_provider(port: u16) -> String {
        format!("listen_proxy = \"127.0.0.1:8793\"\nlisten_admin = \"127.0.0.1:8794\"\n\n[[provider]]\nname = \"zai-a\"\nbase_url = \"http://127.0.0.1:{port}\"\napi_key = \"key-a\"\nmodels = [\"glm-5.4\"]\n")
    }

    fn three_accounts(a: u16, b: u16, c: u16) -> String {
        let account = |name: &str, port: u16| format!("\n[[provider]]\nname = \"{name}\"\nbase_url = \"http://127.0.0.1:{port}\"\napi_key = \"key-{name}\"\nmodels = [\"glm-5.4\"]\n");
        format!("listen_proxy = \"127.0.0.1:8793\"\nlisten_admin = \"127.0.0.1:8794\"\n{}{}{}", account("zai-a", a), account("zai-b", b), account("zai-c", c))
    }

    fn two_streams(a: u16, b: u16, idle_s: u64) -> String {
        format!("listen_proxy = \"127.0.0.1:8793\"\nlisten_admin = \"127.0.0.1:8794\"\n\n[[provider]]\nname = \"zai-a\"\nbase_url = \"http://127.0.0.1:{a}\"\napi_key = \"key-a\"\nmodels = [\"glm-5.4\"]\nidle_timeout_s = {idle_s}\n\n[[provider]]\nname = \"zai-b\"\nbase_url = \"http://127.0.0.1:{b}\"\napi_key = \"key-b\"\nmodels = [\"glm-5.4\"]\n")
    }

    fn renamed_accounts(a: u16, b: u16) -> String {
        format!("listen_proxy = \"127.0.0.1:8793\"\nlisten_admin = \"127.0.0.1:8794\"\n\n[[provider]]\nname = \"zai-a\"\nbase_url = \"http://127.0.0.1:{a}\"\napi_key = \"key-a\"\nmodels = [\"glm-5.4\"]\nmax_output_tokens = 131072\n[provider.rename]\n\"glm-5.4\" = \"glm-5.4-a\"\n\n[[provider]]\nname = \"zai-b\"\nbase_url = \"http://127.0.0.1:{b}\"\napi_key = \"key-b\"\nmodels = [\"glm-5.4\"]\nmax_output_tokens = 65536\nstream_usage = \"none\"\n[provider.rename]\n\"glm-5.4\" = \"glm-5.4-b\"\n")
    }

    fn probe_body(model: &str) -> Value {
        serde_json::json!({"model": model, "messages": [{"role": "user", "content": "ping"}], "max_tokens": 1, "stream": false})
    }

    fn states_no_reset_time(text: &str) {
        assert!(!text.contains("reset"), "no reset time is stated: {text}");
    }

    fn entry(list: &Value, id: &str) -> Value {
        list["data"].as_array().unwrap().iter().find(|m| m["id"] == id).cloned().unwrap_or_else(|| panic!("no entry {id} in {list}"))
    }

    async fn ask(app: &Arc<crate::App>, plain: &str, route: &str) -> (StatusCode, Value) {
        call(app, plain, "POST", "/v1/chat/completions", Some(&format!(r#"{{"model":"{route}","messages":[{{"role":"user","content":"hi"}}]}}"#))).await
    }

    async fn catalogue(app: &Arc<crate::App>, plain: &str) -> Value {
        let (status, list) = call(app, plain, "GET", "/v1/models", None).await;
        assert_eq!(status, StatusCode::OK);
        list
    }

    fn parsed(text: &str) -> Value {
        serde_json::from_str(text).unwrap()
    }

    fn gateway_message(body: &str) -> String {
        serde_json::from_str::<Value>(body).ok().and_then(|v| v.pointer("/error/message").and_then(Value::as_str).map(str::to_owned)).unwrap_or_else(|| body.to_owned())
    }

    fn requests(seen: &Seen) -> usize {
        seen.lock().unwrap().len()
    }

    type BodyStream = Pin<Box<dyn Stream<Item = Result<Bytes, std::io::Error>> + Send>>;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Tail {
        End,
        Silence,
    }

    #[derive(Clone, Copy)]
    enum Reply {
        Status { code: u16, body: &'static str, retry_after: Option<&'static str> },
        Frames { frames: &'static str, then: Tail },
    }

    impl Reply {
        fn json(code: u16, body: &'static str) -> Reply {
            Reply::Status { code, body, retry_after: None }
        }

        fn stream(frames: &'static str, then: Tail) -> Reply {
            Reply::Frames { frames, then }
        }
    }

    #[derive(Clone, Default)]
    struct Script {
        replies: Vec<Reply>,
        seen: Seen,
        arrived: Option<tokio::sync::mpsc::UnboundedSender<usize>>,
        gate: Option<Arc<tokio::sync::Semaphore>>,
    }

    fn script(replies: &[Reply], seen: &Seen) -> Script {
        Script { replies: replies.to_vec(), seen: seen.clone(), ..Default::default() }
    }

    async fn scripted(State(script): State<Script>, headers: HeaderMap, body: Bytes) -> Response {
        let key = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()).unwrap_or_default().to_owned();
        let nth = {
            let mut seen = script.seen.lock().unwrap();
            let nth = seen.len();
            seen.push((key, serde_json::from_slice(&body).unwrap_or(Value::Null)));
            nth
        };
        if let Some(arrived) = script.arrived {
            let _ = arrived.send(nth);
        }
        if let Some(gate) = &script.gate {
            gate.acquire().await.expect("the gate opens").forget();
        }
        match script.replies[nth.min(script.replies.len() - 1)] {
            Reply::Status { code, body, retry_after } => {
                let mut response = Response::builder()
                    .status(StatusCode::from_u16(code).unwrap())
                    .header(header::CONTENT_TYPE, "application/json");
                if let Some(wait) = retry_after {
                    response = response.header(header::RETRY_AFTER, wait);
                }
                response.body(Body::from(body)).unwrap()
            }
            Reply::Frames { frames, then } => {
                let first = futures::stream::once(async move { Ok::<Bytes, std::io::Error>(Bytes::from_static(frames.as_bytes())) });
                let stream: BodyStream = match then {
                    Tail::End => Box::pin(first),
                    Tail::Silence => Box::pin(first.chain(futures::stream::pending::<Result<Bytes, std::io::Error>>())),
                };
                Response::builder().status(StatusCode::OK).header(header::CONTENT_TYPE, "text/event-stream").body(Body::from_stream(stream)).unwrap()
            }
        }
    }

    async fn scripted_provider(script: Script) -> (u16, tokio::sync::mpsc::UnboundedReceiver<usize>) {
        let (arrived, arrived_rx) = tokio::sync::mpsc::unbounded_channel();
        let script = Script { arrived: Some(arrived), ..script };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let app = axum::Router::new().route("/chat/completions", axum::routing::post(scripted)).with_state(script);
            axum::serve(listener, app).await.unwrap();
        });
        (port, arrived_rx)
    }

    async fn closed_port() -> u16 {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        listener.local_addr().unwrap().port()
    }

    #[derive(Clone, Debug)]
    struct UsageRow {
        provider: String,
        model: String,
        requested_model: String,
        path: String,
        stream: bool,
        status: i64,
        class: String,
        usage_source: String,
        note: Option<String>,
        prompt: Option<i64>,
        completion: Option<i64>,
        cache_read: Option<i64>,
        cache_write: Option<i64>,
        total: Option<i64>,
        first_byte_ms: Option<i64>,
        latency_ms: i64,
        longest_silence_ms: Option<i64>,
        moves: Value,
    }

    impl UsageRow {
        fn route(&self) -> String {
            format!("{}/{}", self.provider, self.model)
        }

        fn moves_as(&self) -> Vec<Value> {
            self.moves.as_array().cloned().unwrap_or_default()
        }
    }

    fn usage_details(app: &Arc<crate::App>) -> Vec<UsageRow> {
        let conn = app.db.lock();
        let mut st = conn
            .prepare(
                "SELECT provider, model, requested_model, path, stream, status, class, usage_source, note, prompt_tokens, completion_tokens, \
                 cache_read_tokens, cache_write_tokens, total_tokens, first_byte_ms, latency_ms, longest_silence_ms, moves FROM usage ORDER BY id",
            )
            .unwrap();
        st.query_map([], |r| {
            Ok(UsageRow {
                provider: r.get(0)?,
                model: r.get(1)?,
                requested_model: r.get(2)?,
                path: r.get(3)?,
                stream: r.get::<_, i64>(4)? != 0,
                status: r.get(5)?,
                class: r.get(6)?,
                usage_source: r.get(7)?,
                note: r.get(8)?,
                prompt: r.get(9)?,
                completion: r.get(10)?,
                cache_read: r.get(11)?,
                cache_write: r.get(12)?,
                total: r.get(13)?,
                first_byte_ms: r.get(14)?,
                latency_ms: r.get(15)?,
                longest_silence_ms: r.get(16)?,
                moves: serde_json::from_str(&r.get::<_, String>(17)?).unwrap(),
            })
        })
        .unwrap()
        .collect::<std::result::Result<Vec<_>, _>>()
        .unwrap()
    }

    #[tokio::test]
    async fn a_model_named_without_a_provider_is_served_end_to_end() {
        let a_seen: Seen = Default::default();
        let a = provider(200, ANSWERED, a_seen.clone()).await;
        let b = provider(200, ANSWERED_B, Default::default()).await;
        let (dir, app, plain) = gateway("bare-name", &two_accounts(a, b));
        let (status, body) = call(&app, &plain, "POST", "/v1/chat/completions", Some(r#"{"model":"glm-5.4","messages":[{"role":"user","content":"hi"}]}"#)).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body, parsed(ANSWERED), "answered by the first source that declares the bare name");
        assert_eq!(a_seen.lock().unwrap()[0].0, "Bearer key-a", "with that source's own key");
        let rows = usage_details(&app);
        assert_eq!(rows.len(), 1, "one call, one row");
        assert_eq!((rows[0].provider.as_str(), rows[0].model.as_str(), rows[0].requested_model.as_str()), ("zai-a", "glm-5.4", "glm-5.4"), "the row names the source that answered beside the model's name, and the model as the caller named it");
        let list = catalogue(&app, &plain).await;
        assert_eq!(entry(&list, "glm-5.4")["resolves_to"], serde_json::json!(["zai-a/glm-5.4", "zai-b/glm-5.4"]));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_pinned_name_remembers_nothing_and_never_moves() {
        let a_seen: Seen = Default::default();
        let a = provider(200, ANSWERED, a_seen.clone()).await;
        let b_seen: Seen = Default::default();
        let b = provider(429, QUOTA, b_seen.clone()).await;
        let (dir, app, plain) = gateway("pinned-never-moves", &two_accounts(a, b));
        let recorded = 1_700_000_000;
        app.clock.set(recorded);
        for nth in 0..2 {
            let (status, body) = ask(&app, &plain, "zai-b/glm-5.4").await;
            assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "call {nth}: the caller gets b's 429");
            assert_eq!(body, parsed(QUOTA), "call {nth}: b's own answer, as it is");
        }
        assert_eq!(app.marks.standing("zai-b/glm-5.4"), Some(crate::marks::Mark::starting_at(recorded)), "the second 429 marks b");
        let (status, body) = ask(&app, &plain, "zai-b/glm-5.4").await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "once b is marked, a pinned name is refused the same way: {body}");
        let message = gateway_message(&body.to_string());
        assert!(message.contains("zai-b/glm-5.4") && message.contains("provider quota") && message.contains("every three minutes"), "{message}");
        assert_eq!(requests(&b_seen), 2, "b was asked twice: the refused call reached no upstream");
        assert!(a_seen.lock().unwrap().is_empty(), "zai-a lists glm-5.4 too, and a pinned name never moves to it, call after call");
        let rows = usage_details(&app);
        for row in &rows {
            assert_eq!((row.requested_model.as_str(), row.route().as_str(), row.status, row.class.as_str(), row.moves_as().len()), ("zai-b/glm-5.4", "zai-b/glm-5.4", 429, "quota", 0), "each answered call leaves one row: pinned as named, on its one source, ended quota, and it left no source, so it records no move");
        }
        let base = admin_api(&app, &dir).await;
        let (status, usage) = admin_get(&base, "/admin/reports/usage?by=class&since=0&until=9999999999").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            usage["buckets"],
            serde_json::json!([{"key": "quota", "calls": 2, "classes": {"succeeded": 0, "quota": 2, "authentication": 0, "bad request": 0, "server error": 0, "timed out": 0, "transport": 0}, "prompt_tokens": null, "completion_tokens": null, "cache_read_tokens": null, "cache_write_tokens": null, "total_tokens": null, "uncached_tokens": null, "cache_hit": null, "moved_calls": 0, "moves": 0}]),
            "two pinned calls that were answered cannot-serve moved nothing, so the usage report counts their moves as none: {usage}"
        );
        let list = catalogue(&app, &plain).await;
        assert_eq!(entry(&list, "zai-b/glm-5.4")["exhausted_until"], recorded + crate::marks::MARK_SECONDS);
        assert!(entry(&list, "zai-a/glm-5.4").get("exhausted_until").is_none());
        states_no_reset_time(&list.to_string());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn the_same_bare_name_reaches_each_source_under_its_own_name_clamp_and_stream_rule() {
        const ONE_BODY: &str = r#"{"model":"glm-5.4","stream":true,"max_tokens":384000,"messages":[{"role":"user","content":"hi, } there"}],"temperature":0.7,"top_p":0.9,"metadata":{"tags":["a","b"]},"n":1}"#;
        let a_seen: Seen = Default::default();
        let (a, _a_arrived) = scripted_provider(script(&[Reply::json(200, ANSWERED), Reply::json(429, QUOTA)], &a_seen)).await;
        let b_seen: Seen = Default::default();
        let (b, _b_arrived) = scripted_provider(script(&[Reply::json(200, ANSWERED_B)], &b_seen)).await;
        let (dir, app, plain) = gateway("own-name-clamp-stream-rule", &renamed_accounts(a, b));
        let to_a = serde_json::json!({"model": "glm-5.4-a", "stream": true, "max_tokens": 131072, "stream_options": {"include_usage": true}, "messages": [{"role": "user", "content": "hi, } there"}], "temperature": 0.7, "top_p": 0.9, "metadata": {"tags": ["a", "b"]}, "n": 1});
        let to_b = serde_json::json!({"model": "glm-5.4-b", "stream": true, "max_tokens": 65536, "messages": [{"role": "user", "content": "hi, } there"}], "temperature": 0.7, "top_p": 0.9, "metadata": {"tags": ["a", "b"]}, "n": 1});
        for nth in 0..2 {
            let (status, body) = call(&app, &plain, "POST", "/v1/chat/completions", Some(ONE_BODY)).await;
            assert_eq!(status, StatusCode::OK, "call {nth}: {body}");
        }
        {
            let seen = a_seen.lock().unwrap();
            assert_eq!(seen.len(), 2, "a is asked once per call: its second answer moved the call");
            assert_eq!(seen[0].1, to_a, "a: its own upstream name, its own max_tokens clamp, its own stream_options rule, and every other field exactly as the caller wrote it");
            assert_eq!(seen[1].1, to_a, "each attempt is built from the caller's original body");
        }
        {
            let seen = b_seen.lock().unwrap();
            assert_eq!(seen.len(), 1, "b is asked only once a answered that it cannot serve");
            assert_eq!(seen[0].1, to_b, "b: its own name, its own clamp of the caller's 384000 (never a's 131072), no stream_options under its own rule, and the rest exactly as the caller wrote it");
        }
        let rows = usage_details(&app);
        assert_eq!(rows.len(), 2, "one row per call");
        assert_eq!(rows[1].route(), "zai-b/glm-5.4", "the second call was served by b");
        assert_eq!(rows[1].note.as_deref(), Some("sent as glm-5.4-b"), "the notes of the attempt that ended the call");
        assert_eq!((rows[1].moves_as()[0]["from"].as_str(), rows[1].moves_as()[0]["status"].as_i64()), (Some("zai-a/glm-5.4"), Some(429)), "and its move is on the record");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_call_moves_to_the_next_source_within_itself_and_the_caller_sees_no_failure() {
        let a_seen: Seen = Default::default();
        let a = provider(429, QUOTA, a_seen.clone()).await;
        let b_seen: Seen = Default::default();
        let b = provider(200, ANSWERED_B, b_seen.clone()).await;
        let text = format!("{}\n[provider.rename]\n\"glm-5.4\" = \"glm-5.4-b\"\n", two_accounts(a, b));
        let (dir, app, plain) = gateway("move", &text);
        let (status, body) = ask(&app, &plain, "glm-5.4").await;
        assert_eq!(status, StatusCode::OK, "the caller sees no failure: {body}");
        assert_eq!(body, parsed(ANSWERED_B), "the caller gets b's whole answer and nothing of a's");
        assert_eq!(requests(&a_seen), 1, "a's upstream saw exactly one request: a 429 is not retried on the same source");
        assert_eq!(requests(&b_seen), 1, "and b answered within the same call");
        let rows = usage_details(&app);
        assert_eq!(rows.len(), 1, "one call, one row: a's failing attempt leaves no row of its own");
        assert_eq!((rows[0].provider.as_str(), rows[0].model.as_str(), rows[0].status, rows[0].class.as_str()), ("zai-b", "glm-5.4", 200, "succeeded"), "the row names the source that served the call");
        assert_eq!(rows[0].moves_as().len(), 1, "the row says the call moved once: {}", rows[0].moves);
        assert_eq!(rows[0].note.as_deref(), Some("sent as glm-5.4-b"), "and keeps the notes of the attempt that ended the call");
        assert_eq!(app.marks.failures_in_window("zai-a/glm-5.4"), 1, "a's answer is counted once");
        assert!(app.marks.standing("zai-a/glm-5.4").is_none(), "and one failing call marks nothing");
        let _ = std::fs::remove_dir_all(dir);

        let b_throttled_seen: Seen = Default::default();
        let b_throttled = provider(429, QUOTA_B, b_throttled_seen.clone()).await;
        let c_seen: Seen = Default::default();
        let c = provider(200, ANSWERED, c_seen.clone()).await;
        let (dir, app, plain) = gateway("move-twice", &three_accounts(a, b_throttled, c));
        let (status, body) = ask(&app, &plain, "glm-5.4").await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let rows = usage_details(&app);
        assert_eq!(rows.len(), 1);
        assert_eq!((rows[0].provider.as_str(), rows[0].model.as_str()), ("zai-c", "glm-5.4"));
        assert_eq!(rows[0].note.as_deref(), None, "the notes carry no move: a move is on the record in moves");
        let moves = rows[0].moves_as();
        assert_eq!(moves.iter().map(|moved| (moved["from"].as_str().unwrap(), moved["status"].as_i64().unwrap())).collect::<Vec<_>>(), [("zai-a/glm-5.4", 429), ("zai-b/glm-5.4", 429)], "each source the call left, the oldest first");
        assert_eq!(moves[1]["context_tokens"], serde_json::json!(3), "the context c read again, as c counted it");
        assert!(moves[0]["answer_ms"].as_i64().is_some() && moves[1]["answer_ms"].as_i64().is_some());
        assert_eq!((requests(&a_seen), requests(&b_throttled_seen), requests(&c_seen)), (2, 1, 1));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_call_fails_only_when_every_source_cannot_serve() {
        let a_seen: Seen = Default::default();
        let a = provider(429, QUOTA, a_seen.clone()).await;
        let b_seen: Seen = Default::default();
        let b = provider(429, QUOTA_B, b_seen.clone()).await;
        let (dir, app, plain) = gateway("every-source", &two_accounts(a, b));
        let recorded = 1_700_000_000;
        app.clock.set(recorded);
        for nth in 0..2 {
            let (status, body) = ask(&app, &plain, "glm-5.4").await;
            assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "call {nth}: every source answered that it cannot serve");
            assert_eq!(body, parsed(QUOTA_B), "call {nth}: the caller gets the last source's own answer");
        }
        assert_eq!((requests(&a_seen), requests(&b_seen)), (2, 2));
        let marks = app.marks.standing_marks();
        assert_eq!(marks.len(), 2, "the second failing call on each route filled its window");
        for route in [ROUTE, "zai-b/glm-5.4"] {
            assert_eq!(marks.get(route), Some(&crate::marks::Mark::starting_at(recorded)), "{route}");
        }
        let (status, body) = ask(&app, &plain, "glm-5.4").await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "every source marked: the call is refused");
        let message = gateway_message(&body.to_string());
        assert!(message.contains("glm-5.4") && message.contains(ROUTE) && message.contains("zai-b/glm-5.4"), "it names the model and its marked sources: {message}");
        assert!(message.contains("provider quota") && message.contains("every three minutes"), "{message}");
        states_no_reset_time(&message);
        assert_eq!((requests(&a_seen), requests(&b_seen)), (2, 2), "refused before any upstream request");
        let rows = usage_details(&app);
        assert_eq!(rows.len(), 2, "a refused call leaves no row and asks no source");
        assert_eq!((rows[0].provider.as_str(), rows[0].model.as_str(), rows[0].status, rows[0].class.as_str()), ("zai-b", "glm-5.4", 429, "quota"), "the failed call's row names the last source that answered, and how the call ended");
        assert_eq!(rows[0].moves_as().iter().map(|moved| moved["from"].as_str().unwrap()).collect::<Vec<_>>(), ["zai-a/glm-5.4"], "the one source it left: zai-b, which ended the call, is in the row's own fields and is no move: {}", rows[0].moves);
        assert!(rows[0].note.as_deref().unwrap().starts_with("upstream error:"), "{}", rows[0].note.as_deref().unwrap());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn one_failing_call_marks_nothing_and_a_full_window_marks_the_source() {
        let a_seen: Seen = Default::default();
        let a = provider(429, QUOTA, a_seen.clone()).await;
        let (dir, app, plain) = gateway("window", &one_provider(a));
        let recorded = 1_700_000_000;
        app.clock.set(recorded);
        assert_eq!(ask(&app, &plain, ROUTE).await.0, StatusCode::TOO_MANY_REQUESTS);
        assert!(app.marks.standing(ROUTE).is_none(), "one failing call marks nothing");
        assert_eq!(app.marks.failures_in_window(ROUTE), 1, "but it is counted");
        let second = recorded + 30;
        app.clock.set(second);
        assert_eq!(ask(&app, &plain, ROUTE).await.0, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(app.marks.standing(ROUTE), Some(crate::marks::Mark::starting_at(second)), "the second, within the window of the first, marks the route for three minutes from that answer");
        assert_eq!(app.marks.standing(ROUTE).unwrap().until, second + crate::marks::MARK_SECONDS);
        assert_eq!(app.marks.failures_in_window(ROUTE), 0, "and empties the window");
        let (status, body) = ask(&app, &plain, ROUTE).await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{body}");
        assert!(gateway_message(&body.to_string()).contains("provider quota"), "{body}");
        assert_eq!(requests(&a_seen), 2, "the third call is refused without asking");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_sweep_between_two_failing_calls_keeps_the_first_answer_counted() {
        let a_seen: Seen = Default::default();
        let a = provider(429, QUOTA, a_seen.clone()).await;
        let (dir, app, plain) = gateway("sweep-keeps-window", &one_provider(a));
        let first = 1_700_000_000;
        app.clock.set(first);
        assert_eq!(ask(&app, &plain, ROUTE).await.0, StatusCode::TOO_MANY_REQUESTS);
        for now in [first + 1, first + 2] {
            app.clock.set(now);
            assert_eq!(crate::probe::sweep(app.clone()).await, 0, "the sweeper's pass between the two calls: nothing is marked, so nothing is probed");
            assert_eq!(app.marks.failures_in_window(ROUTE), 1, "and it does not erase the first answer: the route is unmarked, and a window is kept by its own length");
        }
        assert_eq!(ask(&app, &plain, ROUTE).await.0, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(app.marks.standing(ROUTE), Some(crate::marks::Mark::starting_at(first + 2)), "two answers 2 s apart, with a pass between them, fill the window");
        let (status, body) = ask(&app, &plain, ROUTE).await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{body}");
        assert!(gateway_message(&body.to_string()).contains("provider quota"), "the third call is refused by the gateway, in its own voice: {body}");
        assert_eq!(requests(&a_seen), 2, "and reaches no upstream");
        let rows = usage_details(&app);
        assert_eq!(rows.len(), 2, "the refused call leaves no row");
        assert_eq!((rows[0].status, rows[1].status), (429, 429), "the first two are the provider's own answers");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn failures_further_apart_than_the_window_do_not_add_up() {
        let a = provider(429, QUOTA, Default::default()).await;
        let (dir, app, plain) = gateway("window-far", &one_provider(a));
        let t = 1_700_000_000;
        app.clock.set(t);
        assert_eq!(ask(&app, &plain, ROUTE).await.0, StatusCode::TOO_MANY_REQUESTS);
        let late = t + crate::marks::FAILURE_WINDOW_SECONDS + 1;
        app.clock.set(late);
        assert_eq!(ask(&app, &plain, ROUTE).await.0, StatusCode::TOO_MANY_REQUESTS);
        assert!(app.marks.standing(ROUTE).is_none(), "an answer {} s after the first is not counted with it", late - t);
        assert_eq!(app.marks.failures_in_window(ROUTE), 1, "the window holds the late answer alone");
        let near = late + crate::marks::FAILURE_WINDOW_SECONDS - 1;
        app.clock.set(near);
        assert_eq!(ask(&app, &plain, ROUTE).await.0, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(app.marks.standing(ROUTE), Some(crate::marks::Mark::starting_at(near)), "one {} s after the answer it is counted with", near - late);
        let _ = std::fs::remove_dir_all(dir);

        let a = provider(429, QUOTA, Default::default()).await;
        let (dir, app, plain) = gateway("window-near", &one_provider(a));
        app.clock.set(t);
        assert_eq!(ask(&app, &plain, ROUTE).await.0, StatusCode::TOO_MANY_REQUESTS);
        let near = t + crate::marks::FAILURE_WINDOW_SECONDS - 1;
        app.clock.set(near);
        assert_eq!(ask(&app, &plain, ROUTE).await.0, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(app.marks.standing(ROUTE), Some(crate::marks::Mark::starting_at(near)), "an answer {} s after the first is counted with it", near - t);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_served_call_empties_the_window() {
        let seen: Seen = Default::default();
        let (port, _arrived) = scripted_provider(script(&[Reply::json(429, QUOTA), Reply::json(200, ANSWERED), Reply::json(429, QUOTA)], &seen)).await;
        let (dir, app, plain) = gateway("window-served", &one_provider(port));
        assert_eq!(ask(&app, &plain, ROUTE).await.0, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(app.marks.failures_in_window(ROUTE), 1);
        assert_eq!(ask(&app, &plain, ROUTE).await.0, StatusCode::OK);
        assert_eq!(app.marks.failures_in_window(ROUTE), 0, "a served call empties the window");
        assert_eq!(ask(&app, &plain, ROUTE).await.0, StatusCode::TOO_MANY_REQUESTS);
        assert!(app.marks.standing(ROUTE).is_none(), "429, 200, 429: the two failures are not added up across the served call");
        assert_eq!(app.marks.failures_in_window(ROUTE), 1);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_rate_limit_is_counted_like_a_quota() {
        let a_seen: Seen = Default::default();
        let a = provider(429, THROTTLED, a_seen.clone()).await;
        let b_seen: Seen = Default::default();
        let b = provider(200, ANSWERED_B, b_seen.clone()).await;
        let (dir, app, plain) = gateway("rate-limit", &two_accounts(a, b));
        let recorded = 1_700_000_000;
        app.clock.set(recorded);
        let (status, body) = ask(&app, &plain, "glm-5.4").await;
        assert_eq!(status, StatusCode::OK, "one rate-limited answer moves a bare-name call to the next source, exactly as a quota does: {body}");
        assert_eq!(body, parsed(ANSWERED_B));
        assert_eq!((requests(&a_seen), requests(&b_seen)), (1, 1), "no blind retry and no wait");
        assert_eq!(ask(&app, &plain, ROUTE).await.0, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(app.marks.standing(ROUTE), Some(crate::marks::Mark::starting_at(recorded)), "two answers that say only \"Too many requests\" mark the route for three minutes");
        assert_eq!(app.marks.standing(ROUTE).unwrap().until, recorded + crate::marks::MARK_SECONDS);
        let rows = usage_details(&app);
        assert_eq!((rows[0].moves_as()[0]["from"].as_str(), rows[0].moves_as()[0]["why"].as_str()), (Some("zai-a/glm-5.4"), Some("quota")), "counted like a quota, and recorded like one");
        let _ = std::fs::remove_dir_all(dir);

        let seen: Seen = Default::default();
        let (port, _arrived) = scripted_provider(script(&[Reply::Status { code: 429, body: THROTTLED, retry_after: Some("3600") }], &seen)).await;
        let (dir, app, plain) = gateway("retry-after", &one_provider(port));
        app.clock.set(recorded);
        for _ in 0..2 {
            assert_eq!(ask(&app, &plain, ROUTE).await.0, StatusCode::TOO_MANY_REQUESTS);
        }
        assert_eq!(app.marks.standing(ROUTE), Some(crate::marks::Mark::starting_at(recorded)), "a Retry-After of an hour is read nowhere: the mark lasts three minutes, and the second answer came at once");
        assert_eq!(app.marks.standing(ROUTE).unwrap().until, recorded + crate::marks::MARK_SECONDS);
        let _ = std::fs::remove_dir_all(dir);
    }

    async fn an_answer_that_neither_moves_nor_counts(code: u16, reply: &'static str, tag: &str, class: &'static str) {
        let a_seen: Seen = Default::default();
        let a = provider(code, reply, a_seen.clone()).await;
        let b_seen: Seen = Default::default();
        let b = provider(200, ANSWERED, b_seen.clone()).await;
        let (dir, app, plain) = gateway(tag, &two_accounts(a, b));
        for _ in 0..2 {
            let (status, body) = ask(&app, &plain, "glm-5.4").await;
            assert_eq!(status, StatusCode::from_u16(code).unwrap(), "{body}");
            assert_eq!(body, parsed(reply), "the caller gets that provider's own answer");
        }
        assert_eq!(requests(&a_seen), 2, "two calls, two requests: no retry on the same source either");
        assert!(b_seen.lock().unwrap().is_empty(), "never moves: the second source receives nothing");
        assert!(app.marks.standing(ROUTE).is_none(), "never counted: two such calls mark nothing");
        assert_eq!(app.marks.failures_in_window(ROUTE), 0);
        let rows = usage_details(&app);
        assert_eq!(rows.len(), 2);
        assert_eq!((rows[0].provider.as_str(), rows[0].model.as_str(), rows[0].requested_model.as_str(), rows[0].status, rows[0].class.as_str()), ("zai-a", "glm-5.4", "glm-5.4", i64::from(code), class));
        assert!(rows[0].moves_as().is_empty(), "never moves, so no move is recorded");
        assert!(rows[0].note.as_deref().unwrap().starts_with("upstream error:"), "{}", rows[0].note.as_deref().unwrap());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_401_neither_moves_nor_counts() {
        an_answer_that_neither_moves_nor_counts(401, UNAUTHORIZED, "unauthorized", "authentication").await;
    }

    #[tokio::test]
    async fn a_400_neither_moves_nor_counts() {
        an_answer_that_neither_moves_nor_counts(400, BAD_REQUEST, "bad-request", "bad request").await;
    }

    #[tokio::test]
    async fn a_server_error_keeps_its_one_retry_and_neither_moves_nor_counts() {
        let a_seen: Seen = Default::default();
        let a = scripted_provider(script(&[Reply::json(500, SERVER_ERROR), Reply::json(200, ANSWERED)], &a_seen)).await.0;
        let b_seen: Seen = Default::default();
        let b = provider(200, ANSWERED_B, b_seen.clone()).await;
        let (dir, app, plain) = gateway("server-error-retry", &two_accounts(a, b));
        let (status, body) = ask(&app, &plain, "glm-5.4").await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body, parsed(ANSWERED), "served by the first source, on its retry");
        assert_eq!((requests(&a_seen), requests(&b_seen)), (2, 0), "500 then 200 on the same source; the second source receives nothing");
        assert!(app.marks.standing(ROUTE).is_none(), "not marked");
        assert_eq!((app.marks.failures_in_window(ROUTE), app.marks.failures_in_window("zai-b/glm-5.4")), (0, 0), "not counted on either route");
        let _ = std::fs::remove_dir_all(dir);

        let a_seen: Seen = Default::default();
        let a = provider(500, SERVER_ERROR, a_seen.clone()).await;
        let b_seen: Seen = Default::default();
        let b = provider(200, ANSWERED_B, b_seen.clone()).await;
        let (dir, app, plain) = gateway("server-error-twice", &two_accounts(a, b));
        let (status, body) = ask(&app, &plain, "glm-5.4").await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{body}");
        assert_eq!(body, parsed(SERVER_ERROR), "the caller gets the 500");
        assert_eq!((requests(&a_seen), requests(&b_seen)), (2, 0), "one retry on the same source, and never a move");
        assert!(app.marks.standing(ROUTE).is_none(), "the route is not marked");
        assert_eq!(app.marks.failures_in_window(ROUTE), 0);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_marked_source_is_skipped_without_being_asked() {
        let a_seen: Seen = Default::default();
        let a = provider(429, QUOTA, a_seen.clone()).await;
        let b_seen: Seen = Default::default();
        let b = provider(200, ANSWERED_B, b_seen.clone()).await;
        let (dir, app, plain) = gateway("skip-marked", &two_accounts(a, b));
        for _ in 0..2 {
            assert_eq!(ask(&app, &plain, ROUTE).await.0, StatusCode::TOO_MANY_REQUESTS);
        }
        assert_eq!(requests(&a_seen), 2);
        assert!(app.marks.standing(ROUTE).is_some(), "the first source is marked");
        let (status, body) = ask(&app, &plain, "glm-5.4").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, parsed(ANSWERED_B), "a bare-name call is answered by the second source");
        assert_eq!(requests(&a_seen), 2, "the marked source's upstream receives nothing");
        assert_eq!(requests(&b_seen), 1);
        let rows = usage_details(&app);
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[2].route(), "zai-b/glm-5.4");
        assert!(rows[2].note.as_deref().is_none() && rows[2].moves_as().is_empty(), "a source skipped without being asked answered nothing, so it is no move");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_mark_lasts_three_minutes_whatever_the_providers_text_says() {
        let a = provider(429, QUOTA, Default::default()).await;
        let b = provider(429, QUOTA_RESET_PAST, Default::default()).await;
        let c = provider(429, THROTTLED, Default::default()).await;
        let (dir, app, plain) = gateway("three-texts", &three_accounts(a, b, c));
        let recorded = 1_700_000_000;
        app.clock.set(recorded);
        let routes = [ROUTE, "zai-b/glm-5.4", "zai-c/glm-5.4"];
        for route in routes {
            for _ in 0..2 {
                let (status, _) = ask(&app, &plain, route).await;
                assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{route}: the provider's 429 reaches the caller");
            }
        }
        let marks = app.marks.standing_marks();
        assert_eq!(marks.len(), 3, "one mark per route");
        for route in routes {
            assert_eq!(marks.get(route), Some(&crate::marks::Mark::starting_at(recorded)), "{route}: a reset stated far ahead, a reset stated in the past and no stated time all end three minutes after the answer that filled the window");
            assert_eq!(marks[route].until, recorded + crate::marks::MARK_SECONDS);
        }
        assert!(marks.values().all(|mark| mark.until - mark.recorded_at == crate::marks::MARK_SECONDS));
        let list = catalogue(&app, &plain).await;
        for route in routes {
            assert_eq!(entry(&list, route)["exhausted_until"], recorded + crate::marks::MARK_SECONDS, "{route}");
        }
        assert_eq!(entry(&list, "glm-5.4")["exhausted_until"], recorded + crate::marks::MARK_SECONDS, "every source of the bare name is marked: it carries the earliest until");
        states_no_reset_time(&list.to_string());
        let (status, body) = ask(&app, &plain, ROUTE).await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
        states_no_reset_time(&body.to_string());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn the_defect_of_2026_12_13_a_reset_time_in_another_zone_no_longer_keeps_a_source_dead_for_hours() {
        let a = provider(429, QUOTA_BEIJING, Default::default()).await;
        let (dir, app, plain) = gateway("beijing-time", &one_provider(a));
        let recorded = 1_796_336_760;
        app.clock.set(recorded);
        for _ in 0..2 {
            assert_eq!(ask(&app, &plain, ROUTE).await.0, StatusCode::TOO_MANY_REQUESTS);
        }
        let mark = app.marks.standing(ROUTE).expect("the route is marked");
        assert_eq!(mark, crate::marks::Mark::starting_at(recorded));
        assert_eq!(mark.until, 1_796_336_940, "2026-12-03 22:29:00 UTC: three minutes after it was recorded, with the clock set to 2026-12-03 22:26:00 UTC");
        assert!(mark.until < 1_796_365_578, "not 2026-12-04 06:26:18, the Beijing time the gateway used to read as UTC: eight hours too late");
        assert!(mark.lapsed_at(recorded + crate::marks::MARK_SECONDS));
        let list = catalogue(&app, &plain).await;
        assert_eq!(entry(&list, ROUTE)["exhausted_until"], recorded + crate::marks::MARK_SECONDS);
        states_no_reset_time(&list.to_string());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_lapsed_mark_is_probed_by_the_gateway_and_not_by_the_next_callers_call() {
        let seen: Seen = Default::default();
        let (port, _arrived) = scripted_provider(script(&[Reply::json(429, QUOTA), Reply::json(429, QUOTA), Reply::json(200, ANSWERED), Reply::json(200, ANSWERED)], &seen)).await;
        let text = format!("{}[provider.rename]\n\"glm-5.4\" = \"glm-5.4-2512\"\n", one_provider(port));
        let (dir, app, plain) = gateway("probe-answered", &text);
        let recorded = 1_700_000_000;
        app.clock.set(recorded);
        for _ in 0..2 {
            let (status, _) = call(&app, &plain, "POST", "/v1/chat/completions", Some(ASK)).await;
            assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "the provider's 429 reaches the caller");
        }
        assert_eq!(requests(&seen), 2, "two calls, two requests: a stream is never retried, and the first failing call marks nothing");
        assert!(app.marks.standing(ROUTE).is_some(), "the second, within the window of the first, marks the route");

        app.clock.set(recorded + crate::marks::MARK_SECONDS - 1);
        let (status, body) = ask(&app, &plain, ROUTE).await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "one second before the mark lapses a caller's call is refused: {body}");
        states_no_reset_time(&body.to_string());
        assert_eq!(requests(&seen), 2, "refused before any upstream request");

        app.clock.set(recorded + crate::marks::MARK_SECONDS);
        let (status, _) = ask(&app, &plain, ROUTE).await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "after the mark lapses a caller's call is still refused: a lapsed mark is not dropped by being read");
        assert_eq!(requests(&seen), 2, "and the caller's call is never the probe");

        assert_eq!(crate::probe::sweep(app.clone()).await, 1, "one sweep starts one probe, and has finished it when it returns");
        {
            let seen = seen.lock().unwrap();
            assert_eq!(seen.len(), 3, "the upstream's third request is the probe");
            assert_eq!(seen[2].0, "Bearer key-a", "the provider's own key from the configuration, never a task token");
            assert_eq!(seen[2].1, probe_body("glm-5.4-2512"), "the name the provider expects after its own rename, and the minimal body");
        }
        assert!(app.marks.standing(ROUTE).is_none(), "answered 200: the mark goes");

        let (status, body) = ask(&app, &plain, ROUTE).await;
        assert_eq!(status, StatusCode::OK, "the next caller's call reaches the upstream and is answered: {body}");
        assert_eq!(body["choices"][0]["message"]["content"], "hi", "the caller gets its own answer, never the probe's");
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 4);
        assert_eq!(seen[3].1["messages"][0]["content"], "hi");
        assert_eq!(seen[3].1["model"], "glm-5.4-2512");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_marked_source_is_asked_every_three_minutes_and_at_no_other_time() {
        let seen: Seen = Default::default();
        let (port, _arrived) = scripted_provider(script(&[Reply::json(429, QUOTA)], &seen)).await;
        let (dir, app, plain) = gateway("probe-exhausted-cadence", &one_provider(port));
        let recorded = 1_700_000_000;
        app.clock.set(recorded);
        for _ in 0..2 {
            assert_eq!(ask(&app, &plain, ROUTE).await.0, StatusCode::TOO_MANY_REQUESTS);
        }
        assert_eq!(requests(&seen), 2, "two calls mark the route");
        let first_lapse = recorded + crate::marks::MARK_SECONDS;
        assert_eq!(crate::probe::sweep(app.clone()).await, 0, "nothing is asked before the mark lapses");
        app.clock.set(first_lapse);
        assert_eq!(crate::probe::sweep(app.clone()).await, 1, "a lapsed mark is probed once");
        assert_eq!(requests(&seen), 3, "the probe is the upstream's third request");
        assert_eq!(app.marks.standing(ROUTE), Some(crate::marks::Mark::starting_at(first_lapse)), "answered 429: marked again for three minutes from that answer");
        let second_lapse = first_lapse + crate::marks::MARK_SECONDS;
        app.clock.set(second_lapse - 1);
        assert_eq!(crate::probe::sweep(app.clone()).await, 0, "one second before that mark lapses, nothing is asked");
        assert_eq!(ask(&app, &plain, ROUTE).await.0, StatusCode::TOO_MANY_REQUESTS, "and a caller's call is refused");
        assert_eq!(requests(&seen), 3, "in those three minutes neither a probe nor a caller's call reaches the source");
        app.clock.set(second_lapse);
        assert_eq!(crate::probe::sweep(app.clone()).await, 1, "after them exactly one probe is sent");
        assert_eq!(requests(&seen), 4);
        assert_eq!(crate::probe::sweep(app.clone()).await, 0, "and not a second one while the new mark stands");
        assert_eq!(requests(&seen), 4);
        let rows = usage_details(&app);
        assert_eq!(rows.len(), 4, "two calls and two probes: one row each");
        assert_eq!((rows[2].path.as_str(), rows[2].status, rows[2].note.as_deref()), ("probe", 429, Some("probe: exhausted")));
        let _ = std::fs::remove_dir_all(dir);

        let port = closed_port().await;
        let (dir, app, _plain) = gateway("probe-no-answer-cadence", &one_provider(port));
        app.marks.record(ROUTE, recorded);
        app.clock.set(first_lapse);
        assert_eq!(crate::probe::sweep(app.clone()).await, 1);
        assert_eq!(app.marks.standing(ROUTE), Some(crate::marks::Mark::starting_at(first_lapse)), "a probe with no answer marks the route again for three minutes, exactly as a probe answered 429 does");
        let rows = usage_details(&app);
        assert_eq!((rows.len(), rows[0].status, rows[0].note.as_deref()), (1, 0, Some("probe: no answer")));
        app.clock.set(second_lapse - 1);
        assert_eq!(crate::probe::sweep(app.clone()).await, 0, "asked at no other time: not before three minutes have passed");
        assert_eq!(usage_details(&app).len(), 1);
        app.clock.set(second_lapse);
        assert_eq!(crate::probe::sweep(app.clone()).await, 1, "and again when they have");
        assert_eq!(usage_details(&app).len(), 2);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_probe_that_is_answered_exhausted_marks_the_source_again() {
        let seen: Seen = Default::default();
        let (port, _arrived) = scripted_provider(script(&[Reply::json(429, QUOTA), Reply::json(429, QUOTA), Reply::json(429, THROTTLED)], &seen)).await;
        let (dir, app, plain) = gateway("probe-exhausted", &one_provider(port));
        let recorded = 1_700_000_000;
        app.clock.set(recorded);
        for _ in 0..2 {
            assert_eq!(ask(&app, &plain, ROUTE).await.0, StatusCode::TOO_MANY_REQUESTS);
        }
        assert_eq!(requests(&seen), 2, "two calls, two requests");
        let lapsed = recorded + crate::marks::MARK_SECONDS;
        app.clock.set(lapsed);
        assert_eq!(crate::probe::sweep(app.clone()).await, 1);
        assert_eq!(requests(&seen), 3, "the probe is the upstream's third request");
        assert_eq!(app.marks.standing(ROUTE), Some(crate::marks::Mark::starting_at(lapsed)), "the source is marked again, three minutes from that moment");
        let (status, body) = ask(&app, &plain, ROUTE).await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "a caller's call is still refused: {body}");
        assert_eq!(requests(&seen), 3);
        let rows = usage_details(&app);
        assert_eq!(rows.len(), 3, "one row per call and one for the probe");
        assert_eq!((rows[2].path.as_str(), rows[2].status, rows[2].note.as_deref()), ("probe", 429, Some("probe: exhausted")));
        app.clock.set(lapsed + crate::marks::MARK_SECONDS - 1);
        assert_eq!(crate::probe::sweep(app.clone()).await, 0, "a sweep before that mark lapses sends nothing");
        assert_eq!(requests(&seen), 3);
        let _ = std::fs::remove_dir_all(dir);
    }

    async fn truncated_provider() -> u16 {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = [0u8; 4096];
            let _ = socket.read(&mut request).await;
            let _ = socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n{\"choices\":[]}").await;
            let _ = socket.shutdown().await;
        });
        port
    }

    #[tokio::test]
    async fn one_probe_in_flight_per_route() {
        let a_seen: Seen = Default::default();
        let gate = Arc::new(tokio::sync::Semaphore::new(0));
        let held = Script { replies: vec![Reply::json(200, ANSWERED)], seen: a_seen.clone(), gate: Some(gate.clone()), ..Default::default() };
        let (a, mut arrived) = scripted_provider(held).await;
        let b_seen: Seen = Default::default();
        let (b, _b_arrived) = scripted_provider(script(&[Reply::json(200, ANSWERED)], &b_seen)).await;
        let (dir, app, _plain) = gateway("probe-in-flight", &two_accounts(a, b));
        let recorded = 1_700_000_000;
        let lapsed = recorded + crate::marks::MARK_SECONDS;
        app.marks.record(ROUTE, recorded);
        app.clock.set(lapsed);
        let first = tokio::spawn(crate::probe::sweep(app.clone()));
        arrived.recv().await.expect("a's probe reached its upstream, which holds it");
        assert_eq!(crate::probe::sweep(app.clone()).await, 0, "a second sweep while a's probe is unanswered starts nothing for a");
        assert_eq!(requests(&a_seen), 1, "one upstream request for a in all");

        app.marks.record("zai-b/glm-5.4", recorded - 60);
        assert_eq!(crate::probe::sweep(app.clone()).await, 1, "b's lapsed mark is probed while a's probe is still in flight: a slow probe does not hold back another route's");
        assert_eq!(requests(&b_seen), 1);
        assert!(app.marks.standing("zai-b/glm-5.4").is_none(), "b answered 200: its mark goes");
        assert_eq!(requests(&a_seen), 1, "and a is still waiting on its one probe");

        gate.add_permits(1);
        assert_eq!(first.await.unwrap(), 1);
        assert!(app.marks.standing(ROUTE).is_none(), "held, then answered 200: the mark goes");
        assert_eq!(requests(&a_seen), 1);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn the_background_sweeper_probes_a_lapsed_mark_on_its_own() {
        let seen: Seen = Default::default();
        let (port, mut arrived) = scripted_provider(script(&[Reply::json(200, ANSWERED)], &seen)).await;
        let (dir, app, _plain) = gateway("sweeper", &one_provider(port));
        let recorded = 1_700_000_000;
        app.marks.record(ROUTE, recorded);
        app.clock.set(recorded + crate::marks::MARK_SECONDS);
        let sweeper = tokio::spawn(crate::probe::sweeper(app.clone()));
        arrived.recv().await.expect("the sweeper's probe reached the upstream without anyone asking for a sweep");
        sweeper.abort();
        tokio::time::timeout(Duration::from_secs(5), async {
            while usage_details(&app).is_empty() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the probe finishes and leaves its row");
        assert!(app.marks.standing(ROUTE).is_none(), "answered 200: the mark goes");
        assert_eq!(requests(&seen), 1, "one tick, one probe: the next ticks find no mark");
        assert_eq!(usage_details(&app)[0].path, "probe");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_probe_whose_body_cannot_be_read_is_no_answer() {
        let port = truncated_provider().await;
        let (dir, app, _plain) = gateway("probe-unreadable", &one_provider(port));
        let recorded = 1_700_000_000;
        app.marks.record(ROUTE, recorded);
        app.clock.set(recorded + crate::marks::MARK_SECONDS);
        assert_eq!(crate::probe::sweep(app.clone()).await, 1);
        assert_eq!(
            app.marks.standing(ROUTE),
            Some(crate::marks::Mark::starting_at(recorded + crate::marks::MARK_SECONDS)),
            "a 200 whose body cannot be read is no answer: the source is marked again for three minutes from that probe, like one answered exhausted"
        );
        let rows = usage_details(&app);
        assert_eq!((rows[0].status, rows[0].note.as_deref()), (0, Some("probe: no answer")));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_mark_whose_route_left_the_configuration_is_dropped_and_never_probed() {
        let seen: Seen = Default::default();
        let (port, _arrived) = scripted_provider(script(&[Reply::json(200, ANSWERED)], &seen)).await;
        let (dir, app, _plain) = gateway("probe-removed", &one_provider(port));
        let recorded = 1_700_000_000;
        app.marks.record(ROUTE, recorded);
        app.clock.set(recorded + crate::marks::MARK_SECONDS);
        let another_account = format!("listen_proxy = \"127.0.0.1:8793\"\nlisten_admin = \"127.0.0.1:8794\"\n\n[[provider]]\nname = \"zai-b\"\nbase_url = \"http://127.0.0.1:{port}\"\napi_key = \"key-b\"\nmodels = [\"glm-5.4\", \"glm-5.3-flash\"]\n");
        std::fs::write(dir.join("gateway.toml"), another_account).unwrap();
        assert_eq!(crate::probe::sweep(app.clone()).await, 0, "the provider is gone from the configuration: nothing is sent");
        assert!(seen.lock().unwrap().is_empty());
        assert!(app.marks.standing(ROUTE).is_none(), "and the mark is dropped");
        assert!(app.marks.standing_marks().is_empty());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_probe_belongs_to_no_task_and_leaves_one_row() {
        let seen: Seen = Default::default();
        let (port, _arrived) = scripted_provider(script(&[Reply::json(429, QUOTA), Reply::json(429, QUOTA), Reply::json(200, ANSWERED)], &seen)).await;
        let (dir, app, plain) = gateway("probe-row", &one_provider(port));
        let recorded = 1_700_000_000;
        app.clock.set(recorded);
        for _ in 0..2 {
            assert_eq!(ask(&app, &plain, ROUTE).await.0, StatusCode::TOO_MANY_REQUESTS);
        }
        let token = crate::db::lookup_token(&app.db, &plain).unwrap().expect("the caller's token");
        app.clock.set(recorded + crate::marks::MARK_SECONDS);
        assert_eq!(crate::probe::sweep(app.clone()).await, 1);

        let rows = usage_details(&app);
        assert_eq!(rows.len(), 3, "the caller's two calls and the probe leave one row each");
        let (caller, probe) = (&rows[0], &rows[2]);
        assert_eq!(
            (caller.provider.as_str(), caller.model.as_str(), caller.requested_model.as_str(), caller.path.as_str()),
            ("zai-a", "glm-5.4", ROUTE, "/v1/chat/completions")
        );
        assert_eq!((probe.provider.as_str(), probe.model.as_str(), probe.requested_model.as_str()), ("zai-a", "glm-5.4", ROUTE), "named as a real call's row on that route is: the source beside the model's name");
        assert_eq!((probe.class.as_str(), caller.class.as_str()), ("succeeded", "quota"));
        assert_eq!((probe.path.as_str(), probe.status, probe.usage_source.as_str(), probe.note.as_deref()), ("probe", 200, "none", Some("probe: answered")));
        assert_eq!(crate::db::usage_for_task(&app.db, TASK).unwrap().requests, 2, "usage_for_task on the caller's task still returns exactly the caller's calls");
        assert_eq!(crate::db::usage_for_token(&app.db, &token.id).unwrap().requests, 2);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn the_catalogue_reports_the_mark_and_no_reset_time() {
        let seen: Seen = Default::default();
        let a = scripted_provider(script(&[Reply::json(429, QUOTA), Reply::json(429, QUOTA), Reply::json(200, ANSWERED)], &seen)).await.0;
        let b = provider(200, ANSWERED, Default::default()).await;
        let (dir, app, plain) = gateway("catalogue-mark", &two_accounts(a, b));
        let recorded = 1_700_000_000;
        app.clock.set(recorded);
        for _ in 0..2 {
            assert_eq!(ask(&app, &plain, ROUTE).await.0, StatusCode::TOO_MANY_REQUESTS);
        }
        let list = catalogue(&app, &plain).await;
        assert_eq!(entry(&list, ROUTE)["exhausted_until"], recorded + crate::marks::MARK_SECONDS, "the mark's until, on a route marked with a text that states a reset time");
        assert!(entry(&list, "zai-b/glm-5.4").get("exhausted_until").is_none(), "the route that answered is not marked");
        assert!(entry(&list, "glm-5.4").get("exhausted_until").is_none(), "the mark is never on the model: one source of the bare name still serves");
        states_no_reset_time(&list.to_string());
        let mut stripped = list.clone();
        for model in stripped["data"].as_array_mut().unwrap() {
            model.as_object_mut().unwrap().remove("exhausted_until");
        }
        let snap = app.cfg.snapshot();
        assert_eq!(stripped, models_json(&snap.cfg, &no_marks()), "nothing else in the catalogue changes");

        app.clock.set(recorded + 3_600);
        let list = catalogue(&app, &plain).await;
        assert_eq!(entry(&list, ROUTE)["exhausted_until"], recorded + crate::marks::MARK_SECONDS, "a lapsed mark is still reported, at its own until");
        assert_eq!(crate::probe::sweep(app.clone()).await, 1);
        let list = catalogue(&app, &plain).await;
        assert!(entry(&list, ROUTE).get("exhausted_until").is_none(), "the probe answered: the mark is gone, and so is the field");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_429_marks_its_own_route_and_never_the_model_or_the_other_account() {
        let a_seen: Seen = Default::default();
        let a = provider(429, QUOTA, a_seen.clone()).await;
        let b = provider(200, ANSWERED, Default::default()).await;
        let c = provider(429, THROTTLED, Default::default()).await;
        let (dir, app, plain) = gateway("marks", &three_accounts(a, b, c));
        let recorded = 1_700_000_000;
        app.clock.set(recorded);
        for _ in 0..2 {
            assert_eq!(ask(&app, &plain, ROUTE).await.0, StatusCode::TOO_MANY_REQUESTS, "the provider's 429 reaches the caller");
        }
        for _ in 0..2 {
            assert_eq!(ask(&app, &plain, "zai-c/glm-5.4").await.0, StatusCode::TOO_MANY_REQUESTS);
        }
        assert_eq!(ask(&app, &plain, "zai-b/glm-5.4").await.0, StatusCode::OK);
        let (status, body) = ask(&app, &plain, ROUTE).await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "the marked route is refused again: {body}");
        assert_eq!(requests(&a_seen), 2, "the two calls; no blind retry, and the refusal reaches no upstream");

        let mark = crate::marks::Mark::starting_at(recorded);
        assert_eq!(app.marks.standing(ROUTE), Some(mark), "the mark is on the route that answered 429 twice");
        assert_eq!(app.marks.standing("zai-c/glm-5.4"), Some(mark), "a 429 that states no reset time marks the route just the same");
        assert!(app.marks.standing("zai-b/glm-5.4").is_none(), "the route that answered is not marked");
        assert!(app.marks.standing("glm-5.4").is_none(), "the mark is never on the model");

        let list = catalogue(&app, &plain).await;
        assert_eq!(entry(&list, ROUTE)["exhausted_until"], recorded + crate::marks::MARK_SECONDS, "on that route only");
        assert_eq!(entry(&list, "zai-c/glm-5.4")["exhausted_until"], recorded + crate::marks::MARK_SECONDS);
        assert!(entry(&list, "zai-b/glm-5.4").get("exhausted_until").is_none());
        assert!(entry(&list, "glm-5.4").get("exhausted_until").is_none(), "the mark is never on the model: one source still serves it");
        states_no_reset_time(&list.to_string());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn the_catalogue_lists_every_source_of_a_bare_name_and_marks_it_only_when_all_are_marked() {
        let a = provider(429, QUOTA, Default::default()).await;
        let b = provider(429, QUOTA_B, Default::default()).await;
        let (dir, app, plain) = gateway("catalogue-bare", &two_accounts(a, b));
        let list = catalogue(&app, &plain).await;
        assert_eq!(entry(&list, "glm-5.4")["resolves_to"], serde_json::json!(["zai-a/glm-5.4", "zai-b/glm-5.4"]), "every declaring source's route name, in configuration order");
        assert_eq!(entry(&list, "glm-5.3-flash")["resolves_to"], serde_json::json!(["zai-a/glm-5.3-flash"]), "one declarer: one route");
        assert_eq!(entry(&list, "glm-5.4")["max_output_tokens"], 131072, "the other facts stay those of the first source");
        assert!(entry(&list, "glm-5.4").get("exhausted_until").is_none());

        let recorded = 1_700_000_000;
        app.clock.set(recorded);
        for _ in 0..2 {
            assert_eq!(ask(&app, &plain, ROUTE).await.0, StatusCode::TOO_MANY_REQUESTS);
        }
        let list = catalogue(&app, &plain).await;
        assert_eq!(entry(&list, ROUTE)["exhausted_until"], recorded + crate::marks::MARK_SECONDS, "the marked route shows its until");
        assert!(entry(&list, "zai-b/glm-5.4").get("exhausted_until").is_none());
        assert!(entry(&list, "glm-5.4").get("exhausted_until").is_none(), "one marked source of two leaves the bare name unmarked: a call still has a source");
        assert_eq!(entry(&list, "glm-5.4")["resolves_to"], serde_json::json!(["zai-a/glm-5.4", "zai-b/glm-5.4"]), "and its sources are still every one");

        let later = recorded + 20;
        app.clock.set(later);
        for _ in 0..2 {
            assert_eq!(ask(&app, &plain, "zai-b/glm-5.4").await.0, StatusCode::TOO_MANY_REQUESTS);
        }
        let list = catalogue(&app, &plain).await;
        assert_eq!(entry(&list, "glm-5.4")["exhausted_until"], recorded + crate::marks::MARK_SECONDS, "every source marked: the bare entry carries the earliest until among them");
        assert_eq!(entry(&list, "zai-b/glm-5.4")["exhausted_until"], later + crate::marks::MARK_SECONDS);
        states_no_reset_time(&list.to_string());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[derive(Clone, Copy)]
    enum Upstream {
        Silent,
        Quota,
        Trickle,
        Normal,
        Prose,
        ProseReset,
    }

    async fn streamed(State(kind): State<Upstream>) -> Response {
        let stream: BodyStream = match kind {
            Upstream::Silent => Box::pin(futures::stream::pending::<Result<Bytes, std::io::Error>>()),
            Upstream::Quota => Box::pin(
                futures::stream::once(async {
                    Ok::<Bytes, std::io::Error>(Bytes::from_static(
                        b"data: {\"error\":{\"code\":\"1308\",\"message\":\"Usage limit reached for 5 hour. Your limit will reset at 2999-01-01 00:00:00\"}}\n\n",
                    ))
                })
                .chain(futures::stream::pending::<Result<Bytes, std::io::Error>>()),
            ),
            Upstream::Trickle => Box::pin(futures::stream::unfold(0u32, |i| async move {
                if i >= 5 {
                    return None;
                }
                tokio::time::sleep(Duration::from_millis(250)).await;
                let chunk = if i == 4 {
                    "data: [DONE]\n\n"
                } else {
                    "data: {\"choices\":[{\"delta\":{\"content\":\"x\"},\"finish_reason\":null}]}\n\n"
                };
                Some((Ok::<Bytes, std::io::Error>(Bytes::from(chunk)), i + 1))
            })),
            Upstream::Normal => Box::pin(futures::stream::once(async {
                Ok::<Bytes, std::io::Error>(Bytes::from_static(
                    b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2,\"total_tokens\":5}}\n\ndata: [DONE]\n\n",
                ))
            })),
            Upstream::Prose => Box::pin(
                futures::stream::once(async {
                    Ok::<Bytes, std::io::Error>(Bytes::from_static(
                        b"data: {\"choices\":[{\"delta\":{\"content\":\"the rate limit for this key is documented; reset at 1999-01-01 00:00:00 per the README\"},\"finish_reason\":null}]}\n\n",
                    ))
                })
                .chain(futures::stream::pending::<Result<Bytes, std::io::Error>>()),
            ),
            Upstream::ProseReset => Box::pin(
                futures::stream::once(async {
                    Ok::<Bytes, std::io::Error>(Bytes::from_static(
                        b"data: {\"choices\":[{\"delta\":{\"content\":\"the cache is reset at 2999-01-01 00:00:00\"},\"finish_reason\":null}]}\n\n",
                    ))
                })
                .chain(futures::stream::pending::<Result<Bytes, std::io::Error>>()),
            ),
        };
        Response::builder().status(StatusCode::OK).header(header::CONTENT_TYPE, "text/event-stream").body(Body::from_stream(stream)).unwrap()
    }

    async fn stream_provider(kind: Upstream) -> u16 {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let app = axum::Router::new().route("/chat/completions", axum::routing::post(streamed)).with_state(kind);
            axum::serve(listener, app).await.unwrap();
        });
        port
    }

    fn stream_gateway(tag: &str, port: u16, idle_s: u64) -> (std::path::PathBuf, Arc<crate::App>, String) {
        let text = format!(
            "listen_proxy = \"127.0.0.1:8793\"\nlisten_admin = \"127.0.0.1:8794\"\n\n[[provider]]\nname = \"zai-a\"\nbase_url = \"http://127.0.0.1:{port}\"\napi_key = \"key-a\"\nmodels = [\"glm-5.4\"]\nidle_timeout_s = {idle_s}\n"
        );
        gateway(tag, &text)
    }

    async fn call_text(app: &Arc<crate::App>, plain: &str, body: &str) -> (StatusCode, String) {
        let (status, text, cut) = call_text_until_error(app, plain, body).await;
        assert!(!cut, "the body stream ended without an error");
        (status, text)
    }

    async fn call_text_until_error(app: &Arc<crate::App>, plain: &str, body: &str) -> (StatusCode, String, bool) {
        let req = axum::http::Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header(header::AUTHORIZATION, format!("Bearer {plain}"))
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_owned()))
            .unwrap();
        let resp = proxy(State(app.clone()), req).await;
        let status = resp.status();
        let mut stream = resp.into_body().into_data_stream();
        let mut bytes = Vec::new();
        while let Some(item) = stream.next().await {
            match item {
                Ok(chunk) => bytes.extend_from_slice(&chunk),
                Err(_) => return (status, String::from_utf8_lossy(&bytes).into_owned(), true),
            }
        }
        (status, String::from_utf8_lossy(&bytes).into_owned(), false)
    }

    const ASK: &str = r#"{"model":"zai-a/glm-5.4","stream":true,"messages":[{"role":"user","content":"hi"}]}"#;

    fn gateway_frame(body: &str) -> &str {
        body.trim_end().rsplit_once("data: ").map_or(body, |(_, frame)| frame)
    }

    fn marked_for_three_minutes(app: &Arc<crate::App>, recorded: i64) {
        assert_eq!(app.marks.standing(ROUTE), Some(crate::marks::Mark::starting_at(recorded)), "the mark lasts three minutes from the moment it was recorded");
    }

    #[tokio::test]
    async fn a_stream_whose_head_is_a_refusal_moves_and_the_caller_sees_only_the_serving_streams_frames() {
        let a_seen: Seen = Default::default();
        let (a, _a_arrived) = scripted_provider(script(&[Reply::stream(QUOTA_FRAME, Tail::Silence)], &a_seen)).await;
        let b_seen: Seen = Default::default();
        let (b, _b_arrived) = scripted_provider(script(&[Reply::stream(NORMAL_FRAMES, Tail::End)], &b_seen)).await;
        let idle_s = 4;
        let (dir, app, plain) = gateway("stream-move", &two_streams(a, b, idle_s));
        let started = Instant::now();
        let (status, body) = call_text(&app, &plain, BARE_ASK).await;
        let took = started.elapsed();
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, NORMAL_FRAMES, "the caller's body is exactly b's frames, and nothing of a's");
        assert!(took < Duration::from_secs(idle_s / 2), "the call moved at once and took {took:?}: well inside the idle deadline of {idle_s} s");
        assert_eq!((requests(&a_seen), requests(&b_seen)), (1, 1));
        let rows = usage_details(&app);
        assert_eq!(rows.len(), 1, "one call, one row");
        assert_eq!((rows[0].provider.as_str(), rows[0].model.as_str(), rows[0].status, rows[0].class.as_str()), ("zai-b", "glm-5.4", 200, "succeeded"));
        assert_eq!((rows[0].moves_as()[0]["from"].as_str(), rows[0].moves_as()[0]["status"].as_i64()), (Some("zai-a/glm-5.4"), Some(429)), "the status the caller would have seen, for a refusal frame inside a 200 stream");
        assert_eq!(app.marks.failures_in_window(ROUTE), 1, "a's answer is counted once");
        assert!(app.marks.standing(ROUTE).is_none());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_stream_that_started_serving_never_moves() {
        let a_seen: Seen = Default::default();
        let (a, _a_arrived) = scripted_provider(script(&[Reply::stream(CONTENT_THEN_ERROR_FRAMES, Tail::Silence)], &a_seen)).await;
        let b_seen: Seen = Default::default();
        let (b, _b_arrived) = scripted_provider(script(&[Reply::stream(NORMAL_FRAMES, Tail::End)], &b_seen)).await;
        let (dir, app, plain) = gateway("stream-started", &two_streams(a, b, 1));
        let recorded = 1_700_000_000;
        app.clock.set(recorded);
        let (status, body, cut) = call_text_until_error(&app, &plain, BARE_ASK).await;
        assert_eq!(status, StatusCode::OK, "the stream was a 200 and stays one");
        assert!(cut, "the idle deadline closes the body with a stream error, not a clean EOF");
        assert!(body.starts_with(CONTENT_THEN_ERROR_FRAMES), "the caller gets the frames as before: {body}");
        assert!(body.contains("idle timeout") && body.contains(ROUTE) && body.contains("1 s"), "the idle deadline ends the stream as before: {body}");
        assert!(b_seen.lock().unwrap().is_empty(), "never moves: the second source receives nothing");
        assert_eq!(requests(&a_seen), 1);
        assert!(app.marks.standing(ROUTE).is_none(), "the route is neither counted nor marked");
        assert_eq!(app.marks.failures_in_window(ROUTE), 0);
        let rows = usage_details(&app);
        assert_eq!(rows.len(), 1);
        assert_eq!((rows[0].status, rows[0].class.as_str()), (504, "timed out"), "the idle deadline is a failure, as before");
        assert!(rows[0].note.as_deref().is_some_and(|note| note.contains("idle timeout")), "{:?}", rows[0].note);
        assert!(rows[0].longest_silence_ms.is_some_and(|ms| ms >= 900), "the silence that ended the stream is the longest: {:?}", rows[0].longest_silence_ms);
        let _ = std::fs::remove_dir_all(dir);
    }

    async fn a_frame_at_the_head_is_heard_and_never_moved(frame: &'static str, tag: &str, class: &'static str) {
        let a_seen: Seen = Default::default();
        let (a, _a_arrived) = scripted_provider(script(&[Reply::stream(frame, Tail::Silence)], &a_seen)).await;
        let b_seen: Seen = Default::default();
        let (b, _b_arrived) = scripted_provider(script(&[Reply::stream(NORMAL_FRAMES, Tail::End)], &b_seen)).await;
        let idle_s = 3;
        let (dir, app, plain) = gateway(tag, &two_streams(a, b, idle_s));
        let started = Instant::now();
        let (status, body) = call_text(&app, &plain, BARE_ASK).await;
        let took = started.elapsed();
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, frame, "the caller receives that frame, and the response ends right after it");
        assert!(took < Duration::from_secs(idle_s / 2), "the caller is not held until the idle deadline: {took:?}");
        assert!(b_seen.lock().unwrap().is_empty(), "never moves: the second source receives nothing");
        assert_eq!(requests(&a_seen), 1);
        assert!(app.marks.standing(ROUTE).is_none(), "not counted");
        assert_eq!(app.marks.failures_in_window(ROUTE), 0);
        let rows = usage_details(&app);
        assert_eq!(rows.len(), 1);
        assert_eq!((rows[0].status, rows[0].requested_model.as_str()), (200, "glm-5.4"));
        assert_eq!((rows[0].provider.as_str(), rows[0].model.as_str(), rows[0].route().as_str()), ("zai-a", "glm-5.4", ROUTE), "the row names the source that answered, whatever name the caller used");
        assert_eq!(rows[0].class, class, "the frame's class is the call's");
        assert!(rows[0].note.as_deref().is_some_and(|note| note.starts_with("upstream error:")), "{:?}", rows[0].note);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn an_authentication_frame_at_the_head_of_a_stream_is_heard_and_never_moved() {
        a_frame_at_the_head_is_heard_and_never_moved(AUTH_FRAME, "stream-auth-frame", "authentication").await;
    }

    #[tokio::test]
    async fn an_invalid_request_frame_at_the_head_of_a_stream_is_heard_and_never_moved() {
        a_frame_at_the_head_is_heard_and_never_moved(INVALID_REQUEST_FRAME, "stream-invalid-frame", "bad request").await;
    }

    #[tokio::test]
    async fn a_refusal_at_the_head_of_a_stream_with_no_source_left_is_one_429_answer() {
        let a_seen: Seen = Default::default();
        let (port, _arrived) = scripted_provider(script(&[Reply::stream(QUOTA_FRAME, Tail::Silence)], &a_seen)).await;
        let (dir, app, plain) = stream_gateway("stream-refused-alone", port, 3);
        let started = Instant::now();
        let (status, body) = call_text(&app, &plain, ASK).await;
        let took = started.elapsed();
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{body}");
        assert_eq!(parsed(&body), parsed(QUOTA), "one JSON answer with the provider's error payload as its body, instead of a 200 stream held open until the idle deadline");
        assert!(took < Duration::from_millis(1500), "at once: {took:?}");
        assert_eq!(requests(&a_seen), 1);
        let rows = usage_details(&app);
        assert_eq!(rows.len(), 1);
        assert_eq!((rows[0].status, rows[0].class.as_str()), (429, "quota"), "the row's status is 429 and its class quota");
        assert_eq!((rows[0].requested_model.as_str(), rows[0].provider.as_str(), rows[0].model.as_str()), (ROUTE, "zai-a", "glm-5.4"), "and it names the source that answered");
        assert!(rows[0].moves_as().is_empty(), "the call never left its one source, so it records no move: {}", rows[0].moves);
        assert_eq!(app.marks.failures_in_window(ROUTE), 1, "one failure is counted");
        assert!(app.marks.standing(ROUTE).is_none(), "and one failure marks nothing");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn headers_then_silence_ends_the_stream_at_the_idle_deadline_and_records_the_failure() {
        let port = stream_provider(Upstream::Silent).await;
        let (dir, app, plain) = stream_gateway("idle-silent", port, 1);
        let recorded = 1_700_000_000;
        app.clock.set(recorded);
        let started = Instant::now();
        let (status, body) = call_text(&app, &plain, ASK).await;
        assert!(started.elapsed() >= Duration::from_secs(1), "the gateway waited the idle deadline of 1 s");
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "the source never served this call: one answer instead of a 200 held open: {body}");
        let message = gateway_message(&body);
        assert!(message.contains("idle deadline") && message.contains(ROUTE) && message.contains("1 s") && message.contains("provider quota"), "{message}");
        states_no_reset_time(&body);
        let rows = usage_details(&app);
        assert_eq!(rows.len(), 1, "one request, one row");
        assert_eq!((rows[0].status, rows[0].class.as_str()), (429, "quota"), "the row's status is 429: cannot serve");
        assert_eq!(rows[0].usage_source, "none");
        let note = rows[0].note.clone().expect("the failure names what happened");
        assert!(note.contains("idle timeout") && note.contains(ROUTE) && note.contains("1 s"), "{note}");
        states_no_reset_time(&note);
        assert_eq!(rows[0].route(), ROUTE);
        assert_eq!(app.marks.failures_in_window(ROUTE), 1, "the provider never served this call: one failure is counted");
        assert!(app.marks.standing(ROUTE).is_none(), "and one failure marks nothing");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_second_request_to_a_marked_route_is_refused_with_the_mark_reason() {
        let port = stream_provider(Upstream::Silent).await;
        let (dir, app, plain) = stream_gateway("idle-marked", port, 1);
        for _ in 0..2 {
            let (status, body) = call_text(&app, &plain, ASK).await;
            assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{body}");
        }
        assert!(app.marks.standing(ROUTE).is_some(), "two calls the source never served mark it");
        let started = Instant::now();
        let (status, body) = call_text(&app, &plain, ASK).await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{body}");
        assert!(body.contains(ROUTE) && body.contains("provider quota"), "{body}");
        states_no_reset_time(&body);
        assert!(!body.contains("idle timeout"), "the marked route is refused before it can hang again: {body}");
        assert!(started.elapsed() < Duration::from_millis(900), "and at once: {:?}", started.elapsed());
        assert_eq!(usage_details(&app).len(), 2, "a refused request never reaches the upstream or records a row");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_quota_body_before_silence_is_classified_and_marks_the_route_for_three_minutes() {
        let port = stream_provider(Upstream::Quota).await;
        let (dir, app, plain) = stream_gateway("idle-quota", port, 1);
        let recorded = 1_700_000_000;
        app.clock.set(recorded);
        for _ in 0..2 {
            let started = Instant::now();
            let (status, body) = call_text(&app, &plain, ASK).await;
            assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{body}");
            assert_eq!(parsed(&body), parsed(QUOTA), "the provider's error payload is the body of one JSON answer, not a 200 stream held open until the idle deadline");
            assert!(started.elapsed() < Duration::from_millis(900), "classified when the frame arrives, not at the idle deadline: {:?}", started.elapsed());
        }
        marked_for_three_minutes(&app, recorded);
        assert_eq!(app.marks.standing(ROUTE).unwrap().until, recorded + crate::marks::MARK_SECONDS, "a reset stated in the year 2999 does not lengthen the mark");
        let rows = usage_details(&app);
        assert_eq!((rows.len(), rows[0].status, rows[0].class.as_str()), (2, 429, "quota"));
        let note = rows[0].note.clone().unwrap();
        assert!(note.starts_with("upstream error: Usage limit reached"), "the row keeps the provider's words as the provider's: {note}");
        let (status, body) = call_text(&app, &plain, ASK).await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
        assert!(body.contains("provider quota"), "{body}");
        states_no_reset_time(&body);
        let list = catalogue(&app, &plain).await;
        assert_eq!(entry(&list, ROUTE)["exhausted_until"], recorded + crate::marks::MARK_SECONDS);
        states_no_reset_time(&list.to_string());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_stream_that_trickles_bytes_is_not_ended_by_the_idle_deadline() {
        let port = stream_provider(Upstream::Trickle).await;
        let (dir, app, plain) = stream_gateway("idle-trickle", port, 1);
        let (status, body) = call_text(&app, &plain, ASK).await;
        assert_eq!(status, StatusCode::OK);
        assert!(!body.contains("idle timeout"), "each byte refreshed the deadline: {body}");
        assert!(body.contains("[DONE]"), "the whole stream reached the caller: {body}");
        let rows = usage_details(&app);
        assert_eq!((rows[0].status, rows[0].class.as_str(), rows[0].stream), (200, "succeeded", true));
        assert!(rows[0].note.as_deref().is_none_or(|note| !note.contains("idle timeout")));
        assert!(rows[0].longest_silence_ms.is_some_and(|ms| ms < 1000), "five chunks 250 ms apart: no silence reached the deadline: {:?}", rows[0].longest_silence_ms);
        assert!(app.marks.standing(ROUTE).is_none());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_normal_stream_is_untouched() {
        let port = stream_provider(Upstream::Normal).await;
        let (dir, app, plain) = stream_gateway("idle-normal", port, 1);
        let (status, body) = call_text(&app, &plain, ASK).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2,\"total_tokens\":5}}\n\ndata: [DONE]\n\n");
        let rows = usage_details(&app);
        assert_eq!((rows[0].status, rows[0].class.as_str(), rows[0].stream), (200, "succeeded", true));
        assert_eq!(rows[0].usage_source, "provider");
        assert_eq!((rows[0].prompt, rows[0].completion), (Some(3), Some(2)));
        assert_eq!(rows[0].longest_silence_ms, Some(0), "one moment of bytes: no silence between two");
        assert!(rows[0].first_byte_ms.is_some_and(|ms| ms <= rows[0].latency_ms));
        assert!(app.marks.standing(ROUTE).is_none());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn the_models_own_text_about_rate_limits_is_not_a_quota_classification() {
        let port = stream_provider(Upstream::Prose).await;
        let (dir, app, plain) = stream_gateway("idle-prose", port, 1);
        let recorded = 1_700_000_000;
        app.clock.set(recorded);
        let (status, body, cut) = call_text_until_error(&app, &plain, ASK).await;
        assert_eq!(status, StatusCode::OK);
        assert!(cut, "the idle deadline closes the body with a stream error");
        assert!(!body.contains("provider_quota"), "the model's own words are not the provider's error payload: {body}");
        assert!(body.contains("transport_timeout") && body.contains("no bytes arrived"), "{body}");
        states_no_reset_time(gateway_frame(&body));
        let rows = usage_details(&app);
        assert_eq!((rows[0].status, rows[0].class.as_str()), (504, "timed out"));
        let note = rows[0].note.clone().expect("the failure names what happened");
        assert!(note.contains("transport timeout") && note.contains("idle timeout"), "{note}");
        assert!(!note.contains("provider_quota"), "{note}");
        states_no_reset_time(&note);
        assert_eq!(app.marks.failures_in_window(ROUTE), 0, "a content frame classifies nothing: the quiet route is not counted");
        assert!(app.marks.standing(ROUTE).is_none(), "and so it is not marked");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_reset_time_the_model_printed_does_not_lengthen_the_mark() {
        let port = stream_provider(Upstream::ProseReset).await;
        let (dir, app, plain) = stream_gateway("idle-prose-reset", port, 1);
        let recorded = 1_700_000_000;
        app.clock.set(recorded);
        let (status, body, cut) = call_text_until_error(&app, &plain, ASK).await;
        assert_eq!(status, StatusCode::OK);
        assert!(cut, "the idle deadline closes the body with a stream error");
        assert!(body.contains("the cache is reset at 2999-01-01 00:00:00"), "the model's own sentence reached the caller untouched: {body}");
        assert!(body.contains("transport_timeout") && body.contains("idle timeout"), "the idle deadline ended the stream as before: {body}");
        assert_eq!(app.marks.failures_in_window(ROUTE), 0, "a stream that started serving is never counted");
        assert!(app.marks.standing(ROUTE).is_none(), "so the quiet route is not marked at all");
        assert_ne!(app.marks.standing(ROUTE).map(|mark| mark.until), Some(32_472_144_000), "the route is not disabled until the year 2999 on the strength of the model's sentence");
        let rows = usage_details(&app);
        assert_eq!((rows[0].status, rows[0].class.as_str()), (504, "timed out"));
        let list = catalogue(&app, &plain).await;
        assert!(entry(&list, ROUTE).get("exhausted_until").is_none(), "no mark, so no time is stated anywhere");
        states_no_reset_time(&list.to_string());
        let (status, _, cut) = call_text_until_error(&app, &plain, ASK).await;
        assert_eq!(status, StatusCode::OK, "the next call reaches the source: nothing was marked");
        assert!(cut, "the unmarked route's next call is still answered by its own stream");
        let _ = std::fs::remove_dir_all(dir);
    }

    fn two_accounts_two_models(a: u16, b: u16) -> String {
        let account = |name: &str, port: u16| format!("\n[[provider]]\nname = \"{name}\"\nbase_url = \"http://127.0.0.1:{port}\"\napi_key = \"key-{name}\"\nmodels = [\"glm-5.4\", \"glm-5.3-flash\"]\n");
        format!("listen_proxy = \"127.0.0.1:8793\"\nlisten_admin = \"127.0.0.1:8794\"\n{}{}", account("zai-a", a), account("zai-b", b))
    }

    async fn timed_stream(gaps: Vec<Duration>) -> u16 {
        const FRAMES: [&str; 4] = [
            "data: {\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":null}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"b\"},\"finish_reason\":null}]}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2,\"total_tokens\":5}}\n\n",
            "data: [DONE]\n\n",
        ];
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let app = axum::Router::new().route(
                "/chat/completions",
                axum::routing::post(move || {
                    let gaps = gaps.clone();
                    async move {
                        let stream = futures::stream::unfold(0usize, move |nth| {
                            let gaps = gaps.clone();
                            async move {
                                if nth >= FRAMES.len() {
                                    return None;
                                }
                                if nth > 0 {
                                    tokio::time::sleep(gaps[nth - 1]).await;
                                }
                                Some((Ok::<Bytes, std::io::Error>(Bytes::from_static(FRAMES[nth].as_bytes())), nth + 1))
                            }
                        });
                        Response::builder().status(StatusCode::OK).header(header::CONTENT_TYPE, "text/event-stream").body(Body::from_stream(stream)).unwrap()
                    }
                }),
            );
            axum::serve(listener, app).await.unwrap();
        });
        port
    }

    #[tokio::test]
    async fn a_call_leaves_exactly_one_row_naming_its_source_and_class() {
        let a = provider(200, ANSWERED, Default::default()).await;
        let b = provider(200, ANSWERED_B, Default::default()).await;
        let (dir, app, plain) = gateway("one-row", &two_accounts(a, b));
        assert_eq!(ask(&app, &plain, "glm-5.4").await.0, StatusCode::OK);
        assert_eq!(usage_details(&app).len(), 1, "one call, one row");
        assert_eq!(ask(&app, &plain, "zai-a/glm-5.4").await.0, StatusCode::OK);
        assert_eq!(ask(&app, &plain, "zai-b/glm-5.4").await.0, StatusCode::OK);
        let rows = usage_details(&app);
        assert_eq!(rows.len(), 3, "one row per call, and no other");
        assert_eq!(rows[0].route(), "zai-a/glm-5.4", "a bare name: the row names the source that answered");
        assert_eq!(rows[0].requested_model, "glm-5.4", "and the model as the caller named it");
        assert_eq!(rows[1].route(), "zai-a/glm-5.4");
        assert_eq!(rows[1].requested_model, "zai-a/glm-5.4");
        assert_eq!(rows[2].route(), "zai-b/glm-5.4", "a pinned name: its one source");
        assert_eq!(rows[2].requested_model, "zai-b/glm-5.4");
        for row in &rows {
            assert_eq!((row.model.as_str(), row.status, row.class.as_str(), row.path.as_str(), row.stream), ("glm-5.4", 200, "succeeded", "/v1/chat/completions", false), "the model's name beside its source, the class of a 2xx answer: {row:?}");
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_call_ends_in_one_of_seven_classes() {
        enum Ending {
            Answer(u16, &'static str),
            StreamThenSilence,
            ClosedPort,
        }
        let cases = [
            ("succeeded", Ending::Answer(200, ANSWERED), (200, 200)),
            ("quota", Ending::Answer(429, QUOTA), (429, 429)),
            ("authentication", Ending::Answer(401, UNAUTHORIZED), (401, 401)),
            ("bad request", Ending::Answer(400, BAD_REQUEST), (400, 400)),
            ("server error", Ending::Answer(500, SERVER_ERROR), (500, 500)),
            ("timed out", Ending::StreamThenSilence, (200, 504)),
            ("transport", Ending::ClosedPort, (502, 502)),
        ];
        for (class, ending, (answered, recorded)) in cases {
            let stream = matches!(ending, Ending::StreamThenSilence);
            let (dir, app, plain) = match ending {
                Ending::Answer(code, reply) => {
                    let a = provider(code, reply, Default::default()).await;
                    gateway("seven-classes", &one_provider(a))
                }
                Ending::StreamThenSilence => {
                    let (port, _arrived) = scripted_provider(script(&[Reply::stream(CONTENT_FRAME, Tail::Silence)], &Default::default())).await;
                    gateway("seven-classes", &format!("{}idle_timeout_s = 1\n", one_provider(port)))
                }
                Ending::ClosedPort => {
                    let port = closed_port().await;
                    gateway("seven-classes", &one_provider(port))
                }
            };
            let status = if stream {
                let (status, _, cut) = call_text_until_error(&app, &plain, ASK).await;
                assert!(cut, "the idle timeout closes a streaming body with an error");
                status
            } else {
                call(&app, &plain, "POST", "/v1/chat/completions", Some(PLAIN_ASK)).await.0
            };
            assert_eq!(status, StatusCode::from_u16(answered).unwrap(), "{class}");
            let rows = usage_details(&app);
            assert_eq!(rows.len(), 1, "{class}: one call, one row");
            assert_eq!((rows[0].class.as_str(), rows[0].status), (class, i64::from(recorded)), "{class}: the row's status is the one the caller was answered, or the failure the gateway recorded once the headers had already gone");
            assert_eq!((rows[0].route().as_str(), rows[0].requested_model.as_str(), rows[0].stream), (ROUTE, ROUTE, stream), "{class}");
            let _ = std::fs::remove_dir_all(dir);
        }
        let names: Vec<&str> = crate::db::CLASSES.iter().map(|class| class.name()).collect();
        assert_eq!(names, ["succeeded", "quota", "authentication", "bad request", "server error", "timed out", "transport"], "the names the code can write are exactly the seven");
    }

    #[tokio::test]
    async fn a_row_holds_the_timings_of_its_call() {
        let a = provider(200, ANSWERED, Default::default()).await;
        let (dir, app, plain) = gateway("timings", &one_provider(a));
        assert_eq!(ask(&app, &plain, ROUTE).await.0, StatusCode::OK);
        let rows = usage_details(&app);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].stream, false);
        assert!(rows[0].first_byte_ms.is_some_and(|ms| ms >= 0), "the first byte is timed: {:?}", rows[0].first_byte_ms);
        assert!(rows[0].latency_ms >= 0, "the whole time is timed: {}", rows[0].latency_ms);
        assert!(rows[0].first_byte_ms <= Some(rows[0].latency_ms), "the first byte came no later than the last: {:?} vs {}", rows[0].first_byte_ms, rows[0].latency_ms);
        assert_eq!(rows[0].longest_silence_ms, None, "a call that was not a stream has no silence");
        let _ = std::fs::remove_dir_all(dir);

        let port = timed_stream(vec![Duration::from_millis(300), Duration::from_millis(700), Duration::from_millis(0)]).await;
        let (dir, app, plain) = stream_gateway("timings-stream", port, 5);
        let (status, body) = call_text(&app, &plain, ASK).await;
        assert_eq!(status, StatusCode::OK);
        assert!(body.ends_with("data: [DONE]\n\n"), "the whole stream reached the caller: {body}");
        let rows = usage_details(&app);
        assert_eq!(rows.len(), 1);
        assert_eq!((rows[0].stream, rows[0].class.as_str()), (true, "succeeded"));
        let silence = rows[0].longest_silence_ms.unwrap_or_default();
        assert!((550..=1050).contains(&silence), "the longest interval between two moments the caller was sent bytes, 700 ms here, within a tolerance: {silence}");
        let first = rows[0].first_byte_ms.unwrap_or_default();
        assert!(first < rows[0].latency_ms, "the first byte is timed and came before the last: {first} vs {}", rows[0].latency_ms);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn no_row_holds_what_the_prompt_said() {
        const PROMPT: &str = "the prompt alone knows that the violet otter keeps seventy-one keys under the quay";
        let a_seen: Seen = Default::default();
        let (a, _a_arrived) = scripted_provider(script(&[Reply::json(429, QUOTA), Reply::json(400, BAD_REQUEST)], &a_seen)).await;
        let b_seen: Seen = Default::default();
        let (b, _b_arrived) = scripted_provider(script(&[Reply::json(200, ANSWERED), Reply::json(200, ANSWERED)], &b_seen)).await;
        let (dir, app, plain) = gateway("no-prompt", &two_accounts(a, b));
        let token = crate::db::lookup_token(&app.db, &plain).unwrap().unwrap();
        let base = admin_api(&app, &dir).await;
        for route in ["glm-5.4", "zai-a/glm-5.4", "glm-5.4"] {
            let (_, body) = call(&app, &plain, "POST", "/v1/chat/completions", Some(&format!(r#"{{"model":"{route}","messages":[{{"role":"user","content":"{PROMPT}"}}]}}"#))).await;
            assert!(!body.to_string().contains(PROMPT), "no answer carries the prompt back: {body}");
        }
        assert_eq!(a_seen.lock().unwrap()[0].1["messages"][0]["content"], PROMPT, "and the prompt did go upstream: it is only the row that keeps none of it");
        let rows = usage_details(&app);
        assert_eq!(rows.len(), 3);
        assert_eq!(rows.iter().map(|row| row.class.as_str()).collect::<Vec<_>>(), ["succeeded", "bad request", "succeeded"], "one moved and served by b, one refused by a, one served by b: the source the task keeps");
        let text_columns: Vec<String> = {
            let conn = app.db.lock();
            let mut st = conn.prepare("SELECT name FROM pragma_table_info('usage') WHERE type = 'TEXT'").unwrap();
            st.query_map([], |r| r.get(0)).unwrap().collect::<std::result::Result<Vec<_>, _>>().unwrap()
        };
        assert!(text_columns.contains(&"moves".to_owned()) && text_columns.contains(&"note".to_owned()), "{text_columns:?}");
        {
            let conn = app.db.lock();
            for column in &text_columns {
                let mut st = conn.prepare(&format!("SELECT {column} FROM usage")).unwrap();
                let values: Vec<Option<String>> = st.query_map([], |r| r.get(0)).unwrap().collect::<std::result::Result<_, _>>().unwrap();
                assert_eq!(values.len(), 3);
                for value in values.iter().flatten() {
                    assert!(!value.contains(PROMPT), "{column} holds the prompt: {value}");
                }
            }
        }
        let (status, calls) = admin_get(&base, &format!("/admin/tokens/{}/calls", token.id)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(calls["calls"].as_array().unwrap().len(), 3);
        assert!(!calls.to_string().contains(PROMPT), "GET /admin/tokens/{{id}}/calls carries no body of a request or an answer");
        let (_, usage) = admin_get(&base, &format!("/admin/tokens/{}/usage", token.id)).await;
        assert!(!usage.to_string().contains(PROMPT));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_call_made_with_a_token_that_says_its_bot_leaves_a_row_that_keeps_it() {
        let a_seen: Seen = Default::default();
        let a = provider(200, ANSWERED, a_seen).await;
        let b_seen: Seen = Default::default();
        let b = provider(200, ANSWERED, b_seen).await;
        let (dir, app, _task_token) = gateway("bot-row", &two_accounts(a, b));
        let base = admin_api(&app, &dir).await;
        let http = reqwest::Client::builder().no_proxy().build().unwrap();
        let resp = http.post(format!("{base}/admin/tokens")).json(&serde_json::json!({"task_id": "261214-bhA5", "project": "sandbar", "bot": "nightwatch"})).send().await.unwrap();
        assert_eq!(resp.status(), StatusCode::CREATED);
        let issued: Value = resp.json().await.unwrap();
        let id = issued["id"].as_str().unwrap();
        let plain = issued["token"].as_str().unwrap();

        let (status, _) = call(&app, plain, "POST", "/v1/chat/completions", Some(r#"{"model":"glm-5.4","messages":[{"role":"user","content":"hi"}]}"#)).await;
        assert_eq!(status, StatusCode::OK);

        let rows = crate::db::calls_for_token(&app.db, id).unwrap();
        assert_eq!(rows.len(), 1, "one call, one row");
        assert_eq!(rows[0].bot, "nightwatch", "the row keeps the bot its token named at issue");
        let (status, calls) = admin_get(&base, &format!("/admin/tokens/{id}/calls")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!((calls["bot"].as_str(), calls["calls"][0]["bot"].as_str()), (Some("nightwatch"), Some("nightwatch")), "{calls}");
        let (status, tokens) = admin_get(&base, "/admin/tokens").await;
        assert_eq!(status, StatusCode::OK);
        let bots: BTreeMap<&str, &str> = tokens["tokens"].as_array().unwrap().iter().map(|t| (t["task_id"].as_str().unwrap(), t["bot"].as_str().unwrap())).collect();
        assert_eq!(bots, BTreeMap::from([(TASK, ""), ("261214-bhA5", "nightwatch")]), "the token issued without a bot shows none: {tokens}");
        let (status, usage) = admin_get(&base, "/admin/reports/usage?by=bot&since=0&until=9999999999").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(usage["buckets"], serde_json::json!([{"key": "nightwatch", "calls": 1, "classes": {"succeeded": 1, "quota": 0, "authentication": 0, "bad request": 0, "server error": 0, "timed out": 0, "transport": 0}, "prompt_tokens": 3, "completion_tokens": 2, "cache_read_tokens": null, "cache_write_tokens": null, "total_tokens": 5, "uncached_tokens": null, "cache_hit": null, "moved_calls": 0, "moves": 0}]), "so the usage report cut by bot counts that call under its bot: {usage}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_moved_call_records_each_move_with_its_model_its_source_why_and_the_context_read_again() {
        const SERVED_BY_B: &str = r#"{"choices":[{"message":{"role":"assistant","content":"from b"}}],"usage":{"prompt_tokens":1234,"completion_tokens":40,"prompt_cache_hit_tokens":1000,"cache_creation_input_tokens":30,"total_tokens":1274}}"#;
        let a = provider(429, QUOTA, Default::default()).await;
        let b = provider(200, SERVED_BY_B, Default::default()).await;
        let (dir, app, plain) = gateway("move-record", &two_accounts(a, b));
        assert_eq!(ask(&app, &plain, "glm-5.4").await.0, StatusCode::OK);
        let rows = usage_details(&app);
        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        assert_eq!((row.provider.as_str(), row.model.as_str(), row.requested_model.as_str(), row.status, row.class.as_str()), ("zai-b", "glm-5.4", "glm-5.4", 200, "succeeded"), "the row names the source that served the call");
        let moves = row.moves_as();
        assert_eq!(moves.len(), 1, "exactly one move: {}", row.moves);
        assert_eq!(
            moves[0],
            serde_json::json!({"from": "zai-a/glm-5.4", "why": "quota", "status": 429, "answer_ms": moves[0]["answer_ms"], "context_tokens": 1234, "cached_tokens": 1000}),
            "which model's source it left, why, the status the caller would have seen, the context read again as b counted it, and the part b served from its own cache"
        );
        assert!(moves[0]["answer_ms"].as_i64().is_some_and(|ms| ms >= 0), "answer_ms is set: {}", moves[0]);
        assert_eq!((row.prompt, row.completion, row.cache_read, row.cache_write), (Some(1234), Some(40), Some(1000), Some(30)), "the serving source's usage is the row's");
        let _ = std::fs::remove_dir_all(dir);

        let a = provider(429, QUOTA, Default::default()).await;
        let c = provider(429, QUOTA_B, Default::default()).await;
        let (dir, app, plain) = gateway("move-record-fail", &two_accounts(a, c));
        assert_eq!(ask(&app, &plain, "glm-5.4").await.0, StatusCode::TOO_MANY_REQUESTS);
        let rows = usage_details(&app);
        assert_eq!(rows.len(), 1, "one row per call");
        let row = &rows[0];
        assert_eq!((row.route().as_str(), row.class.as_str()), ("zai-b/glm-5.4", "quota"), "the row names the source that ended the call, and how the call ended");
        let moves = row.moves_as();
        assert_eq!(moves.iter().map(|moved| moved["from"].as_str().unwrap()).collect::<Vec<_>>(), ["zai-a/glm-5.4"], "a call that fails on two sources records one move: the one source it left; the second ended the call and is no move: {}", row.moves);
        each_move_names_the_quota_answer_that_moved_the_call(&moves);
        let _ = std::fs::remove_dir_all(dir);

        let a = provider(429, QUOTA, Default::default()).await;
        let b = provider(429, QUOTA_B, Default::default()).await;
        let c = provider(429, QUOTA, Default::default()).await;
        let (dir, app, plain) = gateway("move-record-fail-three", &three_accounts(a, b, c));
        assert_eq!(ask(&app, &plain, "glm-5.4").await.0, StatusCode::TOO_MANY_REQUESTS);
        let rows = usage_details(&app);
        assert_eq!(rows.len(), 1, "one row per call");
        let row = &rows[0];
        assert_eq!((row.route().as_str(), row.class.as_str()), ("zai-c/glm-5.4", "quota"), "the row names the last source that answered, and how the call ended");
        let moves = row.moves_as();
        assert_eq!(moves.iter().map(|moved| moved["from"].as_str().unwrap()).collect::<Vec<_>>(), ["zai-a/glm-5.4", "zai-b/glm-5.4"], "a call that fails on three sources records two moves, the oldest first; the third ended the call and is no move: {}", row.moves);
        each_move_names_the_quota_answer_that_moved_the_call(&moves);
        let _ = std::fs::remove_dir_all(dir);
    }

    fn each_move_names_the_quota_answer_that_moved_the_call(moves: &[Value]) {
        for moved in moves {
            assert_eq!((moved["why"].as_str(), moved["status"].as_i64()), (Some("quota"), Some(429)), "{moved}");
            assert_eq!((moved["context_tokens"].clone(), moved["cached_tokens"].clone()), (Value::Null, Value::Null), "no source reported usage: {moved}");
            assert!(moved["answer_ms"].as_i64().is_some_and(|ms| ms >= 0), "{moved}");
        }
    }

    #[tokio::test]
    async fn a_rounds_totals_are_the_sum_of_its_rows() {
        const SERVED: &str = r#"{"choices":[{"message":{"role":"assistant","content":"hi"}}],"usage":{"prompt_tokens":1234,"completion_tokens":100,"prompt_cache_hit_tokens":1000,"cache_creation_input_tokens":50,"total_tokens":1334}}"#;
        const SERVED_AGAIN: &str = r#"{"choices":[{"message":{"role":"assistant","content":"hi"}}],"usage":{"prompt_tokens":500,"completion_tokens":20,"prompt_cache_hit_tokens":200,"cache_creation_input_tokens":10,"total_tokens":520}}"#;
        let a_seen: Seen = Default::default();
        let a = provider(429, QUOTA, a_seen.clone()).await;
        let b_seen: Seen = Default::default();
        let (b, _b_arrived) = scripted_provider(script(&[Reply::json(200, SERVED), Reply::json(400, BAD_REQUEST), Reply::json(200, SERVED_AGAIN)], &b_seen)).await;
        let (dir, app, plain) = gateway("round-totals", &two_accounts(a, b));
        let token = crate::db::lookup_token(&app.db, &plain).unwrap().unwrap();
        let base = admin_api(&app, &dir).await;
        assert_eq!(ask(&app, &plain, "glm-5.4").await.0, StatusCode::OK, "the first call moves a -> b and is served there");
        assert_eq!(ask(&app, &plain, "glm-5.4").await.0, StatusCode::BAD_REQUEST, "the second begins on b and is refused there");
        assert_eq!(ask(&app, &plain, "glm-5.4").await.0, StatusCode::OK);
        assert_eq!((requests(&a_seen), requests(&b_seen)), (1, 3), "a was asked once: the later calls began on b, the source the task keeps");
        let rows = usage_details(&app);
        assert_eq!(rows.len(), 3);
        assert_eq!(rows.iter().map(|row| row.class.as_str()).collect::<Vec<_>>(), ["succeeded", "bad request", "succeeded"]);
        assert_eq!((rows[0].route().as_str(), rows[0].prompt, rows[0].cache_read, rows[0].cache_write), ("zai-b/glm-5.4", Some(1234), Some(1000), Some(50)), "the moved call is counted once, with the serving source's tokens");
        let sum = |of: fn(&UsageRow) -> Option<i64>| rows.iter().filter_map(of).sum::<i64>();
        let (status, usage) = admin_get(&base, &format!("/admin/tokens/{}/usage", token.id)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(usage["requests"], 3);
        assert_eq!(usage["prompt_tokens"], sum(|row| row.prompt), "{usage}");
        assert_eq!(usage["completion_tokens"], sum(|row| row.completion));
        assert_eq!(usage["cache_read_tokens"], sum(|row| row.cache_read));
        assert_eq!(usage["cache_write_tokens"], sum(|row| row.cache_write), "cache writes are summed too");
        assert_eq!(usage["total_tokens"], sum(|row| row.total));
        assert_eq!(usage["requests_without_usage"], 1, "the 400 carried no usage");
        let cli = crate::usage_report(TASK, &crate::db::usage_for_task(&app.db, TASK).unwrap());
        for key in ["requests", "requests_without_usage", "prompt_tokens", "completion_tokens", "cache_read_tokens", "cache_write_tokens", "total_tokens"] {
            assert_eq!(cli[key], usage[key], "{key}: the CLI's usage answers the same sums for the task");
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_task_begins_on_the_source_it_last_used() {
        let a_seen: Seen = Default::default();
        let (a, _a_arrived) = scripted_provider(script(&[Reply::json(429, QUOTA), Reply::json(200, ANSWERED)], &a_seen)).await;
        let b_seen: Seen = Default::default();
        let (b, _b_arrived) = scripted_provider(script(&[Reply::json(200, ANSWERED_B), Reply::json(200, ANSWERED_B)], &b_seen)).await;
        let (dir, app, plain) = gateway("task-keeps-source", &two_accounts(a, b));
        assert_eq!(ask(&app, &plain, "glm-5.4").await, (StatusCode::OK, parsed(ANSWERED_B)), "the first call moved a -> b");
        assert!(app.marks.standing(ROUTE).is_none(), "one failure marks nothing: a is healthy throughout");
        assert_eq!(ask(&app, &plain, "glm-5.4").await, (StatusCode::OK, parsed(ANSWERED_B)), "the second call is answered by b");
        assert_eq!((requests(&a_seen), requests(&b_seen)), (1, 2), "and a received nothing for it");
        let (_other, other_plain) = crate::db::issue_token(&app.db, "another-task", "sandbar", 3600).unwrap();
        assert_eq!(ask(&app, &other_plain, "glm-5.4").await, (StatusCode::OK, parsed(ANSWERED)), "another task's call is answered by a, the first source in configuration order");
        assert_eq!((requests(&a_seen), requests(&b_seen)), (2, 2), "and b received nothing for another task's call");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_task_that_moved_stays_moved_until_it_ends() {
        let a_seen: Seen = Default::default();
        let (a, _a_arrived) = scripted_provider(script(&[Reply::json(429, QUOTA), Reply::json(200, ANSWERED)], &a_seen)).await;
        let b_seen: Seen = Default::default();
        let b = provider(200, ANSWERED_B, b_seen.clone()).await;
        let text = two_accounts(a, b);
        let dir = std::env::temp_dir().join(format!("sandbar-gateway-routes-stays-moved-{}", uuid::Uuid::new_v4()));
        let app = gateway_in(&dir, &text);
        let (first_token, plain) = crate::db::issue_token(&app.db, TASK, "sandbar", 3600).unwrap();
        assert_eq!(ask(&app, &plain, "glm-5.4").await.0, StatusCode::OK);
        for nth in 1..=5 {
            assert_eq!(ask(&app, &plain, "glm-5.4").await.1, parsed(ANSWERED_B), "call {nth}: the task begins on b");
        }
        assert_eq!((requests(&a_seen), requests(&b_seen)), (1, 6), "after many calls the task still begins on b, though a has been healthy all along");
        let (new_token, new_plain) = crate::db::issue_token(&app.db, TASK, "sandbar", 3600).unwrap();
        assert_ne!(new_token.id, first_token.id, "a new token");
        assert_eq!(ask(&app, &new_plain, "glm-5.4").await.1, parsed(ANSWERED_B));
        assert_eq!((requests(&a_seen), requests(&b_seen)), (1, 7), "for the same task_id, still beginning on b");

        let again = gateway_in(&dir, &text);
        assert_eq!(ask(&again, &new_plain, "glm-5.4").await.1, parsed(ANSWERED_B), "a gateway opened again on the same database file: the token is known and b still answers");
        assert_eq!((requests(&a_seen), requests(&b_seen)), (1, 8), "the memory is in the rows");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_round_begins_on_the_source_that_is_healthy_and_was_last_used_in_that_order() {
        let a_seen: Seen = Default::default();
        let (a, _a_arrived) = scripted_provider(script(&[Reply::json(429, QUOTA), Reply::json(200, ANSWERED), Reply::json(200, ANSWERED)], &a_seen)).await;
        let b_seen: Seen = Default::default();
        let b = provider(200, ANSWERED_B, b_seen.clone()).await;
        let (dir, app, plain) = gateway("healthy-first", &two_accounts(a, b));
        assert_eq!(ask(&app, &plain, "glm-5.4").await.1, parsed(ANSWERED_B), "the task moved a -> b");
        app.marks.record("zai-b/glm-5.4", app.clock.now());
        assert_eq!(ask(&app, &plain, "glm-5.4").await, (StatusCode::OK, parsed(ANSWERED)), "with b marked, the task's call is answered by a: healthy first, last used second");
        assert_eq!((requests(&a_seen), requests(&b_seen)), (2, 1), "and b receives nothing");
        let rows = usage_details(&app);
        assert_eq!(rows[1].route(), "zai-a/glm-5.4", "the call's row names a, so the task now begins on a");
        app.marks.served("zai-b/glm-5.4");
        assert!(app.marks.standing("zai-b/glm-5.4").is_none(), "b recovered");
        assert_eq!(ask(&app, &plain, "glm-5.4").await.1, parsed(ANSWERED), "and the task still begins on a: it stays moved");
        assert_eq!((requests(&a_seen), requests(&b_seen)), (3, 1));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_tasks_source_is_remembered_per_model() {
        let a_seen: Seen = Default::default();
        let (a, _a_arrived) = scripted_provider(script(&[Reply::json(429, QUOTA), Reply::json(200, ANSWERED), Reply::json(200, ANSWERED)], &a_seen)).await;
        let b_seen: Seen = Default::default();
        let b = provider(200, ANSWERED_B, b_seen.clone()).await;
        let (dir, app, plain) = gateway("per-model", &two_accounts_two_models(a, b));
        assert_eq!(ask(&app, &plain, "glm-5.4").await.1, parsed(ANSWERED_B), "the task moved a -> b on glm-5.4");
        assert_eq!(ask(&app, &plain, "glm-5.3-flash").await.1, parsed(ANSWERED), "its call of another model takes that model's first source, in configuration order");
        assert_eq!((requests(&a_seen), requests(&b_seen)), (2, 1));
        assert_eq!(ask(&app, &plain, "glm-5.4").await.1, parsed(ANSWERED_B), "and glm-5.4 still begins on b");
        assert_eq!((requests(&a_seen), requests(&b_seen)), (2, 2));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_move_never_raises_the_output_limit_or_the_tokens_grant() {
        let a_seen: Seen = Default::default();
        let a = provider(429, QUOTA, a_seen.clone()).await;
        let b_seen: Seen = Default::default();
        let b = provider(200, ANSWERED, b_seen.clone()).await;
        let text = format!("listen_proxy = \"127.0.0.1:8793\"\nlisten_admin = \"127.0.0.1:8794\"\n\n[[provider]]\nname = \"zai-a\"\nbase_url = \"http://127.0.0.1:{a}\"\napi_key = \"key-a\"\nmodels = [\"glm-5.4\"]\nmax_output_tokens = 32768\n\n[[provider]]\nname = \"zai-b\"\nbase_url = \"http://127.0.0.1:{b}\"\napi_key = \"key-b\"\nmodels = [\"glm-5.4\"]\nmax_output_tokens = 131072\n");
        let (dir, app, plain) = gateway("budget-holds", &text);
        let token = crate::db::lookup_token(&app.db, &plain).unwrap().unwrap();
        let (status, _) = call(&app, &plain, "POST", "/v1/chat/completions", Some(r#"{"model":"glm-5.4","max_tokens":384000,"messages":[{"role":"user","content":"hi"}]}"#)).await;
        assert_eq!(status, StatusCode::OK, "a allowed little and answered 429; b allows more and answered");
        {
            let seen_a = a_seen.lock().unwrap();
            let seen_b = b_seen.lock().unwrap();
            assert_eq!((seen_a.len(), seen_b.len()), (1, 1), "one attempt on each source");
            assert_eq!(seen_a[0].1["max_tokens"], 32_768, "a: the caller's 384000 clamped by a's own limit");
            assert_eq!(seen_b[0].1["max_tokens"], 32_768, "b: the output limit was decided once on the first source the call tried, and the move did not raise it to b's 131072");
        }
        let after = crate::db::get_token(&app.db, &token.id).unwrap().unwrap();
        assert_eq!((after.expires_at, after.task_id.as_str(), after.project.as_str()), (token.expires_at, token.task_id.as_str(), token.project.as_str()), "the token's grant is the same before and after the call");
        assert_eq!(crate::db::usage_for_token(&app.db, &token.id).unwrap().requests, 1, "the moved call is one call on the caller's own token, counted once");
        let rows = usage_details(&app);
        assert_eq!((rows.len(), rows[0].route().as_str(), rows[0].moves_as().len()), (1, "zai-b/glm-5.4", 1));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_probe_row_names_its_model_and_source_and_class() {
        let recorded = 1_700_000_000;
        let seen: Seen = Default::default();
        let (port, _arrived) = scripted_provider(script(&[Reply::json(200, ANSWERED), Reply::json(429, QUOTA)], &seen)).await;
        let text = format!("{}[provider.rename]\n\"glm-5.4\" = \"glm-5.4-2512\"\n", one_provider(port));
        let (dir, app, _plain) = gateway("probe-classes", &text);
        app.marks.record(ROUTE, recorded);
        app.clock.set(recorded + crate::marks::MARK_SECONDS);
        assert_eq!(crate::probe::sweep(app.clone()).await, 1);
        let lapsed = recorded + crate::marks::MARK_SECONDS;
        app.clock.set(lapsed);
        app.marks.record(ROUTE, recorded);
        assert_eq!(crate::probe::sweep(app.clone()).await, 1);
        let rows = usage_details(&app);
        assert_eq!(rows.len(), 2, "two probes, one row each");
        for (row, class, status) in [(&rows[0], "succeeded", 200), (&rows[1], "quota", 429)] {
            assert_eq!((row.path.as_str(), row.provider.as_str(), row.model.as_str(), row.requested_model.as_str()), ("probe", "zai-a", "glm-5.4", ROUTE), "a probe's row names the model and the probed source, not the name the provider was sent");
            assert_eq!((row.class.as_str(), row.status), (class, status));
            assert!(row.moves_as().is_empty() && row.first_byte_ms.is_none() && row.longest_silence_ms.is_none(), "a probe moves nothing and sends no caller bytes");
        }
        let _ = std::fs::remove_dir_all(dir);

        let port = closed_port().await;
        let (dir, app, _plain) = gateway("probe-class-transport", &one_provider(port));
        app.clock.set(recorded);
        app.marks.record(ROUTE, recorded);
        app.clock.set(recorded + crate::marks::MARK_SECONDS);
        assert_eq!(crate::probe::sweep(app.clone()).await, 1);
        let rows = usage_details(&app);
        assert_eq!((rows.len(), rows[0].class.as_str(), rows[0].status, rows[0].path.as_str(), rows[0].route().as_str()), (1, "transport", 0, "probe", ROUTE), "a probe with no answer is transport");
        let _ = std::fs::remove_dir_all(dir);
    }

    use std::sync::atomic::{AtomicBool, Ordering};

    #[derive(Clone, Copy)]
    enum Beat {
        After(Duration),
        Frames(&'static str),
    }

    fn frames(text: &'static str) -> Beat {
        Beat::Frames(text)
    }

    fn after(pause: Duration) -> Beat {
        Beat::After(pause)
    }

    #[derive(Clone)]
    struct Paced {
        beats: Arc<Vec<Beat>>,
        tail: Tail,
        dropped: Arc<AtomicBool>,
    }

    struct Watched {
        inner: BodyStream,
        dropped: Arc<AtomicBool>,
    }

    impl Stream for Watched {
        type Item = Result<Bytes, std::io::Error>;

        fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            self.inner.as_mut().poll_next(cx)
        }
    }

    impl Drop for Watched {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    async fn paced(State(script): State<Paced>) -> Response {
        let beats = script.beats.clone();
        let tail = script.tail;
        let frames = futures::stream::unfold(0usize, move |nth| {
            let beats = beats.clone();
            async move {
                let mut nth = nth;
                let text = loop {
                    match *beats.get(nth)? {
                        Beat::After(pause) => {
                            tokio::time::sleep(pause).await;
                            nth += 1;
                        }
                        Beat::Frames(text) => break text,
                    }
                };
                Some((Ok::<Bytes, std::io::Error>(Bytes::from_static(text.as_bytes())), nth + 1))
            }
        });
        let stream: BodyStream = match tail {
            Tail::End => Box::pin(frames),
            Tail::Silence => Box::pin(frames.chain(futures::stream::pending::<Result<Bytes, std::io::Error>>())),
        };
        Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream")
            .body(Body::from_stream(Watched { inner: stream, dropped: script.dropped.clone() }))
            .unwrap()
    }

    async fn paced_provider(beats: Vec<Beat>, tail: Tail) -> (u16, Arc<AtomicBool>) {
        let dropped = Arc::new(AtomicBool::new(false));
        let script = Paced { beats: Arc::new(beats), tail, dropped: dropped.clone() };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let app = axum::Router::new().route("/chat/completions", axum::routing::post(paced)).with_state(script);
            axum::serve(listener, app).await.unwrap();
        });
        (port, dropped)
    }

    async fn stream_call(app: &Arc<crate::App>, plain: &str) -> Response {
        let req = axum::http::Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header(header::AUTHORIZATION, format!("Bearer {plain}"))
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(ASK.to_owned()))
            .unwrap();
        proxy(State(app.clone()), req).await
    }

    async fn leaves_after(resp: Response, marker: &str) -> String {
        let mut body = resp.into_body().into_data_stream();
        let mut text = String::new();
        while !text.contains(marker) {
            match tokio::time::timeout(Duration::from_secs(5), body.next()).await {
                Ok(Some(Ok(chunk))) => text.push_str(&String::from_utf8_lossy(&chunk)),
                other => panic!("the stream did not reach {marker}: {other:?}"),
            }
        }
        drop(body);
        text
    }

    async fn the_row_of_the_call(app: &Arc<crate::App>) -> Vec<UsageRow> {
        tokio::time::timeout(Duration::from_secs(5), async {
            while usage_details(app).is_empty() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            usage_details(app)
        })
        .await
        .expect("the call leaves its row")
    }

    const FINISHED: &str = "data: [DONE]\n\n";
    const CHAT_DELTA: &str = "data: {\"choices\":[{\"delta\":{\"content\":\"Good mor\"},\"finish_reason\":null}]}\n\n";
    const CHAT_FINISH: &str = "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n";
    const LATE_USAGE: &str = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":204000,\"completion_tokens\":12,\"total_tokens\":204012,\"prompt_tokens_details\":{\"cached_tokens\":203000}}}\n\n";
    const ANTHROPIC_DELTA: &str = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Good mor\"}}\n\n";
    const ANTHROPIC_STOP: &str = "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
    const ANTHROPIC_LATE_USAGE: &str = "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"input_tokens\":204000,\"output_tokens\":12}}\n\n";
    const RESPONSES_DELTA: &str = "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"output_index\":0,\"content_index\":0,\"delta\":\"Good mor\"}\n\n";
    const RESPONSES_COMPLETED: &str = "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"status\":\"completed\",\"usage\":{\"input_tokens\":204000,\"output_tokens\":12,\"total_tokens\":204012,\"input_tokens_details\":{\"cached_tokens\":203000}}}}\n\n";

    async fn a_caller_that_leaves_once_the_answer_is_finished_still_leaves_its_usage_on_the_row(tag: &str, beats: Vec<Beat>, marker: &'static str, late: &'static str, tokens: [Option<i64>; 4]) {
        let (port, _dropped) = paced_provider(beats, Tail::End).await;
        let (dir, app, plain) = stream_gateway(tag, port, 60);
        let text = leaves_after(stream_call(&app, &plain).await, marker).await;
        assert!(text.contains(marker), "the caller read up to the finish frame: {text}");
        assert!(!text.contains(late), "and left before the stream's last frames reached it: {text}");
        let rows = the_row_of_the_call(&app).await;
        assert_eq!(rows.len(), 1, "one call, one row");
        let row = &rows[0];
        assert_eq!((row.status, row.class.as_str(), row.stream, row.route().as_str()), (200, "succeeded", true, ROUTE));
        assert_eq!(row.usage_source, "provider");
        assert_eq!([row.prompt, row.completion, row.cache_read, row.total], tokens, "the tokens of the usage frame, which arrived after the caller left");
        assert_eq!(row.note.as_deref(), Some("caller closed after the answer; stream read to its end"), "the late close is the row's note, not its class");
        assert!(app.marks.standing(ROUTE).is_none(), "a call that was served is no failure of the route");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_caller_that_closes_after_the_last_content_frame_still_leaves_its_usage_on_the_row() {
        a_caller_that_leaves_once_the_answer_is_finished_still_leaves_its_usage_on_the_row(
            "closed-after-finish-reason",
            vec![frames(CHAT_DELTA), frames(CHAT_FINISH), after(Duration::from_millis(400)), frames(LATE_USAGE), frames(FINISHED)],
            "\"finish_reason\":\"stop\"",
            "prompt_tokens",
            [Some(204_000), Some(12), Some(203_000), Some(204_012)],
        )
        .await;

        let whole = format!("{CHAT_DELTA}{CHAT_FINISH}{LATE_USAGE}{FINISHED}");
        let (port, dropped) = paced_provider(vec![frames(CHAT_DELTA), frames(CHAT_FINISH), frames(LATE_USAGE), frames(FINISHED), after(Duration::from_millis(400))], Tail::End).await;
        let (dir, app, plain) = stream_gateway("closed-after-done", port, 60);
        let text = leaves_after(stream_call(&app, &plain).await, "[DONE]").await;
        assert_eq!(text, whole, "this caller reads as far as [DONE], and only then leaves, before the upstream has closed its end");
        let rows = the_row_of_the_call(&app).await;
        assert_eq!(rows.len(), 1, "one call, one row");
        assert_eq!((rows[0].class.as_str(), rows[0].usage_source.as_str()), ("succeeded", "provider"), "[DONE] ends the stream: the row is complete at once, without waiting for the upstream to close");
        assert_eq!((rows[0].prompt, rows[0].completion, rows[0].total), (Some(204_000), Some(12), Some(204_012)));
        assert_eq!(rows[0].note.as_deref(), Some("caller closed after the answer; stream read to its end"));
        tokio::time::timeout(Duration::from_secs(5), async {
            while !dropped.load(Ordering::SeqCst) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("and the upstream connection is released");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_caller_that_closes_after_message_stop_still_leaves_its_usage_on_the_row() {
        a_caller_that_leaves_once_the_answer_is_finished_still_leaves_its_usage_on_the_row(
            "closed-after-message-stop",
            vec![frames(ANTHROPIC_DELTA), frames(ANTHROPIC_STOP), after(Duration::from_millis(400)), frames(ANTHROPIC_LATE_USAGE), frames(FINISHED)],
            "message_stop",
            "message_delta",
            [Some(204_000), Some(12), None, None],
        )
        .await;
    }

    #[tokio::test]
    async fn a_caller_that_closes_after_response_completed_still_leaves_its_usage_on_the_row() {
        a_caller_that_leaves_once_the_answer_is_finished_still_leaves_its_usage_on_the_row(
            "closed-after-response-completed",
            vec![frames(RESPONSES_DELTA), frames(RESPONSES_COMPLETED), after(Duration::from_millis(400)), frames(FINISHED)],
            "response.completed",
            "[DONE]",
            [Some(204_000), Some(12), Some(203_000), Some(204_012)],
        )
        .await;
    }

    #[tokio::test]
    async fn a_caller_that_closes_mid_answer_ends_as_transport_and_the_upstream_is_released() {
        let (port, dropped) = paced_provider(vec![frames(CHAT_DELTA)], Tail::Silence).await;
        let (dir, app, plain) = stream_gateway("closed-mid-answer", port, 60);
        let recorded = 1_700_000_000;
        app.clock.set(recorded);
        let asked_at = Instant::now();
        let text = leaves_after(stream_call(&app, &plain).await, "Good mor").await;
        let left_at = Instant::now();
        assert_eq!(text, CHAT_DELTA, "the caller read one content frame and left before any finish frame");
        app.clock.set(recorded + CALLER_CLOSE_GRACE_S - 1);
        tokio::time::sleep(CALLER_CLOSE_TICK * 3).await;
        assert!(usage_details(&app).is_empty(), "one second short of the grace the row is not written: the gateway still reads the upstream for the caller");
        assert!(!dropped.load(Ordering::SeqCst), "and the upstream is still held");
        app.clock.set(recorded + CALLER_CLOSE_GRACE_S);
        let rows = the_row_of_the_call(&app).await;
        assert_eq!(rows.len(), 1, "one call, one row");
        assert_eq!((rows[0].status, rows[0].class.as_str(), rows[0].usage_source.as_str()), (200, "transport", "none"), "no finish frame came within the grace: the call is a transport end, as before");
        assert_eq!(rows[0].note.as_deref(), Some(CLIENT_CLOSED_NOTE));
        assert!(rows[0].prompt.is_none() && rows[0].completion.is_none() && rows[0].total.is_none(), "and no tokens are claimed: {:?}", rows[0]);
        assert!(rows[0].latency_ms <= (left_at - asked_at).as_millis() as i64, "the latency is the time the caller was served: the grace that followed its close is not added, as before");
        tokio::time::timeout(Duration::from_secs(5), async {
            while !dropped.load(Ordering::SeqCst) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the upstream request is cancelled at the end of the grace: the scripted upstream sees its connection closed");
        tokio::time::sleep(CALLER_CLOSE_TICK * 3).await;
        assert_eq!(usage_details(&app).len(), 1, "and nothing more is written for a caller that left");
        assert!(app.marks.standing(ROUTE).is_none(), "a caller that left is no failure of the route");
        let _ = std::fs::remove_dir_all(dir);
    }

    async fn a_finished_answer_whose_stream_outlives_the_grace_is_succeeded_and_the_upstream_is_released(beats: Vec<Beat>, tokens: [Option<i64>; 3]) {
        let (port, dropped) = paced_provider(beats, Tail::Silence).await;
        let (dir, app, plain) = stream_gateway("finished-never-ended", port, 60);
        let recorded = 1_700_000_000;
        app.clock.set(recorded);
        let text = leaves_after(stream_call(&app, &plain).await, "\"finish_reason\":\"stop\"").await;
        assert!(text.contains("\"finish_reason\":\"stop\""), "the caller read up to the finish frame and left: {text}");
        app.clock.set(recorded + CALLER_CLOSE_GRACE_S - 1);
        tokio::time::sleep(CALLER_CLOSE_TICK * 3).await;
        assert!(usage_details(&app).is_empty(), "the row waits: the stream has neither ended nor outlived the grace");
        assert!(!dropped.load(Ordering::SeqCst), "and the upstream is still held");
        app.clock.set(recorded + CALLER_CLOSE_GRACE_S);
        let rows = the_row_of_the_call(&app).await;
        assert_eq!(rows.len(), 1, "one call, one row");
        let row = &rows[0];
        assert_eq!((row.status, row.class.as_str(), row.route().as_str()), (200, "succeeded", ROUTE), "the answer was finished: its class follows the answer, not the stream's end");
        assert_eq!((row.prompt, row.completion, row.total), (tokens[0], tokens[1], tokens[2]), "and it keeps whatever usage the gateway had read by then");
        assert_eq!(row.usage_source, if tokens[0].is_some() { "provider" } else { "none" });
        assert_eq!(row.note.as_deref(), Some(caller_closed_upstream_released_note().as_str()), "the note says the stream was released, not read to its end");
        assert!(app.marks.standing(ROUTE).is_none(), "a call that was served is no failure of the route");
        tokio::time::timeout(Duration::from_secs(5), async {
            while !dropped.load(Ordering::SeqCst) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the upstream request is cancelled at the end of the grace: the scripted upstream sees its connection closed");
        tokio::time::sleep(CALLER_CLOSE_TICK * 3).await;
        assert_eq!(usage_details(&app).len(), 1, "and nothing more is written for a caller that left");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_finished_answer_whose_stream_outlives_the_grace_keeps_the_usage_it_had_read() {
        a_finished_answer_whose_stream_outlives_the_grace_is_succeeded_and_the_upstream_is_released(
            vec![frames(CHAT_DELTA), frames(CHAT_FINISH), frames(LATE_USAGE)],
            [Some(204_000), Some(12), Some(204_012)],
        )
        .await;
    }

    #[tokio::test]
    async fn a_finished_answer_whose_usage_frame_never_came_is_succeeded_with_no_tokens() {
        a_finished_answer_whose_stream_outlives_the_grace_is_succeeded_and_the_upstream_is_released(vec![frames(CHAT_DELTA), frames(CHAT_FINISH)], [None, None, None]).await;
    }

    #[tokio::test]
    async fn a_stream_read_to_its_end_by_the_caller_is_recorded_as_before() {
        let seen: Seen = Default::default();
        let (port, _arrived) = scripted_provider(script(&[Reply::stream(NORMAL_FRAMES, Tail::End)], &seen)).await;
        let (dir, app, plain) = stream_gateway("read-to-the-end", port, 60);
        let (status, body) = call_text(&app, &plain, ASK).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, NORMAL_FRAMES, "the caller reads every frame");
        let rows = usage_details(&app);
        assert_eq!(rows.len(), 1, "the row is written as the stream ends, before the caller has read its last byte");
        assert_eq!((rows[0].status, rows[0].class.as_str(), rows[0].stream, rows[0].route().as_str()), (200, "succeeded", true, ROUTE));
        assert_eq!(rows[0].usage_source, "provider");
        assert_eq!((rows[0].prompt, rows[0].completion, rows[0].total), (Some(3), Some(2), Some(5)));
        assert_eq!(rows[0].note.as_deref(), Some("stream_options.include_usage injected"), "the note is the attempt's own: no close is named");
        tokio::time::sleep(CALLER_CLOSE_TICK * 3).await;
        assert_eq!(usage_details(&app).len(), 1, "and nothing more is written once the caller is gone");
        let _ = std::fs::remove_dir_all(dir);

        let (port, _arrived) = scripted_provider(script(&[Reply::stream(CONTENT_FRAME, Tail::End)], &Default::default())).await;
        let (dir, app, plain) = stream_gateway("read-to-the-end-unfinished", port, 60);
        let (status, body, cut) = call_text_until_error(&app, &plain, ASK).await;
        assert_eq!((status, body.as_str(), cut), (StatusCode::OK, CONTENT_FRAME, true));
        let rows = usage_details(&app);
        assert_eq!(rows.len(), 1);
        assert_eq!((rows[0].class.as_str(), rows[0].usage_source.as_str()), ("transport", "none"));
        let note = rows[0].note.as_deref().unwrap_or("");
        assert!(note.contains("stream_options.include_usage injected") && note.contains("before [DONE]/finish_reason"), "an unfinished clean EOF is transport and keeps the attempt note: {note}");
        let _ = std::fs::remove_dir_all(dir);
    }

    fn drain_filter(filter: &mut SseFilter) -> Vec<u8> {
        let mut out = Vec::new();
        while let Some(bytes) = filter.ready.pop_front() {
            out.extend_from_slice(&bytes);
        }
        out
    }

    #[test]
    fn valid_sse_events_survive_every_chunk_split_byte_identical() {
        let input = concat!(
            ": keepalive\r\n\r\n",
            "event: message\r\nid: 7\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"héllo\"}}],\"usage\":{\"prompt_tokens\":1}}\r\n\r\n",
            "data: {\"a\":\ndata: 1}\n\n",
            "data:   [DONE]  \n\n"
        )
        .as_bytes();
        for split in 0..=input.len() {
            let mut filter = SseFilter::default();
            filter.push(&input[..split], ROUTE);
            let mut got = drain_filter(&mut filter);
            filter.push(&input[split..], ROUTE);
            got.extend(drain_filter(&mut filter));
            assert_eq!(got, input, "split at byte {split}");
            assert_eq!(filter.dropped, 0);
        }
        let mut bytewise = SseFilter::default();
        let mut got = Vec::new();
        for byte in input {
            bytewise.push(std::slice::from_ref(byte), ROUTE);
            got.extend(drain_filter(&mut bytewise));
        }
        assert_eq!(got, input, "one-byte chunks are identical too");
        assert_eq!(bytewise.dropped, 0);
    }

    #[tokio::test]
    async fn non_json_sse_data_events_are_dropped_and_recorded_in_the_usage_note() {
        let valid_content = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n";
        let valid_finish = "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2,\"total_tokens\":5}}\n\n";
        let raw = format!(
            ": keepalive\n\ndata: PING_OK\n\n{valid_content}data: working...\n\nevent: status\ndata: still working\n\n{valid_finish}data: [DONE]\n\n"
        );
        let (port, _arrived) = scripted_provider(script(&[Reply::stream(Box::leak(raw.into_boxed_str()), Tail::End)], &Default::default())).await;
        let (dir, app, plain) = stream_gateway("filter-non-json-sse", port, 60);
        let (status, body) = call_text(&app, &plain, ASK).await;
        let expected = format!(": keepalive\n\n{valid_content}{valid_finish}data: [DONE]\n\n");
        assert_eq!((status, body.as_str()), (StatusCode::OK, expected.as_str()), "only the non-JSON data events are gone; valid events are byte-identical");
        for event in body.split("\n\n").filter(|e| !e.trim().is_empty() && !e.starts_with(':')) {
            for line in event.lines().filter_map(|l| l.strip_prefix("data:")) {
                let text = line.trim();
                assert!(text == "[DONE]" || serde_json::from_str::<Value>(text).is_ok_and(|v| v.is_object()), "every forwarded data line parses: {text}");
            }
        }
        let rows = usage_details(&app);
        assert_eq!(rows.len(), 1);
        assert_eq!((rows[0].status, rows[0].class.as_str(), rows[0].usage_source.as_str()), (200, "succeeded", "provider"));
        assert_eq!((rows[0].prompt, rows[0].completion, rows[0].total), (Some(3), Some(2), Some(5)));
        let note = rows[0].note.as_deref().unwrap_or("");
        assert!(note.contains("dropped 3 non-JSON SSE data events from upstream"), "{note}");
        assert!(note.contains("stream_options.include_usage injected"), "the existing attempt note is kept beside the drop count: {note}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn clean_eof_before_finish_or_done_fails_the_client_stream_and_records_transport() {
        for (tag, frames, expected_body) in [
            ("half-line-first", "data: {\"choices\":[{\"delta\":", ""),
            ("half-line-after-content", "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\ndata: {\"choices\":[{\"delta\":", CONTENT_FRAME),
        ] {
            let (port, _arrived) = scripted_provider(script(&[Reply::stream(frames, Tail::End)], &Default::default())).await;
            let (dir, app, plain) = stream_gateway(tag, port, 60);
            let (status, body, cut) = call_text_until_error(&app, &plain, ASK).await;
            assert_eq!((status, body.as_str(), cut), (StatusCode::OK, expected_body, true), "case {tag}: the unterminated partial bytes never complete the answer");
            assert!(!body.ends_with("data: "), "no dangling data line reaches the client: {body:?}");
            let rows = usage_details(&app);
            assert_eq!(rows.len(), 1, "case {tag}");
            assert_eq!(rows[0].class.as_str(), "transport", "case {tag}: {:?}", rows[0].note);
            assert!(rows[0].note.as_deref().is_some_and(|note| note.contains("before [DONE]/finish_reason")), "case {tag}: {:?}", rows[0].note);
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    #[tokio::test]
    async fn upstream_chunk_error_after_partial_line_ends_as_transport_without_forwarding_the_partial() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            let mut buf = [0u8; 1024];
            while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                let n = socket.read(&mut buf).await.unwrap_or(0);
                if n == 0 {
                    return;
                }
                request.extend_from_slice(&buf[..n]);
            }
            socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n").await.unwrap();
            for part in [CONTENT_FRAME, "data: {\"unterminated"] {
                socket.write_all(format!("{:x}\r\n", part.len()).as_bytes()).await.unwrap();
                socket.write_all(part.as_bytes()).await.unwrap();
                socket.write_all(b"\r\n").await.unwrap();
            }
            socket.write_all(b"ZZZ\r\n").await.unwrap();
            socket.flush().await.unwrap();
            tokio::time::sleep(Duration::from_millis(200)).await;
        });
        let (dir, app, plain) = stream_gateway("chunk-error-partial", port, 60);
        let (status, body, cut) = call_text_until_error(&app, &plain, ASK).await;
        assert_eq!((status, body.as_str(), cut), (StatusCode::OK, CONTENT_FRAME, true));
        let rows = usage_details(&app);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].class.as_str(), "transport");
        assert!(rows[0].note.as_deref().is_some_and(|note| note.contains("upstream stream error")), "{:?}", rows[0].note);
        let _ = std::fs::remove_dir_all(dir);
    }
}
