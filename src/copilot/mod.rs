pub mod auth;
pub mod cli;
pub mod messages;
pub mod responses;
pub mod stream;

use crate::config::{Provider, StreamUsage, DEFAULT_COPILOT_API_ORIGIN};
use axum::body::Bytes;
use axum::http::{HeaderMap, HeaderName, HeaderValue};
use serde_json::{json, Value};
use std::path::Path;
use std::time::Duration;

pub const DEFAULT_USER_AGENT: &str = "GitHubCopilotChat/0.35.0"; // pi-ai COPILOT_HEADERS in auth/oauth/github-copilot.js
pub const DEFAULT_EDITOR_VERSION: &str = "vscode/1.107.0";
pub const DEFAULT_EDITOR_PLUGIN_VERSION: &str = "copilot-chat/0.35.0";
pub const DEFAULT_INTEGRATION_ID: &str = "vscode-chat";

pub fn proxy_ep_origin(token: &str) -> Option<String> {
    let pos = token.find("proxy-ep=")?;
    let rest = &token[pos + "proxy-ep=".len()..];
    let end = rest
        .find([';', ' ', '\t', '\r', '\n', ','])
        .unwrap_or(rest.len());
    let host = rest[..end].trim();
    if host.is_empty() || host.contains('/') || host.contains('=') {
        return None;
    }
    if let Some(api_host) = host.strip_prefix("proxy.") {
        if api_host.is_empty() {
            return None;
        }
        Some(format!("https://api.{api_host}"))
    } else {
        Some(format!("https://{host}"))
    }
}

pub fn api_origin(provider: &Provider, access_token: &str) -> String {
    if let Some(ov) = provider
        .copilot_api_base
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return ov.trim_end_matches('/').to_owned();
    }
    if let Some(from_token) = proxy_ep_origin(access_token) {
        return from_token;
    }
    let b = provider.base_url.trim();
    if !b.is_empty() && b != "auto" {
        return b.trim_end_matches('/').to_owned();
    }
    DEFAULT_COPILOT_API_ORIGIN.to_owned()
}

pub fn upstream_url(origin: &str, api: &str) -> String {
    let trimmed = origin.trim().trim_end_matches('/');
    let base = trimmed.strip_suffix("/v1").unwrap_or(trimmed);
    match api {
        "messages" => format!("{base}/v1/messages"),
        "responses" => format!("{base}/responses"), // pi-ai openai-responses.js sets OpenAI client baseURL = model.baseUrl (no /v1) and posts /responses
        _ => format!("{base}/chat/completions"), // GitHub Copilot chat completions has no /v1 prefix (pi-ai providers/github-copilot.js)
    }
}

pub fn models_url(provider: &Provider, access_token: &str) -> String {
    format!("{}/models", api_origin(provider, access_token))
}

pub fn copilot_static_headers(provider: &Provider) -> HeaderMap {
    let mut h = HeaderMap::new();
    let ua = provider.user_agent.as_deref().unwrap_or(DEFAULT_USER_AGENT);
    let ev = provider
        .editor_version
        .as_deref()
        .unwrap_or(DEFAULT_EDITOR_VERSION);
    let pv = provider
        .editor_plugin_version
        .as_deref()
        .unwrap_or(DEFAULT_EDITOR_PLUGIN_VERSION);
    let ci = provider
        .copilot_integration_id
        .as_deref()
        .unwrap_or(DEFAULT_INTEGRATION_ID);
    if let Ok(v) = HeaderValue::from_str(ua) {
        h.insert(reqwest::header::USER_AGENT, v);
    }
    if let Ok(v) = HeaderValue::from_str(ev) {
        h.insert(HeaderName::from_static("editor-version"), v);
    }
    if let Ok(v) = HeaderValue::from_str(pv) {
        h.insert(HeaderName::from_static("editor-plugin-version"), v);
    }
    if let Ok(v) = HeaderValue::from_str(ci) {
        h.insert(HeaderName::from_static("copilot-integration-id"), v);
    }
    h
}

pub fn x_initiator(chat: &Value) -> &'static str {
    let last_role = chat
        .get("messages")
        .and_then(Value::as_array)
        .and_then(|m| m.last())
        .and_then(|m| m.get("role"))
        .and_then(Value::as_str);
    match last_role {
        None | Some("user") => "user",
        _ => "agent",
    }
}

pub fn has_vision_input(chat: &Value) -> bool {
    for m in chat
        .get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("");
        if role != "user" && role != "tool" {
            continue;
        }
        if let Some(parts) = m.get("content").and_then(Value::as_array) {
            for p in parts {
                if matches!(
                    p.get("type").and_then(Value::as_str),
                    Some("image_url") | Some("image")
                ) {
                    return true;
                }
            }
        }
    }
    false
}

pub fn copilot_request_headers(
    provider: &Provider,
    access_token: &str,
    api: &str,
    chat: &Value,
    stream: bool,
) -> HeaderMap {
    let mut h = copilot_static_headers(provider);
    if let Ok(v) = HeaderValue::from_str(&format!("Bearer {access_token}")) {
        h.insert(reqwest::header::AUTHORIZATION, v);
    }
    h.insert(
        HeaderName::from_static("x-initiator"),
        HeaderValue::from_static(if x_initiator(chat) == "user" {
            "user"
        } else {
            "agent"
        }),
    );
    h.insert(
        HeaderName::from_static("openai-intent"),
        HeaderValue::from_static("conversation-edits"),
    );
    if has_vision_input(chat) {
        h.insert(
            HeaderName::from_static("copilot-vision-request"),
            HeaderValue::from_static("true"),
        );
    }
    if api == "messages" {
        h.insert(
            HeaderName::from_static("anthropic-version"),
            HeaderValue::from_static("2023-06-01"),
        );
        h.insert(
            reqwest::header::ACCEPT,
            HeaderValue::from_static("application/json, text/event-stream"),
        );
    } else if stream {
        h.insert(
            reqwest::header::ACCEPT,
            HeaderValue::from_static("text/event-stream"),
        );
    } else {
        h.insert(
            reqwest::header::ACCEPT,
            HeaderValue::from_static("application/json"),
        );
    }
    h
}

fn completions_body(
    chat: &Value,
    upstream_model: &str,
    stream: bool,
    ceiling: Option<u64>,
    stream_usage: StreamUsage,
) -> Value {
    let mut b = chat.clone();
    b["model"] = Value::from(upstream_model);
    b["stream"] = Value::from(stream);
    if let Some(limit) = ceiling {
        if let Some(mt) = b.get("max_tokens").and_then(Value::as_u64) {
            if mt > limit {
                b["max_tokens"] = Value::from(limit);
            }
        }
    }
    if stream {
        if stream_usage == StreamUsage::IncludeUsage {
            b["stream_options"] = json!({"include_usage": true});
        } else if let Some(o) = b.as_object_mut() {
            o.remove("stream_options");
        }
    }
    b
}

#[derive(Clone, Copy)]
pub struct PlanRequest<'a> {
    pub provider: &'a Provider,
    pub chat: &'a Value,
    pub upstream_model: &'a str,
    pub stream: bool,
    pub ceiling: Option<u64>,
}

pub async fn send_plan(
    http: &reqwest::Client,
    tokens: &auth::TokenManager,
    cred_path: &Path,
    req: PlanRequest<'_>,
) -> Result<(reqwest::Response, String, String), String> {
    let PlanRequest {
        provider,
        chat,
        upstream_model,
        stream,
        ceiling,
    } = req;
    let api = provider.model_api(upstream_model).to_owned();
    if !matches!(api.as_str(), "completions" | "messages" | "responses") {
        return Err(format!(
            "invalid copilot model_api {api:?} for {upstream_model}"
        ));
    }
    let mut access = tokens
        .access_token(http, provider, cred_path, false, None)
        .await?;
    let mut retried = false;
    loop {
        let origin = api_origin(provider, &access);
        let url = upstream_url(&origin, &api);
        let body = match api.as_str() {
            "messages" => {
                let mut b = messages::build_request(chat, upstream_model, ceiling);
                b["stream"] = Value::from(stream);
                b
            }
            "responses" => {
                let mut b = responses::build_request(chat, upstream_model, provider);
                b["stream"] = Value::from(stream);
                b
            }
            _ => completions_body(chat, upstream_model, stream, ceiling, provider.stream_usage),
        };
        let headers = copilot_request_headers(provider, &access, &api, chat, stream);
        let mut req = http.post(&url).headers(headers).json(&body);
        if !stream {
            req = req.timeout(Duration::from_secs(300));
        }
        let resp = req
            .send()
            .await
            .map_err(|e| format!("copilot upstream connection failed: {}", e.without_url()))?;
        if resp.status().as_u16() == 401 && !retried {
            let _ = resp.bytes().await;
            let old = access.clone();
            access = tokens
                .access_token(http, provider, cred_path, true, Some(&old))
                .await?;
            retried = true;
            continue;
        }
        return Ok((resp, api, url));
    }
}

fn copy_meta_headers(from: &HeaderMap, to: &mut HeaderMap) {
    for (k, v) in from {
        let name = k.as_str();
        if name.starts_with("x-ratelimit-")
            || name == "retry-after"
            || name == "request-id"
            || name == "x-request-id"
        {
            to.append(k.clone(), v.clone());
        }
    }
}

fn make_json_response(status: u16, body: Bytes, meta: &HeaderMap) -> reqwest::Response {
    let mut rb = axum::http::Response::builder().status(status);
    {
        let headers = rb.headers_mut().unwrap();
        headers.insert(
            reqwest::header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        copy_meta_headers(meta, headers);
    }
    reqwest::Response::from(rb.body(reqwest::Body::from(body)).unwrap())
}

pub async fn translate_copilot_response(
    resp: reqwest::Response,
    api: &str,
    stream: bool,
) -> reqwest::Response {
    if api == "completions" {
        return resp;
    }
    let status = resp.status().as_u16();
    let upstream_headers = resp.headers().clone();
    if !(200..300).contains(&status) {
        if api == "messages" {
            return match resp.bytes().await {
                Ok(bytes) => {
                    let norm = messages::normalize_error_body(status, &bytes);
                    let b =
                        Bytes::from(serde_json::to_vec(&norm).unwrap_or_else(|_| bytes.to_vec()));
                    make_json_response(status, b, &upstream_headers)
                }
                Err(_) => make_json_response(
                    status,
                    Bytes::from_static(
                        b"{\"error\":{\"message\":\"upstream error body unreadable\"}}",
                    ),
                    &upstream_headers,
                ),
            };
        }
        return resp;
    }
    let is_sse = upstream_headers
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.contains("text/event-stream"))
        .unwrap_or(false);
    if stream && is_sse {
        let bridge = match api {
            "messages" => stream::Bridge::Messages(messages::MessagesStream::new()),
            _ => stream::Bridge::Responses(responses::ResponsesStream::new()),
        };
        let translated = stream::translate_sse_stream(resp.bytes_stream(), bridge);
        let mut rb = axum::http::Response::builder().status(200);
        {
            let headers = rb.headers_mut().unwrap();
            headers.insert(
                reqwest::header::CONTENT_TYPE,
                HeaderValue::from_static("text/event-stream"),
            );
            headers.insert(
                reqwest::header::CACHE_CONTROL,
                HeaderValue::from_static("no-cache"),
            );
            copy_meta_headers(&upstream_headers, headers);
        }
        return reqwest::Response::from(rb.body(reqwest::Body::wrap_stream(translated)).unwrap());
    }
    let bytes = match resp.bytes().await {
        Ok(b) => b,
        Err(e) => {
            let v = json!({"error": {"message": format!("upstream body failed: {}", e.without_url()), "type": "upstream_error"}});
            return make_json_response(
                502,
                Bytes::from(serde_json::to_vec(&v).unwrap_or_default()),
                &upstream_headers,
            );
        }
    };
    let parsed: Value = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(_) => return make_json_response(status, bytes, &upstream_headers),
    };
    let chat = match api {
        "messages" => messages::response_json(&parsed),
        _ => responses::response_json(&parsed),
    };
    if stream {
        let sse_bytes = stream::chat_json_to_sse_bytes(&chat);
        let mut rb = axum::http::Response::builder().status(200);
        {
            let headers = rb.headers_mut().unwrap();
            headers.insert(
                reqwest::header::CONTENT_TYPE,
                HeaderValue::from_static("text/event-stream"),
            );
            copy_meta_headers(&upstream_headers, headers);
        }
        reqwest::Response::from(rb.body(reqwest::Body::from(sse_bytes)).unwrap())
    } else {
        let body = Bytes::from(serde_json::to_vec(&chat).unwrap_or_default());
        make_json_response(status, body, &upstream_headers)
    }
}

pub async fn send_and_translate(
    http: &reqwest::Client,
    tokens: &auth::TokenManager,
    cred_path: &Path,
    req: PlanRequest<'_>,
) -> Result<reqwest::Response, String> {
    let stream = req.stream;
    let (resp, api, _) = send_plan(http, tokens, cred_path, req).await?;
    Ok(translate_copilot_response(resp, &api, stream).await)
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn proxy_ep_origin_variants() {
        assert_eq!(
            proxy_ep_origin("tid=abc;proxy-ep=proxy.business.githubcopilot.com;other=1").as_deref(),
            Some("https://api.business.githubcopilot.com")
        );
        assert_eq!(
            proxy_ep_origin("proxy-ep=proxy.individual.githubcopilot.com").as_deref(),
            Some("https://api.individual.githubcopilot.com")
        );
        assert_eq!(
            proxy_ep_origin("exp=123;proxy-ep=proxy.foo.internal\nrest").as_deref(),
            Some("https://api.foo.internal")
        );
        assert_eq!(
            proxy_ep_origin("proxy-ep=custom.example.com;").as_deref(),
            Some("https://custom.example.com")
        );
        assert_eq!(proxy_ep_origin("no-ep-here"), None);
        assert_eq!(proxy_ep_origin("proxy-ep=;next=1"), None);
    }

    #[test]
    fn initiator_and_vision_inference() {
        let chat =
            |role: &str, content: Value| json!({"messages": [{"role": role, "content": content}]});
        assert_eq!(x_initiator(&json!({"messages": []})), "user");
        assert_eq!(x_initiator(&chat("user", json!("hi"))), "user");
        assert_eq!(x_initiator(&chat("tool", json!("ok"))), "agent");
        assert_eq!(x_initiator(&chat("assistant", json!("ok"))), "agent");
        let img_user = chat(
            "user",
            json!([{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]),
        );
        assert!(has_vision_input(&img_user));
        let img_tool = chat("tool", json!([{"type": "image"}]));
        assert!(has_vision_input(&img_tool));
        let img_assistant = chat("assistant", json!([{"type": "image_url"}]));
        assert!(!has_vision_input(&img_assistant));
    }

    #[test]
    fn url_joining_has_no_double_or_wrong_v1() {
        assert_eq!(
            upstream_url("https://api.x.example/", "completions"),
            "https://api.x.example/chat/completions"
        );
        assert_eq!(
            upstream_url("https://api.x.example/v1", "completions"),
            "https://api.x.example/chat/completions"
        );
        assert_eq!(
            upstream_url("https://api.x.example", "responses"),
            "https://api.x.example/responses"
        );
        assert_eq!(
            upstream_url("https://api.x.example/", "messages"),
            "https://api.x.example/v1/messages"
        );
        let p: Provider = toml::from_str(
            "name = \"c\"\nkind = \"copilot\"\nbase_url = \"http://127.0.0.1:1234\"\n",
        )
        .unwrap();
        assert_eq!(
            api_origin(&p, "tid=1;proxy-ep=proxy.foo.com"),
            "https://api.foo.com"
        );
        let mut p2 = p.clone();
        p2.copilot_api_base = Some("http://127.0.0.1:1234/".to_owned());
        assert_eq!(
            api_origin(&p2, "proxy-ep=proxy.foo.com"),
            "http://127.0.0.1:1234"
        );
    }
}

#[cfg(test)]
mod tests;
