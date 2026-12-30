use super::{auth, cli};
use crate::config::Provider;
use crate::{clock, db, marks, proxy, App};
use axum::body::{Body, Bytes};
use axum::http::{header, Request};
use axum::response::Response;
use axum::Router;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

#[derive(Debug, Clone)]
struct Hit {
    method: String,
    path: String,
    headers: BTreeMap<String, String>,
    body: Value,
    raw: String,
}

struct MockState {
    hits: StdMutex<Vec<Hit>>,
    device_polls: AtomicUsize,
    token_calls: AtomicUsize,
    token_delay_ms: AtomicUsize,
    issued_access: StdMutex<String>,
    gh_token: String,
    tokens_401: StdMutex<HashSet<String>>,
    always_401: AtomicBool,
    messages_429: AtomicBool,
}

impl MockState {
    fn new() -> Self {
        Self {
            hits: StdMutex::new(Vec::new()),
            device_polls: AtomicUsize::new(0),
            token_calls: AtomicUsize::new(0),
            token_delay_ms: AtomicUsize::new(0),
            issued_access: StdMutex::new("cop-acc-initial".to_owned()),
            gh_token: "ghu-refresh-value".to_owned(),
            tokens_401: StdMutex::new(HashSet::new()),
            always_401: AtomicBool::new(false),
            messages_429: AtomicBool::new(false),
        }
    }

    fn hits_for(&self, path: &str) -> Vec<Hit> {
        self.hits
            .lock()
            .unwrap()
            .iter()
            .filter(|h| h.path == path)
            .cloned()
            .collect()
    }
}

fn sse_bytes_pieces(s: &str, step: usize) -> Body {
    let raw = s.as_bytes();
    let chunks: Vec<Result<Bytes, std::io::Error>> = raw
        .chunks(step.max(1))
        .map(|c| Ok(Bytes::copy_from_slice(c)))
        .collect();
    Body::from_stream(futures::stream::iter(chunks))
}

fn chat_sse(
    id: &str,
    model: &str,
    content: Option<&str>,
    tool: Option<(&str, &str, &str)>,
    finish: &str,
) -> String {
    let mut frames = Vec::new();
    let first = json!({"id": id, "object": "chat.completion.chunk", "created": 1, "model": model, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": null}]});
    frames.push(format!("data: {}\n\n", first));
    if let Some(c) = content {
        for ch in c.chars() {
            let t = ch.to_string();
            let f = json!({"id": id, "object": "chat.completion.chunk", "created": 1, "model": model, "choices": [{"index": 0, "delta": {"content": t}, "finish_reason": null}]});
            frames.push(format!("data: {}\n\n", f));
        }
    }
    if let Some((cid, name, args)) = tool {
        let cut = args.len() / 2;
        let d1 = json!({"id": id, "object": "chat.completion.chunk", "created": 1, "model": model, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": cid, "type": "function", "function": {"name": name, "arguments": ""}}]}, "finish_reason": null}]});
        let d2 = json!({"id": id, "object": "chat.completion.chunk", "created": 1, "model": model, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": &args[..cut]}}]}, "finish_reason": null}]});
        let d3 = json!({"id": id, "object": "chat.completion.chunk", "created": 1, "model": model, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": &args[cut..]}}]}, "finish_reason": null}]});
        for f in [d1, d2, d3] {
            frames.push(format!("data: {f}\n\n"));
        }
    }
    let last = json!({"id": id, "object": "chat.completion.chunk", "created": 1, "model": model, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15, "prompt_tokens_details": {"cached_tokens": 2}}});
    frames.push(format!("data: {last}\n\n"));
    frames.push("data: [DONE]\n\n".to_owned());
    frames.concat()
}

fn anthropic_payload(model: &str, tool: bool, stream: bool) -> (String, String) {
    let tool_id = "toolu_abc";
    let tool_args = "{\"city\":\"Paris\"}";
    if !stream {
        let content = if tool {
            json!([{"type": "text", "text": "checking"}, {"type": "tool_use", "id": tool_id, "name": "get_weather", "input": {"city": "Paris"}}])
        } else {
            json!([{"type": "text", "text": "OK"}])
        };
        let v = json!({
            "id": "msg_mock1", "type": "message", "role": "assistant", "model": model, "content": content,
            "stop_reason": if tool { "tool_use" } else { "end_turn" },
            "usage": {"input_tokens": 7, "cache_read_input_tokens": 3, "cache_creation_input_tokens": 1, "output_tokens": 4}
        });
        return ("application/json".to_owned(), v.to_string());
    }
    let mut s = String::from(
        ": ping\n\nevent: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_mock1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"MODEL\",\"content\":[],\"usage\":{\"input_tokens\":7,\"cache_read_input_tokens\":3,\"cache_creation_input_tokens\":1,\"output_tokens\":0}}}\n\n",
    );
    s = s.replace("MODEL", model);
    if tool {
        s.push_str("data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"check\"}}\n\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n");
        let half = tool_args.len() / 2;
        s.push_str(&format!("data: {{\"type\":\"content_block_start\",\"index\":2,\"content_block\":{{\"type\":\"tool_use\",\"id\":\"{tool_id}\",\"name\":\"get_weather\",\"input\":{{}}}}}}\n\n"));
        s.push_str(&format!("data: {{\"type\":\"content_block_delta\",\"index\":2,\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":{}}}}}\n\n", json!(&tool_args[..half])));
        s.push_str(&format!("data: {{\"type\":\"content_block_delta\",\"index\":2,\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":{}}}}}\n\n", json!(&tool_args[half..])));
        s.push_str("data: {\"type\":\"content_block_stop\",\"index\":2}\n\n");
    } else {
        s.push_str("data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"OK\"}}\n\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n");
    }
    let reason = if tool { "tool_use" } else { "end_turn" };
    s.push_str(&format!("data: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"{reason}\"}},\"usage\":{{\"output_tokens\":4}}}}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"));
    ("text/event-stream".to_owned(), s)
}

fn responses_payload(model: &str, tool: bool, stream: bool) -> (String, String) {
    let args = "{\"city\":\"Paris\"}";
    if !stream {
        let output = if tool {
            json!([{"type": "function_call", "id": "fc_item_1", "call_id": "call_xyz_1", "name": "get_weather", "arguments": args}])
        } else {
            json!([{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "OK"}]}])
        };
        let v = json!({
            "id": "resp_mock1", "object": "response", "status": "completed", "model": model, "output": output,
            "usage": {"input_tokens": 12, "output_tokens": 4, "total_tokens": 16, "input_tokens_details": {"cached_tokens": 5}}
        });
        return ("application/json".to_owned(), v.to_string());
    }
    let mut s = format!(
        "event: response.created\ndata: {{\"type\":\"response.created\",\"response\":{{\"id\":\"resp_mock1\",\"model\":\"{model}\"}}}}\n\n"
    );
    if tool {
        s.push_str("event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":1,\"item\":{\"type\":\"function_call\",\"id\":\"fc_item_1\",\"call_id\":\"call_xyz_1\",\"name\":\"get_weather\"}}\n\n");
        s.push_str(&format!("data: {{\"type\":\"response.function_call_arguments.delta\",\"output_index\":1,\"delta\":{}}}\n\n", json!(&args[..7])));
        s.push_str(&format!("data: {{\"type\":\"response.function_call_arguments.delta\",\"output_index\":1,\"delta\":{}}}\n\n", json!(&args[7..])));
        s.push_str(&format!("data: {{\"type\":\"response.function_call_arguments.done\",\"output_index\":1,\"arguments\":{}}}\n\n", json!(args)));
        s.push_str(&format!("data: {{\"type\":\"response.output_item.done\",\"output_index\":1,\"item\":{{\"type\":\"function_call\",\"id\":\"fc_item_1\",\"call_id\":\"call_xyz_1\",\"name\":\"get_weather\",\"arguments\":{}}}}}\n\n", json!(args)));
    } else {
        s.push_str("data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"message\",\"id\":\"m1\"}}\n\n");
        s.push_str("data: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"delta\":\"O\"}\n\ndata: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"delta\":\"K\"}\n\n");
        s.push_str("data: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"OK\"}]}}\n\n");
    }
    let out_items = if tool {
        json!([{"type": "function_call", "id": "fc_item_1", "call_id": "call_xyz_1", "name": "get_weather", "arguments": args}])
    } else {
        json!([{"type": "message", "content": [{"type": "output_text", "text": "OK"}]}])
    };
    let done = json!({"type": "response.completed", "response": {"status": "completed", "output": out_items, "usage": {"input_tokens": 12, "output_tokens": 4, "total_tokens": 16, "input_tokens_details": {"cached_tokens": 5}}}});
    s.push_str(&format!("data: {done}\n\n"));
    ("text/event-stream".to_owned(), s)
}

fn has_tool_result_in_chat(v: &Value) -> bool {
    v.get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .any(|m| m.get("role").and_then(Value::as_str) == Some("tool"))
}

async fn mock_handler(
    axum::extract::State(st): axum::extract::State<Arc<MockState>>,
    req: Request<Body>,
) -> Response {
    let method = req.method().as_str().to_owned();
    let path = req.uri().path().to_owned();
    let mut headers = BTreeMap::new();
    for (k, v) in req.headers() {
        headers.insert(
            k.as_str().to_ascii_lowercase(),
            v.to_str().unwrap_or("").to_owned(),
        );
    }
    let bytes = axum::body::to_bytes(req.into_body(), 10 << 20)
        .await
        .unwrap_or_default();
    let raw = String::from_utf8_lossy(&bytes).into_owned();
    let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    let hit = Hit {
        method: method.clone(),
        path: path.clone(),
        headers: headers.clone(),
        body: body.clone(),
        raw: raw.clone(),
    };
    st.hits.lock().unwrap().push(hit);

    let json_resp = |status: u16, v: Value| {
        Response::builder()
            .status(status)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(v.to_string()))
            .unwrap()
    };

    match (method.as_str(), path.as_str()) {
        ("POST", "/login/device/code") => {
            assert!(st
                .hits
                .lock()
                .unwrap()
                .last()
                .unwrap()
                .raw
                .contains("client_id="));
            return json_resp(
                200,
                json!({
                    "device_code": "dev-code-xyz", "user_code": "WXYZ-1234",
                    "verification_uri": format!("http://{}/login/device", headers.get("host").cloned().unwrap_or_default()),
                    "expires_in": 60, "interval": 0.02
                }),
            );
        }
        ("POST", "/login/oauth/access_token") => {
            let n = st.device_polls.fetch_add(1, Ordering::SeqCst);
            return match n {
                0 => json_resp(200, json!({"error": "authorization_pending"})),
                1 => json_resp(200, json!({"error": "slow_down", "interval": 0.02})),
                _ => json_resp(
                    200,
                    json!({"access_token": st.gh_token, "token_type": "bearer"}),
                ),
            };
        }
        ("GET", "/copilot_internal/v2/token") => {
            assert_eq!(
                headers.get("authorization").map(String::as_str),
                Some(format!("Bearer {}", st.gh_token).as_str())
            );
            assert!(headers
                .get("user-agent")
                .map(|s| s.starts_with("GitHubCopilotChat/"))
                .unwrap_or(false));
            let n = st.token_calls.fetch_add(1, Ordering::SeqCst);
            let delay = st.token_delay_ms.load(Ordering::SeqCst);
            if delay > 0 {
                tokio::time::sleep(Duration::from_millis(delay as u64)).await;
            }
            let access = st.issued_access.lock().unwrap().clone();
            let _ = n;
            return json_resp(
                200,
                json!({"token": access, "expires_at": db::now() + 3600}),
            );
        }
        ("GET", "/models") => {
            return json_resp(
                200,
                json!({"data": [
                    {"id": "gpt-up", "name": "GPT Up", "model_picker_enabled": true, "policy": {"state": "enabled"}, "capabilities": {"type": "chat", "supports": {"tool_calls": true}}},
                    {"id": "claude-up", "name": "Claude Up", "model_picker_enabled": true, "policy": {"state": "unconfigured"}, "capabilities": {"type": "chat", "supports": {"tool_calls": true, "vision": true}}},
                    {"id": "emb-1", "name": "Emb", "model_picker_enabled": false, "capabilities": {"type": "embeddings"}}
                ]}),
            );
        }
        ("POST", p) if p.starts_with("/models/") && p.ends_with("/policy") => {
            assert_eq!(body["state"], "enabled");
            assert_eq!(
                headers.get("openai-intent").map(String::as_str),
                Some("chat-policy")
            );
            assert_eq!(
                headers.get("x-interaction-type").map(String::as_str),
                Some("chat-policy")
            );
            return json_resp(200, json!({"policy": {"state": "enabled"}}));
        }
        _ => {}
    }

    if path == "/openai/chat/completions" {
        assert_eq!(
            headers.get("authorization").map(String::as_str),
            Some("Bearer fallback-key")
        );
        return json_resp(
            200,
            json!({
                "id": "fb1", "object": "chat.completion", "created": 1, "model": body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "fallback-ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}
            }),
        );
    }

    if matches!(
        path.as_str(),
        "/chat/completions" | "/v1/messages" | "/responses"
    ) {
        let bearer = headers
            .get("authorization")
            .and_then(|s| s.strip_prefix("Bearer "))
            .unwrap_or("");
        if st.always_401.load(Ordering::SeqCst) || st.tokens_401.lock().unwrap().contains(bearer) {
            return json_resp(
                401,
                json!({"error": {"message": "expired credential", "type": "invalid_request_error"}}),
            );
        }
        if (path == "/v1/messages" || path == "/chat/completions")
            && body.get("model").and_then(Value::as_str) == Some("only-resp")
        {
            return json_resp(
                400,
                json!({"type": "error", "error": {"type": "invalid_request_error", "message": "model not supported on messages"}}),
            );
        }
        if path == "/v1/messages" && st.messages_429.load(Ordering::SeqCst) {
            return json_resp(
                429,
                json!({"type": "error", "error": {"type": "rate_limit_error", "message": "anthropic seat rate limit"}}),
            );
        }
        let model = body
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_owned();
        assert!(
            !model.contains('/'),
            "upstream model must not keep provider prefix: {model}"
        );
        let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
        let has_tools = body
            .get("tools")
            .and_then(Value::as_array)
            .map(|a| !a.is_empty())
            .unwrap_or(false);
        let tool = ((has_tools && body.get("tool_choice").is_none())
            || raw.contains("tool-please"))
            && !has_tool_result_in_chat(&body)
            && !raw.contains("function_call_output")
            && !raw.contains("\"tool_result\"");
        let (ct, payload) = match path.as_str() {
            "/chat/completions" => {
                if stream {
                    let s = if tool {
                        chat_sse(
                            "c1",
                            &model,
                            Some("checking"),
                            Some(("call_cc_1", "get_weather", "{\"city\":\"Paris\"}")),
                            "tool_calls",
                        )
                    } else {
                        chat_sse("c1", &model, Some("OK"), None, "stop")
                    };
                    ("text/event-stream", s)
                } else {
                    let msg = if tool {
                        json!({"role": "assistant", "content": null, "tool_calls": [{"id": "call_cc_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]})
                    } else {
                        json!({"role": "assistant", "content": "OK"})
                    };
                    ("application/json", json!({
                        "id": "c1", "object": "chat.completion", "created": 1, "model": model, "choices": [{"index": 0, "message": msg, "finish_reason": if tool { "tool_calls" } else { "stop" }}],
                        "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15, "prompt_tokens_details": {"cached_tokens": 2}}
                    }).to_string())
                }
            }
            "/v1/messages" => {
                let (ct, s) = anthropic_payload(&model, tool, stream);
                return Response::builder()
                    .status(200)
                    .header(header::CONTENT_TYPE, ct)
                    .body(if stream {
                        sse_bytes_pieces(&s, 7)
                    } else {
                        Body::from(s)
                    })
                    .unwrap();
            }
            _ => {
                let (ct, s) = responses_payload(&model, tool, stream);
                return Response::builder()
                    .status(200)
                    .header(header::CONTENT_TYPE, ct)
                    .body(if stream {
                        sse_bytes_pieces(&s, 5)
                    } else {
                        Body::from(s)
                    })
                    .unwrap();
            }
        };
        return Response::builder()
            .status(200)
            .header(header::CONTENT_TYPE, ct)
            .body(Body::from(payload))
            .unwrap();
    }

    json_resp(
        404,
        json!({"error": {"message": format!("no mock route for {method} {path}")}}),
    )
}

async fn start_mock() -> (String, Arc<MockState>, tokio::task::JoinHandle<()>) {
    let st = Arc::new(MockState::new());
    let app = Router::new().fallback(mock_handler).with_state(st.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (format!("http://{addr}"), st, handle)
}

struct TestGateway {
    base: String,
    dir: PathBuf,
    app: Arc<App>,
    plain: String,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for TestGateway {
    fn drop(&mut self) {
        self.task.abort();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

async fn start_gateway(config_toml: &str, state_subdir: &str) -> TestGateway {
    let dir = std::env::temp_dir().join(format!(
        "gw-copilot-int-{}-{}",
        state_subdir,
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let cfg_path = dir.join("model-gateway.toml");
    std::fs::write(&cfg_path, config_toml).unwrap();
    let cfg = Arc::new(crate::config::SharedConfig::open(cfg_path).unwrap());
    let state_dir = dir.join("state");
    std::fs::create_dir_all(&state_dir).unwrap();
    let app = Arc::new(App {
        cfg: cfg.clone(),
        db: db::Db::open_in_dir(&state_dir).unwrap(),
        http: reqwest::Client::builder().no_proxy().build().unwrap(),
        bodies_dir: None,
        marks: marks::Marks::default(),
        clock: clock::Clock::default(),
        tokens: auth::TokenManager::default(),
        state_dir: state_dir.clone(),
    });
    let (_row, plain) = db::issue_token(&app.db, "task-cop", "sandbar", 600).unwrap();
    let router = Router::new().fallback(proxy::proxy).with_state(app.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let task = tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });
    TestGateway {
        base: format!("http://{addr}"),
        dir,
        app,
        plain,
        task,
    }
}

fn write_creds(path: &Path, refresh: &str, access: &str, expires_at: i64) {
    let c = auth::Credentials {
        version: 1,
        domain: "github.com".to_owned(),
        enterprise_domain: None,
        client_id: crate::config::DEFAULT_COPILOT_CLIENT_ID.to_owned(),
        refresh: refresh.to_owned(),
        access: access.to_owned(),
        expires_at_unix: expires_at,
        updated_at: Some(db::now()),
    };
    auth::save_credentials(path, &c).unwrap();
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().no_proxy().build().unwrap()
}

fn collect_sse_chunks(bytes: &[u8]) -> (Vec<Value>, usize) {
    let text = String::from_utf8_lossy(bytes);
    let mut out = Vec::new();
    let mut done = 0;
    for block in text.split("\n\n") {
        for line in block.lines() {
            if let Some(rest) = line.strip_prefix("data:") {
                let d = rest.trim();
                if d == "[DONE]" {
                    done += 1;
                } else if let Ok(v) = serde_json::from_str::<Value>(d) {
                    out.push(v);
                }
            }
        }
    }
    (out, done)
}

fn usage_rows(app: &App) -> Vec<(i64, String, i64, i64, i64, String, String)> {
    let conn = app.db.lock();
    let mut stmt = conn.prepare("SELECT status, class, COALESCE(prompt_tokens, 0), COALESCE(completion_tokens, 0), COALESCE(cache_read_tokens, 0), provider, moves FROM usage ORDER BY id").unwrap();
    let rows = stmt
        .query_map([], |r| {
            Ok((
                r.get(0)?,
                r.get(1)?,
                r.get(2)?,
                r.get(3)?,
                r.get(4)?,
                r.get(5)?,
                r.get(6)?,
            ))
        })
        .unwrap();
    rows.map(|r| r.unwrap()).collect()
}

#[tokio::test]
async fn oauth_device_flow_persists_0600_and_refresh_token_survives_refresh() {
    let (mock_base, st, _srv) = start_mock().await;
    let dir = std::env::temp_dir().join(format!("cop-oauth-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let cred_path = dir.join("copilot-oauth.json");
    let provider: Provider = toml::from_str(&format!(
        "name = \"copilot\"\nkind = \"copilot\"\noauth_login_base = \"{mock_base}\"\ngithub_api_base = \"{mock_base}\"\ncopilot_api_base = \"{mock_base}\"\n"
    )).unwrap();
    let http = client();
    let dev = auth::request_device_code(
        &http,
        &provider.oauth_login_base(),
        provider.oauth_client_id(),
        provider.oauth_scope(),
    )
    .await
    .unwrap();
    assert_eq!(dev.user_code, "WXYZ-1234");
    assert_eq!(auth::trusted_http_url("http://evil.example.com/x"), None);
    assert_eq!(
        auth::trusted_http_url("https://github.com/login/device").as_deref(),
        Some("https://github.com/login/device")
    );
    let refresh = auth::poll_device_token(
        &http,
        &provider.oauth_login_base(),
        provider.oauth_client_id(),
        &dev,
    )
    .await
    .unwrap();
    assert_eq!(refresh, st.gh_token);
    assert!(
        st.device_polls.load(Ordering::SeqCst) >= 3,
        "pending and slow_down polls both handled"
    );
    let (access, exp) = auth::exchange_copilot_token(&http, &provider, &refresh)
        .await
        .unwrap();
    let cred = auth::Credentials {
        version: 1,
        domain: "github.com".into(),
        enterprise_domain: None,
        client_id: provider.oauth_client_id().into(),
        refresh: refresh.clone(),
        access: access.clone(),
        expires_at_unix: exp,
        updated_at: Some(db::now()),
    };
    auth::save_credentials(&cred_path, &cred).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            std::fs::metadata(&cred_path).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }
    *st.issued_access.lock().unwrap() = "cop-acc-after-refresh".to_owned();
    write_creds(&cred_path, &st.gh_token, &access, db::now() - 400);
    let tm = auth::TokenManager::default();
    let got = tm
        .access_token(&http, &provider, &cred_path, false, None)
        .await
        .unwrap();
    assert_eq!(got, "cop-acc-after-refresh");
    let disk = auth::load_credentials(&cred_path).unwrap();
    assert_eq!(
        disk.refresh, st.gh_token,
        "refresh token never overwritten with copilot access token"
    );
    assert_eq!(disk.access, "cop-acc-after-refresh");
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn single_flight_refresh_eight_concurrent_requests_one_token_call() {
    let (mock_base, st, _srv) = start_mock().await;
    st.token_delay_ms.store(120, Ordering::SeqCst);
    let cfg_toml = format!(
        "listen_proxy = \"127.0.0.1:0\"\nlisten_admin = \"127.0.0.1:0\"\n[[provider]]\nname = \"copilot\"\nkind = \"copilot\"\nbase_url = \"auto\"\nmodels = [\"m1\"]\ncopilot_api_base = \"{mock_base}\"\ngithub_api_base = \"{mock_base}\"\n"
    );
    let gw = start_gateway(&cfg_toml, "single").await;
    let cred_path = gw.dir.join("copilot-oauth.json");
    write_creds(&cred_path, &st.gh_token, "expired-access", db::now() - 1000);

    let mut handles = Vec::new();
    for _ in 0..8 {
        let base = gw.base.clone();
        let plain = gw.plain.clone();
        handles.push(tokio::spawn(async move {
            client()
                .post(format!("{base}/v1/chat/completions"))
                .bearer_auth(plain)
                .json(&json!({"model": "m1", "messages": [{"role": "user", "content": "hi"}]}))
                .send()
                .await
                .unwrap()
        }));
    }
    for h in handles {
        let resp = h.await.unwrap();
        assert_eq!(resp.status(), 200);
        assert_eq!(
            resp.json::<Value>().await.unwrap()["choices"][0]["message"]["content"],
            "OK"
        );
    }
    assert_eq!(
        st.token_calls.load(Ordering::SeqCst),
        1,
        "8 concurrent expired-token requests trigger exactly one refresh"
    );
    assert_eq!(st.hits_for("/chat/completions").len(), 8);
}

#[tokio::test]
async fn cached_token_401_refreshes_and_retries_once_or_fails_authentication() {
    let (mock_base, st, _srv) = start_mock().await;
    let cfg_toml = format!(
        "listen_proxy = \"127.0.0.1:0\"\nlisten_admin = \"127.0.0.1:0\"\n[[provider]]\nname = \"copilot\"\nkind = \"copilot\"\nbase_url = \"auto\"\nmodels = [\"m1\"]\ncopilot_api_base = \"{mock_base}\"\ngithub_api_base = \"{mock_base}\"\n"
    );
    let gw = start_gateway(&cfg_toml, "401").await;
    let cred_path = gw.dir.join("copilot-oauth.json");
    write_creds(&cred_path, &st.gh_token, "acc-stale", db::now() + 3600);
    st.tokens_401.lock().unwrap().insert("acc-stale".to_owned());
    *st.issued_access.lock().unwrap() = "acc-fresh".to_owned();

    let r1 = client()
        .post(format!("{}/v1/chat/completions", gw.base))
        .bearer_auth(&gw.plain)
        .json(&json!({"model": "m1", "messages": [{"role": "user", "content": "hi"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(r1.status(), 200);
    assert_eq!(
        st.token_calls.load(Ordering::SeqCst),
        1,
        "401 triggers one forced refresh"
    );
    let chats = st.hits_for("/chat/completions");
    assert_eq!(chats.len(), 2);
    assert_eq!(
        chats[0].headers.get("authorization").map(String::as_str),
        Some("Bearer acc-stale")
    );
    assert_eq!(
        chats[1].headers.get("authorization").map(String::as_str),
        Some("Bearer acc-fresh")
    );

    st.always_401.store(true, Ordering::SeqCst);
    let calls_before = st.hits_for("/chat/completions").len();
    let token_before = st.token_calls.load(Ordering::SeqCst);
    let r2 = client()
        .post(format!("{}/v1/chat/completions", gw.base))
        .bearer_auth(&gw.plain)
        .json(&json!({"model": "m1", "messages": [{"role": "user", "content": "hi"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(r2.status(), 401);
    assert_eq!(
        st.hits_for("/chat/completions").len(),
        calls_before + 2,
        "retried only once"
    );
    assert_eq!(
        st.token_calls.load(Ordering::SeqCst),
        token_before + 1,
        "forced refresh at most once for the 401"
    );
    tokio::time::sleep(Duration::from_millis(50)).await;
    let rows = usage_rows(&gw.app);
    let last = rows.last().unwrap();
    assert_eq!((last.0, last.1.as_str()), (401, "authentication"));
}

#[tokio::test]
async fn three_protocols_non_stream_and_stream_headers_models_and_usage() {
    let (mock_base, st, _srv) = start_mock().await;
    let cfg_toml = format!(
        r#"listen_proxy = "127.0.0.1:0"
listen_admin = "127.0.0.1:0"
[[provider]]
name = "copilot"
kind = "copilot"
base_url = "{mock_base}"
models = ["gpt-up", "plain", "claude-up"]
rename = {{ "claude-up" = "claude-up" }}
model_apis = {{ "claude-up" = "messages", "gpt-up" = "responses" }}
max_output_tokens = 500
"#
    );
    let gw = start_gateway(&cfg_toml, "3api").await;
    let cred_path = gw.dir.join("copilot-oauth.json");
    write_creds(
        &cred_path,
        &st.gh_token,
        "cop-acc-initial",
        db::now() + 3600,
    );

    let unauth = client()
        .post(format!("{}/v1/chat/completions", gw.base))
        .json(&json!({"model": "plain", "messages": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(
        unauth.status(),
        401,
        "task-bound gateway bearer token required"
    );
    let total_hits_before = st.hits.lock().unwrap().len();

    for (model, upstream_path, stream) in [
        ("plain", "/chat/completions", false),
        ("plain", "/chat/completions", true),
        ("copilot/plain", "/chat/completions", false),
        ("claude-up", "/v1/messages", false),
        ("claude-up", "/v1/messages", true),
        ("gpt-up", "/responses", false),
        ("gpt-up", "/responses", true),
    ] {
        let resp = client()
            .post(format!("{}/v1/chat/completions", gw.base))
            .bearer_auth(&gw.plain)
            .json(&json!({
                "model": model, "max_tokens": 900, "stream": stream,
                "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "Reply with exactly: OK"}],
                "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
                "tool_choice": "none"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200, "model {model} stream {stream}");
        let bytes = resp.bytes().await.unwrap();
        if stream {
            let (chunks, done) = collect_sse_chunks(&bytes);
            assert_eq!(
                done,
                1,
                "exactly one [DONE]: {}",
                String::from_utf8_lossy(&bytes)
            );
            let text: String = chunks
                .iter()
                .filter_map(|c| {
                    c.pointer("/choices/0/delta/content")
                        .and_then(Value::as_str)
                })
                .collect();
            assert_eq!(text, "OK");
            assert!(chunks
                .iter()
                .any(|c| c["choices"][0]["finish_reason"] == "stop"));
        } else {
            let v: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(v["object"], "chat.completion");
            assert_eq!(v["choices"][0]["message"]["content"], "OK");
        }
        let hits = st.hits_for(upstream_path);
        let last = hits.last().unwrap();
        assert_eq!(
            last.headers.get("authorization").map(String::as_str),
            Some("Bearer cop-acc-initial")
        );
        assert_eq!(
            last.headers.get("user-agent").map(String::as_str),
            Some("GitHubCopilotChat/0.35.0")
        );
        assert_eq!(
            last.headers.get("editor-version").map(String::as_str),
            Some("vscode/1.107.0")
        );
        assert_eq!(
            last.headers
                .get("editor-plugin-version")
                .map(String::as_str),
            Some("copilot-chat/0.35.0")
        );
        assert_eq!(
            last.headers
                .get("copilot-integration-id")
                .map(String::as_str),
            Some("vscode-chat")
        );
        assert_eq!(
            last.headers.get("x-initiator").map(String::as_str),
            Some("user")
        );
        assert_eq!(
            last.headers.get("openai-intent").map(String::as_str),
            Some("conversation-edits")
        );
        assert_eq!(
            last.body.get("stream").and_then(Value::as_bool),
            Some(stream)
        );
        match upstream_path {
            "/chat/completions" => {
                assert_eq!(last.body["model"], "plain");
                assert!(last.body["max_tokens"].as_u64().unwrap() <= 500);
            }
            "/v1/messages" => {
                assert_eq!(last.body["model"], "claude-up");
                assert_eq!(
                    last.headers.get("anthropic-version").map(String::as_str),
                    Some("2023-06-01")
                );
                assert!(
                    last.body.get("stream_options").is_none()
                        && last.body.get("reasoning_effort").is_none()
                        && last.body.get("thinking").is_none()
                );
            }
            _ => {
                assert_eq!(last.body["model"], "gpt-up");
                assert_eq!(last.body["store"], false);
                assert_eq!(last.body["max_output_tokens"], 500);
                assert!(
                    last.body.get("stream_options").is_none()
                        && last.body.get("max_tokens").is_none()
                );
                assert!(
                    last.body["tools"][0].get("name").is_some()
                        && last.body["tools"][0].get("function").is_none()
                );
            }
        }
    }
    assert_eq!(
        st.hits_for("/v1/chat/completions").len(),
        0,
        "no double /v1 upstream path"
    );
    assert_eq!(st.hits_for("/v1/responses").len(), 0);
    assert!(st.hits.lock().unwrap().len() > total_hits_before);

    tokio::time::sleep(Duration::from_millis(100)).await;
    let rows = usage_rows(&gw.app);
    assert!(
        rows.len() >= 7,
        "each of the 7 upstream calls recorded a usage row: {rows:?}"
    );
    for r in &rows {
        assert_eq!((r.0, r.1.as_str()), (200, "succeeded"), "{r:?}");
        assert!(
            r.2 > 0 && r.3 > 0,
            "prompt/completion tokens nonzero: {r:?}"
        );
    }
    let msgs_cached: Vec<i64> = rows.iter().filter(|r| r.4 == 3).map(|r| r.4).collect();
    let resp_cached: Vec<i64> = rows.iter().filter(|r| r.4 == 5).map(|r| r.4).collect();
    assert_eq!(
        msgs_cached.len(),
        2,
        "anthropic cache_read 3 recorded on non-stream and stream rows: {rows:?}"
    );
    assert_eq!(
        resp_cached.len(),
        2,
        "responses cached subset 5 recorded on non-stream and stream rows: {rows:?}"
    );
}

#[tokio::test]
async fn dynamic_headers_vision_agent_initiator_and_tool_index_mapping() {
    let (mock_base, st, _srv) = start_mock().await;
    let cfg_toml = format!(
        "listen_proxy = \"127.0.0.1:0\"\nlisten_admin = \"127.0.0.1:0\"\n[[provider]]\nname = \"copilot\"\nkind = \"copilot\"\nbase_url = \"{mock_base}\"\nmodels = [\"claude-up\", \"gpt-up\", \"plain\"]\nmodel_apis = {{ \"claude-up\" = \"messages\", \"gpt-up\" = \"responses\" }}\n"
    );
    let gw = start_gateway(&cfg_toml, "dyn").await;
    write_creds(
        &gw.dir.join("copilot-oauth.json"),
        &st.gh_token,
        "cop-acc-initial",
        db::now() + 3600,
    );

    for model in ["claude-up", "gpt-up", "plain"] {
        for stream in [false, true] {
            let tool_turn = json!({
                "model": model, "stream": stream, "max_tokens": 100,
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]},
                    {"role": "assistant", "content": null, "tool_calls": [{"id": "prev1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "prev1", "content": "warm"}
                ]
            });
            let r = client()
                .post(format!("{}/v1/chat/completions", gw.base))
                .bearer_auth(&gw.plain)
                .json(&tool_turn)
                .send()
                .await
                .unwrap();
            assert_eq!(r.status(), 200);
            let _ = r.bytes().await.unwrap();
            let path = match model {
                "claude-up" => "/v1/messages",
                "gpt-up" => "/responses",
                _ => "/chat/completions",
            };
            let last = st.hits_for(path).last().unwrap().clone();
            assert_eq!(
                last.headers.get("x-initiator").map(String::as_str),
                Some("agent"),
                "last role tool -> agent"
            );
            assert_eq!(
                last.headers
                    .get("copilot-vision-request")
                    .map(String::as_str),
                Some("true"),
                "image in user content triggers vision header"
            );
            assert_eq!(
                last.headers.get("openai-intent").map(String::as_str),
                Some("conversation-edits")
            );

            let first_turn = json!({
                "model": model, "stream": stream, "max_tokens": 100,
                "messages": [{"role": "user", "content": "tool-please"}]
            });
            let resp = client()
                .post(format!("{}/v1/chat/completions", gw.base))
                .bearer_auth(&gw.plain)
                .json(&first_turn)
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), 200);
            assert_eq!(
                st.hits_for(path)
                    .last()
                    .unwrap()
                    .headers
                    .get("x-initiator")
                    .map(String::as_str),
                Some("user"),
                "last role user -> user"
            );
            let bytes = resp.bytes().await.unwrap();
            type CallRow = (u64, String, String, String);
            let (calls, finish): (Vec<CallRow>, Option<String>) = if stream {
                let (chunks, done) = collect_sse_chunks(&bytes);
                assert_eq!(done, 1);
                let mut map: std::collections::BTreeMap<u64, (String, String, String)> =
                    Default::default();
                for c in &chunks {
                    for tc in c
                        .pointer("/choices/0/delta/tool_calls")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                    {
                        let idx = tc["index"].as_u64().unwrap();
                        let e = map
                            .entry(idx)
                            .or_insert_with(|| (String::new(), String::new(), String::new()));
                        if let Some(id) = tc
                            .get("id")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            e.0 = id.to_owned();
                        }
                        if let Some(n) = tc
                            .pointer("/function/name")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            e.1 = n.to_owned();
                        }
                        e.2.push_str(
                            tc.pointer("/function/arguments")
                                .and_then(Value::as_str)
                                .unwrap_or(""),
                        );
                    }
                }
                let calls = map
                    .into_iter()
                    .map(|(i, (id, n, a))| (i, id, n, a))
                    .collect();
                let f = chunks
                    .iter()
                    .filter_map(|c| c["choices"][0]["finish_reason"].as_str())
                    .next_back()
                    .map(str::to_owned);
                (calls, f)
            } else {
                let v: Value = serde_json::from_slice(&bytes).unwrap();
                let calls = v
                    .pointer("/choices/0/message/tool_calls")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .enumerate()
                    .map(|(i, tc)| {
                        (
                            i as u64,
                            tc["id"].as_str().unwrap_or("").to_owned(),
                            tc.pointer("/function/name")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_owned(),
                            tc.pointer("/function/arguments")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_owned(),
                        )
                    })
                    .collect();
                (
                    calls,
                    v.pointer("/choices/0/finish_reason")
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                )
            };
            assert_eq!(
                finish.as_deref(),
                Some("tool_calls"),
                "model {model} stream {stream}"
            );
            assert_eq!(
                calls.len(),
                1,
                "exactly one tool call (no duplicated args/items): {calls:?}"
            );
            assert_eq!(calls[0].0, 0);
            if model == "gpt-up" {
                assert_eq!(
                    calls[0].1, "call_xyz_1",
                    "responses bridge uses call_id verbatim, never item id fc_item_1"
                );
            }
            assert_eq!(
                serde_json::from_str::<Value>(&calls[0].3).unwrap(),
                json!({"city": "Paris"})
            );
        }
    }

    let body = json!({ // Round-trip tool loop correlation across all 3 bridges, checking upstream tool_result / function_call_output correlation and exact call_id preservation.
        "model": "gpt-up", "stream": false, "max_tokens": 32,
        "messages": [
            {"role": "user", "content": "tool-please"},
            {"role": "assistant", "tool_calls": [{"id": "call_xyz_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]},
            {"role": "tool", "tool_call_id": "call_xyz_1", "content": "sunny"}
        ]
    });
    let r = client()
        .post(format!("{}/v1/chat/completions", gw.base))
        .bearer_auth(&gw.plain)
        .json(&body)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    let last = st.hits_for("/responses").last().unwrap().clone();
    let input = last.body["input"].as_array().unwrap();
    let fc = input.iter().find(|i| i["type"] == "function_call").unwrap();
    let fo = input
        .iter()
        .find(|i| i["type"] == "function_call_output")
        .unwrap();
    assert_eq!(fc["call_id"], "call_xyz_1");
    assert_eq!(fo["call_id"], "call_xyz_1");
    assert_eq!(fo["output"], "sunny");

    let mbody = json!({
        "model": "claude-up", "stream": false, "max_tokens": 32,
        "messages": [
            {"role": "user", "content": "tool-please"},
            {"role": "assistant", "tool_calls": [{"id": "toolu_abc", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]},
            {"role": "tool", "tool_call_id": "toolu_abc", "content": "sunny"},
            {"role": "tool", "tool_call_id": "toolu_2", "content": "cloudy"}
        ]
    });
    let r = client()
        .post(format!("{}/v1/chat/completions", gw.base))
        .bearer_auth(&gw.plain)
        .json(&mbody)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    let last = st.hits_for("/v1/messages").last().unwrap().clone();
    let user_tools = last.body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|m| {
            m["role"] == "user"
                && m["content"]
                    .as_array()
                    .is_some_and(|c| c.iter().any(|b| b["type"] == "tool_result"))
        })
        .collect::<Vec<_>>();
    assert_eq!(
        user_tools.len(),
        1,
        "consecutive tool results coalesced into one user message"
    );
    assert_eq!(user_tools[0]["content"].as_array().unwrap().len(), 2);
}

#[tokio::test]
async fn messages_429_normalized_and_failover_works_like_openai() {
    let (mock_base, st, _srv) = start_mock().await;
    st.messages_429.store(true, Ordering::SeqCst);
    let cfg_toml = format!(
        "listen_proxy = \"127.0.0.1:0\"\nlisten_admin = \"127.0.0.1:0\"\n[[provider]]\nname = \"copilot\"\nkind = \"copilot\"\nbase_url = \"{mock_base}\"\nmodels = [\"shared\"]\nmodel_apis = {{ \"shared\" = \"messages\" }}\n[[provider]]\nname = \"fallback\"\nbase_url = \"{mock_base}/openai\"\napi_key = \"fallback-key\"\nmodels = [\"shared\"]\n"
    );
    let gw = start_gateway(&cfg_toml, "quota").await;
    write_creds(
        &gw.dir.join("copilot-oauth.json"),
        &st.gh_token,
        "cop-acc-initial",
        db::now() + 3600,
    );

    let r = client()
        .post(format!("{}/v1/chat/completions", gw.base))
        .bearer_auth(&gw.plain)
        .json(&json!({"model": "shared", "messages": [{"role": "user", "content": "hi"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(
        r.json::<Value>().await.unwrap()["choices"][0]["message"]["content"],
        "fallback-ok"
    );
    tokio::time::sleep(Duration::from_millis(50)).await;
    let rows = usage_rows(&gw.app);
    assert_eq!(rows.len(), 1);
    assert_eq!(
        (rows[0].5.as_str(), rows[0].1.as_str()),
        ("fallback", "succeeded")
    );
    assert_ne!(
        rows[0].6, "[]",
        "failover from copilot messages 429 recorded as a move"
    );

    let cfg2 = format!( // Without fallback source, copilot messages 429 ends as quota with OpenAI-shaped error body.
        "listen_proxy = \"127.0.0.1:0\"\nlisten_admin = \"127.0.0.1:0\"\n[[provider]]\nname = \"copilot\"\nkind = \"copilot\"\nbase_url = \"{mock_base}\"\nmodels = [\"shared\"]\nmodel_apis = {{ \"shared\" = \"messages\" }}\n"
    );
    let gw2 = start_gateway(&cfg2, "quota2").await;
    write_creds(
        &gw2.dir.join("copilot-oauth.json"),
        &st.gh_token,
        "cop-acc-initial",
        db::now() + 3600,
    );
    let r2 = client()
        .post(format!("{}/v1/chat/completions", gw2.base))
        .bearer_auth(&gw2.plain)
        .json(&json!({"model": "shared", "messages": [{"role": "user", "content": "hi"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(r2.status(), 429);
    let v: Value = r2.json().await.unwrap();
    assert!(
        v["error"]["message"].is_string(),
        "Anthropic error converted to OpenAI error object: {v}"
    );
    tokio::time::sleep(Duration::from_millis(50)).await;
    let rows2 = usage_rows(&gw2.app);
    assert_eq!((rows2[0].0, rows2[0].1.as_str()), (429, "quota"));
}

#[tokio::test]
async fn cli_models_policy_probe_and_login_flags_offline() {
    let (mock_base, st, _srv) = start_mock().await;
    let cfg_path_str = format!(
        "listen_proxy = \"127.0.0.1:0\"\nlisten_admin = \"127.0.0.1:0\"\n[[provider]]\nname = \"copilot\"\nkind = \"copilot\"\nbase_url = \"{mock_base}\"\ncopilot_api_base = \"{mock_base}\"\ngithub_api_base = \"{mock_base}\"\noauth_login_base = \"{mock_base}\"\nmodels = [\"gpt-up\", \"claude-up\", \"only-resp\"]\nmodel_apis = {{ \"gpt-up\" = \"responses\", \"only-resp\" = \"messages\" }}\n"
    );
    let gw = start_gateway(&cfg_path_str, "cli").await;
    let config_path = gw.dir.join("model-gateway.toml");
    let cred_path = gw.dir.join("copilot-oauth.json");
    write_creds(
        &cred_path,
        &st.gh_token,
        "cop-acc-initial",
        db::now() + 3600,
    );

    cli::run(
        cli::CopilotCommand::Models {
            config: Some(config_path.clone()),
            json: true,
        },
        &gw.app.state_dir,
    )
    .await
    .unwrap();
    cli::run(
        cli::CopilotCommand::Policy {
            model_id: "claude-up".to_owned(),
            enable: true,
            config: Some(config_path.clone()),
        },
        &gw.app.state_dir,
    )
    .await
    .unwrap();
    assert_eq!(st.hits_for("/models/claude-up/policy").len(), 1);
    let before_login = st.device_polls.load(Ordering::SeqCst);
    cli::run(
        cli::CopilotCommand::Login {
            config: Some(config_path.clone()),
            domain: None,
            no_probe: false,
            enable_unconfigured_policies: false,
        },
        &gw.app.state_dir,
    )
    .await
    .unwrap();
    assert!(
        st.device_polls.load(Ordering::SeqCst) >= before_login + 3,
        "CLI login ran device flow against local mock only"
    );
    assert_eq!(st.hits_for("/login/device/code").len(), 1);
    let creds = auth::load_credentials(&cred_path).unwrap();
    assert_eq!(creds.refresh, st.gh_token);

    let emit = gw.dir.join("suggested.toml"); // Probe with a wrong default protocol on claude-up (configured completions? configure responses on a completions-only model and use --try-apis).
    cli::run(
        cli::CopilotCommand::Probe {
            config: Some(config_path.clone()),
            model: vec![
                "gpt-up".to_owned(),
                "claude-up".to_owned(),
                "only-resp".to_owned(),
            ],
            all_chat: false,
            try_apis: true,
            tools: true,
            json: true,
            emit_config: Some(emit.clone()),
            enable_policies: false,
        },
        &gw.app.state_dir,
    )
    .await
    .unwrap();
    let written = std::fs::read_to_string(&emit).unwrap();
    let val: toml::Value = toml::from_str(&written).expect("emitted provider TOML parses cleanly");
    let prov = &val["provider"][0];
    assert_eq!(prov["kind"].as_str(), Some("copilot"));
    assert!(
        prov["model_apis"].as_table().is_some_and(|t| t.len() == 3),
        "all models probed to working protocols: {written}"
    );
    assert_eq!(
        prov["model_apis"]["only-resp"].as_str(),
        Some("responses"),
        "--try-apis moved only-resp from messages 400 to responses"
    );
}

#[tokio::test]
async fn multi_turn_tool_loop_round_trips_real_returned_ids_each_protocol() {
    let (mock_base, st, _srv) = start_mock().await;
    let cfg_toml = format!(
        "listen_proxy = \"127.0.0.1:0\"\nlisten_admin = \"127.0.0.1:0\"\n[[provider]]\nname = \"copilot\"\nkind = \"copilot\"\nbase_url = \"{mock_base}\"\nmodels = [\"plain\", \"claude-up\", \"gpt-up\"]\nmodel_apis = {{ \"claude-up\" = \"messages\", \"gpt-up\" = \"responses\" }}\n"
    );
    let gw = start_gateway(&cfg_toml, "loop").await;
    write_creds(
        &gw.dir.join("copilot-oauth.json"),
        &st.gh_token,
        "cop-acc-initial",
        db::now() + 3600,
    );

    for model in ["plain", "claude-up", "gpt-up"] {
        let r1 = client().post(format!("{}/v1/chat/completions", gw.base)).bearer_auth(&gw.plain).json(&json!({
            "model": model, "max_tokens": 32, "messages": [{"role": "user", "content": "tool-please"}]
        })).send().await.unwrap();
        assert_eq!(r1.status(), 200);
        let v1: Value = r1.json().await.unwrap();
        let tc = &v1["choices"][0]["message"]["tool_calls"][0];
        let call_id = tc["id"].as_str().unwrap().to_owned();
        let name = tc["function"]["name"].as_str().unwrap().to_owned();
        let args = tc["function"]["arguments"].as_str().unwrap().to_owned();
        assert!(!call_id.is_empty() && name == "get_weather");

        let r2 = client()
            .post(format!("{}/v1/chat/completions", gw.base))
            .bearer_auth(&gw.plain)
            .json(&json!({
                "model": model, "max_tokens": 32,
                "messages": [
                    {"role": "user", "content": "tool-please"},
                    v1["choices"][0]["message"].clone(),
                    {"role": "tool", "tool_call_id": call_id, "content": "22 degrees"}
                ]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(r2.status(), 200, "round 2 {model}");
        assert_eq!(
            r2.json::<Value>().await.unwrap()["choices"][0]["message"]["content"],
            "OK",
            "round 2 returns final text for {model}"
        );

        let path = match model {
            "claude-up" => "/v1/messages",
            "gpt-up" => "/responses",
            _ => "/chat/completions",
        };
        let last = st.hits_for(path).last().unwrap().clone();
        match model {
            "claude-up" => {
                let tr = last.body["messages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .flat_map(|m| m["content"].as_array().into_iter().flatten())
                    .find(|b| b["type"] == "tool_result")
                    .unwrap();
                assert_eq!(tr["tool_use_id"], json!(call_id));
            }
            "gpt-up" => {
                let fo = last.body["input"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|i| i["type"] == "function_call_output")
                    .unwrap();
                assert_eq!(fo["call_id"], json!(call_id));
            }
            _ => {
                let tool_msg = last.body["messages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|m| m["role"] == "tool")
                    .unwrap();
                assert_eq!(tool_msg["tool_call_id"], json!(call_id));
            }
        }
        let _ = args;
    }

    let models_resp = client()
        .get(format!("{}/v1/models", gw.base))
        .bearer_auth(&gw.plain)
        .send()
        .await
        .unwrap();
    assert_eq!(models_resp.status(), 200);
    let models: Value = models_resp.json().await.unwrap();
    let ids: Vec<&str> = models["data"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|m| m["id"].as_str())
        .collect();
    assert!(
        ids.contains(&"copilot/plain") && ids.contains(&"plain"),
        "GET /v1/models lists copilot models and pin ids: {ids:?}"
    );

    assert!(
        st.hits.lock().unwrap().iter().any(|h| !h.method.is_empty()),
        "method recorded"
    );
}
