//! Admin API on its own loopback listener: issue, revoke, read usage.
//! Loopback is the boundary: the listener is bound to 127.0.0.1 and every peer is
//! checked again here, so a forwarded request from a container is still refused.

use crate::clock::Clock;
use crate::config::SharedConfig;
use crate::db::{self, Db, RevokeOutcome};
use crate::error_json;
use crate::marks::Marks;
use crate::reports;
use axum::extract::{ConnectInfo, Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

const BOT_MESSAGE: &str = "bot must be a trimmed, non-empty name of at most 64 characters";

#[derive(Clone)]
pub struct AdminState {
    pub(crate) db: Db,
    /// The live configuration file: issue reads its default token lifetime, identity its
    /// state, and `POST /admin/reload` forces a read.
    pub(crate) cfg: Arc<SharedConfig>,
    /// The state directory this gateway was started with, as GET /admin/identity reports it.
    pub(crate) state_dir: PathBuf,
    pub(crate) started_at: i64,
    pub(crate) marks: Marks,
    pub(crate) clock: Clock,
}

impl AdminState {
    pub fn new(db: Db, cfg: Arc<SharedConfig>, state_dir: PathBuf, started_at: i64, marks: Marks, clock: Clock) -> AdminState {
        AdminState { db, cfg, state_dir, started_at, marks, clock }
    }
}

pub fn router(db: Db, cfg: Arc<SharedConfig>, state_dir: PathBuf, started_at: i64, marks: Marks, clock: Clock) -> Router {
    Router::new()
        .route("/admin/identity", get(identity))
        .route("/admin/reload", post(reload))
        .route("/admin/tokens", get(list).post(issue))
        .route("/admin/tokens/{id}", delete(revoke))
        .route("/admin/tokens/{id}/usage", get(usage))
        .route("/admin/tokens/{id}/calls", get(calls))
        .route("/admin/usage/rows", get(reports::usage_rows))
        .route("/admin/reports/health", get(reports::health))
        .route("/admin/reports/usage", get(reports::usage))
        .route("/admin/reports/latency", get(reports::latency))
        .layer(axum::middleware::from_fn(loopback_only))
        .with_state(AdminState::new(db, cfg, state_dir, started_at, marks, clock))
}

use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

async fn loopback_only(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    req: axum::extract::Request,
    next: Next,
) -> Response {
    if !peer.ip().is_loopback() {
        return error_json(StatusCode::FORBIDDEN, "admin API serves loopback only");
    }
    next.run(req).await
}

/// Who this gateway is: the state directory it was started with, its pid and start time,
/// and the state of its configuration file. The control plane compares the directory with
/// its own data directory before serving; `config` is `reloaded 12 s ago`, or
/// `stale: <error>` while the file on disk does not load and the configuration read
/// earlier still serves.
async fn identity(State(st): State<AdminState>) -> Response {
    let cfg = st.cfg.snapshot();
    Json(json!({
        "state_dir": st.state_dir.to_string_lossy(),
        "pid": std::process::id(),
        "started_at": st.started_at,
        "config": cfg.state(),
        "config_path": cfg.path.to_string_lossy(),
        "config_loaded_at": cfg.loaded_at,
    }))
    .into_response()
}

/// `POST /admin/reload`: read the configuration file now instead of waiting for the next
/// request's stat. The answer is 200 either way, with `applied` saying whether the file was
/// taken; a file that does not parse or validate is not applied and `config` then says
/// `stale: <error>`, exactly as `/admin/identity` reports it.
async fn reload(State(st): State<AdminState>) -> Response {
    let cfg = st.cfg.force_reload();
    let providers: Vec<&str> = cfg.cfg.providers.iter().map(|p| p.name.as_str()).collect();
    let models: Vec<&str> = cfg.cfg.providers.iter().flat_map(|p| p.models.iter().map(String::as_str)).collect();
    Json(json!({
        "applied": cfg.stale.is_none(),
        "config": cfg.state(),
        "config_path": cfg.path.to_string_lossy(),
        "config_loaded_at": cfg.loaded_at,
        "providers": providers,
        "models": models,
    }))
    .into_response()
}

#[derive(Deserialize)]
struct IssueBody {
    task_id: String,
    project: String,
    #[serde(default)]
    ttl_s: Option<i64>,
    /// The control plane's data directory, if it sends one.
    #[serde(default)]
    owner: Option<String>,
    #[serde(default)]
    bot: Option<Value>,
}

fn bot_of(bot: Option<&Value>) -> Option<String> {
    match bot {
        None | Some(Value::Null) => Some(String::new()),
        Some(Value::String(name)) if db::is_bot_name(name) => Some(name.clone()),
        Some(_) => None,
    }
}

async fn issue(State(st): State<AdminState>, Json(body): Json<IssueBody>) -> Response {
    if body.task_id.trim().is_empty() || body.project.trim().is_empty() {
        return error_json(StatusCode::BAD_REQUEST, "task_id and project are required");
    }
    let Some(bot) = bot_of(body.bot.as_ref()) else {
        return error_json(StatusCode::BAD_REQUEST, BOT_MESSAGE);
    };
    let ttl = body.ttl_s.filter(|t| *t > 0).unwrap_or_else(|| st.cfg.snapshot().cfg.default_ttl_s);
    let owner = body.owner.as_deref().map(str::trim).filter(|o| !o.is_empty()).map(str::to_owned);
    let db2 = st.db.clone();
    let r = tokio::task::spawn_blocking(move || db::issue_token_owned(&db2, body.task_id.trim(), body.project.trim(), owner.as_deref(), &bot, ttl)).await;
    match r {
        Ok(Ok((row, plain))) => {
            tracing::info!("token issued id={} task={} project={} owner={} bot={} ttl_s={}", row.id, row.task_id, row.project, row.owner.as_deref().unwrap_or("-"), row.bot, ttl);
            (
                StatusCode::CREATED,
                Json(json!({
                    "id": row.id, "token": plain, "task_id": row.task_id, "project": row.project,
                    "expires_at": row.expires_at, "shown_once": true
                })),
            )
                .into_response()
        }
        Ok(Err(e)) => error_json(StatusCode::INTERNAL_SERVER_ERROR, &format!("cannot issue token: {e}")),
        Err(e) => error_json(StatusCode::INTERNAL_SERVER_ERROR, &format!("issue failed: {e}")),
    }
}

/// Every live token: id, task_id, project, state (live | expired), expiry. The token
/// itself is never listed (only its hash is stored).
async fn list(State(st): State<AdminState>) -> Response {
    let r = tokio::task::spawn_blocking(move || db::list_tokens(&st.db)).await;
    match r {
        Ok(Ok(rows)) => Json(json!({ "tokens": rows.iter().map(|t| json!({
            "id": t.id, "task_id": t.task_id, "project": t.project, "bot": t.bot,
            "state": if t.expires_at > db::now() { "live" } else { "expired" }, "expires_at": t.expires_at
        })).collect::<Vec<_>>() })).into_response(),
        Ok(Err(e)) => error_json(StatusCode::INTERNAL_SERVER_ERROR, &format!("list failed: {e}")),
        Err(e) => error_json(StatusCode::INTERNAL_SERVER_ERROR, &format!("list failed: {e}")),
    }
}

async fn revoke(State(st): State<AdminState>, headers: HeaderMap, Path(id): Path<String>) -> Response {
    let client_owner = headers.get("owner").and_then(|v| v.to_str().ok()).map(str::trim).filter(|o| !o.is_empty()).map(str::to_owned);
    let db2 = st.db.clone();
    let id2 = id.clone();
    let caller = client_owner.clone();
    let r = tokio::task::spawn_blocking(move || db::revoke_token_for_owner(&db2, &id2, caller.as_deref())).await;
    match r {
        Ok(Ok(RevokeOutcome::Revoked)) => {
            tracing::info!("token revoked id={id}");
            Json(json!({"id": id, "revoked": true})).into_response()
        }
        Ok(Ok(RevokeOutcome::NotFound)) => error_json(StatusCode::NOT_FOUND, "unknown token id or already revoked"),
        Ok(Ok(RevokeOutcome::ForeignOwner(owner))) => {
            let client = client_owner.as_deref().unwrap_or("none");
            error_json(StatusCode::FORBIDDEN, &format!("token {id} belongs to data directory {owner}; refusing revoke from owner header {client}"))
        }
        Ok(Err(e)) => error_json(StatusCode::INTERNAL_SERVER_ERROR, &format!("revoke failed: {e}")),
        Err(e) => error_json(StatusCode::INTERNAL_SERVER_ERROR, &format!("revoke failed: {e}")),
    }
}

async fn usage(State(st): State<AdminState>, Path(id): Path<String>) -> Response {
    let db2 = st.db.clone();
    let r = tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
        let t = db::get_token(&db2, &id)?.ok_or_else(|| anyhow::anyhow!("unknown token id"))?;
        let u = db::usage_detail_for_token(&db2, &id)?;
        Ok((t, u))
    })
    .await;
    match r {
        Ok(Ok((t, u))) => Json(json!({
            "id": t.id, "task_id": t.task_id, "project": t.project, "expires_at": t.expires_at,
            "requests": u.counts.requests, "requests_without_usage": u.counts.requests_without_usage,
            "prompt_tokens": u.counts.usage.prompt, "completion_tokens": u.counts.usage.completion,
            "cache_read_tokens": u.counts.usage.cache_read, "cache_write_tokens": u.counts.usage.cache_write, "total_tokens": u.counts.usage.total,
            "sources": u.sources, "classes": u.classes, "moved_from": u.moved_from
        }))
        .into_response(),
        Ok(Err(e)) => error_json(StatusCode::NOT_FOUND, &e.to_string()),
        Err(e) => error_json(StatusCode::INTERNAL_SERVER_ERROR, &format!("usage failed: {e}")),
    }
}

async fn calls(State(st): State<AdminState>, Path(id): Path<String>) -> Response {
    let db2 = st.db.clone();
    let r = tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
        let t = db::get_token(&db2, &id)?.ok_or_else(|| anyhow::anyhow!("unknown token id"))?;
        let calls = db::calls_for_token(&db2, &id)?;
        Ok((t, calls))
    })
    .await;
    match r {
        Ok(Ok((t, calls))) => Json(json!({
            "id": t.id, "task_id": t.task_id, "project": t.project, "bot": t.bot, "expires_at": t.expires_at,
            "calls": calls.iter().map(db::CallRow::json).collect::<Vec<_>>()
        }))
        .into_response(),
        Ok(Err(e)) => error_json(StatusCode::NOT_FOUND, &e.to_string()),
        Err(e) => error_json(StatusCode::INTERNAL_SERVER_ERROR, &format!("calls failed: {e}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    fn state(tag: &str) -> (std::path::PathBuf, AdminState) {
        let dir = std::env::temp_dir().join(format!("sandbar-gateway-{tag}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let db = Db::open_in_dir(&dir).unwrap();
        let cfg_path = dir.join("gateway.toml");
        std::fs::write(&cfg_path, CONFIG).unwrap();
        let cfg = Arc::new(SharedConfig::open(cfg_path).unwrap());
        let st = AdminState::new(db, cfg, dir.clone(), 1_700_000_000, Marks::default(), Clock::default());
        (dir, st)
    }

    const CONFIG: &str = "listen_proxy = \"127.0.0.1:8793\"\nlisten_admin = \"127.0.0.1:8794\"\n\n[[provider]]\nname = \"deepseek\"\nbase_url = \"https://api.deepseek.com/v1\"\napi_key = \"test-key\"\nmodels = [\"deepseek-flash\"]\n";

    const WITH_ZAI: &str = "\n[[provider]]\nname = \"zai-coding-cn\"\nbase_url = \"https://open.bigmodel.cn/api/coding/paas/v4\"\napi_key = \"test-key\"\nmodels = [\"glm-5.4\", \"glm-5.3-flash\"]\n";

    async fn issue_for(st: &AdminState, owner: Option<&str>) -> String {
        let resp = issue(
            State(st.clone()),
            Json(IssueBody {
                task_id: "261202-ownr".into(),
                project: "sandbar".into(),
                ttl_s: None,
                owner: owner.map(str::to_owned),
                bot: None,
            }),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::CREATED);
        db::list_tokens(&st.db).unwrap()[0].id.clone()
    }

    fn owner_header(owner: &str) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert("owner", HeaderValue::from_str(owner).unwrap());
        h
    }

    async fn body_text(resp: Response) -> String {
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    #[tokio::test]
    async fn the_identity_names_the_state_directory_pid_start_and_config_state() {
        let (dir, st) = state("identity");
        let resp = identity(State(st)).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body: serde_json::Value = serde_json::from_str(&body_text(resp).await).unwrap();
        assert_eq!(body["state_dir"], dir.to_string_lossy().as_ref());
        assert_eq!(body["pid"], std::process::id());
        assert_eq!(body["started_at"], 1_700_000_000);
        assert_eq!(body["config_path"], dir.join("gateway.toml").to_string_lossy().as_ref());
        let config = body["config"].as_str().unwrap();
        assert!(config.starts_with("reloaded ") && config.ends_with(" s ago"), "{config}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_reload_applies_a_new_provider_and_a_broken_file_leaves_the_old_one() {
        let (dir, st) = state("reload");
        let path = dir.join("gateway.toml");

        // A new provider in the file: the forced reload applies it without a restart.
        std::fs::write(&path, format!("{CONFIG}{WITH_ZAI}")).unwrap();
        let body: serde_json::Value = serde_json::from_str(&body_text(reload(State(st.clone())).await).await).unwrap();
        assert_eq!(body["applied"], true);
        assert!(body["models"].as_array().unwrap().iter().any(|m| m == "glm-5.4"), "{body}");
        assert!(st.cfg.snapshot().cfg.sources("glm-5.4").len() == 1, "the request path sees the new provider");

        // A broken file is not applied: the provider stays and both endpoints say stale.
        std::fs::write(&path, "not = toml [").unwrap();
        let body: serde_json::Value = serde_json::from_str(&body_text(reload(State(st.clone())).await).await).unwrap();
        assert_eq!(body["applied"], false);
        assert!(body["config"].as_str().unwrap().starts_with("stale: "), "{body}");
        assert!(body["models"].as_array().unwrap().iter().any(|m| m == "glm-5.4"), "the old configuration still serves: {body}");
        let identity: serde_json::Value = serde_json::from_str(&body_text(identity(State(st)).await).await).unwrap();
        assert!(identity["config"].as_str().unwrap().starts_with("stale: "), "{identity}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_removed_provider_takes_its_models_but_not_the_tokens_issued_for_it() {
        // Tokens are rows in the database, not configuration: removing a provider from the
        // file leaves alone the token issued while it was configured, and the usage that
        // token already recorded stays readable.
        let (dir, st) = state("token-survives-removal");
        let path = dir.join("gateway.toml");
        std::fs::write(&path, format!("{CONFIG}{WITH_ZAI}")).unwrap();
        let body: serde_json::Value = serde_json::from_str(&body_text(reload(State(st.clone())).await).await).unwrap();
        assert_eq!(body["applied"], true, "{body}");

        let (row, plain) = db::issue_token(&st.db, "261202-ypJQ", "sandbar", 3600).unwrap();
        db::insert_usage(
            &st.db,
            &db::NewUsage {
                token_id: row.id.clone(),
                task_id: row.task_id.clone(),
                project: row.project.clone(),
                bot: row.bot.clone(),
                requested_model: "zai-coding-cn/glm-5.4".into(),
                provider: "zai-coding-cn".into(),
                model: "glm-5.4".into(),
                path: "/v1/chat/completions".into(),
                stream: false,
                status: 200,
                class: db::Class::Succeeded,
                usage: db::Usage { prompt: Some(11), completion: Some(7), total: Some(18), ..Default::default() },
                usage_source: "provider".into(),
                note: None,
                first_byte_ms: Some(3),
                longest_silence_ms: None,
                latency_ms: 5,
                moves: Vec::new(),
            },
        )
        .unwrap();

        // The provider is removed from the file and the next request's stat applies it.
        std::fs::write(&path, CONFIG).unwrap();
        let snap = st.cfg.snapshot();
        assert!(snap.stale.is_none(), "{:?}", snap.stale);
        assert!(snap.cfg.sources("glm-5.4").is_empty(), "the removed provider serves nothing");

        assert!(db::lookup_token(&st.db, &plain).unwrap().is_some(), "a token issued while the provider was configured still authenticates");
        let u = db::usage_for_token(&st.db, &row.id).unwrap();
        assert_eq!((u.requests, u.usage.prompt, u.usage.completion, u.usage.total), (1, Some(11), Some(7), Some(18)), "the usage it recorded stays");
        let _ = std::fs::remove_dir_all(dir);
    }

    fn a_call(token_id: &str, task_id: &str, nth: i64) -> db::NewUsage {
        let refused = nth % 5 == 0;
        db::NewUsage {
            token_id: token_id.to_owned(),
            task_id: task_id.to_owned(),
            project: "sandbar".to_owned(),
            bot: String::new(),
            requested_model: if nth % 2 == 0 { "glm-5.4" } else { "zai-a/glm-5.4" }.to_owned(),
            provider: "zai-a".to_owned(),
            model: "glm-5.4".to_owned(),
            path: "/v1/chat/completions".to_owned(),
            stream: nth % 3 == 0,
            status: if refused { 429 } else { 200 },
            class: if refused { db::Class::Quota } else { db::Class::Succeeded },
            usage: db::Usage {
                prompt: Some(nth),
                completion: Some(1),
                cache_read: Some(nth / 2),
                cache_write: if nth % 4 == 0 { Some(3) } else { None },
                total: Some(nth + 1),
            },
            usage_source: "provider".to_owned(),
            note: (nth % 7 == 0).then(|| format!("note {nth}")),
            first_byte_ms: Some(nth),
            longest_silence_ms: (nth % 3 == 0).then_some(12),
            latency_ms: nth + 10,
            moves: if nth % 6 == 0 {
                vec![db::Move { from: "zai-b/glm-5.4".to_owned(), why: db::Class::Quota.name(), status: 429, answer_ms: 5, context_tokens: Some(nth), cached_tokens: None }]
            } else {
                Vec::new()
            },
        }
    }

    #[tokio::test]
    async fn the_calls_of_a_token_are_readable_and_a_unknown_token_is_404() {
        let (dir, st) = state("calls");
        let (token, _plain) = db::issue_token(&st.db, "261214-FwTu", "sandbar", 3600).unwrap();
        let (other, _other_plain) = db::issue_token(&st.db, "another-task", "sandbar", 3600).unwrap();
        let written_from = db::now();
        for nth in 0..205 {
            db::insert_usage(&st.db, &a_call(&token.id, &token.task_id, nth)).unwrap();
        }
        for nth in 0..3 {
            db::insert_usage(&st.db, &a_call(&other.id, &other.task_id, nth)).unwrap();
        }
        let written_until = db::now();
        let resp = calls(State(st.clone()), Path(token.id.clone())).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body: serde_json::Value = serde_json::from_str(&body_text(resp).await).unwrap();
        assert_eq!((body["id"].as_str().unwrap(), body["task_id"].as_str().unwrap()), (token.id.as_str(), token.task_id.as_str()));
        let list = body["calls"].as_array().unwrap();
        assert_eq!(list.len(), db::CALLS_AT_MOST, "at most 200 of the token's 205 rows");
        let ids: Vec<i64> = list.iter().map(|call| call["id"].as_i64().unwrap()).collect();
        assert_eq!((ids[0], ids[db::CALLS_AT_MOST - 1]), (205, 6), "the newest first, down to the 200th");
        assert!(ids.windows(2).all(|pair| pair[0] > pair[1]), "newest first: {ids:?}");
        assert!(list.iter().all(|call| call["task_id"] == "261214-FwTu"), "that token's rows only");
        let keys: std::collections::BTreeSet<&str> = [
            "id", "created_at", "project", "task_id", "bot", "requested_model", "model", "provider", "path", "stream", "status", "class",
            "prompt_tokens", "completion_tokens", "cache_read_tokens", "cache_write_tokens", "total_tokens", "usage_source",
            "first_byte_ms", "latency_ms", "longest_silence_ms", "moves", "note",
        ]
        .into_iter()
        .collect();
        for call in list {
            assert_eq!(call.as_object().unwrap().keys().map(String::as_str).collect::<std::collections::BTreeSet<&str>>(), keys, "every field of the row, and no other");
        }
        let stamped: i64 = st.db.lock().query_row("SELECT created_at FROM usage WHERE id = 205", [], |r| r.get(0)).unwrap();
        assert!((written_from..=written_until).contains(&stamped), "a row keeps the second it was written in: {stamped} is outside {written_from}..={written_until}");
        assert_eq!(
            list[0],
            json!({
                "id": 205, "created_at": stamped, "project": "sandbar", "task_id": "261214-FwTu", "bot": "",
                "requested_model": "glm-5.4", "model": "glm-5.4", "provider": "zai-a", "path": "/v1/chat/completions",
                "stream": true, "status": 200, "class": "succeeded",
                "prompt_tokens": 204, "completion_tokens": 1, "cache_read_tokens": 102, "cache_write_tokens": 3, "total_tokens": 205,
                "usage_source": "provider", "first_byte_ms": 204, "latency_ms": 214, "longest_silence_ms": 12,
                "moves": [{"from": "zai-b/glm-5.4", "why": "quota", "status": 429, "answer_ms": 5, "context_tokens": 204, "cached_tokens": null}],
                "note": null
            })
        );
        assert_eq!(list[0]["moves"].as_array().unwrap().len(), 1, "moves is the parsed array");
        assert_eq!((list[1]["stream"].as_bool(), list[1]["moves"].as_array().map(Vec::len), list[1]["note"].as_str()), (Some(false), Some(0), Some("note 203")), "203: 203 % 7 == 0");

        let resp = usage(State(st.clone()), Path(token.id.clone())).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body: serde_json::Value = serde_json::from_str(&body_text(resp).await).unwrap();
        let nth_of = |nth: i64| a_call(&token.id, &token.task_id, nth);
        let expected = |of: fn(&db::Usage) -> Option<i64>| (0..205).filter_map(|nth| of(&nth_of(nth).usage)).sum::<i64>();
        assert_eq!(body["requests"], 205);
        assert_eq!((body["cache_write_tokens"].as_i64(), body["cache_read_tokens"].as_i64(), body["prompt_tokens"].as_i64()), (Some(expected(|u| u.cache_write)), Some(expected(|u| u.cache_read)), Some(expected(|u| u.prompt))), "the sums of the token's rows, cache writes included: {body}");
        assert_eq!(body["cache_write_tokens"], 156, "52 of the 205 rows carry a cache write of 3");
        assert!(body.get("prompt_tokens").is_some() && body.get("completion_tokens").is_some() && body.get("total_tokens").is_some() && body.get("requests_without_usage").is_some());

        let resp = calls(State(st.clone()), Path("no-such-token".to_owned())).await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND, "an unknown token is 404, as usage answers");
        let resp = usage(State(st.clone()), Path("no-such-token".to_owned())).await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        let _ = std::fs::remove_dir_all(dir);
    }

    fn a_sourced_call(token_id: &str, task_id: &str, nth: i64) -> db::NewUsage {
        let on_b = nth % 3 == 1;
        let (status, class) = match nth % 11 {
            4 => (429, db::Class::Quota),
            8 => (503, db::Class::ServerError),
            _ => (200, db::Class::Succeeded),
        };
        let served = class == db::Class::Succeeded;
        let mut moves = Vec::new();
        if nth % 5 == 2 {
            moves.push(db::Move { from: "zai-a/glm-5.4".to_owned(), why: db::Class::Quota.name(), status: 429, answer_ms: 5, context_tokens: Some(nth), cached_tokens: None });
        }
        if nth % 7 == 3 {
            moves.push(db::Move { from: "zai-c/glm-5.4".to_owned(), why: db::Class::Quota.name(), status: 429, answer_ms: 6, context_tokens: Some(nth), cached_tokens: None });
            moves.push(db::Move { from: "zai-a/glm-5.4".to_owned(), why: db::Class::TimedOut.name(), status: 504, answer_ms: 7, context_tokens: Some(nth), cached_tokens: None });
        }
        db::NewUsage {
            token_id: token_id.to_owned(),
            task_id: task_id.to_owned(),
            project: "sandbar".to_owned(),
            bot: String::new(),
            requested_model: "glm-5.4".to_owned(),
            provider: if on_b { "zai-b" } else { "zai-a" }.to_owned(),
            model: "glm-5.4".to_owned(),
            path: "/v1/chat/completions".to_owned(),
            stream: false,
            status,
            class,
            usage: if served {
                db::Usage {
                    prompt: Some(nth + 1),
                    completion: Some(2),
                    cache_read: (nth % 2 == 0).then_some(nth),
                    cache_write: (nth % 4 == 0 && !on_b).then_some(3),
                    total: Some(nth + 3),
                }
            } else {
                db::Usage::default()
            },
            usage_source: if served { "provider" } else { "none" }.to_owned(),
            note: None,
            first_byte_ms: Some(nth),
            longest_silence_ms: None,
            latency_ms: nth + 10,
            moves,
        }
    }

    #[tokio::test]
    async fn a_tokens_usage_names_its_sources_classes_and_moves_over_all_of_its_rows() {
        let (dir, st) = state("usage-sources");
        let (token, _plain) = db::issue_token(&st.db, "261214-GADg", "sandbar", 3600).unwrap();
        let (other, _other_plain) = db::issue_token(&st.db, "another-task", "sandbar", 3600).unwrap();
        for nth in 0..206 {
            db::insert_usage(&st.db, &a_sourced_call(&token.id, &token.task_id, nth)).unwrap();
        }
        db::insert_usage(&st.db, &a_sourced_call(&other.id, &other.task_id, 0)).unwrap();
        let mut probe = a_sourced_call("", "", 204);
        probe.provider = "zai-probe".to_owned();
        probe.path = "probe".to_owned();
        db::insert_usage(&st.db, &probe).unwrap();
        assert!(db::calls_for_token(&st.db, &token.id).unwrap().len() == db::CALLS_AT_MOST, "the calls list stops at 200; the usage below does not");

        let resp = usage(State(st.clone()), Path(token.id.clone())).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body: serde_json::Value = serde_json::from_str(&body_text(resp).await).unwrap();
        let rows: Vec<db::NewUsage> = (0..206).map(|nth| a_sourced_call(&token.id, &token.task_id, nth)).collect();
        let source = |provider: &str| {
            let mine: Vec<&db::NewUsage> = rows.iter().filter(|row| row.provider == provider).collect();
            let sum = |of: fn(&db::Usage) -> Option<i64>| -> Value {
                let values: Vec<i64> = mine.iter().filter_map(|row| of(&row.usage)).collect();
                if values.is_empty() { Value::Null } else { json!(values.into_iter().sum::<i64>()) }
            };
            json!({
                "route": format!("{provider}/glm-5.4"), "calls": mine.len(),
                "prompt_tokens": sum(|u| u.prompt), "completion_tokens": sum(|u| u.completion), "cache_read_tokens": sum(|u| u.cache_read),
                "cache_write_tokens": sum(|u| u.cache_write), "total_tokens": sum(|u| u.total)
            })
        };
        assert_eq!(body["sources"], json!([source("zai-a"), source("zai-b")]), "in order of first use, each with the sums of the values its rows have: {body}");
        assert_eq!(body["sources"][0]["route"], "zai-a/glm-5.4", "the source that answered beside the model's name: {body}");
        assert_eq!((body["sources"][0]["calls"].as_i64(), body["sources"][1]["calls"].as_i64()), (Some(137), Some(69)), "the other token's row and the probe's are not here: {body}");
        assert_eq!(body["sources"][1]["cache_write_tokens"], Value::Null, "a value none of a source's rows has is null: {body}");
        assert_eq!(body["sources"][0]["cache_write_tokens"], json!(rows.iter().filter(|row| row.provider == "zai-a").filter_map(|row| row.usage.cache_write).sum::<i64>()), "{body}");
        assert!(body["sources"].as_array().unwrap().iter().all(|s| s["route"] != "zai-probe/glm-5.4"), "a probe's row belongs to no token: {body}");

        let mut classes = serde_json::Map::new();
        for class in db::CLASSES {
            classes.insert(class.name().to_owned(), json!(rows.iter().filter(|row| row.class == class).count()));
        }
        assert_eq!(body["classes"], Value::Object(classes), "how every one of the token's calls ended, by class: {body}");
        assert_eq!((body["classes"]["succeeded"].as_i64(), body["classes"]["quota"].as_i64(), body["classes"]["server error"].as_i64()), (Some(169), Some(19), Some(18)), "{body}");

        let moves_of = |from: &str, why: &str| {
            json!({"from": from, "why": why, "moves": rows.iter().map(|row| row.moves.iter().filter(|moved| moved.from == from && moved.why == why).count()).sum::<usize>()})
        };
        assert_eq!(
            body["moved_from"],
            json!([moves_of("zai-a/glm-5.4", "quota"), moves_of("zai-c/glm-5.4", "quota"), moves_of("zai-a/glm-5.4", "timed out")]),
            "in order of first occurrence, every move of every row counted: {body}"
        );
        assert_eq!((body["moved_from"][0]["moves"].as_i64(), body["moved_from"][1]["moves"].as_i64(), body["moved_from"][2]["moves"].as_i64()), (Some(41), Some(29), Some(29)), "{body}");

        let keys: std::collections::BTreeSet<&str> = body.as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            ["id", "task_id", "project", "expires_at", "requests", "requests_without_usage", "prompt_tokens", "completion_tokens", "cache_read_tokens", "cache_write_tokens", "total_tokens", "sources", "classes", "moved_from"]
                .into_iter()
                .collect(),
            "every key it answered before, and the three added: {body}"
        );
        assert_eq!(body["requests"], 206, "the sums are over all of the token's rows");
        let over_sources = |key: &str| body["sources"].as_array().unwrap().iter().map(|s| s[key].as_i64().unwrap_or(0)).sum::<i64>();
        for (key, summed) in [("prompt_tokens", "prompt_tokens"), ("completion_tokens", "completion_tokens"), ("cache_read_tokens", "cache_read_tokens"), ("cache_write_tokens", "cache_write_tokens"), ("total_tokens", "total_tokens")] {
            assert_eq!(body[key].as_i64(), Some(over_sources(summed)), "{key}: the sources add up to the token's own sum: {body}");
        }
        assert_eq!(body["cache_write_tokens"], json!(rows.iter().filter_map(|row| row.usage.cache_write).sum::<i64>()), "the sums the endpoint answered before are the same: {body}");

        let resp = usage(State(st.clone()), Path(other.id.clone())).await;
        let body: serde_json::Value = serde_json::from_str(&body_text(resp).await).unwrap();
        assert_eq!((body["requests"].clone(), body["sources"][0]["calls"].clone(), body["sources"][0]["route"].as_str()), (json!(1), json!(1), Some("zai-a/glm-5.4")), "another token sees its own row alone: {body}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_revoke_from_another_owner_is_forbidden_and_names_the_tokens_owner() {
        let (dir, st) = state("foreign-revoke");
        let id = issue_for(&st, Some("/data/other-plane")).await;
        let resp = revoke(State(st.clone()), owner_header("/data/this-plane"), Path(id.clone())).await;
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
        let text = body_text(resp).await;
        assert!(text.contains("/data/other-plane"), "the refusal names the token's owner: {text}");
        assert_eq!(db::list_tokens(&st.db).unwrap().len(), 1, "the foreign token is still live");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn the_matching_owner_may_revoke_and_an_ownerless_token_stays_revocable_by_anyone() {
        let (dir, st) = state("owner-revoke");
        let owned = issue_for(&st, Some("/data/this-plane")).await;
        assert_eq!(revoke(State(st.clone()), owner_header("/data/this-plane"), Path(owned)).await.status(), StatusCode::OK);
        let unowned = issue_for(&st, None).await;
        assert_eq!(revoke(State(st.clone()), owner_header("/data/anybody"), Path(unowned)).await.status(), StatusCode::OK);
        assert!(db::list_tokens(&st.db).unwrap().is_empty());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_token_may_say_its_bot_and_its_rows_keep_it() {
        let (dir, st) = state("bot");
        let app = router(st.db.clone(), st.cfg.clone(), st.state_dir.clone(), st.started_at, st.marks.clone(), st.clock.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>()).await.unwrap();
        });
        let http = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{addr}");
        let issue = |bot: Option<Value>| {
            let mut body = json!({"task_id": "261214-bhA5", "project": "sandbar"});
            if let Some(bot) = bot {
                body["bot"] = bot;
            }
            body
        };
        async fn post(http: &reqwest::Client, base: &str, body: Value) -> (StatusCode, Value) {
            let resp = http.post(format!("{base}/admin/tokens")).json(&body).send().await.unwrap();
            let status = resp.status();
            (status, resp.json().await.unwrap())
        }
        async fn get(http: &reqwest::Client, base: &str, path: &str) -> Value {
            http.get(format!("{base}{path}")).send().await.unwrap().json().await.unwrap()
        }
        let bot_of = |issued: &Value| db::lookup_token(&st.db, issued["token"].as_str().unwrap()).unwrap().unwrap().bot;

        let (status, issued) = post(&http, &base, issue(Some(json!("nightwatch")))).await;
        assert_eq!(status, StatusCode::CREATED);
        assert_eq!(bot_of(&issued), "nightwatch", "the token carries the bot it named at issue");
        let token = db::lookup_token(&st.db, issued["token"].as_str().unwrap()).unwrap().unwrap();
        let mut row = a_call(&token.id, &token.task_id, 1);
        row.bot = token.bot.clone();
        db::insert_usage(&st.db, &row).unwrap();
        let listed = get(&http, &base, "/admin/tokens").await;
        assert_eq!(listed["tokens"][0]["bot"], "nightwatch", "GET /admin/tokens shows it: {listed}");
        let calls = get(&http, &base, &format!("/admin/tokens/{}/calls", token.id)).await;
        assert_eq!((calls["bot"].as_str(), calls["calls"][0]["bot"].as_str()), (Some("nightwatch"), Some("nightwatch")), "and its calls show it, on the token and on its row: {calls}");

        let (_, issued) = post(&http, &base, issue(None)).await;
        assert_eq!(bot_of(&issued), "", "issued without a bot: none");
        let (_, issued) = post(&http, &base, issue(Some(Value::Null))).await;
        assert_eq!(bot_of(&issued), "", "and a null bot is no bot");

        let longest = "n".repeat(db::BOT_NAME_AT_MOST);
        let (status, issued) = post(&http, &base, issue(Some(json!(longest)))).await;
        assert_eq!(status, StatusCode::CREATED, "{} characters is the most a name has", db::BOT_NAME_AT_MOST);
        assert_eq!(bot_of(&issued), longest);

        for bad in [json!(""), json!("   "), json!(" nightwatch"), json!("nightwatch "), json!("n".repeat(db::BOT_NAME_AT_MOST + 1)), json!(7)] {
            let (status, body) = post(&http, &base, issue(Some(bad.clone()))).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "a bot that is not a trimmed, non-empty name of at most 64 characters: {bad}");
            assert_eq!(body["error"]["message"], BOT_MESSAGE, "{body}");
        }
        let tokens = db::list_tokens(&st.db).unwrap();
        assert_eq!(tokens.len(), 4, "the refused issues wrote no token: a bot's task, two with no bot and the longest name");
        assert!(tokens.iter().all(|token| db::is_bot_name(&token.bot) || token.bot.is_empty()));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn the_admin_http_routes_expose_identity_and_enforce_the_owner_header() {
        let (dir, st) = state("http-routes");
        let app = router(st.db.clone(), st.cfg.clone(), st.state_dir.clone(), st.started_at, st.marks.clone(), st.clock.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>()).await.unwrap();
        });
        let http = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{addr}");

        let identity: serde_json::Value = http.get(format!("{base}/admin/identity")).send().await.unwrap().json().await.unwrap();
        assert_eq!(identity["state_dir"], st.state_dir.to_string_lossy().as_ref());
        // The reload command is wired into the admin router.
        let reloaded: serde_json::Value = http.post(format!("{base}/admin/reload")).send().await.unwrap().json().await.unwrap();
        assert_eq!(reloaded["applied"], true, "{reloaded}");
        assert_eq!(reloaded["models"], json!(["deepseek-flash"]));

        let issued: serde_json::Value = http
            .post(format!("{base}/admin/tokens"))
            .json(&json!({"task_id": "261202-ownr", "project": "sandbar", "owner": "/data/a"}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let id = issued["id"].as_str().unwrap();
        let refused = http.delete(format!("{base}/admin/tokens/{id}")).header("owner", "/data/b").send().await.unwrap();
        assert_eq!(refused.status(), StatusCode::FORBIDDEN);
        assert!(refused.text().await.unwrap().contains("/data/a"), "the refusal names the token's owner");
        let allowed = http.delete(format!("{base}/admin/tokens/{id}")).header("owner", "/data/a").send().await.unwrap();
        assert_eq!(allowed.status(), StatusCode::OK);

        let _ = std::fs::remove_dir_all(dir);
    }
}
