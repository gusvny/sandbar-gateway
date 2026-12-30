//! sandbar-gateway: a loopback model gateway.
//!
//! Holds the real provider and search keys, hands agents short-lived tokens bound to a task,
//! swaps the model key in on the way to the provider and records usage per token/task.
//! The proxy body handling is derived from llm-gateway-rs (MIT), see NOTICE.

mod admin;
mod clock;
mod copilot;
mod config;
mod db;
mod marks;
mod probe;
mod proxy;
mod reports;
mod search;

use anyhow::{Result, bail};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Router;
use clap::{Parser, Subcommand};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

pub struct App {
    /// The configuration file, re-read when it changes; a request runs with one snapshot.
    cfg: Arc<config::SharedConfig>,
    db: db::Db,
    http: reqwest::Client,
    bodies_dir: Option<PathBuf>,
    marks: marks::Marks,
    clock: clock::Clock,
    tokens: copilot::auth::TokenManager,
    state_dir: PathBuf,
}

/// The platform's data directory for this application, as the `dirs` crate resolves it
/// (no dependency: HOME plus the platform convention).
fn default_state_dir() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_default();
    #[cfg(target_os = "macos")]
    let base = format!("{home}/Library/Application Support");
    #[cfg(not(target_os = "macos"))]
    let base = std::env::var("XDG_DATA_HOME").ok().filter(|x| !x.is_empty()).unwrap_or_else(|| format!("{home}/.local/share"));
    PathBuf::from(base).join("sandbar-gateway")
}

pub fn error_json(status: StatusCode, msg: &str) -> Response {
    (status, axum::Json(serde_json::json!({ "error": { "message": msg, "type": "gateway_error" } }))).into_response()
}

#[derive(Parser)]
#[command(name = "sandbar-gateway", about = "Local model gateway for sandbar (loopback, task-bound tokens, usage accounting)")]
struct Cli {
    /// State directory: SQLite file, default config path, logs. Env: SANDBAR_GATEWAY_STATE_DIR.
    /// Default: <platform data dir>/sandbar-gateway (~/Library/Application Support on macOS,
    /// $XDG_DATA_HOME or ~/.local/share elsewhere).
    #[arg(long, global = true, env = "SANDBAR_GATEWAY_STATE_DIR")]
    state_dir: Option<PathBuf>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run the proxy and the admin API (both on loopback).
    Serve {
        /// Config file (mode 600). Default: <state-dir>/gateway.toml
        #[arg(long)]
        config: Option<PathBuf>,
        /// Store request/response bodies under <state-dir>/bodies (off by default).
        #[arg(long, default_value_t = false)]
        log_bodies: bool,
    },
    /// Issue a token; the plaintext is printed once.
    Token {
        #[command(subcommand)]
        action: TokenCmd,
    },
    /// Summed usage for a task (JSON).
    Usage { task_id: String },
    #[doc = "GitHub Copilot OAuth login, model catalog, policy and offline-friendly probing."]
    Copilot(copilot::cli::CopilotArgs),
}

#[derive(Subcommand)]
enum TokenCmd {
    Issue {
        #[arg(long)]
        task: String,
        #[arg(long)]
        project: String,
        #[arg(long)]
        ttl_s: Option<i64>,
    },
    Revoke { id: String },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let state_dir: PathBuf = cli.state_dir.clone().unwrap_or_else(default_state_dir);
    match cli.cmd {
        Cmd::Serve { config, log_bodies } => serve(state_dir, config, log_bodies).await,
        Cmd::Token { action } => {
            let d = db::Db::open_in_dir(&state_dir)?;
            match action {
                TokenCmd::Issue { task, project, ttl_s } => {
                    if task.trim().is_empty() || project.trim().is_empty() {
                        bail!("--task and --project are required");
                    }
                    let (row, plain) = db::issue_token(&d, task.trim(), project.trim(), ttl_s.unwrap_or(3600))?;
                    println!(
                        "{}",
                        serde_json::json!({"id": row.id, "token": plain, "task_id": row.task_id, "project": row.project, "expires_at": row.expires_at})
                    );
                }
                TokenCmd::Revoke { id } => {
                    if db::revoke_token(&d, &id)? {
                        println!("{}", serde_json::json!({"id": id, "revoked": true}));
                    } else {
                        bail!("unknown token id or already revoked: {id}");
                    }
                }
            }
            Ok(())
        }
        Cmd::Usage { task_id } => {
            let d = db::Db::open_in_dir(&state_dir)?;
            let u = db::usage_for_task(&d, &task_id)?;
            println!("{}", usage_report(&task_id, &u));
            Ok(())
        }
        Cmd::Copilot(args) => copilot::cli::run(args.cmd, &state_dir).await.map_err(anyhow::Error::msg),
    }
}

pub fn usage_report(task_id: &str, u: &db::UsageCounts) -> serde_json::Value {
    serde_json::json!({
        "task_id": task_id, "requests": u.requests, "requests_without_usage": u.requests_without_usage,
        "prompt_tokens": u.usage.prompt, "completion_tokens": u.usage.completion,
        "cache_read_tokens": u.usage.cache_read, "cache_write_tokens": u.usage.cache_write, "total_tokens": u.usage.total
    })
}

async fn serve(state_dir: PathBuf, config: Option<PathBuf>, log_bodies: bool) -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .with_target(false)
        .init();

    let started_at = db::now();
    let cfg_path = config.unwrap_or_else(|| state_dir.join("gateway.toml"));
    let cfg = Arc::new(config::SharedConfig::open(cfg_path)?);
    let snap = cfg.snapshot();
    std::fs::create_dir_all(&state_dir)?;
    // The identity reports an absolute, symlink-free path: the control plane compares it
    // with its own data directory before it starts serving.
    let identity_state_dir = std::fs::canonicalize(&state_dir).unwrap_or_else(|_| state_dir.clone());
    let bodies_dir = log_bodies.then(|| {
        let d = state_dir.join("bodies");
        let _ = std::fs::create_dir_all(&d);
        d
    });
    let app = Arc::new(App { cfg: cfg.clone(), db: db::Db::open_in_dir(&state_dir)?, http: reqwest::Client::new(), bodies_dir, marks: marks::Marks::default(), clock: clock::Clock::default(), tokens: copilot::auth::TokenManager::default(), state_dir: state_dir.clone() });

    let proxy_addr: SocketAddr = snap.cfg.listen_proxy.parse()?;
    let admin_addr: SocketAddr = snap.cfg.listen_admin.parse()?;
    let proxy_router = Router::new()
        .route("/v1/search", axum::routing::post(search::search))
        .fallback(proxy::proxy)
        .with_state(app.clone());
    let admin_router = admin::router(app.db.clone(), cfg.clone(), identity_state_dir, started_at, app.marks.clone(), app.clock.clone());

    let p = axum::serve(tokio::net::TcpListener::bind(proxy_addr).await?, proxy_router.into_make_service_with_connect_info::<SocketAddr>());
    let a = axum::serve(tokio::net::TcpListener::bind(admin_addr).await?, admin_router.into_make_service_with_connect_info::<SocketAddr>());
    let sweeper = tokio::spawn(probe::sweeper(app));
    tracing::info!("proxy on http://{proxy_addr}  admin on http://{admin_addr}");
    tokio::try_join!(
        async { p.await.map_err(|e| anyhow::anyhow!("proxy listener: {e}")) },
        async { a.await.map_err(|e| anyhow::anyhow!("admin listener: {e}")) },
        async { sweeper.await.map_err(|e| anyhow::anyhow!("probe sweeper: {e}")) }
    )?;
    Ok(())
}
