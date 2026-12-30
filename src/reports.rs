use crate::admin::AdminState;
use crate::config::Config;
use crate::db::{Class, CLASSES};
use crate::error_json;
use crate::marks::Marks;
use axum::extract::{RawQuery, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use rusqlite::{Connection, params};
use serde::{Serialize, Serializer};
use std::collections::BTreeMap;

pub const DEFAULT_WINDOW_S: i64 = 86_400;
pub const DEFAULT_STALL_S: u64 = 300;
const BY_MESSAGE: &str = "by is required and one of source, model, class, project, task, bot, session";
const STALL_MESSAGE: &str = "stall_s must be an integer above 0";
const HEALTH_PARAMETERS: [&str; 0] = [];
const USAGE_PARAMETERS: [&str; 3] = ["by", "since", "until"];
const LATENCY_PARAMETERS: [&str; 3] = ["stall_s", "since", "until"];
const USAGE_ROWS_PARAMETERS: [&str; 2] = ["task", "since"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cut {
    Source,
    Model,
    Class,
    Project,
    Task,
    Bot,
    Session,
}

impl Cut {
    pub fn parse(name: &str) -> Option<Cut> {
        Some(match name {
            "source" => Cut::Source,
            "model" => Cut::Model,
            "class" => Cut::Class,
            "project" => Cut::Project,
            "task" => Cut::Task,
            "bot" => Cut::Bot,
            "session" => Cut::Session,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Cut::Source => "source",
            Cut::Model => "model",
            Cut::Class => "class",
            Cut::Project => "project",
            Cut::Task => "task",
            Cut::Bot => "bot",
            Cut::Session => "session",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    pub since: i64,
    pub until: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RouteEvent {
    pub class: String,
    pub status: i64,
    pub at: i64,
}

#[derive(Debug, Clone, Default)]
pub struct NewestRows {
    pub call: Option<RouteEvent>,
    pub probe: Option<RouteEvent>,
}

#[derive(Debug, Serialize)]
pub struct HealthReport {
    pub now: i64,
    pub sources: Vec<SourceHealth>,
}

#[derive(Debug, Serialize)]
pub struct SourceHealth {
    pub source: String,
    pub routes: Vec<RouteHealth>,
}

#[derive(Debug, Serialize)]
pub struct RouteHealth {
    pub route: String,
    pub state: &'static str,
    pub marked_until: Option<i64>,
    pub failures_in_window: usize,
    pub last_call: Option<RouteEvent>,
    pub last_probe: Option<RouteEvent>,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ClassCounts {
    pub succeeded: i64,
    pub quota: i64,
    pub authentication: i64,
    #[serde(rename = "bad request")]
    pub bad_request: i64,
    #[serde(rename = "server error")]
    pub server_error: i64,
    #[serde(rename = "timed out")]
    pub timed_out: i64,
    pub transport: i64,
}

#[derive(Debug, Default, Clone, PartialEq, Serialize)]
pub struct UsageBucket {
    pub key: String,
    pub calls: i64,
    pub classes: ClassCounts,
    pub prompt_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,
    pub cache_read_tokens: Option<i64>,
    pub cache_write_tokens: Option<i64>,
    pub total_tokens: Option<i64>,
    pub uncached_tokens: Option<i64>,
    pub cache_hit: Option<f64>,
    pub moved_calls: i64,
    pub moves: i64,
}

#[derive(Debug, Serialize)]
pub struct UsageReport {
    pub by: &'static str,
    pub since: i64,
    pub until: i64,
    pub buckets: Vec<UsageBucket>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rounded(pub f64);

impl Rounded {
    fn new(value: f64) -> Rounded {
        Rounded((value * 1000.0).round() / 1000.0)
    }
}

impl Serialize for Rounded {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if self.0.fract() == 0.0 {
            serializer.serialize_i64(self.0 as i64)
        } else {
            serializer.serialize_f64(self.0)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Figures {
    pub n: usize,
    pub p50: Option<Rounded>,
    pub p90: Option<Rounded>,
    pub p99: Option<Rounded>,
    pub max: Option<Rounded>,
}

#[derive(Debug, Serialize)]
pub struct LatencyReport {
    pub stall_s: u64,
    pub since: i64,
    pub until: i64,
    pub buckets: Vec<LatencyBucket>,
}

#[derive(Debug, Serialize)]
pub struct LatencyBucket {
    pub source: String,
    pub model: String,
    pub calls: i64,
    pub streamed_calls: i64,
    pub crossed_stall: i64,
    pub crossed_share: Rounded,
    pub first_byte_ms: Figures,
    pub latency_ms: Figures,
    pub longest_silence_ms: Figures,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Timing {
    pub stream: bool,
    pub first_byte_ms: Option<i64>,
    pub latency_ms: i64,
    pub longest_silence_ms: Option<i64>,
}

impl Timing {
    pub fn crossed(self, stall_ms: i64) -> bool {
        if self.stream {
            self.longest_silence_ms.is_some_and(|silence| silence >= stall_ms)
        } else {
            self.latency_ms >= stall_ms
        }
    }
}

pub trait Engine {
    fn newest_rows(&self) -> anyhow::Result<BTreeMap<String, NewestRows>>;
    fn usage(&self, cut: Cut, window: Window) -> anyhow::Result<Vec<UsageBucket>>;
    fn latency(&self, window: Window) -> anyhow::Result<BTreeMap<(String, String), Vec<Timing>>>;
}

pub struct Sqlite<'a> {
    pub conn: &'a Connection,
}

impl Engine for Sqlite<'_> {
    fn newest_rows(&self) -> anyhow::Result<BTreeMap<String, NewestRows>> {
        let mut statement = self.conn.prepare(
            "SELECT provider, model, token_id = '', class, status, created_at FROM usage \
             WHERE id IN (SELECT MAX(id) FROM usage GROUP BY provider, model, token_id = '')",
        )?;
        let rows = statement.query_map([], |r| {
            Ok((
                format!("{}/{}", r.get::<_, String>(0)?, r.get::<_, String>(1)?),
                r.get::<_, bool>(2)?,
                RouteEvent { class: r.get(3)?, status: r.get(4)?, at: r.get(5)? },
            ))
        })?;
        let mut newest: BTreeMap<String, NewestRows> = BTreeMap::new();
        for row in rows {
            let (route, probe, event) = row?;
            if probe {
                newest.entry(route).or_default().probe = Some(event);
            } else {
                newest.entry(route).or_default().call = Some(event);
            }
        }
        Ok(newest)
    }

    fn usage(&self, cut: Cut, window: Window) -> anyhow::Result<Vec<UsageBucket>> {
        let classes = CLASSES.iter().map(|class| format!("SUM(class = '{}')", class.name())).collect::<Vec<_>>().join(", ");
        let key = key_of(cut);
        let rows = rows_of(cut).map(|rows| format!(" AND {rows}")).unwrap_or_default();
        let both = "prompt_tokens IS NOT NULL AND cache_read_tokens IS NOT NULL";
        let sum_where = |figure: &str| format!("SUM(CASE WHEN {both} THEN {figure} END)");
        let sql = format!(
            "SELECT {key}, COUNT(*), {classes}, SUM(prompt_tokens), SUM(completion_tokens), SUM(cache_read_tokens), \
             SUM(cache_write_tokens), SUM(total_tokens), SUM(json_array_length(moves) > 0), SUM(json_array_length(moves)), \
             {}, {}, {} \
             FROM usage WHERE created_at >= ?1 AND created_at < ?2{rows} GROUP BY {key}",
            sum_where("prompt_tokens - cache_read_tokens"),
            sum_where("prompt_tokens"),
            sum_where("cache_read_tokens")
        );
        let mut statement = self.conn.prepare(&sql)?;
        let mut buckets = statement
            .query_map(params![window.since, window.until], |r| {
                let mut counts = [0i64; 7];
                for (nth, count) in counts.iter_mut().enumerate() {
                    *count = r.get(2 + nth)?;
                }
                Ok(UsageBucket {
                    key: r.get(0)?,
                    calls: r.get(1)?,
                    classes: class_counts(&counts),
                    prompt_tokens: r.get(9)?,
                    completion_tokens: r.get(10)?,
                    cache_read_tokens: r.get(11)?,
                    cache_write_tokens: r.get(12)?,
                    total_tokens: r.get(13)?,
                    uncached_tokens: r.get(16)?,
                    cache_hit: cache_hit_of(r.get(17)?, r.get(18)?),
                    moved_calls: r.get(14)?,
                    moves: r.get(15)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        buckets.sort_by(|a, b| b.calls.cmp(&a.calls).then_with(|| a.key.cmp(&b.key)));
        Ok(buckets)
    }

    fn latency(&self, window: Window) -> anyhow::Result<BTreeMap<(String, String), Vec<Timing>>> {
        let mut statement = self.conn.prepare(
            "SELECT provider, model, stream, first_byte_ms, latency_ms, longest_silence_ms FROM usage WHERE created_at >= ?1 AND created_at < ?2",
        )?;
        let rows = statement.query_map(params![window.since, window.until], |r| {
            Ok((
                (r.get::<_, String>(0)?, r.get::<_, String>(1)?),
                Timing { stream: r.get::<_, bool>(2)?, first_byte_ms: r.get(3)?, latency_ms: r.get(4)?, longest_silence_ms: r.get(5)? },
            ))
        })?;
        let mut timings: BTreeMap<(String, String), Vec<Timing>> = BTreeMap::new();
        for row in rows {
            let (route, timing) = row?;
            timings.entry(route).or_default().push(timing);
        }
        Ok(timings)
    }
}

fn key_of(cut: Cut) -> &'static str {
    match cut {
        Cut::Source => "provider",
        Cut::Model => "model",
        Cut::Class => "class",
        Cut::Project => "project",
        Cut::Task => "task_id",
        Cut::Bot => "bot",
        Cut::Session => "substr(task_id, 9)",
    }
}

fn rows_of(cut: Cut) -> Option<&'static str> {
    match cut {
        Cut::Source | Cut::Model | Cut::Class => None,
        Cut::Project => Some("project <> ''"),
        Cut::Task => Some("task_id <> '' AND substr(task_id, 1, 8) <> 'session:'"),
        Cut::Bot => Some("bot <> ''"),
        Cut::Session => Some("substr(task_id, 1, 8) = 'session:' AND bot = ''"),
    }
}

pub(crate) fn class_counts(counts: &[i64; 7]) -> ClassCounts {
    let mut total = ClassCounts::default();
    for (class, count) in CLASSES.iter().zip(counts) {
        match class {
            Class::Succeeded => total.succeeded = *count,
            Class::Quota => total.quota = *count,
            Class::Authentication => total.authentication = *count,
            Class::BadRequest => total.bad_request = *count,
            Class::ServerError => total.server_error = *count,
            Class::TimedOut => total.timed_out = *count,
            Class::Transport => total.transport = *count,
        }
    }
    total
}

pub fn percentile(sorted: &[i64], p: f64) -> Option<f64> {
    let last = sorted.len().checked_sub(1)?;
    let rank = p * last as f64;
    let low = rank.floor() as usize;
    let high = rank.ceil() as usize;
    let below = sorted[low] as f64;
    let above = sorted[high] as f64;
    Some(below + (above - below) * (rank - low as f64))
}

pub fn figures(values: impl IntoIterator<Item = i64>) -> Figures {
    let mut sorted = values.into_iter().collect::<Vec<_>>();
    sorted.sort_unstable();
    Figures {
        n: sorted.len(),
        p50: percentile(&sorted, 0.5).map(Rounded::new),
        p90: percentile(&sorted, 0.9).map(Rounded::new),
        p99: percentile(&sorted, 0.99).map(Rounded::new),
        max: sorted.last().map(|max| Rounded::new(*max as f64)),
    }
}

pub fn health_report(engine: &dyn Engine, cfg: &Config, marks: &Marks, now: i64) -> anyhow::Result<HealthReport> {
    let newest = engine.newest_rows()?;
    let sources = cfg
        .providers
        .iter()
        .map(|provider| SourceHealth {
            source: provider.name.clone(),
            routes: provider
                .models
                .iter()
                .map(|model| {
                    let route = format!("{}/{}", provider.name, model);
                    let mark = marks.standing(&route);
                    let state = match mark {
                        Some(mark) if !mark.lapsed_at(now) => "marked",
                        Some(_) => "probing",
                        None => "healthy",
                    };
                    let newest = newest.get(&route).cloned().unwrap_or_default();
                    let failures_in_window = marks.failures_in_window_at(&route, now);
                    RouteHealth {
                        route,
                        state,
                        marked_until: mark.map(|mark| mark.until),
                        failures_in_window,
                        last_call: newest.call,
                        last_probe: newest.probe,
                    }
                })
                .collect(),
        })
        .collect();
    Ok(HealthReport { now, sources })
}

pub fn usage_report(engine: &dyn Engine, cut: Cut, window: Window) -> anyhow::Result<UsageReport> {
    Ok(UsageReport { by: cut.name(), since: window.since, until: window.until, buckets: engine.usage(cut, window)? })
}

fn cache_hit_of(prompt_tokens: Option<i64>, cache_read_tokens: Option<i64>) -> Option<f64> {
    let prompt = prompt_tokens.filter(|prompt| *prompt != 0)?;
    Some(((cache_read_tokens? as f64 / prompt as f64) * 10_000.0).round() / 10_000.0)
}

pub fn latency_report(engine: &dyn Engine, window: Window, stall_s: u64, stall_ms: i64) -> anyhow::Result<LatencyReport> {
    let buckets = engine.latency(window)?.into_iter().map(|((source, model), timings)| latency_bucket(source, model, &timings, stall_ms)).collect();
    Ok(LatencyReport { stall_s, since: window.since, until: window.until, buckets })
}

pub fn latency_bucket(source: String, model: String, timings: &[Timing], stall_ms: i64) -> LatencyBucket {
    let crossed_stall = timings.iter().filter(|timing| timing.crossed(stall_ms)).count() as i64;
    LatencyBucket {
        source,
        model,
        calls: timings.len() as i64,
        streamed_calls: timings.iter().filter(|timing| timing.stream).count() as i64,
        crossed_stall,
        crossed_share: if timings.is_empty() { Rounded(0.0) } else { Rounded::new(crossed_stall as f64 / timings.len() as f64) },
        first_byte_ms: figures(timings.iter().filter_map(|timing| timing.first_byte_ms)),
        latency_ms: figures(timings.iter().map(|timing| timing.latency_ms)),
        longest_silence_ms: figures(timings.iter().filter_map(|timing| timing.longest_silence_ms)),
    }
}

pub fn parameters(query: Option<&str>, named: &[&str]) -> Result<BTreeMap<String, String>, String> {
    let mut parameters = BTreeMap::new();
    for piece in query.unwrap_or_default().split('&').filter(|piece| !piece.is_empty()) {
        let (name, value) = piece.split_once('=').unwrap_or((piece, ""));
        if !named.contains(&name) {
            return Err("unknown parameter".to_owned());
        }
        if parameters.insert(name.to_owned(), value.to_owned()).is_some() {
            return Err(format!("{name} is given twice"));
        }
    }
    Ok(parameters)
}

fn epoch(query: &BTreeMap<String, String>, name: &str) -> Result<Option<i64>, String> {
    query.get(name).map(|value| value.parse::<i64>().map_err(|_| format!("{name} must be epoch seconds"))).transpose()
}

fn window(query: &BTreeMap<String, String>, now: i64) -> Result<Window, String> {
    let until = epoch(query, "until")?.unwrap_or(now);
    let since = epoch(query, "since")?.unwrap_or(until.saturating_sub(DEFAULT_WINDOW_S));
    Ok(Window { since, until })
}

fn stall(value: Option<&String>) -> Result<(u64, i64), &'static str> {
    let seconds = match value {
        None => DEFAULT_STALL_S,
        Some(value) => value.parse::<u64>().ok().filter(|seconds| *seconds > 0).ok_or(STALL_MESSAGE)?,
    };
    let millis = seconds.checked_mul(1000).and_then(|millis| i64::try_from(millis).ok()).ok_or(STALL_MESSAGE)?;
    Ok((seconds, millis))
}

async fn read<T: Send + 'static>(db: &crate::db::Db, report: impl FnOnce(&Connection) -> anyhow::Result<T> + Send + 'static) -> anyhow::Result<T> {
    let db = db.clone();
    tokio::task::spawn_blocking(move || {
        let conn = db.read_only()?;
        report(&conn)
    })
    .await
    .unwrap_or_else(|e| Err(anyhow::Error::from(e).context("the report's reader did not finish")))
}

pub async fn health(State(st): State<AdminState>, RawQuery(query): RawQuery) -> Response {
    if let Err(message) = parameters(query.as_deref(), &HEALTH_PARAMETERS) {
        return error_json(StatusCode::BAD_REQUEST, &message);
    }
    let cfg = st.cfg.snapshot().cfg;
    let marks = st.marks.clone();
    let now = st.clock.now();
    match read(&st.db, move |conn| health_report(&Sqlite { conn }, &cfg, &marks, now)).await {
        Ok(report) => Json(report).into_response(),
        Err(e) => error_json(StatusCode::INTERNAL_SERVER_ERROR, &format!("health report failed: {e}")),
    }
}

pub async fn usage(State(st): State<AdminState>, RawQuery(query): RawQuery) -> Response {
    let query = match parameters(query.as_deref(), &USAGE_PARAMETERS) {
        Ok(query) => query,
        Err(message) => return error_json(StatusCode::BAD_REQUEST, &message),
    };
    let Some(cut) = query.get("by").and_then(|by| Cut::parse(by)) else {
        return error_json(StatusCode::BAD_REQUEST, BY_MESSAGE);
    };
    let window = match window(&query, st.clock.now()) {
        Ok(window) => window,
        Err(message) => return error_json(StatusCode::BAD_REQUEST, &message),
    };
    match read(&st.db, move |conn| usage_report(&Sqlite { conn }, cut, window)).await {
        Ok(report) => Json(report).into_response(),
        Err(e) => error_json(StatusCode::INTERNAL_SERVER_ERROR, &format!("usage report failed: {e}")),
    }
}

pub async fn latency(State(st): State<AdminState>, RawQuery(query): RawQuery) -> Response {
    let query = match parameters(query.as_deref(), &LATENCY_PARAMETERS) {
        Ok(query) => query,
        Err(message) => return error_json(StatusCode::BAD_REQUEST, &message),
    };
    let (stall_s, stall_ms) = match stall(query.get("stall_s")) {
        Ok(stall) => stall,
        Err(message) => return error_json(StatusCode::BAD_REQUEST, message),
    };
    let window = match window(&query, st.clock.now()) {
        Ok(window) => window,
        Err(message) => return error_json(StatusCode::BAD_REQUEST, &message),
    };
    match read(&st.db, move |conn| latency_report(&Sqlite { conn }, window, stall_s, stall_ms)).await {
        Ok(report) => Json(report).into_response(),
        Err(e) => error_json(StatusCode::INTERNAL_SERVER_ERROR, &format!("latency report failed: {e}")),
    }
}

pub async fn usage_rows(State(st): State<AdminState>, RawQuery(query): RawQuery) -> Response {
    let query = match parameters(query.as_deref(), &USAGE_ROWS_PARAMETERS) {
        Ok(query) => query,
        Err(message) => return error_json(StatusCode::BAD_REQUEST, &message),
    };
    let task = query.get("task").map(String::as_str).unwrap_or_default().trim();
    if task.is_empty() {
        return error_json(StatusCode::BAD_REQUEST, "task is required");
    }
    let since = match epoch(&query, "since") {
        Ok(since) => since,
        Err(message) => return error_json(StatusCode::BAD_REQUEST, &message),
    };
    let task = task.to_owned();
    match read(&st.db, move |conn| crate::db::usage_rows_on(conn, &task, since)).await {
        Ok(rows) => Json(rows).into_response(),
        Err(e) => error_json(StatusCode::INTERNAL_SERVER_ERROR, &format!("usage rows failed: {e}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::admin::AdminState;
    use crate::clock::Clock;
    use crate::config::SharedConfig;
    use crate::db::{Db, Move, NewUsage, TokenRow};
    use crate::marks::{MARK_SECONDS, Marks};
    use serde_json::{Value, json};
    use std::net::SocketAddr;
    use std::sync::Arc;

    const CONFIG: &str = "listen_proxy = \"127.0.0.1:8793\"\nlisten_admin = \"127.0.0.1:8794\"\n\n[[provider]]\nname = \"zai-a\"\nbase_url = \"https://a.example/v4\"\napi_key = \"test-key\"\nmodels = [\"glm-5.4\", \"glm-5.3-flash\"]\n\n[[provider]]\nname = \"zai-b\"\nbase_url = \"https://b.example/v4\"\napi_key = \"test-key\"\nmodels = [\"glm-5.4\"]\n";
    const FAR_AHEAD: i64 = 9_999_999_999;

    fn state(tag: &str) -> (std::path::PathBuf, AdminState) {
        let dir = std::env::temp_dir().join(format!("sandbar-gateway-reports-{tag}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("gateway.toml");
        std::fs::write(&cfg_path, CONFIG).unwrap();
        let cfg = Arc::new(SharedConfig::open(cfg_path).unwrap());
        let db = Db::open_in_dir(&dir).unwrap();
        let st = AdminState::new(db, cfg, dir.clone(), 1_700_000_000, Marks::default(), Clock::default());
        (dir, st)
    }

    struct Admin {
        http: reqwest::Client,
        base: String,
    }

    async fn admin(st: &AdminState) -> Admin {
        let app = crate::admin::router(st.db.clone(), st.cfg.clone(), st.state_dir.clone(), st.started_at, st.marks.clone(), st.clock.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>()).await.unwrap();
        });
        Admin { http: reqwest::Client::builder().no_proxy().build().unwrap(), base: format!("http://{addr}") }
    }

    async fn send(admin: &Admin, method: &str, target: &str) -> (StatusCode, String, Value) {
        let resp = admin.http.request(reqwest::Method::from_bytes(method.as_bytes()).unwrap(), format!("{}{target}", admin.base)).send().await.unwrap();
        let status = resp.status();
        let bytes = resp.bytes().await.unwrap();
        let text = String::from_utf8_lossy(&bytes).into_owned();
        (status, text.clone(), serde_json::from_str(&text).unwrap_or(Value::Null))
    }

    async fn get(admin: &Admin, target: &str) -> (StatusCode, Value) {
        let (status, _, value) = send(admin, "GET", target).await;
        (status, value)
    }

    fn call(token: &TokenRow, provider: &str, model: &str, status: u16, class: Class, tokens: crate::db::Usage, moves: Vec<Move>) -> NewUsage {
        NewUsage {
            token_id: token.id.clone(),
            task_id: token.task_id.clone(),
            project: token.project.clone(),
            bot: token.bot.clone(),
            requested_model: model.to_owned(),
            provider: provider.to_owned(),
            model: model.to_owned(),
            path: "/v1/chat/completions".to_owned(),
            stream: false,
            status,
            class,
            usage_source: if tokens.prompt.is_some() { "provider" } else { "none" }.to_owned(),
            usage: tokens,
            note: None,
            first_byte_ms: Some(7),
            longest_silence_ms: None,
            latency_ms: 9,
            moves,
        }
    }

    fn probe(provider: &str, model: &str, status: u16, class: Class) -> NewUsage {
        NewUsage {
            token_id: String::new(),
            task_id: String::new(),
            project: String::new(),
            bot: String::new(),
            requested_model: format!("{provider}/{model}"),
            provider: provider.to_owned(),
            model: model.to_owned(),
            path: "probe".to_owned(),
            stream: false,
            status,
            class,
            usage: Default::default(),
            usage_source: "none".to_owned(),
            note: Some("probe: exhausted".to_owned()),
            first_byte_ms: None,
            longest_silence_ms: None,
            latency_ms: 321,
            moves: Vec::new(),
        }
    }

    #[tokio::test]
    async fn health_is_answered_for_every_source_now() {
        let (dir, st) = state("health");
        let admin = admin(&st).await;
        let now = 1_734_140_000;
        st.clock.set(now);
        let fresh = |route: &str| {
            json!({"route": route, "state": "healthy", "marked_until": null, "failures_in_window": 0, "last_call": null, "last_probe": null})
        };
        let (status, text, body) = send(&admin, "GET", "/admin/reports/health").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            body,
            json!({"now": now, "sources": [
                {"source": "zai-a", "routes": [fresh("zai-a/glm-5.4"), fresh("zai-a/glm-5.3-flash")]},
                {"source": "zai-b", "routes": [fresh("zai-b/glm-5.4")]}
            ]}),
            "every route of every source, in configuration order, with null facts when never called: {body}"
        );
        assert!(
            text.starts_with(r#"{"now":1734140000,"sources":[{"source":"zai-a","routes":[{"route":"zai-a/glm-5.4","state":"healthy","marked_until":null,"failures_in_window":0,"last_call":null,"last_probe":null}"#),
            "the fields in the documented order: {text}"
        );

        assert!(!st.marks.cannot_serve("zai-a/glm-5.4", now), "one failing answer marks nothing");
        let (_, body) = get(&admin, "/admin/reports/health").await;
        assert_eq!(body["now"], now, "now is the gateway's clock");
        assert_eq!(body["sources"][0]["routes"][0]["failures_in_window"], 1, "but the density window holds that answer: {body}");
        assert_eq!(body["sources"][0]["routes"][0]["state"], "healthy", "one answer marks nothing");
        assert_eq!(body["sources"][0]["routes"][1]["failures_in_window"], 0, "each route has a window of its own");

        st.marks.record("zai-b/glm-5.4", now - 60);
        let (_, body) = get(&admin, "/admin/reports/health").await;
        assert_eq!(
            body["sources"][1]["routes"][0],
            json!({"route": "zai-b/glm-5.4", "state": "marked", "marked_until": now - 60 + MARK_SECONDS, "failures_in_window": 0, "last_call": null, "last_probe": null}),
            "a standing mark: {body}"
        );

        st.clock.set(now - 60 + MARK_SECONDS);
        let (_, body) = get(&admin, "/admin/reports/health").await;
        let lapsed = &body["sources"][1]["routes"][0];
        assert_eq!((body["now"].clone(), lapsed["state"].clone(), lapsed["marked_until"].clone()), (json!(now - 60 + MARK_SECONDS), json!("probing"), json!(now - 60 + MARK_SECONDS)), "the clock moved past the mark: {body}");

        st.marks.served("zai-b/glm-5.4");
        let (_, body) = get(&admin, "/admin/reports/health").await;
        let served = &body["sources"][1]["routes"][0];
        assert_eq!((served["state"].clone(), served["marked_until"].clone()), (json!("healthy"), Value::Null), "a served call takes the mark away: {body}");

        let (token, _) = crate::db::issue_token(&st.db, "261214-bhA5", "sandbar", 3600).unwrap();
        let before = crate::db::now();
        let served_tokens = crate::db::Usage { prompt: Some(10), completion: Some(1), total: Some(11), ..Default::default() };
        for row in [
            call(&token, "zai-a", "glm-5.4", 429, Class::Quota, Default::default(), Vec::new()),
            call(&token, "zai-a", "glm-5.4", 200, Class::Succeeded, served_tokens, Vec::new()),
            probe("zai-a", "glm-5.4", 0, Class::Transport),
            probe("zai-a", "glm-5.4", 429, Class::Quota),
            probe("zai-a", "glm-5.3-flash", 200, Class::Succeeded),
        ] {
            crate::db::insert_usage(&st.db, &row).unwrap();
        }
        let after = crate::db::now();
        let (_, body) = get(&admin, "/admin/reports/health").await;
        let facts = |route: &Value| {
            let event = |event: &Value| (event["class"].as_str().unwrap().to_owned(), event["status"].as_i64().unwrap(), event["at"].as_i64().unwrap());
            (route["last_call"].as_object().map(|_| event(&route["last_call"])), route["last_probe"].as_object().map(|_| event(&route["last_probe"])))
        };
        let (last_call, last_probe) = facts(&body["sources"][0]["routes"][0]);
        let (class, status, at) = last_call.expect("the route was called");
        assert_eq!((class.as_str(), status), ("succeeded", 200), "the newest call, not the refusal before it: {}", body["sources"][0]["routes"][0]);
        assert!((before..=after).contains(&at), "at is the row's own time: {at} is not in {before}..={after}");
        let (class, status, _) = last_probe.expect("the route was probed");
        assert_eq!((class.as_str(), status), ("quota", 429), "the newest probe: {}", body["sources"][0]["routes"][0]);
        let (last_call, last_probe) = facts(&body["sources"][0]["routes"][1]);
        assert!(last_call.is_none(), "a route that was only probed has no call: {}", body["sources"][0]["routes"][1]);
        assert_eq!(last_probe.map(|(class, status, _)| (class, status)), Some(("succeeded".to_owned(), 200)));
        let (last_call, last_probe) = facts(&body["sources"][1]["routes"][0]);
        assert!(last_call.is_none() && last_probe.is_none(), "another source's route takes no fact from these rows");
        assert_eq!(body["sources"][0]["routes"][0]["failures_in_window"], 0, "the answer of two minutes ago has left the window");
        let _ = std::fs::remove_dir_all(dir);
    }

    async fn usage_keys(admin: &Admin, by: &str) -> (Value, Vec<(String, i64)>) {
        let (status, body) = get(admin, &format!("/admin/reports/usage?by={by}&since=0&until={FAR_AHEAD}")).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let keys = body["buckets"].as_array().unwrap().iter().map(|bucket| (bucket["key"].as_str().unwrap().to_owned(), bucket["calls"].as_i64().unwrap())).collect();
        (body, keys)
    }

    #[tokio::test]
    async fn usage_is_cut_by_source_model_class_project_task_bot_and_session() {
        let (dir, st) = state("usage-cuts");
        let admin = admin(&st).await;
        let db = &st.db;
        let (bot_task, _) = crate::db::issue_token_owned(db, "261214-bhA5", "sandbar", None, "nightwatch", 3600).unwrap();
        let (task, _) = crate::db::issue_token(db, "261214-other", "sandbar", 3600).unwrap();
        let (session, _) = crate::db::issue_token(db, "session:abc", "sandbar", 3600).unwrap();
        let (bot_session, _) = crate::db::issue_token_owned(db, "session:def", "sandbar", None, "nightwatch", 3600).unwrap();
        let tokens = crate::db::Usage { prompt: Some(10), completion: Some(1), total: Some(11), ..Default::default() };
        for row in [
            call(&bot_task, "zai-a", "glm-5.4", 200, Class::Succeeded, tokens.clone(), Vec::new()),
            call(&task, "zai-b", "glm-5.4", 200, Class::Succeeded, tokens.clone(), Vec::new()),
            call(&session, "zai-a", "glm-5.4", 200, Class::Succeeded, tokens, Vec::new()),
            call(&bot_session, "zai-b", "glm-5.3-flash", 500, Class::ServerError, Default::default(), Vec::new()),
            probe("zai-c", "glm-5.4", 429, Class::Quota),
        ] {
            crate::db::insert_usage(db, &row).unwrap();
        }

        let expected: [(&str, Vec<(&str, i64)>); 7] = [
            ("source", vec![("zai-a", 2), ("zai-b", 2), ("zai-c", 1)]),
            ("model", vec![("glm-5.4", 4), ("glm-5.3-flash", 1)]),
            ("class", vec![("succeeded", 3), ("quota", 1), ("server error", 1)]),
            ("project", vec![("sandbar", 4)]),
            ("task", vec![("261214-bhA5", 1), ("261214-other", 1)]),
            ("bot", vec![("nightwatch", 2)]),
            ("session", vec![("abc", 1)]),
        ];
        for (by, keys) in expected {
            let (body, got) = usage_keys(&admin, by).await;
            let got: Vec<(&str, i64)> = got.iter().map(|(key, calls)| (key.as_str(), *calls)).collect();
            assert_eq!(got, keys, "by {by}: the buckets the cut has, most calls first and then by key: {body}");
            assert_eq!((body["by"].as_str(), body["since"].as_i64(), body["until"].as_i64()), (Some(by), Some(0), Some(FAR_AHEAD)), "{body}");
        }
        let (_, sessions) = usage_keys(&admin, "session").await;
        assert_eq!(sessions, [("abc".to_owned(), 1)], "a person's session is under session; a bot's session never is: {sessions:?}");
        let (_, tasks) = usage_keys(&admin, "task").await;
        assert!(tasks.iter().all(|(key, _)| !key.starts_with("session:")), "a session, a person's or a bot's, is not a task: {tasks:?}");
        let (_, bots) = usage_keys(&admin, "bot").await;
        assert_eq!(bots, [("nightwatch".to_owned(), 2)], "the bot's task and the bot's session are both under the bot: {bots:?}");
        let (_, sources) = usage_keys(&admin, "source").await;
        assert_eq!(sources.iter().find(|(key, _)| key == "zai-c").map(|(_, calls)| *calls), Some(1), "the probe is under its source");
        let (body, _) = usage_keys(&admin, "class").await;
        assert_eq!(body["buckets"][0]["calls"], 3, "the probe is under its class: succeeded 3 and quota 1 with it");
        let (body, _) = usage_keys(&admin, "project").await;
        assert_eq!(body["buckets"][0]["calls"], 4, "and under no other cut: the probe has no project");
        assert_eq!(
            body["buckets"][0],
            json!({"key": "sandbar", "calls": 4, "classes": {"succeeded": 3, "quota": 0, "authentication": 0, "bad request": 0, "server error": 1, "timed out": 0, "transport": 0},
                   "prompt_tokens": 30, "completion_tokens": 3, "cache_read_tokens": null, "cache_write_tokens": null, "total_tokens": 33, "uncached_tokens": null, "cache_hit": null, "moved_calls": 0, "moves": 0}),
            "a bucket's whole shape: {body}"
        );

        st.clock.set(1_800_000_000);
        let (status, body) = get(&admin, "/admin/reports/usage?by=source").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!((body["since"].clone(), body["until"].clone()), (json!(1_800_000_000 - DEFAULT_WINDOW_S), json!(1_800_000_000)), "until is now, since a day before it: {body}");
        assert_eq!(body["buckets"], json!([]), "nothing was called on that day");
        let until = crate::db::now() + 10;
        let (_, body) = get(&admin, &format!("/admin/reports/usage?by=source&until={until}")).await;
        assert_eq!((body["since"].as_i64(), body["until"].as_i64()), (Some(until - DEFAULT_WINDOW_S), Some(until)), "since defaults to a day before the until given");
        assert_eq!(body["buckets"].as_array().unwrap().len(), 3);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_report_is_answered_from_rows() {
        let (dir, st) = state("usage-sums");
        let admin = admin(&st).await;
        let db = &st.db;
        let (token, _) = crate::db::issue_token(db, "261214-bhA5", "sandbar", 3600).unwrap();
        let one_move = || {
            vec![Move { from: "zai-b/glm-5.4".to_owned(), why: Class::Quota.name(), status: 429, answer_ms: 5, context_tokens: Some(100), cached_tokens: None }]
        };
        let two_moves = || {
            let mut moves = one_move();
            moves.push(Move { from: "zai-c/glm-5.4".to_owned(), why: Class::ServerError.name(), status: 503, answer_ms: 9, context_tokens: Some(100), cached_tokens: None });
            moves
        };
        let tokens = |prompt: Option<i64>, completion: Option<i64>, cache_read: Option<i64>, cache_write: Option<i64>, total: Option<i64>| crate::db::Usage { prompt, completion, cache_read, cache_write, total };
        let rows = [
            (call(&token, "zai-a", "glm-5.4", 200, Class::Succeeded, tokens(Some(100), Some(10), Some(50), None, Some(110)), Vec::new()), Vec::new()),
            (call(&token, "zai-a", "glm-5.4", 429, Class::Quota, tokens(None, None, None, None, None), one_move()), one_move()),
            (call(&token, "zai-a", "glm-5.4", 503, Class::ServerError, tokens(Some(7), Some(2), None, Some(3), Some(9)), two_moves()), two_moves()),
            (call(&token, "zai-b", "glm-5.4", 200, Class::Succeeded, tokens(Some(1), Some(1), Some(1), Some(1), Some(2)), Vec::new()), Vec::new()),
            (call(&token, "zai-b", "glm-5.4", 401, Class::Authentication, tokens(None, None, None, None, None), one_move()), one_move()),
        ];
        let outside = call(&token, "zai-a", "glm-5.4", 200, Class::Succeeded, tokens(Some(1000), Some(1000), Some(1000), Some(1000), Some(2000)), Vec::new());
        crate::db::insert_usage(db, &outside).unwrap();
        let outside_id = crate::db::calls_for_token(db, &token.id).unwrap()[0].id;
        st.db.lock().execute("UPDATE usage SET created_at = 1 WHERE id = ?1", params![outside_id]).unwrap();
        let until = crate::db::now() + 1;
        let since = until - 3_600;
        for (row, _) in &rows {
            crate::db::insert_usage(db, row).unwrap();
        }

        type Pick = fn(&crate::db::Usage) -> Option<i64>;
        const FIELDS: [(&str, Pick); 5] = [
            ("prompt_tokens", |u| u.prompt),
            ("completion_tokens", |u| u.completion),
            ("cache_read_tokens", |u| u.cache_read),
            ("cache_write_tokens", |u| u.cache_write),
            ("total_tokens", |u| u.total),
        ];
        let sums = |rows: Vec<&(NewUsage, Vec<Move>)>| -> Value {
            let sum = |pick: Pick| -> Value {
                let values: Vec<i64> = rows.iter().filter_map(|(row, _)| pick(&row.usage)).collect();
                if values.is_empty() { Value::Null } else { json!(values.into_iter().sum::<i64>()) }
            };
            let mut classes = serde_json::Map::new();
            for class in CLASSES {
                classes.insert(class.name().to_owned(), json!(rows.iter().filter(|(row, _)| row.class == class).count()));
            }
            let mut bucket = serde_json::Map::new();
            bucket.insert("calls".to_owned(), json!(rows.len()));
            bucket.insert("classes".to_owned(), Value::Object(classes));
            for (field, pick) in FIELDS {
                bucket.insert(field.to_owned(), sum(pick));
            }
            let naming_both: Vec<(i64, i64)> = rows.iter().filter_map(|(row, _)| Some((row.usage.prompt?, row.usage.cache_read?))).collect();
            let prompt = naming_both.iter().map(|(prompt, _)| *prompt).sum::<i64>();
            let cached = naming_both.iter().map(|(_, cached)| *cached).sum::<i64>();
            bucket.insert("uncached_tokens".to_owned(), if naming_both.is_empty() { Value::Null } else { json!(prompt - cached) });
            bucket.insert("cache_hit".to_owned(), if prompt == 0 { Value::Null } else { json!((cached as f64 / prompt as f64 * 10_000.0).round() / 10_000.0) });
            bucket.insert("moved_calls".to_owned(), json!(rows.iter().filter(|(_, moves)| !moves.is_empty()).count()));
            bucket.insert("moves".to_owned(), json!(rows.iter().map(|(_, moves)| moves.len()).sum::<usize>()));
            Value::Object(bucket)
        };
        let by_source = |provider: &str| {
            let mut bucket = sums(rows.iter().filter(|(row, _)| row.provider == provider).collect());
            bucket["key"] = json!(provider);
            bucket
        };
        let (status, body) = get(&admin, &format!("/admin/reports/usage?by=source&since={since}&until={until}")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["buckets"], json!([by_source("zai-a"), by_source("zai-b")]), "the figures are sums over the rows of each source: {body}");
        assert_eq!(body["buckets"][0]["calls"], 3, "the row outside since/until is not counted: it is a fourth call of zai-a");
        assert_eq!((body["buckets"][0]["moved_calls"].clone(), body["buckets"][0]["moves"].clone()), (json!(2), json!(3)), "moved calls count rows with a move; moves count the moves: {body}");

        let (_, body) = get(&admin, &format!("/admin/reports/usage?by=class&since={since}&until={until}")).await;
        for class in CLASSES {
            let of_class: Vec<&(NewUsage, Vec<Move>)> = rows.iter().filter(|(row, _)| row.class == class).collect();
            let Some(bucket) = body["buckets"].as_array().unwrap().iter().find(|bucket| bucket["key"] == class.name()) else {
                assert!(of_class.is_empty(), "{} has a row and no bucket: {body}", class.name());
                continue;
            };
            let mut expected = sums(of_class);
            expected["key"] = json!(class.name());
            assert_eq!(*bucket, expected, "{}: {body}", class.name());
        }
        assert_eq!(body["buckets"].as_array().unwrap().len(), 4, "a class nobody's row ended in has no bucket: {body}");

        let (_, body) = get(&admin, "/admin/reports/usage?by=source&since=0&until=2").await;
        assert_eq!(body["buckets"], json!([{"key": "zai-a", "calls": 1, "classes": {"succeeded": 1, "quota": 0, "authentication": 0, "bad request": 0, "server error": 0, "timed out": 0, "transport": 0},
            "prompt_tokens": 1000, "completion_tokens": 1000, "cache_read_tokens": 1000, "cache_write_tokens": 1000, "total_tokens": 2000, "uncached_tokens": 0, "cache_hit": 1.0, "moved_calls": 0, "moves": 0}]), "the window is [since, until): the row moved to the first second is the only one in it: {body}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_bucket_says_its_uncached_tokens_and_its_cache_hit() {
        let (dir, st) = state("usage-cache");
        let admin = admin(&st).await;
        let (token, _) = crate::db::issue_token(&st.db, "261214-bhA5", "sandbar", 3600).unwrap();
        let usage = |prompt: Option<i64>, cache_read: Option<i64>| crate::db::Usage { prompt, completion: prompt.map(|_| 1), cache_read, cache_write: None, total: prompt.map(|prompt| prompt + 1) };
        for (provider, model, status, class, tokens) in [
            ("zai-a", "glm-5.4", 200, Class::Succeeded, usage(Some(100), Some(50))),
            ("zai-a", "glm-5.4", 429, Class::Quota, usage(None, None)),
            ("zai-a", "glm-5.3-flash", 503, Class::ServerError, usage(Some(7), None)),
            ("zai-b", "glm-5.4", 200, Class::Succeeded, usage(Some(10), Some(10))),
            ("zai-b", "glm-5.4", 200, Class::Succeeded, usage(Some(30), Some(0))),
            ("zai-c", "glm-5.4", 200, Class::Succeeded, usage(Some(100), Some(100))),
            ("zai-c", "glm-5.4", 504, Class::TimedOut, usage(None, None)),
            ("zai-d", "glm-5.4", 200, Class::Succeeded, usage(Some(0), Some(0))),
        ] {
            crate::db::insert_usage(&st.db, &call(&token, provider, model, status, class, tokens, Vec::new())).unwrap();
        }
        let figures = |body: &Value| {
            let mut figures = serde_json::Map::new();
            for bucket in body["buckets"].as_array().unwrap() {
                figures.insert(bucket["key"].as_str().unwrap().to_owned(), json!({"uncached_tokens": bucket["uncached_tokens"], "cache_hit": bucket["cache_hit"]}));
            }
            Value::Object(figures)
        };
        for (by, expected) in [
            ("source", json!({"zai-a": {"uncached_tokens": 50, "cache_hit": 0.5}, "zai-b": {"uncached_tokens": 30, "cache_hit": 0.25}, "zai-c": {"uncached_tokens": 0, "cache_hit": 1.0}, "zai-d": {"uncached_tokens": 0, "cache_hit": null}})),
            ("model", json!({"glm-5.4": {"uncached_tokens": 80, "cache_hit": 0.6667}, "glm-5.3-flash": {"uncached_tokens": null, "cache_hit": null}})),
            ("class", json!({"succeeded": {"uncached_tokens": 80, "cache_hit": 0.6667}, "quota": {"uncached_tokens": null, "cache_hit": null}, "server error": {"uncached_tokens": null, "cache_hit": null}, "timed out": {"uncached_tokens": null, "cache_hit": null}})),
            ("project", json!({"sandbar": {"uncached_tokens": 80, "cache_hit": 0.6667}})),
            ("task", json!({"261214-bhA5": {"uncached_tokens": 80, "cache_hit": 0.6667}})),
            ("bot", json!({})),
            ("session", json!({})),
        ] {
            let (status, body) = get(&admin, &format!("/admin/reports/usage?by={by}&since=0&until={FAR_AHEAD}")).await;
            assert_eq!(status, StatusCode::OK, "{body}");
            assert_eq!(figures(&body), expected, "by {by}: every bucket of every cut says its uncached tokens and its cache hit: {body}");
        }
        let (status, text, body) = send(&admin, "GET", &format!("/admin/reports/usage?by=source&since=0&until={FAR_AHEAD}")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            body["buckets"][0],
            json!({"key": "zai-a", "calls": 3, "classes": {"succeeded": 1, "quota": 1, "authentication": 0, "bad request": 0, "server error": 1, "timed out": 0, "transport": 0},
                   "prompt_tokens": 107, "completion_tokens": 2, "cache_read_tokens": 50, "cache_write_tokens": null, "total_tokens": 109, "uncached_tokens": 50, "cache_hit": 0.5, "moved_calls": 0, "moves": 0}),
            "a bucket keeps every key it answered and gains the two: {body}"
        );
        let wire = |key: &str| {
            let start = text.find(&format!(r#""key":"{key}""#)).unwrap_or_else(|| panic!("{key} is in the answer: {text}"));
            let rest = &text[start..];
            let end = rest[1..].find(r#""key":""#).map_or(rest.len(), |end| end + 1);
            &rest[..end]
        };
        for (key, tail) in [
            ("zai-a", r#""total_tokens":109,"uncached_tokens":50,"cache_hit":0.5,"moved_calls":0,"moves":0}"#),
            ("zai-b", r#""total_tokens":42,"uncached_tokens":30,"cache_hit":0.25,"moved_calls":0,"moves":0}"#),
            ("zai-c", r#""total_tokens":101,"uncached_tokens":0,"cache_hit":1.0,"moved_calls":0,"moves":0}"#),
            ("zai-d", r#""total_tokens":1,"uncached_tokens":0,"cache_hit":null,"moved_calls":0,"moves":0}"#),
        ] {
            assert!(wire(key).contains(tail), "{key}: the two figures follow the token sums, before the moves; a hit that is whole is written 1.0, and a bucket with nothing to measure says null: {text}");
        }
        assert_eq!((cache_hit_of(Some(3), Some(1)), cache_hit_of(Some(3), Some(2))), (Some(0.3333), Some(0.6667)), "four decimals");
        assert_eq!((cache_hit_of(Some(0), Some(0)), cache_hit_of(None, None), cache_hit_of(Some(10), None)), (None, None, None), "no row has both values, or the rows that do have prompt tokens summing to 0");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_report_refuses_any_other_question() {
        let (dir, st) = state("refusals");
        let admin = admin(&st).await;
        for target in [
            "/admin/reports/usage?by=caller",
            "/admin/reports/usage?by=nobody",
            "/admin/reports/usage?by=",
            "/admin/reports/usage",
            "/admin/reports/usage?since=0",
            "/admin/reports/usage?by=Source",
        ] {
            let (status, body) = get(&admin, target).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{target}: {body}");
            assert_eq!(body["error"]["message"], BY_MESSAGE, "{target}: there is no caller to cut by: {body}");
        }
        for name in ["sql", "query", "q", "filter", "sort", "limit", "by%20source"] {
            for target in [
                format!("/admin/reports/health?{name}=1"),
                format!("/admin/reports/health?{name}"),
                format!("/admin/reports/usage?by=source&{name}=select"),
                format!("/admin/reports/latency?{name}=1"),
            ] {
                let (status, body) = get(&admin, &target).await;
                assert_eq!(status, StatusCode::BAD_REQUEST, "{target}: {body}");
                assert_eq!(body["error"]["message"], "unknown parameter", "{target}: {body}");
            }
        }
        for (target, message) in [
            ("/admin/reports/latency?stall_s=0", STALL_MESSAGE),
            ("/admin/reports/latency?stall_s=-1", STALL_MESSAGE),
            ("/admin/reports/latency?stall_s=abc", STALL_MESSAGE),
            ("/admin/reports/latency?stall_s=1.5", STALL_MESSAGE),
            ("/admin/reports/latency?stall_s=99999999999999999", STALL_MESSAGE),
            ("/admin/reports/latency?since=yesterday", "since must be epoch seconds"),
            ("/admin/reports/latency?until=2000-01-01", "until must be epoch seconds"),
            ("/admin/reports/usage?by=source&since=", "since must be epoch seconds"),
            ("/admin/reports/usage?by=source&stall_s=5", "unknown parameter"),
            ("/admin/reports/latency?by=source", "unknown parameter"),
            ("/admin/reports/usage?by=source&since=1&since=2", "since is given twice"),
        ] {
            let (status, body) = get(&admin, target).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{target}: {body}");
            assert_eq!(body["error"]["message"], message, "{target}: {body}");
        }
        for method in ["POST", "PUT", "DELETE", "PATCH"] {
            for path in ["/admin/reports/health", "/admin/reports/usage?by=source", "/admin/reports/latency"] {
                let (status, _, _) = send(&admin, method, path).await;
                assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED, "{method} {path}: a report answers GET only");
            }
        }
        let (status, body) = get(&admin, "/admin/reports/latency?stall_s=300&since=0").await;
        assert_eq!((status, body["stall_s"].clone(), body["buckets"].clone()), (StatusCode::OK, json!(300), json!([])), "{body}");
        let _ = std::fs::remove_dir_all(dir);
    }

    fn own_figures(values: Vec<i64>) -> Value {
        if values.is_empty() {
            return json!({"n": 0, "p50": null, "p90": null, "p99": null, "max": null});
        }
        let mut sorted = values;
        sorted.sort_unstable();
        let at = |p: f64| -> f64 {
            let rank = p * (sorted.len() - 1) as f64;
            let low = rank as usize;
            let high = (low + 1).min(sorted.len() - 1);
            sorted[low] as f64 + (sorted[high] - sorted[low]) as f64 * (rank - low as f64)
        };
        json!({"n": sorted.len(), "p50": at(0.5), "p90": at(0.9), "p99": at(0.99), "max": sorted[sorted.len() - 1]})
    }

    fn assert_figures(answer: &Value, own: &Value, what: &str) {
        assert_eq!(answer["n"], own["n"], "{what}: {answer} against {own}");
        for figure in ["p50", "p90", "p99", "max"] {
            match (answer[figure].as_f64(), own[figure].as_f64()) {
                (None, None) => {}
                (Some(answer), Some(own)) => assert!((answer - own).abs() < 0.0011, "{what} {figure}: {answer} against {own}, linear interpolation rounded to a thousandth"),
                _ => panic!("{what} {figure}: {answer} against {own}"),
            }
        }
    }

    fn every_key(value: &Value, keys: &mut Vec<String>) {
        match value {
            Value::Object(map) => {
                for (key, value) in map {
                    keys.push(key.clone());
                    every_key(value, keys);
                }
            }
            Value::Array(items) => items.iter().for_each(|item| every_key(item, keys)),
            _ => {}
        }
    }

    #[tokio::test]
    async fn latency_comes_as_true_percentiles_cut_at_the_watchdogs_bound() {
        let (dir, st) = state("latency");
        let admin = admin(&st).await;
        let (token, _) = crate::db::issue_token(&st.db, "261214-bhA5", "sandbar", 3600).unwrap();
        type Row = (&'static str, &'static str, bool, Option<i64>, i64, Option<i64>);
        const ROWS: [Row; 9] = [
            ("zai-a", "glm-5.4", true, Some(410), 900, Some(200)),
            ("zai-a", "glm-5.4", true, Some(2200), 6_000, Some(900)),
            ("zai-a", "glm-5.4", false, None, 300_000, None),
            ("zai-a", "glm-5.4", true, Some(5_100), 5_400, None),
            ("zai-a", "glm-5.4", true, None, 300_000, Some(0)),
            ("zai-a", "glm-5.4", true, None, 1_500, Some(1_500)),
            ("zai-a", "glm-5.3-flash", false, None, 299_999, None),
            ("zai-b", "glm-5.4", false, None, 5, None),
            ("zai-b", "glm-5.4", false, None, 7, None),
        ];
        for (provider, model, stream, first_byte_ms, latency_ms, longest_silence_ms) in ROWS {
            let mut row = call(&token, provider, model, 200, Class::Succeeded, Default::default(), Vec::new());
            (row.stream, row.first_byte_ms, row.latency_ms, row.longest_silence_ms) = (stream, first_byte_ms, latency_ms, longest_silence_ms);
            crate::db::insert_usage(&st.db, &row).unwrap();
        }
        let until = crate::db::now() + 1;
        let since = until - 3_600;
        let crossing = |row: &Row, stall_ms: i64| {
            if row.2 { row.5.is_some_and(|silence| silence >= stall_ms) } else { row.4 >= stall_ms }
        };

        let (status, text, body) = send(&admin, "GET", &format!("/admin/reports/latency?since={since}&until={until}")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!((body["stall_s"].clone(), body["since"].as_i64(), body["until"].as_i64()), (json!(300), Some(since), Some(until)), "stall_s defaults to the watchdog's 300 s: {body}");
        let buckets = body["buckets"].as_array().unwrap();
        let names: Vec<String> = buckets.iter().map(|bucket| format!("{}/{}", bucket["source"].as_str().unwrap(), bucket["model"].as_str().unwrap())).collect();
        assert_eq!(names, ["zai-a/glm-5.3-flash", "zai-a/glm-5.4", "zai-b/glm-5.4"], "one bucket per source and model, sorted by source then model: {body}");
        for bucket in buckets {
            let source = bucket["source"].as_str().unwrap();
            let model = bucket["model"].as_str().unwrap();
            let of: Vec<Row> = ROWS.iter().copied().filter(|row| row.0 == source && row.1 == model).collect();
            assert_eq!((bucket["calls"].as_i64(), bucket["streamed_calls"].as_i64()), (Some(of.len() as i64), Some(of.iter().filter(|row| row.2).count() as i64)), "{bucket}");
            let crossed = of.iter().filter(|row| crossing(row, 300_000)).count();
            assert_eq!(bucket["crossed_stall"].as_i64(), Some(crossed as i64), "the streams whose longest silence and the calls whose whole time reach 300 s: {bucket}");
            assert!((bucket["crossed_share"].as_f64().unwrap() - crossed as f64 / of.len() as f64).abs() < 0.0011, "the share of calls that crossed: {bucket}");
            for (field, pick) in [
                ("first_byte_ms", (|row: &Row| row.3) as fn(&Row) -> Option<i64>),
                ("latency_ms", |row| Some(row.4)),
                ("longest_silence_ms", |row| row.5),
            ] {
                let values: Vec<i64> = of.iter().filter_map(pick).collect();
                assert_figures(&bucket[field], &own_figures(values.clone()), &format!("{source}/{model} {field}"));
                assert_eq!(bucket[field]["n"], values.len(), "n is the number of rows that have the value: {bucket}");
            }
        }
        assert_eq!(buckets[0]["first_byte_ms"], json!({"n": 0, "p50": null, "p90": null, "p99": null, "max": null}), "all four figures are null when n is 0: {body}");
        assert_eq!(buckets[0]["longest_silence_ms"]["n"], 0, "a call that was not a stream has no silence: {body}");
        assert_eq!(buckets[1]["crossed_share"], 0.167, "one of six: {body}");
        assert_eq!(buckets[2]["latency_ms"], json!({"n": 2, "p50": 6, "p90": 6.8, "p99": 6.98, "max": 7}), "between the two order statistics, linearly: {body}");
        let mut keys = Vec::new();
        every_key(&body, &mut keys);
        assert!(keys.iter().all(|key| !["avg", "mean", "average"].iter().any(|word| key.to_lowercase().contains(word))), "no average is reported: {keys:?}");
        assert!(!text.contains("average") && !text.contains("\"mean\"") && !text.contains("avg"), "{text}");

        let (_, body) = get(&admin, &format!("/admin/reports/latency?stall_s=1&since={since}&until={until}")).await;
        assert_eq!(body["stall_s"], 1, "the answer carries the bound it was cut at: {body}");
        for bucket in body["buckets"].as_array().unwrap() {
            let of: Vec<Row> = ROWS.iter().copied().filter(|row| row.0 == bucket["source"].as_str().unwrap() && row.1 == bucket["model"].as_str().unwrap()).collect();
            let crossed = of.iter().filter(|row| crossing(row, 1_000)).count();
            assert_eq!(bucket["crossed_stall"].as_i64(), Some(crossed as i64), "at a bound of one second: {bucket}");
        }
        assert_eq!(body["buckets"][1]["crossed_stall"], 2, "the stream silent for 1.5 s and the call that took 300 s cross one second; the stream with no silence never does: {body}");
        assert_eq!(body["buckets"][0]["crossed_stall"], 1);
        assert_eq!(body["buckets"][2]["crossed_stall"], 0);

        let empty = latency_bucket("zai-a".to_owned(), "glm-5.4".to_owned(), &[], 1_000);
        assert_eq!((empty.calls, empty.crossed_stall, empty.crossed_share), (0, 0, Rounded(0.0)), "no calls: the share is 0");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_task_s_usage_rows_come_by_task_in_write_order_and_the_route_serves_loopback_only() {
        let (dir, st) = state("usage-rows");
        let (token, _) = crate::db::issue_token(&st.db, "261222-VAHS", "sandbar", 3600).unwrap();
        let (other, _) = crate::db::issue_token(&st.db, "261222-OTHER", "sandbar", 3600).unwrap();
        let usage = |prompt: Option<i64>, cache_read: Option<i64>, completion: Option<i64>| crate::db::Usage { prompt, completion, cache_read, cache_write: None, total: None };
        for (tok, provider, model, status, class, tokens) in [
            (&token, "zai-a", "glm-5.4", 200, Class::Succeeded, usage(Some(100), Some(50), Some(7))),
            (&other, "zai-a", "glm-5.4", 200, Class::Succeeded, usage(Some(1000), Some(0), Some(70))),
            (&token, "zai-b", "glm-5.4", 200, Class::Succeeded, usage(Some(30), Some(30), Some(3))),
            (&token, "zai-a", "glm-5.3-flash", 429, Class::Quota, usage(None, None, None)),
        ] {
            crate::db::insert_usage(&st.db, &call(tok, provider, model, status, class, tokens, Vec::new())).unwrap();
        }
        let admin = admin(&st).await;
        let (status, text, body) = send(&admin, "GET", "/admin/usage/rows?task=261222-VAHS").await;
        assert_eq!(status, StatusCode::OK, "{text}");
        let rows = body.as_array().expect("an array of rows");
        assert_eq!(rows.len(), 3, "the other task's row is not this task's: {text}");
        assert_eq!(rows[0], json!({"created_at": rows[0]["created_at"], "model": "glm-5.4", "provider": "zai-a", "prompt_tokens": 100, "cache_read_tokens": 50, "completion_tokens": 7}), "a row keeps its own figures and the six fields in the documented order: {text}");
        assert_eq!((rows[1]["provider"].clone(), rows[1]["prompt_tokens"].clone()), (json!("zai-b"), json!(30)), "the write order is kept across providers: {text}");
        assert_eq!((rows[2]["model"].clone(), rows[2]["prompt_tokens"].clone(), rows[2]["cache_read_tokens"].clone()), (json!("glm-5.3-flash"), Value::Null, Value::Null), "a call the provider gave no usage for keeps null figures: {text}");
        let stamps: Vec<i64> = rows.iter().map(|r| r["created_at"].as_i64().unwrap()).collect();
        assert!(stamps.windows(2).all(|w| w[0] <= w[1]), "oldest first: {stamps:?}");
        assert!(text.starts_with(r#"[{"created_at":"#), "the fields in the documented order: {text}");

        let (_, body) = get(&admin, "/admin/usage/rows?task=261222-VAHS&since=0").await;
        assert_eq!(body.as_array().unwrap().len(), 3, "since 0 leaves every row in");
        let (_, body) = get(&admin, &format!("/admin/usage/rows?task=261222-VAHS&since={}", crate::db::now() + 100)).await;
        assert_eq!(body, json!([]), "a since ahead of every row leaves none");
        let (_, body) = get(&admin, "/admin/usage/rows?task=261222-none").await;
        assert_eq!(body, json!([]), "a task without rows answers an empty array, not a refusal");
        for (target, message) in [
            ("/admin/usage/rows", "task is required"),
            ("/admin/usage/rows?task=", "task is required"),
            ("/admin/usage/rows?task=261222-VAHS&since=abc", "since must be epoch seconds"),
            ("/admin/usage/rows?task=261222-VAHS&until=5", "unknown parameter"),
            ("/admin/usage/rows?task=a&task=b", "task is given twice"),
        ] {
            let (status, text, _) = send(&admin, "GET", target).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{target}: the route reads one task and names what it refuses: {text}");
            assert!(text.contains(&format!("\"message\":\"{message}\"")), "{target}: {text}");
        }

        for (peer, expected, note) in [([10, 0, 0, 5], StatusCode::FORBIDDEN, "the rows sit behind the admin listener's loopback guard like every other admin route"), ([127, 0, 0, 1], StatusCode::OK, "and a loopback peer reads them")] {
            let peer = std::net::SocketAddr::from((std::net::IpAddr::V4(std::net::Ipv4Addr::from(peer)), 5000));
            let app = crate::admin::router(st.db.clone(), st.cfg.clone(), st.state_dir.clone(), st.started_at, st.marks.clone(), st.clock.clone()).layer(axum::extract::connect_info::MockConnectInfo(peer));
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            tokio::spawn(async move { axum::serve(listener, app).await.unwrap(); });
            let resp = admin.http.get(format!("{base}/admin/usage/rows?task=261222-VAHS")).send().await.unwrap();
            assert_eq!(resp.status(), expected, "{note} (peer {peer})");
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn the_window_of_a_report_is_read_through_the_index_on_created_at() {
        let (dir, st) = state("index");
        let conn = st.db.lock();
        let indexes: Vec<String> = conn
            .prepare("SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'usage'")
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert!(indexes.contains(&"usage_created_at".to_owned()), "{indexes:?}");
        let mut plan = conn.prepare("EXPLAIN QUERY PLAN SELECT provider FROM usage WHERE created_at >= 1 AND created_at < 2").unwrap();
        let steps: Vec<String> = plan.query_map([], |r| r.get(3)).unwrap().collect::<Result<Vec<_>, _>>().unwrap();
        assert!(steps.iter().any(|step| step.contains("usage_created_at")), "the window is an indexed range: {steps:?}");
        drop(plan);
        drop(conn);
        let _ = std::fs::remove_dir_all(dir);
    }
}

