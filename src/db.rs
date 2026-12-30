//! SQLite store: task-bound tokens (hash only) and per-request usage.
//!
//! One connection behind a mutex; every operation is a short synchronous statement,
//! called from `spawn_blocking` or from the CLI. No other database exists.

use anyhow::{Context, Result};
use rusqlite::{Connection, OpenFlags, OptionalExtension, params};
use serde::Serialize;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

pub const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS tokens (
    id          TEXT PRIMARY KEY,
    token_hash  TEXT NOT NULL UNIQUE,
    task_id     TEXT NOT NULL,
    project     TEXT NOT NULL,
    created_at  INTEGER NOT NULL,
    expires_at  INTEGER NOT NULL,
    revoked_at  INTEGER,
    owner       TEXT
);
CREATE TABLE IF NOT EXISTS usage (
    id                  INTEGER PRIMARY KEY,
    token_id            TEXT NOT NULL,
    task_id             TEXT NOT NULL,
    project             TEXT NOT NULL,
    provider            TEXT NOT NULL,
    model               TEXT NOT NULL,
    path                TEXT NOT NULL,
    stream              INTEGER NOT NULL,
    status              INTEGER NOT NULL,
    prompt_tokens       INTEGER,
    completion_tokens   INTEGER,
    cache_read_tokens   INTEGER,
    total_tokens       INTEGER,
    -- provider = taken from the provider's usage object; none = provider gave none
    usage_source        TEXT NOT NULL,
    note                TEXT,
    latency_ms          INTEGER NOT NULL,
    created_at          INTEGER NOT NULL
);
"#;

const INDEXES: &str = "
CREATE INDEX IF NOT EXISTS usage_task ON usage(task_id);
CREATE INDEX IF NOT EXISTS usage_token ON usage(token_id);
CREATE INDEX IF NOT EXISTS usage_task_source ON usage(task_id, model, class);
CREATE INDEX IF NOT EXISTS usage_created_at ON usage(created_at);
";

const TOKEN_COLUMNS_ADDED_IN_PLACE: &[(&str, &str)] = &[("owner", "TEXT"), ("bot", "TEXT NOT NULL DEFAULT ''")];

const USAGE_COLUMNS_ADDED_IN_PLACE: &[(&str, &str)] = &[
    ("requested_model", "TEXT NOT NULL DEFAULT ''"),
    ("class", "TEXT NOT NULL DEFAULT ''"),
    ("cache_write_tokens", "INTEGER"),
    ("first_byte_ms", "INTEGER"),
    ("longest_silence_ms", "INTEGER"),
    ("moves", "TEXT NOT NULL DEFAULT '[]'"),
    ("bot", "TEXT NOT NULL DEFAULT ''"),
];

fn add_missing_columns(conn: &Connection, table: &str, columns: &[(&str, &str)]) -> Result<()> {
    let present: Vec<String> = conn
        .prepare(&format!("PRAGMA table_info({table})"))?
        .query_map([], |r| r.get::<_, String>(1))?
        .collect::<Result<Vec<_>, _>>()?;
    for (name, declaration) in columns {
        if !present.iter().any(|column| column == name) {
            conn.execute(&format!("ALTER TABLE {table} ADD COLUMN {name} {declaration}"), [])?;
        }
    }
    Ok(())
}

pub fn now() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() as i64
}

#[derive(Clone)]
pub struct Db {
    writer: Arc<Mutex<Connection>>,
    path: PathBuf,
}

impl Db {
    pub fn open(path: &Path) -> Result<Db> {
        let conn = Connection::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        conn.execute_batch("PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL;")?;
        conn.execute_batch(SCHEMA)?;
        // Databases created before tokens carried an owner keep working: the column is
        // added in place and existing rows stay NULL (revocable by anyone).
        add_missing_columns(&conn, "tokens", TOKEN_COLUMNS_ADDED_IN_PLACE)?;
        add_missing_columns(&conn, "usage", USAGE_COLUMNS_ADDED_IN_PLACE)?;
        conn.execute_batch(INDEXES)?;
        Ok(Db { writer: Arc::new(Mutex::new(conn)), path: path.to_path_buf() })
    }

    pub fn open_in_dir(state_dir: &Path) -> Result<Db> {
        std::fs::create_dir_all(state_dir)?;
        Db::open(&state_dir.join("gateway.db"))
    }

    pub fn lock(&self) -> std::sync::MutexGuard<'_, Connection> {
        self.writer.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn read_only(&self) -> Result<Connection> {
        Ok(Connection::open_with_flags(
            &self.path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?)
    }
}

#[derive(Debug, Clone)]
pub struct TokenRow {
    pub id: String,
    pub task_id: String,
    pub project: String,
    pub expires_at: i64,
    /// The control plane's data directory that issued the token; `None` for tokens issued
    /// before owners existed (those stay revocable by anyone).
    pub owner: Option<String>,
    pub bot: String,
}

#[derive(Debug, Clone, Default)]
pub struct UsageCounts {
    pub usage: Usage,
    pub requests: i64,
    pub requests_without_usage: i64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Usage {
    pub prompt: Option<i64>,
    pub completion: Option<i64>,
    pub cache_read: Option<i64>,
    pub cache_write: Option<i64>,
    pub total: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SourceUsage {
    pub route: String,
    pub calls: i64,
    pub prompt_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,
    pub cache_read_tokens: Option<i64>,
    pub cache_write_tokens: Option<i64>,
    pub total_tokens: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct MovedFrom {
    pub from: String,
    pub why: String,
    pub moves: i64,
}

#[derive(Debug, Clone, Default)]
pub struct TokenUsage {
    pub counts: UsageCounts,
    pub sources: Vec<SourceUsage>,
    pub classes: crate::reports::ClassCounts,
    pub moved_from: Vec<MovedFrom>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class {
    Succeeded,
    Quota,
    Authentication,
    BadRequest,
    ServerError,
    TimedOut,
    Transport,
}

pub const CLASSES: [Class; 7] =
    [Class::Succeeded, Class::Quota, Class::Authentication, Class::BadRequest, Class::ServerError, Class::TimedOut, Class::Transport];

impl Class {
    pub fn name(self) -> &'static str {
        match self {
            Class::Succeeded => "succeeded",
            Class::Quota => "quota",
            Class::Authentication => "authentication",
            Class::BadRequest => "bad request",
            Class::ServerError => "server error",
            Class::TimedOut => "timed out",
            Class::Transport => "transport",
        }
    }

    pub fn of_status(status: u16) -> Class {
        match status {
            200..=299 => Class::Succeeded,
            401 | 403 => Class::Authentication,
            402 | 429 => Class::Quota,
            400..=499 => Class::BadRequest,
            500..=599 => Class::ServerError,
            _ => Class::Transport,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Move {
    pub from: String,
    pub why: &'static str,
    pub status: u16,
    pub answer_ms: i64,
    pub context_tokens: Option<i64>,
    pub cached_tokens: Option<i64>,
}

pub struct NewUsage {
    pub token_id: String,
    pub task_id: String,
    pub project: String,
    pub bot: String,
    pub requested_model: String,
    pub provider: String,
    pub model: String,
    pub path: String,
    pub stream: bool,
    pub status: u16,
    pub class: Class,
    pub usage: Usage,
    /// `provider` when the numbers come from the provider, `none` when it gave none.
    pub usage_source: String,
    pub note: Option<String>,
    pub first_byte_ms: Option<i64>,
    pub longest_silence_ms: Option<i64>,
    pub latency_ms: i64,
    pub moves: Vec<Move>,
}

pub const CALLS_AT_MOST: usize = 200;

pub const BOT_NAME_AT_MOST: usize = 64;

pub fn is_bot_name(name: &str) -> bool {
    !name.is_empty() && name.trim() == name && name.chars().count() <= BOT_NAME_AT_MOST
}

#[derive(Debug, Clone)]
pub struct CallRow {
    pub id: i64,
    pub created_at: i64,
    pub project: String,
    pub task_id: String,
    pub bot: String,
    pub requested_model: String,
    pub model: String,
    pub provider: String,
    pub path: String,
    pub stream: bool,
    pub status: i64,
    pub class: String,
    pub usage: Usage,
    pub usage_source: String,
    pub first_byte_ms: Option<i64>,
    pub latency_ms: i64,
    pub longest_silence_ms: Option<i64>,
    pub moves: Value,
    pub note: Option<String>,
}

impl CallRow {
    pub fn json(&self) -> Value {
        serde_json::json!({
            "id": self.id, "created_at": self.created_at, "project": self.project, "task_id": self.task_id,
            "bot": self.bot,
            "requested_model": self.requested_model, "model": self.model, "provider": self.provider,
            "path": self.path, "stream": self.stream, "status": self.status, "class": self.class,
            "prompt_tokens": self.usage.prompt, "completion_tokens": self.usage.completion,
            "cache_read_tokens": self.usage.cache_read, "cache_write_tokens": self.usage.cache_write,
            "total_tokens": self.usage.total, "usage_source": self.usage_source,
            "first_byte_ms": self.first_byte_ms, "latency_ms": self.latency_ms,
            "longest_silence_ms": self.longest_silence_ms, "moves": self.moves, "note": self.note
        })
    }
}

pub fn issue_token(db: &Db, task_id: &str, project: &str, ttl_s: i64) -> Result<(TokenRow, String)> {
    issue_token_owned(db, task_id, project, None, "", ttl_s)
}

/// Issue a token, optionally recording the control plane's data directory as its owner.
pub fn issue_token_owned(db: &Db, task_id: &str, project: &str, owner: Option<&str>, bot: &str, ttl_s: i64) -> Result<(TokenRow, String)> {
    let plain = generate_token();
    let hash = hash_token(&plain);
    let id = uuid::Uuid::new_v4().to_string();
    let created = now();
    let expires = created + ttl_s.max(1);
    db.lock().execute(
        "INSERT INTO tokens (id, token_hash, task_id, project, created_at, expires_at, owner, bot) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
        params![id, hash, task_id, project, created, expires, owner, bot],
    )?;
    Ok((TokenRow { id, task_id: task_id.to_string(), project: project.to_string(), expires_at: expires, owner: owner.map(str::to_owned), bot: bot.to_owned() }, plain))
}

/// Look a bearer token up by hash. `None` when unknown, revoked or expired.
///
/// A token's life is entirely in this table, never in the configuration file: reloading
/// the file (a provider added, changed or removed) neither revokes nor re-issues one. A
/// token issued while a provider was configured therefore stays valid until it is revoked
/// or expires, and every usage row it already produced stays; only routing changes, because
/// models of a provider no longer in the file are refused as not served.
pub fn lookup_token(db: &Db, plain: &str) -> Result<Option<TokenRow>> {
    let hash = hash_token(plain);
    let row = db
        .lock()
        .query_row(
            "SELECT id, task_id, project, expires_at, owner, bot FROM tokens WHERE token_hash = ?1 AND revoked_at IS NULL",
            params![hash],
            |r| Ok(TokenRow { id: r.get(0)?, task_id: r.get(1)?, project: r.get(2)?, expires_at: r.get(3)?, owner: r.get(4)?, bot: r.get(5)? }),
        )
        .optional()?;
    Ok(row.filter(|t| t.expires_at > now()))
}

/// Every token that is still live (not revoked), with its state: `live` or `expired`.
/// Never includes the hash or the plaintext.
pub fn list_tokens(db: &Db) -> Result<Vec<TokenRow>> {
    let rows = db
        .lock()
        .prepare("SELECT id, task_id, project, expires_at, owner, bot FROM tokens WHERE revoked_at IS NULL ORDER BY created_at, id")?
        .query_map([], |r| Ok(TokenRow { id: r.get(0)?, task_id: r.get(1)?, project: r.get(2)?, expires_at: r.get(3)?, owner: r.get(4)?, bot: r.get(5)? }))?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

pub fn revoke_token(db: &Db, id: &str) -> Result<bool> {
    let n = db.lock().execute(
        "UPDATE tokens SET revoked_at = ?1 WHERE id = ?2 AND revoked_at IS NULL",
        params![now(), id],
    )?;
    Ok(n > 0)
}

/// What a revoke request did, when the token's owner is checked first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RevokeOutcome {
    Revoked,
    /// Unknown or already revoked (the caller answers 404, as before).
    NotFound,
    /// The token belongs to another control plane's data directory.
    ForeignOwner(String),
}

/// Revoke a live token only when the client's owner header matches the token's owner.
/// A token issued before owners existed (`owner IS NULL`) is revocable by anyone; a token
/// with an owner is refused to every other client, named by the owner in the answer.
pub fn revoke_token_for_owner(db: &Db, id: &str, client_owner: Option<&str>) -> Result<RevokeOutcome> {
    let conn = db.lock();
    let token_owner: Option<Option<String>> = conn
        .query_row(
            "SELECT owner FROM tokens WHERE id = ?1 AND revoked_at IS NULL",
            params![id],
            |r| r.get(0),
        )
        .optional()?;
    let Some(token_owner) = token_owner else {
        return Ok(RevokeOutcome::NotFound);
    };
    if let Some(owner) = token_owner.as_deref() {
        if client_owner != Some(owner) {
            return Ok(RevokeOutcome::ForeignOwner(owner.to_owned()));
        }
    }
    let n = conn.execute(
        "UPDATE tokens SET revoked_at = ?1 WHERE id = ?2 AND revoked_at IS NULL",
        params![now(), id],
    )?;
    Ok(if n > 0 { RevokeOutcome::Revoked } else { RevokeOutcome::NotFound })
}

pub fn get_token(db: &Db, id: &str) -> Result<Option<TokenRow>> {
    Ok(db
        .lock()
        .query_row(
            "SELECT id, task_id, project, expires_at, owner, bot FROM tokens WHERE id = ?1",
            params![id],
            |r| Ok(TokenRow { id: r.get(0)?, task_id: r.get(1)?, project: r.get(2)?, expires_at: r.get(3)?, owner: r.get(4)?, bot: r.get(5)? }),
        )
        .optional()?)
}

pub fn insert_usage(db: &Db, u: &NewUsage) -> Result<()> {
    let moves = serde_json::to_string(&u.moves).unwrap_or_else(|_| "[]".to_owned());
    db.lock().execute(
        "INSERT INTO usage (token_id, task_id, project, bot, requested_model, provider, model, path, stream, status, class, prompt_tokens, completion_tokens, cache_read_tokens, cache_write_tokens, total_tokens, usage_source, note, first_byte_ms, longest_silence_ms, latency_ms, moves, created_at) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20, ?21, ?22, ?23)",
        params![
            u.token_id, u.task_id, u.project, u.bot, u.requested_model, u.provider, u.model, u.path,
            u.stream as i64, u.status as i64, u.class.name(),
            u.usage.prompt, u.usage.completion, u.usage.cache_read, u.usage.cache_write, u.usage.total,
            u.usage_source, u.note, u.first_byte_ms, u.longest_silence_ms, u.latency_ms, moves, now()
        ],
    )?;
    Ok(())
}

pub fn last_source(db: &Db, task_id: &str, model: &str) -> Result<Option<String>> {
    if task_id.is_empty() {
        return Ok(None);
    }
    Ok(db
        .lock()
        .query_row(
            "SELECT provider FROM usage WHERE task_id = ?1 AND model = ?2 AND class = ?3 ORDER BY id DESC LIMIT 1",
            params![task_id, model, Class::Succeeded.name()],
            |r| r.get(0),
        )
        .optional()?)
}

pub fn calls_for_token(db: &Db, token_id: &str) -> Result<Vec<CallRow>> {
    let conn = db.lock();
    let mut st = conn.prepare(
        "SELECT id, created_at, project, task_id, bot, requested_model, model, provider, path, stream, status, class, \
         prompt_tokens, completion_tokens, cache_read_tokens, cache_write_tokens, total_tokens, usage_source, \
         first_byte_ms, latency_ms, longest_silence_ms, moves, note \
         FROM usage WHERE token_id = ?1 ORDER BY id DESC LIMIT ?2",
    )?;
    let rows = st.query_map(params![token_id, CALLS_AT_MOST as i64], call_row)?.collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

fn call_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<CallRow> {
    let moves: String = r.get(21)?;
    Ok(CallRow {
        id: r.get(0)?,
        created_at: r.get(1)?,
        project: r.get(2)?,
        task_id: r.get(3)?,
        bot: r.get(4)?,
        requested_model: r.get(5)?,
        model: r.get(6)?,
        provider: r.get(7)?,
        path: r.get(8)?,
        stream: r.get::<_, i64>(9)? != 0,
        status: r.get(10)?,
        class: r.get(11)?,
        usage: Usage { prompt: r.get(12)?, completion: r.get(13)?, cache_read: r.get(14)?, cache_write: r.get(15)?, total: r.get(16)? },
        usage_source: r.get(17)?,
        first_byte_ms: r.get(18)?,
        latency_ms: r.get(19)?,
        longest_silence_ms: r.get(20)?,
        moves: serde_json::from_str(&moves).unwrap_or_else(|_| Value::Array(Vec::new())),
        note: r.get(22)?,
    })
}

pub fn usage_for_task(db: &Db, task_id: &str) -> Result<UsageCounts> {
    usage_counts_on(&db.lock(), "task_id", task_id)
}

pub fn usage_for_token(db: &Db, token_id: &str) -> Result<UsageCounts> {
    usage_counts_on(&db.lock(), "token_id", token_id)
}

pub fn usage_detail_for_token(db: &Db, token_id: &str) -> Result<TokenUsage> {
    let conn = db.lock();
    Ok(TokenUsage {
        counts: usage_counts_on(&conn, "token_id", token_id)?,
        sources: sources_of_token(&conn, token_id)?,
        classes: classes_of_token(&conn, token_id)?,
        moved_from: moves_of_token(&conn, token_id)?,
    })
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct UsageRow {
    pub created_at: i64,
    pub model: String,
    pub provider: String,
    pub prompt_tokens: Option<i64>,
    pub cache_read_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,
}

pub fn usage_rows_on(conn: &Connection, task_id: &str, since: Option<i64>) -> Result<Vec<UsageRow>> {
    let mut statement = conn.prepare(
        "SELECT created_at, model, provider, prompt_tokens, cache_read_tokens, completion_tokens \
         FROM usage WHERE task_id = ?1 AND (?2 IS NULL OR created_at >= ?2) ORDER BY created_at, id",
    )?;
    let rows = statement
        .query_map(params![task_id, since], |r| {
            Ok(UsageRow {
                created_at: r.get(0)?,
                model: r.get(1)?,
                provider: r.get(2)?,
                prompt_tokens: r.get(3)?,
                cache_read_tokens: r.get(4)?,
                completion_tokens: r.get(5)?,
            })
        })?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

fn usage_counts_on(conn: &Connection, column: &str, value: &str) -> Result<UsageCounts> {
    // column is one of two constants chosen by the callers above.
    let sql = format!(
        "SELECT COUNT(*), SUM(prompt_tokens), SUM(completion_tokens), SUM(cache_read_tokens), SUM(cache_write_tokens), SUM(total_tokens), \
         SUM(CASE WHEN usage_source = 'none' THEN 1 ELSE 0 END) FROM usage WHERE {column} = ?1"
    );
    let (requests, p, c, cr, cw, t, none): (i64, Option<i64>, Option<i64>, Option<i64>, Option<i64>, Option<i64>, Option<i64>) =
        conn.query_row(&sql, params![value], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?, r.get(6)?))
        })?;
    Ok(UsageCounts {
        requests,
        usage: Usage { prompt: p, completion: c, cache_read: cr, cache_write: cw, total: t },
        requests_without_usage: none.unwrap_or(0),
    })
}

fn sources_of_token(conn: &Connection, token_id: &str) -> Result<Vec<SourceUsage>> {
    let mut statement = conn.prepare(
        "SELECT provider, model, COUNT(*), SUM(prompt_tokens), SUM(completion_tokens), SUM(cache_read_tokens), SUM(cache_write_tokens), SUM(total_tokens) \
         FROM usage WHERE token_id = ?1 GROUP BY provider, model ORDER BY MIN(id)",
    )?;
    let rows = statement
        .query_map(params![token_id], |r| {
            Ok(SourceUsage {
                route: format!("{}/{}", r.get::<_, String>(0)?, r.get::<_, String>(1)?),
                calls: r.get(2)?,
                prompt_tokens: r.get(3)?,
                completion_tokens: r.get(4)?,
                cache_read_tokens: r.get(5)?,
                cache_write_tokens: r.get(6)?,
                total_tokens: r.get(7)?,
            })
        })?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

fn classes_of_token(conn: &Connection, token_id: &str) -> Result<crate::reports::ClassCounts> {
    let sums = CLASSES.iter().map(|class| format!("SUM(class = '{}')", class.name())).collect::<Vec<_>>().join(", ");
    let mut counts = [0i64; 7];
    conn.query_row(&format!("SELECT {sums} FROM usage WHERE token_id = ?1"), params![token_id], |r| {
        for (nth, count) in counts.iter_mut().enumerate() {
            *count = r.get::<_, Option<i64>>(nth)?.unwrap_or(0);
        }
        Ok(())
    })?;
    Ok(crate::reports::class_counts(&counts))
}

fn moves_of_token(conn: &Connection, token_id: &str) -> Result<Vec<MovedFrom>> {
    let mut statement = conn.prepare("SELECT moves FROM usage WHERE token_id = ?1 ORDER BY id")?;
    let texts = statement.query_map(params![token_id], |r| r.get::<_, String>(0))?.collect::<Result<Vec<_>, _>>()?;
    let mut moved_from: Vec<MovedFrom> = Vec::new();
    for text in texts {
        let Ok(moves) = serde_json::from_str::<Vec<Value>>(&text) else { continue };
        for moved in moves {
            let (Some(from), Some(why)) = (moved.get("from").and_then(Value::as_str), moved.get("why").and_then(Value::as_str)) else { continue };
            match moved_from.iter_mut().find(|seen| seen.from == from && seen.why == why) {
                Some(seen) => seen.moves += 1,
                None => moved_from.push(MovedFrom { from: from.to_owned(), why: why.to_owned(), moves: 1 }),
            }
        }
    }
    Ok(moved_from)
}

pub fn hash_token(plain: &str) -> String {
    use sha2::{Digest, Sha256};
    hex::encode(Sha256::digest(plain.as_bytes()))
}

/// Bearer token handed to an agent: `sbt-` plus 40 base62 characters from the OS RNG.
/// The prefix deliberately differs from `sk-` so a scan for provider keys does not match it.
pub fn generate_token() -> String {
    use rand::Rng;
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    let mut rng = rand::thread_rng();
    let body: String = (0..40).map(|_| ALPHABET[rng.gen_range(0..ALPHABET.len())] as char).collect();
    format!("sbt-{body}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_old_tokens_table_gains_owner_and_its_tokens_stay_revocable_by_anyone() {
        let dir = std::env::temp_dir().join(format!("sandbar-gateway-migrate-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("gateway.db");
        {
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch(
                "CREATE TABLE tokens (
                    id TEXT PRIMARY KEY, token_hash TEXT NOT NULL UNIQUE, task_id TEXT NOT NULL,
                    project TEXT NOT NULL, created_at INTEGER NOT NULL, expires_at INTEGER NOT NULL,
                    revoked_at INTEGER
                );",
            )
            .unwrap();
            conn.execute(
                "INSERT INTO tokens (id, token_hash, task_id, project, created_at, expires_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params!["tok-old", hash_token("old-plain"), "t", "p", now(), now() + 3600],
            )
            .unwrap();
        }
        let db = Db::open(&path).unwrap();
        let rows = list_tokens(&db).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].owner, None, "a token issued before owners has no owner");
        assert_eq!(revoke_token_for_owner(&db, "tok-old", Some("/data/anywhere")).unwrap(), RevokeOutcome::Revoked);
        let _ = std::fs::remove_dir_all(dir);
    }

    const USAGE_AS_FIRST_WRITTEN: &str = "
CREATE TABLE usage (
    id                  INTEGER PRIMARY KEY,
    token_id            TEXT NOT NULL,
    task_id             TEXT NOT NULL,
    project             TEXT NOT NULL,
    provider            TEXT NOT NULL,
    model               TEXT NOT NULL,
    path                TEXT NOT NULL,
    stream              INTEGER NOT NULL,
    status              INTEGER NOT NULL,
    prompt_tokens       INTEGER,
    completion_tokens   INTEGER,
    cache_read_tokens   INTEGER,
    total_tokens       INTEGER,
    usage_source        TEXT NOT NULL,
    note                TEXT,
    latency_ms          INTEGER NOT NULL,
    created_at          INTEGER NOT NULL
);
CREATE INDEX usage_task ON usage(task_id);
CREATE INDEX usage_token ON usage(token_id);
";

    fn a_row(token_id: &str, task_id: &str, requested_model: &str, provider: &str, model: &str, status: u16, class: Class, usage: Usage) -> NewUsage {
        NewUsage {
            token_id: token_id.to_owned(),
            task_id: task_id.to_owned(),
            project: "sandbar".to_owned(),
            bot: String::new(),
            requested_model: requested_model.to_owned(),
            provider: provider.to_owned(),
            model: model.to_owned(),
            path: "/v1/chat/completions".to_owned(),
            stream: false,
            status,
            class,
            usage_source: if usage.prompt.is_some() { "provider" } else { "none" }.to_owned(),
            usage,
            note: None,
            first_byte_ms: Some(7),
            longest_silence_ms: None,
            latency_ms: 9,
            moves: Vec::new(),
        }
    }

    #[test]
    fn a_database_from_before_the_classes_still_opens_and_its_old_rows_are_read() {
        let dir = std::env::temp_dir().join(format!("sandbar-gateway-migrate-usage-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("gateway.db");
        {
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch(USAGE_AS_FIRST_WRITTEN).unwrap();
            conn.execute(
                "INSERT INTO usage (token_id, task_id, project, provider, model, path, stream, status, prompt_tokens, completion_tokens, cache_read_tokens, total_tokens, usage_source, note, latency_ms, created_at) \
                 VALUES ('tok-old', 't-old', 'sandbar', 'zai-a', 'zai-a/glm-5.4', '/v1/chat/completions', 0, 200, 11, 7, 3, 18, 'provider', NULL, 5, 1)",
                [],
            )
            .unwrap();
        }
        let db = Db::open(&path).unwrap();
        let rows = calls_for_token(&db, "tok-old").unwrap();
        assert_eq!(rows.len(), 1, "the row written before the classes is still there");
        let old = &rows[0];
        assert_eq!(old.class, "", "no backfill: an old row keeps the default and says no class");
        assert_eq!(old.requested_model, "", "and no requested model");
        assert_eq!((old.model.as_str(), old.provider.as_str()), ("zai-a/glm-5.4", "zai-a"), "its columns as they were written are read as they are");
        assert_eq!((old.usage.prompt, old.usage.completion, old.usage.cache_read, old.usage.cache_write, old.usage.total), (Some(11), Some(7), Some(3), None, Some(18)));
        assert_eq!((old.first_byte_ms, old.longest_silence_ms, old.latency_ms), (None, None, 5));
        assert_eq!(old.moves, Value::Array(Vec::new()), "no moves");
        assert_eq!(usage_for_token(&db, "tok-old").unwrap().usage.cache_write, None, "the sums of old rows carry no cache write");

        let moved = Move { from: "zai-a/glm-5.4".to_owned(), why: Class::Quota.name(), status: 429, answer_ms: 118, context_tokens: Some(1234), cached_tokens: Some(1000) };
        let mut row = a_row("tok-new", "t-new", "glm-5.4", "zai-b", "glm-5.4", 200, Class::Succeeded, Usage { prompt: Some(1234), completion: Some(50), cache_read: Some(1000), cache_write: Some(30), total: Some(1284) });
        row.stream = true;
        row.first_byte_ms = Some(140);
        row.longest_silence_ms = Some(210);
        row.moves = vec![moved.clone()];
        insert_usage(&db, &row).unwrap();

        let rows = calls_for_token(&db, "tok-new").unwrap();
        assert_eq!(rows.len(), 1, "a new row carries the new columns");
        assert_eq!(rows[0].class, "succeeded");
        assert_eq!((rows[0].requested_model.as_str(), rows[0].model.as_str(), rows[0].provider.as_str()), ("glm-5.4", "glm-5.4", "zai-b"));
        assert_eq!(rows[0].usage.cache_write, Some(30));
        assert_eq!((rows[0].first_byte_ms, rows[0].longest_silence_ms, rows[0].latency_ms), (Some(140), Some(210), 9));
        assert_eq!(rows[0].moves, serde_json::to_value(&[moved]).unwrap());
        assert_eq!(rows[0].stream, true);

        let db = Db::open(&path).unwrap();
        assert_eq!(calls_for_token(&db, "tok-new").unwrap().len(), 1, "opened again on the same file: the columns are added once, and nothing is doubled");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_database_from_before_the_bot_column_still_opens() {
        let dir = std::env::temp_dir().join(format!("sandbar-gateway-migrate-bot-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("gateway.db");
        {
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch(SCHEMA).unwrap();
            fn before_the_bot(columns: &[(&'static str, &'static str)]) -> Vec<(&'static str, &'static str)> {
                columns.iter().copied().filter(|(name, _)| *name != "bot").collect()
            }
            add_missing_columns(&conn, "tokens", &before_the_bot(TOKEN_COLUMNS_ADDED_IN_PLACE)).unwrap();
            add_missing_columns(&conn, "usage", &before_the_bot(USAGE_COLUMNS_ADDED_IN_PLACE)).unwrap();
            conn.execute(
                "INSERT INTO tokens (id, token_hash, task_id, project, created_at, expires_at, owner) VALUES ('tok-old', ?1, 't-old', 'sandbar', ?2, ?3, '/data/old')",
                params![hash_token("old-plain"), now(), now() + 3600],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO usage (token_id, task_id, project, requested_model, provider, model, path, stream, status, class, prompt_tokens, completion_tokens, cache_read_tokens, cache_write_tokens, total_tokens, usage_source, note, first_byte_ms, longest_silence_ms, latency_ms, moves, created_at) \
                 VALUES ('tok-old', 't-old', 'sandbar', 'glm-5.4', 'zai-a', 'glm-5.4', '/v1/chat/completions', 1, 200, 'succeeded', 11, 7, 3, 1, 18, 'provider', NULL, 140, 210, 5, '[]', 1734140000)",
                [],
            )
            .unwrap();
        }
        let db = Db::open(&path).unwrap();
        let old = lookup_token(&db, "old-plain").unwrap().expect("the token issued before the bot column still authenticates");
        assert_eq!((old.bot.as_str(), old.owner.as_deref()), ("", Some("/data/old")), "nothing is backfilled: the old token has no bot and keeps its owner");
        assert_eq!(list_tokens(&db).unwrap()[0].bot, "", "the listing shows it with no bot");
        let rows = calls_for_token(&db, "tok-old").unwrap();
        assert_eq!((rows.len(), rows[0].bot.as_str()), (1, ""), "and so does the row it wrote before");
        assert_eq!(rows[0].json()["bot"], "");

        let (bot_session, plain) = issue_token_owned(&db, "session:def", "sandbar", None, "nightwatch", 3600).unwrap();
        let mut row = a_row(&bot_session.id, &bot_session.task_id, "glm-5.4", "zai-b", "glm-5.4", 200, Class::Succeeded, Usage::default());
        row.bot = bot_session.bot.clone();
        insert_usage(&db, &row).unwrap();

        let db = Db::open(&path).unwrap();
        assert_eq!(lookup_token(&db, &plain).unwrap().unwrap().bot, "nightwatch", "a token issued with a bot keeps it");
        assert_eq!(calls_for_token(&db, &bot_session.id).unwrap()[0].bot, "nightwatch", "and its row keeps it");
        assert_eq!(calls_for_token(&db, "tok-old").unwrap()[0].bot, "", "opened again: the column is added once and the old row is still empty");
        let columns: Vec<(String, String, i64, Option<String>)> = db
            .lock()
            .prepare("SELECT name, type, \"notnull\", dflt_value FROM pragma_table_info('tokens') UNION ALL SELECT name, type, \"notnull\", dflt_value FROM pragma_table_info('usage')")
            .unwrap()
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        let bot_columns: Vec<_> = columns.iter().filter(|(name, ..)| name == "bot").collect();
        assert_eq!(bot_columns.len(), 2, "tokens.bot and usage.bot: {columns:?}");
        assert!(bot_columns.iter().all(|(_, kind, not_null, default)| kind == "TEXT" && *not_null == 1 && default.as_deref() == Some("''")), "text that is never null and empty by default: {bot_columns:?}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_status_is_classed_by_its_family_and_the_classes_are_seven() {
        assert_eq!(Class::of_status(200), Class::Succeeded);
        assert_eq!(Class::of_status(201), Class::Succeeded);
        assert_eq!(Class::of_status(402), Class::Quota);
        assert_eq!(Class::of_status(429), Class::Quota);
        assert_eq!(Class::of_status(401), Class::Authentication);
        assert_eq!(Class::of_status(403), Class::Authentication);
        assert_eq!(Class::of_status(400), Class::BadRequest);
        assert_eq!(Class::of_status(404), Class::BadRequest);
        assert_eq!(Class::of_status(422), Class::BadRequest);
        assert_eq!(Class::of_status(500), Class::ServerError);
        assert_eq!(Class::of_status(503), Class::ServerError);
        let names: Vec<&str> = CLASSES.iter().map(|class| class.name()).collect();
        assert_eq!(names, ["succeeded", "quota", "authentication", "bad request", "server error", "timed out", "transport"], "the classes a row can name, spelled as the spec spells them");
    }

    #[test]
    fn a_tasks_last_source_is_the_provider_of_its_newest_succeeded_row_for_that_model() {
        let dir = std::env::temp_dir().join(format!("sandbar-gateway-last-source-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let db = Db::open_in_dir(&dir).unwrap();
        assert_eq!(last_source(&db, "t", "glm-5.4").unwrap(), None, "no row: no source remembered");
        let served = Usage { prompt: Some(10), completion: Some(1), total: Some(11), ..Default::default() };
        insert_usage(&db, &a_row("tok", "t", "glm-5.4", "zai-a", "glm-5.4", 200, Class::Succeeded, served.clone())).unwrap();
        insert_usage(&db, &a_row("tok", "t", "zai-b/glm-5.4", "zai-b", "glm-5.4", 200, Class::Succeeded, served.clone())).unwrap();
        insert_usage(&db, &a_row("tok", "t", "glm-5.4", "zai-a", "glm-5.4", 429, Class::Quota, Usage::default())).unwrap();
        insert_usage(&db, &a_row("tok", "t", "glm-5.4", "zai-a", "glm-5.4", 200, Class::TimedOut, served.clone())).unwrap();
        assert_eq!(last_source(&db, "t", "glm-5.4").unwrap(), Some("zai-b".to_owned()), "the newest succeeded row, not the newest row: a call that moved and then was answered there is what the task keeps");
        assert_eq!(last_source(&db, "t", "glm-5.3-flash").unwrap(), None, "per model");
        assert_eq!(last_source(&db, "another", "glm-5.4").unwrap(), None, "per task");
        assert_eq!(last_source(&db, "", "glm-5.4").unwrap(), None, "a probe belongs to no task and is nobody's memory");
        let conn = db.lock();
        let mut plan = conn.prepare("EXPLAIN QUERY PLAN SELECT provider FROM usage WHERE task_id = 't' AND model = 'glm-5.4' AND class = 'succeeded' ORDER BY id DESC LIMIT 1").unwrap();
        let steps: Vec<(i64, i64, i64, String)> = plan.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))).unwrap().collect::<Result<Vec<_>, _>>().unwrap();
        assert!(steps.iter().any(|step| step.3.contains("usage_task_source") && !step.3.contains("TEMP")), "one indexed statement, no sort: {steps:?}");
        let _ = std::fs::remove_dir_all(dir);
    }
}
