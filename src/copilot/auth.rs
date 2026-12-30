use super::copilot_static_headers;
use crate::config::{Provider, DEFAULT_COPILOT_CLIENT_ID};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::Mutex as TokioMutex;

pub const REFRESH_SKEW_SECS: i64 = 300; // pi-ai refreshes 5 minutes before expires_at (5*60*1000 ms)

fn default_version() -> u32 {
    1
}
fn default_domain() -> String {
    "github.com".to_owned()
}
fn default_client_id() -> String {
    DEFAULT_COPILOT_CLIENT_ID.to_owned()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Credentials {
    #[serde(default = "default_version")]
    pub version: u32, // on-disk format version: 1
    #[serde(default = "default_domain")]
    pub domain: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enterprise_domain: Option<String>,
    #[serde(default = "default_client_id")]
    pub client_id: String,
    pub refresh: String, // GitHub OAuth token (ghu_...): kept across every Copilot access-token refresh
    #[serde(default)]
    pub access: String, // Copilot API bearer token
    #[serde(default)]
    pub expires_at_unix: i64, // absolute expiry in integer unix seconds; safe refresh deadline is expires_at_unix - 300
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_at: Option<i64>,
}

impl Credentials {
    pub fn is_expired_at(&self, now_unix: i64) -> bool {
        self.access.trim().is_empty() || now_unix >= self.expires_at_unix - REFRESH_SKEW_SECS
    }
}

pub fn load_credentials(path: &Path) -> Result<Credentials, String> {
    let text = std::fs::read_to_string(path).map_err(|e| {
        format!(
            "cannot read Copilot credentials {}: {e} (run `sandbar-gateway copilot login` first)",
            path.display()
        )
    })?;
    serde_json::from_str(&text).map_err(|e| {
        format!(
            "invalid Copilot credentials JSON in {}: {e}",
            path.display()
        )
    })
}

pub fn save_credentials(path: &Path, cred: &Credentials) -> Result<(), String> {
    if cred.refresh.is_empty() {
        return Err("refusing to write Copilot credentials with an empty refresh token".to_owned());
    }
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    create_private_dir(parent)?;
    let bytes = serde_json::to_vec_pretty(cred)
        .map_err(|e| format!("cannot serialize Copilot credentials: {e}"))?;
    let tmp = parent.join(format!(".copilot-oauth-{}.tmp", uuid::Uuid::new_v4()));
    let write_result = (|| -> Result<(), String> {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts
            .open(&tmp)
            .map_err(|e| format!("cannot create temp credentials file {}: {e}", tmp.display()))?;
        f.write_all(&bytes)
            .map_err(|e| format!("cannot write temp credentials file: {e}"))?;
        f.sync_all()
            .map_err(|e| format!("cannot sync temp credentials file: {e}"))?;
        drop(f);
        std::fs::rename(&tmp, path)
            .map_err(|e| format!("cannot atomically replace {}: {e}", path.display()))?;
        Ok(())
    })();
    if write_result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    write_result?;
    set_private_file(path)?;
    Ok(())
}

fn create_private_dir(dir: &Path) -> Result<(), String> {
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder
        .create(dir)
        .map_err(|e| format!("cannot create directory {}: {e}", dir.display()))
}

fn set_private_file(path: &Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
            .map_err(|e| format!("cannot chmod 0600 {}: {e}", path.display()))?;
    }
    Ok(())
}

pub fn redact_secrets(text: &str, secrets: &[&str]) -> String {
    let mut out = text.to_owned();
    for s in secrets {
        if !s.is_empty() {
            out = out.replace(s, "[redacted]");
        }
    }
    out
}

pub fn encode_component(s: &str) -> String {
    let mut out = String::new();
    for b in s.as_bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(*b as char)
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

pub fn form_encode(pairs: &[(&str, &str)]) -> String {
    pairs
        .iter()
        .map(|(k, v)| format!("{}={}", encode_component(k), encode_component(v)))
        .collect::<Vec<_>>()
        .join("&")
}

#[derive(Debug, Clone)]
pub struct DeviceCode {
    pub device_code: String,
    pub user_code: String,
    pub verification_uri: String,
    pub verification_uri_complete: Option<String>,
    pub expires_in: u64,
    pub interval: f64,
}

pub fn trusted_http_url(value: &str) -> Option<String> {
    let u = reqwest::Url::parse(value.trim()).ok()?;
    if u.scheme() == "https" {
        return Some(u.to_string());
    }
    if u.scheme() == "http" {
        let host = u.host_str().unwrap_or("");
        if matches!(host, "127.0.0.1" | "localhost" | "::1") {
            return Some(u.to_string());
        }
    }
    None
}

pub async fn request_device_code(
    http: &reqwest::Client,
    login_base: &str,
    client_id: &str,
    scope: &str,
) -> Result<DeviceCode, String> {
    let url = format!("{}/login/device/code", login_base.trim_end_matches('/'));
    let body = form_encode(&[("client_id", client_id), ("scope", scope)]);
    let resp = http
        .post(&url)
        .header(reqwest::header::ACCEPT, "application/json")
        .header(
            reqwest::header::CONTENT_TYPE,
            "application/x-www-form-urlencoded",
        )
        .body(body)
        .timeout(Duration::from_secs(30))
        .send()
        .await
        .map_err(|e| format!("device code request failed: {}", e.without_url()))?;
    let status = resp.status().as_u16();
    let text = resp
        .text()
        .await
        .map_err(|e| format!("device code response read failed: {}", e.without_url()))?;
    if !(200..300).contains(&status) {
        return Err(format!(
            "device code endpoint returned HTTP {status}: {}",
            text.chars().take(300).collect::<String>()
        ));
    }
    let v: serde_json::Value =
        serde_json::from_str(&text).map_err(|_| "device code response was not JSON".to_owned())?;
    let verification_raw = v
        .get("verification_uri")
        .and_then(|x| x.as_str())
        .ok_or("device code response missing verification_uri")?;
    let verification_uri = trusted_http_url(verification_raw).ok_or_else(|| {
        format!("untrusted verification_uri from device endpoint: {verification_raw}")
    })?;
    let verification_uri_complete = v
        .get("verification_uri_complete")
        .and_then(|x| x.as_str())
        .and_then(trusted_http_url);
    Ok(DeviceCode {
        device_code: v
            .get("device_code")
            .and_then(|x| x.as_str())
            .ok_or("device code response missing device_code")?
            .to_owned(),
        user_code: v
            .get("user_code")
            .and_then(|x| x.as_str())
            .ok_or("device code response missing user_code")?
            .to_owned(),
        verification_uri,
        verification_uri_complete,
        expires_in: v
            .get("expires_in")
            .and_then(|x| x.as_u64())
            .unwrap_or(900)
            .max(1),
        interval: v
            .get("interval")
            .and_then(|x| x.as_f64())
            .filter(|i| *i >= 0.0)
            .unwrap_or(5.0),
    })
}

pub async fn poll_device_token(
    http: &reqwest::Client,
    login_base: &str,
    client_id: &str,
    device: &DeviceCode,
) -> Result<String, String> {
    let url = format!(
        "{}/login/oauth/access_token",
        login_base.trim_end_matches('/')
    );
    let deadline = Instant::now() + Duration::from_secs(device.expires_in);
    let mut interval = device.interval.max(0.05);
    loop {
        if Instant::now() >= deadline {
            return Err("GitHub device code expired before authorization completed".to_owned());
        }
        tokio::time::sleep(Duration::from_secs_f64(interval)).await;
        let body = form_encode(&[
            ("client_id", client_id),
            ("device_code", &device.device_code),
            ("grant_type", "urn:ietf:params:oauth:grant-type:device_code"),
        ]);
        let resp = http
            .post(&url)
            .header(reqwest::header::ACCEPT, "application/json")
            .header(
                reqwest::header::CONTENT_TYPE,
                "application/x-www-form-urlencoded",
            )
            .body(body)
            .timeout(Duration::from_secs(30))
            .send()
            .await
            .map_err(|e| format!("device token poll failed: {}", e.without_url()))?;
        let status = resp.status().as_u16();
        let text = resp
            .text()
            .await
            .map_err(|e| format!("device token poll body read failed: {}", e.without_url()))?;
        let v: serde_json::Value = serde_json::from_str(&text).unwrap_or(serde_json::Value::Null);
        if let Some(tok) = v
            .get("access_token")
            .and_then(|x| x.as_str())
            .filter(|s| !s.is_empty())
        {
            return Ok(tok.to_owned());
        }
        match v.get("error").and_then(|x| x.as_str()) {
            Some("authorization_pending") => continue,
            Some("slow_down") => {
                interval = v
                    .get("interval")
                    .and_then(|x| x.as_f64())
                    .filter(|i| *i > 0.0)
                    .unwrap_or(interval + 5.0)
                    .max(0.05);
                continue;
            }
            Some("expired_token") => {
                return Err("GitHub device code expired; run `copilot login` again".to_owned());
            }
            Some("access_denied") => {
                return Err("GitHub device authorization was denied by the user".to_owned());
            }
            _ => {
                let safe = redact_secrets(
                    &text.chars().take(300).collect::<String>(),
                    &[&device.device_code],
                );
                return Err(format!(
                    "device token poll failed with HTTP {status}: {safe}"
                ));
            }
        }
    }
}

pub async fn exchange_copilot_token(
    http: &reqwest::Client,
    provider: &Provider,
    github_token: &str,
) -> Result<(String, i64), String> {
    let url = format!("{}/copilot_internal/v2/token", provider.github_api_base());
    let resp = http
        .get(&url)
        .header(
            reqwest::header::AUTHORIZATION,
            format!("Bearer {github_token}"),
        )
        .header(reqwest::header::ACCEPT, "application/json")
        .headers(copilot_static_headers(provider))
        .timeout(Duration::from_secs(30))
        .send()
        .await
        .map_err(|e| {
            format!(
                "Copilot token exchange connection failed: {}",
                e.without_url()
            )
        })?;
    let status = resp.status().as_u16();
    let text = resp.text().await.map_err(|e| {
        format!(
            "Copilot token exchange body read failed: {}",
            e.without_url()
        )
    })?;
    if !(200..300).contains(&status) {
        let safe = redact_secrets(&text.chars().take(300).collect::<String>(), &[github_token]);
        return Err(format!(
            "Copilot token exchange returned HTTP {status}: {safe}"
        ));
    }
    let v: serde_json::Value = serde_json::from_str(&text)
        .map_err(|_| "Copilot token exchange response was not JSON".to_owned())?;
    let token = v
        .get("token")
        .and_then(|x| x.as_str())
        .filter(|s| !s.is_empty())
        .ok_or("Copilot token exchange response missing token")?;
    let expires_at = v
        .get("expires_at")
        .and_then(|x| x.as_i64().or_else(|| x.as_f64().map(|f| f as i64)))
        .ok_or("Copilot token exchange response missing expires_at")?;
    Ok((token.to_owned(), expires_at))
}

struct LockFileGuard(PathBuf);
impl Drop for LockFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

async fn acquire_interprocess_lock(target: &Path) -> Result<LockFileGuard, String> {
    let lock_path = PathBuf::from(format!("{}.lock", target.display()));
    let start = Instant::now();
    loop {
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
        {
            Ok(_) => return Ok(LockFileGuard(lock_path)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                let stale = std::fs::metadata(&lock_path)
                    .and_then(|m| m.modified())
                    .ok()
                    .and_then(|t| t.elapsed().ok())
                    .map(|d| d.as_secs() > 120)
                    .unwrap_or(false);
                if stale {
                    let _ = std::fs::remove_file(&lock_path);
                    continue;
                }
                if start.elapsed() > Duration::from_secs(60) {
                    return Err(format!(
                        "timed out waiting for credentials refresh lock {}",
                        lock_path.display()
                    ));
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            Err(e) => {
                return Err(format!(
                    "cannot create credentials lock file {}: {e}",
                    lock_path.display()
                ));
            }
        }
    }
}

#[derive(Default)]
pub struct TokenManager {
    locks: Mutex<HashMap<PathBuf, Arc<TokioMutex<()>>>>,
}

impl TokenManager {
    fn mutex_for(&self, path: &Path) -> Arc<TokioMutex<()>> {
        let key = canonical_key(path);
        let mut map = self.locks.lock().unwrap_or_else(|e| e.into_inner());
        map.entry(key)
            .or_insert_with(|| Arc::new(TokioMutex::new(())))
            .clone()
    }

    pub async fn access_token(
        &self,
        http: &reqwest::Client,
        provider: &Provider,
        path: &Path,
        force_refresh: bool,
        rejected_access: Option<&str>,
    ) -> Result<String, String> {
        if !force_refresh {
            if let Ok(c) = load_credentials(path) {
                if !c.is_expired_at(crate::db::now()) {
                    return Ok(c.access);
                }
            }
        }
        let mutex = self.mutex_for(path);
        let _guard = mutex.lock().await;
        self.access_token_locked(http, provider, path, force_refresh, rejected_access)
            .await
    }

    async fn access_token_locked(
        &self,
        http: &reqwest::Client,
        provider: &Provider,
        path: &Path,
        force_refresh: bool,
        rejected_access: Option<&str>,
    ) -> Result<String, String> {
        let lock_guard = acquire_interprocess_lock(path).await?;
        let mut cred = load_credentials(path)?; // re-read under both locks: another request or CLI may have refreshed already
        let now = crate::db::now();
        if !force_refresh && !cred.is_expired_at(now) {
            return Ok(cred.access);
        }
        if let Some(rejected) = rejected_access {
            if cred.access != rejected && !cred.is_expired_at(now) {
                return Ok(cred.access);
            }
        }
        if cred.refresh.trim().is_empty() {
            return Err(format!(
                "Copilot credentials {} have no refresh token; run `copilot login` again",
                path.display()
            ));
        }
        let refresh_token = cred.refresh.clone();
        let (new_access, expires_at) =
            exchange_copilot_token(http, provider, &refresh_token).await?;
        cred.access = new_access.clone();
        cred.expires_at_unix = expires_at;
        cred.updated_at = Some(now);
        cred.version = 1;
        if cred.client_id.is_empty() {
            cred.client_id = provider.oauth_client_id().to_owned();
        }
        save_credentials(path, &cred)?; // persists atomically without overwriting or clearing cred.refresh
        drop(lock_guard);
        Ok(new_access)
    }
}

fn canonical_key(path: &Path) -> PathBuf {
    if let Ok(c) = std::fs::canonicalize(path) {
        return c;
    }
    if let (Some(parent), Some(name)) = (path.parent(), path.file_name()) {
        if let Ok(cp) = std::fs::canonicalize(parent) {
            return cp.join(name);
        }
    }
    path.to_path_buf()
}
