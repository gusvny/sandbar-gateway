//! Gateway configuration: listener addresses, model providers and their real keys, and the
//! optional search provider the agents' `web_search` reaches through this process.
//!
//! The file lives under the state directory (mode 600). A provider key is either read
//! from an environment variable (`api_key_env`) or given inline (`api_key`); the
//! inline form is accepted so that the whole configuration can be one private file.
//!
//! The file is not read once: [`SharedConfig`] stats it before each request and re-reads
//! it when it changed, so a provider added, changed or removed takes effect without a
//! restart (and `POST /admin/reload` forces the read).

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

pub const DEFAULT_IDLE_TIMEOUT_S: u64 = 90;
pub const DEFAULT_COPILOT_CLIENT_ID: &str = "Iv1.b507a08c87ecfe98"; // OAuth client id and scope shared with pi-ai's GitHub Copilot provider
pub const DEFAULT_COPILOT_SCOPE: &str = "read:user";
pub const DEFAULT_COPILOT_API_ORIGIN: &str = "https://api.individual.githubcopilot.com";

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    /// Loopback listener for the OpenAI-compatible proxy (what agents call).
    pub listen_proxy: String,
    /// Loopback listener for the admin API (token issue / revoke / usage).
    pub listen_admin: String,
    #[serde(default, alias = "stream_idle_timeout_s", alias = "upstream_idle_timeout_s")]
    pub idle_timeout_s: Option<u64>,
    #[serde(default, rename = "provider")]
    pub providers: Vec<Provider>,
    /// The web search provider `web_search` reaches through this gateway. Optional: an
    /// absent section is Tavily with no key, which answers "search is not configured".
    #[serde(default)]
    pub search: SearchConfig,
    /// Default token lifetime in seconds when the issuer does not say.
    #[serde(default = "default_ttl")]
    pub default_ttl_s: i64,
}

fn default_ttl() -> i64 {
    3600
}

/// The thinking levels a caller may map, mirroring rpi/Pi's `ThinkingLevel`.
pub const THINKING_LEVELS: &[&str] = &["off", "minimal", "low", "medium", "high", "xhigh", "max"];

#[derive(Debug, Clone, Deserialize)]
pub struct Provider {
    pub name: String,
    #[doc = "Provider protocol family: \"openai\" (default) or \"copilot\" (GitHub Copilot OAuth)."]
    #[serde(default)]
    pub kind: String,
    #[doc = "Base URL that already includes the version prefix, e.g. `https://api.deepseek.com/v1`; for kind \"copilot\" optional and \"auto\" (token proxy-ep) by default."]
    #[serde(default)]
    pub base_url: String,
    pub api_key: Option<String>,
    pub api_key_env: Option<String>,
    #[serde(default)]
    pub credentials_file: Option<PathBuf>, // kind = "copilot": OAuth token store (default <config dir>/copilot-oauth.json)
    #[serde(default)]
    pub domain: Option<String>, // GitHub domain (default "github.com"), enterprise domains supported
    #[serde(default)]
    pub oauth_client_id: Option<String>,
    #[serde(default)]
    pub oauth_scope: Option<String>,
    #[doc = "Upstream wire protocol per upstream model id (after `rename`): completions, messages or responses."]
    #[serde(default)]
    pub model_apis: BTreeMap<String, String>,
    #[serde(default)]
    pub user_agent: Option<String>,
    #[serde(default)]
    pub editor_version: Option<String>,
    #[serde(default)]
    pub editor_plugin_version: Option<String>,
    #[serde(default)]
    pub copilot_integration_id: Option<String>,
    #[serde(default)]
    pub oauth_login_base: Option<String>, // advanced/test override for OAuth device endpoints
    #[serde(default)]
    pub github_api_base: Option<String>, // advanced/test override for /copilot_internal/v2/token
    #[serde(default)]
    pub copilot_api_base: Option<String>, // advanced/test override of the Copilot API origin (wins over proxy-ep)
    #[serde(default)]
    pub responses_omit_sampling: bool, // strip temperature/top_p on Responses for models that reject them
    /// Model names this provider serves (as callers write them).
    #[serde(default)]
    pub models: Vec<String>,
    /// Caller model name -> name the provider expects. Unlisted models pass unchanged.
    #[serde(default)]
    pub rename: BTreeMap<String, String>,
    /// The models served by this provider that accept images. Optional: an absent list
    /// means none do. GET /v1/models reports the flag on each entry it lists.
    #[serde(default)]
    pub vision_models: Vec<String>,
    /// The provider's output-token limit for one request (`max_tokens`). Optional: when it is
    /// declared, GET /v1/models reports it on each of the provider's entries as
    /// `max_output_tokens`, and the proxy replaces a larger `max_tokens` in a request with
    /// it, so any client is safe. Absent means no clamp: the request's value goes upstream
    /// as written.
    #[serde(default)]
    pub max_output_tokens: Option<u64>,
    /// How streaming usage is obtained: `include_usage` (inject stream_options, as
    /// OpenAI-compatible chat completions accept) or `none` (the provider rejects the
    /// option; streaming requests are then recorded without usage).
    #[serde(default)]
    pub stream_usage: StreamUsage,
    /// How a thinking level travels to this provider: `openai` sends `reasoning_effort`,
    /// `deepseek` sends `thinking: {type}` plus `reasoning_effort`, and `zai` sends
    /// `thinking: {type, clear_thinking: false}` plus `reasoning_effort`. GET /v1/models
    /// reports it on every model of the provider so a caller can shape the request.
    #[serde(default)]
    pub thinking_format: ThinkingFormat,
    /// The provider's thinking levels, as the wire spelling it accepts for each: the map
    /// dsh uses for Z.ai (`low`, `medium`, `high` -> `high`, `max` -> `max`). Optional:
    /// absent means the caller keeps its own default mapping. GET /v1/models reports it on
    /// every model of the provider (null when absent).
    #[serde(default)]
    pub reasoning_efforts: BTreeMap<String, String>,
    #[serde(default, alias = "stream_idle_timeout_s", alias = "upstream_idle_timeout_s")]
    pub idle_timeout_s: Option<u64>,
}

/// The web search provider the gateway holds a key for. Tavily is the default so a
/// configuration without a `[search]` section is still wired to a provider (with no key,
/// which makes `web_search` answer that search is not configured).
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SearchProvider {
    #[default]
    Tavily,
    Brave,
}

impl SearchProvider {
    pub fn name(self) -> &'static str {
        match self {
            SearchProvider::Tavily => "tavily",
            SearchProvider::Brave => "brave",
        }
    }
}

/// `[search]`: the provider and its key, read the same way a model provider's key is (inline
/// or from an environment variable). The key never leaves this process: an agent calls the
/// gateway's `/v1/search`, not the provider.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct SearchConfig {
    #[serde(default)]
    pub provider: SearchProvider,
    pub api_key: Option<String>,
    pub api_key_env: Option<String>,
}

impl SearchConfig {
    /// The key this section names, or `None` when neither form is set (and environment
    /// variable that is absent or blank counts as unset). It is not an error: a gateway
    /// without a search key still serves models, and the tool says search is not configured.
    pub fn resolve_key(&self) -> Option<String> {
        if let Some(k) = &self.api_key {
            if !k.trim().is_empty() {
                return Some(k.trim().to_string());
            }
        }
        if let Some(v) = &self.api_key_env {
            if let Ok(k) = std::env::var(v) {
                if !k.trim().is_empty() {
                    return Some(k.trim().to_string());
                }
            }
        }
        None
    }

    pub fn settings(&self) -> SearchSettings {
        SearchSettings { provider: self.provider, key: self.resolve_key() }
    }
}

/// The search configuration as one request uses it: the provider and its resolved key. A
/// `None` key is the "search is not configured" answer, not a start-up failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchSettings {
    pub provider: SearchProvider,
    pub key: Option<String>,
}

impl Default for SearchSettings {
    fn default() -> Self {
        SearchSettings { provider: SearchProvider::Tavily, key: None }
    }
}

#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingFormat {
    #[default]
    Openai,
    Deepseek,
    Zai,
}

#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum StreamUsage {
    #[default]
    IncludeUsage,
    None,
}

impl Provider {
    pub fn kind(&self) -> &str {
        if self.kind.is_empty() { "openai" } else { self.kind.as_str() }
    }

    pub fn is_copilot(&self) -> bool {
        self.kind() == "copilot"
    }

    pub fn domain_name(&self) -> String {
        let raw = self.domain.as_deref().unwrap_or("github.com").trim();
        let no_scheme = raw.strip_prefix("https://").or_else(|| raw.strip_prefix("http://")).unwrap_or(raw);
        let host = no_scheme.split(['/', ':']).next().unwrap_or(no_scheme).trim();
        if host.is_empty() { "github.com".to_owned() } else { host.to_owned() }
    }

    pub fn oauth_client_id(&self) -> &str {
        self.oauth_client_id.as_deref().unwrap_or(DEFAULT_COPILOT_CLIENT_ID)
    }

    pub fn oauth_scope(&self) -> &str {
        self.oauth_scope.as_deref().unwrap_or(DEFAULT_COPILOT_SCOPE)
    }

    pub fn oauth_login_base(&self) -> String {
        match self.oauth_login_base.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(base) => base.trim_end_matches('/').to_owned(),
            None => format!("https://{}", self.domain_name()),
        }
    }

    pub fn github_api_base(&self) -> String {
        match self.github_api_base.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(base) => base.trim_end_matches('/').to_owned(),
            None => {
                let domain = self.domain_name();
                if domain == "github.com" { "https://api.github.com".to_owned() } else { format!("https://api.{domain}") }
            }
        }
    }

    pub fn credentials_path(&self, config_path: Option<&Path>, state_dir: &Path) -> PathBuf {
        if let Some(p) = &self.credentials_file {
            if p.is_absolute() {
                return p.clone();
            }
            if let Some(dir) = config_path.and_then(Path::parent) {
                return dir.join(p);
            }
            return p.clone();
        }
        match config_path.and_then(Path::parent) {
            Some(dir) => dir.join("copilot-oauth.json"),
            None => state_dir.join("copilot-oauth.json"),
        }
    }

    pub fn model_api<'a>(&'a self, upstream_model: &str) -> &'a str {
        self.model_apis.get(upstream_model).map(String::as_str).unwrap_or("completions")
    }

    /// Resolve the real key at start-up; it never leaves the gateway process.
    pub fn resolve_key(&self) -> Result<String> {
        if let Some(k) = &self.api_key {
            if !k.trim().is_empty() {
                return Ok(k.trim().to_string());
            }
        }
        if let Some(v) = &self.api_key_env {
            if let Ok(k) = std::env::var(v) {
                if !k.trim().is_empty() {
                    return Ok(k.trim().to_string());
                }
            }
        }
        bail!("provider \"{}\": no key (set api_key or api_key_env in the gateway config)", self.name)
    }

    pub fn model(&self, requested: &str) -> Option<(String, String)> {
        let upstream = self.rename.get(requested).cloned().unwrap_or_else(|| requested.to_string());
        if self.models.is_empty() || self.models.iter().any(|m| m == requested) {
            Some((requested.to_string(), upstream))
        } else {
            None
        }
    }

    /// Whether the named caller model accepts images. Configuration, not code: only the
    /// models in this provider's optional `vision_models` list do.
    pub fn sees_images(&self, model: &str) -> bool {
        self.vision_models.iter().any(|m| m == model)
    }

    pub fn idle_timeout_s(&self, default: u64) -> u64 {
        self.idle_timeout_s.unwrap_or(default)
    }
}

impl Config {
    pub fn load(path: &Path) -> Result<Config> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("cannot read gateway config {}", path.display()))?;
        let cfg: Config = toml::from_str(&text).with_context(|| format!("cannot parse {}", path.display()))?;
        if cfg.providers.is_empty() {
            bail!("gateway config {} lists no [[provider]]", path.display());
        }
        for (key, addr) in [("listen_proxy", &cfg.listen_proxy), ("listen_admin", &cfg.listen_admin)] {
            let parsed: std::net::SocketAddr = addr.parse().with_context(|| format!("{} {addr} is not an address (127.0.0.1:port)", key))?;
            if !parsed.ip().is_loopback() {
                bail!("{key} must bind loopback (127.0.0.1), got {addr}");
            }
        }
        if cfg.idle_timeout_s == Some(0) {
            bail!("idle_timeout_s must be at least 1 s");
        }
        let names: Vec<&str> = cfg.providers.iter().map(|p| p.name.as_str()).collect();
        for (i, name) in names.iter().enumerate() {
            if names[..i].contains(name) {
                bail!("two [[provider]] entries are named \"{name}\": every provider needs a name of its own, so a request can say which one it means");
            }
        }
        for p in &cfg.providers {
            let declared = p.models.iter().chain(p.rename.keys()).chain(p.vision_models.iter());
            for name in declared {
                let Some((prefix, model)) = name.split_once('/') else { continue };
                let Some(target) = cfg.providers.iter().find(|q| q.name == prefix) else {
                    bail!(
                        "provider \"{}\" declares the model name \"{name}\", which names provider \"{prefix}\": no provider has that name (the providers are {})",
                        p.name,
                        names.join(", ")
                    );
                };
                if !target.models.is_empty() && !target.models.iter().any(|m| m == model) {
                    bail!(
                        "provider \"{}\" declares the model name \"{name}\": provider \"{prefix}\" does not list \"{model}\" (it lists {})",
                        p.name,
                        target.models.join(", ")
                    );
                }
            }
        }
        for p in &cfg.providers {
            if !matches!(p.kind(), "openai" | "copilot") {
                bail!("provider \"{}\": unknown kind {:?} (expected \"openai\" or \"copilot\")", p.name, p.kind);
            }
            if p.is_copilot() {
                if p.api_key.is_some() || p.api_key_env.is_some() {
                    bail!("provider \"{}\": kind = \"copilot\" obtains OAuth tokens from its credentials file and must not set api_key or api_key_env", p.name);
                }
            } else if p.base_url.trim().is_empty() {
                bail!("provider \"{}\": base_url is required for kind \"openai\"", p.name);
            }
            for (model, api) in &p.model_apis {
                if !matches!(api.as_str(), "completions" | "messages" | "responses") {
                    bail!("provider \"{}\": model_apis.{model} must be \"completions\", \"messages\" or \"responses\", got {api:?}", p.name);
                }
            }
            if p.base_url.ends_with('/') {
                bail!("provider \"{}\": base_url must not end with '/'", p.name);
            }
            if p.idle_timeout_s == Some(0) {
                bail!("provider \"{}\": idle_timeout_s must be at least 1 s", p.name);
            }
            for (level, wire) in &p.reasoning_efforts {
                if !THINKING_LEVELS.contains(&level.as_str()) {
                    bail!(
                        "provider \"{}\": reasoning_efforts key {level:?} is not a thinking level (the levels are {})",
                        p.name,
                        THINKING_LEVELS.join(", ")
                    );
                }
                if wire.trim().is_empty() && level != "off" {
                    bail!("provider \"{}\": reasoning_efforts.{level} must name the value the provider accepts", p.name);
                }
            }
        }
        Ok(cfg)
    }

    pub fn idle_timeout_s(&self) -> u64 {
        self.idle_timeout_s.unwrap_or(DEFAULT_IDLE_TIMEOUT_S)
    }

    pub fn sources(&self, model: &str) -> Vec<Route<'_>> {
        if let Some((provider, rest)) = model.split_once('/') {
            if let Some(p) = self.providers.iter().find(|p| p.name == provider) {
                return p.model(rest).into_iter().map(|(model, upstream)| Route { provider: p, model, upstream }).collect();
            }
        }
        self.providers.iter().filter_map(|p| p.model(model).map(|(model, upstream)| Route { provider: p, model, upstream })).collect()
    }
}

#[derive(Debug, Clone)]
pub struct Route<'a> {
    pub provider: &'a Provider,
    pub model: String,
    pub upstream: String,
}

impl Route<'_> {
    pub fn name(&self) -> String {
        format!("{}/{}", self.provider.name, self.model)
    }
}

/// The configuration a request runs with, as read at one instant.
#[derive(Clone)]
pub struct Snapshot {
    pub cfg: Arc<Config>,
    /// provider name -> real key, resolved when this snapshot was read.
    pub keys: Arc<BTreeMap<String, String>>,
    /// The search provider and its key, resolved with the rest of the file.
    pub search: SearchSettings,
    /// Unix seconds when this configuration was read.
    pub loaded_at: i64,
    /// Set when the file on disk no longer loads: the old configuration still serves and
    /// no new one is applied until a valid file appears.
    pub stale: Option<String>,
    pub path: PathBuf,
}

impl Snapshot {
    /// The configuration state as one line: `reloaded 12 s ago`, or `stale: <error>` while
    /// the file on disk is not usable and the configuration read earlier still serves.
    /// `GET /admin/identity` reports exactly this as `config`; `sandbar status` prints it.
    pub fn state(&self) -> String {
        match &self.stale {
            Some(e) => format!("stale: {e}"),
            None => format!("reloaded {} s ago", (crate::clock::system_now() - self.loaded_at).max(0)),
        }
    }
}

/// The live configuration: the file, plus the last configuration that loaded.
///
/// A request calls [`SharedConfig::snapshot`], which stats the file (cheap) and re-reads it
/// when its modification time or length changed. What a reload takes effect on is the
/// provider table in full: providers new, changed and removed, their models, `rename`,
/// `vision_models`, `max_output_tokens` and `stream_usage`, plus `default_ttl_s`. Listener
/// addresses cannot move under a running process, so a file that changes them is applied
/// with a warning and the old sockets stay bound.
///
/// Tokens are not configuration. They are rows in the gateway's database, keyed by a hash,
/// and no reload revokes, re-issues or expires one: a token issued while a provider was
/// configured keeps working until it is revoked or expires, even after that provider is
/// removed from the file, and the usage it recorded stays. What a removed provider does
/// change is routing: a request for one of the models it served is refused as not served
/// before any upstream call is made.
pub struct SharedConfig {
    path: PathBuf,
    inner: Mutex<Inner>,
}

struct Inner {
    cfg: Arc<Config>,
    keys: Arc<BTreeMap<String, String>>,
    search: SearchSettings,
    loaded_at: i64,
    /// (mtime, length) of the file version the last load attempt looked at, successful or
    /// not (`None`: the file was not there): a file that does not load is not re-read on every
    /// request until the file on disk changes again.
    checked: Option<Fingerprint>,
    stale: Option<String>,
}

impl Inner {
    fn snapshot(&self, path: &Path) -> Snapshot {
        Snapshot {
            cfg: self.cfg.clone(),
            keys: self.keys.clone(),
            search: self.search.clone(),
            loaded_at: self.loaded_at,
            stale: self.stale.clone(),
            path: path.to_path_buf(),
        }
    }
}

/// What tells one version of the file from the next: the modification time the ticket asks
/// for, plus the length so a same-timestamp rewrite still registers on a coarse clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Fingerprint {
    modified: Option<SystemTime>,
    len: u64,
}

fn fingerprint(path: &Path) -> Option<Fingerprint> {
    let md = std::fs::metadata(path).ok()?;
    Some(Fingerprint { modified: md.modified().ok(), len: md.len() })
}

fn keys_for(cfg: &Config) -> Result<BTreeMap<String, String>> {
    let mut keys = BTreeMap::new();
    for p in &cfg.providers {
        let key = if p.is_copilot() { String::new() } else { p.resolve_key()? };
    keys.insert(p.name.clone(), key);
    }
    Ok(keys)
}

fn provider_names(cfg: &Config) -> String {
    cfg.providers.iter().map(|p| p.name.as_str()).collect::<Vec<_>>().join(", ")
}

fn provider_models(cfg: &Config) -> String {
    cfg.providers.iter().flat_map(|p| p.models.iter().cloned()).collect::<Vec<_>>().join(", ")
}

/// One line from an error chain: the context plus the cause, whitespace collapsed (a TOML
/// parse error is multi-line, and this string is one identity field and one status line).
fn one_line(e: &anyhow::Error) -> String {
    e.chain().map(|c| c.to_string()).collect::<Vec<_>>().join(": ").split_whitespace().collect::<Vec<_>>().join(" ")
}

impl SharedConfig {
    /// Read `path` and resolve every provider key. Start-up is strict: a missing or invalid
    /// file, or a configured provider without a resolvable key, refuses to start.
    pub fn open(path: PathBuf) -> Result<SharedConfig> {
        let cfg = Config::load(&path)?;
        let keys = keys_for(&cfg)?;
        let fp = fingerprint(&path);
        let search = cfg.search.settings();
        let shared = SharedConfig {
            path,
            inner: Mutex::new(Inner { cfg: Arc::new(cfg), keys: Arc::new(keys), search, loaded_at: crate::clock::system_now(), checked: fp, stale: None }),
        };
        {
            let inner = shared.inner.lock().unwrap_or_else(|e| e.into_inner());
            tracing::info!(
                "gateway config {} loaded: providers {} (models: {})",
                shared.path.display(),
                provider_names(&inner.cfg),
                provider_models(&inner.cfg)
            );
        }
        Ok(shared)
    }

    /// The configuration to serve this request with. Stats the file first; when it changed,
    /// re-reads it. A file that fails to parse or validate is not applied: the previous
    /// configuration stays, a warning carries the error, and [`Snapshot::state`] says stale
    /// until a valid file appears. A file that is gone counts as one that does not load: the
    /// old configuration keeps serving and the state says why, instead of the last load
    /// looking current forever.
    pub fn snapshot(&self) -> Snapshot {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let fp = fingerprint(&self.path);
        if fp != inner.checked {
            self.load_locked(&mut inner, fp);
        }
        inner.snapshot(&self.path)
    }

    /// `POST /admin/reload`: read the file now, even when its modification time did not
    /// change (a file copied into place keeping its old timestamp is the impatient case).
    pub fn force_reload(&self) -> Snapshot {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let fp = fingerprint(&self.path);
        self.load_locked(&mut inner, fp);
        inner.snapshot(&self.path)
    }

    fn load_locked(&self, inner: &mut Inner, fp: Option<Fingerprint>) {
        inner.checked = fp;
        let loaded = Config::load(&self.path).and_then(|cfg| Ok((keys_for(&cfg)?, cfg)));
        match loaded {
            Ok((keys, cfg)) => {
                if cfg.listen_proxy != inner.cfg.listen_proxy || cfg.listen_admin != inner.cfg.listen_admin {
                    tracing::warn!(
                        "gateway config {} moves the listeners to proxy {} / admin {}: a listener change needs a restart, so the old sockets stay bound and the rest of the file is applied",
                        self.path.display(), cfg.listen_proxy, cfg.listen_admin
                    );
                }
                tracing::info!(
                    "gateway config {} reloaded: providers {} (models: {})",
                    self.path.display(),
                    provider_names(&cfg),
                    provider_models(&cfg)
                );
                inner.search = cfg.search.settings();
                inner.cfg = Arc::new(cfg);
                inner.keys = Arc::new(keys);
                inner.loaded_at = crate::clock::system_now();
                inner.stale = None;
            }
            Err(e) => {
                let msg = one_line(&e);
                tracing::warn!(
                    "gateway config {} was not applied: {msg}; the configuration loaded earlier stays in effect",
                    self.path.display()
                );
                inner.stale = Some(msg);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(provider: &str) -> Config {
        toml::from_str(&format!(
            "listen_proxy = \"127.0.0.1:8793\"\nlisten_admin = \"127.0.0.1:8794\"\n{provider}"
        ))
        .unwrap()
    }

    #[test]
    fn an_absent_vision_list_means_no_model_sees_images() {
        let cfg = config("[[provider]]\nname = \"deepseek\"\nbase_url = \"https://api.deepseek.com/v1\"\nmodels = [\"deepseek-flash\", \"deepseek-v4-pro\"]\n");
        let p = &cfg.providers[0];
        assert!(p.vision_models.is_empty());
        assert!(!p.sees_images("deepseek-flash"));
        assert!(!p.sees_images("deepseek-v4-pro"));
    }

    #[test]
    fn vision_models_marks_only_the_named_callers_models() {
        let cfg = config("[[provider]]\nname = \"deepseek\"\nbase_url = \"https://api.deepseek.com/v1\"\nmodels = [\"deepseek-flash\", \"deepseek-v4-flash\", \"deepseek-v4-pro\"]\nvision_models = [\"deepseek-flash\", \"deepseek-v4-flash\"]\n");
        let p = &cfg.providers[0];
        assert!(p.sees_images("deepseek-flash"));
        assert!(p.sees_images("deepseek-v4-flash"));
        assert!(!p.sees_images("deepseek-v4-pro"));
        assert!(!p.sees_images("not-served"));
    }

    #[test]
    fn a_provider_declares_its_thinking_format_and_effort_map() {
        let cfg: Config = toml::from_str(include_str!("../gateway.example.toml")).unwrap();
        let deepseek = cfg.providers.iter().find(|p| p.name == "deepseek").unwrap();
        assert_eq!(deepseek.thinking_format, ThinkingFormat::Deepseek);
        assert!(deepseek.reasoning_efforts.is_empty(), "DeepSeek keeps the caller's own mapping");
        let zai = cfg.providers.iter().find(|p| p.name == "zai-coding-cn").unwrap();
        assert_eq!(zai.thinking_format, ThinkingFormat::Zai);
        assert_eq!(zai.reasoning_efforts.get("low").map(String::as_str), Some("high"));
        assert_eq!(zai.reasoning_efforts.get("medium").map(String::as_str), Some("high"));
        assert_eq!(zai.reasoning_efforts.get("high").map(String::as_str), Some("high"));
        assert_eq!(zai.reasoning_efforts.get("max").map(String::as_str), Some("max"));
    }

    #[test]
    fn a_bad_thinking_level_or_an_empty_value_is_refused() {
        let base = "listen_proxy = \"127.0.0.1:8793\"\nlisten_admin = \"127.0.0.1:8794\"\n[[provider]]\nname = \"p\"\nbase_url = \"https://example.invalid/v1\"\napi_key = \"k\"\nmodels = [\"m\"]\n";
        let bad_level = format!("{base}[provider.reasoning_efforts]\nenormous = \"high\"\n");
        let empty = format!("{base}[provider.reasoning_efforts]\nlow = \"\"\n");
        for text in [bad_level, empty] {
            let dir = std::env::temp_dir().join(format!("sandbar-gateway-cfg-thinking-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir_all(&dir).unwrap();
            let path = dir.join("gateway.toml");
            std::fs::write(&path, text).unwrap();
            assert!(Config::load(&path).is_err());
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    // ---- the file as a live configuration, not a start-up read -------------------------

    const ACCOUNT_A: &str = "\n[[provider]]\nname = \"zai-a\"\nbase_url = \"https://a.example/v4\"\napi_key = \"key-a\"\nmodels = [\"glm-5.4\", \"glm-5.3-flash\"]\nvision_models = [\"glm-5.4\"]\nmax_output_tokens = 131072\n";

    const ACCOUNT_B: &str = "\n[[provider]]\nname = \"zai-b\"\nbase_url = \"https://b.example/v4\"\napi_key = \"key-b\"\nmodels = [\"glm-5.4\"]\nmax_output_tokens = 65536\nstream_usage = \"none\"\n";

    const LISTEN: &str = "listen_proxy = \"127.0.0.1:8793\"\nlisten_admin = \"127.0.0.1:8794\"\n";

    fn names(cfg: &crate::config::Config, model: &str) -> Vec<String> {
        cfg.sources(model).iter().map(|r| r.name()).collect()
    }

    const FLASH_ONLY_B: &str = "\n[[provider]]\nname = \"zai-b\"\nbase_url = \"https://b.example/v4\"\napi_key = \"key-b\"\nmodels = [\"glm-5.3-flash\"]\n";

    #[test]
    fn a_bare_name_resolves_to_every_declaring_source_in_configuration_order() {
        let c = "\n[[provider]]\nname = \"zai-c\"\nbase_url = \"https://c.example/v4\"\napi_key = \"key-c\"\nmodels = [\"glm-5.4\"]\n";
        let (dir, path) = temp_config("sources", &format!("{LISTEN}{c}{FLASH_ONLY_B}{ACCOUNT_A}"));
        let cfg = Config::load(&path).unwrap();
        assert_eq!(names(&cfg, "glm-5.4"), ["zai-c/glm-5.4", "zai-a/glm-5.4"], "every provider that declares it, in configuration order: not alphabetical, and b, which declares another name, is not a source");
        assert_eq!(names(&cfg, "glm-5.3-flash"), ["zai-b/glm-5.3-flash", "zai-a/glm-5.3-flash"], "and likewise for the name b does declare: c is skipped, b comes before a");
        assert!(names(&cfg, "glm-9.9").is_empty(), "a name nobody declares is not served");
        assert!(names(&cfg, "zai-x/glm-5.4").is_empty(), "a qualified name whose provider is not configured is a bare name, and nobody declares that string");
        let sources = cfg.sources("glm-5.4");
        assert_eq!(sources.iter().map(|s| s.provider.base_url.as_str()).collect::<Vec<_>>(), ["https://c.example/v4", "https://a.example/v4"]);
        assert_eq!(sources.iter().map(|s| s.model.as_str()).collect::<Vec<_>>(), ["glm-5.4", "glm-5.4"]);
        assert!(sources[1].provider.sees_images("glm-5.4"), "each source carries its own provider");
        let _ = std::fs::remove_dir_all(dir);

        let open = "\n[[provider]]\nname = \"zai-open\"\nbase_url = \"https://open.example/v4\"\napi_key = \"key-open\"\n";
        let (dir, path) = temp_config("sources-open", &format!("{LISTEN}{c}{open}{FLASH_ONLY_B}{ACCOUNT_A}"));
        let cfg = Config::load(&path).unwrap();
        assert_eq!(names(&cfg, "glm-5.4"), ["zai-c/glm-5.4", "zai-open/glm-5.4", "zai-a/glm-5.4"], "a provider with an empty models list declares every name, where it stands in the configuration");
        assert_eq!(names(&cfg, "glm-9.9"), ["zai-open/glm-9.9"]);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_name_with_a_provider_is_pinned_to_that_one_source() {
        let open = "\n[[provider]]\nname = \"zai-open\"\nbase_url = \"https://open.example/v4\"\napi_key = \"key-open\"\n";
        let (dir, path) = temp_config("pinned", &format!("{LISTEN}{open}{ACCOUNT_A}{ACCOUNT_B}"));
        let cfg = Config::load(&path).unwrap();
        assert_eq!(names(&cfg, "zai-b/glm-5.4"), ["zai-b/glm-5.4"], "pinned to b, although the open provider and a both declare glm-5.4");
        assert_eq!(names(&cfg, "zai-a/glm-5.4"), ["zai-a/glm-5.4"], "pinned to a, although the open provider comes first");
        assert!(names(&cfg, "zai-b/glm-5.3-flash").is_empty(), "not served when the pinned provider does not declare the model");
        assert_eq!(names(&cfg, "zai-open/anything"), ["zai-open/anything"], "the open provider declares whatever it is pinned to");
        let b = cfg.sources("zai-b/glm-5.4").remove(0);
        assert_eq!((b.provider.base_url.as_str(), b.model.as_str(), b.upstream.as_str()), ("https://b.example/v4", "glm-5.4", "glm-5.4"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_route_name_is_looked_up_in_that_providers_own_rename() {
        let text = format!("{LISTEN}{ACCOUNT_B}[provider.rename]\n\"glm-5.4\" = \"glm-5.4-2512\"\n");
        let (dir, path) = temp_config("route-rename", &text);
        let cfg = Config::load(&path).unwrap();
        let route = cfg.sources("zai-b/glm-5.4").remove(0);
        assert_eq!((route.model.as_str(), route.upstream.as_str()), ("glm-5.4", "glm-5.4-2512"));
        assert_eq!(cfg.sources("glm-5.4").remove(0).upstream, "glm-5.4-2512");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn the_example_config_passes_validation_with_its_two_accounts() {
        let (dir, path) = temp_config("example", include_str!("../gateway.example.toml"));
        let cfg = Config::load(&path).expect("the example loads");
        assert_eq!(cfg.providers.iter().map(|p| p.name.as_str()).collect::<Vec<_>>(), ["deepseek", "zai-coding-cn", "zai-coding-cn-b"]);
        assert_eq!(names(&cfg, "zai-coding-cn-b/glm-5.4"), ["zai-coding-cn-b/glm-5.4"]);
        assert_eq!(names(&cfg, "glm-5.4"), ["zai-coding-cn/glm-5.4", "zai-coding-cn-b/glm-5.4"], "the bare name reaches both accounts, the first one first");
        assert_eq!(names(&cfg, "deepseek-flash"), ["deepseek/deepseek-flash"]);
        let _ = std::fs::remove_dir_all(dir);
    }

    fn load_error(text: &str) -> String {
        let (dir, path) = temp_config("refused", text);
        let err = Config::load(&path).unwrap_err().to_string();
        let _ = std::fs::remove_dir_all(dir);
        err
    }

    #[test]
    fn the_idle_deadline_defaults_to_90_s_and_a_provider_can_override_it() {
        let cfg = config("[[provider]]\nname = \"p\"\nbase_url = \"https://example.invalid/v1\"\nmodels = [\"m\"]\n");
        assert_eq!(cfg.idle_timeout_s(), 90);
        assert_eq!(cfg.idle_timeout_s(), DEFAULT_IDLE_TIMEOUT_S);
        assert_eq!(cfg.providers[0].idle_timeout_s(cfg.idle_timeout_s()), 90);

        let cfg = config("idle_timeout_s = 30\n[[provider]]\nname = \"p\"\nbase_url = \"https://example.invalid/v1\"\nmodels = [\"m\"]\nidle_timeout_s = 5\n");
        assert_eq!(cfg.idle_timeout_s(), 30);
        assert_eq!(cfg.providers[0].idle_timeout_s(cfg.idle_timeout_s()), 5);
    }

    #[test]
    fn a_zero_idle_deadline_is_refused_by_name() {
        let err = load_error(&format!("{LISTEN}{ACCOUNT_A}[[provider]]\nname = \"zai-z\"\nbase_url = \"https://z.example/v4\"\napi_key = \"key-z\"\nmodels = [\"glm-5.4\"]\nidle_timeout_s = 0\n"));
        assert!(err.contains("idle_timeout_s") && err.contains("zai-z"), "{err}");
        let err = load_error(&format!("{LISTEN}idle_timeout_s = 0\n{ACCOUNT_A}"));
        assert!(err.contains("idle_timeout_s"), "{err}");
    }

    #[test]
    fn two_providers_with_the_same_name_are_refused_by_name() {
        let err = load_error(&format!("{LISTEN}{ACCOUNT_A}{ACCOUNT_A}"));
        assert!(err.contains("two [[provider]]") && err.contains("zai-a"), "{err}");
    }

    #[test]
    fn a_qualified_name_in_the_config_must_name_a_provider_that_lists_it() {
        let unknown = format!("{LISTEN}{ACCOUNT_A}[[provider]]\nname = \"zai-c\"\nbase_url = \"https://c.example/v4\"\napi_key = \"key-c\"\nmodels = [\"zai-x/glm-5.4\"]\n");
        let err = load_error(&unknown);
        assert!(err.contains("zai-x"), "the refusal names the provider it does not know: {err}");
        assert!(err.contains("zai-a, zai-c"), "and lists the providers the person needs: {err}");

        let unlisted = format!("{LISTEN}{ACCOUNT_A}{ACCOUNT_B}[[provider]]\nname = \"zai-c\"\nbase_url = \"https://c.example/v4\"\napi_key = \"key-c\"\nmodels = [\"zai-b/glm-5.3-flash\"]\n");
        let err = load_error(&unlisted);
        assert!(err.contains("zai-b") && err.contains("glm-5.3-flash"), "the refusal names the route that leads nowhere: {err}");
        assert!(err.contains("it lists glm-5.4"), "and the models that provider does list: {err}");
    }

    const DEEPSEEK: &str = "listen_proxy = \"127.0.0.1:8793\"\nlisten_admin = \"127.0.0.1:8794\"\n\n[[provider]]\nname = \"deepseek\"\nbase_url = \"https://api.deepseek.com/v1\"\napi_key = \"test-key\"\nmodels = [\"deepseek-flash\"]\nvision_models = [\"deepseek-flash\"]\n";

    const ZAI: &str = "\n[[provider]]\nname = \"zai-coding-cn\"\nbase_url = \"https://open.bigmodel.cn/api/coding/paas/v4\"\napi_key = \"test-key\"\nmodels = [\"glm-5.4\", \"glm-5.3-flash\"]\nvision_models = [\"glm-5.4\"]\nmax_output_tokens = 131072\nstream_usage = \"none\"\n";

    fn temp_config(tag: &str, text: &str) -> (std::path::PathBuf, PathBuf) {
        let dir = std::env::temp_dir().join(format!("sandbar-gateway-cfg-{tag}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("gateway.toml");
        std::fs::write(&path, text).unwrap();
        (dir, path)
    }

    fn models(snap: &Snapshot) -> Vec<String> {
        snap.cfg.providers.iter().flat_map(|p| p.models.iter().cloned()).collect()
    }

    #[test]
    fn a_changed_file_adds_changes_and_removes_providers_without_a_restart() {
        let (dir, path) = temp_config("live", DEEPSEEK);
        let live = SharedConfig::open(path.clone()).unwrap();
        assert_eq!(models(&live.snapshot()), ["deepseek-flash"]);

        // A provider added to the file takes effect on the next request, keys included.
        std::fs::write(&path, format!("{DEEPSEEK}{ZAI}")).unwrap();
        let snap = live.snapshot();
        assert!(snap.stale.is_none(), "the file loads: {:?}", snap.stale);
        assert_eq!(models(&snap), ["deepseek-flash", "glm-5.4", "glm-5.3-flash"]);
        assert_eq!(snap.keys.get("zai-coding-cn").map(String::as_str), Some("test-key"));
        let zai = snap.cfg.providers.iter().find(|p| p.name == "zai-coding-cn").unwrap();
        assert!(zai.sees_images("glm-5.4"));
        assert!(!zai.sees_images("glm-5.3-flash"));
        assert_eq!(zai.max_output_tokens, Some(131_072), "the provider's output-token limit follows the file");
        assert_eq!(zai.stream_usage, StreamUsage::None, "stream usage mode follows the file");
        let deepseek = snap.cfg.providers.iter().find(|p| p.name == "deepseek").unwrap();
        assert_eq!(deepseek.max_output_tokens, None, "a provider that declares no limit gets no clamp");

        // Removing it again takes the models with it.
        std::fs::write(&path, DEEPSEEK).unwrap();
        let snap = live.snapshot();
        assert_eq!(models(&snap), ["deepseek-flash"]);
        assert!(!snap.keys.contains_key("zai-coding-cn"));
        assert!(snap.cfg.sources("glm-5.4").is_empty(), "a removed provider serves nothing");
        let _ = std::fs::remove_dir_all(dir);
    }

    const DEEPSEEK_CHANGED: &str = "listen_proxy = \"127.0.0.1:8793\"\nlisten_admin = \"127.0.0.1:8794\"\n\n[[provider]]\nname = \"deepseek\"\nbase_url = \"https://api.deepseek.com/beta\"\napi_key = \"rotated-key\"\nmodels = [\"deepseek-chat\"]\n";

    #[test]
    fn a_changed_provider_is_applied_with_its_new_url_key_and_models() {
        let (dir, path) = temp_config("changed", DEEPSEEK);
        let live = SharedConfig::open(path.clone()).unwrap();
        assert_eq!(live.snapshot().cfg.sources("deepseek-flash")[0].provider.base_url, "https://api.deepseek.com/v1");

        // Same provider name, other base URL, rotated key and another model list.
        std::fs::write(&path, DEEPSEEK_CHANGED).unwrap();
        let snap = live.snapshot();
        assert!(snap.stale.is_none(), "the file loads: {:?}", snap.stale);
        let sources = snap.cfg.sources("deepseek-chat");
        let changed = sources.first().expect("the new model list is served");
        assert_eq!(changed.provider.base_url, "https://api.deepseek.com/beta");
        assert!(snap.cfg.sources("deepseek-flash").is_empty(), "the model it no longer lists is gone");
        assert_eq!(snap.keys.get("deepseek").map(String::as_str), Some("rotated-key"), "a rotated key is picked up too");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_removed_file_reports_stale_and_a_returning_one_clears_it() {
        let (dir, path) = temp_config("gone", DEEPSEEK);
        let live = SharedConfig::open(path.clone()).unwrap();
        std::fs::remove_file(&path).unwrap();
        let snap = live.snapshot();
        assert_eq!(models(&snap), ["deepseek-flash"], "the configuration read earlier still serves");
        let state = snap.state();
        assert!(state.starts_with("stale: ") && state.contains("cannot read"), "{state}");

        // A valid file appearing again clears the staleness.
        std::fs::write(&path, format!("{DEEPSEEK}{ZAI}")).unwrap();
        let snap = live.snapshot();
        assert!(snap.stale.is_none(), "{:?}", snap.stale);
        assert_eq!(models(&snap), ["deepseek-flash", "glm-5.4", "glm-5.3-flash"]);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_broken_file_keeps_the_old_configuration_and_reports_stale() {
        let (dir, path) = temp_config("broken", DEEPSEEK);
        let live = SharedConfig::open(path.clone()).unwrap();
        std::fs::write(&path, "this is not = toml [\n").unwrap();
        let snap = live.snapshot();
        assert_eq!(models(&snap), ["deepseek-flash"], "the configuration read earlier still serves");
        let state = snap.state();
        assert!(state.starts_with("stale: "), "{state}");
        assert!(state.contains("gateway.toml"), "the state names the file: {state}");
        assert!(!state.contains('\n'), "the state is one line: {state}");
        assert_eq!(snap.keys.get("deepseek").map(String::as_str), Some("test-key"));

        // A valid file clears the staleness and is applied.
        std::fs::write(&path, format!("{DEEPSEEK}{ZAI}")).unwrap();
        let snap = live.snapshot();
        assert!(snap.stale.is_none(), "{:?}", snap.stale);
        assert!(snap.state().starts_with("reloaded "), "{}", snap.state());
        assert_eq!(models(&snap), ["deepseek-flash", "glm-5.4", "glm-5.3-flash"]);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_file_that_no_longer_validates_is_not_applied_either() {
        // A complete TOML file that Config::load rejects: no provider at all.
        let (dir, path) = temp_config("novalid", DEEPSEEK);
        let live = SharedConfig::open(path.clone()).unwrap();
        std::fs::write(&path, "listen_proxy = \"127.0.0.1:8793\"\nlisten_admin = \"127.0.0.1:8794\"\n").unwrap();
        let snap = live.snapshot();
        let state = snap.state();
        assert!(state.starts_with("stale: ") && state.contains("no [[provider]]"), "{state}");
        assert_eq!(models(&snap), ["deepseek-flash"]);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn the_forced_reload_reads_a_file_whose_timestamp_did_not_change() {
        let (dir, path) = temp_config("forced", DEEPSEEK);
        let live = SharedConfig::open(path.clone()).unwrap();
        let printed = std::fs::metadata(&path).unwrap().modified().unwrap();
        // Same length, same mtime: no stat-based check can see it.
        std::fs::write(&path, DEEPSEEK.replace("deepseek-flash", "deepseek-v4pro")).unwrap();
        let f = std::fs::File::options().write(true).open(&path).unwrap();
        f.set_times(std::fs::FileTimes::new().set_modified(printed)).unwrap();
        assert_eq!(models(&live.snapshot()), ["deepseek-flash"], "an unchanged stamp is not a change");
        let snap = live.force_reload();
        assert_eq!(models(&snap), ["deepseek-v4pro"], "the forced reload reads it anyway");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_second_account_is_a_file_edit_and_a_reload() {
        let (dir, path) = temp_config("accounts", &format!("{LISTEN}{ACCOUNT_A}"));
        let live = SharedConfig::open(path.clone()).unwrap();
        assert_eq!(names(&live.snapshot().cfg, "glm-5.4"), ["zai-a/glm-5.4"]);
        assert!(live.snapshot().cfg.sources("zai-b/glm-5.4").is_empty(), "one account in the file: no b route");

        std::fs::write(&path, format!("{LISTEN}{ACCOUNT_A}{ACCOUNT_B}")).unwrap();
        let snap = live.snapshot();
        assert!(snap.stale.is_none(), "{:?}", snap.stale);
        assert_eq!(snap.cfg.sources("zai-b/glm-5.4")[0].provider.base_url, "https://b.example/v4");
        assert_eq!(snap.keys.get("zai-b").map(String::as_str), Some("key-b"), "the new account's key is read too");
        assert_eq!(names(&snap.cfg, "glm-5.4"), ["zai-a/glm-5.4", "zai-b/glm-5.4"], "the bare name now resolves to both accounts, the first one first");

        std::fs::write(&path, format!("{LISTEN}{ACCOUNT_A}")).unwrap();
        let snap = live.snapshot();
        assert!(snap.cfg.sources("zai-b/glm-5.4").is_empty(), "the removed account serves nothing");
        assert!(!snap.keys.contains_key("zai-b"));
        assert_eq!(names(&snap.cfg, "glm-5.4"), ["zai-a/glm-5.4"], "the account that stayed still serves");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_file_that_repeats_a_provider_name_is_not_applied_and_the_old_routes_stay() {
        let (dir, path) = temp_config("duplicate-reload", &format!("{LISTEN}{ACCOUNT_A}"));
        let live = SharedConfig::open(path.clone()).unwrap();
        std::fs::write(&path, format!("{LISTEN}{ACCOUNT_A}{ACCOUNT_A}")).unwrap();
        let snap = live.snapshot();
        let state = snap.state();
        assert!(state.starts_with("stale: ") && state.contains("zai-a"), "{state}");
        assert_eq!(snap.cfg.sources("zai-a/glm-5.4").first().map(|r| r.name()), Some("zai-a/glm-5.4".to_owned()), "the configuration read earlier still serves");

        std::fs::write(&path, format!("{LISTEN}{ACCOUNT_A}{ACCOUNT_B}")).unwrap();
        let snap = live.snapshot();
        assert!(snap.stale.is_none(), "{:?}", snap.stale);
        assert_eq!(snap.cfg.sources("glm-5.4").len(), 2);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn the_state_line_says_how_long_ago_the_configuration_was_read() {
        let (dir, path) = temp_config("age", DEEPSEEK);
        let live = SharedConfig::open(path).unwrap();
        let snap = live.snapshot();
        assert!(snap.state().starts_with("reloaded "), "{}", snap.state());
        assert!(snap.state().ends_with(" s ago"), "{}", snap.state());
        let older = Snapshot { loaded_at: crate::clock::system_now() - 12, ..snap };
        assert_eq!(older.state(), "reloaded 12 s ago");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn copilot_provider_needs_no_key_and_validates_kind_and_model_apis() {
        let dir = std::env::temp_dir().join(format!("gw-copilot-cfg-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("gateway.toml");
        let good = r#"
listen_proxy = "127.0.0.1:0"
listen_admin = "127.0.0.1:1"
[[provider]]
name = "copilot"
kind = "copilot"
models = ["claude-x"]
model_apis = { "claude-x" = "messages" }
"#;
        std::fs::write(&path, good).unwrap();
        let cfg = Config::load(&path).unwrap();
        let p = &cfg.providers[0];
        assert!(p.is_copilot() && p.base_url.is_empty());
        assert_eq!(p.model_api("claude-x"), "messages");
        assert_eq!(p.model_api("other"), "completions");
        assert_eq!(p.credentials_path(Some(&path), &dir.join("state")), dir.join("copilot-oauth.json"));
        assert_eq!(p.domain_name(), "github.com");

        std::fs::write(&path, format!("{good}api_key = \"plain-key\"\n")).unwrap();
        assert!(Config::load(&path).unwrap_err().to_string().contains("api_key"));

        std::fs::write(&path, good.replace("model_apis = { \"claude-x\" = \"messages\" }", "model_apis = { \"claude-x\" = \"bad\" }")).unwrap();
        assert!(Config::load(&path).unwrap_err().to_string().contains("model_apis"));

        std::fs::write(&path, good.replace("kind = \"copilot\"", "kind = \"weird\"\nbase_url = \"http://127.0.0.1:9\"")).unwrap();
        assert!(Config::load(&path).unwrap_err().to_string().contains("unknown kind"));

        std::fs::write(&path, good.replace("kind = \"copilot\"\n", "")).unwrap();
        assert!(Config::load(&path).unwrap_err().to_string().contains("base_url"));
        let _ = std::fs::remove_dir_all(dir);
    }
}
