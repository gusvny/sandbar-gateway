use super::{
    api_origin, auth, copilot_static_headers, models_url, send_plan, translate_copilot_response,
};
use crate::config::Provider;
use axum::http::{HeaderName, HeaderValue};
use clap::{Args, Subcommand};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[derive(Debug, Args)]
pub struct CopilotArgs {
    #[command(subcommand)]
    pub cmd: CopilotCommand,
}

#[derive(Debug, Subcommand)]
pub enum CopilotCommand {
    #[doc = "Sign in with GitHub OAuth device flow and save 0600 credentials."]
    Login {
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        domain: Option<String>,
        #[arg(long)]
        no_probe: bool,
        #[arg(long)]
        enable_unconfigured_policies: bool,
    },
    #[doc = "Fetch and print /models catalog with policy states."]
    Models {
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    #[doc = "Enable model policy explicitly (requires --enable)."]
    Policy {
        model_id: String,
        #[arg(long)]
        enable: bool,
        #[arg(long)]
        config: Option<PathBuf>,
    },
    #[doc = "Send tiny real prompts to test protocols and emit provider TOML."]
    Probe {
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long = "model", value_delimiter = ',')]
        model: Vec<String>,
        #[arg(long)]
        all_chat: bool,
        #[arg(long)]
        try_apis: bool,
        #[arg(long)]
        tools: bool,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        emit_config: Option<PathBuf>,
        #[arg(long)]
        enable_policies: bool,
    },
}

#[derive(Debug, Deserialize)]
struct PartialConfig {
    #[serde(default)]
    provider: Vec<Provider>,
}

pub fn resolve_settings(
    config_path: Option<&Path>,
    state_dir: &Path,
    domain: Option<&str>,
    provider_name: Option<&str>,
) -> (Provider, PathBuf) {
    let mut found: Option<Provider> = None;
    if let Some(cp) = config_path {
        if let Ok(text) = std::fs::read_to_string(cp) {
            if let Ok(pc) = toml::from_str::<PartialConfig>(&text) {
                let copilots: Vec<Provider> =
                    pc.provider.into_iter().filter(|p| p.is_copilot()).collect();
                found = if let Some(name) = provider_name {
                    copilots.into_iter().find(|p| p.name == name)
                } else {
                    copilots
                        .iter()
                        .find(|p| p.name == "copilot")
                        .cloned()
                        .or_else(|| copilots.into_iter().next())
                };
            }
        }
    }
    let mut p = found.unwrap_or_else(|| {
        toml::from_str("name = \"copilot\"\nkind = \"copilot\"\nbase_url = \"auto\"\n")
            .expect("static copilot provider defaults parse")
    });
    if let Some(d) = domain {
        p.domain = Some(d.to_owned());
    }
    let cred_path = p.credentials_path(config_path, state_dir);
    (p, cred_path)
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelInfo {
    pub id: String,
    pub name: Option<String>,
    pub model_picker_enabled: bool,
    pub policy_state: Option<String>,
    pub capabilities_type: Option<String>,
    pub tool_calls: Option<bool>,
    pub vision: Option<bool>,
}

pub fn parse_models_catalog(raw: &Value) -> Vec<ModelInfo> {
    let arr = raw
        .get("data")
        .and_then(Value::as_array)
        .or_else(|| raw.as_array());
    let mut out = Vec::new();
    for item in arr.into_iter().flatten() {
        let Some(id) = item
            .get("id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let cap = item.get("capabilities");
        let supports = cap.and_then(|c| c.get("supports"));
        out.push(ModelInfo {
            id: id.to_owned(),
            name: item.get("name").and_then(Value::as_str).map(str::to_owned),
            model_picker_enabled: item
                .get("model_picker_enabled")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            policy_state: item
                .pointer("/policy/state")
                .and_then(Value::as_str)
                .map(str::to_owned),
            capabilities_type: cap
                .and_then(|c| c.get("type"))
                .and_then(Value::as_str)
                .map(str::to_owned),
            tool_calls: supports
                .and_then(|s| s.get("tool_calls"))
                .and_then(Value::as_bool),
            vision: supports
                .and_then(|s| s.get("vision"))
                .and_then(Value::as_bool),
        });
    }
    out
}

pub async fn fetch_models(
    http: &reqwest::Client,
    provider: &Provider,
    access_token: &str,
) -> Result<(Vec<ModelInfo>, Value), String> {
    let url = models_url(provider, access_token);
    let mut headers = copilot_static_headers(provider);
    headers.insert(
        reqwest::header::AUTHORIZATION,
        HeaderValue::from_str(&format!("Bearer {access_token}"))
            .map_err(|_| "invalid access token header")?,
    );
    headers.insert(
        reqwest::header::ACCEPT,
        HeaderValue::from_static("application/json"),
    );
    headers.insert(
        HeaderName::from_static("x-github-api-version"),
        HeaderValue::from_static("2026-06-01"),
    ); // COPILOT_API_VERSION in pi-ai
    let resp = http
        .get(&url)
        .headers(headers)
        .timeout(Duration::from_secs(30))
        .send()
        .await
        .map_err(|e| format!("/models request failed: {}", e.without_url()))?;
    let status = resp.status().as_u16();
    let text = resp
        .text()
        .await
        .map_err(|e| format!("/models body read failed: {}", e.without_url()))?;
    if !(200..300).contains(&status) {
        let safe =
            auth::redact_secrets(&text.chars().take(300).collect::<String>(), &[access_token]);
        return Err(format!("/models returned HTTP {status}: {safe}"));
    }
    let raw: Value =
        serde_json::from_str(&text).map_err(|_| "/models response was not JSON".to_owned())?;
    let models = parse_models_catalog(&raw);
    Ok((models, raw))
}

pub async fn enable_policy(
    http: &reqwest::Client,
    provider: &Provider,
    access_token: &str,
    model_id: &str,
) -> Result<Value, String> {
    let seg = auth::encode_component(model_id); // exact pi-ai setModelPolicy endpoint: POST {baseUrl}/models/{id}/policy, body {"state":"enabled"}
    let url = format!(
        "{}/models/{}/policy",
        api_origin(provider, access_token),
        seg
    );
    let mut headers = copilot_static_headers(provider);
    headers.insert(
        reqwest::header::AUTHORIZATION,
        HeaderValue::from_str(&format!("Bearer {access_token}"))
            .map_err(|_| "invalid access token header")?,
    );
    headers.insert(
        reqwest::header::ACCEPT,
        HeaderValue::from_static("application/json"),
    );
    headers.insert(
        reqwest::header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    headers.insert(
        HeaderName::from_static("openai-intent"),
        HeaderValue::from_static("chat-policy"),
    );
    headers.insert(
        HeaderName::from_static("x-interaction-type"),
        HeaderValue::from_static("chat-policy"),
    );
    let resp = http
        .post(&url)
        .headers(headers)
        .body(r#"{"state":"enabled"}"#)
        .timeout(Duration::from_secs(30))
        .send()
        .await
        .map_err(|e| format!("policy request failed: {}", e.without_url()))?;
    let status = resp.status().as_u16();
    let text = resp
        .text()
        .await
        .map_err(|e| format!("policy body read failed: {}", e.without_url()))?;
    if !(200..300).contains(&status) {
        let safe =
            auth::redact_secrets(&text.chars().take(300).collect::<String>(), &[access_token]);
        return Err(format!(
            "policy enable for {model_id} returned HTTP {status}: {safe}"
        ));
    }
    let v: Value = serde_json::from_str(&text).unwrap_or_else(|_| json!({}));
    let state = v
        .pointer("/policy/state")
        .and_then(Value::as_str)
        .or_else(|| v.get("state").and_then(Value::as_str))
        .unwrap_or("unknown");
    Ok(json!({"model": model_id, "state": state, "raw": v}))
}

fn print_policy_states(models: &[ModelInfo]) {
    println!("Model policy states (from /models):");
    for m in models {
        let state = m.policy_state.as_deref().unwrap_or("(none)");
        let hint = if m.policy_state.as_deref() == Some("unconfigured") {
            format!("  -> run: sandbar-gateway copilot policy {} --enable", m.id)
        } else {
            String::new()
        };
        println!("  {}: {state}{hint}", m.id);
    }
}

fn is_chat_model(m: &ModelInfo) -> bool {
    m.model_picker_enabled && matches!(m.capabilities_type.as_deref(), None | Some("chat"))
}

pub async fn run(cmd: CopilotCommand, state_dir: &Path) -> Result<(), String> {
    match cmd {
        CopilotCommand::Login {
            config,
            domain,
            no_probe,
            enable_unconfigured_policies,
        } => {
            login(
                config,
                domain,
                no_probe,
                enable_unconfigured_policies,
                state_dir,
            )
            .await
        }
        CopilotCommand::Models { config, json } => models_cmd(config, json, state_dir).await,
        CopilotCommand::Policy {
            model_id,
            enable,
            config,
        } => policy_cmd(&model_id, enable, config, state_dir).await,
        CopilotCommand::Probe {
            config,
            model,
            all_chat,
            try_apis,
            tools,
            json,
            emit_config,
            enable_policies,
        } => {
            probe_cmd(
                config,
                model,
                all_chat,
                try_apis,
                tools,
                json,
                emit_config,
                enable_policies,
                state_dir,
            )
            .await
        }
    }
}

async fn login(
    config: Option<PathBuf>,
    domain: Option<String>,
    no_probe: bool,
    enable_policies: bool,
    state_dir: &Path,
) -> Result<(), String> {
    let (provider, cred_path) =
        resolve_settings(config.as_deref(), state_dir, domain.as_deref(), None);
    let http = reqwest::Client::new();
    let login_base = provider.oauth_login_base();
    let dev = auth::request_device_code(
        &http,
        &login_base,
        provider.oauth_client_id(),
        provider.oauth_scope(),
    )
    .await?;
    println!("Open this URL in your browser to sign in to GitHub Copilot:");
    println!("  {}", dev.verification_uri);
    println!("Enter code: {}", dev.user_code);
    if let Some(u) = &dev.verification_uri_complete {
        println!("Direct link: {u}");
    }
    println!(
        "Waiting for authorization (code expires in {} s)...",
        dev.expires_in
    );
    let github_token =
        auth::poll_device_token(&http, &login_base, provider.oauth_client_id(), &dev).await?;
    let (access, expires_at) =
        auth::exchange_copilot_token(&http, &provider, &github_token).await?;
    let domain_name = provider.domain_name();
    let cred = auth::Credentials {
        version: 1,
        enterprise_domain: if domain_name != "github.com" {
            Some(domain_name.clone())
        } else {
            None
        },
        domain: domain_name,
        client_id: provider.oauth_client_id().to_owned(),
        refresh: github_token,
        access: access.clone(),
        expires_at_unix: expires_at,
        updated_at: Some(crate::db::now()),
    };
    auth::save_credentials(&cred_path, &cred)?;
    println!(
        "Saved Copilot OAuth credentials (mode 0600) to {}",
        cred_path.display()
    );
    if no_probe {
        return Ok(());
    }
    match fetch_models(&http, &provider, &access).await {
        Ok((models, _)) => {
            let chat_picker: Vec<&ModelInfo> = models.iter().filter(|m| is_chat_model(m)).collect();
            println!(
                "Catalog has {} models; {} picker-enabled chat models:",
                models.len(),
                chat_picker.len()
            );
            for m in &chat_picker {
                println!(
                    "  id={} name={} model_picker_enabled={} policy.state={} capabilities.type={}",
                    m.id,
                    m.name.as_deref().unwrap_or(""),
                    m.model_picker_enabled,
                    m.policy_state.as_deref().unwrap_or(""),
                    m.capabilities_type.as_deref().unwrap_or("")
                );
            }
            if enable_policies {
                for m in models
                    .iter()
                    .filter(|m| m.policy_state.as_deref() == Some("unconfigured"))
                {
                    match enable_policy(&http, &provider, &access, &m.id).await {
                        Ok(r) => println!("Enabled policy for {}: {}", m.id, r["state"]),
                        Err(e) => eprintln!("Could not enable policy for {}: {e}", m.id),
                    }
                }
            }
            print_policy_states(&models);
        }
        Err(e) => eprintln!("Credentials saved, but /models lookup failed: {e}"),
    }
    Ok(())
}

async fn models_cmd(
    config: Option<PathBuf>,
    json_out: bool,
    state_dir: &Path,
) -> Result<(), String> {
    let (provider, cred_path) = resolve_settings(config.as_deref(), state_dir, None, None);
    let http = reqwest::Client::new();
    let tm = auth::TokenManager::default();
    let access = tm
        .access_token(&http, &provider, &cred_path, false, None)
        .await?;
    let (models, _) = fetch_models(&http, &provider, &access).await?;
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&models).map_err(|e| e.to_string())?
        );
        return Ok(());
    }
    println!(
        "{:<36} {:<28} {:<8} {:<14} {:<12}",
        "id", "name", "picker", "policy", "type"
    );
    for m in &models {
        println!(
            "{:<36} {:<28} {:<8} {:<14} {:<12}",
            m.id.chars().take(36).collect::<String>(),
            m.name
                .as_deref()
                .unwrap_or("")
                .chars()
                .take(28)
                .collect::<String>(),
            m.model_picker_enabled,
            m.policy_state.as_deref().unwrap_or(""),
            m.capabilities_type.as_deref().unwrap_or("")
        );
    }
    Ok(())
}

async fn policy_cmd(
    model_id: &str,
    enable: bool,
    config: Option<PathBuf>,
    state_dir: &Path,
) -> Result<(), String> {
    if !enable {
        return Err("policy only mutates when --enable is passed explicitly".to_owned());
    }
    let (provider, cred_path) = resolve_settings(config.as_deref(), state_dir, None, None);
    let http = reqwest::Client::new();
    let tm = auth::TokenManager::default();
    let access = tm
        .access_token(&http, &provider, &cred_path, false, None)
        .await?;
    let r = enable_policy(&http, &provider, &access, model_id).await?;
    println!(
        "Model {} policy state: {}",
        r["model"].as_str().unwrap_or(model_id),
        r["state"].as_str().unwrap_or("unknown")
    );
    Ok(())
}

#[derive(Debug, Clone, Serialize)]
pub struct ProbeOutcome {
    pub model: String,
    pub working_api: Option<String>,
    pub tried_apis: Vec<String>,
    pub status: u16,
    pub latency_ms: u128,
    pub stream_ok: bool,
    pub tool_calls_ok: Option<bool>,
    pub finish_reason: Option<String>,
    pub snippet: String,
    pub error: Option<String>,
}

struct RawChatAnswer {
    status: u16,
    latency_ms: u128,
    text: String,
    tool_calls: Vec<(String, String, String)>, // (id, name, arguments) by index
    finish_reason: Option<String>,
    error_message: Option<String>,
}

#[allow(clippy::too_many_arguments)]
async fn run_one_probe(
    http: &reqwest::Client,
    tokens: &auth::TokenManager,
    cred_path: &Path,
    provider: &Provider,
    model: &str,
    api_override: Option<&str>,
    tools: bool,
    stream: bool,
) -> RawChatAnswer {
    let started = Instant::now();
    let upstream_model = provider
        .rename
        .get(model)
        .cloned()
        .unwrap_or_else(|| model.to_owned());
    let mut p = provider.clone();
    if let Some(a) = api_override {
        p.model_apis.insert(upstream_model.clone(), a.to_owned());
    }
    let mut chat = json!({
        "model": model,
        "messages": [{"role": "user", "content": if tools { "Call the get_weather tool for Paris." } else { "Reply with exactly: OK" }}],
        "max_tokens": 32,
        "stream": stream,
    });
    if tools {
        chat["tools"] = json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
            }
        }]);
    }
    let (resp, api, _) = match send_plan(
        http,
        tokens,
        cred_path,
        super::PlanRequest {
            provider: &p,
            chat: &chat,
            upstream_model: &upstream_model,
            stream,
            ceiling: provider.max_output_tokens,
        },
    )
    .await
    {
        Ok(r) => r,
        Err(e) => {
            return RawChatAnswer {
                status: 0,
                latency_ms: started.elapsed().as_millis(),
                text: String::new(),
                tool_calls: Vec::new(),
                finish_reason: None,
                error_message: Some(e),
            };
        }
    };
    let resp = translate_copilot_response(resp, &api, stream).await;
    let status = resp.status().as_u16();
    let is_sse = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.contains("text/event-stream"))
        .unwrap_or(false);
    let bytes = match tokio::time::timeout(Duration::from_secs(60), resp.bytes()).await {
        Ok(Ok(b)) => b,
        Ok(Err(e)) => {
            return RawChatAnswer {
                status,
                latency_ms: started.elapsed().as_millis(),
                text: String::new(),
                tool_calls: Vec::new(),
                finish_reason: None,
                error_message: Some(format!("body read failed: {}", e.without_url())),
            };
        }
        Err(_) => {
            return RawChatAnswer {
                status,
                latency_ms: started.elapsed().as_millis(),
                text: String::new(),
                tool_calls: Vec::new(),
                finish_reason: None,
                error_message: Some("probe stream timed out after 60s".to_owned()),
            };
        }
    };
    let mut out = RawChatAnswer {
        status,
        latency_ms: started.elapsed().as_millis(),
        text: String::new(),
        tool_calls: Vec::new(),
        finish_reason: None,
        error_message: None,
    };
    if !is_sse {
        if let Ok(v) = serde_json::from_slice::<Value>(&bytes) {
            if let Some(err) = v.get("error") {
                out.error_message = Some(
                    err.get("message")
                        .and_then(Value::as_str)
                        .unwrap_or(err.to_string().as_str())
                        .chars()
                        .take(200)
                        .collect(),
                );
                return out;
            }
            out.text = v
                .pointer("/choices/0/message/content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            out.finish_reason = v
                .pointer("/choices/0/finish_reason")
                .and_then(Value::as_str)
                .map(str::to_owned);
            for tc in v
                .pointer("/choices/0/message/tool_calls")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                out.tool_calls.push((
                    tc.get("id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned(),
                    tc.pointer("/function/name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned(),
                    tc.pointer("/function/arguments")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned(),
                ));
            }
            return out;
        }
        out.error_message = Some(String::from_utf8_lossy(&bytes).chars().take(200).collect());
        return out;
    }
    let mut decoder = super::stream::SseDecoder::default();
    let mut events = decoder.push(&bytes);
    events.extend(decoder.finish());
    let mut tool_parts: std::collections::BTreeMap<usize, (String, String, String)> =
        Default::default();
    for ev in events {
        if ev.data.trim() == "[DONE]" {
            continue;
        }
        let Ok(v) = serde_json::from_str::<Value>(&ev.data) else {
            continue;
        };
        if let Some(err) = v.get("error") {
            out.error_message = Some(
                err.get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("stream error")
                    .chars()
                    .take(200)
                    .collect(),
            );
            continue;
        }
        let c = &v["choices"][0];
        if let Some(t) = c.pointer("/delta/content").and_then(Value::as_str) {
            out.text.push_str(t);
        }
        if let Some(r) = c.get("finish_reason").and_then(Value::as_str) {
            out.finish_reason = Some(r.to_owned());
        }
        for tc in c
            .pointer("/delta/tool_calls")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
            let entry = tool_parts
                .entry(idx)
                .or_insert_with(|| (String::new(), String::new(), String::new()));
            if let Some(id) = tc
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                entry.0 = id.to_owned();
            }
            if let Some(n) = tc
                .pointer("/function/name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                entry.1 = n.to_owned();
            }
            if let Some(a) = tc.pointer("/function/arguments").and_then(Value::as_str) {
                entry.2.push_str(a);
            }
        }
    }
    out.tool_calls = tool_parts.into_values().collect();
    out
}

fn summarize_error(ans: &RawChatAnswer) -> String {
    if let Some(e) = &ans.error_message {
        return e.chars().take(160).collect();
    }
    format!("HTTP {} without usable output", ans.status)
}

fn toml_str(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

pub fn suggested_provider_toml(
    provider: &Provider,
    working: &[(String, String)],
    vision: &[String],
) -> String {
    let models = working
        .iter()
        .map(|(m, _)| toml_str(m))
        .collect::<Vec<_>>()
        .join(", ");
    let apis = working
        .iter()
        .map(|(m, a)| format!("{} = {}", toml_str(m), toml_str(a)))
        .collect::<Vec<_>>()
        .join(", ");
    let vision_str = vision
        .iter()
        .map(|v| toml_str(v))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "[[provider]]\nname = {}\nkind = \"copilot\"\nbase_url = {}\nmodels = [{}]\nmodel_apis = {{ {} }}\nvision_models = [{}]\nthinking_format = \"openai\"\n",
        toml_str(&provider.name),
        toml_str(if provider.base_url.trim().is_empty() {
            "auto"
        } else {
            provider.base_url.trim()
        }),
        models,
        apis,
        vision_str
    )
}

#[allow(clippy::too_many_arguments)]
async fn probe_cmd(
    config: Option<PathBuf>,
    model_args: Vec<String>,
    all_chat: bool,
    try_apis: bool,
    with_tools: bool,
    json_out: bool,
    emit_config: Option<PathBuf>,
    enable_policies: bool,
    state_dir: &Path,
) -> Result<(), String> {
    if model_args.is_empty() && !all_chat {
        return Err("probe sends real tiny requests; pass --model <id> (repeatable or comma-separated) or opt into --all-chat".to_owned());
    }
    let (provider, cred_path) = resolve_settings(config.as_deref(), state_dir, None, None);
    let http = reqwest::Client::new();
    let tokens = auth::TokenManager::default();
    let access = tokens
        .access_token(&http, &provider, &cred_path, false, None)
        .await?;
    let (catalog, _) = fetch_models(&http, &provider, &access).await?;
    if enable_policies {
        for m in catalog
            .iter()
            .filter(|m| m.policy_state.as_deref() == Some("unconfigured"))
        {
            let selected = model_args.is_empty() || model_args.contains(&m.id);
            if selected {
                let _ = enable_policy(&http, &provider, &access, &m.id).await;
            }
        }
    }
    let mut targets: Vec<String> = model_args.clone();
    if all_chat {
        for m in catalog.iter().filter(|m| is_chat_model(m)) {
            if !targets.contains(&m.id) {
                targets.push(m.id.clone());
            }
        }
    }
    targets.sort();
    targets.dedup();
    let mut outcomes = Vec::new();
    for chunk in targets.chunks(3) {
        let mut futs = Vec::new();
        for m in chunk {
            let http = &http;
            let tokens = &tokens;
            let provider = &provider;
            let cred_path = &cred_path;
            futs.push(async move {
                let outcome =
                    probe_one(http, tokens, cred_path, provider, m, try_apis, with_tools).await;
                tokio::time::sleep(Duration::from_millis(200)).await; // short gap between tiny probes to stay polite on seat rate limits
                outcome
            });
        }
        let results = futures::future::join_all(futs).await;
        outcomes.extend(results);
    }

    let working: Vec<(String, String)> = outcomes
        .iter()
        .filter_map(|o| o.working_api.as_ref().map(|a| (o.model.clone(), a.clone())))
        .collect();
    let vision: Vec<String> = working
        .iter()
        .filter(|(id, _)| {
            catalog
                .iter()
                .any(|m| m.id == *id && m.vision == Some(true))
        })
        .map(|(id, _)| id.clone())
        .collect();

    if json_out {
        println!("{}", serde_json::to_string_pretty(&json!({"results": outcomes, "model_apis": working, "policy": catalog.iter().map(|m| json!({"id": m.id, "state": m.policy_state})).collect::<Vec<_>>() })).map_err(|e| e.to_string())?);
    } else {
        for o in &outcomes {
            println!(
                "model={} api={} status={} latency_ms={} stream_ok={} tools_ok={} finish={} snippet={} error={}",
                o.model,
                o.working_api.as_deref().unwrap_or("-"),
                o.status,
                o.latency_ms,
                o.stream_ok,
                o.tool_calls_ok
                    .map(|b| b.to_string())
                    .unwrap_or_else(|| "-".to_owned()),
                o.finish_reason.as_deref().unwrap_or("-"),
                o.snippet.chars().take(60).collect::<String>(),
                o.error.as_deref().unwrap_or("")
            );
        }
        print_policy_states(&catalog);
    }
    if !working.is_empty() {
        let toml_block = suggested_provider_toml(&provider, &working, &vision);
        println!("\nReady-to-paste provider block:\n\n{toml_block}");
        if let Some(path) = emit_config {
            std::fs::write(&path, &toml_block)
                .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
            if !json_out {
                println!("Wrote suggested TOML block to {}", path.display());
            }
        }
    }
    Ok(())
}

async fn probe_one(
    http: &reqwest::Client,
    tokens: &auth::TokenManager,
    cred_path: &Path,
    provider: &Provider,
    model: &str,
    try_apis: bool,
    with_tools: bool,
) -> ProbeOutcome {
    let upstream_model = provider
        .rename
        .get(model)
        .cloned()
        .unwrap_or_else(|| model.to_owned());
    let configured = provider.model_api(&upstream_model).to_owned();
    let order = ["completions", "messages", "responses"];
    let mut apis_to_try = vec![configured.clone()];
    if try_apis {
        for a in order {
            if a != configured {
                apis_to_try.push(a.to_owned());
            }
        }
    }
    let mut tried = Vec::new();
    let mut last_ans: Option<RawChatAnswer> = None;
    let mut chosen: Option<String> = None;
    for api in apis_to_try {
        let ans = run_one_probe(
            http,
            tokens,
            cred_path,
            provider,
            model,
            Some(&api),
            false,
            true,
        )
        .await;
        let ok = (200..300).contains(&ans.status)
            && ans.error_message.is_none()
            && (!ans.text.is_empty() || !ans.tool_calls.is_empty());
        let status = ans.status;
        tried.push(format!("{api}:{status}"));
        let retryable_model_error = (400..500).contains(&status);
        last_ans = Some(ans);
        if ok {
            chosen = Some(api);
            break;
        }
        if !(try_apis && retryable_model_error) {
            break;
        }
    }
    let stream_ok = chosen.is_some();
    let status = last_ans.as_ref().map(|a| a.status).unwrap_or(0);
    let latency_ms = last_ans.as_ref().map(|a| a.latency_ms).unwrap_or(0);
    let mut error = last_ans
        .as_ref()
        .and_then(|a| a.error_message.clone())
        .or_else(|| {
            if chosen.is_none() {
                last_ans.as_ref().map(summarize_error)
            } else {
                None
            }
        });
    let snippet = last_ans
        .as_ref()
        .map(|a| a.text.clone())
        .unwrap_or_default();
    let finish = last_ans.as_ref().and_then(|a| a.finish_reason.clone());
    let tool_calls_ok = if let (Some(api), true) = (&chosen, with_tools) {
        let t_ans = run_one_probe(
            http,
            tokens,
            cred_path,
            provider,
            model,
            Some(api),
            true,
            true,
        )
        .await;
        let calls_valid = !t_ans.tool_calls.is_empty()
            && t_ans.tool_calls.iter().all(|(id, name, args)| {
                !id.is_empty() && !name.is_empty() && serde_json::from_str::<Value>(args).is_ok()
            });
        if !calls_valid {
            error = Some("basic probe ok; tool probe did not produce valid tool_calls".to_owned());
        }
        Some(calls_valid)
    } else {
        None
    };
    ProbeOutcome {
        model: model.to_owned(),
        working_api: chosen,
        tried_apis: tried,
        status,
        latency_ms,
        stream_ok,
        tool_calls_ok,
        finish_reason: finish,
        snippet,
        error,
    }
}
