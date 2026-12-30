//! `POST /v1/search`: the web search `web_search` reaches through the gateway.
//!
//! The provider's key stays here, in the gateway's configuration, exactly as a model
//! provider's does. A request carries the round's task-bound token; the gateway checks it as
//! the proxy does, then calls Tavily or Brave and answers the same shape every time:
//! `{"provider": "tavily", "query": "...", "results": [{"title", "url", "snippet"}]}`.
//!
//! A gateway configured without a search key answers `503` with `search is not configured`
//! instead of failing: search is optional, and a model round without it still runs.

use crate::config::SearchProvider;
use crate::db;
use crate::{App, error_json};
use axum::Json;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Duration;

/// One search request's timeout, the same 20 s `web_fetch` uses.
const SEARCH_TIMEOUT: Duration = Duration::from_secs(20);
const DEFAULT_RESULTS: usize = 5;
const MAX_RESULTS: usize = 20;
const ERROR_CHARS: usize = 300;
const TAVILY_BASE: &str = "https://api.tavily.com";
const BRAVE_BASE: &str = "https://api.search.brave.com";

#[derive(Debug, Clone, Deserialize)]
pub struct SearchRequest {
    pub query: String,
    #[serde(default)]
    pub max_results: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Hit {
    title: String,
    url: String,
    snippet: String,
}

/// The endpoint: authenticated, configured, then one provider call.
pub async fn search(State(app): State<Arc<App>>, headers: HeaderMap, Json(request): Json<SearchRequest>) -> Response {
    let Some(token_plain) = crate::proxy::bearer(&headers) else {
        return error_json(StatusCode::UNAUTHORIZED, "missing bearer token");
    };
    let db = app.db.clone();
    let lookup = tokio::task::spawn_blocking(move || db::lookup_token(&db, &token_plain)).await;
    let Ok(Ok(Some(_token))) = lookup else {
        tracing::warn!("search status=401 reason=token unknown, revoked or expired");
        return error_json(StatusCode::UNAUTHORIZED, "token is unknown, revoked or expired");
    };
    // One configuration snapshot: the search key and provider follow the same reload the
    // providers do.
    let snap = app.cfg.snapshot();
    let Some(key) = snap.search.key.clone() else {
        return error_json(StatusCode::SERVICE_UNAVAILABLE, "search is not configured");
    };
    let query = request.query.trim().to_owned();
    if query.is_empty() {
        return error_json(StatusCode::BAD_REQUEST, "\"query\" is required");
    }
    let max_results = request.max_results.unwrap_or(DEFAULT_RESULTS).clamp(1, MAX_RESULTS);
    let provider = snap.search.provider;
    let hits = match provider {
        SearchProvider::Tavily => tavily(&app.http, TAVILY_BASE, &key, &query, max_results).await,
        SearchProvider::Brave => brave(&app.http, BRAVE_BASE, &key, &query, max_results).await,
    };
    match hits {
        Ok(hits) => {
            let results: Vec<Value> = hits.iter().map(|h| json!({"title": h.title, "url": h.url, "snippet": h.snippet})).collect();
            (StatusCode::OK, Json(json!({"provider": provider.name(), "query": query, "results": results}))).into_response()
        }
        Err(e) => {
            tracing::warn!("search provider {} failed: {e:#}", provider.name());
            error_json(StatusCode::BAD_GATEWAY, &format!("search provider {} failed: {e:#}", provider.name()))
        }
    }
}

fn clip(s: &str, max: usize) -> String {
    s.chars().take(max).collect()
}

/// One provider answer as a JSON value, or the status and the start of its body.
async fn provider_json(response: reqwest::Response, provider: &str) -> anyhow::Result<Value> {
    let status = response.status();
    let body = response.text().await?;
    if !status.is_success() {
        anyhow::bail!("{provider} answered {status}: {}", clip(&body, ERROR_CHARS));
    }
    serde_json::from_str(&body).map_err(|e| anyhow::anyhow!("{provider} answer is not JSON: {e}"))
}

/// Tavily's results: `{"results": [{"title", "url", "content"}]}`.
fn tavily_hits(value: &Value) -> Vec<Hit> {
    value
        .get("results")
        .and_then(Value::as_array)
        .map(|rows| {
            rows.iter()
                .filter_map(|r| {
                    let url = r.get("url").and_then(Value::as_str).unwrap_or("").trim().to_owned();
                    (!url.is_empty()).then(|| Hit {
                        title: r.get("title").and_then(Value::as_str).unwrap_or("").trim().to_owned(),
                        url,
                        snippet: r.get("content").and_then(Value::as_str).unwrap_or("").trim().to_owned(),
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Brave's results: `{"web": {"results": [{"title", "url", "description"}]}}`.
fn brave_hits(value: &Value) -> Vec<Hit> {
    value
        .get("web")
        .and_then(|w| w.get("results"))
        .and_then(Value::as_array)
        .map(|rows| {
            rows.iter()
                .filter_map(|r| {
                    let url = r.get("url").and_then(Value::as_str).unwrap_or("").trim().to_owned();
                    (!url.is_empty()).then(|| Hit {
                        title: r.get("title").and_then(Value::as_str).unwrap_or("").trim().to_owned(),
                        url,
                        snippet: r.get("description").and_then(Value::as_str).unwrap_or("").trim().to_owned(),
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

async fn tavily(http: &reqwest::Client, base: &str, key: &str, query: &str, max_results: usize) -> anyhow::Result<Vec<Hit>> {
    let url = format!("{}/search", base.trim_end_matches('/'));
    let response = http
        .post(&url)
        .timeout(SEARCH_TIMEOUT)
        .json(&json!({
            "api_key": key,
            "query": query,
            "max_results": max_results,
            "search_depth": "basic",
            "include_answer": false
        }))
        .send()
        .await
        .map_err(|e| anyhow::anyhow!("Tavily at {url} is not reachable: {e}"))?;
    Ok(tavily_hits(&provider_json(response, "Tavily").await?))
}

async fn brave(http: &reqwest::Client, base: &str, key: &str, query: &str, max_results: usize) -> anyhow::Result<Vec<Hit>> {
    let url = format!("{}/res/v1/web/search", base.trim_end_matches('/'));
    let count = max_results.to_string();
    let response = http
        .get(&url)
        .timeout(SEARCH_TIMEOUT)
        .header("X-Subscription-Token", key)
        .header(header::ACCEPT, "application/json")
        .query(&[("q", query), ("count", count.as_str())])
        .send()
        .await
        .map_err(|e| anyhow::anyhow!("Brave at {url} is not reachable: {e}"))?;
    Ok(brave_hits(&provider_json(response, "Brave").await?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::{get, post};

    async fn fake_provider(app: axum::Router) -> String {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn the_tavily_call_sends_the_key_and_query_and_reads_the_http_answer() {
        let app = axum::Router::new().route(
            "/search",
            post(|Json(request): Json<Value>| async move {
                assert_eq!(request["api_key"], "search-key", "the provider key travels in the body");
                assert_eq!(request["query"], "rust");
                assert_eq!(request["max_results"], 3);
                Json(json!({"results": [
                    {"title": "Rust", "url": "https://rust-lang.org", "content": "A language."}
                ]}))
            }),
        );
        let base = fake_provider(app).await;
        let hits = tavily(&reqwest::Client::new(), &base, "search-key", "rust", 3).await.unwrap();
        assert_eq!(hits, vec![Hit { title: "Rust".into(), url: "https://rust-lang.org".into(), snippet: "A language.".into() }]);
    }

    #[tokio::test]
    async fn the_brave_call_presents_its_subscription_token_and_reads_web_results() {
        let app = axum::Router::new().route(
            "/res/v1/web/search",
            get(|headers: HeaderMap| async move {
                assert_eq!(headers.get("x-subscription-token").and_then(|v| v.to_str().ok()), Some("brave-key"));
                Json(json!({"web": {"results": [
                    {"title": "Docs", "url": "https://docs.rs", "description": "The docs."}
                ]}}))
            }),
        );
        let base = fake_provider(app).await;
        let hits = brave(&reqwest::Client::new(), &base, "brave-key", "docs", 1).await.unwrap();
        assert_eq!(hits, vec![Hit { title: "Docs".into(), url: "https://docs.rs".into(), snippet: "The docs.".into() }]);
    }

    #[test]
    fn tavily_results_carry_title_url_and_snippet() {
        let v = json!({"results": [
            {"title": "Rust", "url": "https://rust-lang.org", "content": "A language."},
            {"title": "no url", "content": "dropped"},
            {"title": "Docs", "url": "https://docs.rs", "content": "The docs."}
        ]});
        assert_eq!(
            tavily_hits(&v),
            vec![
                Hit { title: "Rust".into(), url: "https://rust-lang.org".into(), snippet: "A language.".into() },
                Hit { title: "Docs".into(), url: "https://docs.rs".into(), snippet: "The docs.".into() },
            ]
        );
    }

    #[test]
    fn brave_results_come_from_web_results_and_use_description() {
        let v = json!({"web": {"results": [
            {"title": "Rust", "url": "https://rust-lang.org", "description": "A language."}
        ]}});
        assert_eq!(brave_hits(&v), vec![Hit { title: "Rust".into(), url: "https://rust-lang.org".into(), snippet: "A language.".into() }]);
        assert!(tavily_hits(&json!({"error": "no results"})).is_empty());
    }

    #[test]
    fn an_absent_search_section_is_tavily_with_no_key() {
        let cfg: crate::config::Config = toml::from_str("listen_proxy = \"127.0.0.1:8793\"\nlisten_admin = \"127.0.0.1:8794\"\n[[provider]]\nname = \"p\"\nbase_url = \"https://example.invalid/v1\"\napi_key = \"k\"\nmodels = [\"m\"]\n").unwrap();
        assert_eq!(cfg.search.settings(), crate::config::SearchSettings { provider: SearchProvider::Tavily, key: None });
    }

    #[test]
    fn a_search_section_names_brave_or_tavily_and_its_inline_key() {
        let cfg: crate::config::Config = toml::from_str("listen_proxy = \"127.0.0.1:8793\"\nlisten_admin = \"127.0.0.1:8794\"\n[[provider]]\nname = \"p\"\nbase_url = \"https://example.invalid/v1\"\napi_key = \"k\"\nmodels = [\"m\"]\n[search]\nprovider = \"brave\"\napi_key = \"search-key\"\n").unwrap();
        assert_eq!(cfg.search.settings(), crate::config::SearchSettings { provider: SearchProvider::Brave, key: Some("search-key".into()) });
    }
}
