use crate::config::{Provider, Snapshot};
use crate::db::{self, Class, NewUsage};
use crate::marks::ProbeOutcome;
use crate::App;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const SWEEP_SECONDS: u64 = 1;
pub const PROBE_TIMEOUT_SECONDS: u64 = 60;

pub async fn sweeper(app: Arc<App>) {
    let mut tick = tokio::time::interval(Duration::from_secs(SWEEP_SECONDS));
    loop {
        tick.tick().await;
        tokio::spawn(sweep(app.clone()));
    }
}

pub async fn sweep(app: Arc<App>) -> usize {
    let began = app.clock.now();
    let snap = app.cfg.snapshot();
    let due = app.marks.claim_probes(began, |route| probe_target(&snap, route));
    let probes: Vec<_> = due.into_iter().map(|(route, target)| tokio::spawn(probe(app.clone(), route, target))).collect();
    let started = probes.len();
    for probe in probes {
        let _ = probe.await;
    }
    started
}

#[derive(Clone)]
struct ProbeTarget {
    provider: Provider,
    key: String,
    name: String,
    model: String,
}

fn probe_target(snap: &Snapshot, route: &str) -> Option<ProbeTarget> {
    let (provider_name, model) = route.split_once('/')?;
    let provider = snap.cfg.providers.iter().find(|p| p.name == provider_name)?;
    if provider.is_copilot() {
        return None;
    }
    let (_, upstream) = provider.model(model)?;
    let key = snap.keys.get(provider_name)?.clone();
    Some(ProbeTarget { provider: provider.clone(), key, name: model.to_owned(), model: upstream })
}

fn exhausted(status: u16) -> bool {
    matches!(status, 429 | 402)
}

async fn probe(app: Arc<App>, route: String, target: ProbeTarget) {
    let started = Instant::now();
    let url = format!("{}/chat/completions", target.provider.base_url);
    let body = serde_json::json!({"model": target.model, "messages": [{"role": "user", "content": "ping"}], "max_tokens": 1, "stream": false});
    let request = async {
        let response = app.http.post(&url).bearer_auth(&target.key).json(&body).send().await?;
        let status = response.status().as_u16();
        response.bytes().await?;
        Ok::<u16, reqwest::Error>(status)
    };
    let (outcome, status, failure) = match tokio::time::timeout(Duration::from_secs(PROBE_TIMEOUT_SECONDS), request).await {
        Ok(Ok(status)) => (if exhausted(status) { ProbeOutcome::Exhausted } else { ProbeOutcome::Answered }, status, None),
        Ok(Err(e)) => (ProbeOutcome::NoAnswer, 0, Some(e.without_url().to_string())),
        Err(_) => (ProbeOutcome::NoAnswer, 0, Some(format!("no answer within {PROBE_TIMEOUT_SECONDS} s"))),
    };
    app.marks.probe_finished(&route, outcome, app.clock.now());
    let note = match outcome {
        ProbeOutcome::Answered => "probe: answered",
        ProbeOutcome::Exhausted => "probe: exhausted",
        ProbeOutcome::NoAnswer => "probe: no answer",
    };
    let class = match outcome {
        ProbeOutcome::Answered => Class::Succeeded,
        ProbeOutcome::Exhausted => Class::Quota,
        ProbeOutcome::NoAnswer => Class::Transport,
    };
    let latency_ms = started.elapsed().as_millis() as i64;
    tracing::info!("probe route={} status={} class={} note={} latency_ms={} failure={}", route, status, class.name(), note, latency_ms, failure.unwrap_or_default());
    let row = NewUsage {
        token_id: String::new(),
        task_id: String::new(),
        project: String::new(),
        bot: String::new(),
        requested_model: route,
        provider: target.provider.name,
        model: target.name,
        path: "probe".to_owned(),
        stream: false,
        status,
        class,
        usage: Default::default(),
        usage_source: "none".to_owned(),
        note: Some(note.to_owned()),
        first_byte_ms: None,
        longest_silence_ms: None,
        latency_ms,
        moves: Vec::new(),
    };
    let db = app.db.clone();
    let _ = tokio::task::spawn_blocking(move || db::insert_usage(&db, &row)).await;
}
