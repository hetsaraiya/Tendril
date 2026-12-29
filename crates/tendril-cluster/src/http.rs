//! The server's HTTP side: the dashboard, its control API (guarded by the
//! cluster token) and one OpenAI-compatible API in front of every engine.

use crate::pool::{ApiLease, LoadRequest, NeedsTrust, Pool, PoolChanged, Status};
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Multipart, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures::{Stream, StreamExt};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::Arc;
use tendril_engines::{Api, Task};

#[derive(Clone)]
pub struct AppState {
    pub pool: Arc<Pool>,
    /// What another machine runs to join (shown in the dashboard).
    pub join_command: String,
    pub client: reqwest::Client,
}

impl AppState {
    pub fn new(pool: Arc<Pool>, join_command: String) -> AppState {
        AppState {
            pool,
            join_command,
            client: reqwest::Client::builder()
                .no_proxy()
                .redirect(reqwest::redirect::Policy::none())
                .connect_timeout(std::time::Duration::from_secs(10))
                .build()
                .expect("http client"),
        }
    }
}

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/health", get(|| async { "ok" }))
        .route("/api/status", get(status))
        .route("/api/engines", get(engines))
        .route("/api/events", get(events))
        .route("/api/auth", get(check_auth))
        .route("/api/plan", post(plan_model))
        .route("/api/models", post(load_model))
        .route("/api/models/unload", post(unload_model))
        .route("/api/machines/remove", post(remove_machine))
        .route("/api/machines/detect", post(detect_engines))
        .route("/api/stop", post(stop_server))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/completions", post(completions))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/images/generations", post(images))
        .route("/v1/audio/transcriptions", post(transcriptions))
        .layer(DefaultBodyLimit::max(64 << 20))
        .with_state(state)
}

/// Only reachable over an admitted member's connection. Keep this a small
/// allowlist, so adding a coordinator API doesn't grant it to guests.
pub(crate) fn member_router(pool: Arc<Pool>) -> Router {
    Router::new()
        .route(
            "/",
            get(|| async {
                (
                    [
                        (header::CONTENT_TYPE, "text/html; charset=utf-8"),
                        (header::CACHE_CONTROL, "no-store"),
                    ],
                    include_str!("../web/index.html").replacen("<body>", "<body data-member>", 1),
                )
            }),
        )
        .route("/health", get(|| async { "ok" }))
        .route("/api/status", get(member_status))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/completions", post(completions))
        .route("/v1/embeddings", post(embeddings))
        .layer(DefaultBodyLimit::max(64 << 20))
        .with_state(AppState::new(pool, String::new()))
}

/// Never include commands, file paths, engine logs, addresses, tokens or
/// other members' public keys in the read-only view.
async fn member_status(State(s): State<AppState>) -> Json<Value> {
    let machines: Vec<_> = s
        .pool
        .machine_views()
        .into_iter()
        .map(|m| {
            json!({
                "name": m.name, "chip": m.chip, "backend": m.backend, "os": m.os,
                "cpu_cores": m.cpu_cores, "gpu_cores": m.gpu_cores, "local": m.local,
                "total_memory": m.total_memory, "usable_memory": m.usable_memory,
                "free_memory": m.free_memory, "connection": m.connection, "rtt_ms": m.rtt_ms,
                "roles": m.roles, "engines": [], "sent_bytes": m.sent_bytes, "received_bytes": m.received_bytes,
            })
        })
        .collect();
    let deployments: Vec<_> = s
        .pool
        .deployments()
        .iter()
        .map(|d| {
            let v = d.view();
            let stages: Vec<_> = v
                .plan
                .stages
                .iter()
                .map(|p| {
                    json!({
                        "machine": p.machine, "layers": p.layers, "backend": p.backend,
                        "weight_bytes": p.weight_bytes, "weight_pct": p.weight_pct,
                        "memory_needed": p.memory_needed, "memory_free": p.memory_free,
                        "serves_api": p.serves_api,
                    })
                })
                .collect();
            let roles: Vec<_> = v
                .roles
                .iter()
                .map(|r| {
                    json!({
                        "id": r.id, "machine_name": r.machine_name, "state": r.state,
                        "serves_api": r.serves_api, "done": r.done, "total": r.total,
                    })
                })
                .collect();
            json!({
                "id": v.id, "name": v.name, "engine": v.engine, "engine_name": v.engine_name,
                "task": v.task, "vision": v.vision, "status": v.status,
                "uptime_s": v.uptime_s, "requests": v.requests, "roles": roles,
                "plan": {"stages": stages, "context": v.plan.context,
                         "concurrency": v.plan.concurrency, "weight_bytes": v.plan.weight_bytes},
            })
        })
        .collect();
    Json(json!({
        "cluster": s.pool.name(), "member": true, "version": env!("CARGO_PKG_VERSION"),
        "participants": s.pool.participants(), "state": s.pool.state_word(),
        "machines": machines, "deployments": deployments, "engines": [], "events": [],
    }))
}

async fn index() -> impl IntoResponse {
    (
        [
            (header::CONTENT_TYPE, "text/html; charset=utf-8"),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        include_str!("../web/index.html"),
    )
}

fn err(status: StatusCode, kind: &str, msg: impl Into<String>) -> Response {
    (
        status,
        Json(json!({"error": {"message": msg.into(), "type": kind}})),
    )
        .into_response()
}

/// Control requests carry the cluster token: `Authorization: Bearer <token>`.
fn authorized(s: &AppState, headers: &HeaderMap) -> Result<(), Response> {
    let given = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .unwrap_or("");
    if !given.is_empty()
        && crate::token::normalize(given) == crate::token::normalize(s.pool.token())
    {
        Ok(())
    } else {
        Err(err(
            StatusCode::UNAUTHORIZED,
            "unauthorized",
            "this needs the cluster token (Authorization: Bearer <token>) — `tendril serve` prints it",
        ))
    }
}

fn load_request(body: Value) -> Result<LoadRequest, Response> {
    let r: LoadRequest = serde_json::from_value(body).map_err(|e| {
        err(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            e.to_string(),
        )
    })?;
    if r.model.trim().is_empty() || r.engine.trim().is_empty() {
        return Err(err(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "`engine` and `model` are required",
        ));
    }
    Ok(r)
}

async fn check_auth(State(s): State<AppState>, headers: HeaderMap) -> Response {
    match authorized(&s, &headers) {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(r) => r,
    }
}

/// `POST /api/plan`: what loading would do, before anything is downloaded.
async fn plan_model(
    State(s): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(r) = authorized(&s, &headers) {
        return r;
    }
    let req = match load_request(body) {
        Ok(r) => r,
        Err(r) => return r,
    };
    match s.pool.plan(&req).await {
        Ok(p) => Json(p).into_response(),
        Err(e) => err(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("{e:#}"),
        ),
    }
}

async fn load_model(
    State(s): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(r) = authorized(&s, &headers) {
        return r;
    }
    let req = match load_request(body) {
        Ok(r) => r,
        Err(r) => return r,
    };
    match s.pool.load(&req).await {
        Ok(name) => Json(json!({"loading": name})).into_response(),
        Err(e) if e.is::<PoolChanged>() => err(StatusCode::CONFLICT, "pool_changed", e.to_string()),
        Err(e) if e.is::<NeedsTrust>() => err(
            StatusCode::CONFLICT,
            "trusted_network_required",
            e.to_string(),
        ),
        Err(e) => err(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("{e:#}"),
        ),
    }
}

async fn unload_model(
    State(s): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(r) = authorized(&s, &headers) {
        return r;
    }
    let Some(name) = body["model"].as_str() else {
        return err(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "`model` is required",
        );
    };
    match s.pool.unload(name) {
        Ok(n) => Json(json!({"unloaded": n})).into_response(),
        Err(e) => err(StatusCode::NOT_FOUND, "not_found", format!("{e:#}")),
    }
}

async fn remove_machine(
    State(s): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(r) = authorized(&s, &headers) {
        return r;
    }
    let Some(id) = body["machine"].as_str() else {
        return err(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "`machine` is required",
        );
    };
    match s.pool.remove_machine(id) {
        Ok(n) => Json(json!({"removed": n})).into_response(),
        Err(e) => err(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("{e:#}"),
        ),
    }
}

/// `POST /api/machines/detect {"machine"?}`: look for engines again.
async fn detect_engines(
    State(s): State<AppState>,
    headers: HeaderMap,
    body: Option<Json<Value>>,
) -> Response {
    if let Err(r) = authorized(&s, &headers) {
        return r;
    }
    let m = body
        .as_ref()
        .and_then(|b| b["machine"].as_str().map(String::from));
    s.pool.redetect(m.as_deref());
    StatusCode::ACCEPTED.into_response()
}

async fn stop_server(State(s): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(r) = authorized(&s, &headers) {
        return r;
    }
    s.pool.request_stop();
    Json(json!({"stopping": true})).into_response()
}

fn engine_catalog() -> Vec<tendril_engines::EngineInfo> {
    tendril_engines::all().iter().map(|e| e.info()).collect()
}

async fn status(State(s): State<AppState>) -> Response {
    let (context, concurrency) = s.pool.default_workload();
    let deployments: Vec<Value> = s
        .pool
        .deployments()
        .iter()
        .map(|d| serde_json::to_value(d.view()).unwrap_or_default())
        .collect();
    Json(json!({
        "cluster": s.pool.name(),
        "version": env!("CARGO_PKG_VERSION"),
        "pool_version": s.pool.version(),
        "default_context": context,
        "default_concurrency": concurrency,
        "participants": s.pool.participants(),
        "state": s.pool.state_word(),
        "machines": s.pool.machine_views(),
        "deployments": deployments,
        "engines": engine_catalog(),
        "events": s.pool.history(),
        "join": s.join_command,
    }))
    .into_response()
}

/// `GET /api/engines`: every engine and, per machine, whether it is ready.
async fn engines(State(s): State<AppState>) -> Response {
    let machines = s.pool.machine_views();
    let out: Vec<Value> = engine_catalog()
        .into_iter()
        .map(|info| {
            let per: Vec<Value> = machines
                .iter()
                .map(|m| {
                    let d = m.engines.iter().find(|d| d.engine == info.id);
                    json!({"machine": m.name, "key": m.key, "detection": d})
                })
                .collect();
            json!({"info": info, "machines": per})
        })
        .collect();
    Json(out).into_response()
}

async fn events(
    State(s): State<AppState>,
) -> Sse<impl Stream<Item = Result<SseEvent, Infallible>>> {
    let mut rx = s.pool.subscribe();
    let stream = async_stream::stream! {
        loop {
            match rx.recv().await {
                Ok(e) => yield Ok(SseEvent::default().data(serde_json::to_string(&e).unwrap_or_default())),
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(_) => break,
            }
        }
    };
    Sse::new(stream).keep_alive(KeepAlive::default())
}

async fn models(State(s): State<AppState>) -> Json<Value> {
    let data: Vec<Value> = s
        .pool
        .deployments()
        .iter()
        .map(|d| {
            json!({
                "id": d.name,
                "object": "model",
                "owned_by": d.engine.info().id,
                "created": 0,
                "task": d.model.task,
                "vision": d.model.vision,
                "ready": d.status() == Status::Ready,
            })
        })
        .collect();
    Json(json!({"object": "list", "data": data}))
}

/// The deployment and its local API port, or the error to send.
fn route(
    s: &AppState,
    model: Option<&str>,
    task: Task,
    cache_key: Option<&str>,
) -> Result<(Arc<crate::pool::Deployment>, ApiLease), Response> {
    let d = s
        .pool
        .target(model, task)
        .map_err(|m| err(StatusCode::NOT_FOUND, "model_not_found", m))?;
    match d.acquire_api(cache_key) {
        Some(p) => Ok((d, p)),
        None => Err(err(
            StatusCode::SERVICE_UNAVAILABLE,
            "not_ready",
            match d.status() {
                Status::Failed => format!("{} failed to load — see the dashboard", d.name),
                _ => format!("{} is still loading", d.name),
            },
        )),
    }
}

/// Forward a JSON request to an OpenAI-compatible engine, streaming the
/// answer back as it comes.
async fn forward(s: &AppState, lease: ApiLease, path: &str, body: Value) -> Response {
    let port = lease.port;
    let url = format!("http://127.0.0.1:{port}{path}");
    let r = match s.client.post(&url).json(&body).send().await {
        Ok(r) => r,
        Err(e) => {
            return err(
                StatusCode::BAD_GATEWAY,
                "engine_unreachable",
                format!("the engine didn't answer: {e}"),
            )
        }
    };
    let status = StatusCode::from_u16(r.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let ctype = r
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_string();
    let mut resp = Response::new(Body::from_stream(async_stream::stream! {
        // Hold the load reservation until the response body completes or is dropped.
        let _lease = lease;
        let mut stream = r.bytes_stream();
        while let Some(chunk) = stream.next().await {
            yield chunk;
        }
    }));
    *resp.status_mut() = status;
    if let Ok(v) = ctype.parse() {
        resp.headers_mut().insert(header::CONTENT_TYPE, v);
    }
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, "no-cache".parse().unwrap());
    resp
}

async fn passthrough(s: AppState, path: &str, task: Task, mut body: Value) -> Response {
    if !body.is_object() {
        return err(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "expected a JSON object",
        );
    }
    if s.pool.participants().is_some() && !inline_media(&body) {
        return err(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "shared models accept inline media only. Send an image as a base64 data URL",
        );
    }
    let cache_key = if body["cache_prompt"].as_bool() == Some(false) {
        None
    } else {
        body["prompt_cache_key"].as_str()
    };
    let (d, lease) = match route(&s, body["model"].as_str(), task, cache_key) {
        Ok(x) => x,
        Err(r) => return r,
    };
    if d.engine.api() != Api::OpenAi {
        return err(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("{} ({}) doesn't serve {path}", d.name, d.engine.info().name),
        );
    }
    // The hint is for Tendril's router. llama.cpp verifies the actual
    // prompt prefix independently. Preserve other engines' API fields.
    if d.model.engine == tendril_engines::engines::llamacpp::ID {
        if let Some(fields) = body.as_object_mut() {
            fields.remove("prompt_cache_key");
        }
    }
    body["model"] = json!(d.model.served_name);
    forward(&s, lease, path, body).await
}

// Don't ask the coordinator's engine to fetch arbitrary remote or file URLs.
fn inline_media(value: &Value) -> bool {
    match value {
        Value::Array(items) => items.iter().all(inline_media),
        Value::Object(fields) => fields.iter().all(|(k, v)| match k.as_str() {
            "image_url" | "audio_url" | "video_url" | "input_image" => v
                .as_str()
                .or_else(|| v.get("url")?.as_str())
                .is_some_and(|u| u.starts_with("data:") && u.contains(";base64,")),
            _ => inline_media(v),
        }),
        _ => true,
    }
}

async fn chat(State(s): State<AppState>, Json(body): Json<Value>) -> Response {
    passthrough(s, "/v1/chat/completions", Task::Chat, body).await
}

async fn completions(State(s): State<AppState>, Json(body): Json<Value>) -> Response {
    passthrough(s, "/v1/completions", Task::Chat, body).await
}

async fn embeddings(State(s): State<AppState>, Json(body): Json<Value>) -> Response {
    passthrough(s, "/v1/embeddings", Task::Chat, body).await
}

async fn images(State(s): State<AppState>, Json(mut body): Json<Value>) -> Response {
    let (d, lease) = match route(&s, body["model"].as_str(), Task::ImageGeneration, None) {
        Ok(x) => x,
        Err(r) => return r,
    };
    if d.model.task != Task::ImageGeneration {
        return err(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("{} doesn't generate images", d.name),
        );
    }
    match d.engine.api() {
        Api::OpenAi => {
            body["model"] = json!(d.model.served_name);
            body.as_object_mut().map(|o| o.remove("negative_prompt"));
            forward(&s, lease, "/v1/images/generations", body).await
        }
        Api::Native => {
            let base = format!("http://127.0.0.1:{}", lease.port);
            match d.engine.images(&s.client, &base, &d.model, body).await {
                Ok(v) => Json(v).into_response(),
                Err(e) => err(StatusCode::BAD_GATEWAY, "engine_error", format!("{e:#}")),
            }
        }
    }
}

/// `POST /v1/audio/transcriptions` (multipart: `file`, `model`, …).
async fn transcriptions(State(s): State<AppState>, mut mp: Multipart) -> Response {
    let mut audio = None;
    let mut fields = serde_json::Map::new();
    loop {
        match mp.next_field().await {
            Ok(Some(f)) => {
                let name = f.name().unwrap_or("").to_string();
                if name == "file" {
                    let fname = f.file_name().unwrap_or("audio.wav").to_string();
                    match f.bytes().await {
                        Ok(b) => audio = Some((b.to_vec(), fname)),
                        Err(e) => {
                            return err(
                                StatusCode::BAD_REQUEST,
                                "invalid_request_error",
                                e.to_string(),
                            )
                        }
                    }
                } else if let Ok(t) = f.text().await {
                    fields.insert(name, json!(t));
                }
            }
            Ok(None) => break,
            Err(e) => {
                return err(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    e.to_string(),
                )
            }
        }
    }
    let Some((audio, fname)) = audio else {
        return err(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "`file` is required",
        );
    };
    let model = fields
        .get("model")
        .and_then(|v| v.as_str())
        .map(String::from);
    let (d, lease) = match route(&s, model.as_deref(), Task::Transcription, None) {
        Ok(x) => x,
        Err(r) => return r,
    };
    if d.model.task != Task::Transcription {
        return err(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("{} doesn't transcribe audio", d.name),
        );
    }
    let base = format!("http://127.0.0.1:{}", lease.port);
    match d
        .engine
        .transcribe(
            &s.client,
            &base,
            &d.model,
            audio,
            fname,
            Value::Object(fields),
        )
        .await
    {
        Ok(v) => Json(v).into_response(),
        Err(e) => err(StatusCode::BAD_GATEWAY, "engine_error", format!("{e:#}")),
    }
}
