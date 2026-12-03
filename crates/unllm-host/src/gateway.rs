use std::{
    net::Ipv4Addr,
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result};
use axum::{
    Json, Router,
    body::Body,
    extract::{DefaultBodyLimit, State, rejection::JsonRejection},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde_json::{Value, json};

use crate::fleet::{Fleet, Node, Target};

static REQUEST_ID: AtomicU64 = AtomicU64::new(0);

pub async fn serve(fleet: Fleet, port: u16) -> Result<()> {
    let listener = tokio::net::TcpListener::bind((Ipv4Addr::LOCALHOST, port)).await?;
    eprintln!("unllm listening on http://{}/v1", listener.local_addr()?);
    let app = Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(completions))
        .layer(DefaultBodyLimit::max(2 * 1024 * 1024))
        .with_state(fleet);
    axum::serve(listener, app).await?;
    Ok(())
}

async fn models(State(fleet): State<Fleet>) -> Json<Value> {
    let data: Vec<_> = fleet.targets().await.iter().map(|target| {
        json!({"id": target.id(), "object": "model", "created": 0, "owned_by": "unllm"})
    }).collect();
    Json(json!({"object":"list", "data":data}))
}

async fn completions(
    State(fleet): State<Fleet>,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    let Json(mut body) = match body {
        Ok(body) => body,
        Err(error) => return api_error(error.status(), &error.body_text()),
    };
    let Some(model) = body.get("model").and_then(Value::as_str) else {
        return api_error(StatusCode::BAD_REQUEST, "model must be a string");
    };
    let targets = fleet.targets().await;
    let Some(target) = targets.iter().find(|target| target.id() == model) else {
        return api_error(
            StatusCode::NOT_FOUND,
            "model is unavailable; see /v1/models",
        );
    };
    if matches!(target.node, Node::BareMetal(_)) {
        return local_completion(target, &body).await;
    }

    body["model"] = json!(target.model);
    let upstream = match target.node.proxy(&fleet.client, &body).await {
        Ok(response) => response,
        Err(error)
            if error
                .downcast_ref::<reqwest::Error>()
                .is_some_and(reqwest::Error::is_timeout) =>
        {
            return api_error(StatusCode::GATEWAY_TIMEOUT, "upstream timed out");
        }
        Err(error) => return api_error(StatusCode::BAD_GATEWAY, &error.to_string()),
    };
    let status = upstream.status();
    let content_type = upstream.headers().get(header::CONTENT_TYPE).cloned();
    let mut response = Response::new(Body::from_stream(upstream.bytes_stream()));
    *response.status_mut() = status;
    if let Some(content_type) = content_type {
        response
            .headers_mut()
            .insert(header::CONTENT_TYPE, content_type);
    }
    response
}

fn local_prompt(request: &Value) -> Result<String> {
    anyhow::ensure!(
        request
            .get("tools")
            .is_none_or(|tools| tools.is_null() || tools.as_array().is_some_and(Vec::is_empty)),
        "the bare-metal model supports text chat only; use an HTTP node for tool calls"
    );
    anyhow::ensure!(
        request
            .get("n")
            .is_none_or(|n| n.is_null() || n.as_u64() == Some(1)),
        "the bare-metal model supports only n=1"
    );
    let messages = request
        .get("messages")
        .and_then(Value::as_array)
        .context("messages must be an array")?;
    let mut lines = Vec::new();
    for message in messages {
        let role = message
            .get("role")
            .and_then(Value::as_str)
            .context("message is missing role")?;
        anyhow::ensure!(
            matches!(role, "system" | "user" | "assistant"),
            "unsupported message role"
        );
        let content = message
            .get("content")
            .and_then(Value::as_str)
            .context("message content must be text")?;
        lines.push(format!("{role}: {content}"));
    }
    let prompt = match messages.as_slice() {
        [message] if message["role"] == "user" => {
            message["content"].as_str().unwrap_or_default().to_owned()
        }
        _ => lines.join("\n"),
    };
    anyhow::ensure!(
        !prompt.trim().is_empty() && prompt.len() <= 1000,
        "local prompt must be 1–1000 UTF-8 bytes"
    );
    Ok(prompt)
}

async fn local_completion(target: &Target, request: &Value) -> Response {
    let Node::BareMetal(local) = &target.node else {
        return api_error(StatusCode::INTERNAL_SERVER_ERROR, "local model unavailable");
    };
    let prompt = match local_prompt(request) {
        Ok(prompt) => prompt,
        Err(error) => return api_error(StatusCode::BAD_REQUEST, &error.to_string()),
    };
    let limit = request
        .get("max_completion_tokens")
        .filter(|value| !value.is_null())
        .or_else(|| request.get("max_tokens").filter(|value| !value.is_null()));
    let max_tokens = match limit {
        None => 128,
        Some(value) => match value.as_u64() {
            Some(tokens @ 1..=8192) => tokens,
            _ => {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "max_tokens must be an integer from 1 to 8192",
                );
            }
        },
    };
    let turn = match local.complete(&prompt, max_tokens).await {
        Ok(turn) => turn,
        Err(error) if error.is::<tokio::time::error::Elapsed>() => {
            return api_error(StatusCode::GATEWAY_TIMEOUT, "bare-metal request timed out");
        }
        Err(error) => return api_error(StatusCode::BAD_GATEWAY, &error.to_string()),
    };
    let id = format!(
        "chatcmpl-unllm-{}",
        REQUEST_ID.fetch_add(1, Ordering::Relaxed)
    );
    let model = target.id();
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let reason = if turn.decode_tok == max_tokens {
        "length"
    } else {
        "stop"
    };
    let usage = json!({
        "prompt_tokens":turn.prefill_tok, "completion_tokens":turn.decode_tok,
        "total_tokens":turn.prefill_tok + turn.decode_tok
    });

    if request["stream"].as_bool() == Some(true) {
        let chunk = |choices: Value, usage: Value| {
            let data = json!({"id":id, "object":"chat.completion.chunk", "created":created, "model":model,
                "choices":choices, "usage":usage});
            format!("data: {data}\n\n")
        };
        let mut stream = chunk(
            json!([{"index":0,"delta":{"role":"assistant","content":turn.reply},"finish_reason":null}]),
            Value::Null,
        );
        stream.push_str(&chunk(
            json!([{"index":0,"delta":{},"finish_reason":reason}]),
            Value::Null,
        ));
        if request
            .pointer("/stream_options/include_usage")
            .and_then(Value::as_bool)
            == Some(true)
        {
            stream.push_str(&chunk(json!([]), usage));
        }
        stream.push_str("data: [DONE]\n\n");
        ([(header::CONTENT_TYPE, "text/event-stream")], stream).into_response()
    } else {
        Json(json!({
            "id":id, "object":"chat.completion", "created":created, "model":model,
            "choices":[{"index":0,"message":{"role":"assistant","content":turn.reply},"finish_reason":reason}],
            "usage":usage
        })).into_response()
    }
}

fn api_error(status: StatusCode, message: &str) -> Response {
    let category = if status.is_client_error() {
        "invalid_request_error"
    } else {
        "server_error"
    };
    (
        status,
        Json(json!({"error":{"message":message,"type":category}})),
    )
        .into_response()
}
