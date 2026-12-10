//! Anthropic Messages API (`/v1/messages`) adapter for Claude Code and Anthropic SDK clients.

use crate::engine::{self, Event};
use crate::{
    arg_to_json, decode_b64, disarm_control_tags, error, json_resp, neutralize_specials,
    parse_json_object_ordered, sampler, tojson_serde, App, Body, IMAGE_MARK,
};
use bytes::Bytes;
use http_body_util::{BodyExt, StreamBody};
use hyper::body::{Frame, Incoming};
use hyper::{Request, Response, StatusCode};
use serde_json::{json, Value};
use shadowzero_model::chat::{parse_tool_calls, Effort, Message, Options, Role, ToolCall};
use std::convert::Infallible;
use std::sync::Arc;

fn extract_text_blocks(v: &Value) -> Result<String, String> {
    match v {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(neutralize_specials(s)),
        Value::Array(parts) => {
            let mut out = String::new();
            for p in parts {
                match p.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        if !out.is_empty() {
                            out.push('\n');
                        }
                        out.push_str(&neutralize_specials(
                            p.get("text").and_then(Value::as_str).unwrap_or(""),
                        ));
                    }
                    Some(other) => {
                        return Err(format!("unsupported block type in text field: {other:?}"))
                    }
                    None => {}
                }
            }
            Ok(out)
        }
        _ => Err("text field must be a string or an array of blocks".into()),
    }
}

fn decode_image_block(p: &Value) -> Result<Vec<u8>, String> {
    let src = p
        .get("source")
        .ok_or("image block must have a \"source\" object")?;
    let stype = src.get("type").and_then(Value::as_str).unwrap_or("");
    if stype != "base64" {
        return Err(format!("unsupported image source type {stype:?} (base64 only)"));
    }
    let data = src
        .get("data")
        .and_then(Value::as_str)
        .ok_or("base64 image source must include \"data\"")?;
    decode_b64(data)
}

fn value_pairs(v: &Value) -> Result<Vec<(String, String)>, String> {
    let pairs: Vec<(String, Value)> = match v {
        Value::String(s) if !s.trim().is_empty() => parse_json_object_ordered(s)?,
        Value::Object(map) => map.iter().map(|(k, val)| (k.clone(), val.clone())).collect(),
        _ => Vec::new(),
    };
    Ok(pairs
        .into_iter()
        .map(|(k, val)| {
            let s = match val {
                Value::String(s) => neutralize_specials(&s),
                other => neutralize_specials(&tojson_serde(&other)),
            };
            (k, s)
        })
        .collect())
}

/// Parses an Anthropic `/v1/messages` JSON body into engine messages, options, max_tokens, stream flag, images, and normalized tool schemas.
#[allow(clippy::type_complexity)]
pub fn parse_anthropic(
    body: &Value,
) -> Result<(Vec<Message>, Options, usize, bool, Vec<Vec<u8>>, Vec<Value>), String> {
    let mut opts = Options::default();
    let mut norm_tools = Vec::new();
    if let Some(tools_val) = body.get("tools") {
        let arr = tools_val.as_array().ok_or("\"tools\" must be an array")?;
        for t in arr {
            let fn_obj = t.get("function").unwrap_or(t);
            let name = fn_obj
                .get("name")
                .and_then(Value::as_str)
                .ok_or("each tool definition must have a \"name\"")?;
            let desc = fn_obj
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("");
            let params = fn_obj
                .get("input_schema")
                .or_else(|| fn_obj.get("parameters"))
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            let nt = json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": params,
                }
            });
            opts.tools.push(tojson_serde(&nt));
            norm_tools.push(nt);
        }
    }

    let mut out = Vec::new();
    let mut images = Vec::new();

    if let Some(sys) = body.get("system").filter(|v| !v.is_null()) {
        let txt = match sys {
            Value::String(s) => neutralize_specials(s),
            Value::Array(parts) => parts
                .iter()
                .filter_map(|p| {
                    if p.get("type").and_then(Value::as_str) == Some("text") {
                        Some(neutralize_specials(
                            p.get("text").and_then(Value::as_str).unwrap_or(""),
                        ))
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>()
                .join("\n\n"),
            _ => return Err("\"system\" must be a string or an array of text blocks".into()),
        };
        if !txt.trim().is_empty() {
            out.push(Message::new(Role::System, &txt));
        }
    }

    let msgs = body
        .get("messages")
        .and_then(Value::as_array)
        .ok_or("\"messages\" must be an array")?;
    for m in msgs {
        let role_str = m.get("role").and_then(Value::as_str).unwrap_or("");
        match role_str {
            "assistant" => {
                let mut text = String::new();
                let mut reasoning = String::new();
                let mut tool_calls = Vec::new();
                match m.get("content").unwrap_or(&Value::Null) {
                    Value::String(s) => text = neutralize_specials(s),
                    Value::Null => {}
                    Value::Array(parts) => {
                        for p in parts {
                            match p.get("type").and_then(Value::as_str) {
                                Some("text") => {
                                    text.push_str(&neutralize_specials(
                                        p.get("text").and_then(Value::as_str).unwrap_or(""),
                                    ));
                                }
                                Some("thinking") => {
                                    reasoning.push_str(&neutralize_specials(
                                        p.get("thinking").and_then(Value::as_str).unwrap_or(""),
                                    ));
                                }
                                Some("redacted_thinking") => {}
                                Some("tool_use") => {
                                    let name = p
                                        .get("name")
                                        .and_then(Value::as_str)
                                        .ok_or("tool_use block must have \"name\"")?
                                        .to_string();
                                    let arguments =
                                        value_pairs(p.get("input").unwrap_or(&Value::Null))?;
                                    tool_calls.push(ToolCall { name, arguments });
                                }
                                other => {
                                    return Err(format!(
                                        "unsupported assistant content block {other:?}"
                                    ))
                                }
                            }
                        }
                    }
                    _ => return Err("assistant content must be a string or an array".into()),
                }
                let mut msg = Message::new(Role::Assistant, &text);
                if !reasoning.is_empty() {
                    msg.reasoning = Some(reasoning);
                }
                msg.tool_calls = tool_calls;
                out.push(msg);
            }
            "user" => match m.get("content").unwrap_or(&Value::Null) {
                Value::String(s) => {
                    let clean = disarm_control_tags(Role::User, neutralize_specials(s));
                    out.push(Message::new(Role::User, &clean));
                }
                Value::Null => out.push(Message::new(Role::User, "")),
                Value::Array(parts) => {
                    let mut user_text = String::new();
                    let mut saw_tool_result = false;
                    for p in parts {
                        match p.get("type").and_then(Value::as_str) {
                            Some("tool_result") => {
                                saw_tool_result = true;
                                let raw = extract_text_blocks(p.get("content").unwrap_or(&Value::Null))?;
                                let is_err = p
                                    .get("is_error")
                                    .and_then(Value::as_bool)
                                    .unwrap_or(false);
                                let body_str = if is_err && !raw.starts_with("Error:") {
                                    format!("Error: {raw}")
                                } else {
                                    raw
                                };
                                let clean = disarm_control_tags(Role::Tool, body_str);
                                out.push(Message::new(Role::Tool, &clean));
                            }
                            Some("text") => {
                                user_text.push_str(&neutralize_specials(
                                    p.get("text").and_then(Value::as_str).unwrap_or(""),
                                ));
                            }
                            Some("image") => {
                                images.push(decode_image_block(p)?);
                                user_text.push_str(IMAGE_MARK);
                            }
                            other => {
                                return Err(format!("unsupported user content block {other:?}"))
                            }
                        }
                    }
                    if !saw_tool_result || !user_text.is_empty() {
                        let clean = disarm_control_tags(Role::User, user_text);
                        out.push(Message::new(Role::User, &clean));
                    }
                }
                _ => return Err("user content must be a string or an array".into()),
            },
            other => return Err(format!("unsupported Anthropic role {other:?}")),
        }
    }

    if let Some(thinking) = body.get("thinking") {
        match thinking.get("type").and_then(Value::as_str) {
            Some("enabled") | Some("adaptive") => {
                opts.thinking = Some(true);
                if let Some(b) = thinking.get("budget_tokens").and_then(Value::as_u64) {
                    opts.effort = if b <= 1500 {
                        Effort::Low
                    } else if b <= 5000 {
                        Effort::Medium
                    } else if b <= 12000 {
                        Effort::High
                    } else {
                        Effort::XHigh
                    };
                }
            }
            Some("disabled") => {
                opts.thinking = Some(false);
            }
            _ => {}
        }
    }

    let max_tokens = body.get("max_tokens").and_then(Value::as_u64).unwrap_or(0) as usize;
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    Ok((out, opts, max_tokens, stream, images, norm_tools))
}

fn anthropic_sampling(body: &Value) -> sampler::Sampling {
    let f = |k: &str| body.get(k).and_then(Value::as_f64).map(|v| v as f32);
    sampler::Sampling {
        temperature: f("temperature"),
        top_k: body.get("top_k").and_then(Value::as_u64).map(|v| v as usize),
        top_p: f("top_p"),
        min_p: f("min_p"),
        repeat_penalty: None,
        presence_penalty: None,
        frequency_penalty: None,
        seed: body.get("seed").and_then(Value::as_u64),
    }
}

fn tool_input_value(tc: &ToolCall, tools: &[Value]) -> Value {
    let mut map = serde_json::Map::with_capacity(tc.arguments.len());
    let tools_vec = if tools.is_empty() {
        None
    } else {
        Some(tools.to_vec())
    };
    for (k, v) in &tc.arguments {
        map.insert(k.clone(), arg_to_json(tools_vec.as_ref(), &tc.name, k, v));
    }
    Value::Object(map)
}

fn anthropic_stop_reason(finish_reason: &str, has_calls: bool) -> &'static str {
    if has_calls {
        "tool_use"
    } else if finish_reason == "length" {
        "max_tokens"
    } else {
        "end_turn"
    }
}

fn build_anthropic_response(
    id: &str,
    model: &str,
    content: &str,
    reasoning: &str,
    st: &engine::Stats,
    tools: &[Value],
) -> Value {
    let (clean_content, calls) = parse_tool_calls(content);
    let mut blocks = Vec::new();
    if !reasoning.is_empty() {
        blocks.push(json!({"type": "thinking", "thinking": reasoning}));
    }
    if !clean_content.is_empty() || (calls.is_empty() && reasoning.is_empty()) {
        blocks.push(json!({"type": "text", "text": clean_content}));
    }
    for (i, tc) in calls.iter().enumerate() {
        blocks.push(json!({
            "type": "tool_use",
            "id": format!("toolu_{i}"),
            "name": tc.name,
            "input": tool_input_value(tc, tools),
        }));
    }
    let stop_reason = anthropic_stop_reason(st.finish_reason, !calls.is_empty());
    json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": Value::Null,
        "usage": {
            "input_tokens": st.prompt_tokens,
            "output_tokens": st.completion_tokens,
            "cache_read_input_tokens": st.cached_tokens,
        }
    })
}

fn sse_ev(event: &str, payload: &Value) -> String {
    format!("event: {event}\ndata: {payload}\n\n")
}

fn stream_anthropic(
    rx: tokio::sync::mpsc::UnboundedReceiver<Event>,
    id: String,
    model: String,
    tools: Vec<Value>,
) -> Response<Body> {
    const MARK: &str = "<tool_call>";
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ActiveKind {
        None,
        Thinking,
        Text,
    }
    struct St {
        rx: tokio::sync::mpsc::UnboundedReceiver<Event>,
        id: String,
        model: String,
        tools: Vec<Value>,
        started: bool,
        done: bool,
        active_kind: ActiveKind,
        active_idx: usize,
        next_idx: usize,
        held: String,
        acc: String,
        in_call: bool,
    }

    let push_text = |st: &mut St, out: &mut String, txt: &str| {
        if txt.is_empty() {
            return;
        }
        if st.active_kind != ActiveKind::Text {
            if st.active_kind != ActiveKind::None {
                out.push_str(&sse_ev(
                    "content_block_stop",
                    &json!({"type": "content_block_stop", "index": st.active_idx}),
                ));
            }
            let idx = st.next_idx;
            st.next_idx += 1;
            st.active_kind = ActiveKind::Text;
            st.active_idx = idx;
            out.push_str(&sse_ev(
                "content_block_start",
                &json!({"type": "content_block_start", "index": idx, "content_block": {"type": "text", "text": ""}}),
            ));
        }
        out.push_str(&sse_ev(
            "content_block_delta",
            &json!({"type": "content_block_delta", "index": st.active_idx, "delta": {"type": "text_delta", "text": txt}}),
        ));
    };

    let st0 = St {
        rx,
        id,
        model,
        tools,
        started: false,
        done: false,
        active_kind: ActiveKind::None,
        active_idx: 0,
        next_idx: 0,
        held: String::new(),
        acc: String::new(),
        in_call: false,
    };

    let s = futures_util::stream::unfold(st0, move |mut st: St| async move {
        if st.done {
            return None;
        }
        if !st.started {
            st.started = true;
            let start = sse_ev(
                "message_start",
                &json!({
                    "type": "message_start",
                    "message": {
                        "id": st.id,
                        "type": "message",
                        "role": "assistant",
                        "model": st.model,
                        "content": [],
                        "stop_reason": Value::Null,
                        "stop_sequence": Value::Null,
                        "usage": {"input_tokens": 0, "output_tokens": 0}
                    }
                }),
            );
            return Some((Ok::<_, Infallible>(Frame::data(Bytes::from(start))), st));
        }
        loop {
            match st.rx.recv().await {
                Some(Event::Reasoning(t)) => {
                    let mut out = String::new();
                    if st.active_kind != ActiveKind::Thinking {
                        if st.active_kind != ActiveKind::None {
                            out.push_str(&sse_ev(
                                "content_block_stop",
                                &json!({"type": "content_block_stop", "index": st.active_idx}),
                            ));
                        }
                        let idx = st.next_idx;
                        st.next_idx += 1;
                        st.active_kind = ActiveKind::Thinking;
                        st.active_idx = idx;
                        out.push_str(&sse_ev(
                            "content_block_start",
                            &json!({"type": "content_block_start", "index": idx, "content_block": {"type": "thinking", "thinking": ""}}),
                        ));
                    }
                    out.push_str(&sse_ev(
                        "content_block_delta",
                        &json!({"type": "content_block_delta", "index": st.active_idx, "delta": {"type": "thinking_delta", "thinking": t}}),
                    ));
                    return Some((Ok(Frame::data(Bytes::from(out))), st));
                }
                Some(Event::Content(t)) => {
                    if st.tools.is_empty() {
                        let mut out = String::new();
                        push_text(&mut st, &mut out, &t);
                        return Some((Ok(Frame::data(Bytes::from(out))), st));
                    }
                    if st.in_call {
                        st.acc.push_str(&t);
                        continue;
                    }
                    st.held.push_str(&t);
                    if let Some(i) = st.held.find(MARK) {
                        let before = st.held[..i].to_string();
                        st.acc = st.held[i..].to_string();
                        st.held.clear();
                        st.in_call = true;
                        if !before.is_empty() {
                            let mut out = String::new();
                            push_text(&mut st, &mut out, &before);
                            return Some((Ok(Frame::data(Bytes::from(out))), st));
                        }
                        continue;
                    }
                    let keep = (1..MARK.len())
                        .rev()
                        .find(|&k| st.held.ends_with(&MARK[..k]))
                        .unwrap_or(0);
                    let cut = st.held.len() - keep;
                    if cut > 0 {
                        let flush: String = st.held.drain(..cut).collect();
                        let mut out = String::new();
                        push_text(&mut st, &mut out, &flush);
                        return Some((Ok(Frame::data(Bytes::from(out))), st));
                    }
                }
                Some(Event::Done(stat)) => {
                    let mut out = String::new();
                    let mut has_calls = false;
                    if st.in_call {
                        let (_, calls) = parse_tool_calls(&st.acc);
                        if calls.is_empty() {
                            let acc = std::mem::take(&mut st.acc);
                            push_text(&mut st, &mut out, &acc);
                            if st.active_kind != ActiveKind::None {
                                out.push_str(&sse_ev(
                                    "content_block_stop",
                                    &json!({"type": "content_block_stop", "index": st.active_idx}),
                                ));
                                st.active_kind = ActiveKind::None;
                            }
                        } else {
                            has_calls = true;
                            if st.active_kind != ActiveKind::None {
                                out.push_str(&sse_ev(
                                    "content_block_stop",
                                    &json!({"type": "content_block_stop", "index": st.active_idx}),
                                ));
                                st.active_kind = ActiveKind::None;
                            }
                            for (i, tc) in calls.iter().enumerate() {
                                let idx = st.next_idx;
                                st.next_idx += 1;
                                let input = tool_input_value(tc, &st.tools);
                                out.push_str(&sse_ev(
                                    "content_block_start",
                                    &json!({
                                        "type": "content_block_start",
                                        "index": idx,
                                        "content_block": {"type": "tool_use", "id": format!("toolu_{i}"), "name": tc.name, "input": {}}
                                    }),
                                ));
                                out.push_str(&sse_ev(
                                    "content_block_delta",
                                    &json!({
                                        "type": "content_block_delta",
                                        "index": idx,
                                        "delta": {"type": "input_json_delta", "partial_json": input.to_string()}
                                    }),
                                ));
                                out.push_str(&sse_ev(
                                    "content_block_stop",
                                    &json!({"type": "content_block_stop", "index": idx}),
                                ));
                            }
                        }
                    } else {
                        let held = std::mem::take(&mut st.held);
                        if !held.is_empty() {
                            push_text(&mut st, &mut out, &held);
                        }
                        if st.active_kind != ActiveKind::None {
                            out.push_str(&sse_ev(
                                "content_block_stop",
                                &json!({"type": "content_block_stop", "index": st.active_idx}),
                            ));
                            st.active_kind = ActiveKind::None;
                        }
                    }
                    let stop_reason = anthropic_stop_reason(stat.finish_reason, has_calls);
                    out.push_str(&sse_ev(
                        "message_delta",
                        &json!({
                            "type": "message_delta",
                            "delta": {"stop_reason": stop_reason, "stop_sequence": Value::Null},
                            "usage": {
                                "input_tokens": stat.prompt_tokens,
                                "output_tokens": stat.completion_tokens,
                                "cache_read_input_tokens": stat.cached_tokens,
                            }
                        }),
                    ));
                    out.push_str(&sse_ev("message_stop", &json!({"type": "message_stop"})));
                    st.done = true;
                    return Some((Ok(Frame::data(Bytes::from(out))), st));
                }
                Some(Event::Error(e)) => {
                    let out = sse_ev(
                        "error",
                        &json!({"type": "error", "error": {"type": "api_error", "message": e}}),
                    );
                    st.done = true;
                    return Some((Ok(Frame::data(Bytes::from(out))), st));
                }
                None => return None,
            }
        }
    });

    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .body(StreamBody::new(s).boxed())
        .unwrap()
}

/// Handles `POST /v1/messages` (Anthropic Messages API).
pub(crate) async fn handle_messages(req: Request<Incoming>, app: Arc<App>) -> Response<Body> {
    let state = app.status.lock().unwrap().state;
    if state != "ready" && state != "parked" {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            &format!("the model is {state}"),
        );
    }
    let bytes = match req.into_body().collect().await {
        Ok(b) => b.to_bytes(),
        Err(e) => return error(StatusCode::BAD_REQUEST, &format!("reading the body: {e}")),
    };
    let body: Value = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(e) => return error(StatusCode::BAD_REQUEST, &format!("the body is not JSON: {e}")),
    };
    let (messages, mut opts, max_tokens, stream, images, norm_tools) = match parse_anthropic(&body) {
        Ok(p) => p,
        Err(e) => return error(StatusCode::BAD_REQUEST, &e),
    };
    let (grammar, logit_bias) = match crate::parse_request_constraints(
        std::str::from_utf8(&bytes).ok(),
        &body,
        &mut opts,
        false,
    ) {
        Ok(c) => c,
        Err(e) => return error(StatusCode::BAD_REQUEST, &e),
    };
    let cache_prompt = body
        .get("cache_prompt")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let sampling = anthropic_sampling(&body);
    let model = app.status.lock().unwrap().model.clone();
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    app.sent.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    if app
        .engine
        .lock()
        .unwrap()
        .send(engine::Cmd::Chat(engine::Request {
            messages,
            opts,
            max_tokens,
            images,
            cache_prompt,
            sampling,
            grammar,
            logit_bias,
            tx,
        }))
        .is_err()
    {
        return error(StatusCode::INTERNAL_SERVER_ERROR, "the engine has stopped");
    }
    let id = format!(
        "msg_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    if !stream {
        let (mut content, mut reasoning) = (String::new(), String::new());
        return loop {
            match rx.recv().await {
                Some(Event::Content(s)) => content += &s,
                Some(Event::Reasoning(s)) => reasoning += &s,
                Some(Event::Done(st)) => {
                    let resp =
                        build_anthropic_response(&id, &model, &content, &reasoning, &st, &norm_tools);
                    break json_resp(StatusCode::OK, &resp);
                }
                Some(Event::Error(e)) => break error(StatusCode::BAD_REQUEST, &e),
                None => {
                    break error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "the engine dropped the request",
                    )
                }
            }
        };
    }
    stream_anthropic(rx, id, model, norm_tools)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_system_tools_thinking_image_and_mixed_tool_result() {
        let body = json!({
            "model": "mixD18",
            "max_tokens": 1024,
            "system": [{"type": "text", "text": "Be concise."}],
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "tools": [{
                "name": "read_file",
                "description": "Read file",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "start": {"type": "integer"}},
                    "required": ["path"]
                }
            }],
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "Look:"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AQID"}}
                ]},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "checking"},
                    {"type": "tool_use", "id": "tu_1", "name": "read_file", "input": {"path": "a.rs", "start": 10}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "content": [{"type": "text", "text": "fn main() {}"}]},
                    {"type": "text", "text": "Now summarize."}
                ]}
            ]
        });
        let (msgs, opts, max_tok, stream, imgs, tools) = parse_anthropic(&body).unwrap();
        assert_eq!(max_tok, 1024);
        assert!(!stream);
        assert_eq!(opts.thinking, Some(true));
        assert_eq!(opts.effort, Effort::Low);
        assert_eq!(tools.len(), 1);
        assert_eq!(imgs, vec![vec![1u8, 2, 3]]);
        assert_eq!(msgs.len(), 5);
        assert_eq!(msgs[0].role, Role::System);
        assert_eq!(msgs[1].role, Role::User);
        assert!(msgs[1].content.contains(IMAGE_MARK));
        assert_eq!(msgs[2].role, Role::Assistant);
        assert_eq!(msgs[2].reasoning.as_deref(), Some("checking"));
        assert_eq!(msgs[2].tool_calls[0].name, "read_file");
        assert_eq!(msgs[3].role, Role::Tool);
        assert_eq!(msgs[3].content, "fn main() {}");
        assert_eq!(msgs[4].role, Role::User);
        assert_eq!(msgs[4].content, "Now summarize.");
    }

    #[test]
    fn builds_non_streaming_anthropic_tool_use_response() {
        let st = engine::Stats {
            prompt_tokens: 120,
            cached_tokens: 80,
            completion_tokens: 24,
            finish_reason: "stop",
            ..Default::default()
        };
        let tools = vec![json!({
            "type": "function",
            "function": {"name": "add", "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}}}
        })];
        let content = "Sure.\n<tool_call>\n<function=add>\n<parameter=a>\n7\n</parameter>\n</function>\n</tool_call>";
        let resp = build_anthropic_response("msg_1", "mixD18", content, "plan", &st, &tools);
        assert_eq!(resp["type"], "message");
        assert_eq!(resp["stop_reason"], "tool_use");
        assert_eq!(resp["usage"]["cache_read_input_tokens"], 80);
        assert_eq!(resp["content"][0]["type"], "thinking");
        assert_eq!(resp["content"][1], json!({"type": "text", "text": "Sure."}));
        assert_eq!(resp["content"][2]["type"], "tool_use");
        assert_eq!(resp["content"][2]["name"], "add");
        assert_eq!(resp["content"][2]["input"]["a"], 7);
    }

    #[tokio::test]
    async fn streams_anthropic_sse_thinking_text_and_tool_call() {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        tx.send(Event::Reasoning("think ".into())).unwrap();
        tx.send(Event::Content("hi <tool_".into())).unwrap();
        tx.send(Event::Content("call>\n<function=add>\n<parameter=a>\n3\n</parameter>\n</function>\n</tool_call>".into())).unwrap();
        tx.send(Event::Done(engine::Stats {
            prompt_tokens: 10,
            completion_tokens: 5,
            finish_reason: "stop",
            ..Default::default()
        }))
        .unwrap();
        drop(tx);
        let tools = vec![json!({
            "type": "function",
            "function": {"name": "add", "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}}}
        })];
        let resp = stream_anthropic(rx, "msg_2".into(), "m".into(), tools);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8(body.to_vec()).unwrap();
        assert!(text.contains("event: message_start\n"));
        assert!(text.contains("event: content_block_start\n"));
        assert!(text.contains("\"thinking_delta\""));
        assert!(text.contains("\"text_delta\""));
        assert!(text.contains("\"input_json_delta\""));
        assert!(text.contains("\"stop_reason\":\"tool_use\""));
        assert!(text.contains("event: message_stop\n"));
    }
}
