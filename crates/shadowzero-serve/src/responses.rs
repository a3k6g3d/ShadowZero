//! OpenAI Responses API (`/v1/responses`) adapter with `previous_response_id` state chaining and streaming SSE.

use crate::engine::{self, Event};
use crate::{
    arg_to_json, decode_b64, disarm_control_tags, error, json_resp, neutralize_specials,
    parse_json_object_ordered, sampler, tojson_serde, usage, App, Body, IMAGE_MARK,
};
use bytes::Bytes;
use http_body_util::{BodyExt, StreamBody};
use hyper::body::{Frame, Incoming};
use hyper::{Request, Response, StatusCode};
use serde_json::{json, Value};
use shadowzero_model::chat::{parse_tool_calls, Effort, Message, Options, Role, ToolCall};
use std::convert::Infallible;
use std::sync::Arc;

pub const STORE_CAP: usize = 64;

fn extract_part_image_url(p: &Value) -> Option<&str> {
    let u = p.get("image_url")?;
    u.get("url").and_then(Value::as_str).or_else(|| u.as_str())
}

fn decode_data_url(url: &str) -> Result<Vec<u8>, String> {
    let b64 = url
        .strip_prefix("data:")
        .and_then(|r| r.split_once(";base64,"))
        .map(|(_, d)| d)
        .ok_or("pictures must be data:image/...;base64, URLs")?;
    decode_b64(b64)
}

fn parse_content_parts(v: &Value, images: &mut Vec<Vec<u8>>) -> Result<String, String> {
    match v {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(neutralize_specials(s)),
        Value::Array(parts) => {
            let mut out = String::new();
            for p in parts {
                match p.get("type").and_then(Value::as_str) {
                    Some("input_text") | Some("output_text") | Some("text") => {
                        out.push_str(&neutralize_specials(
                            p.get("text").and_then(Value::as_str).unwrap_or(""),
                        ));
                    }
                    Some("input_image") | Some("image_url") => {
                        let url = extract_part_image_url(p)
                            .ok_or("input_image part must have \"image_url\"")?;
                        images.push(decode_data_url(url)?);
                        out.push_str(IMAGE_MARK);
                    }
                    other => {
                        return Err(format!("unsupported Responses content part {other:?}"))
                    }
                }
            }
            Ok(out)
        }
        _ => Err("message content must be a string or an array of parts".into()),
    }
}

fn extract_text_any(v: &Value) -> String {
    match v {
        Value::String(s) => neutralize_specials(s),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| {
                p.get("text")
                    .and_then(Value::as_str)
                    .or_else(|| p.as_str())
                    .map(neutralize_specials)
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Value::Object(m) => m
            .get("text")
            .and_then(Value::as_str)
            .map(neutralize_specials)
            .unwrap_or_else(|| neutralize_specials(&tojson_serde(v))),
        Value::Null => String::new(),
        other => neutralize_specials(&other.to_string()),
    }
}

fn parse_tool_arguments(v: &Value) -> Result<Vec<(String, String)>, String> {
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

pub struct ParsedResponses {
    pub messages: Vec<Message>,
    pub opts: Options,
    pub max_tokens: usize,
    pub stream: bool,
    pub store: bool,
    pub images: Vec<Vec<u8>>,
    pub norm_tools: Vec<Value>,
}

/// Parses an OpenAI `/v1/responses` JSON body (optionally chained on `previous_response_id` history).
pub fn parse_responses(body: &Value, prev: Option<&[Message]>) -> Result<ParsedResponses, String> {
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
                .get("parameters")
                .or_else(|| fn_obj.get("input_schema"))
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

    let mut out = prev.map(|p| p.to_vec()).unwrap_or_default();
    let mut images = Vec::new();

    if let Some(inst) = body.get("instructions").and_then(Value::as_str) {
        let sys = neutralize_specials(inst);
        if !sys.trim().is_empty() {
            if out.first().is_some_and(|m| m.role == Role::System) {
                out[0].content = sys;
            } else {
                out.insert(0, Message::new(Role::System, &sys));
            }
        }
    }

    let input = body.get("input").ok_or("\"input\" is required")?;
    match input {
        Value::String(s) => {
            let clean = disarm_control_tags(Role::User, neutralize_specials(s));
            out.push(Message::new(Role::User, &clean));
        }
        Value::Array(items) => {
            for item in items {
                let itype = item.get("type").and_then(Value::as_str);
                match itype {
                    Some("function_call") => {
                        let name = item
                            .get("name")
                            .and_then(Value::as_str)
                            .ok_or("function_call item must have \"name\"")?
                            .to_string();
                        let arguments = parse_tool_arguments(
                            item.get("arguments").unwrap_or(&Value::Null),
                        )?;
                        let tc = ToolCall { name, arguments };
                        if out.last().is_some_and(|m| m.role == Role::Assistant) {
                            out.last_mut().unwrap().tool_calls.push(tc);
                        } else {
                            let mut msg = Message::new(Role::Assistant, "");
                            msg.tool_calls.push(tc);
                            out.push(msg);
                        }
                    }
                    Some("function_call_output") => {
                        let raw = extract_text_any(item.get("output").unwrap_or(&Value::Null));
                        let clean = disarm_control_tags(Role::Tool, raw);
                        out.push(Message::new(Role::Tool, &clean));
                    }
                    Some("reasoning") => {
                        let rtxt = extract_text_any(
                            item.get("summary")
                                .or_else(|| item.get("content"))
                                .unwrap_or(&Value::Null),
                        );
                        if !rtxt.is_empty() {
                            if out.last().is_some_and(|m| m.role == Role::Assistant) {
                                let last = out.last_mut().unwrap();
                                match &mut last.reasoning {
                                    Some(prev_r) => prev_r.push_str(&rtxt),
                                    None => last.reasoning = Some(rtxt),
                                }
                            } else {
                                let mut msg = Message::new(Role::Assistant, "");
                                msg.reasoning = Some(rtxt);
                                out.push(msg);
                            }
                        }
                    }
                    Some("message") | None => {
                        let role = match item.get("role").and_then(Value::as_str) {
                            Some("system") | Some("developer") => Role::System,
                            Some("user") => Role::User,
                            Some("assistant") => Role::Assistant,
                            Some("tool") => Role::Tool,
                            other => return Err(format!("unknown Responses role {other:?}")),
                        };
                        let raw = parse_content_parts(
                            item.get("content").unwrap_or(&Value::Null),
                            &mut images,
                        )?;
                        let clean = disarm_control_tags(role, raw);
                        if role == Role::Assistant
                            && out.last().is_some_and(|m| {
                                m.role == Role::Assistant
                                    && m.content.is_empty()
                                    && m.tool_calls.is_empty()
                            })
                        {
                            out.last_mut().unwrap().content = clean;
                        } else {
                            out.push(Message::new(role, &clean));
                        }
                    }
                    Some(other) => {
                        return Err(format!("unsupported Responses input item type {other:?}"))
                    }
                }
            }
        }
        _ => return Err("\"input\" must be a string or an array of items".into()),
    }

    if out.is_empty() {
        return Err("Responses request yielded no messages".into());
    }

    if let Some(r) = body.get("reasoning") {
        if let Some(effort_str) = r.get("effort").and_then(Value::as_str) {
            if effort_str == "off" || effort_str == "none" {
                opts.thinking = Some(false);
            } else {
                opts.thinking = Some(true);
                opts.effort = match effort_str {
                    "low" => Effort::Low,
                    "medium" => Effort::Medium,
                    "high" => Effort::High,
                    _ => Effort::XHigh,
                };
            }
        }
    }

    let max_tokens = body
        .get("max_output_tokens")
        .or_else(|| body.get("max_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let store = body.get("store").and_then(Value::as_bool).unwrap_or(true);

    Ok(ParsedResponses {
        messages: out,
        opts,
        max_tokens,
        stream,
        store,
        images,
        norm_tools,
    })
}

fn responses_sampling(body: &Value) -> sampler::Sampling {
    let f = |k: &str| body.get(k).and_then(Value::as_f64).map(|v| v as f32);
    sampler::Sampling {
        temperature: f("temperature"),
        top_k: body.get("top_k").and_then(Value::as_u64).map(|v| v as usize),
        top_p: f("top_p"),
        min_p: f("min_p"),
        repeat_penalty: f("repeat_penalty").or_else(|| f("repetition_penalty")),
        presence_penalty: f("presence_penalty"),
        frequency_penalty: f("frequency_penalty"),
        seed: body.get("seed").and_then(Value::as_u64),
    }
}

fn store_history(app: &App, id: String, mut history: Vec<Message>, reply: Message) {
    history.push(reply);
    if let Ok(mut q) = app.responses_store.lock() {
        if q.len() >= STORE_CAP {
            q.pop_front();
        }
        q.push_back((id, history));
    }
}

fn lookup_history(app: &App, id: &str) -> Option<Vec<Message>> {
    let q = app.responses_store.lock().ok()?;
    q.iter().rev().find(|(k, _)| k == id).map(|(_, v)| v.clone())
}

fn call_arguments_json_string(tc: &ToolCall, tools: &[Value]) -> String {
    let tools_vec = if tools.is_empty() {
        None
    } else {
        Some(tools.to_vec())
    };
    let pairs: Vec<String> = tc
        .arguments
        .iter()
        .map(|(k, v)| {
            format!(
                "{}:{}",
                serde_json::to_string(k).unwrap(),
                arg_to_json(tools_vec.as_ref(), &tc.name, k, v)
            )
        })
        .collect();
    format!("{{{}}}", pairs.join(","))
}

fn build_responses_payload(
    id: &str,
    created: u64,
    model: &str,
    content: &str,
    reasoning: &str,
    st: &engine::Stats,
    tools: &[Value],
) -> (Value, Message) {
    let (clean_content, calls) = parse_tool_calls(content);
    let mut assistant = Message::new(Role::Assistant, &clean_content);
    if !reasoning.is_empty() {
        assistant.reasoning = Some(reasoning.to_string());
    }
    assistant.tool_calls = calls.clone();

    let mut output = Vec::new();
    if !reasoning.is_empty() {
        output.push(json!({
            "id": format!("rs_{id}"),
            "type": "reasoning",
            "status": "completed",
            "summary": [{"type": "summary_text", "text": reasoning}],
        }));
    }
    if !clean_content.is_empty() || (calls.is_empty() && reasoning.is_empty()) {
        output.push(json!({
            "id": format!("msg_{id}"),
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": clean_content, "annotations": []}],
        }));
    }
    for (i, tc) in calls.iter().enumerate() {
        let args_str = call_arguments_json_string(tc, tools);
        output.push(json!({
            "id": format!("fc_{id}_{i}"),
            "type": "function_call",
            "status": "completed",
            "call_id": format!("call_{i}"),
            "name": tc.name,
            "arguments": args_str,
        }));
    }

    let status = if st.finish_reason == "length" {
        "incomplete"
    } else {
        "completed"
    };
    let (_, timings) = usage(st);
    let resp = json!({
        "id": id,
        "object": "response",
        "created_at": created,
        "status": status,
        "model": model,
        "output": output,
        "output_text": clean_content,
        "usage": {
            "input_tokens": st.prompt_tokens,
            "input_tokens_details": {"cached_tokens": st.cached_tokens},
            "output_tokens": st.completion_tokens,
            "total_tokens": st.prompt_tokens + st.completion_tokens,
        },
        "timings": timings,
    });
    (resp, assistant)
}

fn resp_ev(event: &str, payload: &Value) -> String {
    format!("event: {event}\ndata: {payload}\n\n")
}

fn stream_responses(
    rx: tokio::sync::mpsc::UnboundedReceiver<Event>,
    id: String,
    model: String,
    created: u64,
    tools: Vec<Value>,
    store_hist: Option<(Arc<App>, Vec<Message>)>,
) -> Response<Body> {
    const MARK: &str = "<tool_call>";
    struct St {
        rx: tokio::sync::mpsc::UnboundedReceiver<Event>,
        id: String,
        model: String,
        created: u64,
        tools: Vec<Value>,
        store_hist: Option<(Arc<App>, Vec<Message>)>,
        phase: u8, // 0 -> emit created, 1 -> emit in_progress, 2 -> stream body
        done: bool,
        next_output_idx: usize,
        reasoning_idx: Option<usize>,
        reasoning_acc: String,
        msg_idx: Option<usize>,
        content_acc: String,
        held: String,
        call_acc: String,
        in_call: bool,
    }

    let ensure_msg = |st: &mut St, out: &mut String| -> usize {
        if let Some(idx) = st.msg_idx {
            return idx;
        }
        if let Some(ridx) = st.reasoning_idx.take() {
            let rid = format!("rs_{}", st.id);
            out.push_str(&resp_ev(
                "response.reasoning_summary_text.done",
                &json!({"type": "response.reasoning_summary_text.done", "item_id": rid, "output_index": ridx, "summary_index": 0, "text": st.reasoning_acc}),
            ));
            out.push_str(&resp_ev(
                "response.output_item.done",
                &json!({"type": "response.output_item.done", "output_index": ridx, "item": {
                    "id": rid, "type": "reasoning", "status": "completed",
                    "summary": [{"type": "summary_text", "text": st.reasoning_acc}]
                }}),
            ));
        }
        let idx = st.next_output_idx;
        st.next_output_idx += 1;
        st.msg_idx = Some(idx);
        let mid = format!("msg_{}", st.id);
        out.push_str(&resp_ev(
            "response.output_item.added",
            &json!({"type": "response.output_item.added", "output_index": idx, "item": {
                "id": mid, "type": "message", "status": "in_progress", "role": "assistant", "content": []
            }}),
        ));
        out.push_str(&resp_ev(
            "response.content_part.added",
            &json!({"type": "response.content_part.added", "item_id": mid, "output_index": idx, "content_index": 0, "part": {
                "type": "output_text", "text": "", "annotations": []
            }}),
        ));
        idx
    };

    let push_msg_delta = move |st: &mut St, out: &mut String, txt: &str| {
        if txt.is_empty() {
            return;
        }
        let idx = ensure_msg(st, out);
        st.content_acc.push_str(txt);
        out.push_str(&resp_ev(
            "response.output_text.delta",
            &json!({
                "type": "response.output_text.delta",
                "item_id": format!("msg_{}", st.id),
                "output_index": idx,
                "content_index": 0,
                "delta": txt
            }),
        ));
    };

    let st0 = St {
        rx,
        id,
        model,
        created,
        tools,
        store_hist,
        phase: 0,
        done: false,
        next_output_idx: 0,
        reasoning_idx: None,
        reasoning_acc: String::new(),
        msg_idx: None,
        content_acc: String::new(),
        held: String::new(),
        call_acc: String::new(),
        in_call: false,
    };

    let s = futures_util::stream::unfold(st0, move |mut st: St| async move {
        if st.done {
            return None;
        }
        if st.phase == 0 {
            st.phase = 1;
            let ev = resp_ev(
                "response.created",
                &json!({
                    "type": "response.created",
                    "response": {
                        "id": st.id, "object": "response", "created_at": st.created,
                        "status": "in_progress", "model": st.model, "output": []
                    }
                }),
            );
            return Some((Ok::<_, Infallible>(Frame::data(Bytes::from(ev))), st));
        }
        if st.phase == 1 {
            st.phase = 2;
            let ev = resp_ev(
                "response.in_progress",
                &json!({
                    "type": "response.in_progress",
                    "response": {
                        "id": st.id, "object": "response", "created_at": st.created,
                        "status": "in_progress", "model": st.model, "output": []
                    }
                }),
            );
            return Some((Ok(Frame::data(Bytes::from(ev))), st));
        }
        loop {
            match st.rx.recv().await {
                Some(Event::Reasoning(t)) => {
                    let mut out = String::new();
                    let rid = format!("rs_{}", st.id);
                    let ridx = match st.reasoning_idx {
                        Some(idx) => idx,
                        None => {
                            let idx = st.next_output_idx;
                            st.next_output_idx += 1;
                            st.reasoning_idx = Some(idx);
                            out.push_str(&resp_ev(
                                "response.output_item.added",
                                &json!({"type": "response.output_item.added", "output_index": idx, "item": {
                                    "id": rid, "type": "reasoning", "status": "in_progress",
                                    "summary": [{"type": "summary_text", "text": ""}]
                                }}),
                            ));
                            idx
                        }
                    };
                    st.reasoning_acc.push_str(&t);
                    out.push_str(&resp_ev(
                        "response.reasoning_summary_text.delta",
                        &json!({"type": "response.reasoning_summary_text.delta", "item_id": rid, "output_index": ridx, "summary_index": 0, "delta": t}),
                    ));
                    return Some((Ok(Frame::data(Bytes::from(out))), st));
                }
                Some(Event::Content(t)) => {
                    if st.tools.is_empty() {
                        let mut out = String::new();
                        push_msg_delta(&mut st, &mut out, &t);
                        return Some((Ok(Frame::data(Bytes::from(out))), st));
                    }
                    if st.in_call {
                        st.call_acc.push_str(&t);
                        continue;
                    }
                    st.held.push_str(&t);
                    if let Some(i) = st.held.find(MARK) {
                        let before = st.held[..i].to_string();
                        st.call_acc = st.held[i..].to_string();
                        st.held.clear();
                        st.in_call = true;
                        if !before.is_empty() {
                            let mut out = String::new();
                            push_msg_delta(&mut st, &mut out, &before);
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
                        push_msg_delta(&mut st, &mut out, &flush);
                        return Some((Ok(Frame::data(Bytes::from(out))), st));
                    }
                }
                Some(Event::Done(stat)) => {
                    let mut out = String::new();
                    if st.in_call {
                        let (_, calls) = parse_tool_calls(&st.call_acc);
                        if calls.is_empty() {
                            let acc = std::mem::take(&mut st.call_acc);
                            push_msg_delta(&mut st, &mut out, &acc);
                        }
                    } else {
                        let held = std::mem::take(&mut st.held);
                        if !held.is_empty() {
                            push_msg_delta(&mut st, &mut out, &held);
                        }
                    }

                    if let Some(ridx) = st.reasoning_idx.take() {
                        let rid = format!("rs_{}", st.id);
                        out.push_str(&resp_ev(
                            "response.reasoning_summary_text.done",
                            &json!({"type": "response.reasoning_summary_text.done", "item_id": rid, "output_index": ridx, "summary_index": 0, "text": st.reasoning_acc}),
                        ));
                        out.push_str(&resp_ev(
                            "response.output_item.done",
                            &json!({"type": "response.output_item.done", "output_index": ridx, "item": {
                                "id": rid, "type": "reasoning", "status": "completed",
                                "summary": [{"type": "summary_text", "text": st.reasoning_acc}]
                            }}),
                        ));
                    }

                    if let Some(midx) = st.msg_idx {
                        let mid = format!("msg_{}", st.id);
                        out.push_str(&resp_ev(
                            "response.output_text.done",
                            &json!({"type": "response.output_text.done", "item_id": mid, "output_index": midx, "content_index": 0, "text": st.content_acc}),
                        ));
                        out.push_str(&resp_ev(
                            "response.content_part.done",
                            &json!({"type": "response.content_part.done", "item_id": mid, "output_index": midx, "content_index": 0, "part": {
                                "type": "output_text", "text": st.content_acc, "annotations": []
                            }}),
                        ));
                        out.push_str(&resp_ev(
                            "response.output_item.done",
                            &json!({"type": "response.output_item.done", "output_index": midx, "item": {
                                "id": mid, "type": "message", "status": "completed", "role": "assistant",
                                "content": [{"type": "output_text", "text": st.content_acc, "annotations": []}]
                            }}),
                        ));
                    }

                    let mut full_content = st.content_acc.clone();
                    if st.in_call && !st.call_acc.is_empty() {
                        let (_, calls) = parse_tool_calls(&st.call_acc);
                        for (i, tc) in calls.iter().enumerate() {
                            let idx = st.next_output_idx;
                            st.next_output_idx += 1;
                            let fc_id = format!("fc_{}_{}", st.id, i);
                            let call_id = format!("call_{i}");
                            let args_str = call_arguments_json_string(tc, &st.tools);
                            out.push_str(&resp_ev(
                                "response.output_item.added",
                                &json!({"type": "response.output_item.added", "output_index": idx, "item": {
                                    "id": fc_id, "type": "function_call", "status": "in_progress",
                                    "call_id": call_id, "name": tc.name, "arguments": ""
                                }}),
                            ));
                            out.push_str(&resp_ev(
                                "response.function_call_arguments.delta",
                                &json!({"type": "response.function_call_arguments.delta", "item_id": fc_id, "output_index": idx, "delta": args_str}),
                            ));
                            out.push_str(&resp_ev(
                                "response.function_call_arguments.done",
                                &json!({"type": "response.function_call_arguments.done", "item_id": fc_id, "output_index": idx, "arguments": args_str}),
                            ));
                            out.push_str(&resp_ev(
                                "response.output_item.done",
                                &json!({"type": "response.output_item.done", "output_index": idx, "item": {
                                    "id": fc_id, "type": "function_call", "status": "completed",
                                    "call_id": call_id, "name": tc.name, "arguments": args_str
                                }}),
                            ));
                        }
                        if !full_content.is_empty() {
                            full_content.push('\n');
                        }
                        full_content.push_str(&st.call_acc);
                    }

                    let (resp_obj, reply_msg) = build_responses_payload(
                        &st.id,
                        st.created,
                        &st.model,
                        &full_content,
                        &st.reasoning_acc,
                        &stat,
                        &st.tools,
                    );
                    if let Some((store_app, hist)) = st.store_hist.take() {
                        store_history(&store_app, st.id.clone(), hist, reply_msg);
                    }
                    out.push_str(&resp_ev(
                        "response.completed",
                        &json!({"type": "response.completed", "response": resp_obj}),
                    ));
                    st.done = true;
                    return Some((Ok(Frame::data(Bytes::from(out))), st));
                }
                Some(Event::Error(e)) => {
                    let out = resp_ev(
                        "error",
                        &json!({"type": "error", "error": {"message": e}}),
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

/// Handles `POST /v1/responses` (OpenAI Responses API).
pub(crate) async fn handle_responses(req: Request<Incoming>, app: Arc<App>) -> Response<Body> {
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
    let prev = if let Some(pid) = body.get("previous_response_id").and_then(Value::as_str) {
        match lookup_history(&app, pid) {
            Some(h) => Some(h),
            None => {
                return error(
                    StatusCode::BAD_REQUEST,
                    &format!("unknown previous_response_id {pid:?}"),
                )
            }
        }
    } else {
        None
    };
    let mut parsed = match parse_responses(&body, prev.as_deref()) {
        Ok(p) => p,
        Err(e) => return error(StatusCode::BAD_REQUEST, &e),
    };
    let (grammar, logit_bias) = match crate::parse_request_constraints(
        std::str::from_utf8(&bytes).ok(),
        &body,
        &mut parsed.opts,
        true,
    ) {
        Ok(c) => c,
        Err(e) => return error(StatusCode::BAD_REQUEST, &e),
    };
    let cache_prompt = body
        .get("cache_prompt")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let sampling = responses_sampling(&body);
    let model = app.status.lock().unwrap().model.clone();
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let hist_for_store = if parsed.store {
        parsed.messages.clone()
    } else {
        Vec::new()
    };
    app.sent.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    if app
        .engine
        .lock()
        .unwrap()
        .send(engine::Cmd::Chat(engine::Request {
            messages: parsed.messages,
            opts: parsed.opts,
            max_tokens: parsed.max_tokens,
            images: parsed.images,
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
        "resp_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();

    if !parsed.stream {
        let (mut content, mut reasoning) = (String::new(), String::new());
        return loop {
            match rx.recv().await {
                Some(Event::Content(s)) => content += &s,
                Some(Event::Reasoning(s)) => reasoning += &s,
                Some(Event::Done(st)) => {
                    let (resp, reply_msg) = build_responses_payload(
                        &id,
                        created,
                        &model,
                        &content,
                        &reasoning,
                        &st,
                        &parsed.norm_tools,
                    );
                    if parsed.store {
                        store_history(&app, id, hist_for_store, reply_msg);
                    }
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

    let store_hist = if parsed.store {
        Some((app, hist_for_store))
    } else {
        None
    };
    stream_responses(rx, id, model, created, parsed.norm_tools, store_hist)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_instructions_items_calls_and_previous_history() {
        let prev = vec![
            Message::new(Role::System, "old sys"),
            Message::new(Role::User, "hello"),
            Message::new(Role::Assistant, "hi there"),
        ];
        let body = json!({
            "model": "mixD18",
            "instructions": "Be direct.",
            "reasoning": {"effort": "medium"},
            "max_output_tokens": 512,
            "tools": [{
                "type": "function",
                "name": "run_cmd",
                "description": "Run command",
                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}
            }],
            "input": [
                {"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": "See image"},
                    {"type": "input_image", "image_url": "data:image/png;base64,BAUG"}
                ]},
                {"type": "function_call", "call_id": "c1", "name": "run_cmd", "arguments": "{\"cmd\":\"dir\"}"},
                {"type": "function_call_output", "call_id": "c1", "output": "ok"}
            ]
        });
        let p = parse_responses(&body, Some(&prev)).unwrap();
        assert_eq!(p.max_tokens, 512);
        assert_eq!(p.opts.effort, Effort::Medium);
        assert_eq!(p.opts.thinking, Some(true));
        assert_eq!(p.images, vec![vec![4u8, 5, 6]]);
        assert_eq!(p.messages[0].role, Role::System);
        assert_eq!(p.messages[0].content, "Be direct.");
        assert_eq!(p.messages.len(), 6);
        assert_eq!(p.messages[3].role, Role::User);
        assert!(p.messages[3].content.contains(IMAGE_MARK));
        assert_eq!(p.messages[4].role, Role::Assistant);
        assert_eq!(p.messages[4].tool_calls[0].name, "run_cmd");
        assert_eq!(p.messages[5].role, Role::Tool);
        assert_eq!(p.messages[5].content, "ok");
    }

    #[test]
    fn builds_non_streaming_response_with_function_call() {
        let st = engine::Stats {
            prompt_tokens: 90,
            cached_tokens: 40,
            completion_tokens: 18,
            finish_reason: "stop",
            ..Default::default()
        };
        let tools = vec![json!({
            "type": "function",
            "function": {"name": "add", "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}}}
        })];
        let content = "Done\n<tool_call>\n<function=add>\n<parameter=a>\n9\n</parameter>\n</function>\n</tool_call>";
        let (resp, reply) = build_responses_payload("resp_1", 10, "mixD18", content, "thoughts", &st, &tools);
        assert_eq!(resp["object"], "response");
        assert_eq!(resp["status"], "completed");
        assert_eq!(resp["output_text"], "Done");
        assert_eq!(resp["output"][0]["type"], "reasoning");
        assert_eq!(resp["output"][1]["type"], "message");
        assert_eq!(resp["output"][2]["type"], "function_call");
        assert_eq!(resp["output"][2]["name"], "add");
        assert_eq!(resp["usage"]["input_tokens_details"]["cached_tokens"], 40);
        assert_eq!(reply.tool_calls[0].name, "add");
    }

    #[tokio::test]
    async fn streams_responses_sse_and_stores_history() {
        let status = std::sync::Arc::new(std::sync::Mutex::new(engine::Status::default()));
        let (etx, _erx) = std::sync::mpsc::channel();
        let app = Arc::new(App {
            engine: std::sync::Mutex::new(etx),
            status,
            started: std::time::Instant::now(),
            sent: std::sync::atomic::AtomicU64::new(0),
            telemetry: crate::telemetry::TelemetryService::new(),
            events: crate::events::EventHub::new(),
            pairing: Arc::new(crate::auth::Pairing::load()),
            bind: "127.0.0.1:0".parse().unwrap(),
            remote: crate::remote::Remote::default(),
            responses_store: std::sync::Mutex::new(std::collections::VecDeque::new()),
        });
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        tx.send(Event::Reasoning("hmm ".into())).unwrap();
        tx.send(Event::Content("hello!".into())).unwrap();
        tx.send(Event::Done(engine::Stats {
            prompt_tokens: 12,
            completion_tokens: 4,
            finish_reason: "stop",
            ..Default::default()
        }))
        .unwrap();
        drop(tx);
        let resp = stream_responses(
            rx,
            "resp_stream".into(),
            "m".into(),
            123,
            vec![],
            Some((app.clone(), vec![Message::new(Role::User, "hi")])),
        );
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8(body.to_vec()).unwrap();
        assert!(text.contains("event: response.created\n"));
        assert!(text.contains("event: response.reasoning_summary_text.delta\n"));
        assert!(text.contains("event: response.output_text.delta\n"));
        assert!(text.contains("event: response.completed\n"));
        let stored = lookup_history(&app, "resp_stream").unwrap();
        assert_eq!(stored.len(), 2);
        assert_eq!(stored[1].content, "hello!");
    }
}
