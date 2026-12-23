//! Unified byte-safe SSE pipeline and schema-driven stream adapters.
//!
//! One framing engine splits arbitrary byte chunks into complete SSE events
//! (handling LF and CRLF blank-line delimiters, split UTF-8, and trailing
//! unterminated events). Schema adapters consume raw JSON `Value` chunks so
//! unknown upstream fields never need to round-trip through typed models:
//!
//! - Chat: lossless raw passthrough with CloudRu/vLLM tool-call repair and
//!   completion/usage filtering.
//! - Messages and Responses: Value-based conversion of Chat Completions SSE
//!   chunks into the client API's event schema, preserving raw upstream error
//!   events and completion/finalize semantics.

use std::collections::HashMap;

use async_stream::stream;
use bytes::Bytes;
use serde_json::{Map, Value, json};
use tokio_stream::{Stream, StreamExt};

use crate::error::Error;
use crate::utils::{
    new_anthropic_message_id, new_anthropic_tool_id, new_openai_tool_id,
    openai_to_anthropic_id as to_anthropic_id, openai_to_call_id,
    openai_to_tool_id as to_tool_id,
};

// ---------------------------------------------------------------------------
// Byte-safe SSE framing + shared event dispatch
// ---------------------------------------------------------------------------

/// Find the exclusive end of the next complete SSE event at or after `from`.
/// Supports both `\n\n` (LF) and `\r\n\r\n` (CRLF) blank-line separators.
fn find_event_end(buffer: &[u8], from: usize) -> Option<usize> {
    let bytes = &buffer[from..];
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\n' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                return Some(from + i + 2);
            }
            if i + 2 < bytes.len() && bytes[i + 1] == b'\r' && bytes[i + 2] == b'\n' {
                return Some(from + i + 3);
            }
        }
        i += 1;
    }
    None
}

fn trim_ascii(bytes: &[u8]) -> &[u8] {
    let start = bytes
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .unwrap_or(bytes.len());
    let end = bytes
        .iter()
        .rposition(|b| !b.is_ascii_whitespace())
        .map(|i| i + 1)
        .unwrap_or(start);
    &bytes[start..end]
}

/// Extract the joined `data:` payload of one SSE event (multiple `data:`
/// lines are joined with `\n`, matching the SSE spec). Returns `None` when
/// the event carries no non-empty data line.
fn extract_data_payload(event: &[u8]) -> Option<Vec<u8>> {
    let mut single: Option<Vec<u8>> = None;
    let mut multiple: Option<Vec<Vec<u8>>> = None;
    for line in event.split(|&b| b == b'\n') {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if let Some(payload) = line.strip_prefix(b"data:") {
            let trimmed = trim_ascii(payload);
            if trimmed.is_empty() {
                continue;
            }
            if let Some(parts) = multiple.as_mut() {
                parts.push(trimmed.to_vec());
            } else if let Some(first) = single.take() {
                multiple = Some(vec![first, trimmed.to_vec()]);
            } else {
                single = Some(trimmed.to_vec());
            }
        }
    }
    match multiple {
        Some(parts) => Some(parts.join(&b'\n')),
        None => single,
    }
}

/// Schema adapter consuming raw JSON `Value` chunks from an SSE stream.
pub(crate) trait SseAdapter: Send + 'static {
    /// Convert one parsed Chat Completions chunk. `raw` is the original SSE
    /// event bytes (including its blank-line delimiter when complete), allowing
    /// lossless passthrough adapters to forward unchanged events verbatim.
    fn on_event(&mut self, raw: &[u8], value: &Value) -> Vec<u8>;

    /// Whether a synthetic completion has already been emitted. When true at
    /// stream end, partial tails and `finalize` are skipped (matching stream
    /// completion semantics).
    fn is_completed(&self) -> bool {
        false
    }

    /// Whether a raw `data: [DONE]` event is forwarded verbatim.
    fn forwards_done_marker(&self) -> bool {
        false
    }

    /// Whether events without a `data:` payload are forwarded verbatim.
    fn forwards_without_data(&self) -> bool {
        false
    }

    /// Whether non-JSON `data:` events are forwarded verbatim instead of
    /// dropped. Only the lossless Chat passthrough needs this.
    fn forwards_invalid_json(&self) -> bool {
        false
    }

    /// Whether an upstream error event (`value["error"]` present) is forwarded
    /// verbatim rather than handed to the adapter.
    fn is_upstream_error(&self, value: &Value) -> bool {
        value.get("error").is_some()
    }

    fn finalize(&mut self) -> Vec<u8> {
        Vec::new()
    }
}

fn dispatch_event<A: SseAdapter>(adapter: &mut A, raw: &[u8]) -> Vec<u8> {
    let Some(payload) = extract_data_payload(raw) else {
        return if adapter.forwards_without_data() {
            raw.to_vec()
        } else {
            Vec::new()
        };
    };
    let trimmed = trim_ascii(&payload);
    if trimmed == b"[DONE]" {
        return if adapter.forwards_done_marker() {
            raw.to_vec()
        } else {
            Vec::new()
        };
    }
    let Ok(value) = serde_json::from_slice::<Value>(trimmed) else {
        return if adapter.forwards_invalid_json() {
            raw.to_vec()
        } else {
            Vec::new()
        };
    };
    if adapter.is_upstream_error(&value) {
        return raw.to_vec();
    }
    adapter.on_event(raw, &value)
}

/// Drive one schema adapter from an SSE byte stream with a unified byte-safe
/// framer and finalize semantics.
pub(crate) fn run_adapter<S, A>(
    stream: S,
    mut adapter: A,
) -> impl Stream<Item = Result<Bytes, Error>> + 'static
where
    S: Stream<Item = Result<Bytes, Error>> + Unpin + 'static,
    A: SseAdapter,
{
    stream! {
        tokio::pin!(stream);
        let mut buffer: Vec<u8> = Vec::new();
        while let Some(result) = stream.next().await {
            let chunk = match result {
                Ok(chunk) => chunk,
                Err(err) => {
                    yield Err(err);
                    break;
                }
            };
            buffer.extend_from_slice(&chunk);
            let mut start = 0usize;
            while let Some(end) = find_event_end(&buffer, start) {
                let emitted = dispatch_event(&mut adapter, &buffer[start..end]);
                start = end;
                if !emitted.is_empty() {
                    yield Ok(Bytes::from(emitted));
                }
            }
            if start > 0 {
                buffer.drain(..start);
            }
        }

        if adapter.is_completed() {
            return;
        }

        if !buffer.is_empty() {
            let tail = std::mem::take(&mut buffer);
            let emitted = dispatch_event(&mut adapter, &tail);
            if !emitted.is_empty() {
                yield Ok(Bytes::from(emitted));
            }
        }

        let finalized = adapter.finalize();
        if !finalized.is_empty() {
            yield Ok(Bytes::from(finalized));
        }
    }
}

fn serialize_wire_event(event: &WireEvent) -> Vec<u8> {
    let mut out = Vec::with_capacity(event.event.len() + 24);
    out.extend_from_slice(b"event: ");
    out.extend_from_slice(event.event.as_bytes());
    out.extend_from_slice(b"\ndata: ");
    let json_start = out.len();
    if serde_json::to_writer(&mut out, &event.data).is_err() {
        out.truncate(json_start);
    }
    out.extend_from_slice(b"\n\n");
    out
}

fn serialize_wire_events(events: &[WireEvent]) -> Vec<u8> {
    let mut out = Vec::new();
    for event in events {
        out.extend_from_slice(&serialize_wire_event(event));
    }
    out
}

#[derive(Debug, Clone)]
struct WireEvent {
    event: String,
    data: Value,
}

// ---------------------------------------------------------------------------
// Chat: lossless raw passthrough with tool-call repair
// ---------------------------------------------------------------------------

#[derive(Default)]
pub(crate) struct ChatRawAdapter {
    tool_call_ids: HashMap<u64, String>,
    tool_call_types: HashMap<u64, String>,
    completed: bool,
}

/// Rewrite null tool-call id/type from prior chunks. Returns true if mutated.
fn fix_tool_calls_in_value(value: &mut Value, state: &mut ChatRawAdapter) -> bool {
    let Some(choices) = value.get_mut("choices").and_then(Value::as_array_mut) else {
        return false;
    };
    let mut changed = false;
    for choice in choices {
        let Some(tool_calls) = choice
            .get_mut("delta")
            .and_then(|d| d.get_mut("tool_calls"))
            .and_then(Value::as_array_mut)
        else {
            continue;
        };
        for tc in tool_calls {
            let index = tc.get("index").and_then(Value::as_u64).unwrap_or(0);
            if let Some(id) = tc
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                state.tool_call_ids.insert(index, id.to_string());
            } else if let Some(id) = state.tool_call_ids.get(&index) {
                let needs = tc.get("id").is_none_or(Value::is_null);
                if needs {
                    tc["id"] = json!(id);
                    changed = true;
                }
            }
            if let Some(t) = tc
                .get("type")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                state.tool_call_types.insert(index, t.to_string());
            } else if let Some(t) = state.tool_call_types.get(&index) {
                let needs = tc.get("type").is_none_or(Value::is_null);
                if needs {
                    tc["type"] = json!(t);
                    changed = true;
                }
            }
            if tc.get("id").is_some_and(Value::is_null)
                && let Some(obj) = tc.as_object_mut()
            {
                obj.remove("id");
                changed = true;
            }
            if tc.get("type").is_some_and(Value::is_null)
                && let Some(obj) = tc.as_object_mut()
            {
                obj.remove("type");
                changed = true;
            }
        }
    }
    changed
}

impl SseAdapter for ChatRawAdapter {
    fn on_event(&mut self, raw: &[u8], value: &Value) -> Vec<u8> {
        let has_usage = value.get("usage").is_some_and(|u| !u.is_null());
        let choices = value.get("choices").and_then(Value::as_array);
        let empty_choices = choices.is_some_and(|c| c.is_empty());
        if empty_choices && !has_usage {
            return Vec::new();
        }
        if self.completed && !has_usage {
            return Vec::new();
        }
        if let Some(first) = choices.and_then(|c| c.first())
            && let Some(reason) = first.get("finish_reason").and_then(Value::as_str)
            && matches!(reason, "stop" | "tool_calls" | "length")
        {
            self.completed = true;
        }
        // Only clone/mutate when a tool-call delta is present; other events
        // (including unknown fields and formatting) pass through byte-for-byte.
        let has_tool_delta = choices.is_some_and(|choices| {
            choices.iter().any(|choice| {
                choice
                    .get("delta")
                    .and_then(|d| d.get("tool_calls"))
                    .and_then(Value::as_array)
                    .is_some_and(|calls| !calls.is_empty())
            })
        });
        if !has_tool_delta {
            return raw.to_vec();
        }
        let mut owned = value.clone();
        if fix_tool_calls_in_value(&mut owned, self) {
            let mut out = Vec::with_capacity(raw.len() + 16);
            out.extend_from_slice(b"data: ");
            if let Ok(json_bytes) = serde_json::to_vec(&owned) {
                out.extend_from_slice(&json_bytes);
            }
            out.extend_from_slice(b"\n\n");
            out
        } else {
            raw.to_vec()
        }
    }

    fn forwards_done_marker(&self) -> bool {
        true
    }

    fn forwards_without_data(&self) -> bool {
        true
    }

    fn forwards_invalid_json(&self) -> bool {
        true
    }

    fn is_upstream_error(&self, value: &Value) -> bool {
        value.get("error").is_some_and(|err| !err.is_null())
    }
}

pub(crate) fn chat_raw_stream<S>(stream: S) -> impl Stream<Item = Result<Bytes, Error>> + 'static
where
    S: Stream<Item = Result<Bytes, Error>> + Unpin + 'static,
{
    run_adapter(stream, ChatRawAdapter::default())
}

// ---------------------------------------------------------------------------
// Shared Chat chunk helpers (Value-based)
// ---------------------------------------------------------------------------

struct ChunkView<'a> {
    id: &'a str,
    model: &'a str,
    choices: &'a [Value],
    usage: Option<&'a Value>,
}

fn chunk_view(value: &Value) -> Option<ChunkView<'_>> {
    let obj = value.as_object()?;
    let choices = obj
        .get("choices")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    Some(ChunkView {
        id: obj.get("id").and_then(Value::as_str).unwrap_or_default(),
        model: obj
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or_default(),
        choices,
        usage: obj.get("usage").filter(|u| !u.is_null()),
    })
}

fn delta_reasoning(delta: &Map<String, Value>) -> Option<&str> {
    delta
        .get("reasoning_content")
        .or_else(|| delta.get("reasoning"))
        .and_then(Value::as_str)
}

fn delta_content(delta: &Map<String, Value>) -> Option<&str> {
    delta.get("content").and_then(Value::as_str)
}

fn tool_call_fields(tc: &Value) -> (usize, Option<&str>, Option<&str>, Option<&str>) {
    let index = tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
    let id = tc.get("id").and_then(Value::as_str).filter(|s| !s.is_empty());
    let function = tc.get("function").and_then(Value::as_object);
    let name = function
        .and_then(|f| f.get("name"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let args = function
        .and_then(|f| f.get("arguments"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    (index, id, name, args)
}

/// Return the new argument suffix to emit, deduplicating providers that
/// resend cumulative/full JSON.
fn tool_argument_delta<'a>(accumulated: &str, args: &'a str) -> Option<&'a str> {
    if args.is_empty() {
        return None;
    }
    let is_complete_json = serde_json::from_str::<serde::de::IgnoredAny>(args).is_ok();
    if is_complete_json && !accumulated.is_empty() {
        args.strip_prefix(accumulated)
            .filter(|missing| !missing.is_empty())
    } else {
        Some(args)
    }
}

fn token_u64(value: Option<&Value>) -> u64 {
    value.and_then(Value::as_u64).unwrap_or(0)
}

fn copy_usage_extras(
    out: &mut Map<String, Value>,
    usage: &Map<String, Value>,
) {
    for (key, value) in usage {
        if !matches!(
            key.as_str(),
            "prompt_tokens"
                | "completion_tokens"
                | "total_tokens"
                | "prompt_tokens_details"
                | "completion_tokens_details"
        ) {
            out.insert(key.clone(), value.clone());
        }
    }
}

// ---------------------------------------------------------------------------
// Messages (Anthropic) value stream adapter
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ToolCallBlock {
    upstream_index: usize,
    content_index: usize,
    id: String,
    name: String,
    arguments: String,
    started: bool,
}

#[derive(Debug, Clone, Copy)]
enum MessagesState {
    Initial,
    MessageInProgress,
    Reasoning,
    Text,
    ToolUse,
    Completed,
}

pub(crate) struct MessagesStreamAdapter {
    message_id: Option<String>,
    model: Option<String>,
    state: MessagesState,
    content_index: usize,
    tool_calls: Vec<ToolCallBlock>,
    completed: bool,
    last_usage: Option<Value>,
}

impl Default for MessagesStreamAdapter {
    fn default() -> Self {
        Self::new()
    }
}

impl MessagesStreamAdapter {
    pub(crate) fn new() -> Self {
        Self {
            message_id: None,
            model: None,
            state: MessagesState::Initial,
            content_index: 0,
            tool_calls: Vec::new(),
            completed: false,
            last_usage: None,
        }
    }

    fn event(event_type: &str, data: Value) -> WireEvent {
        WireEvent {
            event: event_type.to_string(),
            data,
        }
    }

    fn message_start_event(&mut self) -> WireEvent {
        if self.message_id.is_none() {
            self.message_id = Some(new_anthropic_message_id());
        }
        if self.model.is_none() {
            self.model = Some("unknown".to_string());
        }
        let message_data = json!({
            "id": self.message_id.as_ref().unwrap(),
            "type": "message",
            "role": "assistant",
            "model": self.model.as_ref().unwrap(),
            "content": [],
            "stop_reason": Value::Null,
            "stop_sequence": Value::Null,
            "usage": {
                "input_tokens": 0,
                "output_tokens": 0
            }
        });
        let mut data = json!({ "type": "message_start", "message": null });
        if let Some(slot) = data.get_mut("message") {
            *slot = message_data;
        }
        Self::event("message_start", data)
    }

    fn create_message_start(&mut self, chunk: &ChunkView<'_>, events: &mut Vec<WireEvent>) {
        if matches!(self.state, MessagesState::Initial) {
            if self.message_id.is_none() {
                let mut id = to_anthropic_id(chunk.id);
                if !id.starts_with("msg_") {
                    id = new_anthropic_message_id();
                }
                self.message_id = Some(id);
            }
            if self.model.is_none() {
                self.model = Some(chunk.model.to_string());
            }
            events.push(self.message_start_event());
            self.state = MessagesState::MessageInProgress;
        }
    }

    fn process_reasoning_delta(&mut self, reasoning: &str, events: &mut Vec<WireEvent>) {
        if !matches!(self.state, MessagesState::Reasoning) {
            events.push(Self::event(
                "content_block_start",
                json!({
                    "type": "content_block_start",
                    "index": self.content_index,
                    "content_block": {
                        "type": "thinking",
                        "thinking": "",
                        "signature": ""
                    }
                }),
            ));
            self.state = MessagesState::Reasoning;
        }
        events.push(Self::event(
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": self.content_index,
                "delta": {
                    "type": "thinking_delta",
                    "thinking": reasoning
                }
            }),
        ));
    }

    fn finish_reasoning(&mut self, events: &mut Vec<WireEvent>) {
        if !matches!(self.state, MessagesState::Reasoning) {
            return;
        }
        events.push(Self::event(
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": self.content_index,
                "delta": {
                    "type": "signature_delta",
                    "signature": "klava"
                }
            }),
        ));
        events.push(Self::event(
            "content_block_stop",
            json!({
                "type": "content_block_stop",
                "index": self.content_index,
            }),
        ));
        self.content_index += 1;
        self.state = MessagesState::MessageInProgress;
    }

    fn process_content_delta(&mut self, content: &str, events: &mut Vec<WireEvent>) {
        if !matches!(self.state, MessagesState::Text) {
            events.push(Self::event(
                "content_block_start",
                json!({
                    "type": "content_block_start",
                    "index": self.content_index,
                    "content_block": {
                        "type": "text",
                        "text": ""
                    }
                }),
            ));
            self.state = MessagesState::Text;
        }
        events.push(Self::event(
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": self.content_index,
                "delta": {
                    "type": "text_delta",
                    "text": content
                }
            }),
        ));
    }

    fn finish_content(&mut self, events: &mut Vec<WireEvent>) {
        if !matches!(self.state, MessagesState::Text) {
            return;
        }
        events.push(Self::event(
            "content_block_stop",
            json!({
                "type": "content_block_stop",
                "index": self.content_index,
            }),
        ));
        self.content_index += 1;
        self.state = MessagesState::MessageInProgress;
    }

    fn start_tool_block(&mut self, pos: usize, events: &mut Vec<WireEvent>) {
        if self.tool_calls[pos].started {
            return;
        }
        let content_index = self.content_index;
        let (id, name, pending_args) = {
            let block = &mut self.tool_calls[pos];
            block.started = true;
            block.content_index = content_index;
            let pending = (!block.arguments.is_empty()).then(|| block.arguments.clone());
            (
                std::mem::take(&mut block.id),
                std::mem::take(&mut block.name),
                pending,
            )
        };
        self.content_index += 1;

        let content_block = json!({
            "type": "tool_use",
            "id": id,
            "name": name,
            "input": {}
        });
        events.push(Self::event(
            "content_block_start",
            json!({
                "type": "content_block_start",
                "index": content_index,
                "content_block": content_block
            }),
        ));
        if let Some(pending) = pending_args {
            events.push(Self::event(
                "content_block_delta",
                json!({
                    "type": "content_block_delta",
                    "index": content_index,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": pending
                    }
                }),
            ));
        }
    }

    fn process_tool_call_delta(&mut self, tc: &Value, events: &mut Vec<WireEvent>) {
        let (upstream_index, raw_id, incoming_name, incoming_args) = tool_call_fields(tc);
        let incoming_id = raw_id.map(to_tool_id);
        let pos = if let Some(pos) = self
            .tool_calls
            .iter()
            .position(|block| block.upstream_index == upstream_index)
        {
            if !self.tool_calls[pos].started {
                if let Some(id) = incoming_id {
                    self.tool_calls[pos].id = id;
                }
                if let Some(name) = incoming_name {
                    let block_name = &mut self.tool_calls[pos].name;
                    if block_name.as_str() != name {
                        block_name.clear();
                        block_name.push_str(name);
                    }
                }
            }
            pos
        } else {
            if incoming_id.is_none() && incoming_name.is_none() && incoming_args.is_none() {
                return;
            }
            let pos = self.tool_calls.len();
            self.tool_calls.push(ToolCallBlock {
                upstream_index,
                content_index: 0,
                id: incoming_id.unwrap_or_else(new_anthropic_tool_id),
                name: incoming_name.unwrap_or_default().to_string(),
                arguments: String::new(),
                started: false,
            });
            pos
        };

        if !self.tool_calls[pos].started
            && !self.tool_calls[pos].id.is_empty()
            && !self.tool_calls[pos].name.is_empty()
        {
            self.start_tool_block(pos, events);
            self.state = MessagesState::ToolUse;
        }

        if let Some(args) = incoming_args {
            let delta = {
                let block = &self.tool_calls[pos];
                tool_argument_delta(&block.arguments, args).map(str::to_string)
            };
            if let Some(delta) = delta {
                self.tool_calls[pos].arguments.push_str(&delta);
                if self.tool_calls[pos].started {
                    let content_index = self.tool_calls[pos].content_index;
                    events.push(Self::event(
                        "content_block_delta",
                        json!({
                            "type": "content_block_delta",
                            "index": content_index,
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": delta
                            }
                        }),
                    ));
                }
            }
        }
    }

    fn finish_tool_calls(&mut self, events: &mut Vec<WireEvent>) {
        if self.tool_calls.is_empty() {
            return;
        }
        let calls = std::mem::take(&mut self.tool_calls);
        for mut block in calls {
            let repair_brace = if !block.arguments.is_empty()
                && serde_json::from_str::<serde::de::IgnoredAny>(&block.arguments).is_err()
            {
                let trimmed = block.arguments.trim_end();
                let mut potential_fix = String::with_capacity(trimmed.len() + 2);
                potential_fix.push_str(trimmed);
                potential_fix.push_str(" }");
                serde_json::from_str::<serde::de::IgnoredAny>(&potential_fix).is_ok()
            } else {
                false
            };

            if !block.started {
                if block.name.is_empty() {
                    block.name = "tool".to_string();
                }
                let content_index = self.content_index;
                self.content_index += 1;
                block.started = true;
                block.content_index = content_index;
                let id = std::mem::take(&mut block.id);
                let name = std::mem::take(&mut block.name);
                events.push(Self::event(
                    "content_block_start",
                    json!({
                        "type": "content_block_start",
                        "index": content_index,
                        "content_block": {
                            "type": "tool_use",
                            "id": id,
                            "name": name,
                            "input": {}
                        }
                    }),
                ));
                if !block.arguments.is_empty() {
                    let args = std::mem::take(&mut block.arguments);
                    events.push(Self::event(
                        "content_block_delta",
                        json!({
                            "type": "content_block_delta",
                            "index": content_index,
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": args
                            }
                        }),
                    ));
                }
            }

            if repair_brace {
                events.push(Self::event(
                    "content_block_delta",
                    json!({
                        "type": "content_block_delta",
                        "index": block.content_index,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": "}"
                        }
                    }),
                ));
            }

            events.push(Self::event(
                "content_block_stop",
                json!({
                    "type": "content_block_stop",
                    "index": block.content_index,
                }),
            ));
        }
        self.state = MessagesState::MessageInProgress;
    }

    fn completion_events(
        &self,
        stop_reason: &str,
        usage: Option<&Value>,
        events: &mut Vec<WireEvent>,
    ) {
        let stop_details = (stop_reason == "refusal").then(|| {
            json!({ "type": "refusal", "category": Value::Null, "explanation": Value::Null })
        });
        let mut data = json!({
            "type": "message_delta",
            "delta": {
                "stop_reason": stop_reason,
                "stop_sequence": null,
                "stop_details": null
            },
            "usage": null
        });
        if let Some(slot) = data
            .get_mut("delta")
            .and_then(|delta| delta.get_mut("stop_details"))
        {
            *slot = stop_details.unwrap_or(Value::Null);
        }
        if let Some(slot) = data.get_mut("usage") {
            *slot = anthropic_usage_json(usage);
        }
        events.push(Self::event("message_delta", data));
        events.push(Self::event("message_stop", json!({ "type": "message_stop" })));
    }

    fn process_completion(&mut self, chunk: &ChunkView<'_>, events: &mut Vec<WireEvent>) {
        if self.completed {
            return;
        }
        self.completed = true;
        self.finish_reasoning(events);
        self.finish_content(events);
        self.finish_tool_calls(events);
        let stop_reason = chunk
            .choices
            .first()
            .and_then(|c| c.get("finish_reason"))
            .and_then(Value::as_str)
            .map(map_finish_reason_to_stop_reason)
            .unwrap_or("end_turn");
        self.completion_events(stop_reason, self.last_usage.as_ref(), events);
        self.state = MessagesState::Completed;
    }

    fn finalize_events(&mut self) -> Vec<WireEvent> {
        if self.completed {
            return Vec::new();
        }
        self.completed = true;
        let mut events = Vec::with_capacity(8);
        if matches!(self.state, MessagesState::Initial) {
            events.push(self.message_start_event());
            self.state = MessagesState::MessageInProgress;
        }
        self.finish_reasoning(&mut events);
        self.finish_content(&mut events);
        self.finish_tool_calls(&mut events);
        self.completion_events("end_turn", self.last_usage.as_ref(), &mut events);
        self.state = MessagesState::Completed;
        events
    }
}

fn map_finish_reason_to_stop_reason(reason: &str) -> &'static str {
    match reason {
        "tool_calls" => "tool_use",
        "stop" => "end_turn",
        "length" => "max_tokens",
        "content_filter" => "refusal",
        _ => "end_turn",
    }
}

fn anthropic_usage_json(usage: Option<&Value>) -> Value {
    let Some(usage) = usage.and_then(Value::as_object) else {
        return json!({ "output_tokens": 0 });
    };
    let prompt_tokens = token_u64(usage.get("prompt_tokens")) as u32;
    let completion_tokens = token_u64(usage.get("completion_tokens")) as u32;
    let prompt_details = usage
        .get("prompt_tokens_details")
        .and_then(Value::as_object);
    let cached = prompt_details
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0) as u32;
    let cache_write = prompt_details
        .and_then(|d| d.get("cache_write_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0) as u32;
    let mut out = json!({
        "input_tokens": prompt_tokens,
        "output_tokens": completion_tokens
    });
    if cached > 0 {
        out["cache_read_input_tokens"] = json!(cached);
    }
    if cache_write > 0 {
        out["cache_creation_input_tokens"] = json!(cache_write);
    }
    if let Some(obj) = out.as_object_mut() {
        copy_usage_extras(obj, usage);
    }
    out
}

impl SseAdapter for MessagesStreamAdapter {
    fn on_event(&mut self, _raw: &[u8], value: &Value) -> Vec<u8> {
        let Some(chunk) = chunk_view(value) else {
            return Vec::new();
        };
        if let Some(usage) = chunk.usage {
            self.last_usage = Some(usage.clone());
        }
        if self.completed {
            return Vec::new();
        }
        let mut events = Vec::with_capacity(8);
        self.create_message_start(&chunk, &mut events);
        for choice in chunk.choices {
            let delta = choice.get("delta").and_then(Value::as_object);
            if let Some(delta) = delta {
                if let Some(reasoning) = delta_reasoning(delta)
                    && !reasoning.is_empty()
                {
                    self.process_reasoning_delta(reasoning, &mut events);
                }
                if let Some(content) = delta_content(delta)
                    && !content.is_empty()
                {
                    self.finish_reasoning(&mut events);
                    self.process_content_delta(content, &mut events);
                }
                if let Some(tool_calls) = delta.get("tool_calls").and_then(Value::as_array) {
                    self.finish_reasoning(&mut events);
                    self.finish_content(&mut events);
                    for tc in tool_calls {
                        self.process_tool_call_delta(tc, &mut events);
                    }
                }
            }
            if choice.get("finish_reason").and_then(Value::as_str).is_some() {
                self.process_completion(&chunk, &mut events);
                break;
            }
        }
        serialize_wire_events(&events)
    }

    fn is_completed(&self) -> bool {
        self.completed
    }

    fn forwards_done_marker(&self) -> bool {
        false
    }

    fn finalize(&mut self) -> Vec<u8> {
        let events = self.finalize_events();
        serialize_wire_events(&events)
    }
}

pub(crate) fn messages_stream<S>(stream: S) -> impl Stream<Item = Result<Bytes, Error>> + 'static
where
    S: Stream<Item = Result<Bytes, Error>> + Unpin + 'static,
{
    run_adapter(stream, MessagesStreamAdapter::new())
}

// ---------------------------------------------------------------------------
// Responses value stream adapter
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ResponsesToolCall {
    upstream_index: usize,
    output_index: usize,
    id: String,
    name: String,
    arguments: String,
    item_id: String,
}

#[derive(Debug, Clone)]
enum ResponsesState {
    Initial,
    InProgress,
    Reasoning { item_id: String },
    Content,
}

pub(crate) struct ResponsesStreamAdapter {
    response_id: String,
    item_id: String,
    model: String,
    state: ResponsesState,
    sequence_number: usize,
    text_acc: String,
    reasoning_acc: String,
    tool_calls: Vec<ResponsesToolCall>,
    done_items: Vec<Value>,
    output_idx: usize,
    content_idx: usize,
    content_started: bool,
    completed: bool,
    last_usage: Option<Value>,
}

fn new_item_id(prefix: &str) -> String {
    format!("{prefix}{}", uuid::Uuid::new_v4().as_simple())
}

fn responses_usage_to_json(usage: &Value) -> Value {
    let Some(usage_obj) = usage.as_object() else {
        let _ = usage;
        let mut input_details = Map::new();
        input_details.insert("cached_tokens".to_string(), json!(0));
        let mut output_details = Map::new();
        output_details.insert("reasoning_tokens".to_string(), json!(0));
        return json!({
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "input_tokens_details": input_details,
            "output_tokens_details": output_details
        });
    };
    let prompt_tokens = token_u64(usage_obj.get("prompt_tokens")) as u32;
    let completion_tokens = token_u64(usage_obj.get("completion_tokens")) as u32;
    let total_tokens = token_u64(usage_obj.get("total_tokens")) as u32;
    let prompt_details = usage_obj
        .get("prompt_tokens_details")
        .and_then(Value::as_object);
    let completion_details = usage_obj
        .get("completion_tokens_details")
        .and_then(Value::as_object);
    let cached_tokens = prompt_details
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0) as u32;
    let reasoning_tokens = completion_details
        .and_then(|d| d.get("reasoning_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0) as u32;
    let mut input_details = Map::new();
    input_details.insert("cached_tokens".to_string(), json!(cached_tokens));
    if let Some(details) = prompt_details {
        for (key, value) in details {
            if key != "cached_tokens" {
                input_details.insert(key.clone(), value.clone());
            }
        }
    }
    let mut output_details = Map::new();
    output_details.insert("reasoning_tokens".to_string(), json!(reasoning_tokens));
    if let Some(details) = completion_details {
        for (key, value) in details {
            if key != "reasoning_tokens" {
                output_details.insert(key.clone(), value.clone());
            }
        }
    }
    let mut out = json!({
        "input_tokens": prompt_tokens,
        "output_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "input_tokens_details": input_details,
        "output_tokens_details": output_details
    });
    if let Some(obj) = out.as_object_mut() {
        copy_usage_extras(obj, usage_obj);
    }
    out
}

impl ResponsesStreamAdapter {
    pub(crate) fn new(
        response_id: impl Into<String>,
        item_id: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        Self {
            response_id: response_id.into(),
            item_id: item_id.into(),
            model: model.into(),
            state: ResponsesState::Initial,
            sequence_number: 0,
            text_acc: String::new(),
            reasoning_acc: String::new(),
            tool_calls: Vec::new(),
            done_items: Vec::new(),
            output_idx: 0,
            content_idx: 0,
            content_started: false,
            completed: false,
            last_usage: None,
        }
    }

    pub(crate) fn random(model: impl Into<String>) -> Self {
        Self::new(
            format!("resp_{}", uuid::Uuid::new_v4().as_simple()),
            format!("msg_{}", uuid::Uuid::new_v4().as_simple()),
            model,
        )
    }

    fn create_event(&mut self, event_type: &str, mut data: Value) -> WireEvent {
        if let Some(map) = data.as_object_mut() {
            map.insert("type".to_string(), Value::String(event_type.to_string()));
            map.insert(
                "sequence_number".to_string(),
                json!(self.sequence_number),
            );
        } else {
            data["type"] = json!(event_type);
            data["sequence_number"] = json!(self.sequence_number);
        }
        self.sequence_number += 1;
        WireEvent {
            event: event_type.to_string(),
            data,
        }
    }

    fn build_response(&self, status: &str, output: Vec<Value>, usage: Option<Value>) -> Value {
        let mut data = json!({
            "id": &self.response_id,
            "object": "response",
            "created_at": chrono::Utc::now().timestamp(),
            "completed_at": Value::Null,
            "status": status,
            "incomplete_details": Value::Null,
            "model": &self.model,
            "previous_response_id": Value::Null,
            "instructions": Value::Null,
            "output": null,
            "error": Value::Null,
            "tools": [],
            "tool_choice": "auto",
            "truncation": "disabled",
            "parallel_tool_calls": true,
            "text": { "format": { "type": "text" } },
            "top_p": 1.0,
            "presence_penalty": 0,
            "frequency_penalty": 0,
            "top_logprobs": 0,
            "temperature": 1.0,
            "reasoning": Value::Null,
            "usage": null,
            "max_output_tokens": Value::Null,
            "max_tool_calls": Value::Null,
            "store": false,
            "background": false,
            "service_tier": "default",
            "metadata": {},
            "safety_identifier": Value::Null,
            "prompt_cache_key": Value::Null,
        });
        if let Some(slot) = data.get_mut("output") {
            *slot = Value::Array(output);
        }
        if let Some(slot) = data.get_mut("usage") {
            *slot = usage.unwrap_or(Value::Null);
        }
        data
    }

    fn process_reasoning_delta(&mut self, content: &str, events: &mut Vec<WireEvent>) {
        if !matches!(self.state, ResponsesState::Reasoning { .. }) {
            let item_id = new_item_id("rs_");
            self.state = ResponsesState::Reasoning {
                item_id: item_id.clone(),
            };
            self.reasoning_acc.clear();
            events.push(self.create_event(
                "response.output_item.added",
                json!({
                    "output_index": self.output_idx,
                    "item": {
                        "id": item_id,
                        "type": "reasoning",
                        "status": "in_progress",
                        "summary": []
                    }
                }),
            ));
            events.push(self.create_event(
                "response.reasoning_summary_part.added",
                json!({
                    "item_id": item_id,
                    "output_index": self.output_idx,
                    "summary_index": 0,
                    "part": { "type": "summary_text", "text": "" }
                }),
            ));
        }
        self.reasoning_acc.push_str(content);
        let item_id = match &self.state {
            ResponsesState::Reasoning { item_id } => item_id.clone(),
            _ => unreachable!(),
        };
        events.push(self.create_event(
            "response.reasoning_summary_text.delta",
            json!({
                "item_id": item_id,
                "output_index": self.output_idx,
                "summary_index": 0,
                "delta": content
            }),
        ));
    }

    fn finish_reasoning(&mut self, events: &mut Vec<WireEvent>) {
        let ResponsesState::Reasoning { item_id } = &self.state else {
            return;
        };
        let item_id = item_id.clone();
        self.state = ResponsesState::InProgress;
        events.push(self.create_event(
            "response.reasoning_summary_text.done",
            json!({
                "item_id": &item_id,
                "output_index": self.output_idx,
                "summary_index": 0,
                "text": &self.reasoning_acc
            }),
        ));
        events.push(self.create_event(
            "response.reasoning_summary_part.done",
            json!({
                "item_id": &item_id,
                "output_index": self.output_idx,
                "summary_index": 0,
                "part": { "type": "summary_text", "text": &self.reasoning_acc }
            }),
        ));
        let item = json!({
            "id": &item_id,
            "type": "reasoning",
            "status": "completed",
            "summary": [{ "type": "summary_text", "text": &self.reasoning_acc }],
            "encrypted_content": &self.reasoning_acc
        });
        events.push(self.create_event(
            "response.output_item.done",
            json!({
                "output_index": self.output_idx,
                "item": item
            }),
        ));
        self.done_items.push(item);
        self.output_idx += 1;
    }

    fn process_content_delta(&mut self, content: &str, events: &mut Vec<WireEvent>) {
        if !self.content_started {
            self.content_started = true;
            self.state = ResponsesState::Content;
            events.push(self.create_event(
                "response.output_item.added",
                json!({
                    "output_index": self.output_idx,
                    "item": {
                        "id": &self.item_id,
                        "type": "message",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": []
                    }
                }),
            ));
            events.push(self.create_event(
                "response.content_part.added",
                json!({
                    "item_id": &self.item_id,
                    "output_index": self.output_idx,
                    "content_index": self.content_idx,
                    "part": {
                        "type": "output_text",
                        "text": "",
                        "annotations": [],
                        "logprobs": []
                    }
                }),
            ));
        }
        self.text_acc.push_str(content);
        events.push(self.create_event(
            "response.output_text.delta",
            json!({
                "item_id": &self.item_id,
                "output_index": self.output_idx,
                "content_index": self.content_idx,
                "delta": content,
                "logprobs": []
            }),
        ));
    }

    fn finish_content(&mut self, events: &mut Vec<WireEvent>) {
        if !self.content_started {
            return;
        }
        events.push(self.create_event(
            "response.output_text.done",
            json!({
                "item_id": &self.item_id,
                "output_index": self.output_idx,
                "content_index": self.content_idx,
                "text": &self.text_acc,
                "logprobs": []
            }),
        ));
        events.push(self.create_event(
            "response.content_part.done",
            json!({
                "item_id": &self.item_id,
                "output_index": self.output_idx,
                "content_index": self.content_idx,
                "part": {
                    "type": "output_text",
                    "text": &self.text_acc,
                    "annotations": [],
                    "logprobs": []
                }
            }),
        ));
        let item = json!({
            "id": &self.item_id,
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": &self.text_acc,
                "annotations": [],
                "logprobs": []
            }]
        });
        events.push(self.create_event(
            "response.output_item.done",
            json!({
                "output_index": self.output_idx,
                "item": item
            }),
        ));
        self.done_items.push(item);
        self.output_idx += 1;
        self.content_started = false;
    }

    fn process_tool_call_delta(&mut self, tc: &Value, events: &mut Vec<WireEvent>) {
        let (upstream_index, raw_id, incoming_name, incoming_args) = tool_call_fields(tc);
        let incoming_id = raw_id.map(openai_to_call_id);
        let pos = if let Some(pos) = self
            .tool_calls
            .iter()
            .position(|call| call.upstream_index == upstream_index)
        {
            if let Some(id) = incoming_id {
                self.tool_calls[pos].id = id;
            }
            if self.tool_calls[pos].name.is_empty()
                && let Some(name) = incoming_name
            {
                self.tool_calls[pos].name.clear();
                self.tool_calls[pos].name.push_str(name);
            }
            pos
        } else {
            if incoming_id.is_none() && incoming_name.is_none() && incoming_args.is_none() {
                return;
            }
            let call_id = incoming_id.unwrap_or_else(new_openai_tool_id);
            let name = incoming_name.unwrap_or_default().to_string();
            let item_id = new_item_id("fc_");
            let output_index = self.output_idx + self.tool_calls.len();
            events.push(self.create_event(
                "response.output_item.added",
                json!({
                    "output_index": output_index,
                    "item": {
                        "id": &item_id,
                        "type": "function_call",
                        "status": "in_progress",
                        "call_id": &call_id,
                        "name": &name,
                        "arguments": ""
                    }
                }),
            ));
            self.tool_calls.push(ResponsesToolCall {
                upstream_index,
                output_index,
                id: call_id,
                name,
                arguments: String::new(),
                item_id,
            });
            self.tool_calls.len() - 1
        };

        if let Some(args) = incoming_args {
            let delta = {
                let call = &self.tool_calls[pos];
                tool_argument_delta(&call.arguments, args).map(str::to_string)
            };
            if let Some(delta) = delta {
                let (item_id, output_index) = {
                    let call = &mut self.tool_calls[pos];
                    call.arguments.push_str(&delta);
                    (call.item_id.clone(), call.output_index)
                };
                events.push(self.create_event(
                    "response.function_call_arguments.delta",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "delta": delta
                    }),
                ));
            }
        }
    }

    fn finish_tool_calls(&mut self, events: &mut Vec<WireEvent>) {
        let calls = std::mem::take(&mut self.tool_calls);
        let count = calls.len();
        for mut call in calls {
            if !call.arguments.is_empty()
                && serde_json::from_str::<serde::de::IgnoredAny>(&call.arguments).is_err()
            {
                let trimmed = call.arguments.trim_end();
                let mut potential_fix = String::with_capacity(trimmed.len() + 2);
                potential_fix.push_str(trimmed);
                potential_fix.push_str(" }");
                if serde_json::from_str::<serde::de::IgnoredAny>(&potential_fix).is_ok() {
                    call.arguments.push('}');
                    events.push(self.create_event(
                        "response.function_call_arguments.delta",
                        json!({
                            "item_id": &call.item_id,
                            "output_index": call.output_index,
                            "delta": "}"
                        }),
                    ));
                }
            }
            events.push(self.create_event(
                "response.function_call_arguments.done",
                json!({
                    "item_id": &call.item_id,
                    "output_index": call.output_index,
                    "arguments": &call.arguments
                }),
            ));
            let item = json!({
                "id": &call.item_id,
                "type": "function_call",
                "status": "completed",
                "call_id": &call.id,
                "name": &call.name,
                "arguments": &call.arguments
            });
            events.push(self.create_event(
                "response.output_item.done",
                json!({
                    "output_index": call.output_index,
                    "item": item
                }),
            ));
            self.done_items.push(item);
        }
        self.output_idx += count;
    }

    fn completion_event(&mut self, usage: Option<Value>) -> WireEvent {
        let output = std::mem::take(&mut self.done_items);
        let mut response = self.build_response("completed", output, usage);
        if let Some(slot) = response.get_mut("completed_at") {
            *slot = json!(chrono::Utc::now().timestamp());
        }
        self.create_event("response.completed", json!({ "response": response }))
    }

    fn process_completion(&mut self, events: &mut Vec<WireEvent>) {
        if self.completed {
            return;
        }
        self.completed = true;
        self.finish_reasoning(events);
        self.finish_content(events);
        self.finish_tool_calls(events);
        let usage = self.last_usage.as_ref().map(responses_usage_to_json);
        let event = self.completion_event(usage);
        events.push(event);
    }

    fn finalize_events(&mut self) -> Vec<WireEvent> {
        if self.completed {
            return Vec::new();
        }
        self.completed = true;
        let mut events = Vec::with_capacity(4);
        self.finish_reasoning(&mut events);
        self.finish_content(&mut events);
        self.finish_tool_calls(&mut events);
        let usage = self.last_usage.as_ref().map(responses_usage_to_json);
        let event = self.completion_event(usage);
        events.push(event);
        events
    }
}

impl SseAdapter for ResponsesStreamAdapter {
    fn on_event(&mut self, _raw: &[u8], value: &Value) -> Vec<u8> {
        let Some(chunk) = chunk_view(value) else {
            return Vec::new();
        };
        if let Some(usage) = chunk.usage {
            self.last_usage = Some(usage.clone());
        }
        if self.completed {
            return Vec::new();
        }
        let mut events = Vec::with_capacity(8);
        if matches!(self.state, ResponsesState::Initial) {
            self.state = ResponsesState::InProgress;
            let resp = self.build_response("in_progress", Vec::new(), None);
            events.push(self.create_event(
                "response.created",
                json!({ "response": resp.clone() }),
            ));
            events.push(self.create_event(
                "response.in_progress",
                json!({ "response": resp }),
            ));
        }
        for choice in chunk.choices {
            let delta = choice.get("delta").and_then(Value::as_object);
            if let Some(delta) = delta {
                if let Some(reasoning) = delta_reasoning(delta)
                    && !reasoning.is_empty()
                {
                    self.process_reasoning_delta(reasoning, &mut events);
                }
                if let Some(content) = delta_content(delta)
                    && !content.is_empty()
                {
                    self.finish_reasoning(&mut events);
                    self.process_content_delta(content, &mut events);
                }
                if let Some(tool_calls) = delta.get("tool_calls").and_then(Value::as_array) {
                    if !tool_calls.is_empty() {
                        self.finish_reasoning(&mut events);
                        self.finish_content(&mut events);
                    }
                    for tc in tool_calls {
                        self.process_tool_call_delta(tc, &mut events);
                    }
                }
            }
            if choice.get("finish_reason").and_then(Value::as_str).is_some() {
                self.process_completion(&mut events);
                break;
            }
        }
        serialize_wire_events(&events)
    }

    fn is_completed(&self) -> bool {
        self.completed
    }

    fn forwards_done_marker(&self) -> bool {
        false
    }

    fn finalize(&mut self) -> Vec<u8> {
        let events = self.finalize_events();
        serialize_wire_events(&events)
    }
}

pub(crate) fn responses_stream<S>(
    stream: S,
    model: impl Into<String>,
) -> impl Stream<Item = Result<Bytes, Error>> + 'static
where
    S: Stream<Item = Result<Bytes, Error>> + Unpin + 'static,
{
    run_adapter(stream, ResponsesStreamAdapter::random(model))
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::stream::{self, StreamExt};
    use serde_json::json;

    async fn collect(
        stream: impl Stream<Item = Result<Bytes, Error>>,
    ) -> Vec<Result<Bytes, Error>> {
        Box::pin(stream).collect().await
    }

    async fn collect_text(
        stream: impl Stream<Item = Result<Bytes, Error>>,
    ) -> String {
        collect(stream)
            .await
            .into_iter()
            .map(|item| String::from_utf8_lossy(&item.expect("stream ok")).to_string())
            .collect()
    }

    fn sse(chunks: &[Value]) -> String {
        let mut out = String::new();
        for chunk in chunks {
            out.push_str(&format!("data: {}\n\n", serde_json::to_string(chunk).unwrap()));
        }
        out
    }

    fn chunk(delta: Value, finish_reason: Option<&str>, usage: Option<Value>) -> Value {
        json!({
            "id": "chatcmpl-abc",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4",
            "choices": [{
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason
            }],
            "usage": usage
        })
    }

    fn split_bytes(input: &str, chunk_size: usize) -> Vec<Result<Bytes, Error>> {
        input
            .as_bytes()
            .chunks(chunk_size)
            .map(|c| Ok(Bytes::copy_from_slice(c)))
            .collect()
    }

    #[tokio::test]
    async fn framing_handles_crlf_and_utf8_splits() {
        let input = "data: {\"id\":\"c\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"héllo 😀\"}}]}\r\n\r\n";
        let whole = collect_text(chat_raw_stream(stream::iter(vec![Ok::<_, Error>(
            Bytes::from(input),
        )])))
        .await;
        assert_eq!(whole, input);
        let byte_chunks: Vec<_> = input
            .as_bytes()
            .iter()
            .map(|b| Ok::<_, Error>(Bytes::copy_from_slice(std::slice::from_ref(b))))
            .collect();
        let bytewise = collect_text(chat_raw_stream(stream::iter(byte_chunks))).await;
        assert_eq!(whole, bytewise);
    }

    #[tokio::test]
    async fn chat_raw_preserves_error_done_and_tool_repair() {
        let input = concat!(
            "data: {\"id\":\"c\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\"}}]}}]}\n\n",
            "data: {\"id\":\"c\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":null,\"type\":null,\"function\":{\"arguments\":\"}\"}}]},\"finish_reason\":\"tool_calls\"}],\"future\":1}\n\n",
            "data: {\"error\":{\"message\":\"boom\"}}\n\n",
            "data: [DONE]\n\n"
        );
        let out = collect_text(chat_raw_stream(stream::iter(vec![Ok::<_, Error>(
            Bytes::from(input),
        )])))
        .await;
        assert!(out.contains("\"id\":\"call_1\""), "{out}");
        assert!(out.contains("\"type\":\"function\""), "{out}");
        assert!(out.contains("\"future\":1"), "{out}");
        assert!(out.contains("\"error\":{\"message\":\"boom\"}"), "{out}");
        assert!(out.contains("data: [DONE]"), "{out}");
    }

    fn anthropic_parity_stream() -> String {
        let tool = |index: usize, id: Option<&str>, name: Option<&str>, args: Option<&str>| {
            let mut tc = json!({"index": index});
            if let Some(id) = id {
                tc["id"] = json!(id);
                tc["type"] = json!("function");
            }
            let mut f = json!({});
            if let Some(name) = name {
                f["name"] = json!(name);
            }
            if let Some(args) = args {
                f["arguments"] = json!(args);
            }
            if f.as_object().is_some_and(|o| !o.is_empty()) {
                tc["function"] = f;
            }
            json!({
                "id": "chatcmpl-abc",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "zai-org/GLM-4.7",
                "choices": [{
                    "index": 0,
                    "delta": {"tool_calls": [tc]},
                    "finish_reason": null
                }]
            })
        };
        let mut stream = String::new();
        for value in [
            chunk(json!({"reasoning": "Let me think"}), None, None),
            chunk(json!({"content": "Hello"}), None, Some(json!({
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "prompt_tokens_details": {"cached_tokens": 4, "cache_write_tokens": 2}
            }))),
            tool(0, Some("chatcmpl-tool-abc"), Some("bash"), Some("{\"cmd\":\"ls\"")),
            tool(0, None, None, Some("}")),
            chunk(json!({}), Some("tool_calls"), None),
        ] {
            stream.push_str(&format!("data: {}\n\n", serde_json::to_string(&value).unwrap()));
        }
        stream.push_str("data: {\"error\":{\"message\":\"boom\"}}\n\ndata: [DONE]\n\n");
        stream
    }

    #[tokio::test]
    async fn messages_stream_adapter_matches_legacy_bytes() {
        let input = anthropic_parity_stream();
        let old = crate::stream_converter::UniversalConverter::new(
            crate::anthropic::AnthropicStreamConverter::new(),
        );
        let old_out = collect_text(old.convert(stream::iter(vec![Ok::<_, Error>(
            Bytes::from(input.clone()),
        )])))
        .await;
        let new_out = collect_text(messages_stream(stream::iter(vec![Ok::<_, Error>(
            Bytes::from(input.clone()),
        )])))
        .await;
        assert_eq!(old_out, new_out);

        // Byte-at-a-time delivery must reconstruct the same events.
        let split = collect_text(messages_stream(stream::iter(split_bytes(
            &input, 1,
        ))))
        .await;
        assert_eq!(split, new_out);
    }

    #[tokio::test]
    async fn responses_stream_adapter_matches_legacy_events() {
        let input = sse(&[
            chunk(json!({"reasoning": "Let me think"}), None, None),
            chunk(json!({"content": "Answer"}), None, None),
            chunk(json!({"tool_calls": [{
                "index": 0,
                "id": "chatcmpl-tool-abc",
                "type": "function",
                "function": {"name": "bash", "arguments": "{\"cmd\":\"ls\""}
            }]}), None, None),
            chunk(json!({}), Some("tool_calls"), None),
            json!({
                "id": "chatcmpl-abc",
                "model": "m",
                "choices": [],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                    "prompt_tokens_details": {
                        "cached_tokens": 4,
                        "cache_write_tokens": 2
                    },
                    "completion_tokens_details": {
                        "reasoning_tokens": 2,
                        "future_output_detail": 6
                    },
                    "cost": "0.003",
                    "future_counter": 7
                }
            }),
        ]);
        let old = crate::stream_converter::UniversalConverter::new(
            crate::responses::ResponsesStreamConverter::new("resp_fixed", "msg_fixed", "m"),
        );
        let old_out = collect_text(old.convert(stream::iter(vec![Ok::<_, Error>(
            Bytes::from(input.clone()),
        )])))
        .await;
        let new_adapter = ResponsesStreamAdapter::new("resp_fixed", "msg_fixed", "m");
        let new_out = collect_text(run_adapter(
            stream::iter(vec![Ok::<_, Error>(Bytes::from(input.clone()))]),
            new_adapter,
        ))
        .await;
        assert_eq!(
            normalize_responses_stream(&old_out),
            normalize_responses_stream(&new_out)
        );
        let split_out = collect_text(run_adapter(
            stream::iter(split_bytes(&input, 1)),
            ResponsesStreamAdapter::new("resp_fixed", "msg_fixed", "m"),
        ))
        .await;
        assert_eq!(
            normalize_responses_stream(&new_out),
            normalize_responses_stream(&split_out)
        );
    }

    fn normalize_responses_stream(text: &str) -> Vec<(String, Value)> {
        let mut events = Vec::new();
        let mut current_event: Option<String> = None;
        let mut id_map: HashMap<String, String> = HashMap::new();
        let mut next_id = 0usize;
        fn walk(value: &mut Value, ids: &mut HashMap<String, String>, next_id: &mut usize) {
            match value {
                Value::String(s) => {
                    if ["rs_", "fc_", "msg_"].iter().any(|prefix| s.starts_with(prefix)) {
                        let mapped = ids
                            .entry(s.clone())
                            .or_insert_with(|| {
                                let id = format!("id_{}", *next_id);
                                *next_id += 1;
                                id
                            })
                            .clone();
                        *s = mapped;
                    }
                }
                Value::Array(items) => {
                    for item in items {
                        walk(item, ids, next_id);
                    }
                }
                Value::Object(obj) => {
                    for key in ["created_at", "completed_at"] {
                        if obj.contains_key(key) {
                            obj.insert(key.to_string(), json!(0));
                        }
                    }
                    for (_, value) in obj.iter_mut() {
                        walk(value, ids, next_id);
                    }
                }
                _ => {}
            }
        }
        for line in text.lines() {
            if let Some(event) = line.strip_prefix("event: ") {
                current_event = Some(event.to_string());
            } else if let Some(payload) = line.strip_prefix("data: ")
                && let Ok(mut value) = serde_json::from_str::<Value>(payload)
            {
                walk(&mut value, &mut id_map, &mut next_id);
                events.push((
                    current_event.take().unwrap_or_default(),
                    value,
                ));
            }
        }
        events
    }

    #[tokio::test]
    async fn translated_streams_forward_errors_and_finalize_on_disconnect() {
        // No finish_reason: disconnect must finalize with end_turn/completed.
        let input = "data: {\"id\":\"chatcmpl-abc\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\ndata: {\"error\":{\"message\":\"boom\"}}\n\n";
        let out = collect_text(messages_stream(stream::iter(vec![Ok::<_, Error>(
            Bytes::from(input),
        )])))
        .await;
        assert!(out.contains("\"error\":{\"message\":\"boom\"}"), "{out}");
        assert!(out.contains("\"stop_reason\":\"end_turn\""), "{out}");
        assert!(!out.contains("\"stop_reason\":\"tool_use\""), "{out}");
        assert!(out.contains("message_stop"), "{out}");

        let input = sse(&[chunk(json!({"content": "hi"}), None, None)]);
        let out = collect_text(responses_stream(
            stream::iter(vec![Ok::<_, Error>(Bytes::from(input))]),
            "m",
        ))
        .await;
        assert!(out.contains("response.completed"), "{out}");

        // Upstream transport errors are yielded, then finalize still emits.
        let items = collect(messages_stream(stream::iter(vec![
            Err::<Bytes, Error>(Error::Upstream("network error".into())),
        ])))
        .await;
        assert_eq!(items.len(), 2);
        assert!(items[0].is_err());
        assert!(
            String::from_utf8_lossy(items[1].as_ref().unwrap())
                .contains("message_stop")
        );
    }

    #[tokio::test]
    async fn trailing_usage_and_done_marker_semantics() {
        let input = format!(
            "{}data: [DONE]\n\n",
            sse(&[chunk(
                json!({"content": "hi"}),
                None,
                Some(json!({
                    "prompt_tokens": 10,
                    "completion_tokens": 3,
                    "total_tokens": 13,
                    "prompt_tokens_details": {"cached_tokens": 4, "cache_write_tokens": 2},
                    "completion_tokens_details": {"reasoning_tokens": 1, "future": 6},
                    "cost": "0.003",
                    "future_counter": 7
                }))
            )])
        );
        let out = collect_text(responses_stream(
            stream::iter(vec![Ok::<_, Error>(Bytes::from(input))]),
            "m",
        ))
        .await;
        assert!(!out.contains("[DONE]"), "{out}");
        assert!(out.contains("\"input_tokens\":10"), "{out}");
        assert!(out.contains("\"cached_tokens\":4"), "{out}");
        assert!(out.contains("\"cache_write_tokens\":2"), "{out}");
        assert!(out.contains("\"reasoning_tokens\":1"), "{out}");
        assert!(out.contains("\"future\":6"), "{out}");
        assert!(out.contains("\"cost\":\"0.003\""), "{out}");
        assert!(out.contains("\"future_counter\":7"), "{out}");
    }
}
