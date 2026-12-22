use std::borrow::Cow;
use std::collections::HashMap;

use crate::error::Error;
use crate::models::openai::*;
use async_stream::stream;
use bytes::Bytes;
use serde_json::{Map, Value};
use tokio_stream::Stream;
use tokio_stream::StreamExt;

/// Universal SSE stream converter
pub struct UniversalConverter<C: ChatChunkConverter> {
    converter: C,
    buffer: Vec<u8>,
}

impl<C: ChatChunkConverter> UniversalConverter<C> {
    pub fn new(converter: C) -> Self {
        Self {
            converter,
            buffer: Vec::new(),
        }
    }

    pub fn convert<S>(self, stream: S) -> impl Stream<Item = Result<Bytes, Error>> + 'static
    where
        S: Stream<Item = Result<Bytes, Error>> + Unpin + 'static,
    {
        let mut this = self;

        stream! {
            tokio::pin!(stream);
            while let Some(result) = stream.next().await {
                let chunk = match result {
                    Ok(c) => c,
                    Err(e) => { yield Err(e); break; }
                };

                if this.buffer.is_empty() {
                    // Fast path: process complete events directly from the
                    // incoming chunk. When the buffer is empty (the common
                    // case for chunks aligned to SSE event boundaries), copying
                    // the whole chunk into the buffer only to drain it again is
                    // wasted work. Only the unconsumed tail is retained.
                    let mut start = 0usize;
                    while let Some(rel) = chunk[start..].windows(2).position(|w| w == b"\n\n") {
                        let end = start + rel + 2;
                        let converted =
                            Self::convert_event(&mut this.converter, &chunk[start..end]);
                        start = end;
                        match converted {
                            Some(event) => {
                                if !event.is_empty() {
                                    yield Ok(Bytes::from(event));
                                }
                            }
                            // Preserve early-return behavior on unparseable /
                            // data-less events: the event is consumed but the
                            // rest waits for the next chunk.
                            None => break,
                        }
                    }
                    if start < chunk.len() {
                        this.buffer.extend_from_slice(&chunk[start..]);
                    }
                } else {
                    this.buffer.extend_from_slice(&chunk);

                    // Process all complete SSE events with a cursor and compact
                    // the buffer once at the end of the chunk. Draining per
                    // event made chunks carrying many small events O(n^2)
                    // because every drain shifted the remaining bytes.
                    let mut start = 0usize;
                    while let Some(rel) = this.buffer[start..]
                        .windows(2)
                        .position(|w| w == b"\n\n")
                    {
                        let end = start + rel + 2;
                        let converted =
                            Self::convert_event(&mut this.converter, &this.buffer[start..end]);
                        start = end;
                        match converted {
                            Some(event) => {
                                if !event.is_empty() {
                                    yield Ok(Bytes::from(event));
                                }
                            }
                            // Preserve the original early-return behavior of
                            // `extract_and_convert` (`?`) on unparseable /
                            // data-less events: the event is consumed but
                            // processing of the rest of this buffer waits for
                            // the next chunk.
                            None => break,
                        }
                    }
                    if start > 0 {
                        this.buffer.drain(..start);
                    }
                }
            }

            if this.converter.is_completed() {
                return;
            }

            if !this.buffer.is_empty() {
                match this.parse_partial() {
                    Some(event) if !event.is_empty() => yield Ok(Bytes::from(event)),
                    Some(_) => {} // Skip empty events
                    None => {
                        tracing::debug!("Dropping unparseable buffer at stream end");
                    }
                }
            }

            // Finalize
            for event in this.converter.finalize() {
                yield Ok(Bytes::from(this.converter.serialize(&event)));
            }
        }
    }

    fn convert_event(converter: &mut C, raw_event: &[u8]) -> Option<Vec<u8>> {
        let data_payload = Self::extract_data_payload(raw_event)?;
        let data_payload = data_payload.as_ref();

        if trim_ascii(data_payload) == b"[DONE]" {
            if converter.forwards_done_marker() {
                return Some(raw_event.to_vec());
            }
            return Some(Vec::new());
        }

        // Never swallow upstream error events: forward them verbatim so the
        // client sees the real error (e.g. OpenRouter's `data: {"error":...}`
        // on upstream provider failure) instead of a truncated stream that the
        // AI SDK misreports as "OpenAI Chat stream ended without finish_reason".
        if Self::is_upstream_error(data_payload) {
            return Some(raw_event.to_vec());
        }

        let chat_chunk: StreamChunk = serde_json::from_slice(data_payload).ok()?;
        let output_events = converter.process(&chat_chunk);
        Some(Self::serialize_events(converter, output_events))
    }

    fn parse_partial(&mut self) -> Option<Vec<u8>> {
        let data_payload = Self::extract_data_payload(&self.buffer)?;
        let data = data_payload.as_ref();

        let is_done = trim_ascii(data) == b"[DONE]";
        if is_done {
            self.buffer.clear();
            if self.converter.forwards_done_marker() {
                return Some(b"data: [DONE]\n\n".to_vec());
            }
            return Some(Vec::new());
        }

        // Forward an upstream error event that arrived without a trailing
        // blank line / at stream end (see extract_and_convert).
        let is_error = Self::is_upstream_error(data);
        if is_error {
            let raw = std::mem::take(&mut self.buffer);
            return Some(raw);
        }

        let chat_chunk: StreamChunk = serde_json::from_slice(data).ok()?;
        self.buffer.clear();

        let output_events = self.converter.process(&chat_chunk);
        Some(Self::serialize_events(&self.converter, output_events))
    }

    /// Serialize converted events, reusing the first event buffer instead of
    /// allocating a fresh result and copying every event into it.
    fn serialize_events(converter: &C, events: Vec<C::OutputEvent>) -> Vec<u8> {
        let mut events = events.into_iter();
        let Some(first) = events.next() else {
            return Vec::new();
        };
        let mut result = converter.serialize(&first);
        for event in events {
            result.extend_from_slice(&converter.serialize(&event));
        }
        result
    }

    fn extract_data_payload(event: &[u8]) -> Option<Cow<'_, [u8]>> {
        let mut single: Option<&[u8]> = None;
        let mut parts: Option<Vec<&[u8]>> = None;

        for line in event.split(|&b| b == b'\n') {
            let line = line.strip_suffix(b"\r").unwrap_or(line);
            if let Some(payload) = line.strip_prefix(b"data:") {
                let trimmed = trim_ascii(payload);
                if !trimmed.is_empty() {
                    if let Some(list) = parts.as_mut() {
                        list.push(trimmed);
                    } else if let Some(first) = single {
                        parts = Some(vec![first, trimmed]);
                    } else {
                        single = Some(trimmed);
                    }
                }
            }
        }

        if let Some(list) = parts {
            Some(Cow::Owned(list.join(&b'\n')))
        } else {
            single.map(Cow::Borrowed)
        }
    }

    /// Whether an SSE `data:` payload is an upstream error event
    /// (`{"error": {...}}`), as emitted by OpenAI-compatible providers such as
    /// OpenRouter when the upstream model provider fails mid-stream.
    ///
    /// Uses a streaming probe that ignores every value outside a top-level
    /// `"error"` key, avoiding building a full `Value` tree for every chunk.
    fn is_upstream_error(payload: &[u8]) -> bool {
        struct ErrorProbe {
            has_error: bool,
        }

        impl<'de> serde::Deserialize<'de> for ErrorProbe {
            fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
            where
                D: serde::Deserializer<'de>,
            {
                struct ProbeVisitor;

                impl<'de> serde::de::Visitor<'de> for ProbeVisitor {
                    type Value = bool;

                    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                        f.write_str("a JSON object")
                    }

                    fn visit_map<A>(self, mut map: A) -> Result<bool, A::Error>
                    where
                        A: serde::de::MapAccess<'de>,
                    {
                        let mut has_error = false;
                        while let Some(key) = map.next_key::<Cow<'de, str>>()? {
                            let _: serde::de::IgnoredAny = map.next_value()?;
                            if key == "error" {
                                has_error = true;
                            }
                        }
                        Ok(has_error)
                    }
                }

                deserializer
                    .deserialize_map(ProbeVisitor)
                    .map(|has_error| ErrorProbe { has_error })
            }
        }

        serde_json::from_slice::<ErrorProbe>(payload)
            .ok()
            .is_some_and(|probe| probe.has_error)
    }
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

pub trait ChatChunkConverter: Send + 'static {
    type OutputEvent;

    /// Process entire chunk (all choices)
    fn process(&mut self, chunk: &StreamChunk) -> Vec<Self::OutputEvent>;

    fn serialize(&self, event: &Self::OutputEvent) -> Vec<u8>;

    /// Whether the converter has emitted its completion event.
    /// UniversalConverter checks this after each process() call to:
    /// - Skip trailing chunks that vLLM/CloudRu sends after finish_reason
    /// - Avoid calling finalize() when the converter already completed
    fn is_completed(&self) -> bool {
        false
    }

    /// Whether a raw upstream `data: [DONE]` event is forwarded verbatim.
    ///
    /// OpenAI Chat streams use it as the terminator. Converted Responses and
    /// Anthropic streams must not forward it: their clients either ignore
    /// `[DONE]` or stop reading at it before the converter's synthetic
    /// completion event arrives.
    fn forwards_done_marker(&self) -> bool {
        true
    }

    fn finalize(&mut self) -> Vec<Self::OutputEvent> {
        Vec::new()
    }
}

/// OpenAI passthrough converter that handles vLLM/CloudRu/Qwen provider quirks:
/// - Duplicate chunks: Same data sent multiple times
/// - Empty choices arrays: After completion, empty choices arrays are sent
/// - Back-to-back chunks: Provider sends duplicate completion data
/// - Null tool call id/type: Providers send id=null/type=null on continuation chunks;
///   we track IDs by index and fill them in so downstream always gets valid strings
/// - Duplicate tool call arguments: Qwen/CloudRu resend the same arguments fragment;
///   we track accumulated args per index and deduplicate by prefix
#[derive(Default)]
pub struct OpenaiConverter {
    last_id: String,
    last_content: String,
    last_reasoning: String,
    /// Maps tool_call index -> id string. Providers send id only on the first chunk
    /// for a tool call; continuation chunks omit it. We stash the id here so we can
    /// fill it back in on downstream serialization (clients expect a string, not null).
    tool_call_ids: HashMap<usize, String>,
    /// Maps tool_call index -> accumulated arguments string. Used for duplicate detection:
    /// if a new args fragment starts with our accumulated args, we emit only the suffix.
    tool_call_args: HashMap<usize, String>,
    completed: bool,
}

impl OpenaiConverter {
    /// Accumulate arguments with duplicate detection for vLLM/CloudRu/Qwen.
    /// Returns the cleaned function call with only the new arguments fragment,
    /// or None if this is a pure duplicate (same content we already have).
    fn dedup_tool_call_args(
        &mut self,
        tc: &DeltaToolCall,
        _is_completion: bool,
    ) -> Option<DeltaFunctionCall> {
        let args = tc.function.as_ref().and_then(|f| f.arguments.as_deref())?;
        if args.is_empty() {
            return tc.function.clone();
        }

        let index = tc.index;
        let accumulated = self.tool_call_args.entry(index).or_default();

        // Fresh start: accept whatever arrives without parsing it as JSON.
        if accumulated.is_empty() {
            accumulated.push_str(args);
            return Some(Self::with_args(tc, args));
        }

        // Fragments: always accept
        let Ok(new_json) = serde_json::from_str::<Value>(args) else {
            accumulated.push_str(args);
            return Some(Self::with_args(tc, args));
        };

        // When accumulated is complete JSON object
        if accumulated.ends_with('}') {
            let trimmed_args = args.trim_start();

            // Continuation fragment starting with comma - skip comma and append delta
            if let Some(delta) = trimmed_args.strip_prefix(',') {
                accumulated.push_str(delta);
                return Some(Self::with_args(tc, delta));
            }

            if trimmed_args.starts_with('{') {
                // Parse accumulated as JSON
                let Ok(acc_json) = serde_json::from_str::<Value>(accumulated) else {
                    // Accumulated is invalid, replace with new
                    accumulated.clear();
                    accumulated.push_str(args);
                    return Some(Self::with_args(tc, args));
                };

                if acc_json.is_object() {
                    // Both are complete JSON objects
                    if acc_json == new_json {
                        // Identical complete objects - skip duplicate
                        return None;
                    }

                    // Different complete objects - extract new keys and append properly
                    let acc_map = acc_json.as_object().unwrap();
                    let new_map = new_json.as_object().unwrap();

                    let mut new_keys = Map::new();
                    for (k, v) in new_map {
                        if !acc_map.contains_key(k) {
                            new_keys.insert(k.clone(), v.clone());
                        }
                    }

                    if new_keys.is_empty() {
                        return None; // All keys exist - duplicate
                    }

                    // FIXED: Instead of string concatenation, build proper merged JSON
                    // Copy accumulated and add new keys
                    let mut merged = acc_json.as_object().unwrap().clone();
                    merged.extend(new_keys);

                    let merged_json = serde_json::to_string(&merged).unwrap_or_default();
                    *accumulated = merged_json;
                    return Some(Self::with_args(tc, accumulated));
                }
            }

            // Other continuation fragments
            accumulated.push_str(trimmed_args);
            return Some(Self::with_args(tc, trimmed_args));
        }

        // Continuation: emit only suffix if new starts with accumulated
        if args.starts_with(accumulated.as_str()) {
            let delta = &args[accumulated.len()..];
            if delta.is_empty() {
                return None;
            }
            accumulated.push_str(delta);
            return Some(Self::with_args(tc, delta));
        }

        // Overlap check: emit only new keys
        let Ok(acc_json) = serde_json::from_str::<Value>(accumulated) else {
            accumulated.push_str(args);
            return Some(Self::with_args(tc, args));
        };

        let (Some(acc_map), Some(new_map)) = (acc_json.as_object(), new_json.as_object()) else {
            return None;
        };

        let mut new_keys = Map::new();
        for (k, v) in new_map {
            if !acc_map.contains_key(k) {
                new_keys.insert(k.clone(), v.clone());
            }
        }

        if new_keys.is_empty() {
            return None;
        }

        // FIXED: Build proper merged JSON instead of string concatenation
        let mut merged = acc_json.as_object().unwrap().clone();
        merged.extend(new_keys);
        let merged_json = serde_json::to_string(&merged).unwrap_or_default();
        *accumulated = merged_json;
        Some(Self::with_args(tc, accumulated))
    }

    fn with_args(tc: &DeltaToolCall, args: &str) -> DeltaFunctionCall {
        DeltaFunctionCall {
            name: tc.function.as_ref().and_then(|f| f.name.clone()),
            arguments: Some(args.to_string()),
        }
    }

    /// Serialize a chunk into an SSE `data:` event without intermediate
    /// `serde_json::to_string` + `format!` allocations.
    fn serialize_chunk(chunk: &StreamChunk) -> Option<Vec<u8>> {
        let mut out = Vec::with_capacity(64);
        out.extend_from_slice(b"data: ");
        if serde_json::to_writer(&mut out, chunk).is_err() {
            return None;
        }
        out.extend_from_slice(b"\n\n");
        Some(out)
    }

    /// Clean up tool calls by removing null id/type values from the last tool call chunk.
    /// CloudRu upstream sends tool calls with id=null/type=null in final completion chunks.
    /// Also validates and repairs JSON arguments (only on completion).
    ///
    /// For non-completion chunks, this does minimal work to avoid breaking incremental streaming.
    /// Only modifies data when changes are actually needed (null id/type on completion, malformed args).
    ///
    /// CRITICAL: On completion chunks (is_completion=true), we DO NOT emit arguments.
    /// The downstream client has already built complete arguments from incremental chunks.
    /// Emitting arguments on completion would create malformed JSON with duplicates.
    fn clean_tool_calls<'a>(
        &mut self,
        chunk: &'a StreamChunk,
        is_completion: bool,
    ) -> Cow<'a, StreamChunk> {
        // Early return if no tool calls to process — reuse the input unchanged
        // instead of deep-cloning the whole chunk for every text delta.
        let tool_calls = match chunk
            .choices
            .first()
            .and_then(|c| c.delta.tool_calls.as_ref())
            .filter(|tcs| !tcs.is_empty())
        {
            Some(tcs) => tcs,
            None => return Cow::Borrowed(chunk),
        };

        let mut cleaned_tcs: Vec<DeltaToolCall> = Vec::with_capacity(tool_calls.len());

        for tc in tool_calls {
            // Cache tool call ID (always), reusing the stored string when it
            // repeats on continuation chunks.
            if let Some(id) = tc.id.as_ref().filter(|id| !id.is_empty()) {
                let cached = self.tool_call_ids.entry(tc.index).or_default();
                if cached.as_str() != id.as_str() {
                    cached.clear();
                    cached.push_str(id);
                }
            }

            // On completion: just mark as completed, don't emit arguments
            // The client has already built full arguments from incremental chunks
            let function = if is_completion {
                // Omit arguments entirely on completion - just pass name through
                tc.function.as_ref().and_then(|f| {
                    f.name.as_ref().map(|name| DeltaFunctionCall {
                        name: Some(name.clone()),
                        arguments: None, // No arguments on completion!
                    })
                })
            } else {
                // For non-completion chunks, deduplicate arguments normally
                let Some(function) = self.dedup_tool_call_args(tc, is_completion) else {
                    continue;
                };
                Self::repair_arguments(&function, tc.index);
                Some(function)
            };

            // Resolve id/type from prior state if null
            let resolved_id = tc
                .id
                .clone()
                .or_else(|| self.tool_call_ids.get(&tc.index).cloned());
            let resolved_type = tc.call_type.clone().or_else(|| {
                self.tool_call_ids
                    .contains_key(&tc.index)
                    .then(|| "function".to_string())
            });

            cleaned_tcs.push(DeltaToolCall {
                index: tc.index,
                id: resolved_id,
                call_type: resolved_type,
                function,
            });
        }

        let mut result = chunk.clone();
        result.choices[0].delta.tool_calls = if cleaned_tcs.is_empty() {
            None
        } else {
            Some(cleaned_tcs)
        };
        Cow::Owned(result)
    }

    // Extracted helper for JSON repair
    fn repair_arguments(func: &DeltaFunctionCall, index: usize) -> Option<DeltaFunctionCall> {
        let args_str = func.arguments.as_ref()?;

        // Already valid? Return as-is
        if serde_json::from_str::<serde::de::IgnoredAny>(args_str).is_ok() {
            return Some(func.clone());
        }

        let trimmed = args_str.trim_end();

        let mut fixes = Vec::new();

        // Fix 1: Period instead of closing brace - replace trailing period with }
        if let Some(rest) = trimmed.strip_suffix('.') {
            fixes.push(format!("{}}}", rest));
        }

        // Fix 2: Append closing brace
        fixes.push(format!("{} }}", trimmed));

        // Fix 3: Replace trailing punctuation with }
        let last_char = trimmed.chars().last();
        if last_char.is_some_and(|c| c == '.' || c == ',' || c == ':') {
            fixes.push(format!("{}}}", &trimmed[..trimmed.len() - 1]));
        }

        // Fix 4: Replace last char with }}
        fixes.push(format!(
            "{}{{}}",
            &trimmed[..trimmed.len().saturating_sub(1)]
        ));

        for fix in &fixes {
            if serde_json::from_str::<serde::de::IgnoredAny>(fix).is_ok() {
                tracing::debug!(
                    "Fixed incomplete arguments for tool call index {index}: \"{args_str}\" -> \"{fix}\""
                );
                return Some(DeltaFunctionCall {
                    name: func.name.clone(),
                    arguments: Some(fix.clone()),
                });
            }
        }

        tracing::debug!(
            "Malformed arguments for tool call index {index} on completion: \"{args_str}\". Replacing with empty object."
        );
        Some(DeltaFunctionCall {
            name: func.name.clone(),
            arguments: Some("{}".to_string()),
        })
    }
}

impl ChatChunkConverter for OpenaiConverter {
    type OutputEvent = Bytes;

    fn process(&mut self, chunk: &StreamChunk) -> Vec<Bytes> {
        if self.completed {
            return Vec::new();
        }

        // Check if choices array is empty (vLLM/CloudRu sends empty arrays after completion)
        if chunk.choices.is_empty() {
            return Vec::new();
        }

        let choice = match chunk.choices.first() {
            Some(c) => c,
            None => return Vec::new(),
        };

        // Check for completion
        if choice.finish_reason.is_some() {
            // Clear accumulated args for all tool calls on completion
            if choice.finish_reason.as_deref() == Some("stop") {
                self.tool_call_args.clear();
            }
            self.completed = true;
            // Clean up tool calls before serialization (remove null id/type values, validate arguments)
            let cleaned_chunk = self.clean_tool_calls(chunk, true);
            // Serialize this chunk as the final one
            return match Self::serialize_chunk(cleaned_chunk.as_ref()) {
                Some(bytes) => vec![Bytes::from(bytes)],
                None => Vec::new(),
            };
        }

        // Detect duplicate chunks by comparing content and tool_calls
        let current_content = choice.delta.content.as_deref().unwrap_or("");
        let current_reasoning = choice.delta.reasoning.as_deref().unwrap_or("");

        // If chunk ID matches and content+tool_calls are identical, skip (duplicate)
        // Tool call argument chunks must never be treated as duplicates since they carry
        // incremental argument fragments with the same id/content/reasoning as the initial chunk.
        let has_tool_calls = choice
            .delta
            .tool_calls
            .as_ref()
            .is_some_and(|tcs| !tcs.is_empty());
        let is_duplicate = !has_tool_calls
            && chunk.id == self.last_id
            && current_content == self.last_content
            && current_reasoning == self.last_reasoning;

        // Update state, reusing the existing String allocations.
        if self.last_id.as_str() != chunk.id.as_str() {
            self.last_id.clear();
            self.last_id.push_str(&chunk.id);
        }
        if self.last_content.as_str() != current_content {
            self.last_content.clear();
            self.last_content.push_str(current_content);
        }
        if self.last_reasoning.as_str() != current_reasoning {
            self.last_reasoning.clear();
            self.last_reasoning.push_str(current_reasoning);
        }

        if is_duplicate {
            return Vec::new();
        }

        // Clean up tool calls before serialization (remove null id/type values)
        let cleaned_chunk = self.clean_tool_calls(chunk, false);

        // Serialize the chunk back to OpenAI SSE format
        match Self::serialize_chunk(cleaned_chunk.as_ref()) {
            Some(bytes) => vec![Bytes::from(bytes)],
            None => Vec::new(),
        }
    }

    fn serialize(&self, event: &Bytes) -> Vec<u8> {
        event.to_vec()
    }

    fn is_completed(&self) -> bool {
        self.completed
    }
}

// Test Converter (Echo)
#[derive(Default)]
pub struct EchoConverter {
    count: usize,
}

impl ChatChunkConverter for EchoConverter {
    type OutputEvent = String;

    fn process(&mut self, chunk: &StreamChunk) -> Vec<String> {
        self.count += 1;
        vec![format!("chunk {}: {}", self.count, chunk.id)]
    }

    fn serialize(&self, event: &String) -> Vec<u8> {
        format!("data: {}\n\n", event).into_bytes()
    }

    fn finalize(&mut self) -> Vec<String> {
        vec![format!("done: processed {} chunks", self.count)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai_stream::OpenaiPassthrough;
    use crate::test_helpers::*;
    use bytes::Bytes;
    use tokio_stream::StreamExt;

    async fn run_converter<C: ChatChunkConverter>(
        converter: UniversalConverter<C>,
        inputs: Vec<Result<Bytes, Error>>,
    ) -> Vec<Vec<u8>> {
        converter
            .convert(tokio_stream::iter(inputs))
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .map(|r| r.expect("stream item should succeed").to_vec())
            .collect()
    }

    fn joined(output: &[Vec<u8>]) -> String {
        output
            .iter()
            .map(|b| String::from_utf8_lossy(b).to_string())
            .collect::<Vec<_>>()
            .join("")
    }

    #[tokio::test]
    async fn test_single_chunk() {
        let input = make_sse_event(&make_chunk("chunk-1", "Hello"));

        let stream = tokio_stream::iter(vec![Ok(input)]);
        let converter = UniversalConverter::new(EchoConverter::default());

        let output: Vec<Result<Bytes, _>> = converter.convert(stream).collect().await;

        assert_eq!(output.len(), 2); // chunk + finalize
        assert!(
            output[0]
                .as_ref()
                .unwrap()
                .windows(b"chunk 1: chunk-1".len())
                .any(|w| w == b"chunk 1: chunk-1")
        );
    }

    #[tokio::test]
    async fn test_multiple_chunks() {
        let inputs = vec![
            Ok(make_sse_event(&make_chunk("chunk-1", "Hello"))),
            Ok(make_sse_event(&make_chunk("chunk-2", " World"))),
            Ok(make_sse_event(&make_done_chunk("chunk-3"))),
        ];

        let stream = tokio_stream::iter(inputs);
        let converter = UniversalConverter::new(EchoConverter::default());

        let output: Vec<Result<Bytes, _>> = converter.convert(stream).collect().await;

        let text = output
            .iter()
            .map(|r| String::from_utf8_lossy(r.as_ref().unwrap()).to_string())
            .collect::<Vec<_>>()
            .join("");

        assert!(text.contains("chunk 1: chunk-1"));
        assert!(text.contains("chunk 2: chunk-2"));
        assert!(text.contains("done: processed 3 chunks"));
    }

    #[tokio::test]
    async fn test_done_marker() {
        let input = Bytes::from("data: [DONE]\n\n");

        let stream = tokio_stream::iter(vec![Ok(input)]);
        let converter = UniversalConverter::new(EchoConverter::default());

        let output: Vec<Result<Bytes, _>> = converter.convert(stream).collect().await;

        assert_eq!(output.len(), 2); // [DONE] passthrough + finalize
        let text = String::from_utf8_lossy(output[0].as_ref().unwrap());
        assert!(text.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_partial_buffer() {
        // Simulate partial data across chunks
        let chunk1 = Bytes::from("data: ");
        let chunk2 = Bytes::from(
            r#"{"id":"test","object":"chat.completion.chunk","created":1,"model":"gpt-4","choices":[{"index":0,"delta":{"content":"Hi"}}]}"#,
        );
        let chunk3 = Bytes::from("\n\n");

        let stream = tokio_stream::iter(vec![Ok(chunk1), Ok(chunk2), Ok(chunk3)]);
        let converter = UniversalConverter::new(EchoConverter::default());

        let output: Vec<Result<Bytes, _>> = converter.convert(stream).collect().await;

        // Should process once we have \n\n
        assert!(!output.is_empty());
    }

    #[tokio::test]
    async fn test_multiple_events_in_one_chunk() {
        let input = format!(
            "data: {}\n\ndata: {}\n\ndata: {}\n\n",
            make_chunk("chunk-1", "Hello"),
            make_chunk("chunk-2", "Middle"),
            make_chunk("chunk-3", "World"),
        );

        let out = run_converter(
            UniversalConverter::new(EchoConverter::default()),
            vec![Ok(Bytes::from(input))],
        )
        .await;
        assert_eq!(out.len(), 4);

        let text = joined(&out);
        assert!(text.contains("chunk 1: chunk-1"));
        assert!(text.contains("chunk 2: chunk-2"));
        assert!(text.contains("chunk 3: chunk-3"));
        assert!(text.contains("done: processed 3 chunks"));
    }

    #[tokio::test]
    async fn test_chunk_boundary_splits_preserve_output() {
        let full = format!(
            "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
            make_chunk("chunk-1", "Hello"),
            make_chunk("chunk-2", "世界"),
        );
        let bytes = full.as_bytes();
        let baseline = run_converter(
            UniversalConverter::new(EchoConverter::default()),
            vec![Ok(Bytes::from(full.clone()))],
        )
        .await;

        // Every possible two-chunk split, including splits inside JSON,
        // inside multi-byte UTF-8, and between the two newlines of an event.
        for split in 1..bytes.len() {
            let chunks = vec![
                Ok(Bytes::copy_from_slice(&bytes[..split])),
                Ok(Bytes::copy_from_slice(&bytes[split..])),
            ];
            let out =
                run_converter(UniversalConverter::new(EchoConverter::default()), chunks).await;
            assert_eq!(out, baseline, "split at byte {split} changed the output");
        }
    }

    #[tokio::test]
    async fn test_multibyte_utf8_split_across_chunks() {
        let content = "héllo 😀 мир";
        let sse = format!("data: {}\n\n", make_chunk("utf8-chunk", content));
        let bytes = sse.as_bytes();

        let baseline = run_converter(
            UniversalConverter::new(OpenaiConverter::default()),
            vec![Ok(Bytes::from(sse.clone()))],
        )
        .await;
        let baseline_text = joined(&baseline);
        assert!(baseline_text.contains(content), "got: {baseline_text}");

        // Split inside the 4-byte emoji across three chunks.
        let emoji_start = sse.find('😀').expect("emoji must be present");
        let chunks = vec![
            Ok(Bytes::copy_from_slice(&bytes[..emoji_start + 1])),
            Ok(Bytes::copy_from_slice(
                &bytes[emoji_start + 1..emoji_start + 3],
            )),
            Ok(Bytes::copy_from_slice(&bytes[emoji_start + 3..])),
        ];
        let out = run_converter(UniversalConverter::new(OpenaiConverter::default()), chunks).await;
        assert_eq!(out, baseline);
        assert!(joined(&out).contains(content));

        // Byte-at-a-time delivery must also reconstruct the event cleanly.
        let byte_chunks = bytes
            .iter()
            .map(|b| Ok(Bytes::copy_from_slice(std::slice::from_ref(b))))
            .collect();
        let out = run_converter(
            UniversalConverter::new(OpenaiConverter::default()),
            byte_chunks,
        )
        .await;
        assert_eq!(out, baseline);
    }

    #[tokio::test]
    async fn test_no_event_chunk_is_buffered_until_completion() {
        let event = format!("data: {}\n\n", make_chunk("held-chunk", "Hi"));
        let bytes = event.as_bytes();
        let split = bytes.len() - 1; // Prefix ends with a single \n, so no event yet.
        assert!(!bytes[..split].windows(2).any(|w| w == b"\n\n"));

        let baseline = run_converter(
            UniversalConverter::new(EchoConverter::default()),
            vec![Ok(Bytes::from(event.clone()))],
        )
        .await;
        let out = run_converter(
            UniversalConverter::new(EchoConverter::default()),
            vec![
                Ok(Bytes::copy_from_slice(&bytes[..split])),
                Ok(Bytes::copy_from_slice(&bytes[split..])),
            ],
        )
        .await;
        assert_eq!(out, baseline);
        assert!(joined(&out).contains("chunk 1: held-chunk"));
    }

    #[tokio::test]
    async fn test_stream_with_no_complete_event_does_not_panic() {
        let out = run_converter(
            UniversalConverter::new(EchoConverter::default()),
            vec![Ok(Bytes::from("not an sse event"))],
        )
        .await;
        assert_eq!(out.len(), 1);
        assert!(joined(&out).contains("done: processed 0 chunks"));
    }

    #[tokio::test]
    async fn test_trailing_event_without_blank_line_is_parsed() {
        let input = format!("data: {}", make_chunk("tail-chunk", "Tail"));
        let out = run_converter(
            UniversalConverter::new(EchoConverter::default()),
            vec![Ok(Bytes::from(input))],
        )
        .await;
        let text = joined(&out);
        assert!(text.contains("chunk 1: tail-chunk"), "got: {text}");
        assert!(text.contains("done: processed 1 chunks"), "got: {text}");
    }

    #[tokio::test]
    async fn test_huge_line_across_chunks() {
        let huge = "x".repeat(256 * 1024);
        let input = format!("data: {}\n\n", make_chunk("huge-chunk", &huge));
        let bytes = input.into_bytes();

        let baseline = run_converter(
            UniversalConverter::new(OpenaiConverter::default()),
            vec![Ok(Bytes::from(bytes.clone()))],
        )
        .await;
        let chunks = bytes
            .chunks(8192)
            .map(|c| Ok(Bytes::copy_from_slice(c)))
            .collect();
        let chunked =
            run_converter(UniversalConverter::new(OpenaiConverter::default()), chunks).await;

        assert_eq!(chunked, baseline);
        assert!(joined(&baseline).contains(&huge));
    }

    #[tokio::test]
    async fn test_many_events_in_single_chunk() {
        const N: usize = 2000;
        let mut input = String::new();
        for i in 0..N {
            input.push_str(&format!(
                "data: {}\n\n",
                make_chunk(&format!("chunk-{i}"), "x")
            ));
        }

        let out = run_converter(
            UniversalConverter::new(EchoConverter::default()),
            vec![Ok(Bytes::from(input))],
        )
        .await;
        assert_eq!(out.len(), N + 1);
        let text = joined(&out);
        assert!(text.contains("chunk 1: chunk-0"));
        assert!(text.contains(&format!("chunk {N}: chunk-{}", N - 1)));
        assert!(text.contains(&format!("done: processed {N} chunks")));
    }

    #[tokio::test]
    async fn test_error_and_done_events_forwarded_verbatim_in_batch() {
        let error = "data: {\"error\":{\"message\":\"upstream provider error\",\"code\":502}}\n\n";
        let done = "data: [DONE]\n\n";
        let input = format!(
            "data: {}\n\ndata: {}\n\n{}{}",
            make_chunk("chunk-a", "A"),
            make_chunk("chunk-b", "B"),
            error,
            done,
        );

        let out = run_converter(
            UniversalConverter::new(OpenaiPassthrough::default()),
            vec![Ok(Bytes::from(input))],
        )
        .await;
        assert!(
            out.iter().any(|b| b == error.as_bytes()),
            "error event must be forwarded verbatim, got: {out:?}"
        );
        assert!(
            out.iter().any(|b| b == done.as_bytes()),
            "DONE event must be forwarded verbatim, got: {out:?}"
        );
        let text = joined(&out);
        assert!(text.contains("\"id\":\"chunk-a\""), "got: {text}");
        assert!(text.contains("\"id\":\"chunk-b\""), "got: {text}");
    }

    #[derive(Default)]
    struct MarkerConverter {
        forwards_done: bool,
        complete_after_process: bool,
        seen: usize,
    }

    impl ChatChunkConverter for MarkerConverter {
        type OutputEvent = String;

        fn process(&mut self, chunk: &StreamChunk) -> Vec<String> {
            self.seen += 1;
            vec![format!("seen {}:{}", self.seen, chunk.id)]
        }

        fn serialize(&self, event: &String) -> Vec<u8> {
            format!("data: {}\n\n", event).into_bytes()
        }

        fn is_completed(&self) -> bool {
            self.complete_after_process && self.seen > 0
        }

        fn forwards_done_marker(&self) -> bool {
            self.forwards_done
        }

        fn finalize(&mut self) -> Vec<String> {
            vec!["finalize".to_string()]
        }
    }

    #[tokio::test]
    async fn test_done_marker_not_forwarded_keeps_processing_batch() {
        let input = format!(
            "data: {}\n\ndata: [DONE]\n\ndata: {}\n\n",
            make_chunk("a", "A"),
            make_chunk("b", "B"),
        );
        let converter = MarkerConverter {
            forwards_done: false,
            complete_after_process: false,
            seen: 0,
        };
        let out = run_converter(
            UniversalConverter::new(converter),
            vec![Ok(Bytes::from(input))],
        )
        .await;
        let text = joined(&out);
        assert!(!text.contains("[DONE]"), "got: {text}");
        assert!(text.contains("seen 1:a"), "got: {text}");
        assert!(text.contains("seen 2:b"), "got: {text}");
        assert!(text.contains("finalize"), "got: {text}");
    }

    #[tokio::test]
    async fn test_is_completed_skips_partial_tail_and_finalize() {
        let input = format!(
            "data: {}\n\ndata: trailing-without-blank-line",
            make_chunk("only", "Only"),
        );
        let converter = MarkerConverter {
            forwards_done: true,
            complete_after_process: true,
            seen: 0,
        };
        let out = run_converter(
            UniversalConverter::new(converter),
            vec![Ok(Bytes::from(input))],
        )
        .await;
        assert_eq!(out.len(), 1);
        let text = joined(&out);
        assert!(text.contains("seen 1:only"), "got: {text}");
        assert!(!text.contains("finalize"), "got: {text}");
        assert!(!text.contains("trailing"), "got: {text}");
    }

    #[test]
    fn test_is_upstream_error_probe_matches_value_semantics() {
        let is_error = UniversalConverter::<EchoConverter>::is_upstream_error;
        assert!(is_error(
            br#"{"error":{"message":"upstream provider error","code":502}}"#
        ));
        assert!(is_error(br#"{"error":null}"#));
        assert!(is_error(br#"{"error":1,"error":2}"#));
        assert!(is_error(br#"{"\u0065rror":{"message":"escaped"}}"#));
        assert!(is_error(br#"{"id":"c","error":"x"}"#));

        assert!(!is_error(br#"{"id":"c","choices":[]}"#));
        assert!(!is_error(br#"{"data":{"error":"nested"}}"#));
        assert!(!is_error(br#"[]"#));
        assert!(!is_error(br#"null"#));
        assert!(!is_error(br#"not json"#));
        assert!(!is_error(br#"{"error":"#));
    }

    #[test]
    fn test_extract_data_payload_single_line_borrows_and_multiline_joins() {
        let raw = b"data: {\"a\":1}\n\n";
        let payload = UniversalConverter::<EchoConverter>::extract_data_payload(raw).unwrap();
        assert!(matches!(payload, Cow::Borrowed(_)));
        assert_eq!(payload.as_ref(), b"{\"a\":1}");

        let multiline = b"data: {\"a\":\r\ndata: 1}\r\n\r\n";
        let payload =
            UniversalConverter::<EchoConverter>::extract_data_payload(multiline).unwrap();
        assert!(matches!(payload, Cow::Owned(_)));
        assert_eq!(payload.as_ref(), b"{\"a\":\n1}");

        assert!(
            UniversalConverter::<EchoConverter>::extract_data_payload(b"event: ping\n\n")
                .is_none()
        );
        assert!(
            UniversalConverter::<EchoConverter>::extract_data_payload(b"data:   \n\n")
                .is_none()
        );
    }

    #[test]
    fn test_openai_converter_serializes_exact_sse_bytes() {
        let chunk: StreamChunk = serde_json::from_str(&make_chunk("c", "héllo 😀")).unwrap();
        let mut converter = OpenaiConverter::default();
        let output = converter.process(&chunk);
        assert_eq!(output.len(), 1);
        let expected = format!("data: {}\n\n", make_chunk("c", "héllo 😀")).into_bytes();
        assert_eq!(output[0].as_ref(), expected.as_slice());
    }

    fn converter_split_stream_chunks() -> Vec<StreamChunk> {
        vec![
            StreamChunk {
                id: "chatcmpl-split".to_string(),
                object: "chat.completion.chunk".to_string(),
                created: 1,
                model: "gpt-4".to_string(),
                choices: vec![StreamChoice {
                    index: 0,
                    delta: Delta {
                        role: Some("assistant".to_string()),
                        content: None,
                        tool_calls: None,
                        reasoning: Some("think ".to_string()),
                    },
                    finish_reason: None,
                    logprobs: None,
                }],
                usage: None,
            },
            StreamChunk {
                id: "chatcmpl-split".to_string(),
                object: "chat.completion.chunk".to_string(),
                created: 1,
                model: "gpt-4".to_string(),
                choices: vec![StreamChoice {
                    index: 0,
                    delta: Delta {
                        role: None,
                        content: Some("héllo 😀 ".to_string()),
                        tool_calls: None,
                        reasoning: None,
                    },
                    finish_reason: None,
                    logprobs: None,
                }],
                usage: None,
            },
            StreamChunk {
                id: "chatcmpl-split".to_string(),
                object: "chat.completion.chunk".to_string(),
                created: 1,
                model: "gpt-4".to_string(),
                choices: vec![StreamChoice {
                    index: 0,
                    delta: Delta {
                        role: None,
                        content: None,
                        reasoning: None,
                        tool_calls: Some(vec![DeltaToolCall {
                            index: 0,
                            id: Some("call_a".to_string()),
                            call_type: Some("function".to_string()),
                            function: Some(DeltaFunctionCall {
                                name: Some("bash".to_string()),
                                arguments: Some("{\"command\":\"".to_string()),
                            }),
                        }]),
                    },
                    finish_reason: None,
                    logprobs: None,
                }],
                usage: None,
            },
            StreamChunk {
                id: "chatcmpl-split".to_string(),
                object: "chat.completion.chunk".to_string(),
                created: 1,
                model: "gpt-4".to_string(),
                choices: vec![StreamChoice {
                    index: 0,
                    delta: Delta {
                        role: None,
                        content: None,
                        reasoning: None,
                        tool_calls: Some(vec![DeltaToolCall {
                            index: 0,
                            id: None,
                            call_type: None,
                            function: Some(DeltaFunctionCall {
                                name: None,
                                arguments: Some("ls\"}".to_string()),
                            }),
                        }]),
                    },
                    finish_reason: None,
                    logprobs: None,
                }],
                usage: None,
            },
            StreamChunk {
                id: "chatcmpl-split".to_string(),
                object: "chat.completion.chunk".to_string(),
                created: 1,
                model: "gpt-4".to_string(),
                choices: vec![StreamChoice {
                    index: 0,
                    delta: Delta::default(),
                    finish_reason: Some("tool_calls".to_string()),
                    logprobs: None,
                }],
                usage: Some(Usage {
                    prompt_tokens: 11,
                    completion_tokens: 7,
                    total_tokens: 18,
                    ..Default::default()
                }),
            },
        ]
    }

    fn chunks_to_sse(chunks: &[StreamChunk]) -> String {
        let mut input = String::new();
        for chunk in chunks {
            input.push_str(&format!(
                "data: {}\n\n",
                serde_json::to_string(chunk).unwrap()
            ));
        }
        input.push_str("data: [DONE]\n\n");
        input
    }

    #[tokio::test]
    async fn test_anthropic_converter_chunk_boundaries_preserve_output() {
        let input = chunks_to_sse(&converter_split_stream_chunks());
        let bytes = input.as_bytes();
        let baseline = run_converter(
            UniversalConverter::new(crate::anthropic::AnthropicStreamConverter::new()),
            vec![Ok(Bytes::from(input.clone()))],
        )
        .await;
        let baseline_text = joined(&baseline);
        assert!(baseline_text.contains("héllo 😀"), "{baseline_text}");
        assert!(baseline_text.contains("message_stop"), "{baseline_text}");

        for size in [1usize, 2, 3, 7, 16, 64] {
            let chunks = bytes
                .chunks(size)
                .map(|c| Ok(Bytes::copy_from_slice(c)))
                .collect();
            let out = run_converter(
                UniversalConverter::new(crate::anthropic::AnthropicStreamConverter::new()),
                chunks,
            )
            .await;
            assert_eq!(out, baseline, "chunk size {size} changed output");
        }
    }

    fn parse_sse_events(text: &str) -> Vec<(String, Value)> {
        text.split("\n\n")
            .filter(|block| !block.is_empty())
            .map(|block| {
                let mut lines = block.lines();
                let event = lines
                    .next()
                    .and_then(|line| line.strip_prefix("event: "))
                    .expect("event line")
                    .to_string();
                let data = lines
                    .next()
                    .and_then(|line| line.strip_prefix("data: "))
                    .expect("data line");
                (event, serde_json::from_str::<Value>(data).unwrap())
            })
            .collect()
    }

    fn normalize_random_ids(value: &mut Value) {
        match value {
            Value::Object(map) => {
                for (key, val) in map.iter_mut() {
                    if (key == "created_at" || key == "completed_at") && val.is_number() {
                        *val = serde_json::json!(0);
                    } else if (key == "id" || key == "item_id")
                        && val
                            .as_str()
                            .is_some_and(|s| s.starts_with("fc_") || s.starts_with("rs_"))
                    {
                        *val = serde_json::json!("<random-id>");
                    } else {
                        normalize_random_ids(val);
                    }
                }
            }
            Value::Array(items) => {
                for item in items {
                    normalize_random_ids(item);
                }
            }
            _ => {}
        }
    }

    #[tokio::test]
    async fn test_responses_converter_chunk_boundaries_preserve_output() {
        let input = chunks_to_sse(&converter_split_stream_chunks());
        let bytes = input.as_bytes();
        let baseline = run_converter(
            UniversalConverter::new(crate::responses::ResponsesStreamConverter::new(
                "resp_split", "msg_split", "gpt-4",
            )),
            vec![Ok(Bytes::from(input.clone()))],
        )
        .await;
        let baseline_text = joined(&baseline);
        assert!(baseline_text.contains("héllo 😀"), "{baseline_text}");
        assert!(baseline_text.contains("response.completed"), "{baseline_text}");
        let mut expected_events = parse_sse_events(&baseline_text);
        for (_, data) in &mut expected_events {
            normalize_random_ids(data);
        }

        for size in [1usize, 2, 3, 7, 16, 64] {
            let chunks = bytes
                .chunks(size)
                .map(|c| Ok(Bytes::copy_from_slice(c)))
                .collect();
            let out = run_converter(
                UniversalConverter::new(crate::responses::ResponsesStreamConverter::new(
                    "resp_split", "msg_split", "gpt-4",
                )),
                chunks,
            )
            .await;
            let mut events = parse_sse_events(&joined(&out));
            for (_, data) in &mut events {
                normalize_random_ids(data);
            }
            assert_eq!(events, expected_events, "chunk size {size} changed output");
        }
    }

    #[tokio::test]
    #[ignore]
    async fn bench_many_events_single_chunk() {
        const N: usize = 20_000;
        let mut input = String::new();
        for i in 0..N {
            input.push_str(&format!(
                "data: {}\n\n",
                make_chunk(&format!("bench-{i}"), "token")
            ));
        }
        let input = Bytes::from(input);
        let started = std::time::Instant::now();
        let out = run_converter(
            UniversalConverter::new(EchoConverter::default()),
            vec![Ok(input)],
        )
        .await;
        let elapsed = started.elapsed();
        assert_eq!(out.len(), N + 1);
        println!(
            "UniversalConverter processed {N} events in {elapsed:?} ({:.0} events/s)",
            N as f64 / elapsed.as_secs_f64()
        );
    }

    #[tokio::test]
    async fn test_tool_call_chunk() {
        let chunk = StreamChunk {
            id: "tool-chunk".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1234567890,
            model: "gpt-4".to_string(),
            choices: vec![StreamChoice {
                index: 0,
                delta: Delta {
                    role: None,
                    content: None,
                    tool_calls: Some(vec![DeltaToolCall {
                        index: 0,
                        id: Some("call_123".to_string()),
                        call_type: Some("function".to_string()),
                        function: Some(DeltaFunctionCall {
                            name: Some("get_weather".to_string()),
                            arguments: Some(r#"{"location": "NYC"}"#.to_string()),
                        }),
                    }]),
                    reasoning: None,
                },
                finish_reason: None,
                logprobs: None,
            }],
            usage: None,
        };

        let input = make_sse_event(&serde_json::to_string(&chunk).unwrap());

        let stream = tokio_stream::iter(vec![Ok(input)]);
        let converter = UniversalConverter::new(EchoConverter::default());

        let output: Vec<Result<Bytes, _>> = converter.convert(stream).collect().await;

        assert!(!output.is_empty());
    }

    #[tokio::test]
    async fn test_error_propagation() {
        let stream = tokio_stream::iter(vec![
            Ok(Bytes::from("data: test\n\n")),
            Err(Error::Upstream("network error".to_string())),
        ]);

        let converter = UniversalConverter::new(EchoConverter::default());
        let output: Vec<Result<Bytes, _>> = converter.convert(stream).collect().await;

        // "test" isn't valid JSON, so extract_and_convert drops it silently;
        // the error breaks the stream, then finalize() runs
        assert_eq!(output.len(), 2);
        assert!(output[0].is_err()); // network error
        assert!(output[1].is_ok()); // finalize event
    }

    /// Upstream error events (`data: {"error": {...}}`) must be forwarded, not
    /// dropped. Before this fix they were silently swallowed, so clients like
    /// opencode saw a truncated stream and misreported it as
    /// "OpenAI Chat stream ended without finish_reason".
    #[tokio::test]
    async fn test_upstream_error_event_is_forwarded() {
        let inputs = vec![
            Ok(Bytes::from(
                "data: {\"error\":{\"message\":\"upstream provider error\",\"code\":502}}\n\n",
            )),
            Ok(Bytes::from("data: [DONE]\n\n")),
        ];
        let stream = tokio_stream::iter(inputs);
        let converter = UniversalConverter::new(OpenaiPassthrough::default());

        let output: Vec<Result<Bytes, _>> = converter.convert(stream).collect().await;
        let text = output
            .iter()
            .map(|r| String::from_utf8_lossy(r.as_ref().unwrap()).to_string())
            .collect::<Vec<_>>()
            .join("");

        assert!(
            text.contains("\"error\""),
            "error event must be forwarded, got: {text}"
        );
        assert!(text.contains("[DONE]"), "got: {text}");
    }

    /// An upstream error event that arrives as the final, trailing (unterminated)
    /// line of the stream must also be forwarded via parse_partial.
    #[tokio::test]
    async fn test_upstream_error_event_trailing_is_forwarded() {
        let inputs = vec![Ok(Bytes::from(
            "data: {\"error\":{\"message\":\"boom\",\"code\":500}}\n",
        ))];
        let stream = tokio_stream::iter(inputs);
        let converter = UniversalConverter::new(OpenaiPassthrough::default());

        let output: Vec<Result<Bytes, _>> = converter.convert(stream).collect().await;
        let text = output
            .iter()
            .map(|r| String::from_utf8_lossy(r.as_ref().unwrap()).to_string())
            .collect::<Vec<_>>()
            .join("");

        assert!(text.contains("\"error\""), "got: {text}");
    }

    /// Test duplicate chunk handling in OpenaiConverter.
    /// Reference log shows same chunk being sent multiple times:
    /// data: {"id":"chatcmpl-8ad8f78f-553d-439e-a2f5-bfeedcf968c7","delta":{"content":"Greeting"}}
    /// data: {"id":"chatcmpl-8ad8f78f-553d-439e-a2f5-bfeedcf968c7","delta":{"content":"Greeting"}}
    #[tokio::test]
    async fn test_vllm_duplicate_chunks() {
        // Create identical chunks with same content
        let chunk1 = make_sse_event(&make_chunk("chatcmpl-dup", "Greeting"));
        let chunk2 = make_sse_event(&make_chunk("chatcmpl-dup", "Greeting"));

        let stream = tokio_stream::iter(vec![Ok(chunk1), Ok(chunk2)]);
        let converter = UniversalConverter::new(OpenaiConverter::default());

        let output: Vec<Result<Bytes, _>> = converter.convert(stream).collect().await;

        // Should only see one output (duplicate filtered)
        assert_eq!(output.len(), 1);

        let first_output = String::from_utf8_lossy(output[0].as_ref().unwrap());
        assert!(first_output.contains("Greeting"));
    }

    /// Test mixed reasoning+content in same chunk (vLLM/CloudRu behavior).
    /// Reference log shows:
    /// "delta":{"content":"G","reasoning":""}
    /// "delta":{"content":"reeting","finish_reason":"stop"}
    #[tokio::test]
    async fn test_vllm_mixed_reasoning_content() {
        let chunk1 = StreamChunk {
            id: "chatcmpl-mixed".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1234567890,
            model: "gpt-4".to_string(),
            choices: vec![StreamChoice {
                index: 0,
                delta: Delta {
                    role: None,
                    content: Some("G".to_string()),
                    tool_calls: None,
                    reasoning: Some("".to_string()),
                },
                finish_reason: None,
                logprobs: None,
            }],
            usage: None,
        };

        let chunk2 = StreamChunk {
            id: "chatcmpl-mixed".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1234567890,
            model: "gpt-4".to_string(),
            choices: vec![StreamChoice {
                index: 0,
                delta: Delta {
                    role: None,
                    content: Some("reeting".to_string()),
                    tool_calls: None,
                    reasoning: None,
                },
                finish_reason: Some("stop".to_string()),
                logprobs: None,
            }],
            usage: None,
        };

        let input1 = make_sse_event(&serde_json::to_string(&chunk1).unwrap());
        let input2 = make_sse_event(&serde_json::to_string(&chunk2).unwrap());

        let stream = tokio_stream::iter(vec![Ok(input1), Ok(input2)]);
        let converter = UniversalConverter::new(OpenaiConverter::default());

        let output: Vec<Result<Bytes, _>> = converter.convert(stream).collect().await;

        // Should process both chunks
        assert_eq!(output.len(), 2);

        let combined = output
            .iter()
            .map(|r| String::from_utf8_lossy(r.as_ref().unwrap()).to_string())
            .collect::<Vec<_>>()
            .join("");

        assert!(combined.contains("\"content\":\"G\""));
        assert!(combined.contains("\"content\":\"reeting\""));
        assert!(combined.contains("\"finish_reason\":\"stop\""));
    }

    /// Test empty choices array after completion.
    /// Reference log shows:
    /// "choices":[],"usage":{"completion_tokens":167}
    #[tokio::test]
    async fn test_vllm_empty_choices_after_completion() {
        let completion_chunk = make_sse_event(&make_done_chunk("chatcmpl-1"));

        // Empty choices array (vLLM/CloudRu sends this after completion)
        let empty_choices = StreamChunk {
            id: "chatcmpl-1".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1234567890,
            model: "gpt-4".to_string(),
            choices: vec![],
            usage: Some(Usage {
                prompt_tokens: 10,
                completion_tokens: 167,
                total_tokens: 177,
                prompt_tokens_details: None,
                completion_tokens_details: None,
                ..Default::default()
            }),
        };

        let import_event = make_sse_event(&serde_json::to_string(&empty_choices).unwrap());

        let stream = tokio_stream::iter(vec![Ok(completion_chunk), Ok(import_event)]);
        let converter = UniversalConverter::new(OpenaiConverter::default());

        let output: Vec<Result<Bytes, _>> = converter.convert(stream).collect().await;

        // Should only see completion chunk, not empty choices
        assert_eq!(output.len(), 1);

        let text = String::from_utf8_lossy(output[0].as_ref().unwrap());
        assert!(text.contains("\"finish_reason\":\"stop\""));
    }

    /// Test incremental tool call argument building.
    /// Reference logs show vLLM sending partial JSON objects that build up.
    /// Some providers send complete objects, some send fragments, some send duplicates.
    #[tokio::test]
    async fn test_vllm_incremental_tool_args() {
        let chunk1 = StreamChunk {
            id: "chatcmpl-tool".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1234567890,
            model: "gpt-4".to_string(),
            choices: vec![StreamChoice {
                index: 0,
                delta: Delta {
                    role: None,
                    content: None,
                    tool_calls: Some(vec![DeltaToolCall {
                        index: 0,
                        id: Some("call_abc".to_string()),
                        call_type: Some("function".to_string()),
                        function: Some(DeltaFunctionCall {
                            name: Some("bash".to_string()),
                            arguments: Some(
                                r#"{"command":"find . -maxdepth 1 -type f | wc -l""#.to_string(),
                            ),
                        }),
                    }]),
                    reasoning: None,
                },
                finish_reason: None,
                logprobs: None,
            }],
            usage: None,
        };

        let chunk2 = StreamChunk {
            id: "chatcmpl-tool".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1234567890,
            model: "gpt-4".to_string(),
            choices: vec![StreamChoice {
                index: 0,
                delta: Delta {
                    role: None,
                    content: None,
                    tool_calls: Some(vec![DeltaToolCall {
                        index: 0,
                        id: None,
                        call_type: None,
                        function: Some(DeltaFunctionCall {
                            name: None,
                            arguments: Some(
                                r#"","description":"Count files in current directory"}"#
                                    .to_string(),
                            ),
                        }),
                    }]),
                    reasoning: None,
                },
                finish_reason: None,
                logprobs: None,
            }],
            usage: None,
        };

        let mut converter = OpenaiConverter::default();

        let output1 = converter.process(&chunk1);
        let output2 = converter.process(&chunk2);
        println!("output1: {:?}", output1);
        println!("output2: {:?}", output2);

        assert_eq!(output1.len(), 1);
        assert_eq!(output2.len(), 1);

        let text1 = String::from_utf8_lossy(&output1[0]);
        let text2 = String::from_utf8_lossy(&output2[0]);

        // The assertions check for DOUBLE-ESCAPED JSON because:
        // 1. `arguments` contains raw JSON: {"command":"..."}
        // 2. When serialized into SSE data: {"arguments":"{\"command\":\"...\"}"}
        // Hence we match \"command\" not "command"
        assert!(text1.contains(r#"\"command\":\"find . -maxdepth 1 -type f | wc -l\""#));
        assert!(text2.contains(r#"",\"description\":\"Count files in current directory\"}"#));
    }

    /// Test tool call completion doesn't forward duplicate completion chunks.
    /// Reference logs show multiple finish_reason chunks being sent:
    /// "finish_reason":"stop","stop_reason":151336
    /// "choices":[],"usage":{"completion_tokens":167}
    #[tokio::test]
    async fn test_vllm_no_duplicate_completions() {
        let completion1 = make_sse_event(&make_done_chunk("chatcmpl-dup-complete"));
        let completion2 = make_sse_event(&make_done_chunk("chatcmpl-dup-complete"));

        let stream = tokio_stream::iter(vec![Ok(completion1), Ok(completion2)]);
        let converter = UniversalConverter::new(OpenaiConverter::default());

        let output: Vec<Result<Bytes, _>> = converter.convert(stream).collect().await;

        // Should only see one completion event (second skipped due to completed flag)
        assert_eq!(output.len(), 1);

        let text = String::from_utf8_lossy(output[0].as_ref().unwrap());
        assert!(text.contains("\"finish_reason\":\"stop\""));
    }

    /// Test that empty marker chunk (reasoning: "") isn't treated as duplicate.
    /// Reference logs show this pattern:
    /// {"delta":{"content":"G","reasoning":""}}
    /// {"delta":{"content":"reeting"}}
    #[tokio::test]
    async fn test_vllm_empty_reasoning_str() {
        let chunk1 = StreamChunk {
            id: "chatcmpl-empty-reasoning".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1234567890,
            model: "gpt-4".to_string(),
            choices: vec![StreamChoice {
                index: 0,
                delta: Delta {
                    role: None,
                    content: Some("Hello".to_string()),
                    tool_calls: None,
                    reasoning: Some("".to_string()),
                },
                finish_reason: None,
                logprobs: None,
            }],
            usage: None,
        };

        let chunk2 = StreamChunk {
            id: "chatcmpl-empty-reasoning".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1234567890,
            model: "gpt-4".to_string(),
            choices: vec![StreamChoice {
                index: 0,
                delta: Delta {
                    role: None,
                    content: Some(" World".to_string()),
                    tool_calls: None,
                    reasoning: None,
                },
                finish_reason: None,
                logprobs: None,
            }],
            usage: None,
        };

        let mut converter = OpenaiConverter::default();

        let output1 = converter.process(&chunk1);
        let output2 = converter.process(&chunk2);

        // Both should be forwarded (not considered duplicates)
        assert_eq!(output1.len(), 1);
        assert_eq!(output2.len(), 1);
    }

    /// Test that reasoning chunks with the same content but different chunk IDs are not deduplicated.
    /// vLLM may restart streams with new IDs.
    #[tokio::test]
    async fn test_vllm_different_ids_not_deduplicated() {
        let chunk1 = make_sse_event(&make_chunk("id-1", "Let me think about this"));
        let chunk2 = make_sse_event(&make_chunk("id-2", "Let me think about this"));

        let stream = tokio_stream::iter(vec![Ok(chunk1), Ok(chunk2)]);
        let converter = UniversalConverter::new(OpenaiConverter::default());

        let output: Vec<Result<Bytes, _>> = converter.convert(stream).collect().await;

        // Both should be forwarded (different IDs, so not duplicates)
        assert_eq!(output.len(), 2);
    }

    /// Test malformed tool arguments without closing brace (vLLM bug).
    /// Reference logs show tool calls sometimes missing the closing }.
    #[tokio::test]
    async fn test_vllm_malformed_tool_args() {
        let chunk = StreamChunk {
            id: "chatcmpl-malformed".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1234567890,
            model: "gpt-4".to_string(),
            choices: vec![StreamChoice {
                index: 0,
                delta: Delta {
                    role: None,
                    content: None,
                    tool_calls: Some(vec![DeltaToolCall {
                        index: 0,
                        id: Some("call_xxx".to_string()),
                        call_type: Some("function".to_string()),
                        function: Some(DeltaFunctionCall {
                            name: Some("bash".to_string()),
                            // Missing closing brace - common vLLM bug
                            arguments: Some(r#"{"command":"ls -la""#.to_string()),
                        }),
                    }]),
                    reasoning: None,
                },
                finish_reason: None,
                logprobs: None,
            }],
            usage: None,
        };

        let mut converter = OpenaiConverter::default();
        let output = converter.process(&chunk);

        // Should still forward the chunk handling happens in higher-level converters (Responses/Anthropic)
        assert_eq!(output.len(), 1);

        let text = String::from_utf8_lossy(&output[0]);
        // The malformed JSON should be present (with JSON-escaped quotes)
        assert!(text.contains(r#"\"command\":\"ls -la\""#));
    }

    /// Integration test using real CloudRu logs (reasoning + tool call).
    /// Tests: reasoning delta →tool call start → incremental args → complete args → finish →
    /// empty choices array post-completion → [DONE] marker.
    ///
    /// Fixture contains authentic provider quirks: null id/type on completion chunk,
    /// incremental JSON building, empty choices after finish_reason.
    #[tokio::test]
    async fn test_cloudru_real_stream() {
        let fixture_path = "tests/fixtures/cloudru_tool_call_stream.jsonl";
        let events = load_fixture_sse_events(fixture_path);

        let stream = tokio_stream::iter(events);
        let converter = UniversalConverter::new(OpenaiConverter::default());

        let output: Vec<Result<Bytes, _>> = converter.convert(stream).collect().await;

        // Verify key behaviors:
        // 1. Empty initial content chunk should be filtered (OpenaiConverter dedup)
        // 2. Reasoning chunks should pass through
        // 3. Tool call chunks should pass through with incremental args
        // 4. Completion chunk with null id/type should be cleaned
        // 5. Empty choices array should be filtered
        // 6. [DONE] should pass through
        let output_bytes: Vec<_> = output.into_iter().filter_map(|r| r.ok()).collect();
        let combined = output_bytes
            .iter()
            .map(|b| String::from_utf8_lossy(b).to_string())
            .collect::<Vec<_>>()
            .join("");

        // Should have reasoning deltas
        assert!(combined.contains("\"reasoning\":\"The"));

        // Should have tool call start
        assert!(combined.contains("\"tool_calls\""));

        // Should have final completed tool call with cleaned id (filled from prior chunk)
        assert!(combined.contains("\"id\":\"chatcmpl-tool-bd7ecfdb179677c9\""));

        // Should have finish_reason
        assert!(combined.contains("\"finish_reason\":\"tool_calls\""));

        // Should NOT have empty choices array (filtered out)
        assert!(!combined.contains("choices\":[]"));

        // Should have [DONE]
        assert!(combined.contains("[DONE]"));
    }

    /// Test that clean_tool_calls removes null id/type from completion chunks.
    /// Reference log shows CloudRu sending:
    ///"tool_calls":[{"id":null,"type":null,"index":3,"function":{...}}]
    #[tokio::test]
    async fn test_cloudu_null_tool_call_fields() {
        let chunk = StreamChunk {
            id: "chatcmpl-null-fields".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1234567890,
            model: "gpt-4".to_string(),
            choices: vec![StreamChoice {
                index: 0,
                delta: Delta {
                    role: None,
                    content: None,
                    tool_calls: Some(vec![DeltaToolCall {
                        index: 3,
                        id: None,
                        call_type: None,
                        function: Some(DeltaFunctionCall {
                            name: None,
                            arguments: Some(
                                r#"{"filePath":
"/Users/yura/Dev/klava/src/cli.rs"}"#
                                    .to_string(),
                            ),
                        }),
                    }]),
                    reasoning: None,
                },
                finish_reason: Some("tool_calls".to_string()),
                logprobs: None,
            }],
            usage: None,
        };

        let mut converter = OpenaiConverter::default();
        let output = converter.process(&chunk);

        // Should process the completion chunk
        assert_eq!(output.len(), 1);

        let text = String::from_utf8_lossy(&output[0]);
        // Should contain completion marker
        assert!(text.contains("finish_reason"));

        // Extract JSON from SSE format: "data: {json}\n\n"
        let json_start = text.find("data: ").unwrap() + 6; // Skip "data: "
        let json_text = text[json_start..].trim();

        // Verify JSON is valid
        let parsed: serde_json::Value = serde_json::from_str(json_text).unwrap();
        assert!(parsed["choices"][0]["delta"]["tool_calls"].is_array());
    }

    /// Test that malformed tool arguments are replaced with empty object on completion.
    /// Reference log shows CloudRu sending malformed JSON with duplicate keys.
    #[tokio::test]
    #[ignore]
    async fn test_malformed_tool_arguments_replaced() {
        let malformed_args = r#"{"filePath":"/Users/yura/Dev/klava/src/config.rs","limit":10,"offset":95{"filePath": "/Users/yura/Dev/klava/src/config.rs", "limit": 10, "offset": 95}"#;

        // First send a normal chunk to set up the tool call ID
        let first_chunk = StreamChunk {
            id: "chatcmpl-malformed-args".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1234567890,
            model: "gpt-4".to_string(),
            choices: vec![StreamChoice {
                index: 0,
                delta: Delta {
                    role: None,
                    content: None,
                    tool_calls: Some(vec![DeltaToolCall {
                        index: 0,
                        id: Some("call_123".to_string()),
                        call_type: Some("function".to_string()),
                        function: Some(DeltaFunctionCall {
                            name: Some("invalid".to_string()),
                            arguments: Some(malformed_args.to_string()),
                        }),
                    }]),
                    reasoning: None,
                },
                finish_reason: Some("tool_calls".to_string()), // This is a completion chunk
                logprobs: None,
            }],
            usage: None,
        };

        let mut converter = OpenaiConverter::default();
        let output = converter.process(&first_chunk);

        // Should process the completion chunk with cleaned arguments
        assert_eq!(output.len(), 1);

        let text = String::from_utf8_lossy(&output[0]);

        // Extract JSON from SSE format: "data: {json}\n\n"
        let json_start = text.find("data: ").unwrap() + 6; // Skip "data: "
        let json_text = text[json_start..].trim();
        println!("{json_text}");

        // Verify JSON is valid
        let parsed: serde_json::Value = serde_json::from_str(json_text).unwrap();
        assert!(parsed["choices"][0]["delta"]["tool_calls"].is_array());

        // Arguments should now be empty object instead of malformed JSON
        let tool_calls = &parsed["choices"][0]["delta"]["tool_calls"];
        let arguments = &tool_calls[0]["function"]["arguments"];

        assert!(arguments.is_string());
        assert_eq!(arguments.as_str().unwrap(), "{}");
    }

    /// Test malformed tool arguments with period instead of closing brace.
    /// Reference error: JSON Parse error: Expected '}
    /// Text: {"command":"ls -la | wc -l","description":"Count files in current directory".
    #[tokio::test]
    #[ignore]
    async fn test_malformed_tool_args_period_instead_of_brace() {
        let malformed_args =
            r#"{"command":"ls -la | wc -l","description":"Count files in current directory"."#;

        let completion_chunk = StreamChunk {
            id: "chatcmpl-period-brace".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1234567890,
            model: "gpt-4".to_string(),
            choices: vec![StreamChoice {
                index: 0,
                delta: Delta {
                    role: None,
                    content: None,
                    tool_calls: Some(vec![DeltaToolCall {
                        index: 0,
                        id: Some("call_789".to_string()),
                        call_type: Some("function".to_string()),
                        function: Some(DeltaFunctionCall {
                            name: Some("bash".to_string()),
                            arguments: Some(malformed_args.to_string()),
                        }),
                    }]),
                    reasoning: None,
                },
                finish_reason: Some("tool_calls".to_string()),
                logprobs: None,
            }],
            usage: None,
        };

        let mut converter = OpenaiConverter::default();
        let output = converter.process(&completion_chunk);

        // Should process the completion chunk with fixed arguments
        assert_eq!(output.len(), 1);

        let text = String::from_utf8_lossy(&output[0]);

        // Extract JSON from SSE format: "data: {json}\n\n"
        let json_start = text.find("data: ").unwrap() + 6;
        let json_text = text[json_start..].trim();

        // Verify JSON is now valid
        let parsed: serde_json::Value = serde_json::from_str(json_text).unwrap();
        assert!(parsed["choices"][0]["delta"]["tool_calls"].is_array());

        // Arguments should be the fixed complete object
        let tool_calls = &parsed["choices"][0]["delta"]["tool_calls"];
        let arguments = &tool_calls[0]["function"]["arguments"];

        assert!(arguments.is_string());
        let args_str = arguments.as_str().unwrap();

        // Should contain the command and description
        let parsed_args: serde_json::Value = serde_json::from_str(args_str).unwrap();
        assert_eq!(parsed_args["command"], "ls -la | wc -l");
        assert_eq!(
            parsed_args["description"],
            "Count files in current directory"
        );
    }
}
