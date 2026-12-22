use crate::error::Error;
use crate::models::openai::*;
use crate::stream_converter::{ChatChunkConverter, UniversalConverter};
use async_stream::stream;
use bytes::Bytes;
use serde_json::{Value, json};
use tokio_stream::{Stream, StreamExt};

/// Minimal OpenAI ChatChunkConverter - pure passthrough with null id/type fix.
/// Handles CloudRu/vLLM sending null id/type on continuation chunks by tracking
/// first occurrence and filling in subsequent chunks.
pub struct OpenaiPassthrough {
    /// Maps tool_call index -> id string
    tool_call_ids: std::collections::HashMap<usize, String>,
    /// Maps tool_call index -> type string
    tool_call_types: std::collections::HashMap<usize, String>,
    completed: bool,
}

impl OpenaiPassthrough {
    pub fn new() -> Self {
        Self {
            tool_call_ids: std::collections::HashMap::new(),
            tool_call_types: std::collections::HashMap::new(),
            completed: false,
        }
    }

    /// Fill in null id/type for tool calls based on prior chunks
    fn fix_null_fields(&mut self, chunk: &StreamChunk) -> StreamChunk {
        let Some(choice) = chunk.choices.first() else {
            return chunk.clone();
        };

        let Some(tool_calls) = choice.delta.tool_calls.as_ref() else {
            return chunk.clone();
        };

        let fixed_calls: Vec<DeltaToolCall> = tool_calls
            .iter()
            .map(|tc| {
                // Cache id/type when present
                if let Some(id) = tc.id.as_ref().filter(|i| !i.is_empty()) {
                    self.tool_call_ids.insert(tc.index, id.clone());
                }
                if let Some(call_type) = tc.call_type.as_ref().filter(|t| !t.is_empty()) {
                    self.tool_call_types.insert(tc.index, call_type.clone());
                }

                DeltaToolCall {
                    id: tc
                        .id
                        .clone()
                        .or_else(|| self.tool_call_ids.get(&tc.index).cloned()),
                    call_type: tc
                        .call_type
                        .clone()
                        .or_else(|| self.tool_call_types.get(&tc.index).cloned()),
                    ..tc.clone()
                }
            })
            .collect();

        let mut result = chunk.clone();
        result.choices[0].delta.tool_calls = Some(fixed_calls);
        result
    }

    fn serialize_chunk(&self, chunk: &StreamChunk) -> Vec<Bytes> {
        match serde_json::to_string(chunk) {
            Ok(json_str) => vec![Bytes::from(format!("data: {}\n\n", json_str))],
            Err(_) => Vec::new(),
        }
    }
}

impl Default for OpenaiPassthrough {
    fn default() -> Self {
        Self::new()
    }
}

impl ChatChunkConverter for OpenaiPassthrough {
    type OutputEvent = Bytes;

    fn process(&mut self, chunk: &StreamChunk) -> Vec<Bytes> {
        // A usage-bearing chunk is the only source of billed cost in a stream.
        // Gateways send it either as a `choices: []` chunk or attached to a
        // repeat of the finish chunk, and always *after* the finish chunk, so
        // it must be forwarded even once this converter has completed.
        let has_usage = chunk.usage.is_some();

        // Empty-choices chunks without usage carry nothing for the client.
        if chunk.choices.is_empty() {
            return if has_usage {
                self.serialize_chunk(chunk)
            } else {
                Vec::new()
            };
        }

        // Skip trailing chunks after completion, except the usage-bearing one.
        if self.completed && !has_usage {
            return Vec::new();
        }

        // Check completion
        if let Some(reason) = chunk
            .choices
            .first()
            .and_then(|c| c.finish_reason.as_deref())
            && (reason == "stop" || reason == "tool_calls" || reason == "length")
        {
            self.completed = true;
        }

        // Fix null id/type for tool calls
        let fixed_chunk = self.fix_null_fields(chunk);

        // Serialize back - even if completed (passthrough should send final chunk)
        self.serialize_chunk(&fixed_chunk)
    }

    fn serialize(&self, event: &Bytes) -> Vec<u8> {
        event.to_vec()
    }

    fn is_completed(&self) -> bool {
        self.completed
    }
}

/// Public function to create OpenAI passthrough stream
pub fn openai_passthrough<S>(stream: S) -> impl Stream<Item = Result<Bytes, Error>> + 'static
where
    S: Stream<Item = Result<Bytes, Error>> + Unpin + 'static,
{
    let converter = OpenaiPassthrough::new();
    let universal = UniversalConverter::new(converter);
    universal.convert(stream)
}

/// Lossless OpenAI Chat SSE passthrough.
///
/// Forward upstream events byte-for-byte (preserving fields this version of
/// klava does not model) and only rewrite a chunk when the CloudRu/vLLM null
/// tool-call id/type quirk needs fixing. Drops empty-choice trailing chunks
/// without usage and trailing chunks after completion, like [`OpenaiPassthrough`].
#[derive(Default)]
struct RawPassthroughState {
    tool_call_ids: std::collections::HashMap<u64, String>,
    tool_call_types: std::collections::HashMap<u64, String>,
    completed: bool,
}

fn extract_raw_data_payload(event: &[u8]) -> Option<Vec<u8>> {
    let mut parts = Vec::new();
    for line in event.split(|&b| b == b'\n') {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if let Some(payload) = line.strip_prefix(b"data:") {
            let payload = payload
                .iter()
                .position(|b| !b.is_ascii_whitespace())
                .map(|i| &payload[i..])
                .unwrap_or(&[]);
            let end = payload
                .iter()
                .rposition(|b| !b.is_ascii_whitespace())
                .map(|i| i + 1)
                .unwrap_or(0);
            if end > 0 {
                parts.push(&payload[..end]);
            }
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(&b'\n'))
    }
}

/// Rewrite null tool-call id/type from prior chunks. Returns true if mutated.
fn fix_raw_tool_calls(v: &mut Value, state: &mut RawPassthroughState) -> bool {
    let Some(choices) = v.get_mut("choices").and_then(Value::as_array_mut) else {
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
            if tc.get("id").is_some_and(Value::is_null) {
                tc.as_object_mut().map(|o| o.remove("id"));
                changed = true;
            }
            if tc.get("type").is_some_and(Value::is_null) {
                tc.as_object_mut().map(|o| o.remove("type"));
                changed = true;
            }
        }
    }
    changed
}

/// Return the bytes to forward for one complete SSE event, or empty to drop.
fn process_raw_event(event: &[u8], state: &mut RawPassthroughState) -> Vec<u8> {
    let Some(payload) = extract_raw_data_payload(event) else {
        return event.to_vec();
    };
    if payload == b"[DONE]" {
        return event.to_vec();
    }
    let Ok(mut v) = serde_json::from_slice::<Value>(&payload) else {
        // Unknown/non-JSON event: pass through rather than truncate the stream.
        return event.to_vec();
    };
    if v.get("error").is_some_and(|err| !err.is_null()) {
        return event.to_vec();
    }
    let has_usage = v.get("usage").is_some_and(|u| !u.is_null());
    let choices = v.get("choices").and_then(Value::as_array);
    let empty_choices = choices.is_some_and(|c| c.is_empty());
    if empty_choices && !has_usage {
        return Vec::new();
    }
    if state.completed && !has_usage {
        return Vec::new();
    }
    if let Some(first) = choices.and_then(|c| c.first())
        && let Some(reason) = first.get("finish_reason").and_then(Value::as_str)
        && matches!(reason, "stop" | "tool_calls" | "length")
    {
        state.completed = true;
    }
    if fix_raw_tool_calls(&mut v, state) {
        let mut out = Vec::with_capacity(event.len() + 16);
        out.extend_from_slice(b"data: ");
        out.extend_from_slice(&serde_json::to_vec(&v).unwrap_or_default());
        out.extend_from_slice(b"\n\n");
        out
    } else {
        event.to_vec()
    }
}

/// Public function for the lossless OpenAI Chat streaming response path.
pub fn openai_raw_passthrough<S>(
    stream: S,
) -> impl Stream<Item = Result<Bytes, Error>> + 'static
where
    S: Stream<Item = Result<Bytes, Error>> + Unpin + 'static,
{
    stream! {
        tokio::pin!(stream);
        let mut buffer: Vec<u8> = Vec::new();
        let mut state = RawPassthroughState::default();
        while let Some(result) = stream.next().await {
            let chunk = match result {
                Ok(c) => c,
                Err(e) => {
                    yield Err(e);
                    break;
                }
            };
            buffer.extend_from_slice(&chunk);
            let mut out = Vec::new();
            // Cursor scan + single compaction: avoids O(n^2) drain shifts when
            // one chunk carries many small SSE events.
            let mut start = 0usize;
            while let Some(rel) = buffer[start..].windows(2).position(|w| w == b"\n\n") {
                let end = start + rel + 2;
                out.extend_from_slice(&process_raw_event(&buffer[start..end], &mut state));
                start = end;
            }
            if start > 0 {
                buffer.drain(..start);
            }
            if !out.is_empty() {
                yield Ok(Bytes::from(out));
            }
        }
        if !buffer.is_empty() {
            let tail = std::mem::take(&mut buffer);
            let out = process_raw_event(&tail, &mut state);
            if !out.is_empty() {
                yield Ok(Bytes::from(out));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::*;
    use bytes::Bytes;
    use futures::stream::{StreamExt, iter};

    #[tokio::test]
    async fn test_malformed_tool_args_text_handling() {
        // Simulate the bug: "arguments" field contains text instead of valid JSON
        // This happens when CloudRu/GLM sends invalid JSON with extra characters
        let mut converter = OpenaiPassthrough::new();

        // First chunk: normal tool call start
        let chunk1 = StreamChunk {
            id: "test-id".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 123,
            model: "test-model".to_string(),
            choices: vec![StreamChoice {
                index: 0,
                delta: Delta {
                    role: None,
                    content: None,
                    tool_calls: Some(vec![DeltaToolCall {
                        index: 0,
                        id: Some("tool".to_string()),
                        call_type: Some("function".to_string()),
                        function: Some(DeltaFunctionCall {
                            name: Some("bash".to_string()),
                            arguments: None,
                        }),
                    }]),
                    reasoning: None,
                },
                logprobs: None,
                finish_reason: None,
            }],
            usage: None,
        };

        // Process first chunk - should cache id and type
        let events1 = converter.process(&chunk1);
        assert!(!events1.is_empty(), "First chunk should produce events");

        // Second chunk: malformed arguments (contains a period at the end)
        // This simulates CloudRu's bug: "{"command":"ls","description":"test"}." instead of valid JSON
        let chunk2 = StreamChunk {
            id: "test-id".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 123,
            model: "test-model".to_string(),
            choices: vec![StreamChoice {
                index: 0,
                delta: Delta {
                    role: None,
                    content: None,
                    reasoning: None,
                    tool_calls: Some(vec![DeltaToolCall {
                        index: 0,
                        id: None,        // Null id on continuation - should be filled in
                        call_type: None, // Null type on continuation - should be filled in
                        function: Some(DeltaFunctionCall {
                            name: None,
                            arguments: Some(
                                "{\"command\":\"ls\",\"description\":\"test\"}.".to_string(),
                            ),
                        }),
                    }]),
                },
                logprobs: None,
                finish_reason: Some("tool_calls".to_string()),
            }],
            usage: None,
        };

        // This should handle the malformed text without crashing
        let events2 = converter.process(&chunk2);
        println!("events: {:?}", events2);
        assert!(
            !events2.is_empty(),
            "Second chunk should produce events even with malformed arguments"
        );

        println!("converter: {:?}", converter.is_completed());

        // Verify completion state
        assert!(converter.is_completed(), "Should be marked as completed");
    }

    #[tokio::test]
    async fn test_usage_chunk_after_completion_is_forwarded() {
        let mut converter = OpenaiPassthrough::new();

        let finish = StreamChunk {
            id: "test-id".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1,
            model: "test-model".to_string(),
            choices: vec![StreamChoice {
                index: 0,
                delta: Delta::default(),
                finish_reason: Some("stop".to_string()),
                logprobs: None,
            }],
            usage: None,
        };
        assert!(!converter.process(&finish).is_empty());
        assert!(converter.is_completed());

        // Gateways send the usage chunk after finish_reason; the completion
        // guard must not swallow the only chunk that carries billed cost.
        let usage = StreamChunk {
            id: "test-id".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1,
            model: "test-model".to_string(),
            choices: vec![],
            usage: Some(Usage {
                prompt_tokens: 5,
                completion_tokens: 3,
                total_tokens: 8,
                ..Default::default()
            }),
        };

        let events = converter.process(&usage);
        assert_eq!(events.len(), 1, "usage chunk should be forwarded");
        let text = String::from_utf8(events[0].to_vec()).unwrap();
        assert!(text.contains("\"prompt_tokens\":5"), "got: {text}");
        assert!(text.contains("\"choices\":[]"), "got: {text}");
    }

    #[tokio::test]
    async fn test_usage_attached_to_repeated_finish_chunk_is_forwarded() {
        // Real gateway order: a finish chunk, then another finish chunk that
        // carries `usage`. The second one must survive the completion guard,
        // while a later usage-less duplicate is still dropped.
        let mut converter = OpenaiPassthrough::new();
        let finish = |usage: Option<Usage>| StreamChunk {
            id: "test-id".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1,
            model: "test-model".to_string(),
            choices: vec![StreamChoice {
                index: 0,
                delta: Delta::default(),
                finish_reason: Some("stop".to_string()),
                logprobs: None,
            }],
            usage,
        };

        assert_eq!(converter.process(&finish(None)).len(), 1);
        assert!(converter.is_completed());

        let mut usage = Usage {
            prompt_tokens: 123,
            completion_tokens: 45,
            total_tokens: 168,
            ..Default::default()
        };
        usage
            .extra
            .insert("cost".to_string(), serde_json::json!("0.012345"));
        let events = converter.process(&finish(Some(usage)));
        assert_eq!(events.len(), 1, "usage-bearing finish chunk was dropped");
        let text = String::from_utf8(events[0].to_vec()).unwrap();
        assert!(text.contains("\"cost\":\"0.012345\""), "got: {text}");

        // A plain trailing finish chunk is still filtered.
        assert!(converter.process(&finish(None)).is_empty());
    }

    #[tokio::test]
    async fn test_empty_choices_chunk_without_usage_is_dropped() {
        let mut converter = OpenaiPassthrough::new();
        let chunk = StreamChunk {
            id: "test-id".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1,
            model: "test-model".to_string(),
            choices: vec![],
            usage: None,
        };
        assert!(converter.process(&chunk).is_empty());
    }

    #[tokio::test]
    async fn test_openai_passthrough_with_malformed_fixture() {
        // Test with actual fixture data that would normally cause issues
        let fixture_data = r#"data: {"id":"test-id","object":"chat.completion.chunk","created":123,"model":"test","choices":[{"index":0,"delta":{"role":"assistant"}}]}

data: {"id":"test-id","object":"chat.completion.chunk","created":123,"model":"test","choices":[{"index":0,"delta":{"tool_calls":[{"id":"tool","type":"function","index":0,"function":{"name":"bash","arguments":""}}]}}]}

data: {"id":"test-id","object":"chat.completion.chunk","created":124,"model":"test","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"command\":\"ls\"}"}}]}}]}

data: {"id":"test-id","object":"chat.completion.chunk","created":125,"model":"test","choices":[{"index":0,"delta":{"tool_calls":[{"id":null,"type":null,"index":0,"function":{"name":null,"arguments":"{\"description\":\"test\"}."}}]}],"finish_reason":"tool_calls"}]}

data: [DONE]

"#;

        let stream = iter(
            fixture_data
                .lines()
                .filter(|line| !line.is_empty())
                .map(|line| Ok(Bytes::from(line.to_string() + "\n\n"))),
        );

        let result_stream = openai_passthrough(stream);
        let mut pinned_stream = Box::pin(result_stream);
        let mut results = Vec::new();

        while let Some(result) = pinned_stream.next().await {
            match result {
                Ok(bytes) => {
                    let text = String::from_utf8_lossy(&bytes);
                    results.push(text.to_string());
                }
                Err(e) => panic!("Unexpected error: {}", e),
            }
        }

        // Should process all events without crashing
        assert!(!results.is_empty(), "Should process some events");

        // Check for [DONE] marker
        assert!(
            results.iter().any(|r| r.contains("[DONE]")),
            "Should include [DONE] marker"
        );
    }

    #[tokio::test]
    async fn test_cloudru_example_stream() {
        let fixture_path = "tests/fixtures/cloudru_malformed_tool_args.jsonl";
        let events = load_fixture_sse_events(fixture_path);
        let stream = tokio_stream::iter(events);
        let converter = UniversalConverter::new(OpenaiPassthrough::default());

        let output: Vec<Result<Bytes, _>> = converter.convert(stream).collect().await;
        let output_bytes: Vec<_> = output.into_iter().filter_map(|r| r.ok()).collect();
        let combined = output_bytes
            .iter()
            .map(|b| String::from_utf8_lossy(b).to_string())
            .collect::<Vec<_>>()
            .join("");

        println!("Combined output: {}", combined);
        println!("Combined length: {}", combined.len());
        // Should have reasoning deltas
        assert!(
            combined.contains("\"reasoning\":\"The"),
            "Missing reasoning content in combined output"
        );

        // Should have tool call start
        assert!(combined.contains("\"tool_calls\""));

        // Should have final completed tool call with cleaned id (filled from prior chunk)
        assert!(combined.contains("\"id\":\"chatcmpl-tool-malformed\""));

        // Should have finish_reason
        // TODO:
        // assert!(combined.contains("\"finish_reason\":\"tool_calls\""));
        //
        // // Should NOT have empty choices array (filtered out)
        // assert!(!combined.contains("choices\":[]"));
        //
        // // Should have [DONE]
        // assert!(combined.contains("[DONE]"));
    }

    #[tokio::test]
    async fn test_raw_passthrough_preserves_new_fields_and_fixes_null_tool_ids() {
        let input = concat!(
            "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\"}}]},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":null,\"type\":null,\"function\":{\"arguments\":\"\\\"a\\\":1}\"}}]},\"finish_reason\":\"tool_calls\"}],\"service_tier\":\"flexible\",\"choices_extra\":{\"x\":1}}\n\n",
            "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\",\"refusal\":\"no\"},\"finish_reason\":null,\"logprobs\":{\"content\":[]}}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":1,\"future_metric\":{\"x\":1}}}\n\n",
            "data: [DONE]\n\n"
        );
        let stream = iter(vec![Ok::<Bytes, Error>(Bytes::from(input))]);
        let out: Vec<_> = openai_raw_passthrough(stream)
            .filter_map(|r| async move { r.ok() })
            .collect()
            .await;
        let text: String = out
            .iter()
            .map(|b| String::from_utf8_lossy(b).to_string())
            .collect();
        // Null id/type filled from the first tool-call chunk.
        assert!(text.contains("\"id\":\"call_1\""), "{text}");
        assert!(text.contains("\"type\":\"function\""), "{text}");
        // Unknown/new fields survive intact.
        assert!(text.contains("\"service_tier\":\"flexible\""), "{text}");
        assert!(text.contains("\"choices_extra\":{\"x\":1}"), "{text}");
        assert!(text.contains("\"refusal\":\"no\""), "{text}");
        assert!(text.contains("\"logprobs\":{\"content\":[]}"), "{text}");
        assert!(text.contains("\"future_metric\":{\"x\":1}"), "{text}");
        assert!(text.contains("[DONE]"), "{text}");
    }

    #[tokio::test]
    async fn test_raw_passthrough_chunk_boundaries_preserve_output() {
        let input = concat!(
            "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"héllo 😀\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\"}}]},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":null,\"type\":null,\"function\":{\"arguments\":\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        let collect_text = |stream: Vec<Result<Bytes, Error>>| async move {
            let out: Vec<_> = openai_raw_passthrough(iter(stream))
                .filter_map(|r| async move { r.ok() })
                .collect()
                .await;
            out.iter()
                .map(|b| String::from_utf8_lossy(b).to_string())
                .collect::<String>()
        };

        let whole = collect_text(vec![Ok(Bytes::from(input))]).await;
        let split_stream: Vec<Result<Bytes, Error>> = input
            .as_bytes()
            .chunks(7)
            .map(|c| Ok(Bytes::copy_from_slice(c)))
            .collect();
        let split = collect_text(split_stream).await;

        assert_eq!(split, whole);
        assert!(whole.contains("héllo 😀"), "{whole}");
        assert!(whole.contains("\"id\":\"call_1\""), "{whole}");
        assert!(whole.contains("\"type\":\"function\""), "{whole}");
        assert!(whole.contains("[DONE]"), "{whole}");
    }
}
