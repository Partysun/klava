use crate::error::Error;
use crate::models::openai::*;
use crate::protocol::stream::{ChatRawAdapter, SseAdapter};
use crate::stream_converter::{ChatChunkConverter, UniversalConverter};
use bytes::Bytes;
use serde_json::Value;
use tokio_stream::Stream;

/// Test compatibility wrapper over the lossless Value Chat stream adapter.
#[derive(Default)]
pub struct OpenaiPassthrough {
    adapter: ChatRawAdapter,
}

impl OpenaiPassthrough {
    pub fn new() -> Self {
        Self::default()
    }

}

impl ChatChunkConverter for OpenaiPassthrough {
    type OutputEvent = Bytes;

    fn process(&mut self, chunk: &StreamChunk) -> Vec<Bytes> {
        let value = serde_json::to_value(chunk).unwrap_or(Value::Null);
        let raw = format!("data: {}\n\n", value).into_bytes();
        let out = self.adapter.on_event(&raw, &value);
        if out.is_empty() {
            Vec::new()
        } else {
            vec![Bytes::from(out)]
        }
    }

    fn serialize(&self, event: &Bytes) -> Vec<u8> {
        event.to_vec()
    }

    fn is_completed(&self) -> bool {
        self.adapter.is_finished()
    }
}

/// Public function to create OpenAI passthrough stream
pub fn openai_passthrough<S>(stream: S) -> impl Stream<Item = Result<Bytes, Error>> + 'static
where
    S: Stream<Item = Result<Bytes, Error>> + Unpin + 'static,
{
    UniversalConverter::new(OpenaiPassthrough::new()).convert(stream)
}

/// Public function for the lossless OpenAI Chat streaming response path.
pub fn openai_raw_passthrough<S>(
    stream: S,
) -> impl Stream<Item = Result<Bytes, Error>> + 'static
where
    S: Stream<Item = Result<Bytes, Error>> + Unpin + 'static,
{
    crate::protocol::stream::chat_raw_stream(stream)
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
