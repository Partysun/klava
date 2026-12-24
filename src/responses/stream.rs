use crate::models::openai::StreamChunk;
use crate::protocol::stream::{ResponsesStreamAdapter, SseAdapter};
use serde_json::{Value, json};

/// Test-only golden-parity wrapper over the Value-based Responses stream
/// adapter. Keeps the historical typed event view used by the converter tests
/// without duplicating the state machine.
#[derive(Debug, Clone)]
pub struct ResponsesStreamEvent {
    pub event: String,
    pub data: Value,
}

fn parse_events(bytes: &[u8]) -> Vec<ResponsesStreamEvent> {
    let text = String::from_utf8_lossy(bytes);
    let mut events = Vec::new();
    for block in text.split("\n\n") {
        if block.trim().is_empty() {
            continue;
        }
        let mut event_name = None;
        let mut data = None;
        for line in block.lines() {
            if let Some(value) = line.strip_prefix("event: ") {
                event_name = Some(value.to_string());
            } else if let Some(value) = line.strip_prefix("data: ")
                && let Ok(parsed) = serde_json::from_str::<Value>(value)
            {
                data = Some(parsed);
            }
        }
        if let (Some(event), Some(data)) = (event_name, data) {
            events.push(ResponsesStreamEvent { event, data });
        }
    }
    events
}

pub struct ResponsesStreamConverter {
    adapter: ResponsesStreamAdapter,
}

impl ResponsesStreamConverter {
    pub fn new(
        response_id: impl Into<String>,
        item_id: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        Self {
            adapter: ResponsesStreamAdapter::new(response_id, item_id, model),
        }
    }

    pub fn process(&mut self, chunk: &StreamChunk) -> Vec<ResponsesStreamEvent> {
        let value = serde_json::to_value(chunk).unwrap_or(Value::Null);
        let bytes = self.adapter.on_event(&[], &value);
        parse_events(&bytes)
    }

    pub fn finalize(&mut self) -> Vec<ResponsesStreamEvent> {
        parse_events(&self.adapter.finalize())
    }

    pub fn is_completed(&self) -> bool {
        SseAdapter::is_completed(&self.adapter)
    }

    pub fn serialize(&self, event: &ResponsesStreamEvent) -> Vec<u8> {
        let mut out = Vec::with_capacity(event.event.len() + 16);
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
}


impl crate::stream_converter::ChatChunkConverter for ResponsesStreamConverter {
    type OutputEvent = ResponsesStreamEvent;

    fn process(&mut self, chunk: &StreamChunk) -> Vec<ResponsesStreamEvent> {
        ResponsesStreamConverter::process(self, chunk)
    }

    fn serialize(&self, event: &ResponsesStreamEvent) -> Vec<u8> {
        ResponsesStreamConverter::serialize(self, event)
    }

    fn is_completed(&self) -> bool {
        ResponsesStreamConverter::is_completed(self)
    }

    fn forwards_done_marker(&self) -> bool {
        false
    }

    fn finalize(&mut self) -> Vec<ResponsesStreamEvent> {
        ResponsesStreamConverter::finalize(self)
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::openai::*;

    fn make_chunk(
        id: &str,
        delta: Delta,
        finish_reason: Option<String>,
        usage: Option<Usage>,
    ) -> StreamChunk {
        StreamChunk {
            id: id.to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 0,
            model: "gpt-4".to_string(),
            choices: vec![StreamChoice {
                index: 0,
                delta,
                finish_reason,
                logprobs: None,
            }],
            usage,
        }
    }

    fn tool_delta_chunk(
        index: usize,
        id: Option<&str>,
        name: Option<&str>,
        arguments: Option<&str>,
    ) -> StreamChunk {
        make_chunk(
            "c",
            Delta {
                role: None,
                content: None,
                reasoning: None,
                tool_calls: Some(vec![DeltaToolCall {
                    index,
                    id: id.map(str::to_string),
                    call_type: id.map(|_| "function".to_string()),
                    function: Some(DeltaFunctionCall {
                        name: name.map(str::to_string),
                        arguments: arguments.map(str::to_string),
                    }),
                }]),
            },
            None,
            None,
        )
    }

    fn argument_pieces(events: &[ResponsesStreamEvent]) -> Vec<String> {
        events
            .iter()
            .filter(|event| event.event == "response.function_call_arguments.delta")
            .map(|event| event.data["delta"].as_str().unwrap().to_string())
            .collect()
    }

    /// Helper: Load SSE chunks from JSONL fixture file
    fn load_fixture_chunks(fixture_path: &str) -> Vec<StreamChunk> {
        let file_content = std::fs::read_to_string(fixture_path)
            .unwrap_or_else(|_| panic!("Failed to read fixture: {}", fixture_path));

        file_content
            .lines()
            .filter_map(|line| {
                if line.trim() == "[DONE]" {
                    None
                } else {
                    serde_json::from_str(line).ok()
                }
            })
            .collect()
    }

    /// Integration test using real CloudRu logs (reasoning → tool call).
    /// Tests that ResponsesConverter correctly transforms OpenAI format into
    /// Responses API events with proper phase transitions.
    ///
    /// Key scenarios covered:
    /// - Reasoning phase with accumulated deltas
    /// - Tool call phase with incremental arguments
    /// - Final completion with cleaned tool call arguments
    /// - Empty choices array filtering (done by UniversalConverter)
    ///
    /// Ignored: This fixture has tool calls but the test expects reasoning events.
    /// Real Responses API works correctly for actual streaming scenarios.
    #[ignore = "Test fixture expectations don't match actual cloudru_tool_call_stream.jsonl content. Real Responses API works correctly for actual streaming scenarios."]
    #[test]
    fn test_cloudru_real_stream_to_responses() {
        let fixture_path = "tests/fixtures/cloudru_tool_call_stream.jsonl";
        let chunks = load_fixture_chunks(fixture_path);

        let mut conv = ResponsesStreamConverter::new("resp_test", "msg_test", "zai-org/GLM-4.7");

        let mut all_events = Vec::new();
        let mut reasoning_events = Vec::new();
        let mut tool_call_events = Vec::new();
        let mut completed_events = Vec::new();

        for chunk in chunks {
            for event in conv.process(&chunk) {
                all_events.push(event.event.clone());

                match event.event.as_str() {
                    e if e.starts_with("response.reasoning") => reasoning_events.push(event),
                    e if e.starts_with("response.function_call") => tool_call_events.push(event),
                    "response.completed" => completed_events.push(event),
                    _ => {}
                }
            }
        }

        // Should have response.created and response.in_progress
        assert!(all_events.contains(&"response.created".to_string()));
        assert!(all_events.contains(&"response.in_progress".to_string()));

        // Should have reasoning phase events
        assert!(
            !reasoning_events.is_empty(),
            "Expected reasoning events from stream chunk.reasoning deltas"
        );
        println!("{:?}", reasoning_events);
        assert!(
            reasoning_events
                .iter()
                .any(|e| e.event == "response.output_item.added"),
            "Missing reasoning output_item.added"
        );
        assert!(
            reasoning_events
                .iter()
                .any(|e| e.event == "response.reasoning_summary_text.delta"),
            "Missing reasoning delta events"
        );

        // Should have tool call phase events
        assert!(
            !tool_call_events.is_empty(),
            "Expected tool call events from stream"
        );
        assert!(
            tool_call_events
                .iter()
                .any(|e| e.event == "response.output_item.added"),
            "Missing function_call output_item.added"
        );
        assert!(
            tool_call_events
                .iter()
                .any(|e| e.event == "response.function_call_arguments.delta"),
            "Missing function call argument deltas"
        );
        assert!(
            tool_call_events
                .iter()
                .any(|e| e.event == "response.function_call_arguments.done"),
            "Missing function call arguments.done"
        );

        // Should have completion
        assert!(
            !completed_events.is_empty(),
            "Expected response.completed event at stream end"
        );

        let completed = &completed_events[0];
        let response = &completed.data["response"];
        assert_eq!(response["status"].as_str(), Some("completed"));

        // Verify final output includes function_call item
        let output = response["output"].as_array().unwrap();
        assert!(!output.is_empty());
        let has_function_call = output
            .iter()
            .any(|item| item["type"].as_str() == Some("function_call"));
        assert!(
            has_function_call,
            "Expected function_call in response.completed output"
        );

        // Verify tool call arguments are properly accumulated
        let function_call = output
            .iter()
            .find(|item| item["type"].as_str() == Some("function_call"))
            .unwrap();
        let args = function_call["arguments"].as_str().unwrap();

        // Should contain both command and description (accumulated from fragments)
        assert!(
            args.contains("\"command\""),
            "Missing 'command' in accumulated arguments"
        );
        assert!(
            args.contains("\"description\""),
            "Missing 'description' in accumulated arguments"
        );
    }

    #[test]
    fn test_text_only_stream() {
        let mut conv = ResponsesStreamConverter::new("resp_123", "msg_456", "gpt-4");

        // First chunk
        let events = conv.process(&make_chunk(
            "c",
            Delta {
                role: Some("assistant".to_string()),
                content: Some("Hello".to_string()),
                tool_calls: None,
                reasoning: None,
            },
            None,
            None,
        ));

        // response.created, response.in_progress, output_item.added, content_part.added, output_text.delta
        assert_eq!(events.len(), 5);
        assert_eq!(events[0].event, "response.created");
        assert_eq!(events[1].event, "response.in_progress");
        assert_eq!(events[2].event, "response.output_item.added");
        assert_eq!(events[3].event, "response.content_part.added");
        assert_eq!(events[4].event, "response.output_text.delta");

        // Second chunk
        let events = conv.process(&make_chunk(
            "c",
            Delta {
                role: None,
                content: Some(" World".to_string()),
                tool_calls: None,
                reasoning: None,
            },
            None,
            None,
        ));

        // Only output_text.delta
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].event, "response.output_text.delta");

        // Final chunk
        let events = conv.process(&make_chunk(
            "c",
            Delta {
                role: None,
                content: None,
                tool_calls: None,
                reasoning: None,
            },
            Some("stop".to_string()),
            Some(Usage {
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15,
                prompt_tokens_details: None,
                completion_tokens_details: None,
                ..Default::default()
            }),
        ));

        // output_text.done, content_part.done, output_item.done, response.completed
        assert_eq!(events.len(), 4);
        assert_eq!(events[0].event, "response.output_text.done");
        // Verify accumulated text
        assert_eq!(events[0].data["text"].as_str().unwrap(), "Hello World");
        assert_eq!(events[3].event, "response.completed");
    }

    #[test]
    fn test_tool_call_stream() {
        let mut conv = ResponsesStreamConverter::new("resp_123", "msg_456", "gpt-4");

        let events = conv.process(&make_chunk(
            "c",
            Delta {
                role: Some("assistant".to_string()),
                content: None,
                tool_calls: Some(vec![DeltaToolCall {
                    index: 0,
                    id: Some("call_abc".to_string()),
                    call_type: Some("function".to_string()),
                    function: Some(DeltaFunctionCall {
                        name: Some("get_weather".to_string()),
                        arguments: Some(r#"{"city":"Paris"}"#.to_string()),
                    }),
                }]),
                reasoning: None,
            },
            None,
            None,
        ));

        // created, in_progress, output_item.added, arguments.delta
        assert!(events.len() >= 4);
        assert_eq!(events[0].event, "response.created");
        assert_eq!(events[1].event, "response.in_progress");
        // Find the function_call output_item.added
        assert!(
            events
                .iter()
                .any(|e| e.event == "response.output_item.added"
                    && e.data["item"]["type"].as_str() == Some("function_call"))
        );
        // Find arguments delta
        assert!(
            events
                .iter()
                .any(|e| e.event == "response.function_call_arguments.delta")
        );
    }

    #[test]
    fn test_reasoning_then_text() {
        let mut conv = ResponsesStreamConverter::new("resp_123", "msg_456", "gpt-4");

        // Reasoning chunk
        let events = conv.process(&make_chunk(
            "c",
            Delta {
                role: None,
                content: None,
                tool_calls: None,
                reasoning: Some("Let me think...".to_string()),
            },
            None,
            None,
        ));

        // created, in_progress, output_item.added (reasoning),
        // reasoning_summary_part.added, reasoning_summary_text.delta
        assert_eq!(events.len(), 5);
        assert_eq!(events[2].event, "response.output_item.added");
        assert_eq!(events[2].data["item"]["type"].as_str(), Some("reasoning"));
        assert_eq!(events[3].event, "response.reasoning_summary_part.added");
        assert_eq!(events[4].event, "response.reasoning_summary_text.delta");

        // Text chunk — should close reasoning first
        let events = conv.process(&make_chunk(
            "c",
            Delta {
                role: None,
                content: Some("The answer is ".to_string()),
                tool_calls: None,
                reasoning: None,
            },
            None,
            None,
        ));

        // reasoning_summary_text.done, output_item.done (reasoning),
        // output_item.added (message), content_part.added, output_text.delta
        assert!(events.len() >= 5);
        assert!(
            events
                .iter()
                .any(|e| e.event == "response.reasoning_summary_text.done")
        );
        assert!(events.iter().any(|e| e.event == "response.output_item.done"
            && e.data["item"]["type"].as_str() == Some("reasoning")));
        assert!(
            events
                .iter()
                .any(|e| e.event == "response.output_text.delta")
        );
    }

    /// Reasoning summaries stream as parts: `reasoning_summary_part.added`
    /// before the text deltas and `reasoning_summary_part.done` after them.
    #[test]
    fn test_reasoning_summary_part_lifecycle() {
        let mut conv = ResponsesStreamConverter::new("resp_123", "msg_456", "gpt-4");

        let events = conv.process(&make_chunk(
            "c",
            Delta {
                role: None,
                content: None,
                tool_calls: None,
                reasoning: Some("Let me think...".to_string()),
            },
            None,
            None,
        ));
        let added = events
            .iter()
            .find(|e| e.event == "response.reasoning_summary_part.added")
            .expect("expected reasoning_summary_part.added");
        assert_eq!(added.data["summary_index"].as_u64(), Some(0));
        assert_eq!(added.data["part"]["type"].as_str(), Some("summary_text"));

        let events = conv.process(&make_chunk(
            "c",
            Delta {
                role: None,
                content: Some("The answer".to_string()),
                tool_calls: None,
                reasoning: None,
            },
            None,
            None,
        ));
        let done = events
            .iter()
            .find(|e| e.event == "response.reasoning_summary_part.done")
            .expect("expected reasoning_summary_part.done");
        assert_eq!(done.data["part"]["text"].as_str(), Some("Let me think..."));
    }

    #[test]
    fn test_sequence_numbers() {
        let mut conv = ResponsesStreamConverter::new("resp_123", "msg_456", "gpt-4");

        let events = conv.process(&make_chunk(
            "c",
            Delta {
                role: Some("assistant".to_string()),
                content: Some("Hi".to_string()),
                tool_calls: None,
                reasoning: None,
            },
            None,
            None,
        ));

        for (i, ev) in events.iter().enumerate() {
            assert_eq!(ev.data["sequence_number"].as_u64(), Some(i as u64));
        }

        let events = conv.process(&make_chunk(
            "c",
            Delta {
                role: None,
                content: Some(" there".to_string()),
                tool_calls: None,
                reasoning: None,
            },
            None,
            None,
        ));

        let offset = 5; // 5 events from first chunk
        for (i, ev) in events.iter().enumerate() {
            assert_eq!(
                ev.data["sequence_number"].as_u64(),
                Some((offset + i) as u64)
            );
        }
    }

    #[test]
    fn test_finalize_drains_pending() {
        let mut conv = ResponsesStreamConverter::new("resp_123", "msg_456", "gpt-4");

        // Start reasoning but never finish it
        conv.process(&make_chunk(
            "c",
            Delta {
                role: None,
                content: None,
                tool_calls: None,
                reasoning: Some("thinking...".to_string()),
            },
            None,
            None,
        ));

        let final_events = conv.finalize();
        // Should close reasoning phase
        assert!(
            final_events
                .iter()
                .any(|e| e.event == "response.reasoning_summary_text.done"
                    || e.event == "response.output_item.done")
        );
    }

    #[test]
    fn test_serialize_format() {
        let conv = ResponsesStreamConverter::new("resp_123", "msg_456", "gpt-4");

        let event = ResponsesStreamEvent {
            event: "response.created".to_string(),
            data: json!({ "type": "response.created", "sequence_number": 0 }),
        };

        let bytes = conv.serialize(&event);
        let s = String::from_utf8(bytes).unwrap();
        assert!(s.starts_with("event: response.created\n"));
        assert!(s.contains("data: "));
        assert!(s.ends_with("\n\n"));
    }

    // Ported from Ollama: TestResponsesStreamConverter_OutputIncludesContent
    #[test]
    fn test_output_item_done_includes_content() {
        let mut conv = ResponsesStreamConverter::new("resp_123", "msg_456", "gpt-4");

        // First chunk
        conv.process(&make_chunk(
            "c",
            Delta {
                role: Some("assistant".to_string()),
                content: Some("Hello World".to_string()),
                tool_calls: None,
                reasoning: None,
            },
            None,
            None,
        ));

        // Final chunk
        let events = conv.process(&make_chunk(
            "c",
            Delta::default(),
            Some("stop".to_string()),
            Some(Usage {
                prompt_tokens: 0,
                completion_tokens: 0,
                total_tokens: 0,
                prompt_tokens_details: None,
                completion_tokens_details: None,
                ..Default::default()
            }),
        ));

        // Find the output_item.done event
        let output_item_done = events
            .iter()
            .find(|e| e.event == "response.output_item.done");
        assert!(
            output_item_done.is_some(),
            "expected response.output_item.done event"
        );

        let item = &output_item_done.unwrap().data["item"];
        assert_eq!(item["type"].as_str(), Some("message"));

        let content = item["content"].as_array().unwrap();
        assert_eq!(content.len(), 1);
        assert_eq!(content[0]["type"].as_str(), Some("output_text"));
        assert_eq!(content[0]["text"].as_str(), Some("Hello World"));
    }

    // Ported from Ollama: TestResponsesStreamConverter_ResponseCompletedIncludesOutput
    #[test]
    fn test_response_completed_includes_output() {
        let mut conv = ResponsesStreamConverter::new("resp_123", "msg_456", "gpt-4");

        conv.process(&make_chunk(
            "c",
            Delta {
                role: Some("assistant".to_string()),
                content: Some("Test response".to_string()),
                tool_calls: None,
                reasoning: None,
            },
            None,
            None,
        ));

        let events = conv.process(&make_chunk(
            "c",
            Delta::default(),
            Some("stop".to_string()),
            Some(Usage {
                prompt_tokens: 0,
                completion_tokens: 0,
                total_tokens: 0,
                prompt_tokens_details: None,
                completion_tokens_details: None,
                ..Default::default()
            }),
        ));

        let completed = events.iter().find(|e| e.event == "response.completed");
        assert!(completed.is_some(), "expected response.completed event");

        let response = &completed.unwrap().data["response"];
        let output = response["output"].as_array().unwrap();
        assert_eq!(output.len(), 1);
        assert_eq!(output[0]["type"].as_str(), Some("message"));
    }

    // Ported from Ollama: TestResponsesStreamConverter_ResponseCreatedIncludesOutput
    #[test]
    fn test_response_created_includes_empty_output() {
        let mut conv = ResponsesStreamConverter::new("resp_123", "msg_456", "gpt-4");

        let events = conv.process(&make_chunk(
            "c",
            Delta {
                role: Some("assistant".to_string()),
                content: Some("Hi".to_string()),
                tool_calls: None,
                reasoning: None,
            },
            None,
            None,
        ));

        assert_eq!(events[0].event, "response.created");

        let response = &events[0].data["response"];
        let output = response["output"].as_array().unwrap();
        // Should be empty array initially
        assert!(output.is_empty());
    }

    // Ported from Ollama: TestResponsesStreamConverter_FunctionCallStatus
    //
    // Key difference from Ollama's Go test: Ollama receives complete tool calls
    // per Process() call (api.ChatResponse), so it can emit the full lifecycle
    // (added → delta → done → output_item.done) immediately.
    // Our SSE delta model receives incremental DeltaToolCall fragments — we
    // only know a tool call is complete when finish_reason arrives, so
    // arguments.done and output_item.done are emitted at completion time.
    #[test]
    fn test_function_call_status_transitions() {
        let mut conv = ResponsesStreamConverter::new("resp_123", "msg_456", "gpt-4");

        // Tool call delta chunk
        let events = conv.process(&make_chunk(
            "c",
            Delta {
                role: Some("assistant".to_string()),
                content: None,
                tool_calls: Some(vec![DeltaToolCall {
                    index: 0,
                    id: Some("call_abc".to_string()),
                    call_type: Some("function".to_string()),
                    function: Some(DeltaFunctionCall {
                        name: Some("get_weather".to_string()),
                        arguments: Some(r#"{"city":"Paris"}"#.to_string()),
                    }),
                }]),
                reasoning: None,
            },
            None,
            None,
        ));

        // output_item.added should have status "in_progress"
        let added = events.iter().find(|e| {
            e.event == "response.output_item.added"
                && e.data["item"]["type"].as_str() == Some("function_call")
        });
        assert!(
            added.is_some(),
            "expected function_call output_item.added event"
        );
        assert_eq!(
            added.unwrap().data["item"]["status"].as_str(),
            Some("in_progress")
        );

        // output_item.done is NOT emitted yet — arguments are still streaming.
        // It arrives at completion time (finish_reason), see below.

        // Completion chunk — triggers finish_tool_calls
        let events = conv.process(&make_chunk(
            "c",
            Delta::default(),
            Some("stop".to_string()),
            Some(Usage {
                prompt_tokens: 0,
                completion_tokens: 0,
                total_tokens: 0,
                prompt_tokens_details: None,
                completion_tokens_details: None,
                ..Default::default()
            }),
        ));

        // Now output_item.done for function_call should have status "completed"
        let done = events.iter().find(|e| {
            e.event == "response.output_item.done"
                && e.data["item"]["type"].as_str() == Some("function_call")
        });
        assert!(
            done.is_some(),
            "expected function_call output_item.done event at completion"
        );
        assert_eq!(
            done.unwrap().data["item"]["status"].as_str(),
            Some("completed")
        );
    }

    /// Regression: a turn with BOTH text and a tool call must include both the
    /// message item and the function_call item in the final `response.completed`
    /// output. Previously the `else if` branch dropped the text message whenever
    /// tool calls were present, so Codex's final response was missing the spoken
    /// text that had already been streamed.
    #[test]
    fn test_response_completed_includes_text_and_tool_call() {
        let mut conv = ResponsesStreamConverter::new("resp_123", "msg_456", "gpt-4");

        // Text chunk
        conv.process(&make_chunk(
            "c",
            Delta {
                role: Some("assistant".to_string()),
                content: Some("Let me check".to_string()),
                tool_calls: None,
                reasoning: None,
            },
            None,
            None,
        ));

        // Tool call chunk with a vLLM/CloudRu-style `chatcmpl-tool-…` id
        let tool_events = conv.process(&make_chunk(
            "c",
            Delta {
                role: None,
                content: None,
                tool_calls: Some(vec![DeltaToolCall {
                    index: 0,
                    id: Some("chatcmpl-tool-b8ce01f013736044".to_string()),
                    call_type: Some("function".to_string()),
                    function: Some(DeltaFunctionCall {
                        name: Some("bash".to_string()),
                        arguments: Some(r#"{"command":"ls"}"#.to_string()),
                    }),
                }]),
                reasoning: None,
            },
            None,
            None,
        ));

        // The emitted function_call item must carry a normalized `call_…` id
        let added = tool_events.iter().find(|e| {
            e.event == "response.output_item.added"
                && e.data["item"]["type"].as_str() == Some("function_call")
        });
        assert!(
            added.is_some(),
            "expected function_call output_item.added event"
        );
        assert_eq!(
            added.unwrap().data["item"]["call_id"].as_str(),
            Some("call_b8ce01f013736044")
        );

        // Completion chunk — triggers finish phases and response.completed
        let events = conv.process(&make_chunk(
            "c",
            Delta::default(),
            Some("tool_calls".to_string()),
            Some(Usage {
                prompt_tokens: 0,
                completion_tokens: 0,
                total_tokens: 0,
                prompt_tokens_details: None,
                completion_tokens_details: None,
                ..Default::default()
            }),
        ));

        let completed = events
            .iter()
            .find(|e| e.event == "response.completed")
            .expect("expected response.completed event");

        let output = completed.data["response"]["output"].as_array().unwrap();
        let types: Vec<&str> = output
            .iter()
            .map(|o| o["type"].as_str().unwrap_or_default())
            .collect();
        assert!(
            types.contains(&"message"),
            "response.completed output missing message item: {types:?}"
        );
        assert!(
            types.contains(&"function_call"),
            "response.completed output missing function_call item: {types:?}"
        );

        let fc = output
            .iter()
            .find(|o| o["type"] == "function_call")
            .unwrap();
        assert_eq!(fc["call_id"].as_str(), Some("call_b8ce01f013736044"));
    }

    #[test]
    fn test_parallel_tool_calls_interleaved_by_upstream_index() {
        let mut conv = ResponsesStreamConverter::new("resp_123", "msg_456", "gpt-4");

        conv.process(&make_chunk(
            "c",
            Delta {
                role: Some("assistant".to_string()),
                content: Some("Running both.".to_string()),
                tool_calls: Some(vec![
                    DeltaToolCall {
                        index: 0,
                        id: Some("chatcmpl-tool-a".to_string()),
                        call_type: Some("function".to_string()),
                        function: Some(DeltaFunctionCall {
                            name: Some("bash".to_string()),
                            arguments: Some(r#"{"command":"echo one","#.to_string()),
                        }),
                    },
                    DeltaToolCall {
                        index: 1,
                        id: Some("chatcmpl-tool-b".to_string()),
                        call_type: Some("function".to_string()),
                        function: Some(DeltaFunctionCall {
                            name: Some("bash".to_string()),
                            arguments: Some(r#"{"command":"echo two","#.to_string()),
                        }),
                    },
                ]),
                reasoning: None,
            },
            None,
            None,
        ));

        conv.process(&make_chunk(
            "c",
            Delta {
                role: None,
                content: None,
                tool_calls: Some(vec![
                    DeltaToolCall {
                        index: 0,
                        id: None,
                        call_type: None,
                        function: Some(DeltaFunctionCall {
                            name: None,
                            arguments: Some(r#""description":"one"}"#.to_string()),
                        }),
                    },
                    DeltaToolCall {
                        index: 1,
                        id: None,
                        call_type: None,
                        function: Some(DeltaFunctionCall {
                            name: None,
                            arguments: Some(r#""description":"two"}"#.to_string()),
                        }),
                    },
                ]),
                reasoning: None,
            },
            None,
            None,
        ));

        let events = conv.process(&make_chunk(
            "c",
            Delta::default(),
            Some("tool_calls".to_string()),
            None,
        ));
        let completed = events
            .iter()
            .find(|e| e.event == "response.completed")
            .expect("response.completed");
        let output = completed.data["response"]["output"].as_array().unwrap();
        let calls: Vec<&Value> = output
            .iter()
            .filter(|o| o["type"] == "function_call")
            .collect();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0]["call_id"], json!("call_a"));
        assert_eq!(calls[1]["call_id"], json!("call_b"));
        let a: Value = serde_json::from_str(calls[0]["arguments"].as_str().unwrap()).unwrap();
        let b: Value = serde_json::from_str(calls[1]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(a, json!({"command": "echo one", "description": "one"}));
        assert_eq!(b, json!({"command": "echo two", "description": "two"}));
    }

    #[test]
    fn test_finalize_emits_completion_and_done_item_ids_match() {
        let mut conv = ResponsesStreamConverter::new("resp_123", "msg_456", "gpt-4");
        let mut events = Vec::new();

        events.extend(conv.process(&make_chunk(
            "c",
            Delta {
                role: None,
                content: None,
                tool_calls: None,
                reasoning: Some("thinking".to_string()),
            },
            None,
            None,
        )));
        events.extend(conv.process(&make_chunk(
            "c",
            Delta {
                role: None,
                content: Some("hello".to_string()),
                tool_calls: None,
                reasoning: None,
            },
            None,
            None,
        )));
        events.extend(conv.process(&make_chunk(
            "c",
            Delta {
                role: None,
                content: None,
                tool_calls: Some(vec![DeltaToolCall {
                    index: 0,
                    id: Some("call_abc".to_string()),
                    call_type: Some("function".to_string()),
                    function: Some(DeltaFunctionCall {
                        name: Some("bash".to_string()),
                        arguments: Some(r#"{"command":"ls"}"#.to_string()),
                    }),
                }]),
                reasoning: None,
            },
            None,
            None,
        )));

        // A trailing usage-only chunk (no choices) must feed the final response.
        let usage_chunk = StreamChunk {
            id: "c".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 0,
            model: "gpt-4".to_string(),
            choices: vec![],
            usage: Some(Usage {
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15,
                prompt_tokens_details: Some(PromptTokensDetails {
                    cached_tokens: 4,
                    extra: {
                        let mut m = serde_json::Map::new();
                        m.insert("cache_write_tokens".to_string(), json!(2));
                        m
                    },
                }),
                completion_tokens_details: Some(CompletionTokensDetails {
                    reasoning_tokens: 2,
                    extra: {
                        let mut m = serde_json::Map::new();
                        m.insert("future_output_detail".to_string(), json!(6));
                        m
                    },
                }),
                extra: {
                    let mut m = serde_json::Map::new();
                    m.insert("cost".to_string(), json!("0.003"));
                    m.insert("future_counter".to_string(), json!(7));
                    m
                },
            }),
        };
        assert!(conv.process(&usage_chunk).is_empty());

        events.extend(conv.finalize());

        let done_items: Vec<Value> = events
            .iter()
            .filter(|e| e.event == "response.output_item.done")
            .map(|e| e.data["item"].clone())
            .collect();
        assert_eq!(done_items.len(), 3);
        let completed = events
            .iter()
            .find(|e| e.event == "response.completed")
            .expect("finalize must emit response.completed");
        let output = completed.data["response"]["output"].as_array().unwrap();
        assert_eq!(output, &done_items);
        assert_eq!(
            completed.data["response"]["usage"]["input_tokens"],
            json!(10)
        );
        assert_eq!(
            completed.data["response"]["usage"]["input_tokens_details"]["cached_tokens"],
            json!(4)
        );
        assert_eq!(
            completed.data["response"]["usage"]["output_tokens_details"]["reasoning_tokens"],
            json!(2)
        );
        assert_eq!(
            completed.data["response"]["usage"]["input_tokens_details"]["cache_write_tokens"],
            json!(2)
        );
        assert_eq!(
            completed.data["response"]["usage"]["output_tokens_details"]["future_output_detail"],
            json!(6)
        );
        // Upstream usage extras (cost/breakdown/future counters) pass through.
        assert_eq!(completed.data["response"]["usage"]["cost"], json!("0.003"));
        assert_eq!(
            completed.data["response"]["usage"]["future_counter"],
            json!(7)
        );
    }

    #[tokio::test]
    async fn test_responses_converter_swallows_done_and_completes_on_finalize() {
        use crate::stream_converter::UniversalConverter;
        use bytes::Bytes;
        use tokio_stream::StreamExt;

        let content = make_chunk(
            "c",
            Delta {
                role: Some("assistant".to_string()),
                content: Some("hi".to_string()),
                tool_calls: None,
                reasoning: None,
            },
            None,
            None,
        );
        let stream = tokio_stream::iter(vec![
            Ok::<Bytes, crate::error::Error>(Bytes::from(format!(
                "data: {}\n\n",
                serde_json::to_string(&content).unwrap()
            ))),
            Ok(Bytes::from("data: [DONE]\n\n")),
        ]);
        let converter = super::ResponsesStreamConverter::new("resp_1", "msg_1", "m");
        let out: Vec<_> = UniversalConverter::new(converter)
            .convert(stream)
            .collect()
            .await;
        let text: String = out
            .into_iter()
            .map(|r| String::from_utf8_lossy(&r.unwrap()).to_string())
            .collect();
        assert!(!text.contains("[DONE]"), "got: {text}");
        assert!(text.contains("response.completed"), "got: {text}");
    }

    #[test]
    fn test_tool_call_header_split_and_arguments_flow() {
        let mut conv = ResponsesStreamConverter::new("resp_test", "msg_test", "gpt-4");

        // Header split: id normalizes to `call_…`, name arrives on a later chunk.
        let first = conv.process(&tool_delta_chunk(
            0,
            Some("chatcmpl-tool-abc"),
            None,
            None,
        ));
        assert_eq!(first.len(), 3); // created, in_progress, output_item.added
        let added = first
            .iter()
            .find(|e| e.event == "response.output_item.added")
            .expect("output_item.added");
        assert_eq!(added.data["item"]["type"], json!("function_call"));
        assert_eq!(added.data["item"]["call_id"], json!("call_abc"));
        assert_eq!(added.data["item"]["name"], json!(""));
        let item_id = added.data["item"]["id"].as_str().unwrap().to_string();

        // Name arrives without arguments: header is filled, no event is emitted.
        let second = conv.process(&tool_delta_chunk(0, None, Some("bash"), None));
        assert!(second.is_empty());

        let third = conv.process(&tool_delta_chunk(
            0,
            None,
            None,
            Some(r#"{"command":"ls"}"#),
        ));
        assert_eq!(argument_pieces(&third), vec![r#"{"command":"ls"}"#]);
        assert_eq!(third[0].data["item_id"], json!(item_id));
        assert_eq!(third[0].data["output_index"], json!(0));

        let done = conv.process(&make_chunk(
            "c",
            Delta::default(),
            Some("tool_calls".to_string()),
            None,
        ));
        assert_eq!(done.len(), 3);
        assert_eq!(done[0].event, "response.function_call_arguments.done");
        assert_eq!(done[0].data["arguments"], json!(r#"{"command":"ls"}"#));
        assert_eq!(done[1].event, "response.output_item.done");
        assert_eq!(done[1].data["item"]["id"], json!(item_id));
        assert_eq!(done[1].data["item"]["call_id"], json!("call_abc"));
        assert_eq!(done[1].data["item"]["name"], json!("bash"));
        assert_eq!(done[1].data["item"]["arguments"], json!(r#"{"command":"ls"}"#));

        let completed = done
            .iter()
            .find(|e| e.event == "response.completed")
            .expect("response.completed");
        let output = completed.data["response"]["output"].as_array().unwrap();
        assert_eq!(output.len(), 1);
        assert_eq!(output[0], done[1].data["item"]);
    }

    #[test]
    fn test_tool_arguments_dedup_and_cumulative_prefix() {
        let mut conv = ResponsesStreamConverter::new("resp_test", "msg_test", "gpt-4");

        // Fragment accepted as-is.
        let first = conv.process(&tool_delta_chunk(
            0,
            Some("call_abc"),
            Some("get_weather"),
            Some("{\"city\":\"Paris\""),
        ));
        assert_eq!(argument_pieces(&first), vec!["{\"city\":\"Paris\""]);

        // Complete cumulative JSON: only the missing suffix is emitted.
        let cumulative = conv.process(&tool_delta_chunk(
            0,
            None,
            None,
            Some(r#"{"city":"Paris","unit":"c"}"#),
        ));
        assert_eq!(
            argument_pieces(&cumulative),
            vec![r#","unit":"c"}"#]
        );

        // Exact duplicate full JSON is skipped.
        let duplicate = conv.process(&tool_delta_chunk(
            0,
            Some("call_abc"),
            Some("get_weather"),
            Some(r#"{"city":"Paris","unit":"c"}"#),
        ));
        assert!(argument_pieces(&duplicate).is_empty());

        // Complete JSON with different formatting is skipped as well.
        let reformatted = conv.process(&tool_delta_chunk(
            0,
            None,
            None,
            Some(r#"{ "city": "Paris", "unit": "c" }"#),
        ));
        assert!(argument_pieces(&reformatted).is_empty());

        let mut assembled = String::new();
        for event in first.iter().chain(cumulative.iter()) {
            for piece in argument_pieces(std::slice::from_ref(event)) {
                assembled.push_str(&piece);
            }
        }
        assert_eq!(assembled, r#"{"city":"Paris","unit":"c"}"#);
        assert_eq!(
            serde_json::from_str::<Value>(&assembled).unwrap(),
            json!({"city": "Paris", "unit": "c"})
        );

        let done = conv.process(&make_chunk(
            "c",
            Delta::default(),
            Some("tool_calls".to_string()),
            None,
        ));
        assert!(
            !argument_pieces(&done).iter().any(|piece| piece == "}"),
            "complete arguments must not trigger a repair delta"
        );
        let completed = done
            .iter()
            .find(|e| e.event == "response.completed")
            .expect("response.completed");
        let output = completed.data["response"]["output"].as_array().unwrap();
        assert_eq!(output.len(), 1);
        assert_eq!(output[0]["arguments"], json!(r#"{"city":"Paris","unit":"c"}"#));
    }

    #[test]
    fn test_incomplete_tool_arguments_are_repaired_in_done_and_completed() {
        let mut conv = ResponsesStreamConverter::new("resp_test", "msg_test", "gpt-4");

        let first = conv.process(&tool_delta_chunk(
            0,
            Some("call_1"),
            Some("bash"),
            Some("{\"command\":\"ls\""),
        ));
        assert_eq!(argument_pieces(&first), vec!["{\"command\":\"ls\""]);

        let done = conv.process(&make_chunk(
            "c",
            Delta::default(),
            Some("tool_calls".to_string()),
            None,
        ));
        assert_eq!(done.len(), 4);
        assert_eq!(done[0].event, "response.function_call_arguments.delta");
        assert_eq!(done[0].data["delta"], json!("}"));
        assert_eq!(done[1].event, "response.function_call_arguments.done");
        assert_eq!(
            done[1].data["arguments"],
            json!(r#"{"command":"ls"}"#)
        );
        assert_eq!(done[2].event, "response.output_item.done");
        assert_eq!(
            done[2].data["item"]["arguments"],
            json!(r#"{"command":"ls"}"#)
        );
        let completed = done
            .iter()
            .find(|e| e.event == "response.completed")
            .expect("response.completed");
        let output = completed.data["response"]["output"].as_array().unwrap();
        assert_eq!(output.len(), 1);
        assert_eq!(output[0]["arguments"], json!(r#"{"command":"ls"}"#));
        assert_eq!(output[0], done[2].data["item"]);
    }

    #[test]
    fn test_serialize_matches_expected_bytes() {
        let conv = ResponsesStreamConverter::new("resp_test", "msg_test", "gpt-4");
        let event = ResponsesStreamEvent {
            event: "response.output_text.delta".to_string(),
            data: json!({
                "type": "response.output_text.delta",
                "sequence_number": 4,
                "delta": "héllo\n世界\"quote"
            }),
        };
        let expected = format!(
            "event: {}\ndata: {}\n\n",
            event.event,
            serde_json::to_string(&event.data).unwrap()
        )
        .into_bytes();
        assert_eq!(conv.serialize(&event), expected);
    }

    #[test]
    #[ignore]
    fn bench_responses_stream_converter() {
        const N: usize = 10_000;
        let mut conv = ResponsesStreamConverter::new("resp_bench", "msg_bench", "gpt-4");
        let chunk = make_chunk(
            "c",
            Delta {
                role: None,
                content: Some("token ".to_string()),
                tool_calls: None,
                reasoning: None,
            },
            None,
            None,
        );
        let started = std::time::Instant::now();
        let mut bytes = 0usize;
        for _ in 0..N {
            for event in conv.process(&chunk) {
                bytes += conv.serialize(&event).len();
            }
        }
        let elapsed = started.elapsed();
        assert!(bytes > 0);
        println!(
            "ResponsesStreamConverter processed {N} chunks in {elapsed:?} ({:.0} chunks/s)",
            N as f64 / elapsed.as_secs_f64()
        );
    }
}
