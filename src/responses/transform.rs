use crate::error::Result;
use crate::models::responses::ResponsesRequest;
use crate::models::{openai, responses};
use crate::protocol::{
    ClientApi, NormalizeOptions, normalize_request, render_response_value,
};

/// Test-only golden-parity wrapper over the Value-based Responses adapters.
pub fn responses_to_openai(req: ResponsesRequest) -> Result<openai::OpenAIRequest> {
    let value = serde_json::to_value(&req)?;
    normalize_request(ClientApi::Responses, &value, &NormalizeOptions::default())
}

pub fn openai_to_responses(
    resp: openai::OpenAIResponse,
    req: Option<&responses::ResponsesRequest>,
) -> Result<responses::ResponsesResponse> {
    let response = serde_json::to_value(&resp)?;
    let request = req.map(serde_json::to_value).transpose()?;
    let value = render_response_value(ClientApi::Responses, &response, request.as_ref())?;
    Ok(serde_json::from_value(value)?)
}

#[derive(Debug, thiserror::Error)]
pub enum ConverterError {
    #[error("Request configuration is required")]
    MissingRequest,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::responses::{self, ResponsesRequest};
    use serde_json::json;

    #[ignore]
    #[test]
    fn converts_responses_to_chat_basic() {
        let v = json!({
            "model": "gpt-4o-mini",
            "messages": [
                {"role":"system","content":"You are helpful."},
                {"role":"user","content":"Hi"},
                {"role":"assistant","content":"Hello"}
            ],
            "max_output_tokens": 123,
            "tools": [{
                "type":"function",
                "function": {
                    "name":"lookup",
                    "description":"Lookup a value",
                    "parameters":{"type":"object","properties":{"q":{"type":"string"}},"required":["q"]}
                }
            }],
            "tool_choice": {"type":"function","function":{"name":"lookup"}},
            "response_format": {"type":"json_object","schema":{"type":"object"}},
            "stream": false
        });

        let request: ResponsesRequest = serde_json::from_value(v).unwrap();
        let out = responses_to_openai(request).unwrap();
        println!("OYTPUT {:?}", out);
        assert_eq!(out.model, "gpt-4o-mini");
        assert_eq!(out.messages.len(), 3);
        assert_eq!(out.max_tokens, Some(123));
        assert!(out.tools.as_ref().unwrap().len() == 1);
        assert!(out.tool_choice.is_some());
        // assert!(out.response_format.is_some());
        assert_eq!(out.stream, Some(false));
    }

    #[test]
    fn from_responses_request_tools() {
        let req_json = json!({
            "model": "gpt-oss:20b",
            "input": "hello",
            "tools": [
                {
                    "type": "function",
                    "name": "shell",
                    "description": "Runs a shell command",
                    "strict": false,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "The command to execute"
                            }
                        },
                        "required": ["command"]
                    }
                }
            ]
        });

        let req: ResponsesRequest = serde_json::from_value(req_json).unwrap();

        // Check that tools were parsed
        assert_eq!(req.tools.len(), 1);
        assert_eq!(req.tools[0].name.as_deref(), Some("shell"));

        // Convert and check
        let chat_req = responses_to_openai(req).unwrap();

        let tools = chat_req.tools.as_ref().unwrap();
        assert_eq!(tools.len(), 1);

        let tool = &tools[0];
        assert_eq!(tool.tool_type, "function");
        assert_eq!(tool.function.name, "shell");
        assert_eq!(
            tool.function.description.as_deref(),
            Some("Runs a shell command")
        );

        let params = &tool.function.parameters;
        assert_eq!(params.get("type").unwrap().as_str(), Some("object"));
        let required = params.get("required").unwrap().as_array().unwrap();
        assert_eq!(required.len(), 1);
        assert_eq!(required[0].as_str(), Some("command"));
    }

    #[test]
    fn from_responses_request_function_call_output() {
        // Test a complete tool call round-trip:
        // 1. User message asking about weather
        // 2. Assistant's function call (from previous response)
        // 3. Function call output (the tool result)
        let req_json = json!({
            "model": "gpt-oss:20b",
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "what is the weather?"}]},
                {"type": "function_call", "call_id": "call_abc123", "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"},
                {"type": "function_call_output", "call_id": "call_abc123", "output": "sunny, 72F"}
            ]
        });

        let req: ResponsesRequest = serde_json::from_value(req_json).unwrap();

        // Check that input items were parsed
        if let responses::ResponsesInput::Items(items) = &req.input {
            assert_eq!(items.len(), 3);

            // Verify the function_call item
            if let responses::InputItem::FunctionCall { name, .. } = &items[1] {
                assert_eq!(name, "get_weather");
            } else {
                panic!("items[1] is not a FunctionCall");
            }

            // Verify the function_call_output item
            if let responses::InputItem::FunctionCallOutput { call_id, .. } = &items[2] {
                assert_eq!(call_id, "call_abc123");
            } else {
                panic!("items[2] is not a FunctionCallOutput");
            }
        } else {
            panic!("expected Items input");
        }

        // Convert and check
        let chat_req = responses_to_openai(req).unwrap();
        assert_eq!(chat_req.messages.len(), 3);

        // Check the user message
        assert_eq!(chat_req.messages[0].role, "user");

        // Check the assistant message with tool call
        assert_eq!(chat_req.messages[1].role, "assistant");
        let tool_calls = chat_req.messages[1].tool_calls.as_ref().unwrap();
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].id, "call_abc123");
        assert_eq!(tool_calls[0].function.name, "get_weather");

        // Check the tool response message
        assert_eq!(chat_req.messages[2].role, "tool");
        match chat_req.messages[2].content.as_ref() {
            Some(openai::MessageContent::Text(text)) => assert_eq!(text, "sunny, 72F"),
            _ => panic!("expected text content"),
        }
        assert_eq!(
            chat_req.messages[2].tool_call_id.as_deref(),
            Some("call_abc123")
        );
    }

    #[test]
    fn from_responses_request_function_call_output_content_array() {
        let req_json = json!({
            "model": "gpt-oss:20b",
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "what is the weather?"}]},
                {"type": "function_call", "call_id": "call_abc123", "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"},
                {"type": "function_call_output", "call_id": "call_abc123", "output": [
                    {"type": "input_text", "text": "sunny"},
                    {"type": "input_text", "text": ", 72F"}
                ]}
            ]
        });

        let req: ResponsesRequest = serde_json::from_value(req_json).unwrap();
        let chat_req = responses_to_openai(req).unwrap();

        assert_eq!(chat_req.messages.len(), 3);

        let tool_msg = &chat_req.messages[2];
        assert_eq!(tool_msg.role, "tool");
        match tool_msg.content.as_ref() {
            Some(openai::MessageContent::Text(text)) => assert_eq!(text, "sunny , 72F"),
            _ => panic!("expected text content"),
        }
        assert_eq!(tool_msg.tool_call_id.as_deref(), Some("call_abc123"));
    }

    #[test]
    fn from_responses_request_function_call_output_content_array_with_image() {
        // 1x1 red PNG pixel
        let png_base64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg==";

        let req_json = json!({
            "model": "gpt-oss:20b",
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "inspect the image"}]},
                {"type": "function_call", "call_id": "call_abc123", "name": "inspect_image", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_abc123", "output": [
                    {"type": "input_text", "text": "attached image"},
                    {"type": "input_image", "detail": "auto", "image_url": format!("data:image/png;base64,{}", png_base64)}
                ]}
            ]
        });

        let req: ResponsesRequest = serde_json::from_value(req_json).unwrap();
        let chat_req = responses_to_openai(req).unwrap();

        assert_eq!(chat_req.messages.len(), 3);

        let tool_msg = &chat_req.messages[2];
        assert_eq!(tool_msg.role, "tool");
        // Images are converted to [IMAGE] placeholder in the text content
        match tool_msg.content.as_ref() {
            Some(openai::MessageContent::Text(text)) => {
                assert!(text.contains("attached image"));
                assert!(text.contains("[IMAGE]"));
            }
            _ => panic!("expected text content"),
        }
        assert_eq!(tool_msg.tool_call_id.as_deref(), Some("call_abc123"));
    }

    #[test]
    #[ignore = "waiting for reasoning+assistant+tool_call merge logic"]
    fn from_responses_request_function_call_merges_with_thinking() {
        // reasoning → assistant (gets thinking) → function_call → should merge
        let req_json = json!({
            "model": "gpt-oss:20b",
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "think and act"}]},
                {"type": "reasoning", "id": "rs_1", "encrypted_content": "Let me think...", "summary": []},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "I thought about it."}]},
                {"type": "function_call", "call_id": "call_1", "name": "do_thing", "arguments": "{}"}
            ]
        });

        let req: ResponsesRequest = serde_json::from_value(req_json).unwrap();
        let chat_req = responses_to_openai(req).unwrap();

        // Should have 2 messages: user and assistant (thinking + content + tool call merged)
        assert_eq!(chat_req.messages.len(), 2);

        let asst = &chat_req.messages[1];
        assert_eq!(asst.role, "assistant");
        // Content should include reasoning + assistant text
        match asst.content.as_ref() {
            Some(openai::MessageContent::Text(text)) => {
                assert!(text.contains("Let me think..."));
                assert!(text.contains("I thought about it."));
            }
            _ => panic!("expected text content"),
        }
        // Tool call should be on the same assistant message
        let tool_calls = asst.tool_calls.as_ref().unwrap();
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].function.name, "do_thing");
    }

    #[test]
    fn test_responses_to_openai_conversion() {
        let responses_req = responses::ResponsesRequest {
            model: "gpt-4".to_string(),
            background: false,
            conversation: None,
            include: vec![],
            input: responses::ResponsesInput::Text("Hello, world!".to_string()),
            instructions: None,
            max_output_tokens: Some(100),
            reasoning: Some(responses::ResponsesReasoning {
                effort: None,
                generate_summary: None,
                summary: None,
            }),
            temperature: Some(0.7),
            text: None,
            top_p: Some(0.9),
            truncation: None,
            tools: vec![],
            stream: Some(false),
            extra: json!({}),
        };

        let result = responses_to_openai(responses_req);
        assert!(result.is_ok());

        let openai_req = result.unwrap();
        assert_eq!(openai_req.model, "gpt-4");
        assert_eq!(openai_req.messages.len(), 1);
        assert_eq!(openai_req.max_tokens, Some(100));
        assert_eq!(openai_req.temperature, Some(0.7));
        assert_eq!(openai_req.top_p, Some(0.9));
    }

    #[test]
    fn test_responses_input_items_conversion() {
        let input_items = vec![responses::InputItem::Message {
            role: "user".to_string(),
            content: Some(responses::ResponsesContent::Text("Hello".to_string())),
        }];

        let responses_req = responses::ResponsesRequest {
            model: "gpt-4".to_string(),
            background: false,
            conversation: None,
            include: vec![],
            input: responses::ResponsesInput::Items(input_items),
            instructions: None,
            max_output_tokens: Some(100),
            reasoning: Some(responses::ResponsesReasoning {
                effort: None,
                generate_summary: None,
                summary: None,
            }),
            temperature: Some(0.7),
            text: None,
            top_p: Some(0.9),
            truncation: None,
            tools: vec![],
            stream: Some(false),
            extra: json!({}),
        };

        let result = responses_to_openai(responses_req);
        assert!(result.is_ok());

        let openai_req = result.unwrap();
        assert_eq!(openai_req.model, "gpt-4");
        assert_eq!(openai_req.messages.len(), 1);
        if let Some(content) = &openai_req.messages[0].content {
            match content {
                openai::MessageContent::Text(text) => {
                    assert_eq!(text, "Hello");
                }
                _ => panic!("Expected text content"),
            }
        } else {
            panic!("Expected content to be present");
        }
    }

    /// Regression: non-streaming /v1/responses conversion must emit BOTH the
    /// message item and the function_call item, and normalize a
    /// vLLM/CloudRu-style `chatcmpl-tool-…` id to the Responses `call_…` form.
    #[test]
    fn openai_to_responses_normalizes_tool_ids_and_keeps_text() {
        let resp = openai::OpenAIResponse {
            id: "chatcmpl-abc".to_string(),
            object: "chat.completion".to_string(),
            created: 0,
            model: "gpt-4".to_string(),
            choices: vec![openai::Choice {
                index: 0,
                message: openai::ChoiceMessage {
                    role: "assistant".to_string(),
                    content: Some("Let me check".to_string()),
                    tool_calls: Some(vec![openai::ToolCall {
                        id: "chatcmpl-tool-b8ce01f013736044".to_string(),
                        call_type: "function".to_string(),
                        function: openai::FunctionCall {
                            name: "bash".to_string(),
                            arguments: r#"{"command":"ls"}"#.to_string(),
                        },
                    }]),
                    reasoning_content: None,
                },
                finish_reason: Some("tool_calls".to_string()),
            }],
            usage: openai::Usage {
                prompt_tokens: 0,
                completion_tokens: 0,
                total_tokens: 0,
                prompt_tokens_details: None,
                completion_tokens_details: None,
                ..Default::default()
            },
            system_fingerprint: None,
        };

        let responses_resp = openai_to_responses(resp, None).unwrap();

        let types: Vec<&str> = responses_resp
            .output
            .iter()
            .map(|o| o.item_type.as_str())
            .collect();
        assert!(
            types.contains(&"message"),
            "missing message item: {types:?}"
        );
        assert!(
            types.contains(&"function_call"),
            "missing function_call item: {types:?}"
        );

        let fc = responses_resp
            .output
            .iter()
            .find(|o| o.item_type == "function_call")
            .unwrap();
        assert_eq!(fc.call_id.as_deref(), Some("call_b8ce01f013736044"));
        assert_eq!(fc.name.as_deref(), Some("bash"));
        assert_eq!(fc.arguments.as_deref(), Some(r#"{"command":"ls"}"#));
    }

    /// Non-streaming /v1/responses must surface provider `reasoning_content`
    /// as a `reasoning` output item and map usage token details.
    #[test]
    fn openai_to_responses_maps_reasoning_content_and_usage_details() {
        let resp = openai::OpenAIResponse {
            id: "chatcmpl-abc".to_string(),
            object: "chat.completion".to_string(),
            created: 0,
            model: "zai-org/GLM-4.7".to_string(),
            choices: vec![openai::Choice {
                index: 0,
                message: openai::ChoiceMessage {
                    role: "assistant".to_string(),
                    content: Some("Final answer".to_string()),
                    tool_calls: None,
                    reasoning_content: Some("Let me think...".to_string()),
                },
                finish_reason: Some("stop".to_string()),
            }],
            usage: openai::Usage {
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15,
                prompt_tokens_details: Some(openai::PromptTokensDetails {
                    cached_tokens: 7,
                    ..Default::default()
                }),
                completion_tokens_details: Some(openai::CompletionTokensDetails {
                    reasoning_tokens: 3,
                    ..Default::default()
                }),
                ..Default::default()
            },
            system_fingerprint: None,
        };

        let responses_resp = openai_to_responses(resp, None).unwrap();

        // reasoning item must come first, then the message item
        let output = responses_resp.output;
        assert_eq!(output.len(), 2);
        assert_eq!(output[0].item_type, "reasoning");
        assert_eq!(
            output[0].summary.as_ref().unwrap()[0].text,
            "Let me think..."
        );

        assert_eq!(output[1].item_type, "message");
        assert_eq!(output[1].content.as_ref().unwrap()[0].text, "Final answer");

        // Usage details mapped from the upstream response
        assert_eq!(responses_resp.usage.input_tokens_details.cached_tokens, 7);
        assert_eq!(
            responses_resp.usage.output_tokens_details.reasoning_tokens,
            3
        );

        // Upstream chatcmpl- id normalized to resp_ prefix
        assert!(responses_resp.id.starts_with("resp_"));
    }

    /// Non-streaming /v1/responses should echo the original request's
    /// parameters so Codex sees a coherent response object.
    #[test]
    fn openai_to_responses_echoes_request_params() {
        let resp = openai::OpenAIResponse {
            id: "resp_orig".to_string(),
            object: "chat.completion".to_string(),
            created: 0,
            model: "gpt-4".to_string(),
            choices: vec![openai::Choice {
                index: 0,
                message: openai::ChoiceMessage {
                    role: "assistant".to_string(),
                    content: Some("Hi".to_string()),
                    tool_calls: None,
                    reasoning_content: None,
                },
                finish_reason: Some("stop".to_string()),
            }],
            usage: openai::Usage {
                prompt_tokens: 0,
                completion_tokens: 0,
                total_tokens: 0,
                prompt_tokens_details: None,
                completion_tokens_details: None,
                ..Default::default()
            },
            system_fingerprint: None,
        };

        let req = responses::ResponsesRequest {
            model: "gpt-4".to_string(),
            background: false,
            conversation: None,
            include: vec![],
            input: responses::ResponsesInput::Text("Hi".to_string()),
            instructions: Some("Be nice".to_string()),
            max_output_tokens: Some(256),
            reasoning: None,
            temperature: Some(0.3),
            text: None,
            top_p: Some(0.9),
            truncation: None,
            tools: vec![responses::ResponsesTool {
                tool_type: "function".to_string(),
                name: Some("get_weather".to_string()),
                description: Some("Gets weather".to_string()),
                strict: Some(false),
                parameters: json!({"type": "object", "properties": {}}),
            }],
            stream: Some(false),
            extra: json!({
                "tool_choice": {"type": "function", "name": "get_weather"},
                "parallel_tool_calls": false,
                "store": true,
                "metadata": {"session": "abc"},
                "previous_response_id": "resp_prev",
                "service_tier": "flexible",
            }),
        };

        let responses_resp = openai_to_responses(resp, Some(&req)).unwrap();

        assert_eq!(responses_resp.id, "resp_orig");
        assert_eq!(responses_resp.instructions.as_deref(), Some("Be nice"));
        assert_eq!(responses_resp.temperature, 0.3);
        assert_eq!(responses_resp.top_p, 0.9);
        assert_eq!(responses_resp.max_output_tokens_field, Some(256));
        assert_eq!(responses_resp.tools.len(), 1);
        assert_eq!(responses_resp.tools[0].name.as_deref(), Some("get_weather"));
        assert_eq!(responses_resp.tool_choice["name"], json!("get_weather"));
        assert!(!responses_resp.parallel_tool_calls);
        assert!(responses_resp.store);
        assert_eq!(responses_resp.metadata["session"], json!("abc"));
        assert_eq!(
            responses_resp.previous_response_id.as_deref(),
            Some("resp_prev")
        );
        assert_eq!(responses_resp.service_tier, "flexible");
    }

    /// `ResponsesRequest` must round-trip unknown fields via `extra`.
    #[test]
    fn responses_request_preserves_unknown_fields() {
        let req: responses::ResponsesRequest = serde_json::from_value(json!({
            "model": "gpt-4",
            "input": "hello",
            "tool_choice": {"type": "function", "name": "lookup"},
            "parallel_tool_calls": true,
            "store": false,
            "metadata": {"k": "v"},
            "user": "u-1"
        }))
        .unwrap();

        assert_eq!(req.extra["tool_choice"]["name"], json!("lookup"));
        assert_eq!(req.extra["parallel_tool_calls"], json!(true));
        assert_eq!(req.extra["metadata"]["k"], json!("v"));
        assert_eq!(req.extra["user"], json!("u-1"));

        let out = serde_json::to_value(&req).unwrap();
        assert_eq!(out["tool_choice"]["name"], json!("lookup"));
        assert!(!out.as_object().unwrap().contains_key("extra"));
    }

    /// Fix: top-level `instructions` must become a leading system message
    /// (providers never see it otherwise), and `reasoning.effort`,
    /// `tool_choice`, `parallel_tool_calls` and `text.format` must be forwarded.
    #[test]
    fn responses_to_openai_forwards_instructions_reasoning_and_tools() {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "gpt-4",
            "input": "hi",
            "instructions": "You are a helpful agent.",
            "reasoning": { "effort": "high" },
            "tool_choice": { "type": "function", "name": "get_weather" },
            "parallel_tool_calls": false,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "answer",
                    "schema": { "type": "object" },
                    "strict": true
                }
            }
        }))
        .unwrap();

        let out = responses_to_openai(req).unwrap();

        // instructions -> leading system message, before the user input
        assert_eq!(out.messages[0].role, "system");
        match out.messages[0].content.as_ref() {
            Some(openai::MessageContent::Text(text)) => {
                assert_eq!(text, "You are a helpful agent.")
            }
            other => panic!("expected system text, got {other:?}"),
        }
        assert_eq!(out.messages[1].role, "user");

        assert_eq!(
            out.reasoning_effort.as_ref().map(|e| e.variant_name()),
            Some("high")
        );
        assert_eq!(
            out.tool_choice,
            Some(json!({"type": "function", "function": {"name": "get_weather"}}))
        );
        assert_eq!(out.extra["parallel_tool_calls"], json!(false));
        assert_eq!(out.extra["response_format"]["type"], json!("json_schema"));
        assert_eq!(
            out.extra["response_format"]["json_schema"]["name"],
            json!("answer")
        );
        assert_eq!(
            out.extra["response_format"]["json_schema"]["strict"],
            json!(true)
        );
    }

    #[test]
    fn responses_to_openai_omits_defaults() {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "gpt-4",
            "input": "hi",
            "text": { "format": { "type": "text" } }
        }))
        .unwrap();

        let out = responses_to_openai(req).unwrap();
        assert_eq!(out.messages.len(), 1);
        assert_eq!(out.messages[0].role, "user");
        assert!(out.reasoning_effort.is_none());
        assert!(out.tool_choice.is_none());
        assert!(out.extra.get("response_format").is_none());
    }

    #[test]
    fn responses_to_openai_maps_developer_skips_reasoning_and_merges_tool_calls() {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "gpt-4",
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "run two commands"}]},
                {"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque-reasoning", "summary": []},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "I will run both."}]},
                {"type": "function_call", "id": "fc_1", "call_id": "call_one", "name": "bash", "arguments": "{\"command\":\"echo one\"}"},
                {"type": "function_call", "id": "fc_2", "call_id": "call_two", "name": "bash", "arguments": "{\"command\":\"echo two\"}"},
                {"type": "function_call_output", "call_id": "call_one", "output": "one"},
                {"type": "function_call_output", "call_id": "call_two", "output": "two"},
                {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "harness note"}]}
            ]
        }))
        .unwrap();

        let out = responses_to_openai(req).unwrap();
        // user, assistant (text + both calls merged), tool, tool, system note
        assert_eq!(out.messages.len(), 5);
        assert_eq!(out.messages[0].role, "user");
        assert_eq!(out.messages[1].role, "assistant");
        match out.messages[1].content.as_ref() {
            Some(openai::MessageContent::Text(text)) => {
                assert_eq!(text, "I will run both.");
                assert!(!text.contains("[REASONING"));
            }
            other => panic!("expected assistant text, got {other:?}"),
        }
        let calls = out.messages[1]
            .tool_calls
            .as_ref()
            .expect("assistant message must carry both tool calls");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].id, "call_one");
        assert_eq!(calls[1].id, "call_two");
        assert_eq!(out.messages[2].role, "tool");
        assert_eq!(out.messages[2].tool_call_id.as_deref(), Some("call_one"));
        assert_eq!(out.messages[3].tool_call_id.as_deref(), Some("call_two"));
        assert_eq!(out.messages[4].role, "system");
        match out.messages[4].content.as_ref() {
            Some(openai::MessageContent::Text(text)) => assert_eq!(text, "harness note"),
            other => panic!("expected system text, got {other:?}"),
        }
    }

    #[test]
    fn responses_accepts_input_image_without_detail() {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "gpt-4",
            "input": [
                {"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": "look"},
                    {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
                ]}
            ]
        }))
        .unwrap();

        let out = responses_to_openai(req).unwrap();
        match out.messages[0].content.as_ref() {
            Some(openai::MessageContent::Parts(parts)) => {
                assert_eq!(parts.len(), 2);
                assert!(matches!(parts[0], openai::ContentPart::Text { .. }));
                match &parts[1] {
                    openai::ContentPart::ImageUrl { image_url } => {
                        assert_eq!(image_url.url, "data:image/png;base64,AAAA");
                    }
                    other => panic!("expected image_url part, got {other:?}"),
                }
            }
            other => panic!("expected multimodal content, got {other:?}"),
        }
    }

    #[test]
    fn responses_to_openai_forwards_chat_compatible_extra_fields() {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "gpt-4",
            "input": "hi",
            "metadata": {"session": "abc"},
            "user": "u-1",
            "service_tier": "flexible",
            "store": true,
            "max_tool_calls": 3,
            "prompt_cache_key": "cache-1",
            "safety_identifier": "safe-1"
        }))
        .unwrap();
        let out = responses_to_openai(req).unwrap();
        assert_eq!(out.extra["metadata"]["session"], json!("abc"));
        assert_eq!(out.extra["user"], json!("u-1"));
        assert_eq!(out.extra["service_tier"], json!("flexible"));
        assert_eq!(out.extra["store"], json!(true));
        assert_eq!(out.extra["max_tool_calls"], json!(3));
        assert_eq!(out.extra["prompt_cache_key"], json!("cache-1"));
        assert_eq!(out.extra["safety_identifier"], json!("safe-1"));
    }

    #[test]
    fn openai_to_responses_preserves_extra_usage_fields() {
        let mut req: ResponsesRequest = serde_json::from_value(json!({
            "model": "gpt-4",
            "input": "hi"
        }))
        .unwrap();
        req.extra = json!({});
        let resp = openai::OpenAIResponse {
            id: "resp_orig".to_string(),
            object: "chat.completion".to_string(),
            created: 0,
            model: "m".to_string(),
            choices: vec![openai::Choice {
                index: 0,
                message: openai::ChoiceMessage {
                    role: "assistant".to_string(),
                    content: Some("hi".to_string()),
                    tool_calls: None,
                    reasoning_content: None,
                },
                finish_reason: Some("stop".to_string()),
            }],
            usage: openai::Usage {
                prompt_tokens: 10,
                completion_tokens: 2,
                total_tokens: 12,
                prompt_tokens_details: Some(openai::PromptTokensDetails {
                    cached_tokens: 4,
                    extra: {
                        let mut m = serde_json::Map::new();
                        m.insert("cache_write_tokens".to_string(), json!(2));
                        m.insert("future_input_detail".to_string(), json!(5));
                        m
                    },
                }),
                completion_tokens_details: Some(openai::CompletionTokensDetails {
                    reasoning_tokens: 1,
                    extra: {
                        let mut m = serde_json::Map::new();
                        m.insert("future_output_detail".to_string(), json!(6));
                        m
                    },
                }),
                extra: {
                    let mut m = serde_json::Map::new();
                    m.insert("cost".to_string(), json!("0.001"));
                    m.insert("future_counter".to_string(), json!(3));
                    m
                },
            },
            system_fingerprint: None,
        };
        let out = openai_to_responses(resp, Some(&req)).unwrap();
        assert_eq!(out.usage.extra["cost"], json!("0.001"));
        assert_eq!(out.usage.extra["future_counter"], json!(3));
        assert_eq!(out.usage.input_tokens_details.extra["cache_write_tokens"], json!(2));
        assert_eq!(out.usage.input_tokens_details.extra["future_input_detail"], json!(5));
        assert_eq!(out.usage.output_tokens_details.extra["future_output_detail"], json!(6));
        let wire = serde_json::to_value(&out).unwrap();
        assert_eq!(wire["usage"]["cost"], json!("0.001"));
        assert_eq!(wire["usage"]["future_counter"], json!(3));
        assert_eq!(wire["usage"]["input_tokens_details"]["cache_write_tokens"], json!(2));
        assert_eq!(wire["usage"]["input_tokens_details"]["future_input_detail"], json!(5));
        assert_eq!(wire["usage"]["output_tokens_details"]["future_output_detail"], json!(6));
    }

    #[test]
    fn responses_rejects_stateful_fields_explicitly() {
        for (field, value) in [
            ("background", json!(true)),
            ("conversation", json!("conv_1")),
            ("previous_response_id", json!("resp_prev")),
        ] {
            let mut v = json!({
                "model": "gpt-4",
                "input": "hi",
            });
            v[field] = value;
            let req: ResponsesRequest = serde_json::from_value(v).unwrap();
            let err = responses_to_openai(req).unwrap_err().to_string();
            assert!(
                err.contains("unsupported_feature") && err.contains(field),
                "{field}: {err}"
            );
        }
    }

    #[test]
    fn responses_rejects_non_function_tools_explicitly() {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "gpt-4",
            "input": "hi",
            "tools": [{"type": "web_search"}],
        }))
        .unwrap();
        let err = responses_to_openai(req).unwrap_err().to_string();
        assert!(err.contains("unsupported_feature"), "{err}");
        assert!(err.contains("web_search"), "{err}");
    }

    #[test]
    fn responses_rejects_nameless_function_tool() {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "gpt-4",
            "input": "hi",
            "tools": [{"type": "function", "parameters": {"type": "object"}}],
        }))
        .unwrap();
        let err = responses_to_openai(req).unwrap_err().to_string();
        assert!(err.contains("unsupported_feature"), "{err}");
    }
}
