use crate::error::{Error, Result};
use crate::models::responses::ResponsesRequest;
use crate::models::{openai, responses};
use crate::utils::{clean_schema, openai_to_call_id};
use serde_json::{Value, json};

/// Map a Responses API `tool_choice` onto the OpenAI Chat Completions shape.
/// Responses names the function directly (`{"type":"function","name":"x"}`),
/// while Chat Completions nests it under `function`. Returns `None` for values
/// with no OpenAI equivalent (e.g. `allowed_tools`).
fn responses_tool_choice_to_openai(tool_choice: &Value) -> Option<Value> {
    match tool_choice {
        Value::String(_) => Some(tool_choice.clone()),
        Value::Object(obj) => {
            if let Some(name) = obj.get("name").and_then(Value::as_str) {
                Some(json!({ "type": "function", "function": { "name": name } }))
            } else if obj.contains_key("function") {
                Some(tool_choice.clone())
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Map a Responses `text.format` onto the OpenAI `response_format` shape.
/// Plain text (the default) has no OpenAI equivalent and is dropped.
fn responses_text_format_to_openai(format: &responses::ResponsesTextFormat) -> Option<Value> {
    match format.format_type.as_str() {
        "json_schema" => Some(json!({
            "type": "json_schema",
            "json_schema": {
                "name": format.name.clone().unwrap_or_else(|| "response".to_string()),
                "schema": format.format_schema.clone().unwrap_or_else(|| json!({})),
                "strict": format.strict.unwrap_or(false),
            }
        })),
        _ => None,
    }
}

/// Convert a Responses content field into the plain text an OpenAI Chat
/// message carries. Used where the Chat surface has no multimodal equivalent
/// (tool result content).
fn content_to_text(content: Option<responses::ResponsesContent>) -> String {
    match content {
        Some(responses::ResponsesContent::Text(text)) => text,
        Some(responses::ResponsesContent::Array(content_array)) => content_array
            .iter()
            .map(|item| match item {
                responses::ResponsesContentItem::InputText { text } => text.clone(),
                responses::ResponsesContentItem::OutputText { text } => text.clone(),
                responses::ResponsesContentItem::InputImage { .. } => "[IMAGE]".to_string(),
                responses::ResponsesContentItem::InputFile { .. } => "[FILE]".to_string(),
            })
            .collect::<Vec<_>>()
            .join(" "),
        None => String::new(),
    }
}

/// Convert a Responses message's content into Chat Completions content.
/// Text-only content stays a single string (preserving the old joining
/// behaviour); `input_image` with an `image_url` becomes a real `image_url`
/// part instead of a text placeholder.
fn content_to_openai(content: Option<responses::ResponsesContent>) -> openai::MessageContent {
    match content {
        Some(responses::ResponsesContent::Text(text)) => openai::MessageContent::Text(text),
        Some(responses::ResponsesContent::Array(items)) => {
            let has_media = items.iter().any(|item| {
                matches!(
                    item,
                    responses::ResponsesContentItem::InputImage {
                        image_url: Some(_),
                        ..
                    }
                )
            });
            if !has_media {
                let text = items
                    .iter()
                    .map(|item| match item {
                        responses::ResponsesContentItem::InputText { text } => text.clone(),
                        responses::ResponsesContentItem::OutputText { text } => text.clone(),
                        responses::ResponsesContentItem::InputImage { .. } => {
                            "[IMAGE]".to_string()
                        }
                        responses::ResponsesContentItem::InputFile { .. } => "[FILE]".to_string(),
                    })
                    .collect::<Vec<_>>()
                    .join(" ");
                return openai::MessageContent::Text(text);
            }
            let mut parts = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    responses::ResponsesContentItem::InputText { text } => {
                        parts.push(openai::ContentPart::Text { text });
                    }
                    responses::ResponsesContentItem::OutputText { text } => {
                        parts.push(openai::ContentPart::Text { text });
                    }
                    responses::ResponsesContentItem::InputImage {
                        image_url: Some(url),
                        ..
                    } => {
                        parts.push(openai::ContentPart::ImageUrl {
                            image_url: openai::ImageUrl { url },
                        });
                    }
                    responses::ResponsesContentItem::InputImage { .. } => {
                        parts.push(openai::ContentPart::Text {
                            text: "[IMAGE]".to_string(),
                        });
                    }
                    responses::ResponsesContentItem::InputFile { .. } => {
                        parts.push(openai::ContentPart::Text {
                            text: "[FILE]".to_string(),
                        });
                    }
                }
            }
            openai::MessageContent::Parts(parts)
        }
        None => openai::MessageContent::Text(String::new()),
    }
}

/// Chat Completions has no `developer` role; Responses uses it for harness
/// notes and developer instructions. Providers that reject `developer` accept
/// the same content as a `system` message.
fn normalize_response_role(role: String) -> String {
    if role == "developer" {
        "system".to_string()
    } else {
        role
    }
}

fn append_assistant_text(message: &mut openai::Message, text: &str) {
    if text.is_empty() {
        return;
    }
    match &mut message.content {
        None => message.content = Some(openai::MessageContent::Text(text.to_string())),
        Some(openai::MessageContent::Text(existing)) => {
            if !existing.is_empty() {
                existing.push('\n');
            }
            existing.push_str(text);
        }
        Some(openai::MessageContent::Parts(parts)) => {
            parts.push(openai::ContentPart::Text {
                text: text.to_string(),
            });
        }
    }
}

/// Transform Responses request to OpenAI format
pub fn responses_to_openai(req: ResponsesRequest) -> Result<openai::OpenAIRequest> {
    // Chat Completions upstreams are stateless: reject stateful Responses
    // controls loudly instead of echoing fields that do nothing.
    if req.background {
        return Err(Error::Transform(
            "unsupported_feature: background responses are not supported behind klava; \
             retry with background=false and stream=true or false"
                .to_string(),
        ));
    }
    if req.conversation.is_some() {
        return Err(Error::Transform(
            "unsupported_feature: conversation is not supported behind klava; \
             send the full input history instead"
                .to_string(),
        ));
    }
    if req
        .extra
        .get("previous_response_id")
        .is_some_and(|v| !v.is_null())
    {
        return Err(Error::Transform(
            "unsupported_feature: previous_response_id is not supported behind klava; \
             send the full input history instead"
                .to_string(),
        ));
    }

    // Convert input items to OpenAI messages
    let mut openai_messages = Vec::new();

    // Top-level `instructions` is the system prompt. OpenAI-compatible
    // providers only see it once it becomes a leading system message.
    if let Some(instructions) = req.instructions.clone()
        && !instructions.is_empty()
    {
        openai_messages.push(openai::Message {
            role: "system".to_string(),
            content: Some(openai::MessageContent::Text(instructions)),
            tool_calls: None,
            tool_call_id: None,
            name: None,
            extra: Default::default(),
        });
    }

    // Handle the ResponsesInput enum which can be either a single string or array of InputItems
    match req.input {
        responses::ResponsesInput::Text(text) => {
            // Single text input becomes a user message
            openai_messages.push(openai::Message {
                role: "user".to_string(),
                content: Some(openai::MessageContent::Text(text)),
                tool_calls: None,
                tool_call_id: None,
                name: None,
                extra: Default::default(),
            });
        }
        responses::ResponsesInput::Items(input_items) => {
            for input_item in input_items {
                match input_item {
                    responses::InputItem::Message { role, content } => {
                        let role = normalize_response_role(role);
                        let content_text = content_to_text(content.clone());

                        // A turn's assistant text and its function calls arrive
                        // as separate items. Chat Completions expects one
                        // assistant message carrying both, and consecutive
                        // assistant tool-call messages are rejected by many
                        // providers when calls are parallel.
                        if role == "assistant"
                            && let Some(last) = openai_messages.last_mut()
                            && last.role == "assistant"
                            && last.tool_call_id.is_none()
                        {
                            append_assistant_text(last, &content_text);
                            continue;
                        }

                        openai_messages.push(openai::Message {
                            role,
                            content: Some(content_to_openai(content)),
                            tool_calls: None,
                            tool_call_id: None,
                            name: None,
                            extra: Default::default(),
                        });
                    }
                    responses::InputItem::FunctionCall {
                        id: _,
                        call_id,
                        name,
                        arguments,
                    } => {
                        let tool_call = openai::ToolCall {
                            id: call_id,
                            call_type: "function".to_string(),
                            function: openai::FunctionCall { name, arguments },
                        };

                        if let Some(last) = openai_messages.last_mut()
                            && last.role == "assistant"
                            && last.tool_call_id.is_none()
                        {
                            last.tool_calls.get_or_insert_with(Vec::new).push(tool_call);
                        } else {
                            openai_messages.push(openai::Message {
                                role: "assistant".to_string(),
                                content: None,
                                tool_calls: Some(vec![tool_call]),
                                tool_call_id: None,
                                name: None,
                                extra: Default::default(),
                            });
                        }
                    }
                    responses::InputItem::FunctionCallOutput { call_id, output } => {
                        // Add as tool message
                        let content_str = match output {
                            responses::FunctionCallOutputValue::Text(text) => text,
                            responses::FunctionCallOutputValue::Content(content_array) => {
                                content_to_text(Some(responses::ResponsesContent::Array(
                                    content_array,
                                )))
                            }
                        };

                        openai_messages.push(openai::Message {
                            role: "tool".to_string(),
                            content: Some(openai::MessageContent::Text(content_str)),
                            tool_calls: None,
                            tool_call_id: Some(call_id),
                            name: None,
                            extra: Default::default(),
                        });
                    }
                    responses::InputItem::Reasoning { .. } => {
                        // Reasoning items are opaque to OpenAI Chat upstreams
                        // (their `encrypted_content` verifies only for the
                        // model that produced it). Replaying them as text
                        // pollutes the conversation, so leave them out.
                    }
                }
            }
        }
    }

    // Convert tools. Only function tools have a Chat Completions equivalent;
    // provider-hosted tools (web_search, file_search, computer_use, ...) and
    // freeform custom tools must not be silently rewritten into `unnamed_tool`.
    let tools = if req.tools.is_empty() {
        None
    } else {
        let mut converted = Vec::with_capacity(req.tools.len());
        for t in req.tools {
            if t.tool_type != "function" {
                return Err(Error::Transform(format!(
                    "unsupported_feature: Responses tool type '{}' cannot be proxied \
                     over Chat Completions",
                    t.tool_type
                )));
            }
            let name = t
                .name
                .filter(|n| !n.is_empty())
                .ok_or_else(|| {
                    Error::Transform(
                        "unsupported_feature: Responses function tool is missing a name"
                            .to_string(),
                    )
                })?;
            converted.push(openai::Tool {
                tool_type: "function".to_string(),
                function: openai::Function {
                    name,
                    description: t.description,
                    parameters: clean_schema(t.parameters),
                },
            });
        }
        Some(converted)
    };

    // Forward `reasoning.effort` when the Responses request set one.
    let reasoning_effort = req
        .reasoning
        .as_ref()
        .and_then(|r| r.effort.as_deref())
        .and_then(openai::ReasoningEffort::parse);

    // Forward `tool_choice` in the OpenAI Chat Completions shape.
    let tool_choice = req
        .extra
        .get("tool_choice")
        .and_then(responses_tool_choice_to_openai);

    // Fields OpenAI carries at the top level but the Responses request only
    // exposes as siblings: `parallel_tool_calls` and `text.format`
    // (→ `response_format`). `OpenAIRequest.extra` is flattened on serialize.
    let mut extra = serde_json::Map::new();
    // Forward Responses fields that have the same Chat Completions spelling
    // instead of silently dropping them on the fallback path.
    for key in [
        "metadata",
        "user",
        "service_tier",
        "store",
        "max_tool_calls",
        "prompt_cache_key",
        "safety_identifier",
    ] {
        if let Some(value) = req.extra.get(key) {
            extra.insert(key.to_string(), value.clone());
        }
    }
    if let Some(v) = req.extra.get("parallel_tool_calls") {
        extra.insert("parallel_tool_calls".to_string(), v.clone());
    }
    if let Some(format) = req.text.as_ref().and_then(|t| t.format.as_ref())
        && let Some(response_format) = responses_text_format_to_openai(format)
    {
        extra.insert("response_format".to_string(), response_format);
    }

    Ok(openai::OpenAIRequest {
        model: req.model,
        messages: openai_messages,
        max_tokens: req
            .max_output_tokens
            .and_then(|x| if x > 0 { Some(x as u32) } else { None }),
        temperature: req
            .temperature
            .and_then(|x| (0.0..=2.0).contains(&x).then_some(x as f32)),
        top_p: req
            .top_p
            .and_then(|x| (0.0..=1.0).contains(&x).then_some(x as f32)),
        stop: None, // ResponsesRequest doesn't have an equivalent stop field
        stream: req.stream,
        tools,
        tool_choice,
        reasoning_effort,
        extra: Value::Object(extra),
    })
}

/// Transform OpenAI response to Responses format.
///
/// `req` (optional) is the original Responses request; its parameters are
/// echoed back on the response so Codex sees a coherent object
/// (tools, temperature, truncation, ...).
pub fn openai_to_responses(
    resp: openai::OpenAIResponse,
    req: Option<&responses::ResponsesRequest>,
) -> Result<responses::ResponsesResponse> {
    let choice = resp
        .choices
        .first()
        .ok_or_else(|| Error::Transform("No choices in response".to_string()))?;

    // Create output items based on the OpenAI response
    let mut output_items = Vec::new();

    // Add reasoning item first. Qwen/GLM/CloudRu return chain-of-thought as
    // `reasoning_content` on the assistant message (non-streaming only).
    if let Some(reasoning) = &choice.message.reasoning_content
        && !reasoning.is_empty()
    {
        let item_id = format!("rs_{}", uuid::Uuid::new_v4().as_simple());
        output_items.push(responses::ResponsesOutputItem {
            id: item_id.clone(),
            item_type: "reasoning".to_string(),
            status: Some("completed".to_string()),
            role: None,
            content: None,
            call_id: None,
            name: None,
            arguments: None,
            summary: Some(vec![responses::ResponsesReasoningSummary {
                summary_type: "summary_text".to_string(),
                text: reasoning.clone(),
            }]),
            encrypted_content: Some(reasoning.clone()),
        });
    }

    // Add the main message content if present
    if let Some(content) = &choice.message.content {
        output_items.push(responses::ResponsesOutputItem {
            id: format!("msg_{}", uuid::Uuid::new_v4()),
            item_type: "message".to_string(),
            status: Some("completed".to_string()),
            role: Some(choice.message.role.clone()),
            content: Some(vec![responses::ResponsesOutputContent {
                content_type: "output_text".to_string(),
                text: content.clone(),
                annotations: vec![],
                logprobs: vec![],
            }]),
            call_id: None,
            name: None,
            arguments: None,
            summary: None,
            encrypted_content: None,
        });
    }

    // Add tool calls if present
    if let Some(tool_calls) = &choice.message.tool_calls {
        for tool_call in tool_calls {
            let args: Value =
                serde_json::from_str(&tool_call.function.arguments).unwrap_or_else(|_| json!({}));
            // Upstream vLLM/CloudRu/Qwen emit `chatcmpl-tool-…` ids; the
            // Responses API expects `call_…`.
            let call_id = openai_to_call_id(&tool_call.id);

            output_items.push(responses::ResponsesOutputItem {
                id: call_id.clone(),
                item_type: "function_call".to_string(),
                status: Some("completed".to_string()),
                role: Some(choice.message.role.clone()),
                content: None,
                call_id: Some(call_id),
                name: Some(tool_call.function.name.clone()),
                arguments: Some(serde_json::to_string(&args).unwrap_or_default()),
                summary: None,
                encrypted_content: None,
            });
        }
    }

    // Responses API ids are `resp_…`; normalize upstream `chatcmpl-…` ids.
    let id = if resp.id.starts_with("resp_") {
        resp.id.clone()
    } else {
        format!("resp_{}", resp.id)
    };

    // Echo request parameters where the upstream response doesn't carry them.
    let (
        tools,
        tool_choice,
        truncation,
        parallel_tool_calls,
        temperature,
        top_p,
        max_output_tokens,
        instructions,
        previous_response_id,
        store,
        metadata,
        service_tier,
    ) = match req {
        Some(req) => (
            req.tools.clone(),
            req.extra
                .get("tool_choice")
                .cloned()
                .unwrap_or_else(|| json!("auto")),
            req.truncation
                .clone()
                .unwrap_or_else(|| "disabled".to_string()),
            req.extra
                .get("parallel_tool_calls")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            req.temperature.unwrap_or(1.0),
            req.top_p.unwrap_or(1.0),
            req.max_output_tokens,
            req.instructions.clone(),
            req.extra
                .get("previous_response_id")
                .and_then(Value::as_str)
                .map(String::from),
            req.extra
                .get("store")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            req.extra
                .get("metadata")
                .cloned()
                .unwrap_or_else(|| json!({})),
            req.extra
                .get("service_tier")
                .and_then(Value::as_str)
                .map(String::from),
        ),
        None => (
            vec![],
            json!("auto"),
            "disabled".to_string(),
            true,
            1.0,
            1.0,
            None,
            None,
            None,
            false,
            json!({}),
            None,
        ),
    };

    // Generate current timestamp as i64 (Unix timestamp)
    let now = chrono::Utc::now().timestamp();

    let cached_tokens = resp
        .usage
        .prompt_tokens_details
        .as_ref()
        .map(|d| d.cached_tokens)
        .unwrap_or(0);
    let reasoning_tokens = resp
        .usage
        .completion_tokens_details
        .as_ref()
        .map(|d| d.reasoning_tokens)
        .unwrap_or(0);
    let input_detail_extra = resp
        .usage
        .prompt_tokens_details
        .as_ref()
        .map(|d| d.extra.clone())
        .unwrap_or_default();
    let output_detail_extra = resp
        .usage
        .completion_tokens_details
        .as_ref()
        .map(|d| d.extra.clone())
        .unwrap_or_default();

    Ok(responses::ResponsesResponse {
        id,
        response_object: "response".to_string(),
        created_at: now,
        completed_at: Some(now), // Set completed_at to the same time for now
        status: "completed".to_string(),
        incomplete_details: None,
        model: resp.model,
        previous_response_id,
        instructions,
        output: output_items,
        error: None,
        tools,
        tool_choice,
        truncation,
        parallel_tool_calls,
        text: responses::ResponsesTextField {
            format: responses::ResponsesTextFormat {
                format_type: "text".to_string(),
                name: None,
                format_schema: None,
                strict: None,
            },
        },
        top_p,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        top_logprobs: 0,
        temperature,
        reasoning: None,
        usage: responses::ResponsesUsage {
            input_tokens: resp.usage.prompt_tokens as i32,
            output_tokens: resp.usage.completion_tokens as i32,
            total_tokens: resp.usage.total_tokens as i32,
            input_tokens_details: responses::ResponsesInputTokensDetails {
                cached_tokens: cached_tokens as i32,
                extra: input_detail_extra,
            },
            output_tokens_details: responses::ResponsesOutputTokensDetails {
                reasoning_tokens: reasoning_tokens as i32,
                extra: output_detail_extra,
            },
            extra: resp.usage.extra,
        },
        max_output_tokens_field: max_output_tokens,
        max_tool_calls: None,
        store,
        background: false,
        service_tier: service_tier.unwrap_or_else(|| "default".to_string()),
        metadata,
        safety_identifier: None,
        prompt_cache_key: None,
    })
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
