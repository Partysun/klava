use crate::error::{Error, Result};
use crate::models::{anthropic, openai};
use crate::utils::clean_schema;
use crate::utils::{anthropic_to_openai_id, openai_to_anthropic_id, openai_to_tool_id};
use serde_json::{Value, json};

/// Transform Anthropic request to OpenAI format
/// Map an Anthropic `tool_choice` onto the OpenAI Chat Completions shape.
/// Anthropic's `any` is OpenAI's `required`; a named tool nests under
/// `function`. Returns `None` for unrecognized values.
fn anthropic_tool_choice_to_openai(tool_choice: &Value) -> Option<Value> {
    match tool_choice.get("type").and_then(Value::as_str) {
        Some("auto") => Some(json!("auto")),
        Some("any") => Some(json!("required")),
        Some("none") => Some(json!("none")),
        Some("tool") => tool_choice
            .get("name")
            .and_then(Value::as_str)
            .map(|name| json!({ "type": "function", "function": { "name": name } })),
        _ => None,
    }
}

pub fn anthropic_to_openai(
    req: anthropic::AnthropicRequest,
    reasoning_model: Option<String>,
    completion_model: Option<String>,
) -> Result<openai::OpenAIRequest> {
    anthropic_to_openai_with_options(req, reasoning_model, completion_model, false)
}

/// Same conversion, optionally forwarding Anthropic `cache_control` hints into
/// Chat Completions content parts for providers/gateways that understand them.
pub fn anthropic_to_openai_with_options(
    req: anthropic::AnthropicRequest,
    reasoning_model: Option<String>,
    completion_model: Option<String>,
    forward_cache_control: bool,
) -> Result<openai::OpenAIRequest> {
    // Thinking is requested when `thinking.type` is `enabled` or the newer
    // `adaptive`. `disabled` (and an absent block) mean no thinking.
    let has_thinking = req
        .extra
        .get("thinking")
        .and_then(|v| v.as_object())
        .and_then(|o| o.get("type").and_then(|t| t.as_str()))
        .is_some_and(|t| matches!(t, "enabled" | "adaptive"));

    // Use provided model or fall back to the model from the request
    let model = if has_thinking {
        reasoning_model
            .clone()
            .or_else(|| Some(req.model.clone()))
            .unwrap_or_else(|| req.model.clone())
    } else {
        completion_model
            .clone()
            .or_else(|| Some(req.model.clone()))
            .unwrap_or_else(|| req.model.clone())
    };

    // Convert messages
    let mut openai_messages = Vec::new();

    // Add system message if present
    if let Some(system) = req.system {
        match system {
            anthropic::SystemPrompt::Single(text) => {
                openai_messages.push(openai::Message {
                    role: "system".to_string(),
                    content: Some(openai::MessageContent::Text(text)),
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                    extra: Default::default(),
                });
            }
            anthropic::SystemPrompt::Multiple(messages) => {
                for msg in messages {
                    let content = match (forward_cache_control, msg.cache_control) {
                        (true, Some(cache_control)) => {
                            openai::MessageContent::Parts(vec![openai::ContentPart::Other(json!({
                                "type": "text",
                                "text": msg.text,
                                "cache_control": cache_control,
                            }))])
                        }
                        _ => openai::MessageContent::Text(msg.text),
                    };
                    openai_messages.push(openai::Message {
                        role: "system".to_string(),
                        content: Some(content),
                        tool_calls: None,
                        tool_call_id: None,
                        name: None,
                        extra: Default::default(),
                    });
                }
            }
        }
    }

    // Convert user/assistant messages
    for msg in req.messages {
        let converted = convert_message_with_options(msg, forward_cache_control)?;
        openai_messages.extend(converted);
    }

    // Convert tools. Client ("function") tools carry an `input_schema` and
    // become OpenAI functions. Anthropic *server* tools identify themselves by
    // `type`: the native `web_search_*` tool is handled by the local search
    // path when available (and ignored otherwise); any other server tool
    // (computer, bash, text editor, ...) has no Chat Completions equivalent and
    // fails explicitly instead of being silently dropped.
    let tools = match req.tools {
        None => None,
        Some(tools) => {
            let mut converted = Vec::new();
            for t in tools {
                match t.tool_type.as_deref() {
                    Some("BatchTool") => {}
                    Some(kind) if kind.starts_with("web_search") => {}
                    Some(kind) => {
                        return Err(Error::Transform(format!(
                            "unsupported_feature: Anthropic server tool '{}' ({kind}) cannot be \
                             proxied over Chat Completions; use a model entry with \
                             protocol = \"messages\" or remove the server tool",
                            t.name
                        )));
                    }
                    None => {
                        if !t.input_schema.is_null() {
                            converted.push(openai::Tool {
                                tool_type: "function".to_string(),
                                function: openai::Function {
                                    name: t.name,
                                    description: t.description,
                                    parameters: clean_schema(t.input_schema),
                                },
                            });
                        }
                    }
                }
            }
            if converted.is_empty() {
                None
            } else {
                Some(converted)
            }
        }
    };

    // Anthropic `tool_choice` -> OpenAI `tool_choice`.
    let tool_choice = req
        .extra
        .get("tool_choice")
        .and_then(anthropic_tool_choice_to_openai);

    let mut extra = serde_json::Map::new();
    // `disable_parallel_tool_use` (a sibling of `tool_choice`) maps to OpenAI's
    // top-level `parallel_tool_calls`.
    if req
        .extra
        .get("tool_choice")
        .and_then(|tc| tc.get("disable_parallel_tool_use"))
        .and_then(Value::as_bool)
        == Some(true)
    {
        extra.insert("parallel_tool_calls".to_string(), Value::Bool(false));
    }
    // Anthropic `metadata` (e.g. `{"user_id": "..."}`) passes through unchanged.
    if let Some(metadata) = req.metadata {
        extra.insert("metadata".to_string(), metadata);
    }
    // `service_tier` has the same Chat Completions spelling when present.
    if let Some(value) = req.extra.get("service_tier").filter(|v| v.is_string()) {
        extra.insert("service_tier".to_string(), value.clone());
    }
    // `top_k` is not part of OpenAI's strict schema, but OpenAI-compatible
    // providers (OpenRouter, vLLM, Ollama, ...) use the same top-level name;
    // preserve the Anthropic knob instead of dropping it on fallback.
    if let Some(top_k) = req.top_k {
        extra.insert("top_k".to_string(), json!(top_k));
    }

    Ok(openai::OpenAIRequest {
        model,
        messages: openai_messages,
        max_tokens: Some(req.max_tokens),
        temperature: req.temperature,
        top_p: req.top_p,
        stop: req.stop_sequences,
        stream: req.stream,
        tools,
        tool_choice,
        reasoning_effort: None,
        extra: Value::Object(extra),
    })
}

/// Convert a single Anthropic message to one or more OpenAI messages
#[cfg(test)]
fn convert_message(msg: anthropic::Message) -> Result<Vec<openai::Message>> {
    convert_message_with_options(msg, false)
}

fn convert_message_with_options(
    msg: anthropic::Message,
    forward_cache_control: bool,
) -> Result<Vec<openai::Message>> {
    let mut result = Vec::new();

    match msg.content {
        anthropic::MessageContent::Text(text) => {
            result.push(openai::Message {
                role: msg.role,
                content: Some(openai::MessageContent::Text(text)),
                tool_calls: None,
                tool_call_id: None,
                name: None,
                extra: Default::default(),
            });
        }
        anthropic::MessageContent::Blocks(blocks) => {
            let mut current_content_parts = Vec::new();
            let mut tool_calls = Vec::new();

            for block in blocks {
                match block {
                    anthropic::ContentBlock::Text { text, cache_control } => {
                        if forward_cache_control
                            && let Some(cache_control) = cache_control
                        {
                            current_content_parts.push(openai::ContentPart::Other(json!({
                                "type": "text",
                                "text": text,
                                "cache_control": cache_control,
                            })));
                        } else {
                            current_content_parts.push(openai::ContentPart::Text { text });
                        }
                    }
                    anthropic::ContentBlock::Image { source } => {
                        let url = match source.source_type.as_str() {
                            "url" => source.url.unwrap_or_default(),
                            "base64" => format!(
                                "data:{};base64,{}",
                                source.media_type.unwrap_or_default(),
                                source.data.unwrap_or_default()
                            ),
                            _ => String::new(),
                        };
                        if !url.is_empty() {
                            current_content_parts.push(openai::ContentPart::ImageUrl {
                                image_url: openai::ImageUrl { url },
                            });
                        }
                    }
                    anthropic::ContentBlock::ToolUse { id, name, input } => {
                        tool_calls.push(openai::ToolCall {
                            id: anthropic_to_openai_id(&id),
                            call_type: "function".to_string(),
                            function: openai::FunctionCall {
                                name,
                                arguments: serde_json::to_string(&input)
                                    .map_err(Error::Serialization)?,
                            },
                        });
                    }
                    anthropic::ContentBlock::ToolResult {
                        tool_use_id,
                        content,
                        is_error,
                        cache_control,
                    } => {
                        // Tool results become separate messages with role "tool".
                        // String content is passed through as-is; structured
                        // content is JSON-serialized.
                        let mut text = match content {
                            Value::String(s) => s,
                            other => serde_json::to_string(&other).map_err(Error::Serialization)?,
                        };

                        // OpenAI tool messages have no error flag; litellm marks
                        // failed tool executions by prefixing the content.
                        if is_error == Some(true) && !text.is_empty() && !text.starts_with("Error:")
                        {
                            text = format!("Error: {}", text);
                        }

                        let content = if forward_cache_control
                            && let Some(cache_control) = cache_control
                        {
                            openai::MessageContent::Parts(vec![openai::ContentPart::Other(
                                json!({
                                    "type": "text",
                                    "text": text,
                                    "cache_control": cache_control,
                                }),
                            )])
                        } else {
                            openai::MessageContent::Text(text)
                        };

                        result.push(openai::Message {
                            role: "tool".to_string(),
                            content: Some(content),
                            tool_calls: None,
                            tool_call_id: Some(anthropic_to_openai_id(&tool_use_id)),
                            name: None,
                            extra: Default::default(),
                        });
                    }
                    anthropic::ContentBlock::Document {
                        source,
                        title,
                        context,
                    } => {
                        let text = document_to_text(source, title.as_deref(), context.as_deref())?;
                        current_content_parts.push(openai::ContentPart::Text { text });
                    }
                    anthropic::ContentBlock::Thinking { .. } => {
                        // Skip thinking blocks in request
                    }
                    anthropic::ContentBlock::RedactedThinking { .. }
                    | anthropic::ContentBlock::ServerToolUse {}
                    | anthropic::ContentBlock::WebSearchToolResult {}
                    | anthropic::ContentBlock::SearchResult {} => {
                        // Native-only history blocks; the native messages
                        // protocol forwards them untouched, translated Chat
                        // requests cannot replay them.
                    }
                    anthropic::ContentBlock::Unknown => {
                        return Err(Error::Transform(
                            "unsupported_feature: unknown Anthropic content block type cannot be \
                             proxied over Chat Completions; use a model entry with \
                             protocol = \"messages\""
                                .to_string(),
                        ));
                    }
                }
            }

            // Add message with content and/or tool calls
            if !current_content_parts.is_empty() || !tool_calls.is_empty() {
                let content = if current_content_parts.is_empty() {
                    None
                } else if current_content_parts.len() == 1 {
                    match &current_content_parts[0] {
                        openai::ContentPart::Text { text } => {
                            Some(openai::MessageContent::Text(text.clone()))
                        }
                        _ => Some(openai::MessageContent::Parts(current_content_parts)),
                    }
                } else {
                    Some(openai::MessageContent::Parts(current_content_parts))
                };

                result.push(openai::Message {
                    role: msg.role,
                    content,
                    tool_calls: if tool_calls.is_empty() {
                        None
                    } else {
                        Some(tool_calls)
                    },
                    tool_call_id: None,
                    name: None,
                    extra: Default::default(),
                });
            }
        }
    }

    Ok(result)
}

/// Convert an Anthropic document block into text for Chat Completions.
///
/// Plain-text documents (inline `text` sources, or base64 with a `text/*`
/// media type) have an exact text equivalent. Binary/PDF, URL and file-id
/// sources would need provider-specific file APIs; reject them explicitly
/// instead of silently dropping the attachment.
fn document_to_text(
    source: anthropic::DocumentSource,
    title: Option<&str>,
    context: Option<&str>,
) -> Result<String> {
    let body = match source {
        anthropic::DocumentSource::Text { data, .. } => data,
        anthropic::DocumentSource::Base64 { media_type, data } => {
            if !media_type.to_ascii_lowercase().starts_with("text/") {
                return Err(Error::Transform(format!(
                    "unsupported_feature: binary document blocks ({media_type}) cannot be proxied \
                     over Chat Completions; extract the text or use a provider with document support"
                )));
            }
            use base64::Engine as _;
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(data.as_bytes())
                .map_err(|e| Error::Transform(format!("invalid base64 document: {e}")))?;
            String::from_utf8(bytes).map_err(|_| {
                Error::Transform("unsupported_feature: document is not valid UTF-8 text".to_string())
            })?
        }
        anthropic::DocumentSource::Url { url } => {
            return Err(Error::Transform(format!(
                "unsupported_feature: URL document sources ({url}) cannot be proxied over Chat \
                 Completions; include the document text directly"
            )));
        }
        anthropic::DocumentSource::File { file_id } => {
            return Err(Error::Transform(format!(
                "unsupported_feature: file document sources ({file_id}) cannot be proxied over Chat \
                 Completions; include the document text directly"
            )));
        }
        anthropic::DocumentSource::Unknown => {
            return Err(Error::Transform(
                "unsupported_feature: unknown Anthropic document source type".to_string(),
            ));
        }
    };
    let mut text = String::new();
    if let Some(title) = title.filter(|t| !t.is_empty()) {
        text.push_str(&format!("Document: {title}\n"));
    }
    if let Some(context) = context.filter(|c| !c.is_empty()) {
        text.push_str(&format!("Context: {context}\n"));
    }
    text.push_str(&body);
    Ok(text)
}

/// Transform OpenAI response to Anthropic format
pub fn openai_to_anthropic(resp: openai::OpenAIResponse) -> Result<anthropic::AnthropicResponse> {
    let choice = resp
        .choices
        .first()
        .ok_or_else(|| Error::Transform("No choices in response".to_string()))?;

    let mut content = Vec::new();

    // Add reasoning content first — Anthropic requires thinking blocks to
    // precede text/tool_use blocks. Qwen/GLM/DeepSeek return chain-of-thought
    // as `reasoning_content` on the assistant message (non-streaming only).
    if let Some(reasoning) = &choice.message.reasoning_content
        && !reasoning.is_empty()
    {
        content.push(anthropic::ResponseContent::Thinking {
            content_type: "thinking".to_string(),
            thinking: reasoning.clone(),
        });
    }

    // Add text content if present
    if let Some(text) = &choice.message.content
        && !text.is_empty()
    {
        content.push(anthropic::ResponseContent::Text {
            content_type: "text".to_string(),
            text: text.clone(),
        });
    }

    // Add tool calls if present
    if let Some(tool_calls) = &choice.message.tool_calls {
        for tool_call in tool_calls {
            let input: Value =
                serde_json::from_str(&tool_call.function.arguments).unwrap_or_else(|_| json!({}));

            content.push(anthropic::ResponseContent::ToolUse {
                content_type: "tool_use".to_string(),
                id: openai_to_tool_id(&tool_call.id),
                name: tool_call.function.name.clone(),
                input,
            });
        }
    }

    // Guarantee at least one content block — Anthropic rejects an empty
    // `content` array on successful responses, and a length-truncated
    // response from a no-text model can otherwise produce [].
    if content.is_empty() {
        content.push(anthropic::ResponseContent::Text {
            content_type: "text".to_string(),
            text: String::new(),
        });
    }

    // Map OpenAI finish_reason onto Anthropic stop_reason. OpenAI can
    // legitimately omit finish_reason on a successful response; Anthropic
    // treats stop_reason as required, so default to `end_turn`.
    let stop_reason = Some(String::from(
        choice
            .finish_reason
            .as_deref()
            .map(map_finish_reason_to_stop_reason)
            .unwrap_or("end_turn"),
    ));

    // Safety refusals arrive as a normal 200 with `stop_reason: "refusal"` and
    // a `stop_details` object. OpenAI expresses the same as
    // `finish_reason: "content_filter"`; the policy category is
    // provider-specific and unknown here, so its fields are null (a valid,
    // documented value).
    let stop_details = (stop_reason.as_deref() == Some("refusal"))
        .then(|| json!({ "type": "refusal", "category": Value::Null, "explanation": Value::Null }));

    Ok(anthropic::AnthropicResponse {
        id: openai_to_anthropic_id(&resp.id),
        response_type: "message".to_string(),
        role: "assistant".to_string(),
        content,
        model: resp.model,
        stop_reason,
        stop_sequence: None,
        stop_details,
        usage: anthropic::Usage {
            input_tokens: resp.usage.prompt_tokens,
            output_tokens: resp.usage.completion_tokens,
            input_tokens_details: resp.usage.prompt_tokens_details.as_ref().map(|d| {
                let cache_write = d
                    .extra
                    .get("cache_write_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                json!({
                    "cache_read_input_tokens": d.cached_tokens,
                    "cache_creation_input_tokens": cache_write,
                })
            }),
            output_tokens_details: resp.usage.completion_tokens_details.as_ref().map(|d| {
                json!({
                    "thinking_tokens": d.reasoning_tokens,
                })
            }),
            extra: resp.usage.extra,
        },
    })
}

/// Map an OpenAI `finish_reason` string to an Anthropic `stop_reason` string.
fn map_finish_reason_to_stop_reason(reason: &str) -> &'static str {
    match reason {
        "tool_calls" => "tool_use",
        "stop" => "end_turn",
        "length" => "max_tokens",
        // OpenAI filters unsafe content; Anthropic reports this as a refusal.
        "content_filter" => "refusal",
        _ => "end_turn",
    }
}

/// Map OpenAI finish reason to Anthropic stop reason
pub fn map_stop_reason(finish_reason: Option<&str>) -> Option<String> {
    finish_reason.map(|r| {
        match r {
            "tool_calls" => "tool_use",
            "stop" => "end_turn",
            "length" => "max_tokens",
            "content_filter" => "refusal",
            _ => "end_turn",
        }
        .to_string()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_image_block_becomes_base64_data_url() {
        let msg = anthropic::Message {
            role: "user".to_string(),
            content: anthropic::MessageContent::Blocks(vec![anthropic::ContentBlock::Image {
                source: anthropic::ImageSource {
                    source_type: "base64".to_string(),
                    media_type: Some("image/png".to_string()),
                    data: Some("iVBORw0KGgo=".to_string()),
                    url: None,
                },
            }]),
        };

        let converted = convert_message(msg).unwrap();
        let Some(openai::MessageContent::Parts(parts)) = &converted[0].content else {
            panic!("expected content parts, got {:?}", converted[0].content);
        };
        let Some(openai::ContentPart::ImageUrl { image_url }) = parts.first() else {
            panic!("expected an image part, got {parts:?}");
        };
        assert_eq!(image_url.url, "data:image/png;base64,iVBORw0KGgo=");
    }

    #[test]
    fn test_url_image_block_stays_a_url() {
        let msg = anthropic::Message {
            role: "user".to_string(),
            content: anthropic::MessageContent::Blocks(vec![anthropic::ContentBlock::Image {
                source: anthropic::ImageSource {
                    source_type: "url".to_string(),
                    media_type: None,
                    data: None,
                    url: Some("https://example.test/cat.png".to_string()),
                },
            }]),
        };
        let converted = convert_message(msg).unwrap();
        let Some(openai::MessageContent::Parts(parts)) = &converted[0].content else {
            panic!("expected content parts, got {:?}", converted[0].content);
        };
        let Some(openai::ContentPart::ImageUrl { image_url }) = parts.first() else {
            panic!("expected an image part, got {parts:?}");
        };
        assert_eq!(image_url.url, "https://example.test/cat.png");
    }

    #[test]
    fn test_document_blocks_convert_or_reject_explicitly() {
        // Plain text inline document becomes text content (title/context kept).
        let msg = anthropic::Message {
            role: "user".to_string(),
            content: anthropic::MessageContent::Blocks(vec![anthropic::ContentBlock::Document {
                source: anthropic::DocumentSource::Text {
                    media_type: Some("text/plain".to_string()),
                    data: "hello doc".to_string(),
                },
                title: Some("notes.txt".to_string()),
                context: Some("user uploaded".to_string()),
            }]),
        };
        let converted = convert_message(msg).unwrap();
        let text = match &converted[0].content {
            Some(openai::MessageContent::Text(text)) => text.clone(),
            Some(openai::MessageContent::Parts(parts)) => match &parts[0] {
                openai::ContentPart::Text { text } => text.clone(),
                other => panic!("expected text part, got {other:?}"),
            },
            other => panic!("expected content, got {other:?}"),
        };
        assert!(text.contains("Document: notes.txt"));
        assert!(text.contains("hello doc"));

        // Base64 text/plain is decoded.
        use base64::Engine as _;
        let encoded = base64::engine::general_purpose::STANDARD.encode("decoded pdf-ish text");
        let msg = anthropic::Message {
            role: "user".to_string(),
            content: anthropic::MessageContent::Blocks(vec![anthropic::ContentBlock::Document {
                source: anthropic::DocumentSource::Base64 {
                    media_type: "text/plain".to_string(),
                    data: encoded,
                },
                title: None,
                context: None,
            }]),
        };
        let converted = convert_message(msg).unwrap();
        let text = match &converted[0].content {
            Some(openai::MessageContent::Text(text)) => text.clone(),
            Some(openai::MessageContent::Parts(parts)) => match &parts[0] {
                openai::ContentPart::Text { text } => text.clone(),
                other => panic!("expected text part, got {other:?}"),
            },
            other => panic!("expected content, got {other:?}"),
        };
        assert_eq!(text, "decoded pdf-ish text");

        // Unknown future block types are rejected explicitly rather than
        // silently dropped.
        let msg = anthropic::Message {
            role: "user".to_string(),
            content: anthropic::MessageContent::Blocks(vec![anthropic::ContentBlock::Unknown]),
        };
        let err = convert_message(msg).unwrap_err().to_string();
        assert!(err.contains("unsupported_feature"), "{err}");

        // Binary PDFs / URL documents are explicit unsupported errors.
        for source in [
            anthropic::DocumentSource::Base64 {
                media_type: "application/pdf".to_string(),
                data: "AAAA".to_string(),
            },
            anthropic::DocumentSource::Url {
                url: "https://example.test/doc.pdf".to_string(),
            },
        ] {
            let msg = anthropic::Message {
                role: "user".to_string(),
                content: anthropic::MessageContent::Blocks(vec![
                    anthropic::ContentBlock::Document {
                        source,
                        title: None,
                        context: None,
                    },
                ]),
            };
            let err = convert_message(msg).unwrap_err().to_string();
            assert!(err.contains("unsupported_feature"), "{err}");
        }
    }

    #[test]
    fn test_clean_schema_removes_uri_format() {
        let schema = json!({
            "type": "string",
            "format": "uri"
        });

        let cleaned = clean_schema(schema);
        assert_eq!(cleaned.get("format"), None);
    }

    #[test]
    fn test_clean_schema_removes_nested_uri_format() {
        let schema = json!({
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "format": "uri"
                }
            }
        });

        let cleaned = clean_schema(schema);
        assert_eq!(cleaned["properties"]["url"].get("format"), None);
    }

    #[test]
    fn cache_control_hints_are_forwarded_only_when_enabled() {
        let req_json = json!({
            "model": "claude-opus-5",
            "max_tokens": 100,
            "system": [
                {"type": "text", "text": "system", "cache_control": {"type": "ephemeral"}}
            ],
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "text",
                    "text": "hello",
                    "cache_control": {"type": "ephemeral"}
                }]
            }]
        });
        // Default: hints are dropped for generic OpenAI-compatible providers.
        let req: anthropic::AnthropicRequest = serde_json::from_value(req_json.clone()).unwrap();
        let out = anthropic_to_openai(req, None, None).unwrap();
        let v = serde_json::to_value(&out).unwrap();
        assert!(v.get("cache_control").is_none());
        assert!(!v.to_string().contains("cache_control"), "{v}");

        // Enabled: hints travel on the text content parts.
        let req: anthropic::AnthropicRequest = serde_json::from_value(req_json).unwrap();
        let out = anthropic_to_openai_with_options(req, None, None, true).unwrap();
        let v = serde_json::to_value(&out).unwrap();
        let sys_part = &v["messages"][0]["content"][0];
        assert_eq!(
            sys_part["cache_control"],
            json!({"type": "ephemeral"}),
            "{v}"
        );
        let user_part = &v["messages"][1]["content"][0];
        assert_eq!(
            user_part["cache_control"],
            json!({"type": "ephemeral"}),
            "{v}"
        );
        assert_eq!(user_part["text"], json!("hello"));
    }

    #[test]
    fn tool_result_cache_control_is_forwarded_only_when_enabled() {
        let req_json = json!({
            "model": "claude-opus-5",
            "max_tokens": 100,
            "messages": [
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "toolu_1", "name": "read", "input": {}}]
                },
                {
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": "file body",
                        "cache_control": {"type": "ephemeral"}
                    }]
                }
            ]
        });
        let req: anthropic::AnthropicRequest = serde_json::from_value(req_json).unwrap();
        let out = anthropic_to_openai_with_options(req, None, None, true).unwrap();
        let v = serde_json::to_value(&out).unwrap();
        assert_eq!(v["messages"][1]["role"], "tool");
        assert_eq!(
            v["messages"][1]["content"][0]["cache_control"],
            json!({"type": "ephemeral"}),
            "{v}"
        );
        assert_eq!(v["messages"][1]["content"][0]["text"], "file body");
    }

    #[test]
    fn test_map_stop_reason() {
        assert_eq!(
            map_stop_reason(Some("tool_calls")),
            Some("tool_use".to_string())
        );
        assert_eq!(map_stop_reason(Some("stop")), Some("end_turn".to_string()));
        assert_eq!(
            map_stop_reason(Some("length")),
            Some("max_tokens".to_string())
        );
        // Safety filtering surfaces as an Anthropic refusal.
        assert_eq!(
            map_stop_reason(Some("content_filter")),
            Some("refusal".to_string())
        );
        assert_eq!(
            map_stop_reason(Some("unknown")),
            Some("end_turn".to_string())
        );
        assert_eq!(map_stop_reason(None), None);
    }

    /// Build an Anthropic request, overlaying `extra` keys onto the base body.
    fn anthropic_request_with(extra: Value) -> anthropic::AnthropicRequest {
        let mut base = json!({
            "model": "claude-opus-5",
            "max_tokens": 100,
            "messages": [{"role": "user", "content": "hi"}]
        });
        if let (Some(obj), Some(add)) = (base.as_object_mut(), extra.as_object()) {
            for (k, v) in add {
                obj.insert(k.clone(), v.clone());
            }
        }
        serde_json::from_value(base).unwrap()
    }

    #[test]
    fn anthropic_enabled_thinking_selects_reasoning_model() {
        let req =
            anthropic_request_with(json!({"thinking": {"type": "enabled", "budget_tokens": 1024}}));
        let out = anthropic_to_openai(
            req,
            Some("reasoner".to_string()),
            Some("completer".to_string()),
        )
        .unwrap();
        assert_eq!(out.model, "reasoner");
    }

    #[test]
    fn anthropic_adaptive_thinking_selects_reasoning_model() {
        // Newer Claude models use `adaptive`; it must select the reasoning model
        // just like `enabled`.
        let req = anthropic_request_with(json!({"thinking": {"type": "adaptive"}}));
        let out = anthropic_to_openai(
            req,
            Some("reasoner".to_string()),
            Some("completer".to_string()),
        )
        .unwrap();
        assert_eq!(out.model, "reasoner");
    }

    #[test]
    fn anthropic_disabled_thinking_selects_completion_model() {
        let req = anthropic_request_with(json!({"thinking": {"type": "disabled"}}));
        let out = anthropic_to_openai(
            req,
            Some("reasoner".to_string()),
            Some("completer".to_string()),
        )
        .unwrap();
        assert_eq!(out.model, "completer");
    }

    #[test]
    fn anthropic_server_tool_without_input_schema_is_dropped() {
        // Claude Code advertises Anthropic server tools (web_search, computer,
        // ...) that carry a `type` and no `input_schema`. The request must
        // parse (previously it 400'd with "missing field `input_schema`"), and
        // the server tool must not be forwarded as an OpenAI function — only
        // the client's own function tool survives.
        let req = anthropic_request_with(json!({
            "tools": [
                {"type": "web_search_20250305", "name": "web_search", "max_uses": 8},
                {
                    "name": "get_weather",
                    "description": "Look up the weather",
                    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}
                }
            ]
        }));

        let out = anthropic_to_openai(req, None, None).unwrap();
        let tools = out.tools.expect("client tool must survive");
        assert_eq!(tools.len(), 1, "only the client tool: {tools:?}");
        assert_eq!(tools[0].function.name, "get_weather");
    }

    #[test]
    fn anthropic_non_web_search_server_tools_are_rejected_explicitly() {
        let req = anthropic_request_with(json!({
            "tools": [{"type": "computer_20241022", "name": "computer", "display_width_px": 1024}]
        }));
        let err = anthropic_to_openai(req, None, None).unwrap_err().to_string();
        assert!(err.contains("unsupported_feature"), "{err}");
        assert!(err.contains("computer_20241022"), "{err}");

        // Native web_search stays allowed (the local search path handles it;
        // otherwise it is still ignored, matching Claude Code behaviour).
        let req = anthropic_request_with(json!({
            "tools": [{"type": "web_search_20250305", "name": "web_search", "max_uses": 8}]
        }));
        let out = anthropic_to_openai(req, None, None).unwrap();
        assert!(out.tools.is_none());
    }

    #[test]
    fn anthropic_to_openai_forwards_top_k() {
        let req = anthropic_request_with(json!({"top_k": 40}));
        let out = anthropic_to_openai(req, None, None).unwrap();
        assert_eq!(out.extra["top_k"], json!(40));
    }

    #[test]
    fn anthropic_to_openai_forwards_service_tier_when_string() {
        let req = anthropic_request_with(json!({"service_tier": "flex"}));
        let out = anthropic_to_openai(req, None, None).unwrap();
        assert_eq!(out.extra["service_tier"], json!("flex"));
    }

    #[test]
    fn anthropic_to_openai_forwards_tool_choice_and_metadata() {
        let req = anthropic_request_with(json!({
            "tools": [{
                "name": "get_weather",
                "description": "Look up the weather",
                "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}
            }],
            "tool_choice": {
                "type": "tool",
                "name": "get_weather",
                "disable_parallel_tool_use": true
            },
            "metadata": {"user_id": "u_123"}
        }));

        let out = anthropic_to_openai(req, None, None).unwrap();
        assert_eq!(
            out.tool_choice,
            Some(json!({"type": "function", "function": {"name": "get_weather"}}))
        );
        assert_eq!(out.extra["parallel_tool_calls"], json!(false));
        assert_eq!(out.extra["metadata"]["user_id"], json!("u_123"));
    }

    #[test]
    fn anthropic_tool_choice_auto_any_none_map_to_openai() {
        for (anthropic_type, expected) in [("auto", "auto"), ("any", "required"), ("none", "none")]
        {
            let req = anthropic_request_with(json!({"tool_choice": {"type": anthropic_type}}));
            let out = anthropic_to_openai(req, None, None).unwrap();
            assert_eq!(out.tool_choice, Some(json!(expected)));
        }
    }

    #[test]
    fn anthropic_without_tool_choice_leaves_it_unset() {
        let req = anthropic_request_with(json!({}));
        let out = anthropic_to_openai(req, None, None).unwrap();
        assert!(out.tool_choice.is_none());
        assert!(out.extra.get("parallel_tool_calls").is_none());
        assert!(out.extra.get("metadata").is_none());
    }

    fn response_with_finish_reason(finish_reason: &str) -> openai::OpenAIResponse {
        openai::OpenAIResponse {
            id: "chatcmpl-abc".to_string(),
            object: "chat.completion".to_string(),
            created: 0,
            model: "m".to_string(),
            choices: vec![openai::Choice {
                index: 0,
                message: openai::ChoiceMessage {
                    role: "assistant".to_string(),
                    content: None,
                    tool_calls: None,
                    reasoning_content: None,
                },
                finish_reason: Some(finish_reason.to_string()),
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
        }
    }

    #[test]
    fn openai_to_anthropic_maps_content_filter_to_refusal_with_stop_details() {
        let resp = response_with_finish_reason("content_filter");
        let out = openai_to_anthropic(resp).unwrap();

        assert_eq!(out.stop_reason.as_deref(), Some("refusal"));
        let details = out
            .stop_details
            .as_ref()
            .expect("stop_details is present on a refusal");
        assert_eq!(details["type"], json!("refusal"));
        assert!(details["category"].is_null());
        assert!(details["explanation"].is_null());
    }

    #[test]
    fn openai_to_anthropic_stop_details_absent_for_normal_stop() {
        let resp = response_with_finish_reason("stop");
        let out = openai_to_anthropic(resp).unwrap();

        assert_eq!(out.stop_reason.as_deref(), Some("end_turn"));
        assert!(out.stop_details.is_none());
    }

    #[test]
    fn openai_to_anthropic_maps_reasoning_content_to_thinking_block() {
        let resp = openai::OpenAIResponse {
            id: "chatcmpl-abc".to_string(),
            object: "chat.completion".to_string(),
            created: 0,
            model: "zai-org/GLM-4.7".to_string(),
            choices: vec![openai::Choice {
                index: 0,
                message: openai::ChoiceMessage {
                    role: "assistant".to_string(),
                    content: Some("The answer".to_string()),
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

        let anthropic_resp = openai_to_anthropic(resp).unwrap();

        // Thinking block must precede text block.
        assert_eq!(anthropic_resp.content.len(), 2);
        match &anthropic_resp.content[0] {
            anthropic::ResponseContent::Thinking { thinking, .. } => {
                assert_eq!(thinking, "Let me think...");
            }
            other => panic!("expected thinking block first, got {other:?}"),
        }
        match &anthropic_resp.content[1] {
            anthropic::ResponseContent::Text { text, .. } => assert_eq!(text, "The answer"),
            other => panic!("expected text block, got {other:?}"),
        }

        assert_eq!(anthropic_resp.usage.input_tokens, 10);
        assert_eq!(anthropic_resp.usage.output_tokens, 5);
        let output_details = anthropic_resp.usage.output_tokens_details.as_ref().unwrap();
        assert_eq!(output_details["thinking_tokens"], 3);
        let input_details = anthropic_resp.usage.input_tokens_details.as_ref().unwrap();
        assert_eq!(input_details["cache_read_input_tokens"], 7);
    }

    #[test]
    fn openai_to_anthropic_preserves_cache_creation_details() {
        let resp = openai::OpenAIResponse {
            id: "chatcmpl-abc".to_string(),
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
                prompt_tokens: 1000,
                completion_tokens: 50,
                total_tokens: 1050,
                prompt_tokens_details: Some(openai::PromptTokensDetails {
                    cached_tokens: 800,
                    extra: {
                        let mut m = serde_json::Map::new();
                        m.insert("cache_write_tokens".to_string(), json!(100));
                        m
                    },
                }),
                completion_tokens_details: None,
                ..Default::default()
            },
            system_fingerprint: None,
        };
        let out = openai_to_anthropic(resp).unwrap();
        let details = out.usage.input_tokens_details.as_ref().unwrap();
        assert_eq!(details["cache_read_input_tokens"], json!(800));
        assert_eq!(details["cache_creation_input_tokens"], json!(100));
    }

    #[test]
    fn openai_to_anthropic_preserves_extra_usage_fields() {
        let resp = openai::OpenAIResponse {
            id: "chatcmpl-abc".to_string(),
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
                extra: {
                    let mut m = serde_json::Map::new();
                    m.insert("cost".to_string(), json!("0.001"));
                    m.insert("currency".to_string(), json!("RUB"));
                    m.insert("future_counter".to_string(), json!(3));
                    m
                },
                ..Default::default()
            },
            system_fingerprint: None,
        };
        let out = openai_to_anthropic(resp).unwrap();
        assert_eq!(out.usage.extra["cost"], json!("0.001"));
        assert_eq!(out.usage.extra["currency"], json!("RUB"));
        assert_eq!(out.usage.extra["future_counter"], json!(3));
        let wire = serde_json::to_value(&out).unwrap();
        assert_eq!(wire["usage"]["cost"], json!("0.001"));
        assert_eq!(wire["usage"]["future_counter"], json!(3));
    }

    #[test]
    fn anthropic_to_openai_tool_result_string_content_and_error_flag() {
        let req = anthropic::AnthropicRequest {
            model: "gpt-4".to_string(),
            messages: vec![
                anthropic::Message {
                    role: "assistant".to_string(),
                    content: anthropic::MessageContent::Blocks(vec![
                        anthropic::ContentBlock::ToolUse {
                            id: "toolu_abc".to_string(),
                            name: "bash".to_string(),
                            input: json!({"cmd": "ls"}),
                        },
                    ]),
                },
                anthropic::Message {
                    role: "user".to_string(),
                    content: anthropic::MessageContent::Blocks(vec![
                        anthropic::ContentBlock::ToolResult {
                            tool_use_id: "toolu_abc".to_string(),
                            content: json!("ls output"),
                            is_error: Some(true),
                            cache_control: None,
                        },
                    ]),
                },
            ],
            max_tokens: 100,
            system: None,
            temperature: None,
            top_p: None,
            top_k: None,
            stop_sequences: None,
            stream: None,
            tools: None,
            metadata: None,
            extra: json!({}),
        };

        let openai_req = anthropic_to_openai(req, None, None).unwrap();

        // assistant (tool_calls) + tool message
        assert_eq!(openai_req.messages.len(), 2);
        let tool_msg = &openai_req.messages[1];
        assert_eq!(tool_msg.role, "tool");
        // String content is unquoted and error flag becomes a prefix.
        match &tool_msg.content {
            Some(openai::MessageContent::Text(text)) => {
                assert_eq!(text, "Error: ls output");
            }
            other => panic!("expected text content, got {other:?}"),
        }
        assert_eq!(tool_msg.tool_call_id.as_deref(), Some("call_abc"));
    }

    #[test]
    fn anthropic_to_openai_tool_result_structured_content_serialized() {
        let req = anthropic::AnthropicRequest {
            model: "gpt-4".to_string(),
            messages: vec![anthropic::Message {
                role: "user".to_string(),
                content: anthropic::MessageContent::Blocks(vec![
                    anthropic::ContentBlock::ToolResult {
                        tool_use_id: "toolu_xyz".to_string(),
                        content: json!([{"type": "text", "text": "ok"}]),
                        is_error: None,
                        cache_control: None,
                    },
                ]),
            }],
            max_tokens: 100,
            system: None,
            temperature: None,
            top_p: None,
            top_k: None,
            stop_sequences: None,
            stream: None,
            tools: None,
            metadata: None,
            extra: json!({}),
        };

        let openai_req = anthropic_to_openai(req, None, None).unwrap();
        match &openai_req.messages[0].content {
            Some(openai::MessageContent::Text(text)) => {
                assert!(text.contains("ok"), "got: {text}");
            }
            other => panic!("expected text content, got {other:?}"),
        }
    }
}
