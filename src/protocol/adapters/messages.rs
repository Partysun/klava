use serde_json::{Map, Value, json};

use super::super::NormalizeOptions;
use super::{
    Part, check_top_level_fields, copy_detail_extras, finalize_content,
    map_finish_reason_to_stop_reason, message_text, object, required_str, token_field,
    tool_choice_messages, unsupported,
};
use crate::error::{Error, Result};
use crate::models::openai;
use crate::utils::{
    anthropic_to_openai_id, clean_schema, openai_to_anthropic_id, openai_to_tool_id,
};

// ---------------------------------------------------------------------------
// Anthropic Messages -> Chat Completions
// ---------------------------------------------------------------------------

const MESSAGES_TOP_LEVEL: &[&str] = &[
    "model",
    "messages",
    "max_tokens",
    "system",
    "temperature",
    "top_p",
    "top_k",
    "stop_sequences",
    "stream",
    "tools",
    "metadata",
    "thinking",
    "tool_choice",
    "output_config",
    "service_tier",
    "context_management",
    "mcp_servers",
    "container",
    "betas",
];

fn anthropic_image_url(source: &Value) -> String {
    let Some(source) = source.as_object() else {
        return String::new();
    };
    match source.get("type").and_then(Value::as_str) {
        Some("url") => source
            .get("url")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        Some("base64") => format!(
            "data:{};base64,{}",
            source
                .get("media_type")
                .and_then(Value::as_str)
                .unwrap_or_default(),
            source.get("data").and_then(Value::as_str).unwrap_or_default()
        ),
        _ => String::new(),
    }
}

fn anthropic_document_text(source: &Value, title: Option<&str>, context: Option<&str>) -> Result<String> {
    let source = object(source, "document.source")?;
    let body = match source.get("type").and_then(Value::as_str) {
        Some("text") => source
            .get("data")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        Some("base64") => {
            let media_type = source.get("media_type").and_then(Value::as_str).unwrap_or_default();
            if !media_type.to_ascii_lowercase().starts_with("text/") {
                return Err(unsupported(format!(
                    "binary document blocks ({media_type}) cannot be proxied over Chat Completions; \
                     extract the text or use a provider with document support"
                )));
            }
            use base64::Engine as _;
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(source.get("data").and_then(Value::as_str).unwrap_or_default().as_bytes())
                .map_err(|e| Error::Transform(format!("invalid base64 document: {e}")))?;
            String::from_utf8(bytes).map_err(|_| {
                unsupported("document is not valid UTF-8 text")
            })?
        }
        Some("url") => {
            let url = source.get("url").and_then(Value::as_str).unwrap_or_default();
            return Err(unsupported(format!(
                "URL document sources ({url}) cannot be proxied over Chat Completions; \
                 include the document text directly"
            )));
        }
        Some("file") => {
            let file_id = source.get("file_id").and_then(Value::as_str).unwrap_or_default();
            return Err(unsupported(format!(
                "file document sources ({file_id}) cannot be proxied over Chat Completions; \
                 include the document text directly"
            )));
        }
        _ => return Err(unsupported("unknown Anthropic document source type")),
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

fn anthropic_message_to_chat(
    msg: &Value,
    forward_cache_control: bool,
    out: &mut Vec<Value>,
) -> Result<()> {
    let msg = object(msg, "message")?;
    let role = required_str(msg, "role")?;
    let content = msg.get("content").unwrap_or(&Value::Null);
    let Value::Array(blocks) = content else {
        let text = content
            .as_str()
            .unwrap_or_default()
            .to_string();
        out.push(message_text(role, Some(Value::String(text))));
        return Ok(());
    };

    let mut parts: Vec<Part> = Vec::new();
    let mut tool_calls: Vec<Value> = Vec::new();
    for block in blocks {
        let block = object(block, "content block")?;
        match block.get("type").and_then(Value::as_str) {
            Some("text") => {
                let text = block
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                match (forward_cache_control, block.get("cache_control")) {
                    (true, Some(cache_control)) => parts.push(Part::Raw(json!({
                        "type": "text",
                        "text": text,
                        "cache_control": cache_control,
                    }))),
                    _ => parts.push(Part::Text(text)),
                }
            }
            Some("image") => {
                let url = block
                    .get("source")
                    .map(anthropic_image_url)
                    .unwrap_or_default();
                if !url.is_empty() {
                    parts.push(Part::Raw(json!({
                        "type": "image_url",
                        "image_url": { "url": url },
                    })));
                }
            }
            Some("tool_use") => {
                let id = required_str(block, "id")?;
                let name = required_str(block, "name")?;
                let input = block.get("input").cloned().unwrap_or_else(|| json!({}));
                let arguments = serde_json::to_string(&input).map_err(Error::Serialization)?;
                tool_calls.push(json!({
                    "id": anthropic_to_openai_id(id),
                    "type": "function",
                    "function": { "name": name, "arguments": arguments },
                }));
            }
            Some("tool_result") => {
                let tool_use_id = required_str(block, "tool_use_id")?;
                let content_value = block.get("content").cloned().unwrap_or(Value::Null);
                let mut text = match content_value {
                    Value::String(s) => s,
                    other => serde_json::to_string(&other).map_err(Error::Serialization)?,
                };
                if block.get("is_error").and_then(Value::as_bool) == Some(true)
                    && !text.is_empty()
                    && !text.starts_with("Error:")
                {
                    text = format!("Error: {text}");
                }
                let content = match (forward_cache_control, block.get("cache_control")) {
                    (true, Some(cache_control)) => Some(Value::Array(vec![json!({
                        "type": "text",
                        "text": text,
                        "cache_control": cache_control,
                    })])),
                    _ => Some(Value::String(text)),
                };
                let mut tool = Map::new();
                tool.insert("role".into(), json!("tool"));
                if let Some(content) = content {
                    tool.insert("content".into(), content);
                }
                tool.insert("tool_call_id".into(), json!(anthropic_to_openai_id(tool_use_id)));
                out.push(Value::Object(tool));
            }
            Some("document") => {
                let source = block.get("source").unwrap_or(&Value::Null);
                let text = anthropic_document_text(
                    source,
                    block.get("title").and_then(Value::as_str),
                    block.get("context").and_then(Value::as_str),
                )?;
                parts.push(Part::Text(text));
            }
            Some("thinking") | Some("redacted_thinking") | Some("server_tool_use")
            | Some("web_search_tool_result") | Some("search_result") => {
                // Native-only history blocks cannot be replayed over Chat.
            }
            Some(other) => {
                return Err(unsupported(format!(
                    "unknown Anthropic content block type `{other}` cannot be proxied over Chat \
                     Completions; use a model entry with protocol = \"messages\""
                )));
            }
            None => {
                return Err(Error::Transform(
                    "Anthropic content block is missing `type`".to_string(),
                ));
            }
        }
    }

    if !parts.is_empty() || !tool_calls.is_empty() {
        let mut m = Map::new();
        m.insert("role".into(), json!(role));
        if let Some(content) = finalize_content(parts) {
            m.insert("content".into(), content);
        }
        if !tool_calls.is_empty() {
            m.insert("tool_calls".into(), Value::Array(tool_calls));
        }
        out.push(Value::Object(m));
    }
    Ok(())
}

pub(crate) fn messages_to_chat(value: &Value, options: &NormalizeOptions) -> Result<openai::OpenAIRequest> {
    let obj = object(value, "Anthropic request")?;
    check_top_level_fields(obj, MESSAGES_TOP_LEVEL)?;
    let model = required_str(obj, "model")?.to_string();
    let max_tokens = obj
        .get("max_tokens")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| Error::Transform("missing or invalid field `max_tokens`".to_string()))?;

    let mut messages: Vec<Value> = Vec::new();
    if let Some(system) = obj.get("system") {
        match system {
            Value::String(text) => messages.push(message_text("system", Some(json!(text)))),
            Value::Array(items) => {
                for item in items {
                    let item = object(item, "system message")?;
                    let text = item.get("text").and_then(Value::as_str).unwrap_or_default();
                    let content = match (options.cache_control, item.get("cache_control")) {
                        (true, Some(cache_control)) => Some(Value::Array(vec![json!({
                            "type": "text",
                            "text": text,
                            "cache_control": cache_control,
                        })])),
                        _ => Some(json!(text)),
                    };
                    messages.push(message_text("system", content));
                }
            }
            _ => return Err(Error::Transform("invalid system prompt shape".to_string())),
        }
    }
    let msg_items = obj
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| Error::Transform("missing or invalid field `messages`".to_string()))?;
    for msg in msg_items {
        anthropic_message_to_chat(msg, options.cache_control, &mut messages)?;
    }

    let mut tools: Vec<Value> = Vec::new();
    if let Some(tool_items) = obj.get("tools") {
        let tool_items = tool_items
            .as_array()
            .ok_or_else(|| Error::Transform("`tools` must be an array".to_string()))?;
        for tool in tool_items {
            let tool = object(tool, "tool")?;
            let name = tool.get("name").and_then(Value::as_str).unwrap_or_default();
            match tool.get("type").and_then(Value::as_str) {
                Some("BatchTool") => {}
                Some(kind) if kind.starts_with("web_search") => {}
                Some(kind) => {
                    return Err(unsupported(format!(
                        "Anthropic server tool '{name}' ({kind}) cannot be proxied over Chat \
                         Completions; use a model entry with protocol = \"messages\" or remove \
                         the server tool"
                    )));
                }
                None => {
                    let schema = tool.get("input_schema").cloned().unwrap_or(Value::Null);
                    if !schema.is_null() {
                        let mut function = Map::new();
                        function.insert("name".into(), json!(name));
                        if let Some(description) = tool.get("description")
                            && !description.is_null()
                        {
                            function.insert("description".into(), description.clone());
                        }
                        function.insert("parameters".into(), clean_schema(schema));
                        tools.push(json!({
                            "type": "function",
                            "function": Value::Object(function),
                        }));
                    }
                }
            }
        }
    }

    let mut root = Map::new();
    root.insert("model".into(), json!(model));
    root.insert("messages".into(), Value::Array(messages));
    root.insert("max_tokens".into(), json!(max_tokens));
    for key in ["temperature", "top_p"] {
        if let Some(f) = obj.get(key).and_then(Value::as_f64) {
            root.insert(key.into(), json!(f as f32));
        }
    }
    if let Some(stop) = obj.get("stop_sequences") {
        let stop = serde_json::from_value::<Vec<String>>(stop.clone())?;
        root.insert("stop".into(), json!(stop));
    }
    if let Some(stream) = obj.get("stream").and_then(Value::as_bool) {
        root.insert("stream".into(), json!(stream));
    }
    if !tools.is_empty() {
        root.insert("tools".into(), Value::Array(tools));
    }
    if let Some(tool_choice) = obj.get("tool_choice").and_then(tool_choice_messages) {
        root.insert("tool_choice".into(), tool_choice);
    }
    if obj
        .get("tool_choice")
        .and_then(|tc| tc.get("disable_parallel_tool_use"))
        .and_then(Value::as_bool)
        == Some(true)
    {
        root.insert("parallel_tool_calls".into(), json!(false));
    }
    if let Some(metadata) = obj.get("metadata") {
        root.insert("metadata".into(), metadata.clone());
    }
    if let Some(service_tier) = obj.get("service_tier").filter(|v| v.is_string()) {
        root.insert("service_tier".into(), service_tier.clone());
    }
    if let Some(top_k) = obj.get("top_k").and_then(Value::as_u64) {
        root.insert("top_k".into(), json!(top_k));
    }
    serde_json::from_value(Value::Object(root)).map_err(Into::into)
}


/// Render a Chat Completions JSON response into the Anthropic Messages shape.
pub(crate) fn render_messages_value(value: &Value) -> Result<Value> {
    let obj = object(value, "Chat completion")?;
    let choice = obj
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .and_then(Value::as_object)
        .ok_or_else(|| Error::Transform("No choices in response".to_string()))?;
    let message = choice
        .get("message")
        .and_then(Value::as_object)
        .ok_or_else(|| Error::Transform("No message in response choice".to_string()))?;

    let mut content = Vec::new();
    if let Some(reasoning) = message.get("reasoning_content").and_then(Value::as_str)
        && !reasoning.is_empty()
    {
        content.push(json!({ "type": "thinking", "thinking": reasoning }));
    }
    match message.get("content") {
        Some(Value::String(text)) if !text.is_empty() => {
            content.push(json!({ "type": "text", "text": text }));
        }
        Some(Value::Array(parts)) => {
            for part in parts {
                if let Some(text) = part.get("text").and_then(Value::as_str)
                    && !text.is_empty()
                {
                    content.push(json!({ "type": "text", "text": text }));
                }
            }
        }
        _ => {}
    }
    if let Some(tool_calls) = message.get("tool_calls").and_then(Value::as_array) {
        for call in tool_calls {
            let id = call
                .get("id")
                .and_then(Value::as_str)
                .ok_or_else(|| Error::Transform("Chat tool call is missing `id`".to_string()))?;
            let function = call
                .get("function")
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    Error::Transform("Chat tool call is missing `function`".to_string())
                })?;
            let name = function
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    Error::Transform("Chat tool call is missing `function.name`".to_string())
                })?;
            let arguments = function
                .get("arguments")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let input: Value =
                serde_json::from_str(arguments).unwrap_or_else(|_| json!({}));
            content.push(json!({
                "type": "tool_use",
                "id": openai_to_tool_id(id),
                "name": name,
                "input": input,
            }));
        }
    }
    // Anthropic rejects an empty `content` array on successful responses.
    if content.is_empty() {
        content.push(json!({ "type": "text", "text": "" }));
    }

    let stop_reason = choice
        .get("finish_reason")
        .and_then(Value::as_str)
        .map(map_finish_reason_to_stop_reason)
        .unwrap_or("end_turn");
    let stop_details = if stop_reason == "refusal" {
        json!({ "type": "refusal", "category": Value::Null, "explanation": Value::Null })
    } else {
        Value::Null
    };

    let usage = obj.get("usage").and_then(Value::as_object);
    let input_tokens = token_field(usage.and_then(|u| u.get("prompt_tokens"))) as u32;
    let output_tokens = token_field(usage.and_then(|u| u.get("completion_tokens"))) as u32;
    let mut usage_out = Map::new();
    usage_out.insert("input_tokens".into(), json!(input_tokens));
    usage_out.insert("output_tokens".into(), json!(output_tokens));
    if let Some(details) = usage
        .and_then(|u| u.get("prompt_tokens_details"))
        .and_then(Value::as_object)
    {
        let mut out = Map::new();
        out.insert(
            "cache_read_input_tokens".into(),
            json!(token_field(details.get("cached_tokens")) as u32),
        );
        out.insert(
            "cache_creation_input_tokens".into(),
            json!(token_field(details.get("cache_write_tokens")) as u32),
        );
        copy_detail_extras(&mut out, details, &["cached_tokens", "cache_write_tokens"]);
        usage_out.insert("input_tokens_details".into(), Value::Object(out));
    }
    if let Some(details) = usage
        .and_then(|u| u.get("completion_tokens_details"))
        .and_then(Value::as_object)
    {
        let mut out = Map::new();
        out.insert(
            "thinking_tokens".into(),
            json!(token_field(details.get("reasoning_tokens")) as u32),
        );
        copy_detail_extras(&mut out, details, &["reasoning_tokens"]);
        usage_out.insert("output_tokens_details".into(), Value::Object(out));
    }
    if let Some(u) = usage {
        for (key, value) in u {
            if !matches!(
                key.as_str(),
                "prompt_tokens"
                    | "completion_tokens"
                    | "total_tokens"
                    | "prompt_tokens_details"
                    | "completion_tokens_details"
            ) && !matches!(
                key.as_str(),
                "input_tokens"
                    | "output_tokens"
                    | "input_tokens_details"
                    | "output_tokens_details"
            ) {
                usage_out.insert(key.clone(), value.clone());
            }
        }
    }

    let id = obj
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let model = obj
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default();
    Ok(json!({
        "id": openai_to_anthropic_id(id),
        "type": "message",
        "role": "assistant",
        "content": content,
        "model": model,
        "stop_reason": stop_reason,
        "stop_sequence": Value::Null,
        "stop_details": stop_details,
        "usage": Value::Object(usage_out),
    }))
}

