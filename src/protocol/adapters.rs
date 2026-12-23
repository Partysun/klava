//! Lossless request adapters: client JSON `Value` -> normalized Chat request.
//!
//! These replace the typed Anthropic/Responses request translators on fallback
//! paths. Unknown top-level fields are rejected explicitly (`400
//! unsupported_feature`) instead of being silently dropped; native protocol
//! forwarding never enters this module and preserves the raw envelope.

use serde_json::{Map, Value, json};

use super::NormalizeOptions;
use crate::error::{Error, Result};
use crate::models::openai;
use crate::utils::{
    anthropic_to_openai_id, clean_schema, openai_to_anthropic_id, openai_to_call_id,
    openai_to_tool_id,
};

fn object<'a>(v: &'a Value, what: &str) -> Result<&'a Map<String, Value>> {
    v.as_object()
        .ok_or_else(|| Error::Transform(format!("{what} must be a JSON object")))
}

fn required_str<'a>(obj: &'a Map<String, Value>, key: &str) -> Result<&'a str> {
    obj.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Transform(format!("missing or invalid field `{key}`")))
}

fn unsupported(message: impl Into<String>) -> Error {
    Error::Transform(format!("unsupported_feature: {}", message.into()))
}

fn check_top_level_fields(obj: &Map<String, Value>, allowed: &[&str]) -> Result<()> {
    for key in obj.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(unsupported(format!(
                "field `{key}` cannot be translated to Chat Completions; \
                 use a model entry with the matching native protocol or remove the field"
            )));
        }
    }
    Ok(())
}

fn tool_choice_messages(choice: &Value) -> Option<Value> {
    match choice.get("type").and_then(Value::as_str) {
        Some("auto") => Some(json!("auto")),
        Some("any") => Some(json!("required")),
        Some("none") => Some(json!("none")),
        Some("tool") => choice
            .get("name")
            .and_then(Value::as_str)
            .map(|name| json!({ "type": "function", "function": { "name": name } })),
        _ => None,
    }
}

fn tool_choice_responses(choice: &Value) -> Option<Value> {
    match choice {
        Value::String(_) => Some(choice.clone()),
        Value::Object(obj) => {
            if let Some(name) = obj.get("name").and_then(Value::as_str) {
                Some(json!({ "type": "function", "function": { "name": name } }))
            } else if obj.contains_key("function") {
                Some(choice.clone())
            } else {
                None
            }
        }
        _ => None,
    }
}

#[derive(Clone)]
enum Part {
    Text(String),
    Raw(Value),
}

impl Part {
    fn into_value(self) -> Value {
        match self {
            Part::Text(text) => json!({ "type": "text", "text": text }),
            Part::Raw(v) => v,
        }
    }
}

fn finalize_content(parts: Vec<Part>) -> Option<Value> {
    if parts.is_empty() {
        return None;
    }
    if parts.len() == 1
        && let Part::Text(text) = &parts[0]
    {
        return Some(Value::String(text.clone()));
    }
    Some(Value::Array(parts.into_iter().map(Part::into_value).collect()))
}

fn message_text(role: &str, content: Option<Value>) -> Value {
    let mut m = Map::new();
    m.insert("role".into(), json!(role));
    if let Some(content) = content {
        m.insert("content".into(), content);
    }
    Value::Object(m)
}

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

pub(super) fn messages_to_chat(value: &Value, options: &NormalizeOptions) -> Result<openai::OpenAIRequest> {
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

// ---------------------------------------------------------------------------
// Responses -> Chat Completions
// ---------------------------------------------------------------------------

const RESPONSES_TOP_LEVEL: &[&str] = &[
    "model",
    "background",
    "conversation",
    "include",
    "input",
    "instructions",
    "max_output_tokens",
    "reasoning",
    "temperature",
    "text",
    "top_p",
    "truncation",
    "tools",
    "stream",
    "tool_choice",
    "parallel_tool_calls",
    "metadata",
    "user",
    "service_tier",
    "store",
    "max_tool_calls",
    "prompt_cache_key",
    "safety_identifier",
    "previous_response_id",
];

fn responses_text_content(items: &[Value], plain_text_only: bool) -> Value {
    let mut has_image = false;
    if !plain_text_only {
        has_image = items.iter().any(|item| {
            item.get("type").and_then(Value::as_str) == Some("input_image")
                && item.get("image_url").and_then(Value::as_str).is_some()
        });
    }
    if !has_image {
        let text = items
            .iter()
            .map(|item| match item.get("type").and_then(Value::as_str) {
                Some("input_text") | Some("output_text") => item
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                Some("input_image") => "[IMAGE]".to_string(),
                Some("input_file") => "[FILE]".to_string(),
                _ => String::new(),
            })
            .collect::<Vec<_>>()
            .join(" ");
        return Value::String(text);
    }
    let parts = items
        .iter()
        .filter_map(|item| match item.get("type").and_then(Value::as_str) {
            Some("input_text") | Some("output_text") => Some(json!({
                "type": "text",
                "text": item.get("text").and_then(Value::as_str).unwrap_or_default(),
            })),
            Some("input_image") => item
                .get("image_url")
                .and_then(Value::as_str)
                .map(|url| json!({"type":"image_url","image_url":{"url":url}}))
                .or_else(|| Some(json!({"type":"text","text":"[IMAGE]"}))),
            Some("input_file") => Some(json!({"type":"text","text":"[FILE]"})),
            _ => None,
        })
        .collect::<Vec<_>>();
    Value::Array(parts)
}

fn responses_content_to_text(content: &Value) -> String {
    match content {
        Value::String(text) => text.clone(),
        Value::Array(items) => responses_text_content(items, true)
            .as_str()
            .unwrap_or_default()
            .to_string(),
        _ => String::new(),
    }
}

fn responses_content_to_openai(content: Value) -> Value {
    match content {
        Value::String(text) => Value::String(text),
        Value::Array(items) => responses_text_content(&items, false),
        Value::Null => Value::String(String::new()),
        other => other,
    }
}

fn append_assistant_text(message: &mut Map<String, Value>, text: &str) {
    if text.is_empty() {
        return;
    }
    match message.get_mut("content") {
        None | Some(Value::Null) => {
            message.insert("content".into(), json!(text));
        }
        Some(Value::String(existing)) => {
            if !existing.is_empty() {
                existing.push('\n');
            }
            existing.push_str(text);
        }
        Some(Value::Array(parts)) => parts.push(json!({"type":"text","text":text})),
        Some(_) => {}
    }
}

fn responses_tool_choice(choice: &Value) -> Option<Value> {
    tool_choice_responses(choice)
}

fn responses_text_format(format: &Value) -> Option<Value> {
    let format = format.as_object()?;
    if format.get("type").and_then(Value::as_str) != Some("json_schema") {
        return None;
    }
    Some(json!({
        "type": "json_schema",
        "json_schema": {
            "name": format.get("name").and_then(Value::as_str).unwrap_or("response"),
            "schema": format.get("schema").cloned().unwrap_or_else(|| json!({})),
            "strict": format.get("strict").and_then(Value::as_bool).unwrap_or(false),
        }
    }))
}

pub(super) fn responses_to_chat(value: &Value) -> Result<openai::OpenAIRequest> {
    let obj = object(value, "Responses request")?;
    check_top_level_fields(obj, RESPONSES_TOP_LEVEL)?;
    if obj.get("background").and_then(Value::as_bool) == Some(true) {
        return Err(unsupported(
            "background responses are not supported behind klava; \
             retry with background=false and stream=true or false",
        ));
    }
    if obj.get("conversation").is_some_and(|v| !v.is_null()) {
        return Err(unsupported(
            "conversation is not supported behind klava; send the full input history instead",
        ));
    }
    if obj
        .get("previous_response_id")
        .is_some_and(|v| !v.is_null())
    {
        return Err(unsupported(
            "previous_response_id is not supported behind klava; send the full input history instead",
        ));
    }
    let model = required_str(obj, "model")?.to_string();
    let mut messages: Vec<Value> = Vec::new();
    if let Some(instructions) = obj.get("instructions").and_then(Value::as_str)
        && !instructions.is_empty()
    {
        messages.push(message_text("system", Some(json!(instructions))));
    }
    match obj.get("input") {
        Some(Value::String(text)) => {
            messages.push(message_text("user", Some(json!(text))));
        }
        Some(Value::Array(items)) => {
            for item in items {
                let item = object(item, "input item")?;
                match item.get("type").and_then(Value::as_str) {
                    Some("message") => {
                        let role = match required_str(item, "role")? {
                            "developer" => "system",
                            other => other,
                        };
                        let content = item.get("content").cloned().unwrap_or(Value::Null);
                        let content_text = responses_content_to_text(&content);
                        if role == "assistant"
                            && let Some(last) = messages.last_mut().and_then(Value::as_object_mut)
                            && last.get("role").and_then(Value::as_str) == Some("assistant")
                            && last.get("tool_call_id").is_none()
                        {
                            append_assistant_text(last, &content_text);
                            continue;
                        }
                        messages.push(message_text(
                            role,
                            Some(responses_content_to_openai(content)),
                        ));
                    }
                    Some("function_call") => {
                        let call_id = required_str(item, "call_id")?;
                        let name = required_str(item, "name")?;
                        let arguments = item
                            .get("arguments")
                            .and_then(Value::as_str)
                            .unwrap_or_default();
                        let tool_call = json!({
                            "id": call_id,
                            "type": "function",
                            "function": { "name": name, "arguments": arguments },
                        });
                        if let Some(last) = messages.last_mut().and_then(Value::as_object_mut)
                            && last.get("role").and_then(Value::as_str) == Some("assistant")
                            && last.get("tool_call_id").is_none()
                        {
                            if let Some(calls) = last
                                .entry("tool_calls")
                                .or_insert_with(|| json!([]))
                                .as_array_mut()
                            {
                                calls.push(tool_call);
                            }
                        } else {
                            let mut m = Map::new();
                            m.insert("role".into(), json!("assistant"));
                            m.insert("tool_calls".into(), json!([tool_call]));
                            messages.push(Value::Object(m));
                        }
                    }
                    Some("function_call_output") => {
                        let call_id = required_str(item, "call_id")?;
                        let content = match item.get("output") {
                            Some(Value::String(text)) => text.clone(),
                            Some(Value::Array(items)) => {
                                responses_text_content(items, true)
                                    .as_str()
                                    .unwrap_or_default()
                                    .to_string()
                            }
                            _ => String::new(),
                        };
                        let mut m = Map::new();
                        m.insert("role".into(), json!("tool"));
                        m.insert("content".into(), json!(content));
                        m.insert("tool_call_id".into(), json!(call_id));
                        messages.push(Value::Object(m));
                    }
                    Some("reasoning") => {
                        // Opaque provider reasoning cannot be replayed via Chat.
                    }
                    Some(other) => {
                        return Err(unsupported(format!(
                            "Responses input item type `{other}` cannot be proxied over Chat Completions"
                        )));
                    }
                    None => {
                        return Err(Error::Transform(
                            "Responses input item is missing `type`".to_string(),
                        ));
                    }
                }
            }
        }
        _ => return Err(Error::Transform("missing or invalid field `input`".to_string())),
    }

    let mut tools: Vec<Value> = Vec::new();
    if let Some(tool_items) = obj.get("tools") {
        let tool_items = tool_items
            .as_array()
            .ok_or_else(|| Error::Transform("`tools` must be an array".to_string()))?;
        for tool in tool_items {
            let tool = object(tool, "tool")?;
            let tool_type = tool
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or_default();
            if tool_type != "function" {
                return Err(unsupported(format!(
                    "Responses tool type '{tool_type}' cannot be proxied over Chat Completions"
                )));
            }
            let name = tool
                .get("name")
                .and_then(Value::as_str)
                .filter(|n| !n.is_empty())
                .ok_or_else(|| unsupported("Responses function tool is missing a name"))?;
            let mut function = Map::new();
            function.insert("name".into(), json!(name));
            if let Some(description) = tool.get("description").filter(|v| !v.is_null()) {
                function.insert("description".into(), description.clone());
            }
            function.insert(
                "parameters".into(),
                clean_schema(tool.get("parameters").cloned().unwrap_or_else(|| json!({"type":"object","properties":{}}))),
            );
            tools.push(json!({"type":"function","function":Value::Object(function)}));
        }
    }

    let reasoning_effort = obj
        .get("reasoning")
        .and_then(|r| r.get("effort"))
        .and_then(Value::as_str)
        .and_then(openai::ReasoningEffort::parse);

    let mut root = Map::new();
    root.insert("model".into(), json!(model));
    root.insert("messages".into(), Value::Array(messages));
    if let Some(limit) = obj.get("max_output_tokens").and_then(Value::as_i64)
        && limit > 0
    {
        root.insert("max_tokens".into(), json!(limit as u32));
    }
    if let Some(temp) = obj.get("temperature").and_then(Value::as_f64)
        && (0.0..=2.0).contains(&temp)
    {
        root.insert("temperature".into(), json!(temp as f32));
    }
    if let Some(top_p) = obj.get("top_p").and_then(Value::as_f64)
        && (0.0..=1.0).contains(&top_p)
    {
        root.insert("top_p".into(), json!(top_p as f32));
    }
    if let Some(stream) = obj.get("stream").and_then(Value::as_bool) {
        root.insert("stream".into(), json!(stream));
    }
    if !tools.is_empty() {
        root.insert("tools".into(), Value::Array(tools));
    }
    if let Some(effort) = reasoning_effort {
        root.insert("reasoning_effort".into(), json!(effort));
    }
    if let Some(tool_choice) = obj.get("tool_choice").and_then(responses_tool_choice) {
        root.insert("tool_choice".into(), tool_choice);
    }
    for key in [
        "metadata",
        "user",
        "service_tier",
        "store",
        "max_tool_calls",
        "prompt_cache_key",
        "safety_identifier",
    ] {
        if let Some(v) = obj.get(key) {
            root.insert(key.into(), v.clone());
        }
    }
    if let Some(v) = obj.get("parallel_tool_calls") {
        root.insert("parallel_tool_calls".into(), v.clone());
    }
    if let Some(format) = obj.get("text").and_then(|t| t.get("format"))
        && let Some(response_format) = responses_text_format(format)
    {
        root.insert("response_format".into(), response_format);
    }
    serde_json::from_value(Value::Object(root)).map_err(Into::into)
}


// ---------------------------------------------------------------------------
// Value-based response renderers: Chat completion JSON -> client API shape.
// ---------------------------------------------------------------------------

fn map_finish_reason_to_stop_reason(reason: &str) -> &'static str {
    match reason {
        "tool_calls" => "tool_use",
        "stop" => "end_turn",
        "length" => "max_tokens",
        "content_filter" => "refusal",
        _ => "end_turn",
    }
}

fn token_field(v: Option<&Value>) -> u64 {
    v.and_then(Value::as_u64).unwrap_or(0)
}

fn copy_detail_extras(
    out: &mut Map<String, Value>,
    details: &Map<String, Value>,
    known: &[&str],
) {
    for (key, value) in details {
        if !known.contains(&key.as_str()) {
            out.insert(key.clone(), value.clone());
        }
    }
}

/// Chat client passthrough: the upstream response is already in client shape.
pub(super) fn render_chat_value(value: &Value, _request: Option<&Value>) -> Result<Value> {
    Ok(value.clone())
}

/// Render a Chat Completions JSON response into the Anthropic Messages shape.
pub(super) fn render_messages_value(value: &Value) -> Result<Value> {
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

/// Render a Chat Completions JSON response into the OpenAI Responses shape,
/// echoing request parameters from the original lossless request Value.
pub(super) fn render_responses_value(
    value: &Value,
    request: Option<&Value>,
) -> Result<Value> {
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
    let role = message
        .get("role")
        .and_then(Value::as_str)
        .unwrap_or("assistant");

    let mut output_items = Vec::new();
    if let Some(reasoning) = message.get("reasoning_content").and_then(Value::as_str)
        && !reasoning.is_empty()
    {
        output_items.push(json!({
            "id": format!("rs_{}", uuid::Uuid::new_v4().as_simple()),
            "type": "reasoning",
            "status": "completed",
            "summary": [{ "type": "summary_text", "text": reasoning }],
            "encrypted_content": reasoning,
        }));
    }

    let content_text = match message.get("content") {
        Some(Value::String(text)) => Some(text.clone()),
        Some(Value::Array(parts)) => {
            let mut joined = String::new();
            for part in parts {
                if let Some(text) = part.get("text").and_then(Value::as_str) {
                    if !joined.is_empty() {
                        joined.push('\n');
                    }
                    joined.push_str(text);
                }
            }
            Some(joined)
        }
        _ => None,
    };
    if let Some(text) = content_text {
        output_items.push(json!({
            "id": format!("msg_{}", uuid::Uuid::new_v4()),
            "type": "message",
            "status": "completed",
            "role": role,
            "content": [{
                "type": "output_text",
                "text": text,
                "annotations": [],
                "logprobs": [],
            }],
        }));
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
            let raw_args = function
                .get("arguments")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let args: Value =
                serde_json::from_str(raw_args).unwrap_or_else(|_| json!({}));
            let arguments = serde_json::to_string(&args)?;
            let call_id = openai_to_call_id(id);
            output_items.push(json!({
                "id": call_id,
                "type": "function_call",
                "status": "completed",
                "role": role,
                "call_id": call_id,
                "name": name,
                "arguments": arguments,
            }));
        }
    }

    let id = obj
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Transform("Chat completion is missing `id`".to_string()))?;
    let id = if id.starts_with("resp_") {
        id.to_string()
    } else {
        format!("resp_{id}")
    };
    let model = obj
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default();

    let req = request.and_then(Value::as_object);
    let tools = req
        .and_then(|r| r.get("tools"))
        .filter(|v| v.is_array())
        .cloned()
        .unwrap_or_else(|| json!([]));
    let tool_choice = req
        .and_then(|r| r.get("tool_choice"))
        .cloned()
        .unwrap_or_else(|| json!("auto"));
    let truncation = req
        .and_then(|r| r.get("truncation"))
        .and_then(Value::as_str)
        .unwrap_or("disabled");
    let parallel_tool_calls = req
        .and_then(|r| r.get("parallel_tool_calls"))
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let temperature = req
        .and_then(|r| r.get("temperature"))
        .and_then(Value::as_f64)
        .unwrap_or(1.0);
    let top_p = req
        .and_then(|r| r.get("top_p"))
        .and_then(Value::as_f64)
        .unwrap_or(1.0);
    let max_output_tokens = req
        .and_then(|r| r.get("max_output_tokens"))
        .and_then(Value::as_i64)
        .map(|v| v as i32);
    let instructions = req
        .and_then(|r| r.get("instructions"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let previous_response_id = req
        .and_then(|r| r.get("previous_response_id"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let store = req
        .and_then(|r| r.get("store"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let metadata = req
        .and_then(|r| r.get("metadata"))
        .cloned()
        .unwrap_or_else(|| json!({}));
    let service_tier = req
        .and_then(|r| r.get("service_tier"))
        .and_then(Value::as_str)
        .unwrap_or("default");

    let now = chrono::Utc::now().timestamp();
    let usage = obj.get("usage").and_then(Value::as_object);
    let input_tokens = token_field(usage.and_then(|u| u.get("prompt_tokens"))) as i32;
    let output_tokens = token_field(usage.and_then(|u| u.get("completion_tokens"))) as i32;
    let total_tokens = token_field(usage.and_then(|u| u.get("total_tokens"))) as i32;
    let prompt_details = usage
        .and_then(|u| u.get("prompt_tokens_details"))
        .and_then(Value::as_object);
    let completion_details = usage
        .and_then(|u| u.get("completion_tokens_details"))
        .and_then(Value::as_object);
    let mut input_details = Map::new();
    input_details.insert(
        "cached_tokens".into(),
        json!(token_field(prompt_details.and_then(|d| d.get("cached_tokens"))) as i32),
    );
    if let Some(details) = prompt_details {
        copy_detail_extras(&mut input_details, details, &["cached_tokens"]);
    }
    let mut output_details = Map::new();
    output_details.insert(
        "reasoning_tokens".into(),
        json!(token_field(completion_details.and_then(|d| d.get("reasoning_tokens"))) as i32),
    );
    if let Some(details) = completion_details {
        copy_detail_extras(&mut output_details, details, &["reasoning_tokens"]);
    }
    let mut usage_out = Map::new();
    usage_out.insert("input_tokens".into(), json!(input_tokens));
    usage_out.insert("output_tokens".into(), json!(output_tokens));
    usage_out.insert("total_tokens".into(), json!(total_tokens));
    usage_out.insert("input_tokens_details".into(), Value::Object(input_details));
    usage_out.insert("output_tokens_details".into(), Value::Object(output_details));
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

    Ok(json!({
        "id": id,
        "object": "response",
        "created_at": now,
        "completed_at": now,
        "status": "completed",
        "incomplete_details": Value::Null,
        "model": model,
        "previous_response_id": previous_response_id,
        "instructions": instructions,
        "output": output_items,
        "error": Value::Null,
        "tools": tools,
        "tool_choice": tool_choice,
        "truncation": truncation,
        "parallel_tool_calls": parallel_tool_calls,
        "text": { "format": { "type": "text" } },
        "top_p": top_p,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "top_logprobs": 0,
        "temperature": temperature,
        "reasoning": Value::Null,
        "usage": Value::Object(usage_out),
        "max_output_tokens": max_output_tokens,
        "max_tool_calls": Value::Null,
        "store": store,
        "background": false,
        "service_tier": service_tier,
        "metadata": metadata,
        "safety_identifier": Value::Null,
        "prompt_cache_key": Value::Null,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anthropic::transform::anthropic_to_openai_with_options;
    use crate::models::anthropic as anthropic_models;
    use crate::models::responses as responses_models;
    use crate::responses::responses_to_openai;

    fn compare_messages(input: Value, cache_control: bool) {
        let old_req: anthropic_models::AnthropicRequest =
            serde_json::from_value(input.clone()).unwrap();
        let old = anthropic_to_openai_with_options(old_req, None, None, cache_control).unwrap();
        let new = messages_to_chat(
            &input,
            &NormalizeOptions {
                cache_control,
            },
        )
        .unwrap();
        assert_eq!(
            serde_json::to_value(old).unwrap(),
            serde_json::to_value(new).unwrap()
        );
    }

    fn compare_responses(input: Value) {
        let old_req: responses_models::ResponsesRequest =
            serde_json::from_value(input.clone()).unwrap();
        let old = responses_to_openai(old_req).unwrap();
        let new = responses_to_chat(&input).unwrap();
        assert_eq!(
            serde_json::to_value(old).unwrap(),
            serde_json::to_value(new).unwrap()
        );
    }

    #[test]
    fn messages_conversion_matches_typed_reference() {
        compare_messages(
            json!({
                "model": "m",
                "max_tokens": 100,
                "system": [
                    {"type": "text", "text": "be terse", "cache_control": {"type": "ephemeral"}}
                ],
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": [
                        {"type": "text", "text": "calling"},
                        {"type": "tool_use", "id": "toolu_1", "name": "bash", "input": {"cmd": "ls"}}
                    ]},
                    {"role": "user", "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "out", "is_error": true},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
                        {"type": "document", "title": "notes", "context": "ctx", "source": {"type": "text", "data": "hello"}}
                    ]}
                ],
                "top_k": 40,
                "stop_sequences": ["x"],
                "stream": true,
                "tools": [
                    {"name": "bash", "description": "run", "input_schema": {"type": "object"}},
                    {"type": "web_search_20250305", "name": "web_search"}
                ],
                "tool_choice": {"type": "tool", "name": "bash", "disable_parallel_tool_use": true},
                "metadata": {"user_id": "u1"},
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "high"},
                "service_tier": "flex"
            }),
            true,
        );
        compare_messages(json!({"model": "m", "max_tokens": 10, "messages": []}), false);
    }

    #[test]
    fn messages_unknown_field_and_server_tool_fail_explicitly() {
        let err = messages_to_chat(
            &json!({"model":"m","max_tokens":1,"messages":[],"future_knob":true}),
            &NormalizeOptions::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("unsupported_feature") && err.contains("future_knob"), "{err}");

        let err = messages_to_chat(
            &json!({"model":"m","max_tokens":1,"messages":[],"tools":[{"type":"computer_20241022","name":"computer"}]}),
            &NormalizeOptions::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("unsupported_feature") && err.contains("computer_20241022"), "{err}");
    }

    #[test]
    fn responses_conversion_matches_typed_reference() {
        compare_responses(json!({
            "model": "gpt-4",
            "input": [
                {"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": "look"},
                    {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
                ]},
                {"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque", "summary": []},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "I will run both."}]},
                {"type": "function_call", "id": "fc_1", "call_id": "call_one", "name": "bash", "arguments": "{\"command\":\"echo one\"}"},
                {"type": "function_call", "id": "fc_2", "call_id": "call_two", "name": "bash", "arguments": "{\"command\":\"echo two\"}"},
                {"type": "function_call_output", "call_id": "call_one", "output": "one"},
                {"type": "function_call_output", "call_id": "call_two", "output": [{"type": "input_text", "text": "two"}]},
                {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "harness note"}]}
            ],
            "instructions": "Be nice",
            "max_output_tokens": 256,
            "temperature": 0.3,
            "top_p": 0.9,
            "reasoning": {"effort": "high"},
            "stream": false,
            "tools": [{
                "type": "function", "name": "get_weather", "description": "Gets weather",
                "parameters": {"type": "object", "properties": {}}
            }],
            "tool_choice": {"type": "function", "name": "get_weather"},
            "parallel_tool_calls": false,
            "text": {"format": {"type": "json_schema", "name": "answer", "schema": {"type": "object"}, "strict": true}},
            "metadata": {"session": "abc"},
            "user": "u-1",
            "service_tier": "flexible",
            "store": true,
            "max_tool_calls": 3,
            "prompt_cache_key": "cache-1",
            "safety_identifier": "safe-1"
        }));
        compare_responses(json!({"model": "gpt-4", "input": "hi"}));
    }

    #[test]
    fn responses_stateful_and_unknown_fields_fail_explicitly() {
        for (field, value) in [
            ("background", json!(true)),
            ("conversation", json!("conv_1")),
            ("previous_response_id", json!("resp_prev")),
        ] {
            let mut input = json!({"model": "gpt-4", "input": "hi"});
            input[field] = value;
            let err = responses_to_chat(&input).unwrap_err().to_string();
            assert!(err.contains("unsupported_feature"), "{field}: {err}");
        }
        let err = responses_to_chat(&json!({
            "model": "gpt-4", "input": "hi", "future_knob": true
        }))
        .unwrap_err()
        .to_string();
        assert!(err.contains("unsupported_feature") && err.contains("future_knob"), "{err}");
    }

    fn legacy_anthropic_response(response: &Value) -> Value {
        let typed: openai::OpenAIResponse = serde_json::from_value(response.clone()).unwrap();
        serde_json::to_value(crate::anthropic::transform::openai_to_anthropic(typed).unwrap())
            .unwrap()
    }

    fn legacy_responses_response(response: &Value, request: Option<&Value>) -> Value {
        let typed: openai::OpenAIResponse = serde_json::from_value(response.clone()).unwrap();
        let req: Option<crate::models::responses::ResponsesRequest> = request
            .map(|value| serde_json::from_value(value.clone()).unwrap());
        serde_json::to_value(crate::responses::openai_to_responses(typed, req.as_ref()).unwrap())
            .unwrap()
    }

    fn normalize_responses_volatile(mut value: Value) -> Value {
        value["created_at"] = json!(0);
        value["completed_at"] = json!(0);
        if let Some(output) = value["output"].as_array_mut() {
            for item in output {
                if item.get("type").and_then(Value::as_str) == Some("reasoning") {
                    item["id"] = json!("rs_test");
                } else if item.get("type").and_then(Value::as_str) == Some("message") {
                    item["id"] = json!("msg_test");
                }
            }
        }
        value
    }

    fn parity_response_fixture() -> Value {
        json!({
            "id": "chatcmpl-abc123",
            "object": "chat.completion",
            "created": 42,
            "model": "zai-org/GLM-4.7",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "The answer",
                    "reasoning_content": "Let me think...",
                    "tool_calls": [{
                        "id": "chatcmpl-tool-b8ce01f013736044",
                        "type": "function",
                        "function": {"name": "bash", "arguments": "{\"command\":\"ls\"}"}
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "total_tokens": 120,
                "prompt_tokens_details": {"cached_tokens": 40},
                "completion_tokens_details": {"reasoning_tokens": 5},
                "cost": "0.001",
                "future_counter": 3
            }
        })
    }

    #[test]
    fn messages_response_renderer_matches_typed_reference() {
        let response = parity_response_fixture();
        let old = legacy_anthropic_response(&response);
        let new = render_messages_value(&response).unwrap();
        assert_eq!(old, new);
        assert_eq!(new["id"], "msg_abc123");
        assert_eq!(new["content"][0]["type"], "thinking");
        assert_eq!(new["content"][1]["type"], "text");
        assert_eq!(new["content"][2]["type"], "tool_use");
        assert_eq!(new["content"][2]["id"], "toolu_b8ce01f013736044");
        assert_eq!(new["stop_reason"], "tool_use");
        assert_eq!(new["usage"]["cost"], "0.001");
        assert_eq!(new["usage"]["future_counter"], 3);

        let refusal = json!({
            "id": "chatcmpl-ref",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": null},
                "finish_reason": "content_filter"
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 0, "total_tokens": 1}
        });
        assert_eq!(
            legacy_anthropic_response(&refusal),
            render_messages_value(&refusal).unwrap()
        );
        let rendered = render_messages_value(&refusal).unwrap();
        assert_eq!(rendered["stop_reason"], "refusal");
        assert_eq!(rendered["stop_details"]["type"], "refusal");
    }

    fn parity_responses_request() -> Value {
        json!({
            "model": "gpt-4",
            "input": "Hi",
            "instructions": "Be nice",
            "max_output_tokens": 256,
            "temperature": 0.3,
            "top_p": 0.9,
            "truncation": "auto",
            "tools": [{
                "type": "function",
                "name": "get_weather",
                "description": "Gets weather",
                "strict": false,
                "parameters": {"type": "object", "properties": {}}
            }],
            "tool_choice": {"type": "function", "name": "get_weather"},
            "parallel_tool_calls": false,
            "store": true,
            "metadata": {"session": "abc"},
            "previous_response_id": "resp_prev",
            "service_tier": "flexible"
        })
    }

    #[test]
    fn responses_response_renderer_matches_typed_reference() {
        let mut response = parity_response_fixture();
        response["id"] = json!("resp_orig");
        let request = parity_responses_request();
        let old = normalize_responses_volatile(legacy_responses_response(
            &response,
            Some(&request),
        ));
        let new = normalize_responses_volatile(
            render_responses_value(&response, Some(&request)).unwrap(),
        );
        assert_eq!(old, new);
        assert_eq!(new["id"], "resp_orig");
        assert_eq!(new["output"][0]["type"], "reasoning");
        assert_eq!(new["output"][1]["type"], "message");
        assert_eq!(new["output"][2]["type"], "function_call");
        assert_eq!(new["output"][2]["call_id"], "call_b8ce01f013736044");

        // Request-less conversion still carries the defaults.
        let old_defaults =
            normalize_responses_volatile(legacy_responses_response(&response, None));
        let new_defaults =
            normalize_responses_volatile(render_responses_value(&response, None).unwrap());
        assert_eq!(old_defaults, new_defaults);
    }

    #[test]
    fn value_response_renderers_preserve_unknown_usage_and_echo_fields() {
        let mut response = parity_response_fixture();
        response["usage"]["prompt_tokens_details"]["future_input_detail"] = json!(5);
        response["usage"]["completion_tokens_details"]["future_output_detail"] = json!(6);
        let messages = render_messages_value(&response).unwrap();
        assert_eq!(
            messages["usage"]["input_tokens_details"]["future_input_detail"],
            json!(5)
        );
        assert_eq!(
            messages["usage"]["output_tokens_details"]["future_output_detail"],
            json!(6)
        );

        let response_value = render_responses_value(&response, None).unwrap();
        assert_eq!(
            response_value["usage"]["input_tokens_details"]["future_input_detail"],
            json!(5)
        );
        assert_eq!(
            response_value["usage"]["output_tokens_details"]["future_output_detail"],
            json!(6)
        );

        let request = json!({
            "model": "gpt-4",
            "input": "hi",
            "tools": [{
                "type": "function",
                "name": "get_weather",
                "parameters": {"type": "object"},
                "future_tool_field": true
            }],
            "future_echo": "kept"
        });
        let rendered = render_responses_value(&response, Some(&request)).unwrap();
        assert_eq!(rendered["tools"][0]["future_tool_field"], json!(true));
    }
}
