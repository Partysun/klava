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
use crate::utils::clean_schema;
use crate::utils::anthropic_to_openai_id;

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
}
