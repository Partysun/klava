use serde_json::{Map, Value, json};

use super::{
    check_top_level_fields, copy_detail_extras, message_text, object, required_str, token_field,
    tool_choice_responses, unsupported,
};
use crate::error::{Error, Result};
use crate::models::openai;
use crate::utils::{clean_schema, openai_to_call_id};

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

pub(crate) fn responses_to_chat(value: &Value) -> Result<openai::OpenAIRequest> {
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



/// Render a Chat Completions JSON response into the OpenAI Responses shape,
/// echoing request parameters from the original lossless request Value.
pub(crate) fn render_responses_value(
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

