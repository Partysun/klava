use serde_json::Value;

use crate::error::Result;

/// Chat client passthrough: the upstream response is already in client shape.
pub(crate) fn render_chat_value(value: &Value, _request: Option<&Value>) -> Result<Value> {
    Ok(value.clone())
}

