use bytes::Bytes;
use serde_json::Value;

use crate::error::{Error, Result};

/// Lossless request envelope: parsed JSON `Value` for schema adapters plus the
/// original bytes retained for byte-preserving paths.
#[derive(Debug, Clone)]
pub struct Envelope {
    raw: Bytes,
    value: Value,
}

impl Envelope {
    /// Parse a JSON request body. Requires a JSON object (all three APIs use
    /// object request bodies); unknown fields stay untouched in `value`.
    pub fn parse(raw: Bytes) -> Result<Self> {
        let value: Value = serde_json::from_slice(&raw)?;
        if !value.is_object() {
            return Err(Error::Transform(
                "request body must be a JSON object".to_string(),
            ));
        }
        Ok(Self { raw, value })
    }

    /// Wrap an already-parsed JSON object, keeping a serialized original copy.
    pub fn from_value(value: Value) -> Result<Self> {
        if !value.is_object() {
            return Err(Error::Transform(
                "request body must be a JSON object".to_string(),
            ));
        }
        let raw = Bytes::from(serde_json::to_vec(&value)?);
        Ok(Self { raw, value })
    }

    pub fn value(&self) -> &Value {
        &self.value
    }

    pub fn into_value(self) -> Value {
        self.value
    }

    /// Original bytes as received from the client. Only valid for the parsed
    /// `value`; after mutating `value`, serialize it instead.
    pub fn raw(&self) -> &Bytes {
        &self.raw
    }

    pub fn model(&self) -> Option<&str> {
        self.value.get("model").and_then(Value::as_str)
    }

    pub fn stream(&self) -> bool {
        self.value
            .get("stream")
            .and_then(Value::as_bool)
            .unwrap_or(false)
    }

    /// Replace the model id while preserving every unknown field.
    pub fn set_model(&mut self, model: &str) {
        if let Some(obj) = self.value.as_object_mut() {
            obj.insert("model".to_string(), Value::String(model.to_string()));
        }
    }

    /// Serialize the current envelope value after mutation.
    pub fn into_bytes(self) -> Result<Bytes> {
        Ok(Bytes::from(serde_json::to_vec(&self.value)?))
    }
}

