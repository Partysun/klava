//! Shared provider contract: provider identity, path mapping and pure request/
//! response dialect transforms. Hosts keep their own catalog, pricing and
//! billing state; wire rules that must stay identical live here.

use serde_json::Value;

/// Provider identity in the gateway/cli wire contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProviderKind {
    OpenRouter,
    CommandCode,
    BlockRun,
}

impl ProviderKind {
    /// Parse the provider spellings accepted in configuration and catalog rows.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "openrouter" | "open-router" => Some(Self::OpenRouter),
            "commandcode" | "command-code" => Some(Self::CommandCode),
            "blockrun" => Some(Self::BlockRun),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::OpenRouter => "openrouter",
            Self::CommandCode => "commandcode",
            Self::BlockRun => "blockrun",
        }
    }

    /// Only CommandCode requires the session-affinity header.
    pub fn requires_session_header(self) -> bool {
        self == Self::CommandCode
    }

    /// Provider catalog path used for the price refresh.
    pub fn models_price_path(self) -> &'static str {
        match self {
            Self::CommandCode => "/models?view=client",
            _ => "/models",
        }
    }

    /// Whether the price catalog is fetched with the provider bearer key.
    pub fn price_catalog_auth(self) -> bool {
        self != Self::BlockRun
    }

    /// Whether the provider exposes OpenRouter alias-endpoint/video-SKU
    /// catalog backfills.
    pub fn supports_openrouter_catalog(self) -> bool {
        self == Self::OpenRouter
    }

    /// Map the canonical `/alpha/decisions` path to this provider's spelling,
    /// preserving any query string.
    pub fn remap_decisions_path(self, path: String) -> String {
        let target = match self {
            Self::OpenRouter => return path,
            Self::CommandCode => "/systemone",
            Self::BlockRun => "/decisions",
        };
        remap_decisions_path(&path, target)
    }
}

/// Resolve a provider string to its wire contract, defaulting unknown values to
/// OpenRouter (the gateway's historical fallback rail).
pub fn provider_kind(raw: &str) -> ProviderKind {
    ProviderKind::parse(raw).unwrap_or(ProviderKind::OpenRouter)
}

/// Map `/alpha/decisions` onto `target`, preserving a query string.
pub fn remap_decisions_path(path: &str, target: &str) -> String {
    let (p, q) = match path.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (path, None),
    };
    if p != "/alpha/decisions" {
        return path.to_string();
    }
    match q {
        Some(q) => format!("{target}?{q}"),
        None => target.to_string(),
    }
}

/// Apply provider request dialect rules. Model-id substitution and OpenRouter
/// routing caps depend on host catalog state and stay in the host adapter.
pub fn normalize_request_body(provider: ProviderKind, body: &mut Value, is_decisions: bool) {
    match provider {
        ProviderKind::OpenRouter => {}
        ProviderKind::CommandCode => commandcode_normalize_body(body),
        ProviderKind::BlockRun => {
            blockrun_normalize_body(body);
            if is_decisions {
                blockrun_translate_decisions(body);
            }
        }
    }
}

/// Undo provider response dialect translation before returning to the client.
pub fn postprocess_response_body(provider: ProviderKind, body: &mut Value, is_decisions: bool) {
    if provider == ProviderKind::BlockRun && is_decisions {
        blockrun_untranslate_decisions(body);
    }
}

/// Normalise a chat body for BlockRun's x402 gateway.
///
/// Two behaviours differ from OpenRouter and both cost money or break calls:
///
/// * `provider` — OpenRouter routing hints (`sort`/`max_price`/`service_tier`)
///   are meaningless to BlockRun and are rejected as unknown fields.
/// * `stream_options.include_usage` — BlockRun rejects the field. Klava adds it
///   unconditionally on the streaming path to bill by `usage`, but BlockRun
///   emits a final `usage` chunk on every stream regardless, so stripping it
///   costs no billing data (verified against the live gateway).
pub fn blockrun_normalize_body(v: &mut serde_json::Value) {
    let Some(obj) = v.as_object_mut() else {
        return;
    };
    obj.remove("provider");
    obj.remove("service_tier");
    obj.remove("transforms");
    if let Some(so) = obj
        .get_mut("stream_options")
        .and_then(|s| s.as_object_mut())
    {
        so.remove("include_usage");
        if so.is_empty() {
            obj.remove("stream_options");
        }
    }
}

/// Remove OpenRouter-only routing fields before a CommandCode request.
///
/// CommandCode follows the OpenAI Chat Completions schema. OpenRouter's
/// `provider` budget hints, `service_tier`, `transforms`, `route` and fallback
/// `models` are not part of it; passing them through risks a validation error
/// and, for `provider`, is pointless because the upstream has one route.
/// `stream_options.include_usage` is kept: CommandCode supports it and the
/// proxy needs the final usage chunk to bill.
pub fn commandcode_normalize_body(v: &mut serde_json::Value) {
    let Some(obj) = v.as_object_mut() else {
        return;
    };
    for key in ["provider", "service_tier", "transforms", "route", "models"] {
        obj.remove(key);
    }
}

/// Translate an OpenRouter Decisions body into BlockRun's shape.
///
/// Two fields differ, and both are fatal to the call rather than cosmetic:
///
/// * **evidence** — OpenRouter calls it `state`, BlockRun `input`. A body that
///   already carries `input` keeps it.
/// * **`questions`** — OpenRouter takes a *map* keyed by question id whose
///   type vocabulary includes `noul`; BlockRun takes an *array* of
///   `{name,type,instructions}` entries typed `predicate`/`choice`/`score`,
///   with the answer space under `choices`/`levels`.
///
/// Getting the second one wrong is expensive: BlockRun validates `questions`
/// only *after* payment, so a malformed body is a settled x402 charge that
/// comes back as a 400 with no answer.
///
/// The shapes below are from BlockRun's published OpenAPI schema, confirmed
/// against the live gateway (a bare string level is refused; a `choices`
/// entry needs both `value` and `description`).
pub fn blockrun_translate_decisions(body: &mut serde_json::Value) {
    let Some(obj) = body.as_object_mut() else {
        return;
    };
    // `state` is OpenRouter's name for the evidence and an unknown field to
    // BlockRun, so it is always removed; it only becomes `input` when the body
    // does not already carry one.
    if let Some(state) = obj.remove("state") {
        if !obj.contains_key("input") {
            obj.insert("input".to_string(), state);
        }
    }
    // An array is already BlockRun-shaped: leave a caller who speaks the
    // gateway's wire natively alone.
    let Some(questions) = obj.remove("questions") else {
        return;
    };
    let Some(map) = questions.as_object() else {
        obj.insert("questions".to_string(), questions);
        return;
    };
    let translated: Vec<serde_json::Value> =
        map.iter().map(|(id, q)| blockrun_question(id, q)).collect();
    obj.insert(
        "questions".to_string(),
        serde_json::Value::Array(translated),
    );
}

/// One OpenRouter question → one BlockRun question.
fn blockrun_question(id: &str, q: &serde_json::Value) -> serde_json::Value {
    // No `type` means a yes/no judgment, which is BlockRun's `predicate`.
    let kind = match q.get("type").and_then(|t| t.as_str()) {
        Some("choice") => "choice",
        Some("score") => "score",
        _ => "predicate",
    };
    let mut out = serde_json::Map::new();
    out.insert("name".to_string(), serde_json::json!(id));
    out.insert("type".to_string(), serde_json::json!(kind));
    if let Some(instructions) = q.get("instructions") {
        out.insert("instructions".to_string(), instructions.clone());
    }
    match kind {
        // OpenRouter `criteria` is `{option: description|null}`; BlockRun
        // wants `[{value, description}]`. `description` is required, so a
        // null falls back to the option name.
        "choice" => {
            if let Some(criteria) = q.get("criteria").and_then(|c| c.as_object()) {
                let choices: Vec<serde_json::Value> = criteria
                    .iter()
                    .map(|(value, desc)| {
                        serde_json::json!({
                            "value": value,
                            "description": desc.as_str().unwrap_or(value),
                        })
                    })
                    .collect();
                out.insert("choices".to_string(), serde_json::Value::Array(choices));
            }
        }
        // OpenRouter `criteria` is a list of levels, lowest first. BlockRun
        // requires `{label, description}` per level and rejects the name
        // `value`, so a bare level is promoted to both fields.
        "score" => {
            if let Some(items) = q.get("criteria").and_then(|c| c.as_array()) {
                let levels: Vec<serde_json::Value> = items
                    .iter()
                    .map(|level| match level {
                        serde_json::Value::String(s) => {
                            serde_json::json!({"label": s, "description": s})
                        }
                        serde_json::Value::Object(m) => {
                            let label = m
                                .get("label")
                                .or_else(|| m.get("value"))
                                .and_then(|v| v.as_str())
                                .unwrap_or_default();
                            let description = m
                                .get("description")
                                .and_then(|v| v.as_str())
                                .unwrap_or(label);
                            serde_json::json!({"label": label, "description": description})
                        }
                        other => other.clone(),
                    })
                    .collect();
                out.insert("levels".to_string(), serde_json::Value::Array(levels));
            }
        }
        _ => {}
    }
    serde_json::Value::Object(out)
}

/// Rewrite BlockRun's Decisions answer into the shape the Klava wire promises.
///
/// The request side turns a `questions` map into an array; the response side
/// has to turn the answers back, otherwise a caller keyed by question id gets
/// an array it cannot index. Each answer is re-keyed by `name` and given the
/// OpenRouter `noul` spelling for a predicate, so a `jigor` client talking to
/// the Klava gateway sees exactly what it would see from OpenRouter.
///
/// Conversion is best-effort: a body that does not look like a Decisions
/// answer is returned untouched, since the caller may be speaking BlockRun's
/// wire already.
pub fn blockrun_untranslate_decisions(v: &mut serde_json::Value) {
    let Some(answers) = v.get_mut("answers").and_then(|a| a.as_array_mut()) else {
        return;
    };
    let mut map = serde_json::Map::new();
    for answer in answers.iter_mut() {
        let Some(obj) = answer.as_object_mut() else {
            continue;
        };
        // `predicate` is OpenRouter's `noul`; the probability moves into a
        // field named after the type so the answer reads like the wire it came
        // from.
        if obj.get("type").and_then(|t| t.as_str()) == Some("predicate") {
            if let Some(probability) = obj.remove("probability") {
                obj.insert("type".to_string(), serde_json::json!("noul"));
                obj.insert("noul".to_string(), probability);
            }
        }
        // Score levels are indexed (`{"value":0,"label":"calm"}`); the jigor
        // wire keys both the split and the legend by that index.
        if obj.get("type").and_then(|t| t.as_str()) == Some("score") {
            if let Some(items) = obj.get("probabilities").and_then(|p| p.as_array()) {
                let probabilities: serde_json::Map<String, serde_json::Value> = items
                    .iter()
                    .filter_map(|p| {
                        let key = match p.get("value") {
                            Some(serde_json::Value::Number(n)) => n.to_string(),
                            Some(serde_json::Value::String(s)) => s.clone(),
                            _ => return None,
                        };
                        Some((key, p.get("probability").cloned()?))
                    })
                    .collect();
                let legend: serde_json::Map<String, serde_json::Value> = items
                    .iter()
                    .filter_map(|p| {
                        let key = match p.get("value") {
                            Some(serde_json::Value::Number(n)) => n.to_string(),
                            Some(serde_json::Value::String(s)) => s.clone(),
                            _ => return None,
                        };
                        Some((key, p.get("label").cloned()?))
                    })
                    .collect();
                obj.insert(
                    "probabilities".to_string(),
                    serde_json::Value::Object(probabilities),
                );
                obj.insert("legend".to_string(), serde_json::Value::Object(legend));
            }
        }
        let Some(name) = obj.get("name").and_then(|n| n.as_str()) else {
            continue;
        };
        let name = name.to_string();
        let mut value = serde_json::Value::Object(obj.clone());
        if let Some(o) = value.as_object_mut() {
            o.remove("name");
        }
        map.insert(name, value);
    }
    *answers = Vec::new();
    if let Some(root) = v.as_object_mut() {
        root.remove("answers");
        root.insert("answers".to_string(), serde_json::Value::Object(map));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn provider_kinds_parse_aliases_and_own_paths() {
        assert_eq!(
            ProviderKind::parse("command-code"),
            Some(ProviderKind::CommandCode)
        );
        assert_eq!(
            ProviderKind::parse("OpenRouter"),
            Some(ProviderKind::OpenRouter)
        );
        assert_eq!(provider_kind("unknown"), ProviderKind::OpenRouter);
        assert_eq!(
            ProviderKind::CommandCode.remap_decisions_path("/alpha/decisions?x=1".into()),
            "/systemone?x=1"
        );
        assert_eq!(
            ProviderKind::BlockRun.remap_decisions_path("/alpha/decisions".into()),
            "/decisions"
        );
        assert_eq!(
            ProviderKind::OpenRouter.remap_decisions_path("/alpha/decisions".into()),
            "/alpha/decisions"
        );
        assert_eq!(
            ProviderKind::CommandCode.models_price_path(),
            "/models?view=client"
        );
        assert!(!ProviderKind::BlockRun.price_catalog_auth());
        assert!(ProviderKind::OpenRouter.supports_openrouter_catalog());
        assert!(ProviderKind::CommandCode.requires_session_header());
    }

    #[test]
    fn wires_normalize_openrouter_only_fields() {
        let mut cc = json!({
            "model":"m","provider":{"sort":"price"},"service_tier":"default",
            "transforms":["x"],"route":"fallback","models":["a"],
            "stream_options":{"include_usage":true}
        });
        normalize_request_body(ProviderKind::CommandCode, &mut cc, false);
        for key in ["provider", "service_tier", "transforms", "route", "models"] {
            assert!(cc.get(key).is_none(), "{key}");
        }
        assert_eq!(cc["stream_options"]["include_usage"], true);

        let mut br = json!({
            "model":"m","provider":{},"service_tier":"default","transforms":[],
            "stream_options":{"include_usage":true,"foo":1}
        });
        normalize_request_body(ProviderKind::BlockRun, &mut br, false);
        assert!(br.get("provider").is_none());
        assert_eq!(br["stream_options"], json!({"foo":1}));
    }

    #[test]
    fn blockrun_decisions_round_trip_shape() {
        let mut req = json!({
            "model":"m",
            "state":{"ticket":"charged twice"},
            "questions":{"urgent":{"type":"noul","instructions":"Today?"}}
        });
        normalize_request_body(ProviderKind::BlockRun, &mut req, true);
        assert_eq!(req["input"]["ticket"], "charged twice");
        assert_eq!(req["questions"][0]["type"], "predicate");
        assert_eq!(req["questions"][0]["name"], "urgent");
        assert!(req["questions"][0].get("criteria").is_none());

        let mut resp = json!({
            "answers":[{"type":"predicate","name":"urgent","probability":0.9}]
        });
        postprocess_response_body(ProviderKind::BlockRun, &mut resp, true);
        assert_eq!(resp["answers"]["urgent"]["type"], "noul");
        assert_eq!(resp["answers"]["urgent"]["noul"], 0.9);
    }
}
