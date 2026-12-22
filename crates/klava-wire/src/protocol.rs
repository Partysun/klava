//! Shared endpoint/protocol contract for both Klava hosts.
//!
//! The gateway and the CLI proxy must agree on what an upstream path means,
//! whether it can stream, whether it is a billable model surface, and whether
//! CommandCode requires a session header. Hosts add their own mount prefix and
//! auth/extensions around this contract.

use http::{Method, Uri};

/// Canonical client-facing/upstream surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Surface {
    ChatCompletions,
    Messages,
    Responses,
    Decisions,
    VideoCreate,
    VideoStatus,
    Other,
}

impl Surface {
    pub fn name(self) -> &'static str {
        match self {
            Self::ChatCompletions => "chat_completions",
            Self::Messages => "messages",
            Self::Responses => "responses",
            Self::Decisions => "decisions",
            Self::VideoCreate => "video_create",
            Self::VideoStatus => "video_status",
            Self::Other => "other",
        }
    }

    pub fn supports_streaming(self) -> bool {
        matches!(
            self,
            Self::ChatCompletions | Self::Messages | Self::Responses
        )
    }

    pub fn is_billable_model_post(self) -> bool {
        matches!(
            self,
            Self::ChatCompletions
                | Self::Messages
                | Self::Responses
                | Self::Decisions
                | Self::VideoCreate
        )
    }
}

/// The SSE payload schema used by a streaming endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamSchema {
    Chat,
    Messages,
    Responses,
    Other,
}

impl StreamSchema {
    /// Classify an upstream path into its SSE payload schema.
    pub fn from_path(path: &str) -> Self {
        if is_chat_completions(path) {
            Self::Chat
        } else if is_messages(path) {
            Self::Messages
        } else if is_responses(path) {
            Self::Responses
        } else {
            Self::Other
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Messages => "messages",
            Self::Responses => "responses",
            Self::Other => "other",
        }
    }
}

/// The path portion of an upstream path that may carry a query string.
pub fn path_only(path: &str) -> &str {
    path.split('?').next().unwrap_or(path)
}

pub fn is_chat_completions(path: &str) -> bool {
    path_only(path).ends_with("/chat/completions")
}

pub fn is_messages(path: &str) -> bool {
    path_only(path).ends_with("/messages")
}

pub fn is_responses(path: &str) -> bool {
    path_only(path).ends_with("/responses")
}

pub fn supports_streaming(path: &str) -> bool {
    is_chat_completions(path) || is_messages(path) || is_responses(path)
}

/// Decisions API (System One): decision models' endpoint, billed from usage.
pub fn is_decisions(path: &str, method: &Method) -> bool {
    let p = path_only(path);
    method == Method::POST && matches!(p, "/alpha/decisions" | "/decisions" | "/systemone")
}

pub fn is_video_create(path: &str, method: &Method) -> bool {
    let p = path_only(path);
    method == Method::POST && matches!(p, "/videos" | "/videos/")
}

pub fn is_video_job(path: &str, method: &Method) -> bool {
    method == Method::GET && video_job_id(path).is_some()
}

pub fn video_job_id(path: &str) -> Option<String> {
    let mut parts = path_only(path).trim_matches('/').split('/');
    if parts.next() != Some("videos") {
        return None;
    }
    let id = parts.next()?;
    if parts.next().is_some() || id == "models" || id.is_empty() {
        return None;
    }
    Some(id.to_string())
}

/// Exact provider paths/methods the gateway may forward upstream.
pub fn is_allowed_passthrough(path: &str, method: &Method) -> bool {
    let p = path_only(path);
    if *method == Method::POST {
        matches!(
            p,
            "/chat/completions"
                | "/messages"
                | "/responses"
                | "/alpha/decisions"
                | "/decisions"
                | "/systemone"
                | "/videos"
                | "/videos/"
        )
    } else if *method == Method::GET {
        video_job_id(p).is_some()
    } else {
        false
    }
}

/// Model-invoking POST endpoints a host knows how to route/bill. Anything else
/// fails explicitly instead of passing through unbilled.
pub fn is_supported_model_post(path: &str, method: &Method) -> bool {
    *method == Method::POST
        && (is_chat_completions(path)
            || is_messages(path)
            || is_responses(path)
            || is_decisions(path, method)
            || is_video_create(path, method))
}

/// Classify one request path/method into the shared surface vocabulary.
pub fn classify(path: &str, method: &Method) -> Surface {
    if is_video_create(path, method) {
        Surface::VideoCreate
    } else if is_video_job(path, method) {
        Surface::VideoStatus
    } else if is_decisions(path, method) {
        Surface::Decisions
    } else if is_chat_completions(path) {
        Surface::ChatCompletions
    } else if is_messages(path) {
        Surface::Messages
    } else if is_responses(path) {
        Surface::Responses
    } else {
        Surface::Other
    }
}

pub fn stream_schema(path: &str) -> StreamSchema {
    StreamSchema::from_path(path)
}

/// Strip a mount prefix (`/api/v1` or `/v1`) preserving the query string.
pub fn strip_mount_prefix(uri: &Uri, prefix: &str) -> Option<String> {
    let rest = uri.path().strip_prefix(prefix)?;
    let rest = if rest.is_empty() || rest == "/" {
        ""
    } else {
        rest
    };
    let q = uri.query().map(|q| format!("?{q}")).unwrap_or_default();
    Some(format!("{rest}{q}"))
}

/// Strip the gateway's `/api/v1` mount prefix preserving the query string.
pub fn strip_api_v1(uri: &Uri) -> Option<String> {
    strip_mount_prefix(uri, "/api/v1")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoint_surfaces_and_allowlist_agree() {
        let cases = [
            (Method::POST, "/chat/completions", Surface::ChatCompletions),
            (Method::POST, "/messages", Surface::Messages),
            (Method::POST, "/responses", Surface::Responses),
            (Method::POST, "/alpha/decisions", Surface::Decisions),
            (Method::POST, "/decisions", Surface::Decisions),
            (Method::POST, "/systemone", Surface::Decisions),
            (Method::POST, "/videos", Surface::VideoCreate),
            (Method::GET, "/videos/abc", Surface::VideoStatus),
            (Method::GET, "/models", Surface::Other),
            (
                Method::POST,
                "/foo/chat/completions",
                Surface::ChatCompletions,
            ),
        ];
        for (method, path, expected) in cases {
            assert_eq!(classify(path, &method), expected, "{method} {path}");
        }
        assert!(is_allowed_passthrough(
            "/chat/completions?x=1",
            &Method::POST
        ));
        assert!(is_allowed_passthrough("/videos/abc", &Method::GET));
        assert!(!is_allowed_passthrough(
            "/foo/chat/completions",
            &Method::POST
        ));
        assert!(!is_allowed_passthrough("/videos/abc", &Method::POST));
        assert!(!is_allowed_passthrough("/videos/abc/content", &Method::GET));
        assert!(supports_streaming("/messages?x=1"));
        assert!(!supports_streaming("/videos"));
        assert_eq!(video_job_id("/videos/abc?x=1").as_deref(), Some("abc"));
    }

    #[test]
    fn mount_prefix_and_stream_schema() {
        let u: Uri = "http://x/api/v1/chat/completions?stream=true"
            .parse()
            .unwrap();
        assert_eq!(
            strip_api_v1(&u).as_deref(),
            Some("/chat/completions?stream=true")
        );
        let u: Uri = "http://x/api/v1/".parse().unwrap();
        assert_eq!(strip_api_v1(&u).as_deref(), Some(""));
        let u: Uri = "http://x/other".parse().unwrap();
        assert_eq!(strip_api_v1(&u), None);
        assert_eq!(stream_schema("/v1/messages"), StreamSchema::Messages);
        assert_eq!(stream_schema("/responses"), StreamSchema::Responses);
        assert_eq!(stream_schema("/chat/completions"), StreamSchema::Chat);
    }
}
