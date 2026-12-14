//! Search transport selection.
//!
//! A search can run through the Klava gateway (the original plugin path), a
//! direct OpenRouter/CommandCode model, or the Yandex Search API. `auto`
//! preserves the gateway whenever one is usable and otherwise picks the
//! transport that matches the selected model and engine.

use crate::config::Config;
use crate::search::settings::Engine;

/// The transport that will execute one search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    /// Klava's `/chat/completions` plugin backend (Yandex/Exa server-side).
    Gateway,
    /// OpenRouter's own search plugin, called directly with the model key.
    OpenRouter,
    /// CommandCode's first-party Exa-backed `/v1/web-search` route.
    CommandCode,
    /// Yandex Search API v2, called directly.
    Yandex,
}

impl Backend {
    pub fn name(self) -> &'static str {
        match self {
            Self::Gateway => "gateway",
            Self::OpenRouter => "openrouter",
            Self::CommandCode => "commandcode",
            Self::Yandex => "yandex",
        }
    }
}

/// The user's `search_backend` setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Setting {
    Auto,
    Gateway,
    OpenRouter,
    CommandCode,
    Yandex,
}

impl Setting {
    pub fn parse(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "gateway" | "klava" => Self::Gateway,
            "openrouter" | "open-router" => Self::OpenRouter,
            "commandcode" | "command-code" | "exa" => Self::CommandCode,
            "yandex" => Self::Yandex,
            _ => Self::Auto,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Gateway => "gateway",
            Self::OpenRouter => "openrouter",
            Self::CommandCode => "commandcode",
            Self::Yandex => "yandex",
        }
    }
}

/// Resolve the transport for `engine`, or `None` when no usable backend is
/// configured.
pub fn resolve(config: &Config, engine: Engine) -> Option<Backend> {
    match Setting::parse(&config.search_backend) {
        Setting::Gateway => config.gateway_entry().map(|_| Backend::Gateway),
        Setting::OpenRouter => config.openrouter_entry().map(|_| Backend::OpenRouter),
        Setting::CommandCode => config
            .commandcode_search_config()
            .map(|_| Backend::CommandCode),
        Setting::Yandex => (config.yandex_search_config().is_some()
            && config.native_search_entry().is_some())
        .then_some(Backend::Yandex),
        Setting::Auto => resolve_auto(config, engine),
    }
}

fn resolve_auto(config: &Config, engine: Engine) -> Option<Backend> {
    // Preserve the existing gateway behavior whenever it is usable. The
    // gateway implements Yandex and Exa server-side, so engine selection does
    // not need to change the transport.
    if config.gateway_entry().is_some() {
        return Some(Backend::Gateway);
    }

    let search_entry = config.search_model_entry();
    let commandcode = config.commandcode_search_config().is_some();
    let openrouter = config.openrouter_entry().is_some();
    let yandex = config.yandex_search_config().is_some() && config.native_search_entry().is_some();

    match engine {
        Engine::Yandex => {
            if yandex {
                Some(Backend::Yandex)
            } else if openrouter {
                Some(Backend::OpenRouter)
            } else if commandcode {
                Some(Backend::CommandCode)
            } else {
                None
            }
        }
        Engine::Exa | Engine::WebFast | Engine::WebDeep => {
            if search_entry.is_some_and(|m| m.is_commandcode()) && commandcode {
                return Some(Backend::CommandCode);
            }
            if search_entry.is_some_and(|m| m.is_openrouter()) && openrouter {
                return Some(Backend::OpenRouter);
            }
            if commandcode {
                Some(Backend::CommandCode)
            } else if openrouter {
                Some(Backend::OpenRouter)
            } else if yandex {
                Some(Backend::Yandex)
            } else {
                None
            }
        }
        // These families only exist in the gateway/OpenRouter plugin
        // vocabulary; a direct CommandCode or Yandex call cannot honor them.
        Engine::Firecrawl | Engine::Parallel | Engine::Perplexity | Engine::WebNative => {
            openrouter.then_some(Backend::OpenRouter)
        }
        Engine::Auto => {
            if search_entry.is_some_and(|m| m.is_openrouter()) && openrouter {
                return Some(Backend::OpenRouter);
            }
            if search_entry.is_some_and(|m| m.is_commandcode()) && commandcode {
                return Some(Backend::CommandCode);
            }
            if commandcode {
                Some(Backend::CommandCode)
            } else if openrouter {
                Some(Backend::OpenRouter)
            } else if yandex {
                Some(Backend::Yandex)
            } else {
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::{Model, Type};
    use crate::search::settings::Engine;

    fn openai(name: &str, base: &str, key: Option<&str>) -> Model {
        Model {
            name: name.to_string(),
            provider_type: Type::OpenAICompatible,
            base_url: Some(base.to_string()),
            api_key: key.map(str::to_string),
            ..Model::default()
        }
    }

    fn config(models: Vec<Model>) -> Config {
        Config {
            completion_model: models.first().map(|m| m.name.clone()),
            models,
            ..Config::default()
        }
    }

    #[test]
    fn auto_prefers_commandcode_for_a_commandcode_search_model() {
        let config = config(vec![openai(
            "cmd",
            "https://api.commandcode.ai/provider",
            Some("key"),
        )]);
        assert_eq!(resolve(&config, Engine::Auto), Some(Backend::CommandCode));
    }

    #[test]
    fn auto_uses_openrouter_for_an_openrouter_search_model() {
        let config = config(vec![openai(
            "or",
            "https://openrouter.ai/api/v1",
            Some("key"),
        )]);
        assert_eq!(resolve(&config, Engine::Auto), Some(Backend::OpenRouter));
    }

    #[test]
    fn explicit_engine_controls_the_direct_transport() {
        let config = config(vec![openai(
            "cmd",
            "https://api.commandcode.ai/provider",
            Some("key"),
        )]);
        assert_eq!(
            resolve(&config, Engine::WebFast),
            Some(Backend::CommandCode)
        );
        assert_eq!(resolve(&config, Engine::Firecrawl), None);
    }

    #[test]
    fn explicit_setting_overrides_detection() {
        let config = Config {
            search_backend: "none".to_string(),
            ..config(vec![openai(
                "cmd",
                "https://api.commandcode.ai/provider",
                Some("key"),
            )])
        };
        // Unknown values fall back to auto.
        assert_eq!(resolve(&config, Engine::Auto), Some(Backend::CommandCode));
    }

    #[test]
    fn no_gateway_means_no_gateway_backend() {
        let config = Config {
            search_backend: "gateway".to_string(),
            models: vec![openai("local", "http://127.0.0.1:1234", None)],
            ..Config::default()
        };
        assert_eq!(resolve(&config, Engine::Auto), None);
    }
}
