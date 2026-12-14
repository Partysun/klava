use crate::config::Config;
use crate::providers::{Model, Type};
use crate::search::settings::ContextSize;
use crate::search::{SearchSettings, execute_outcome};
use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use base64::Engine as _;
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};

const XML: &str = r#"<yandexsearch><response>
      <results><grouping>
        <group><doc><url>https://yandex.example/rust</url><domain>yandex.example</domain>
          <title>Rust release</title><passages><passage>Rust 1.99 is current.</passage></passages>
        </doc></group>
      </grouping></results></response></yandexsearch>"#;

#[derive(Clone, Default)]
struct Seen {
    web_search: Arc<Mutex<Vec<Value>>>,
    synthesis: Arc<Mutex<Vec<Value>>>,
}

async fn fake_web_search(State(seen): State<Seen>, Json(body): Json<Value>) -> Json<Value> {
    seen.web_search.lock().unwrap().push(body);
    Json(json!({
        "query": "latest rust release",
        "results": [
            {"title": "Rust blog", "url": "https://blog.rust-lang.org/", "snippet": "Rust 1.99 is current."}
        ]
    }))
}

async fn fake_web_search_down() -> (axum::http::StatusCode, Json<Value>) {
    (
        axum::http::StatusCode::BAD_GATEWAY,
        Json(json!({"error": {"message": "temporarily unavailable"}})),
    )
}

async fn fake_yandex(Json(_): Json<Value>) -> Json<Value> {
    let raw = base64::engine::general_purpose::STANDARD.encode(XML.as_bytes());
    Json(json!({"rawData": raw}))
}

async fn fake_chat(State(seen): State<Seen>, Json(body): Json<Value>) -> Json<Value> {
    seen.synthesis.lock().unwrap().push(body);
    Json(json!({
        "choices": [{"message": {"role": "assistant", "content": "Rust 1.99 is current [1]."}}]
    }))
}

async fn serve(app: Router) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{addr}")
}

async fn setup() -> (String, Seen) {
    let seen = Seen::default();
    let app = Router::new()
        .route("/v1/web-search", post(fake_web_search))
        .route("/v1/web-search-down", post(fake_web_search_down))
        .route("/v2/web/search", post(fake_yandex))
        .route("/provider/v1/chat/completions", post(fake_chat))
        .with_state(seen.clone());
    (serve(app).await, seen)
}

fn config(base: &str, backend: &str) -> Config {
    Config {
        completion_model: Some("cmd".to_string()),
        models: vec![Model {
            name: "cmd".to_string(),
            provider_type: Type::OpenAICompatible,
            base_url: Some(format!("{base}/provider")),
            api_key: Some("test-key".to_string()),
            model: Some("deepseek/chat".to_string()),
            ..Model::default()
        }],
        enable_websearch: true,
        search_decide: false,
        search_backend: backend.to_string(),
        search_commandcode_url: Some(format!("{base}/v1/web-search")),
        search_yandex_api_key: Some("yandex-key".to_string()),
        search_yandex_folder_id: Some("folder".to_string()),
        search_yandex_url: Some(base.to_string()),
        ..Config::default()
    }
}

fn settings() -> SearchSettings {
    SearchSettings {
        context: ContextSize::Low,
        max_results: 2,
        ..SearchSettings::default()
    }
}

#[tokio::test]
async fn commandcode_native_search_and_synthesis() {
    let (base, seen) = setup().await;
    let config = config(&base, "commandcode");
    let client = reqwest::Client::new();

    let outcome = execute_outcome(&client, &config, "latest rust release", &settings())
        .await
        .unwrap();
    assert_eq!(outcome.content, "Rust 1.99 is current [1].");
    assert_eq!(outcome.sources.len(), 1);
    assert_eq!(outcome.sources[0].url, "https://blog.rust-lang.org/");

    let search = seen.web_search.lock().unwrap();
    assert_eq!(search[0]["query"], json!("latest rust release"));
    assert_eq!(search[0]["numResults"], json!(2));
    drop(search);

    let synthesis = seen.synthesis.lock().unwrap();
    assert_eq!(synthesis[0]["model"], json!("deepseek/chat"));
    let user = synthesis[0]["messages"][1]["content"].as_str().unwrap();
    assert!(user.contains("https://blog.rust-lang.org/"));
}

#[tokio::test]
async fn yandex_native_search_and_synthesis() {
    let (base, seen) = setup().await;
    let config = config(&base, "yandex");
    let client = reqwest::Client::new();

    let outcome = execute_outcome(&client, &config, "latest rust release", &settings())
        .await
        .unwrap();
    assert_eq!(outcome.content, "Rust 1.99 is current [1].");
    assert_eq!(outcome.sources.len(), 1);
    assert_eq!(outcome.sources[0].url, "https://yandex.example/rust");

    let synthesis = seen.synthesis.lock().unwrap();
    let user = synthesis[0]["messages"][1]["content"].as_str().unwrap();
    assert!(user.contains("https://yandex.example/rust"));
}

#[tokio::test]
async fn auto_falls_back_to_yandex_when_commandcode_fails() {
    let (base, seen) = setup().await;
    let mut config = config(&base, "auto");
    config.search_commandcode_url = Some(format!("{base}/v1/web-search-down"));
    let client = reqwest::Client::new();

    let outcome = execute_outcome(&client, &config, "latest rust release", &settings())
        .await
        .unwrap();
    assert_eq!(outcome.sources.len(), 1);
    assert_eq!(outcome.sources[0].url, "https://yandex.example/rust");

    let synthesis = seen.synthesis.lock().unwrap();
    let user = synthesis[0]["messages"][1]["content"].as_str().unwrap();
    assert!(user.contains("https://yandex.example/rust"));
}
