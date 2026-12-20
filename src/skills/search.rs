//! Pluggable Web Search (`SearchSeam`) providers & failover router.
//!
//! Supported backends (zero extra dependencies, bounded <= 256 KiB streaming reads):
//! - `TavilySearchProvider`: `POST` JSON `{ query, max_results, search_depth }` + `Bearer`
//! - `BraveSearchProvider`: `GET /res/v1/web/search` (or `/res/v1/llm/context`) + `X-Subscription-Token`
//! - `SearxngSearchProvider`: `GET <base>/search?q=...&format=json` (self-hosted metasearch)
//! - `PerplexityAgentSearchProvider`: `POST /v1/agent` (`model: "perplexity/sonar"` + `web_search` tool)
//! - `FallbackSearchRouter`: ordered failover chain (e.g. `searxng` -> `tavily` -> `brave` -> `perplexity`)

use crate::core::seams::{
    SearchDepth, SearchInput, SearchOutput, SearchResultItem, SearchSeam, SearchTimeRange,
    SearchTopic,
};
use async_trait::async_trait;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const MAX_SEARCH_RESPONSE_BYTES: usize = 512 * 1024;
const MAX_SEARCH_CACHE_ENTRIES: usize = 64;
const SEARCH_CACHE_TTL: Duration = Duration::from_secs(600);

/// Pure-Rust RFC 3986 query percent-encoder (zero extra crates).
pub fn percent_encode_query(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 2);
    for b in input.as_bytes() {
        match *b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(*b as char);
            }
            b' ' => out.push_str("%20"),
            other => {
                const HEX: &[u8; 16] = b"0123456789ABCDEF";
                out.push('%');
                out.push(HEX[(other >> 4) as usize] as char);
                out.push(HEX[(other & 0x0F) as usize] as char);
            }
        }
    }
    out
}

/// Tavily-compatible POST JSON search provider (`POST /search` with `Bearer` auth).
pub struct TavilySearchProvider {
    provider_id: String,
    endpoint: String,
    api_key: Option<String>,
    default_depth: SearchDepth,
    timeout: Duration,
    client: reqwest::Client,
}

impl TavilySearchProvider {
    pub fn new(
        provider_id: impl Into<String>,
        endpoint: String,
        api_key: Option<String>,
        default_depth: SearchDepth,
        timeout: Duration,
    ) -> Self {
        Self {
            provider_id: provider_id.into(),
            endpoint,
            api_key,
            default_depth,
            timeout,
            client: build_http_client(timeout),
        }
    }
}

#[async_trait]
impl SearchSeam for TavilySearchProvider {
    fn provider_id(&self) -> &str {
        &self.provider_id
    }

    async fn search(&self, input: SearchInput) -> Result<SearchOutput, String> {
        let q = input.query.trim();
        if q.is_empty() {
            return Err("query must not be empty".to_string());
        }
        let depth = match (self.default_depth, input.depth) {
            (SearchDepth::Advanced, _) | (_, SearchDepth::Advanced) => "advanced",
            _ => "basic",
        };
        let mut payload = serde_json::json!({
            "query": q,
            "max_results": input.max_results.clamp(1, 10),
            "search_depth": depth,
        });
        if let Some(obj) = payload.as_object_mut() {
            if input.topic == SearchTopic::News {
                obj.insert("topic".to_string(), serde_json::json!("news"));
            }
            if let Some(tr) = input.time_range {
                obj.insert("time_range".to_string(), serde_json::json!(tr.as_str()));
            }
        }
        let mut req = self.client.post(&self.endpoint).json(&payload);
        if let Some(key) = self.api_key.as_deref().filter(|k| !k.is_empty()) {
            req = req.bearer_auth(key);
        }
        let body = send_and_parse_json(req, self.timeout, input.cancel).await?;
        let items = extract_standard_items(&body, input.max_results);
        let synthesized_answer = body["answer"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        Ok(SearchOutput {
            provider_used: self.provider_id.clone(),
            items,
            synthesized_answer,
        })
    }
}

/// Brave Search REST provider (`GET /res/v1/web/search` or `/res/v1/llm/context`, `X-Subscription-Token`).
pub struct BraveSearchProvider {
    provider_id: String,
    endpoint: String,
    api_key: String,
    timeout: Duration,
    client: reqwest::Client,
}

impl BraveSearchProvider {
    pub fn new(
        provider_id: impl Into<String>,
        endpoint: String,
        api_key: String,
        timeout: Duration,
    ) -> Self {
        Self {
            provider_id: provider_id.into(),
            endpoint,
            api_key,
            timeout,
            client: build_http_client(timeout),
        }
    }
}

#[async_trait]
impl SearchSeam for BraveSearchProvider {
    fn provider_id(&self) -> &str {
        &self.provider_id
    }

    async fn search(&self, input: SearchInput) -> Result<SearchOutput, String> {
        let q = input.query.trim();
        if q.is_empty() {
            return Err("query must not be empty".to_string());
        }
        let sep = if self.endpoint.contains('?') {
            '&'
        } else {
            '?'
        };
        let mut url = format!(
            "{}{sep}q={}&count={}",
            self.endpoint,
            percent_encode_query(q),
            input.max_results.clamp(1, 10)
        );
        if let Some(tr) = input.time_range {
            url.push_str(&format!("&freshness={}", tr.brave_freshness()));
        }
        let req = self
            .client
            .get(&url)
            .header("Accept", "application/json")
            .header("X-Subscription-Token", &self.api_key);
        let body = send_and_parse_json(req, self.timeout, input.cancel).await?;

        let mut items = extract_standard_items(&body, input.max_results);
        if items.is_empty()
            && let Some(arr) = body["grounding"]["generic"].as_array()
        {
            for item in arr.iter().take(input.max_results) {
                let title = item["title"].as_str().unwrap_or("").to_string();
                let url = item["url"].as_str().unwrap_or("").to_string();
                let snippet = item["snippets"]
                    .as_array()
                    .map(|s| {
                        s.iter()
                            .filter_map(|v| v.as_str())
                            .take(2)
                            .collect::<Vec<_>>()
                            .join(" ")
                    })
                    .unwrap_or_default();
                if !url.is_empty() || !snippet.is_empty() {
                    items.push(SearchResultItem {
                        title,
                        url,
                        snippet,
                        published_date: extract_published_date(item),
                    });
                }
            }
        }
        Ok(SearchOutput {
            provider_used: self.provider_id.clone(),
            items,
            synthesized_answer: None,
        })
    }
}

/// Self-hosted SearXNG JSON metasearch provider (`GET <base>/search?q=...&format=json`).
pub struct SearxngSearchProvider {
    provider_id: String,
    endpoint: String,
    api_key: Option<String>,
    timeout: Duration,
    client: reqwest::Client,
}

impl SearxngSearchProvider {
    pub fn new(
        provider_id: impl Into<String>,
        endpoint: String,
        api_key: Option<String>,
        timeout: Duration,
    ) -> Self {
        Self {
            provider_id: provider_id.into(),
            endpoint,
            api_key,
            timeout,
            client: build_http_client(timeout),
        }
    }
}

#[async_trait]
impl SearchSeam for SearxngSearchProvider {
    fn provider_id(&self) -> &str {
        &self.provider_id
    }

    async fn search(&self, input: SearchInput) -> Result<SearchOutput, String> {
        let q = input.query.trim();
        if q.is_empty() {
            return Err("query must not be empty".to_string());
        }
        let trimmed = self.endpoint.trim_end_matches('/');
        let base = if trimmed.ends_with("/search") || trimmed.contains("/search?") {
            trimmed.to_string()
        } else {
            format!("{trimmed}/search")
        };
        let sep = if base.contains('?') { '&' } else { '?' };
        let mut url = format!("{base}{sep}q={}&format=json", percent_encode_query(q));
        if input.topic == SearchTopic::News {
            url.push_str("&categories=news");
        }
        if let Some(tr) = input.time_range {
            url.push_str(&format!("&time_range={}", tr.as_str()));
        }
        let mut req = self.client.get(&url).header("Accept", "application/json");
        if let Some(key) = self.api_key.as_deref().filter(|k| !k.is_empty()) {
            req = req.bearer_auth(key);
        }
        let body = send_and_parse_json(req, self.timeout, input.cancel).await?;
        let items = extract_standard_items(&body, input.max_results);
        if items.is_empty()
            && body["unresponsive_engines"]
                .as_array()
                .is_some_and(|a| !a.is_empty())
        {
            return Err("searxng returned empty results with unresponsive engines".to_string());
        }
        Ok(SearchOutput {
            provider_used: self.provider_id.clone(),
            items,
            synthesized_answer: None,
        })
    }
}

/// Perplexity Agent API provider (`POST /v1/agent` with `model: "perplexity/sonar"` & `web_search` tool).
pub struct PerplexityAgentSearchProvider {
    provider_id: String,
    endpoint: String,
    api_key: String,
    model: String,
    timeout: Duration,
    client: reqwest::Client,
}

impl PerplexityAgentSearchProvider {
    pub fn new(
        provider_id: impl Into<String>,
        endpoint: String,
        api_key: String,
        model: String,
        timeout: Duration,
    ) -> Self {
        Self {
            provider_id: provider_id.into(),
            endpoint,
            api_key,
            model,
            timeout,
            client: build_http_client(timeout),
        }
    }
}

#[async_trait]
impl SearchSeam for PerplexityAgentSearchProvider {
    fn provider_id(&self) -> &str {
        &self.provider_id
    }

    async fn search(&self, input: SearchInput) -> Result<SearchOutput, String> {
        let q = input.query.trim();
        if q.is_empty() {
            return Err("query must not be empty".to_string());
        }
        let req = self
            .client
            .post(&self.endpoint)
            .bearer_auth(&self.api_key)
            .json(&serde_json::json!({
                "model": self.model,
                "input": q,
                "tools": [{ "type": "web_search" }],
            }));
        let body = send_and_parse_json(req, self.timeout, input.cancel).await?;

        let mut items = extract_standard_items(&body, input.max_results);
        // Perplexity `/v1/agent` returns web results inside `output[]` entries of `type == "search_results"`!
        if items.is_empty()
            && let Some(outputs) = body["output"].as_array()
        {
            for o in outputs {
                if o["type"].as_str() == Some("search_results")
                    && let Some(results) = o["results"].as_array()
                {
                    for item in results {
                        if items.len() >= input.max_results.clamp(1, 10) {
                            break;
                        }
                        let title = item["title"].as_str().unwrap_or("").to_string();
                        let url = item["url"].as_str().unwrap_or("").to_string();
                        let snippet = item["snippet"]
                            .as_str()
                            .or_else(|| item["content"].as_str())
                            .unwrap_or("")
                            .to_string();
                        if !url.is_empty() || !snippet.is_empty() || !title.is_empty() {
                            items.push(SearchResultItem {
                                title,
                                url,
                                snippet,
                                published_date: extract_published_date(item),
                            });
                        }
                    }
                }
            }
        }
        if items.is_empty()
            && let Some(cits) = body["citations"].as_array()
        {
            for (idx, c) in cits.iter().take(input.max_results).enumerate() {
                if let Some(url) = c.as_str() {
                    items.push(SearchResultItem {
                        title: format!("Source {}", idx + 1),
                        url: url.to_string(),
                        snippet: String::new(),
                        published_date: None,
                    });
                } else if let Some(url) = c["url"].as_str() {
                    items.push(SearchResultItem {
                        title: c["title"].as_str().unwrap_or("Source").to_string(),
                        url: url.to_string(),
                        snippet: c["snippet"].as_str().unwrap_or("").to_string(),
                        published_date: extract_published_date(c),
                    });
                }
            }
        }

        // Extract synthesized text from Agent/Responses API (`output_text` / `output[].content[].text`)
        // or OpenAI-compatible gateway wrapper (`choices[0].message.content`).
        let mut answer = body["output_text"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        if answer.is_none()
            && let Some(outputs) = body["output"].as_array()
        {
            let mut parts = Vec::new();
            for o in outputs {
                if let Some(contents) = o["content"].as_array() {
                    for c in contents {
                        if let Some(t) = c["text"].as_str().map(str::trim).filter(|s| !s.is_empty())
                        {
                            parts.push(t.to_string());
                        }
                    }
                }
            }
            if !parts.is_empty() {
                answer = Some(parts.join("\n"));
            }
        }
        if answer.is_none() {
            answer = body["choices"][0]["message"]["content"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
        }

        Ok(SearchOutput {
            provider_used: self.provider_id.clone(),
            items,
            synthesized_answer: answer,
        })
    }
}

#[derive(Clone, PartialEq, Eq)]
struct SearchCacheKey {
    normalized_query: String,
    depth: u8,
    topic: SearchTopic,
    time_range: Option<SearchTimeRange>,
    max_results: usize,
}

#[derive(Clone)]
struct CachedSearchEntry {
    output: SearchOutput,
    cached_at: Instant,
}

fn make_search_cache_key(input: &SearchInput) -> SearchCacheKey {
    let normalized_query = input
        .query
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    let depth = match input.depth {
        SearchDepth::Basic => 0,
        SearchDepth::Advanced => 1,
    };
    SearchCacheKey {
        normalized_query,
        depth,
        topic: input.topic,
        time_range: input.time_range,
        max_results: input.max_results.clamp(1, 10),
    }
}

/// Ordered multi-provider Web Search router with transparent failover and bounded TTL query cache.
pub struct FallbackSearchRouter {
    label: String,
    providers: Vec<Arc<dyn SearchSeam>>,
    cache: Mutex<VecDeque<(SearchCacheKey, CachedSearchEntry)>>,
}

impl FallbackSearchRouter {
    pub fn new(providers: Vec<Arc<dyn SearchSeam>>) -> Self {
        let label = providers
            .iter()
            .map(|p| p.provider_id())
            .collect::<Vec<_>>()
            .join("->");
        Self {
            label,
            providers,
            cache: Mutex::new(VecDeque::new()),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.providers.is_empty()
    }

    fn get_cached(&self, key: &SearchCacheKey) -> Option<SearchOutput> {
        let now = Instant::now();
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        cache.retain(|(_, entry)| now.duration_since(entry.cached_at) < SEARCH_CACHE_TTL);
        cache
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, entry)| entry.output.clone())
    }

    fn put_cached(&self, key: SearchCacheKey, output: &SearchOutput) {
        if key.normalized_query.is_empty()
            || (output.items.is_empty() && output.synthesized_answer.is_none())
        {
            return;
        }
        let now = Instant::now();
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        cache.retain(|(k, entry)| {
            k != &key && now.duration_since(entry.cached_at) < SEARCH_CACHE_TTL
        });
        while cache.len() >= MAX_SEARCH_CACHE_ENTRIES {
            cache.pop_front();
        }
        cache.push_back((
            key,
            CachedSearchEntry {
                output: output.clone(),
                cached_at: now,
            },
        ));
    }
}

#[async_trait]
impl SearchSeam for FallbackSearchRouter {
    fn provider_id(&self) -> &str {
        if self.label.is_empty() {
            "search-empty"
        } else {
            &self.label
        }
    }

    async fn search(&self, input: SearchInput) -> Result<SearchOutput, String> {
        if self.providers.is_empty() {
            return Err("web_search is not configured".to_string());
        }
        let cache_key = make_search_cache_key(&input);
        if !cache_key.normalized_query.is_empty()
            && let Some(cached) = self.get_cached(&cache_key)
        {
            tracing::debug!(
                provider = %cached.provider_used,
                query = %cache_key.normalized_query,
                "web_search hit TTL cache"
            );
            return Ok(cached);
        }
        let mut last_err = String::from("all search providers failed");
        for (idx, provider) in self.providers.iter().enumerate() {
            if input.cancel.is_cancelled() {
                return Err("cancelled".to_string());
            }
            match provider.search(input.clone()).await {
                Ok(out) => {
                    self.put_cached(cache_key, &out);
                    return Ok(out);
                }
                Err(err) => {
                    if err == "cancelled" {
                        return Err(err);
                    }
                    if idx + 1 < self.providers.len() {
                        tracing::warn!(
                            failed = provider.provider_id(),
                            next = self.providers[idx + 1].provider_id(),
                            error = %err,
                            "search provider failed; failing over"
                        );
                    }
                    last_err = err;
                }
            }
        }
        Err(last_err)
    }
}

fn build_http_client(timeout: Duration) -> reqwest::Client {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(4))
        .timeout(timeout)
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
}

async fn send_and_parse_json(
    req: reqwest::RequestBuilder,
    timeout: Duration,
    cancel: tokio_util::sync::CancellationToken,
) -> Result<serde_json::Value, String> {
    let fut = async {
        let mut resp = req
            .send()
            .await
            .map_err(|e| format!("search request failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("search API HTTP {}", resp.status()));
        }
        let mut buf = Vec::new();
        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|e| format!("search stream error: {e}"))?
        {
            if buf.len().saturating_add(chunk.len()) > MAX_SEARCH_RESPONSE_BYTES {
                return Err(format!(
                    "search response exceeded {MAX_SEARCH_RESPONSE_BYTES}-byte cap"
                ));
            }
            buf.extend_from_slice(&chunk);
        }
        serde_json::from_slice(&buf).map_err(|e| format!("invalid search JSON: {e}"))
    };
    tokio::select! {
        _ = cancel.cancelled() => Err("cancelled".to_string()),
        res = tokio::time::timeout(timeout, fut) => match res {
            Ok(inner) => inner,
            Err(_) => Err("web_search timed out".to_string()),
        }
    }
}

fn extract_published_date(item: &serde_json::Value) -> Option<String> {
    item["published_date"]
        .as_str()
        .or_else(|| item["publishedDate"].as_str())
        .or_else(|| item["date"].as_str())
        .or_else(|| item["age"].as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.chars().take(40).collect())
}

fn extract_standard_items(body: &serde_json::Value, max_results: usize) -> Vec<SearchResultItem> {
    let mut out = Vec::new();
    let arr = body["results"]
        .as_array()
        .or_else(|| body["web"]["results"].as_array())
        .or_else(|| body["search_results"].as_array());
    if let Some(results) = arr {
        for item in results.iter().take(max_results.clamp(1, 10)) {
            let title = item["title"].as_str().unwrap_or("").to_string();
            let url = item["url"].as_str().unwrap_or("").to_string();
            let snippet = item["content"]
                .as_str()
                .or_else(|| item["snippet"].as_str())
                .or_else(|| item["description"].as_str())
                .unwrap_or("")
                .to_string();
            let published_date = extract_published_date(item);
            if !url.is_empty() || !snippet.is_empty() || !title.is_empty() {
                out.push(SearchResultItem {
                    title,
                    url,
                    snippet,
                    published_date,
                });
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio_util::sync::CancellationToken;

    #[tokio::test]
    async fn search_providers_support_searxng_brave_perplexity_and_failover() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let srv = tokio::spawn(async move {
            for _ in 0..4 {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = vec![0u8; 16_384];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]).to_string();
                let first_line = req.lines().next().unwrap_or("");
                let (status, body) = if first_line.contains("/searx-empty/search?") {
                    (
                        "200 OK",
                        serde_json::json!({
                            "results": [],
                            "unresponsive_engines": [["google", "CAPTCHA"]]
                        })
                        .to_string(),
                    )
                } else if first_line.contains("/searx/search?") {
                    assert!(first_line.contains("format=json"));
                    (
                        "200 OK",
                        serde_json::json!({
                            "results": [{
                                "title": "Rust 1.100 Release",
                                "url": "https://blog.rust-lang.org/",
                                "content": "Rust release highlights"
                            }]
                        })
                        .to_string(),
                    )
                } else if first_line.contains("/res/v1/web/search?") {
                    assert!(
                        req.to_ascii_lowercase()
                            .contains("x-subscription-token: brave-key")
                    );
                    (
                        "200 OK",
                        serde_json::json!({
                            "web": {
                                "results": [{
                                    "title": "Brave Doc",
                                    "url": "https://brave.com/search/api/",
                                    "description": "Independent web index"
                                }]
                            }
                        })
                        .to_string(),
                    )
                } else if first_line.contains("/v1/agent") {
                    assert!(req.contains("perplexity/sonar"));
                    (
                        "200 OK",
                        serde_json::json!({
                            "output": [
                                {
                                    "type": "search_results",
                                    "results": [{
                                        "title": "Perplexity Agent Docs",
                                        "url": "https://docs.perplexity.ai/agent",
                                        "snippet": "Unified Agent API search result"
                                    }]
                                },
                                {
                                    "type": "message",
                                    "content": [{ "text": "Perplexity synthesized summary" }]
                                }
                            ]
                        })
                        .to_string(),
                    )
                } else {
                    ("404 Not Found", "{}".to_string())
                };
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });

        // 1. SearXNG GET + percent encoding
        let searx = SearxngSearchProvider::new(
            "searxng",
            format!("http://{addr}/searx"),
            None,
            Duration::from_secs(5),
        );
        let s_out = searx
            .search(SearchInput {
                query: "rust 版本".into(),
                max_results: 3,
                depth: SearchDepth::Basic,
                topic: SearchTopic::General,
                time_range: None,
                cancel: CancellationToken::new(),
            })
            .await
            .unwrap();
        assert_eq!(s_out.items.len(), 1);
        assert_eq!(s_out.items[0].title, "Rust 1.100 Release");

        // 2. FallbackSearchRouter: SearXNG 200 OK empty + unresponsive_engines -> Brave `X-Subscription-Token` succeeds
        let degraded_searx = Arc::new(SearxngSearchProvider::new(
            "searx-captcha",
            format!("http://{addr}/searx-empty"),
            None,
            Duration::from_secs(5),
        ));
        let brave = Arc::new(BraveSearchProvider::new(
            "brave",
            format!("http://{addr}/res/v1/web/search"),
            "brave-key".into(),
            Duration::from_secs(5),
        ));
        let router = FallbackSearchRouter::new(vec![degraded_searx, brave]);
        let b_out = router
            .search(SearchInput {
                query: "brave api".into(),
                max_results: 3,
                depth: SearchDepth::Basic,
                topic: SearchTopic::General,
                time_range: None,
                cancel: CancellationToken::new(),
            })
            .await
            .unwrap();
        assert_eq!(b_out.provider_used, "brave");
        assert_eq!(b_out.items[0].snippet, "Independent web index");

        // 3. Perplexity `/v1/agent` `output[{type: "search_results", results: [...]}]` schema
        let pplx = PerplexityAgentSearchProvider::new(
            "perplexity",
            format!("http://{addr}/v1/agent"),
            "pplx-key".into(),
            "perplexity/sonar".into(),
            Duration::from_secs(5),
        );
        let p_out = pplx
            .search(SearchInput {
                query: "latest rust".into(),
                max_results: 3,
                depth: SearchDepth::Advanced,
                topic: SearchTopic::General,
                time_range: None,
                cancel: CancellationToken::new(),
            })
            .await
            .unwrap();
        assert_eq!(
            p_out.synthesized_answer.as_deref(),
            Some("Perplexity synthesized summary")
        );
        assert_eq!(p_out.items.len(), 1);
        assert_eq!(p_out.items[0].title, "Perplexity Agent Docs");
        assert_eq!(p_out.items[0].url, "https://docs.perplexity.ai/agent");

        srv.abort();
    }

    #[tokio::test]
    async fn tavily_forwards_topic_time_range_and_extracts_published_date() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let captured_body = Arc::new(Mutex::new(String::new()));
        let captured_c = Arc::clone(&captured_body);

        let srv = tokio::spawn(async move {
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut buf = vec![0u8; 16_384];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]).to_string();
                if let Some((_, body)) = req.split_once("\r\n\r\n") {
                    *captured_c.lock().unwrap() = body.to_string();
                }
                let body = r#"{"results":[{"title":"US Weekly News","url":"https://reuters.com/us","content":"Latest headline","published_date":"2026-12-08"}]}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });

        let tavily = TavilySearchProvider::new(
            "tavily-test",
            format!("http://{addr}/search"),
            Some("tvly-test".into()),
            SearchDepth::Basic,
            Duration::from_secs(5),
        );
        let out = tavily
            .search(SearchInput {
                query: "US news".into(),
                max_results: 5,
                depth: SearchDepth::Basic,
                topic: SearchTopic::News,
                time_range: Some(SearchTimeRange::Week),
                cancel: CancellationToken::new(),
            })
            .await
            .unwrap();
        assert_eq!(out.items.len(), 1);
        assert_eq!(out.items[0].published_date.as_deref(), Some("2026-12-08"));
        let sent_json: serde_json::Value =
            serde_json::from_str(&captured_body.lock().unwrap()).unwrap();
        assert_eq!(sent_json["topic"], "news");
        assert_eq!(sent_json["time_range"], "week");

        srv.abort();
    }

    #[tokio::test]
    async fn search_router_caches_normalized_queries_and_never_caches_errors() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingSearch {
            calls: Arc<AtomicUsize>,
            fail_first: bool,
        }

        #[async_trait]
        impl SearchSeam for CountingSearch {
            fn provider_id(&self) -> &str {
                "counting-tavily"
            }

            async fn search(&self, input: SearchInput) -> Result<SearchOutput, String> {
                let n = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
                if self.fail_first && n == 1 {
                    return Err("transient upstream 503".to_string());
                }
                Ok(SearchOutput {
                    provider_used: "counting-tavily".to_string(),
                    items: vec![SearchResultItem {
                        title: format!("Result for {}", input.query.trim()),
                        url: "https://example.com/1".to_string(),
                        snippet: "cached snippet".to_string(),
                        published_date: Some("2026-12-09".to_string()),
                    }],
                    synthesized_answer: None,
                })
            }
        }

        let calls = Arc::new(AtomicUsize::new(0));
        let router = FallbackSearchRouter::new(vec![Arc::new(CountingSearch {
            calls: Arc::clone(&calls),
            fail_first: true,
        })]);

        // First call fails -> must NOT be cached
        assert!(
            router
                .search(SearchInput {
                    query: "Rust   2026".into(),
                    max_results: 3,
                    depth: SearchDepth::Basic,
                    topic: SearchTopic::General,
                    time_range: None,
                    cancel: CancellationToken::new(),
                })
                .await
                .is_err()
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // Second call succeeds -> cached
        let out1 = router
            .search(SearchInput {
                query: "Rust   2026".into(),
                max_results: 3,
                depth: SearchDepth::Basic,
                topic: SearchTopic::General,
                time_range: None,
                cancel: CancellationToken::new(),
            })
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(out1.items.len(), 1);

        // Third call with different spacing/casing -> hits TTL cache (zero extra upstream calls!)
        let out2 = router
            .search(SearchInput {
                query: "  rust 2026 ".into(),
                max_results: 3,
                depth: SearchDepth::Basic,
                topic: SearchTopic::General,
                time_range: None,
                cancel: CancellationToken::new(),
            })
            .await
            .unwrap();
        assert_eq!(
            calls.load(Ordering::SeqCst),
            2,
            "normalized identical query must hit TTL cache"
        );
        assert_eq!(out2.items[0].url, "https://example.com/1");

        // Fourth call with `topic=News` + `time_range=Week` must NOT collide with unfiltered cache entry!
        let _out3 = router
            .search(SearchInput {
                query: "rust 2026".into(),
                max_results: 3,
                depth: SearchDepth::Basic,
                topic: SearchTopic::News,
                time_range: Some(SearchTimeRange::Week),
                cancel: CancellationToken::new(),
            })
            .await
            .unwrap();
        assert_eq!(
            calls.load(Ordering::SeqCst),
            3,
            "news + time_range query must use a distinct cache key"
        );
    }
}
