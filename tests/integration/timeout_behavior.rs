//! How an expired `timeout` reaches the caller.
//!
//! The deadline covers the whole exchange, streamed body included, and reqwest enforces it.
//! The SDK never builds `Error::Timeout` itself: an expired deadline surfaces as `Error::Http`
//! wrapping a reqwest error whose `is_timeout()` is true, whether the server went quiet before
//! its headers or after part of its answer. Both are transient, so `is_retryable_error` must
//! accept them, and a `Client` must discard the partial turn like any other stream failure.

use std::time::Duration;

use futures::StreamExt;
use open_agent::retry::is_retryable_error;
use open_agent::{AgentOptions, Client, ContentBlock, Error, MessageRole, query};
use tokio::io::AsyncWriteExt;
use tokio::net::TcpListener;

use crate::common::{read_request, text_chunk};

/// A loopback server that reads one request, optionally sends a partial SSE answer, and then
/// holds the connection open without ever finishing.
struct StallingServer {
    base_url: String,
    handle: tokio::task::JoinHandle<()>,
}

impl StallingServer {
    /// `partial` is the one SSE frame sent before going quiet; `None` stalls before any header.
    async fn start(partial: Option<String>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback server");
        let addr = listener.local_addr().expect("server address");
        let handle = tokio::spawn(async move {
            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
            read_request(&mut socket).await;
            if let Some(frame) = partial {
                let head = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\
                     transfer-encoding: chunked\r\n\r\n{:x}\r\n{frame}\r\n",
                    frame.len()
                );
                socket
                    .write_all(head.as_bytes())
                    .await
                    .expect("send the partial answer");
            }
            // Hold the socket open; the server is aborted when the test drops it.
            std::future::pending::<()>().await;
        });
        Self {
            base_url: format!("http://{addr}/v1"),
            handle,
        }
    }

    fn options(&self) -> AgentOptions {
        AgentOptions::builder()
            .model("m")
            .base_url(&self.base_url)
            .timeout(1)
            .build()
            .expect("options build")
    }
}

impl Drop for StallingServer {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

/// Asserts `error` is the retryable reqwest deadline failure, not the SDK's own `Timeout`.
fn assert_reqwest_deadline(error: &Error) {
    assert!(
        matches!(error, Error::Http(source) if source.is_timeout()),
        "expected Error::Http with is_timeout(), got {error:?}"
    );
    assert!(is_retryable_error(error), "a deadline is a transient fault");
}

#[tokio::test]
async fn a_server_silent_before_its_headers_fails_query_with_a_retryable_http_timeout() {
    let server = StallingServer::start(None).await;
    let options = server.options();

    let started = tokio::time::Instant::now();
    let Err(error) = query("hi", &options).await else {
        panic!("a server that never answers must not yield a stream");
    };

    assert_reqwest_deadline(&error);
    assert!(
        started.elapsed() < Duration::from_secs(10),
        "the one-second deadline should end the request promptly"
    );
}

#[tokio::test]
async fn a_stream_that_stalls_mid_answer_yields_its_text_then_a_retryable_http_timeout() {
    let server = StallingServer::start(Some(text_chunk("partial", None))).await;
    let options = server.options();

    let mut stream = query("hi", &options).await.expect("headers arrive");
    let first = stream
        .next()
        .await
        .expect("an item")
        .expect("the delivered fragment is not an error");
    assert_eq!(first.as_text(), Some("partial"));

    let error = stream
        .next()
        .await
        .expect("the stall is reported in band")
        .expect_err("the deadline expires while the body is quiet");
    assert_reqwest_deadline(&error);
}

#[tokio::test]
async fn a_client_discards_the_partial_turn_when_the_deadline_expires_mid_answer() {
    let server = StallingServer::start(Some(text_chunk("partial", None))).await;
    let mut client = Client::new(server.options()).expect("client builds");

    client.send("hi").await.expect("headers arrive");
    let Some(ContentBlock::Text(text)) = client.receive().await.expect("first fragment") else {
        panic!("the delivered fragment should arrive as a text block");
    };
    assert_eq!(text.text, "partial");

    let error = client
        .receive()
        .await
        .expect_err("the deadline expires while the body is quiet");
    assert_reqwest_deadline(&error);

    // Only the caller's prompt survives; the half answer is not replayed on the next request.
    assert_eq!(client.history().len(), 1);
    assert_eq!(client.history()[0].role, MessageRole::User);
    assert!(
        client
            .receive()
            .await
            .expect("a failed turn is closed")
            .is_none()
    );
}
