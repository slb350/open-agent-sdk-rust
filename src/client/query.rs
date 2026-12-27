/// A stream of content, optional reasoning, and one final finish event.
pub type EventStream = Pin<Box<dyn Stream<Item = Result<StreamEvent>> + Send>>;

/// Starts a single-turn streaming query using the configured protocol.
///
/// Does not execute tools or lifecycle hooks. For conversation history and
/// automatic tool execution, use [`Client`].
pub async fn query(prompt: &str, options: &AgentOptions) -> Result<EventStream> {
    let client = model_http_client_builder(options)
        .build()
        .map_err(Error::Http)?;

    let messages = request::prompt_messages(options, prompt);
    let request = request::build_request(options, messages);

    stream_request(&client, options, &request).await
}
