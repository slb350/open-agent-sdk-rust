//! Shared request assembly; protocol translation happens in `stream_request`.
use crate::types::{
    AgentOptions, ApiProtocol, ContentBlock, Message, MessageRole, OpenAIContent,
    OpenAIContentPart, OpenAIFunction, OpenAIMessage, OpenAIRequest, OpenAIToolCall,
};

/// The URL a request is posted to: `base_url` followed by the protocol's path.
///
/// `base_url` is documented without a trailing slash, but an endpoint written as
/// `http://localhost:11434/v1/` is an easy slip and would otherwise become `/v1//chat/completions`,
/// which strict servers answer with 404. Trailing slashes are dropped here, at the one place the
/// path is appended; the configured value itself is never rewritten.
pub(super) fn endpoint_url(base_url: &str, protocol: ApiProtocol) -> String {
    format!("{}{}", base_url.trim_end_matches('/'), protocol.path())
}

pub(super) fn build_request(options: &AgentOptions, messages: Vec<OpenAIMessage>) -> OpenAIRequest {
    OpenAIRequest {
        model: options.model().to_string(),
        messages,
        stream: true,
        max_tokens: options.max_tokens(),
        temperature: options.temperature(),
        tools: (!options.tools().is_empty()).then(|| {
            options
                .tools()
                .iter()
                .map(|tool| tool.to_openai_format())
                .collect()
        }),
    }
}

fn initial_messages(options: &AgentOptions, turns: usize) -> Vec<OpenAIMessage> {
    let system = options.system_prompt();
    let mut messages = Vec::with_capacity(turns + usize::from(!system.is_empty()));
    if !system.is_empty() {
        messages.push(message("system", OpenAIContent::Text(system.to_string())));
    }
    messages
}

pub(super) fn prompt_messages(options: &AgentOptions, prompt: &str) -> Vec<OpenAIMessage> {
    let mut messages = initial_messages(options, 1);
    messages.push(message("user", OpenAIContent::Text(prompt.to_string())));
    messages
}

pub(super) fn history_messages(options: &AgentOptions, history: &[Message]) -> Vec<OpenAIMessage> {
    let mut messages = initial_messages(options, history.len());
    for entry in history {
        if let [ContentBlock::Text(only)] = entry.content.as_slice() {
            messages.push(message(
                role_str(&entry.role),
                OpenAIContent::Text(only.text.clone()),
            ));
            continue;
        }
        let mut text = Vec::new();
        let mut tool_calls = Vec::new();
        let mut tool_results = Vec::new();
        let mut has_images = false;
        for block in &entry.content {
            match block {
                ContentBlock::Text(block) => text.push(block.text.as_str()),
                ContentBlock::Image(_) => has_images = true,
                ContentBlock::ToolUse(call) => tool_calls.push(OpenAIToolCall {
                    id: call.id().to_string(),
                    call_type: "function".to_string(),
                    function: OpenAIFunction {
                        name: call.name().to_string(),
                        arguments: call.input().to_string(),
                    },
                }),
                ContentBlock::ToolResult(result) => tool_results.push(OpenAIMessage {
                    tool_call_id: Some(result.tool_use_id().to_string()),
                    ..message("tool", OpenAIContent::Text(result.content().to_string()))
                }),
            }
        }
        if !tool_results.is_empty() {
            messages.extend(tool_results);
        } else if !tool_calls.is_empty() {
            // Tool-only assistant messages retain an explicit empty content field.
            messages.push(OpenAIMessage {
                tool_calls: Some(tool_calls),
                ..message("assistant", OpenAIContent::Text(text.join("\n")))
            });
        } else {
            let role = role_str(&entry.role);
            let content = if has_images {
                OpenAIContent::Parts(
                    entry
                        .content
                        .iter()
                        .filter_map(|block| match block {
                            ContentBlock::Text(text) => Some(OpenAIContentPart::text(&text.text)),
                            ContentBlock::Image(image) => {
                                if log::log_enabled!(log::Level::Debug) {
                                    let url = image.url();
                                    let end = (0..=url.len().min(100))
                                        .rev()
                                        .find(|&i| url.is_char_boundary(i))
                                        .unwrap_or(0);
                                    log::debug!(
                                        "  - Image: {}{} ({} bytes) (detail: {})",
                                        &url[..end],
                                        if end < url.len() { "..." } else { "" },
                                        url.len(),
                                        image.detail()
                                    );
                                }
                                Some(OpenAIContentPart::from_image(image))
                            }
                            ContentBlock::ToolUse(_) | ContentBlock::ToolResult(_) => None,
                        })
                        .collect(),
                )
            } else {
                OpenAIContent::Text(text.join("\n"))
            };
            messages.push(message(role, content));
        }
    }
    messages
}

fn role_str(role: &MessageRole) -> &'static str {
    match role {
        MessageRole::System => "system",
        MessageRole::User => "user",
        MessageRole::Assistant => "assistant",
        MessageRole::Tool => "tool",
    }
}

fn message(role: &str, content: OpenAIContent) -> OpenAIMessage {
    OpenAIMessage {
        role: role.to_string(),
        content: Some(content),
        tool_calls: None,
        tool_call_id: None,
    }
}
