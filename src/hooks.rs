//! Lifecycle hooks for prompts and automatic tool execution.
//!
//! Handlers run in registration order until one returns `Some(HookDecision)`.
//! Return `None` to let later handlers run, including audit handlers.
//!
//! `UserPromptSubmit` runs in [`Client::send`](crate::Client::send) for prompts the caller submits;
//! the empty turn an automatic tool loop appends to continue itself is not a submission and does
//! not reach it. Pre- and
//! post-tool hooks run only during automatic tool execution. Each event owns a
//! structured conversation-history snapshot; post-tool history includes the
//! unmodified result. Handle fallible work inside a hook and choose a decision;
//! hook futures return `Option<HookDecision>`, not `Result`.

use serde_json::Value;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

include!("hooks/events.rs");
include!("hooks/decision.rs");
include!("hooks/handlers.rs");
include!("hooks/registry.rs");

// Observers receive independent snapshots. The last handler can take the original.
async fn dispatch<E: Clone>(handlers: &[HookHandler<E>], event: E) -> Option<HookDecision> {
    let (last, preceding) = handlers.split_last()?;
    for handler in preceding {
        if let Some(decision) = handler(event.clone()).await {
            return Some(decision);
        }
    }
    last(event).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    include!("hooks/tests.rs");
}
