impl Client {
    async fn receive_one(&mut self) -> Result<Option<ContentBlock>> {
        loop {
            if self.interrupted.load(Ordering::SeqCst) {
                return Ok(None);
            }
            let Some(stream) = &mut self.current_stream else {
                return Ok(None);
            };

            let event = stream.next().await;
            if self.interrupted.load(Ordering::SeqCst) {
                return Ok(None);
            }
            match event {
                Some(Ok(StreamEvent::Block(block))) => return Ok(Some(block)),
                Some(Ok(StreamEvent::Reasoning(reasoning))) => {
                    if self.last_reasoning.is_empty() {
                        self.last_reasoning = reasoning;
                    } else {
                        self.last_reasoning.push_str(&reasoning);
                    }
                }
                Some(Ok(StreamEvent::Finish(reason))) => {
                    self.last_finish_reason = Some(reason);
                }
                Some(Err(e)) => {
                    self.discard_pending_output();
                    return Err(e);
                }
                None => {
                    self.current_stream = None;
                    return Ok(None);
                }
            }
        }
    }

    // Auto mode needs the whole generation before deciding whether to execute tools.
    async fn collect_all_blocks(&mut self) -> Result<Vec<ContentBlock>> {
        let mut blocks = Vec::new();

        while let Some(block) = self.receive_one().await? {
            blocks.push(block);
        }
        if self.interrupted.load(Ordering::SeqCst) {
            self.discard_pending_output();
            Ok(Vec::new())
        } else {
            Ok(blocks)
        }
    }

    async fn execute_tool_internal(
        &self,
        tool_name: &str,
        input: serde_json::Value,
    ) -> Result<serde_json::Value> {
        let tool = self
            .get_tool(tool_name)
            .ok_or_else(|| Error::tool(format!("Tool '{}' not found", tool_name)))?;

        tool.execute(input).await
    }

    async fn run_tool_call(
        &self,
        call: crate::ToolUseBlock,
        snapshot: &mut Option<Vec<serde_json::Value>>,
        last_call: bool,
    ) -> Result<Message> {
        use crate::hooks::{PostToolUseEvent, PreToolUseEvent};
        use serde_json::json;

        let (id, name, mut input) = call.into_parts();
        let result_message = |value| {
            Message::user_with_blocks(vec![ContentBlock::ToolResult(crate::ToolResultBlock::new(
                &id, value,
            ))])
        };
        let cancelled = || result_message(json!({"error": "Tool execution cancelled"}));
        if self.interrupted.load(Ordering::SeqCst) {
            return Ok(cancelled());
        }

        let hooks = self.options.hooks();
        let has_post = !hooks.post_tool_use.is_empty();
        // Only the final event can consume this round's history. Earlier hooks
        // must receive independent snapshots, including all preceding results.
        let mut event_history = |last_phase: bool| {
            if last_call && last_phase {
                snapshot.take()
            } else {
                snapshot.clone()
            }
            .expect("tool hooks require a history snapshot")
        };

        let mut blocked = None;
        if !hooks.pre_tool_use.is_empty() {
            let event = PreToolUseEvent::new(
                name.clone(),
                input.clone(),
                id.clone(),
                event_history(!has_post),
            );
            if let Some(decision) = hooks.execute_pre_tool_use(event).await {
                if !decision.continue_execution() {
                    blocked = Some(decision);
                } else if let Some(modified) = decision.into_modified_input() {
                    input = modified;
                }
            }
        }

        // A pre-hook can cancel before any tool side effects.
        if self.interrupted.load(Ordering::SeqCst) {
            return Ok(cancelled());
        }
        let result = if let Some(decision) = blocked {
            json!({
                "error": "Tool execution blocked by hook",
                "reason": decision.reason().unwrap_or("No reason provided"),
                "tool": name, "id": id
            })
        } else {
            // Only an executed call with a post-hook needs two owners of the input.
            let arguments = if has_post {
                input.clone()
            } else {
                input.take()
            };
            self.execute_tool_internal(&name, arguments)
                .await
                .unwrap_or_else(|e| json!({"error": e.to_string(), "tool": name, "id": id}))
        };

        if !has_post || self.interrupted.load(Ordering::SeqCst) {
            return Ok(result_message(result));
        }
        let pending = result_message(result.clone());
        let mut history = event_history(true);
        history.push(serialize_history_message(&pending)?);
        let event = PostToolUseEvent::new(name, input, id.clone(), result, history);
        let replacement = hooks
            .execute_post_tool_use(event)
            .await
            .and_then(crate::HookDecision::into_modified_input);
        Ok(replacement.map_or(pending, result_message))
    }

    async fn auto_execute_loop(&mut self) -> Result<Vec<ContentBlock>> {
        let mut iteration = 0;
        let max_iterations = self.options.max_tool_iterations();

        loop {
            let blocks = self.collect_all_blocks().await?;

            if blocks.is_empty() {
                return Ok(Vec::new());
            }

            let last_call = blocks
                .iter()
                .rposition(|block| matches!(block, ContentBlock::ToolUse(_)));
            if last_call.is_none() || iteration == max_iterations {
                if last_call.is_some() {
                    self.last_finish_reason = Some(FinishReason::MaxToolIterations);
                }
                let text_blocks: Vec<_> = blocks
                    .into_iter()
                    .filter(|block| matches!(block, ContentBlock::Text(_)))
                    .collect();
                if !text_blocks.is_empty() {
                    self.push_assistant(&text_blocks);
                }
                return Ok(text_blocks);
            }
            iteration += 1;
            self.push_assistant(&blocks);
            let has_pre_hooks = !self.options.hooks().pre_tool_use.is_empty();
            let has_post_hooks = !self.options.hooks().post_tool_use.is_empty();
            let mut running_snapshot = if has_pre_hooks || has_post_hooks {
                Some(serialize_history_snapshot(&self.history)?)
            } else {
                None
            };
            for (index, block) in blocks.into_iter().enumerate() {
                let ContentBlock::ToolUse(call) = block else {
                    continue;
                };
                let result = self
                    .run_tool_call(call, &mut running_snapshot, Some(index) == last_call)
                    .await?;
                if let Some(snapshot) = &mut running_snapshot {
                    snapshot.push(serialize_history_message(&result)?);
                }
                self.history.push(result);
            }

            // Every call retains a result, including skipped calls, so a later explicit
            // request can replay valid history. Cancellation must not start a continuation.
            if self.interrupted.load(Ordering::SeqCst) {
                return Ok(Vec::new());
            }
            // The continuation resets per-stream observations; reasoning spans all tool rounds.
            let carried_reasoning = std::mem::take(&mut self.last_reasoning);
            self.continue_after_tools().await?;
            self.last_reasoning = carried_reasoning;
        }
    }
}
