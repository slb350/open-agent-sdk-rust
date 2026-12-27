//! Exercise hook decisions through a complete tool round and its continuation request.

use crate::common::{
    self, DONE, MockResponse, MockServer, sse_frame, sse_server, text_chunk, tool_chunk,
};
use futures::StreamExt;
use open_agent::{
    AgentOptions, Client, ContentBlock, Error, HookDecision, Hooks, Message, StreamEvent,
    ToolResultBlock, ToolUseBlock, query, tool,
};
use serde_json::{Value, json};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

#[tokio::test]
async fn auto_hooks_block_modify_and_transform_results_before_the_continuation() {
    let calls = ["blocked", "calculate", "failing"];
    let body = sse_frame(json!({
        "index": 0,
        "delta": { "tool_calls": calls.iter().enumerate().map(|(index, name)| json!({
            "index": index, "id": name, "type": "function",
            "function": {"name": name, "arguments": "{\"value\":500}"}
        })).collect::<Vec<_>>() },
        "finish_reason": "tool_calls"
    })) + DONE;
    let requests = AtomicUsize::new(0);
    let server = MockServer::start_handler("/v1/chat/completions", move |_| {
        let response = if requests.fetch_add(1, Ordering::SeqCst) == 0 {
            body.clone()
        } else {
            text_chunk("done", Some("stop")) + DONE
        };
        MockResponse::sse(response)
    })
    .await;

    let executed = Arc::new(Mutex::new(Vec::new()));
    let captured_execution = Arc::clone(&executed);
    let observed = Arc::new(Mutex::new(Vec::new()));
    let captured_results = Arc::clone(&observed);
    let hooks = Hooks::new()
        .add_pre_tool_use(move |event| async move {
            // Later calls see the final result from each earlier post-hook.
            let prior = &event.history[2..];
            assert_eq!(
                prior.len(),
                calls
                    .iter()
                    .position(|name| *name == event.tool_name)
                    .unwrap()
            );
            for message in prior {
                assert_eq!(message["content"][0]["content"]["handled"], true);
            }
            (event.tool_name == "blocked").then(|| HookDecision::block("denied"))
        })
        .add_pre_tool_use(|event| async move {
            Some(if event.tool_name == "calculate" {
                HookDecision::modify_input(json!({"value": 100}), "clamped")
            } else {
                HookDecision::continue_()
            })
        })
        .add_pre_tool_use(|_| async { panic!("first decision must stop the pre-hook chain") })
        .add_post_tool_use(move |event| {
            let captured_results = Arc::clone(&captured_results);
            async move {
                let (pending, prior) = event.history.split_last().unwrap();
                assert_eq!(pending["content"][0]["tool_use_id"], event.tool_use_id);
                assert_eq!(pending["content"][0]["content"], event.tool_result);
                let mut results = captured_results.lock().unwrap();
                assert_eq!(prior.len(), 2 + results.len());
                results.push((event.tool_name, event.tool_input, event.tool_result.clone()));
                let mut result = event.tool_result;
                result["handled"] = json!(true);
                Some(HookDecision::modify_input(result, "annotated"))
            }
        })
        .add_post_tool_use(|_| async { panic!("first decision must stop the post-hook chain") });
    let options = AgentOptions::builder()
        .model("m")
        .base_url(format!("{}/v1", server.uri()))
        .tool(
            tool("blocked", "Must be blocked").build(|_| async { panic!("blocked tool executed") }),
        )
        .tool(
            tool("calculate", "Double a value")
                .param("value", "number")
                .build(move |input| {
                    let captured_execution = Arc::clone(&captured_execution);
                    async move {
                        captured_execution.lock().unwrap().push(input.clone());
                        Ok(json!({"result": input["value"].as_i64().unwrap() * 2}))
                    }
                }),
        )
        .tool(
            tool("failing", "Report a failure")
                .build(|_| async { Err(Error::tool("expected failure")) }),
        )
        .hooks(hooks)
        .auto_execute_tools(true)
        .build()
        .unwrap();
    let mut client = Client::new(options).unwrap();
    client.send("run the tools").await.unwrap();
    let mut output = Vec::new();
    while let Some(block) = client.receive().await.unwrap() {
        output.push(block);
    }
    assert_eq!(common::text_of(&output), "done");
    assert!(
        output
            .iter()
            .all(|block| matches!(block, ContentBlock::Text(_)))
    );
    assert_eq!(*executed.lock().unwrap(), vec![json!({"value": 100})]);

    let expected_results = {
        let observed = observed.lock().unwrap();
        assert_eq!(
            observed
                .iter()
                .map(|(name, _, _)| name.as_str())
                .collect::<Vec<_>>(),
            calls
        );
        assert_eq!(observed[0].1, json!({"value": 500}));
        assert_eq!(observed[0].2["reason"], "denied");
        assert_eq!(observed[1].1, json!({"value": 100}));
        assert_eq!(observed[1].2, json!({"result": 200}));
        assert!(
            observed[2].2["error"]
                .as_str()
                .unwrap()
                .contains("expected failure")
        );
        observed
            .iter()
            .map(|(_, _, original)| {
                let mut expected = original.clone();
                expected["handled"] = json!(true);
                expected
            })
            .collect::<Vec<_>>()
    };

    let requests = server.received_requests();
    assert_eq!(requests.len(), 2);
    let continuation: Value = requests[1].body_json().unwrap();
    assert_eq!(continuation["tools"].as_array().unwrap().len(), 3);
    assert_eq!(continuation["tools"][1]["function"]["name"], "calculate");
    let results: Vec<_> = continuation["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|message| message["role"] == "tool")
        .collect();
    assert_eq!(results.len(), 3);
    for ((message, name), expected) in results.iter().zip(calls).zip(expected_results) {
        assert_eq!(message["tool_call_id"], name);
        let result: Value = serde_json::from_str(message["content"].as_str().unwrap()).unwrap();
        assert_eq!(result, expected);
    }
}

#[tokio::test]
async fn manual_receive_leaves_tool_execution_to_the_caller_and_skips_tool_hooks() {
    let server = sse_server(tool_chunk("call-1", "double", r#"{"value":21}"#) + DONE).await;
    let hooks = Hooks::new()
        .add_pre_tool_use(|_| async { panic!("manual receive invoked a pre-tool hook") })
        .add_post_tool_use(|_| async { panic!("manual receive invoked a post-tool hook") });
    let options = AgentOptions::builder()
        .model("m")
        .base_url(format!("{}/v1", server.uri()))
        .hooks(hooks)
        .tool(tool("double", "Double a value").build(|input| async move {
            Ok(json!({"result": input["value"].as_i64().unwrap() * 2}))
        }))
        .build()
        .unwrap();
    let mut client = Client::new(options).unwrap();
    client.send("double 21").await.unwrap();
    let Some(ContentBlock::ToolUse(call)) = client.receive().await.unwrap() else {
        panic!("expected a manual tool call");
    };
    assert_eq!(call.id(), "call-1");
    assert!(client.receive().await.unwrap().is_none());
    let result = client
        .get_tool(call.name())
        .unwrap()
        .execute(call.input().clone())
        .await
        .unwrap();
    assert_eq!(result, json!({"result": 42}));
}

// One tool call followed by a continuation with the requested final response.
async fn double_client(hooks: Hooks, reply: String) -> (MockServer, Client) {
    let requests = AtomicUsize::new(0);
    let server = MockServer::start_handler("/v1/chat/completions", move |_| {
        let response = if requests.fetch_add(1, Ordering::SeqCst) == 0 {
            tool_chunk("call-1", "double", r#"{"value":21}"#) + DONE
        } else {
            reply.clone() + DONE
        };
        MockResponse::sse(response)
    })
    .await;

    let options = AgentOptions::builder()
        .model("m")
        .base_url(format!("{}/v1", server.uri()))
        .tool(tool("double", "Double a value").build(|input| async move {
            Ok(json!({"result": input["value"].as_i64().unwrap() * 2}))
        }))
        .hooks(hooks)
        .auto_execute_tools(true)
        .build()
        .unwrap();
    (server, Client::new(options).unwrap())
}

#[tokio::test]
async fn tool_hooks_receive_structured_history_at_each_lifecycle_stage() {
    let expected = [
        Message::user("double 21"),
        Message::assistant(vec![ContentBlock::ToolUse(ToolUseBlock::new(
            "call-1",
            "double",
            json!({"value": 21}),
        ))]),
        Message::user_with_blocks(vec![ContentBlock::ToolResult(ToolResultBlock::new(
            "call-1",
            json!({"result": 42}),
        ))]),
    ]
    .map(|message| serde_json::to_value(message).unwrap());

    for (pre, post) in [(true, false), (false, true), (true, true)] {
        let mut hooks = Hooks::new();
        let captured = Arc::new(Mutex::new(Vec::new()));
        if pre {
            let history = Arc::clone(&captured);
            hooks = hooks.add_pre_tool_use(move |event| {
                history.lock().unwrap().push(event.history);
                async { Some(HookDecision::continue_()) }
            });
        }
        if post {
            let history = Arc::clone(&captured);
            hooks = hooks.add_post_tool_use(move |event| {
                history.lock().unwrap().push(event.history);
                async { None }
            });
        }
        let (server, mut client) = double_client(hooks, String::new()).await;
        client.send("double 21").await.unwrap();
        assert!(client.receive().await.unwrap().is_none());
        assert_eq!(server.received_requests().len(), 2);
        let histories = captured.lock().unwrap();
        assert_eq!(histories.len(), usize::from(pre) + usize::from(post));
        if pre {
            assert_eq!(histories[0], expected[..2]);
        }
        if post {
            assert_eq!(histories.last().unwrap(), &expected);
        }
    }
}

#[tokio::test]
async fn auto_continuation_is_not_a_user_prompt_submission() {
    // The hook records each prompt it sees and rewrites it, so a continuation that reaches it
    // is visible both in the record and in the request the server receives.
    let submitted = Arc::new(Mutex::new(Vec::new()));
    let captured = Arc::clone(&submitted);
    let hooks = Hooks::new().add_user_prompt_submit(move |event| {
        let captured = Arc::clone(&captured);
        async move {
            captured.lock().unwrap().push(event.prompt.clone());
            Some(HookDecision::modify_prompt(
                format!("{} [audited]", event.prompt),
                "audit",
            ))
        }
    });
    let (server, mut client) = double_client(hooks, text_chunk("done", Some("stop"))).await;
    client.send("double 21").await.unwrap();
    assert_eq!(common::drain_text(&mut client).await, "done");
    assert_eq!(*submitted.lock().unwrap(), vec!["double 21".to_string()]);
    let requests = server.received_requests();
    assert_eq!(requests.len(), 2);
    let continuation: Value = requests[1].body_json().unwrap();
    let user_turns: Vec<_> = continuation["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|message| message["role"] == "user")
        .map(|message| message["content"].as_str().unwrap())
        .collect();
    assert_eq!(user_turns, ["double 21 [audited]", ""]);
}

#[tokio::test]
async fn auto_continuation_proceeds_when_a_hook_blocks_empty_prompts() {
    let hooks = Hooks::new().add_user_prompt_submit(|event| async move {
        event
            .prompt
            .trim()
            .is_empty()
            .then(|| HookDecision::block("empty prompts are not allowed"))
    });
    let (_server, mut client) = double_client(hooks, text_chunk("done", Some("stop"))).await;
    client.send("double 21").await.unwrap();
    assert_eq!(common::drain_text(&mut client).await, "done");

    // A caller who submits an empty prompt is still subject to the hook.
    let error = client.send("").await.expect_err("the hook blocks it");
    assert!(error.to_string().contains("empty prompts are not allowed"));
}

#[tokio::test]
async fn query_runs_no_hooks_and_sends_the_prompt_unmodified() {
    // The reply carries text and a tool call, and the tool is registered with automatic
    // execution on, so each hook kind would have had its trigger had query() run hooks.
    let server = sse_server(
        text_chunk("pong", None)
            + &tool_chunk("call-1", "double", r#"{"value":21}"#)
            + &text_chunk("", Some("tool_calls"))
            + DONE,
    )
    .await;
    let hooks = Hooks::new()
        .add_user_prompt_submit(|_| async { panic!("query invoked a user-prompt hook") })
        .add_pre_tool_use(|_| async { panic!("query invoked a pre-tool hook") })
        .add_post_tool_use(|_| async { panic!("query invoked a post-tool hook") });
    let options = AgentOptions::builder()
        .model("m")
        .base_url(format!("{}/v1", server.uri()))
        .hooks(hooks)
        .auto_execute_tools(true)
        .tool(tool("double", "Double a value").build(|_| async { panic!("query executed a tool") }))
        .build()
        .unwrap();

    let mut stream = query("ping", &options).await.unwrap();
    let mut text = String::new();
    let mut calls = Vec::new();
    while let Some(event) = stream.next().await {
        match event.unwrap() {
            StreamEvent::Block(ContentBlock::Text(block)) => text.push_str(&block.text),
            StreamEvent::Block(ContentBlock::ToolUse(call)) => calls.push(call),
            _ => {}
        }
    }

    assert_eq!(text, "pong");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id(), "call-1");
    assert_eq!(calls[0].input(), &json!({"value": 21}));
    let requests = server.received_requests();
    assert_eq!(requests.len(), 1, "query() sends no continuation");
    let body: Value = requests[0].body_json().unwrap();
    assert_eq!(body["messages"].as_array().unwrap().len(), 1);
    assert_eq!(body["messages"][0]["content"], "ping");
}
