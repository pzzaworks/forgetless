//! MCP server integration tests.
//!
//! Each test starts the real `forgetless-mcp` binary and speaks newline-delimited
//! JSON-RPC to it over stdio, both the per-request 2026-07-28 protocol and the
//! older `initialize` handshake.
//!
//! Run with: cargo test --features mcp --test mcp_test

#![cfg(feature = "mcp")]

use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::{Duration, Instant};

const RESPONSE_TIMEOUT: Duration = Duration::from_secs(60);

const MODERN: &str = "2026-07-28";
const LEGACY: &str = "2025-11-25";

/// A fresh directory under the system temp dir, removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("forgetless-mcp-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A running server, killed when the test ends (pass or panic).
struct Mcp {
    process: Child,
    stdin: ChildStdin,
    lines: Receiver<String>,
}

impl Drop for Mcp {
    fn drop(&mut self) {
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
}

impl Mcp {
    fn start(root: &Path) -> Self {
        let mut process = Command::new(env!("CARGO_BIN_EXE_forgetless-mcp"))
            .arg("--root")
            .arg(root)
            .current_dir(root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("failed to start forgetless-mcp");
        let stdin = process.stdin.take().unwrap();
        let stdout = process.stdout.take().unwrap();

        // Read stdout on a thread so a silent server fails the test instead of hanging it.
        let (sender, lines) = mpsc::channel();
        thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                match line {
                    Ok(line) => {
                        if sender.send(line).is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        });
        Self {
            process,
            stdin,
            lines,
        }
    }

    fn send(&mut self, message: Value) {
        writeln!(self.stdin, "{message}").unwrap();
        self.stdin.flush().unwrap();
    }

    /// Send a request and wait for the response with the same id, skipping
    /// any notifications in between.
    fn request(&mut self, id: u64, method: &str, params: Value) -> Value {
        self.send(json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}));
        let deadline = Instant::now() + RESPONSE_TIMEOUT;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            let line = self
                .lines
                .recv_timeout(remaining)
                .unwrap_or_else(|_| panic!("no response to {method} within {RESPONSE_TIMEOUT:?}"));
            let message: Value = serde_json::from_str(&line)
                .unwrap_or_else(|e| panic!("stdout line is not JSON ({e}): {line}"));
            if message.get("id") == Some(&json!(id)) {
                return message;
            }
        }
    }
}

/// Per-request metadata required by the 2026-07-28 protocol.
fn modern_meta(version: &str) -> Value {
    json!({
        "io.modelcontextprotocol/protocolVersion": version,
        "io.modelcontextprotocol/clientInfo": {"name": "forgetless-tests", "version": "0.0.0"},
        "io.modelcontextprotocol/clientCapabilities": {}
    })
}

fn call_tool(mcp: &mut Mcp, id: u64, name: &str, arguments: Value) -> Value {
    let response = mcp.request(
        id,
        "tools/call",
        json!({"name": name, "arguments": arguments, "_meta": modern_meta(MODERN)}),
    );
    response
        .get("result")
        .cloned()
        .unwrap_or_else(|| panic!("tools/call {name} failed: {response}"))
}

fn tool_names(result: &Value) -> Vec<String> {
    let mut names: Vec<String> = result["tools"]
        .as_array()
        .expect("tools/list result has no tools array")
        .iter()
        .map(|tool| tool["name"].as_str().unwrap().to_string())
        .collect();
    names.sort();
    names
}

#[test]
fn discover_reports_versions_and_identity() {
    let root = TempDir::new("discover");
    let mut mcp = Mcp::start(&root.0);

    let response = mcp.request(1, "server/discover", json!({"_meta": modern_meta(MODERN)}));
    let result = &response["result"];
    let versions = result["supportedVersions"]
        .as_array()
        .expect("no supportedVersions");
    assert!(versions.contains(&json!(MODERN)), "{response}");
    assert!(versions.contains(&json!(LEGACY)), "{response}");
    assert!(result["capabilities"].get("tools").is_some(), "{response}");
    assert_eq!(
        result["_meta"]["io.modelcontextprotocol/serverInfo"]["name"], "forgetless",
        "{response}"
    );
}

#[test]
fn modern_client_lists_tools() {
    let root = TempDir::new("list");
    let mut mcp = Mcp::start(&root.0);

    let response = mcp.request(1, "tools/list", json!({"_meta": modern_meta(MODERN)}));
    let result = &response["result"];
    assert_eq!(result["resultType"], "complete", "{response}");
    assert_eq!(tool_names(result), ["count_tokens", "optimize_context"]);
}

#[test]
fn unsupported_version_is_rejected_with_the_supported_list() {
    let root = TempDir::new("version");
    let mut mcp = Mcp::start(&root.0);

    let response = mcp.request(1, "tools/list", json!({"_meta": modern_meta("1900-01-01")}));
    assert_eq!(response["error"]["code"], -32022, "{response}");
    let supported = response["error"]["data"]["supported"]
        .as_array()
        .expect("error data has no supported list");
    assert!(supported.contains(&json!(MODERN)), "{response}");
}

#[test]
fn count_tokens_uses_cl100k() {
    let root = TempDir::new("count");
    let mut mcp = Mcp::start(&root.0);

    // "hello world" is two cl100k_base tokens.
    let result = call_tool(&mut mcp, 1, "count_tokens", json!({"text": "hello world"}));
    assert_eq!(result["structuredContent"]["tokens"], 2, "{result}");
    assert_ne!(result["isError"], true, "{result}");
}

#[test]
fn optimize_context_reads_text_and_files_in_the_root() {
    let root = TempDir::new("optimize");
    std::fs::write(
        root.0.join("notes.md"),
        "# Release notes\n\nThe exporter now writes UTF-8 by default.",
    )
    .unwrap();
    let mut mcp = Mcp::start(&root.0);

    let result = call_tool(
        &mut mcp,
        1,
        "optimize_context",
        json!({
            "max_tokens": 1000,
            "query": "What changed in the exporter?",
            "contents": [{"content": "You are a release-notes assistant.", "priority": "critical"}],
            "files": [{"path": "notes.md", "priority": "high"}]
        }),
    );
    assert_ne!(result["isError"], true, "{result}");
    let output = &result["structuredContent"];
    let content = output["content"].as_str().expect("no content");
    assert!(content.contains("release-notes assistant"), "{content}");
    assert!(content.contains("UTF-8 by default"), "{content}");
    assert!(output["stats"]["output_tokens"].as_u64().unwrap() <= 1000);
    assert_eq!(
        output["stats"]["chunks_selected"],
        output["stats"]["chunks_processed"]
    );
}

#[test]
fn optimize_context_refuses_files_outside_the_root() {
    let outer = TempDir::new("outside");
    let root = outer.0.join("root");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(outer.0.join("secret.txt"), "do not read").unwrap();
    let mut mcp = Mcp::start(&root);

    let result = call_tool(
        &mut mcp,
        1,
        "optimize_context",
        json!({"files": [{"path": "../secret.txt"}]}),
    );
    assert_eq!(result["isError"], true, "{result}");
    let text = result["content"][0]["text"].as_str().unwrap_or_default();
    assert!(text.contains("outside the allowed roots"), "{result}");
    assert!(!text.contains("do not read"), "{result}");
}

#[test]
fn legacy_client_completes_the_initialize_handshake() {
    let root = TempDir::new("legacy");
    let mut mcp = Mcp::start(&root.0);

    let response = mcp.request(
        1,
        "initialize",
        json!({
            "protocolVersion": LEGACY,
            "capabilities": {},
            "clientInfo": {"name": "forgetless-tests", "version": "0.0.0"}
        }),
    );
    let result = &response["result"];
    assert_eq!(result["protocolVersion"], LEGACY, "{response}");
    assert_eq!(result["serverInfo"]["name"], "forgetless", "{response}");
    assert!(result["instructions"].as_str().is_some(), "{response}");

    mcp.send(json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
    let response = mcp.request(2, "tools/list", json!({}));
    assert_eq!(
        tool_names(&response["result"]),
        ["count_tokens", "optimize_context"]
    );

    let response = mcp.request(
        3,
        "tools/call",
        json!({"name": "count_tokens", "arguments": {"text": "hello world"}}),
    );
    assert_eq!(
        response["result"]["structuredContent"]["tokens"], 2,
        "{response}"
    );
}
