//! Forgetless MCP server (stdio)
//!
//! Run with: cargo run --features mcp --bin forgetless-mcp -- [--root <dir>]...
//!
//! Speaks the Model Context Protocol over stdin and stdout through the official
//! Rust SDK, which serves both the per-request 2026-07-28 protocol and clients
//! that still open with the `initialize` handshake.
//!
//! Tools:
//! - `optimize_context`: fit text and local files into a token budget
//! - `count_tokens`: count tokens with the crate's default tokenizer (cl100k_base)
//!
//! Files are read only from the allowed roots: every `--root` directory, or the
//! current directory when none is given. Relative paths resolve against the
//! first root.

use forgetless::{Config, FileWithPriority, Forgetless, TokenCounter, WithPriority};
use rmcp::{
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::{Implementation, ServerCapabilities, ServerConfig},
    schemars::{self, JsonSchema},
    tool, tool_handler, tool_router,
    transport::stdio,
    Json, ServerHandler, ServiceExt,
};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Default budget, the same as the HTTP server's `max_tokens` default.
const DEFAULT_MAX_TOKENS: usize = 128_000;

/// Most files one `optimize_context` call may name.
const MAX_FILES: usize = 1_000;

/// Largest file `optimize_context` will read, matching the HTTP server's upload limit.
const MAX_FILE_BYTES: u64 = 50 * 1024 * 1024;

const INSTRUCTIONS: &str = "Forgetless ranks, chunks and compresses prompts, files, PDFs, images and code into a context block that fits a token budget. Call optimize_context with the text and file paths to fit, a max_tokens budget and, when there is one, the question the context should answer. Mark text that must survive as critical. Use count_tokens to measure text first.";

#[derive(Debug, Clone, Copy, Default, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
enum PriorityLevel {
    /// Always kept, even past the budget.
    Critical,
    High,
    #[default]
    Medium,
    Low,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct ContentItem {
    /// Text to include, such as a system prompt, conversation or document.
    content: String,
    /// How important this text is. Defaults to medium.
    #[serde(default)]
    priority: PriorityLevel,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct FileItem {
    /// Path of a local file (text, code, Markdown, PDF or image) inside an allowed root.
    /// Relative paths resolve against the first allowed root.
    path: String,
    /// How important this file is. Defaults to medium.
    #[serde(default)]
    priority: PriorityLevel,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct OptimizeRequest {
    /// Token budget for the returned context (cl100k_base tokens). Defaults to 128000.
    #[serde(default)]
    max_tokens: Option<usize>,
    /// The question or task the context should serve. Chunks relevant to it rank higher.
    #[serde(default)]
    query: Option<String>,
    /// Text inputs.
    #[serde(default)]
    contents: Vec<ContentItem>,
    /// Local files to read.
    #[serde(default)]
    files: Vec<FileItem>,
}

#[derive(Debug, Serialize, JsonSchema)]
struct OptimizeStats {
    input_tokens: usize,
    output_tokens: usize,
    chunks_processed: usize,
    chunks_selected: usize,
    processing_time_ms: u64,
}

/// The same shape as the HTTP server's response.
#[derive(Debug, Serialize, JsonSchema)]
struct OptimizeResponse {
    /// The optimized context, grouped by source.
    content: String,
    total_tokens: usize,
    compression_ratio: f32,
    stats: OptimizeStats,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct CountRequest {
    /// Text to count.
    text: String,
}

#[derive(Debug, Serialize, JsonSchema)]
struct CountResponse {
    /// Tokens in the text, counted with cl100k_base.
    tokens: usize,
}

/// Directories the server may read files from, canonicalized at startup.
#[derive(Debug, Clone)]
struct AllowedRoots(Arc<Vec<PathBuf>>);

impl AllowedRoots {
    fn new(dirs: &[PathBuf]) -> Result<Self, String> {
        if dirs.is_empty() {
            return Err("at least one root directory is required".to_string());
        }
        let roots = dirs
            .iter()
            .map(|dir| {
                let root = dir
                    .canonicalize()
                    .map_err(|e| format!("root {} is not usable: {e}", dir.display()))?;
                if root.is_dir() {
                    Ok(root)
                } else {
                    Err(format!("root {} is not a directory", dir.display()))
                }
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Self(Arc::new(roots)))
    }

    /// Resolve a requested path to a regular file inside one of the roots.
    /// Canonicalizing first means `..` segments and symlinks cannot leave the roots.
    fn resolve(&self, requested: &str) -> Result<PathBuf, String> {
        let path = Path::new(requested);
        let candidate = if path.is_absolute() {
            path.to_path_buf()
        } else {
            self.0[0].join(path)
        };
        let resolved = candidate
            .canonicalize()
            .map_err(|e| format!("cannot open {requested}: {e}"))?;
        if !self.0.iter().any(|root| resolved.starts_with(root)) {
            return Err(format!("{requested} is outside the allowed roots"));
        }
        let metadata =
            std::fs::metadata(&resolved).map_err(|e| format!("cannot open {requested}: {e}"))?;
        if !metadata.is_file() {
            return Err(format!("{requested} is not a regular file"));
        }
        if metadata.len() > MAX_FILE_BYTES {
            return Err(format!(
                "{requested} is larger than the {} MiB limit",
                MAX_FILE_BYTES / (1024 * 1024)
            ));
        }
        Ok(resolved)
    }
}

#[derive(Clone)]
struct ForgetlessMcp {
    roots: AllowedRoots,
    tool_router: ToolRouter<Self>,
}

#[tool_router]
impl ForgetlessMcp {
    fn new(roots: AllowedRoots) -> Self {
        Self {
            roots,
            tool_router: Self::tool_router(),
        }
    }

    #[tool(
        description = "Fit text and local files (text, code, Markdown, PDF, images) into a token budget. Ranks chunks by priority and relevance to the query and returns the best ones, verbatim, grouped by source."
    )]
    async fn optimize_context(
        &self,
        Parameters(request): Parameters<OptimizeRequest>,
    ) -> Result<Json<OptimizeResponse>, String> {
        let start = Instant::now();
        let max_tokens = request.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS);
        if max_tokens == 0 {
            return Err("max_tokens must be at least 1".to_string());
        }
        if request.contents.is_empty() && request.files.is_empty() {
            return Err("give at least one item in contents or files".to_string());
        }
        if request.files.len() > MAX_FILES {
            return Err(format!("at most {MAX_FILES} files per call"));
        }

        // Resolve every path before doing any work, so one bad path fails the call cleanly.
        let files = request
            .files
            .iter()
            .map(|file| Ok((self.roots.resolve(&file.path)?, file.priority)))
            .collect::<Result<Vec<_>, String>>()?;

        let mut builder = Forgetless::new().config(Config::default().context_limit(max_tokens));
        if let Some(query) = request.query {
            builder = builder.query(query);
        }
        for item in request.contents {
            builder = builder.add(match item.priority {
                PriorityLevel::Critical => WithPriority::critical(item.content),
                PriorityLevel::High => WithPriority::high(item.content),
                PriorityLevel::Medium => WithPriority::medium(item.content),
                PriorityLevel::Low => WithPriority::low(item.content),
            });
        }
        for (path, priority) in files {
            builder = builder.add_file(match priority {
                PriorityLevel::Critical => FileWithPriority::critical(path),
                PriorityLevel::High => FileWithPriority::high(path),
                PriorityLevel::Medium => FileWithPriority::medium(path),
                PriorityLevel::Low => FileWithPriority::low(path),
            });
        }

        let result = builder.run().await.map_err(|e| e.to_string())?;
        let compression_ratio = result.compression_ratio();
        Ok(Json(OptimizeResponse {
            content: result.content,
            total_tokens: result.total_tokens,
            compression_ratio,
            stats: OptimizeStats {
                input_tokens: result.stats.input_tokens,
                output_tokens: result.stats.output_tokens,
                chunks_processed: result.stats.chunks_processed,
                chunks_selected: result.stats.chunks_selected,
                processing_time_ms: start.elapsed().as_millis() as u64,
            },
        }))
    }

    #[tool(
        description = "Count the tokens in a text with cl100k_base, the tokenizer Forgetless budgets with."
    )]
    async fn count_tokens(
        &self,
        Parameters(request): Parameters<CountRequest>,
    ) -> Json<CountResponse> {
        Json(CountResponse {
            tokens: TokenCounter::default().count(&request.text),
        })
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for ForgetlessMcp {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new("forgetless", env!("CARGO_PKG_VERSION")))
            .with_instructions(INSTRUCTIONS)
    }
}

/// Parse `--root <dir>` (repeatable). Anything else is an error.
fn parse_roots(args: impl IntoIterator<Item = String>) -> Result<Vec<PathBuf>, String> {
    let mut roots = Vec::new();
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--root" => {
                let dir = args.next().ok_or("--root needs a directory")?;
                roots.push(PathBuf::from(dir));
            }
            "-h" | "--help" => {
                return Err("usage: forgetless-mcp [--root <dir>]...".to_string());
            }
            other => {
                return Err(format!(
                    "unknown argument {other:?}; usage: forgetless-mcp [--root <dir>]..."
                ))
            }
        }
    }
    Ok(roots)
}

#[tokio::main]
async fn main() {
    // Stdout carries the protocol, so every diagnostic goes to stderr.
    let mut dirs = parse_roots(std::env::args().skip(1)).unwrap_or_else(|message| {
        eprintln!("{message}");
        std::process::exit(2);
    });
    if dirs.is_empty() {
        dirs.push(std::env::current_dir().unwrap_or_else(|e| {
            eprintln!("cannot read the current directory: {e}");
            std::process::exit(2);
        }));
    }
    let roots = AllowedRoots::new(&dirs).unwrap_or_else(|message| {
        eprintln!("{message}");
        std::process::exit(2);
    });

    let service = ForgetlessMcp::new(roots)
        .serve(stdio())
        .await
        .unwrap_or_else(|e| {
            eprintln!("forgetless-mcp failed to start: {e}");
            std::process::exit(1);
        });
    if let Err(e) = service.waiting().await {
        eprintln!("forgetless-mcp stopped: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh directory under the system temp dir, removed on drop.
    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self {
            let dir =
                std::env::temp_dir().join(format!("forgetless-mcp-{name}-{}", std::process::id()));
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

    #[test]
    fn resolves_files_inside_the_root() {
        let root = TempDir::new("inside");
        std::fs::write(root.0.join("notes.md"), "# Notes").unwrap();
        let roots = AllowedRoots::new(std::slice::from_ref(&root.0)).unwrap();

        let relative = roots.resolve("notes.md").unwrap();
        let absolute = roots
            .resolve(root.0.join("notes.md").to_str().unwrap())
            .unwrap();
        assert_eq!(relative, absolute);
        assert!(relative.ends_with("notes.md"));
    }

    #[test]
    fn rejects_paths_that_leave_the_root() {
        let outer = TempDir::new("outer");
        let root = outer.0.join("root");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(outer.0.join("secret.txt"), "secret").unwrap();
        let roots = AllowedRoots::new(&[root]).unwrap();

        let error = roots.resolve("../secret.txt").unwrap_err();
        assert!(error.contains("outside the allowed roots"), "{error}");
        let absolute = outer.0.join("secret.txt");
        let error = roots.resolve(absolute.to_str().unwrap()).unwrap_err();
        assert!(error.contains("outside the allowed roots"), "{error}");
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlinks_that_point_outside_the_root() {
        let outer = TempDir::new("symlink");
        let root = outer.0.join("root");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(outer.0.join("secret.txt"), "secret").unwrap();
        std::os::unix::fs::symlink(outer.0.join("secret.txt"), root.join("link.txt")).unwrap();
        let roots = AllowedRoots::new(&[root]).unwrap();

        let error = roots.resolve("link.txt").unwrap_err();
        assert!(error.contains("outside the allowed roots"), "{error}");
    }

    #[test]
    fn rejects_directories_and_missing_files() {
        let root = TempDir::new("kinds");
        std::fs::create_dir_all(root.0.join("sub")).unwrap();
        let roots = AllowedRoots::new(std::slice::from_ref(&root.0)).unwrap();

        assert!(roots
            .resolve("sub")
            .unwrap_err()
            .contains("not a regular file"));
        assert!(roots
            .resolve("missing.txt")
            .unwrap_err()
            .contains("cannot open"));
    }

    #[test]
    fn parses_root_arguments() {
        let args = ["--root", "/a", "--root", "/b"].map(String::from);
        assert_eq!(
            parse_roots(args).unwrap(),
            vec![PathBuf::from("/a"), PathBuf::from("/b")]
        );
        assert!(parse_roots(["--root".to_string()]).is_err());
        assert!(parse_roots(["--verbose".to_string()]).is_err());
    }
}
