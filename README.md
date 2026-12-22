<p align="center">
  <img src="assets/banner.png" alt="Forgetless - never forget what matters in your LLM context" />
</p>

<p align="center">
  <img src="assets/forgetless.svg" alt="Forgetless" width="80" />
</p>

<p align="center">
  <strong>Never forget what matters in your LLM context.</strong>
</p>

<p align="center">
  Forgetless is a Rust crate that ranks, chunks and compresses prompts, files, PDFs, images and code into a context block that fits your token budget. Context optimization for LLMs, in your process, over HTTP or over MCP.
</p>

<p align="center">
  <a href="https://crates.io/crates/forgetless"><img src="https://img.shields.io/crates/v/forgetless.svg" alt="Crates.io" /></a>
  <a href="https://crates.io/crates/forgetless"><img src="https://img.shields.io/crates/d/forgetless.svg" alt="Crates.io downloads" /></a>
  <a href="https://docs.rs/forgetless"><img src="https://img.shields.io/docsrs/forgetless" alt="docs.rs" /></a>
  <a href="https://forgetless.pzza.works/docs"><img src="https://img.shields.io/badge/docs-forgetless.pzza.works-blue" alt="Documentation" /></a>
  <a href="https://github.com/pzzaworks/forgetless/discussions"><img src="https://img.shields.io/github/discussions/pzzaworks/forgetless" alt="GitHub Discussions" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT" /></a>
</p>

[![Forgetless demo: 17 docs pages fitted into a 4,000-token budget](assets/forgetless-demo.gif)](https://youtu.be/i2UJfil-LfY)

[Watch the full 4K demo on YouTube](https://youtu.be/i2UJfil-LfY) (31 seconds).

<p align="center">
  <img src="assets/hero.svg" alt="A 48-page NIST PDF of 22,349 tokens fitted to a 4,000-token budget with a query: Forgetless keeps 4 of 26 chunks verbatim, 3,844 tokens, 82.8% fewer" />
</p>

**82.8% fewer tokens on a real document:** the 48-page [NIST AI RMF 1.0](https://nvlpubs.nist.gov/nistpubs/ai/nist.ai.100-1.pdf) PDF (22,349 tokens) fitted to a 4,000-token budget with a query became a 3,844-token context block, 4 of 26 chunks kept verbatim. Tokens are cl100k_base; selection ran on the CPU with default features. See [Results](#results) for more inputs.

## Contents

- [Features](#features)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [HTTP server](#http-server)
- [MCP server](#mcp-server)
- [How it works](#how-it-works)
- [Results](#results)
- [When to use it](#when-to-use-it)
- [Comparison](#comparison)
- [Development](#development)
- [Community and contributing](#community-and-contributing)

## Features

- **Fits a hard token budget.** Whole chunks are selected by score until the budget is nearly full; input that already fits is returned unchanged.
- **Many input types.** Strings, files, raw bytes, Markdown, code, chat logs, JSON, PDFs (text layer) and images (`png`, `jpg`, `jpeg`, `gif`, `webp`, `bmp`).
- **Priorities.** `Critical`, `High`, `Medium` (default), `Low` and `Minimal`; `add_pinned` keeps content at `Critical`.
- **Query-aware ranking.** With a query, chunks are scored by embedding similarity (local all-MiniLM-L6-v2 through `fastembed`) plus keyword and priority signals, and large file sets are pre-filtered from a preview before they are fully read.
- **Content-aware chunking.** Markdown splits at headings, code at function and block boundaries, conversations at message boundaries and plain text at paragraphs; duplicate chunks are dropped by content hash.
- **Optional local models.** `vision_llm` describes images with SmolVLM-256M and `context_llm` polishes the selected context with SmolLM2-135M, both run locally through mistral.rs, on the CPU or with Metal or CUDA.
- **Three ways to run it.** As a Rust library, as an HTTP server (`forgetless-server`) or as an MCP server over stdio (`forgetless-mcp`). No API key is needed.

## Installation

```bash
cargo add forgetless
```

Or add it to your `Cargo.toml`:

```toml
[dependencies]
forgetless = "0.1"
```

The builder API is async, so your application also needs an async runtime such as Tokio.

**Notes**

- The embedding model is downloaded on first use and cached locally (`.fastembed_cache/`). The SmolVLM and SmolLM2 models are only downloaded when `vision_llm` or `context_llm` is turned on.
- PDF text is extracted with `pdftotext` (from [Poppler](https://poppler.freedesktop.org)) when it is on your `PATH`, with a built-in raw extractor as the fallback. There is no OCR.

### Feature flags

| Feature | What it enables |
| --- | --- |
| `server` | The `forgetless-server` HTTP binary (axum) |
| `mcp` | The `forgetless-mcp` MCP binary (stdio, official Rust SDK) |
| `metal` | Apple Silicon GPU acceleration for the local models |
| `cuda` | NVIDIA GPU acceleration for the local models (requires the CUDA toolkit) |
| `accelerate` | Apple Accelerate CPU optimizations |
| `mkl` | Intel MKL CPU optimizations |

```bash
cargo add forgetless --features metal
```

## Quick start

```rust
use forgetless::{Config, FileWithPriority, Forgetless, WithPriority};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let history = std::fs::read_to_string("chat_history.txt")?;

    let result = Forgetless::new()
        .config(Config::default().context_limit(4_000))
        .query("What are the main risks in the report?")
        .add(WithPriority::critical("You are a concise analyst."))
        .add(&history)
        .add_file(FileWithPriority::high("report.pdf"))
        .add_files(["notes.md", "src/lib.rs"])
        .run()
        .await?;

    println!("{}", result.content);
    println!(
        "{} -> {} tokens, {} of {} chunks kept",
        result.stats.input_tokens,
        result.stats.output_tokens,
        result.stats.chunks_selected,
        result.stats.chunks_processed,
    );
    Ok(())
}
```

`run()` returns an `OptimizedContext` with the final `content`, the selected `chunks` with their score breakdown, `total_tokens` and `stats`. Files are read lazily when `run()` is called. Use `add_bytes` / `add_bytes_p` for in-memory data with a MIME type.

## Configuration

`Config` holds the runtime options:

| Option | Default | Description |
| --- | --- | --- |
| `context_limit` | `128_000` | Maximum tokens in the output |
| `chunk_size` | `512` | Target chunk size in tokens |
| `vision_llm` | `false` | Describe images with a local vision model instead of using only their metadata |
| `context_llm` | `false` | Polish the selected context with a local LLM |
| `parallel` | `true` | Read and process files in parallel |
| `cache` | `true` | Cache embeddings |

```rust,ignore
let config = Config::default()
    .context_limit(32_000)
    .chunk_size(256)
    .vision_llm(true);
```

Token counts use cl100k_base.

## HTTP server

```bash
cargo install forgetless --features server
forgetless-server
```

The server listens on `127.0.0.1:8080` by default. Set `FORGETLESS_PORT` to change the port and `FORGETLESS_HOST` to bind another address (for example `0.0.0.0` inside a container). It has no authentication and allows any CORS origin, so only expose it on a trusted network.

- `GET /health` - health check.
- `POST /` - optimize a context, sent as `multipart/form-data`:
  - `metadata`: JSON with `max_tokens` (default 128000), optional `query` and `contents` (`[{ "content", "priority" }]`).
  - One or more file fields named `file` or `file:<priority>`. The request body is limited to 50 MiB.

Priorities are `critical`, `high`, `medium` (default) and `low`.

```bash
curl -s http://localhost:8080/ \
  -F 'metadata={"max_tokens":4000,"query":"What are the main risks?","contents":[{"content":"You are a concise analyst.","priority":"critical"}]}' \
  -F 'file:high=@report.pdf' \
  -F 'file=@notes.md'
```

The response holds `content`, `total_tokens`, `compression_ratio` and `stats` (`input_tokens`, `output_tokens`, `chunks_processed`, `chunks_selected`, `processing_time_ms`).

## MCP server

`forgetless-mcp` serves Forgetless over the [Model Context Protocol](https://modelcontextprotocol.io) on stdio, using the official Rust SDK. It answers clients on the 2026-07-28 protocol and clients that still open with the `initialize` handshake.

```bash
cargo install forgetless --features mcp
```

Register it with any MCP client that launches stdio servers, for example:

```json
{
  "mcpServers": {
    "forgetless": {
      "command": "forgetless-mcp",
      "args": ["--root", "/path/to/project"]
    }
  }
}
```

Tools:

- `optimize_context`: `max_tokens` (default 128000), optional `query`, `contents` (`[{ "content", "priority" }]`) and `files` (`[{ "path", "priority" }]`). Priorities are `critical`, `high`, `medium` (default) and `low`. Returns the context block and the same stats as the HTTP server.
- `count_tokens`: `text`. Returns the cl100k_base token count.

Files are read only from the `--root` directories (repeatable; the current directory when none is given). Paths are resolved through symlinks and `..` before the check, relative paths resolve against the first root, and each file is capped at 50 MiB.

## How it works

1. **Filter files.** With a query and more than five files, each file is scored from a short preview and only the relevant ones are read in full.
2. **Read and chunk.** Files are read in parallel, PDFs and images are converted to text, and every input is split into chunks by content type.
3. **Return early.** If everything already fits the budget, the input is returned as-is.
4. **Score.** Chunks are scored from embedding similarity to the query, keyword and algorithmic signals, and their priority.
5. **Select.** The highest-scoring chunks are kept whole until the budget is nearly full, and the output is assembled per source.
6. **Polish (optional).** With `context_llm`, a local model reorganizes the selected chunks.

## Results

Measured with [`examples/budget_report.rs`](examples/budget_report.rs) on public inputs, one query each, 4,000-token budget, default features (CPU only). Tokens are cl100k_base. The chunks kept repeat exactly at the same commit; the output can differ by a token between runs because source sections print in hash map order (the largest count is shown).

| Input | Tokens in | Tokens out | Reduction | Chunks kept |
| --- | --- | --- | --- | --- |
| [NIST AI RMF 1.0](https://nvlpubs.nist.gov/nistpubs/ai/nist.ai.100-1.pdf), 48-page PDF | 22,349 | 3,844 | 82.8% | 4 of 26 |
| [OpenAssistant oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) chat log, 39 sessions | 23,257 | 3,863 | 83.4% | 5 of 22 |
| [SmolVLM paper](https://arxiv.org/abs/2504.05299) PDF + 28 figure PNGs | 22,514 | 3,920 | 82.6% | 17 of 49 |

The ratio follows the budget you set: Forgetless keeps whole chunks until the budget is nearly full. What it does not measure yet is whether an LLM answers as well from the smaller context; no accuracy results are published. Timings, hardware, the other budgets and the exact download commands are on the [benchmarks page](https://forgetless.pzza.works/docs/benchmarks).

## When to use it

Use Forgetless when you build one prompt from many sources (instructions, chat history, files, PDFs, screenshots) and it has to fit a hard token budget, when text must stay verbatim (code, tables, quotes), and when you want it in-process from Rust or locally over HTTP or MCP, on a CPU, without an API key.

Look elsewhere when:

- You need every token squeezed out of one prompt: token-level pruning such as LLMLingua-2 keeps pieces of more passages at the same size.
- You need proven task accuracy: Forgetless has published token and latency measurements only.
- Your agent's context is mostly shell or tool output: RTK and Headroom target that directly.
- You need retrieval over a large corpus: search first, then let Forgetless fit the results to the budget.
- Your PDFs are scans or your images carry the content: there is no OCR, and images become their name and size unless `vision_llm` is on.

## Comparison

Details: [Forgetless vs LLMLingua, Headroom and RTK](https://forgetless.pzza.works/docs/forgetless-vs-alternatives).

Only the rows where Forgetless has the advantage are listed.

| | Forgetless | [LLMLingua](https://github.com/microsoft/LLMLingua) | [Headroom](https://github.com/headroomlabs-ai/headroom) | [RTK](https://github.com/rtk-ai/rtk) |
| --- | --- | --- | --- | --- |
| In-process Rust library | **Yes** | No | Not documented | No ("an application, not a library API") |
| HTTP server | **Yes (`forgetless-server`)** | No | Yes (LLM API proxy) | Optional `rtk-proxy` daemon |
| Inputs | **Text, code, Markdown, PDF, images, bytes** | Text prompts, context lists, JSON | Messages, tool output, logs, JSON, RAG chunks, files, code, images | Shell command output |
| Query-aware filtering | **Yes (embeddings)** | Yes (LongLLMLingua) | Yes (BM25 / embeddings) | No, per-command filters |
| GPU | **Not needed; optional for local SmolLM2/SmolVLM** | Optional (CUDA default, CPU, MPS) | Optional (CPU default) | Not stated |

## Documentation

- [Getting started](https://forgetless.pzza.works/docs/getting-started)
- [API reference](https://forgetless.pzza.works/docs/api)
- [Benchmarks](https://forgetless.pzza.works/docs/benchmarks)
- [Rust API docs on docs.rs](https://docs.rs/forgetless)

## Development

```bash
git clone https://github.com/pzzaworks/forgetless.git
cd forgetless

cargo build
cargo test                                         # unit tests
cargo test --features server --test server_test    # HTTP server integration tests
cargo test --features mcp --test mcp_test          # MCP server integration tests
cargo bench --bench core                           # Criterion benchmarks (also `files`; `vision` needs --features metal)
cargo run --release --example budget_report        # token statistics and timings
```

Run the servers from source with `cargo run --features server --bin forgetless-server` and `cargo run --features mcp --bin forgetless-mcp -- --root .`.

## Community and contributing

- Questions, ideas and show-and-tell: [GitHub Discussions](https://github.com/pzzaworks/forgetless/discussions)
- Bugs and feature requests: [GitHub Issues](https://github.com/pzzaworks/forgetless/issues)
- Security vulnerabilities: report privately through [GitHub's vulnerability reporting](https://github.com/pzzaworks/forgetless/security/advisories/new), never in public issues

Pull requests are welcome. Read the [contributing guide](https://github.com/pzzaworks/.github/blob/main/CONTRIBUTING.md), then fork the repository, create a branch, run `cargo test` (and the feature-gated tests above when you touch the servers), and open a pull request against `main`. For larger changes, open a discussion first.

## License

[MIT](LICENSE)
