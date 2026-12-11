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
  <a href="https://forgetless.org"><img src="https://img.shields.io/badge/docs-forgetless.org-blue" alt="Documentation" /></a>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-000000?logo=rust&logoColor=white" alt="Rust" /></a>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT" /></a>
</p>

[![Forgetless demo: 17 docs pages fitted into a 4,000-token budget](assets/forgetless-demo.gif)](https://youtu.be/i2UJfil-LfY)

[Watch the full 4K demo on YouTube](https://youtu.be/i2UJfil-LfY) (31 seconds).

<p align="center">
  <img src="assets/hero.svg" alt="A 48-page NIST PDF of 22,349 tokens fitted to a 4,000-token budget with a query: Forgetless keeps 4 of 26 chunks verbatim, 3,844 tokens, 82.8% fewer" />
</p>

**82.8% fewer tokens on a real document:** the 48-page [NIST AI RMF 1.0](https://nvlpubs.nist.gov/nistpubs/ai/nist.ai.100-1.pdf) PDF (22,349 tokens) fitted to a 4,000-token budget with a query became a 3,844-token context block, 4 of 26 chunks kept verbatim. Tokens are cl100k_base; selection ran on the CPU with default features.

## Installation

```bash
cargo add forgetless
```

Or add to your `Cargo.toml`:

```toml
[dependencies]
forgetless = "0.1"
```

### Optional Features

```bash
# With HTTP server
cargo add forgetless --features server

# With GPU acceleration (macOS)
cargo add forgetless --features metal

# With GPU acceleration (NVIDIA)
cargo add forgetless --features cuda
```

### Server Binaries

```bash
# HTTP server
cargo install forgetless --features server
forgetless-server  # Runs on http://localhost:8080 (FORGETLESS_PORT=9000 to change the port)

# MCP server (stdio)
cargo install forgetless --features mcp
forgetless-mcp --root /path/to/project
```

## Basic Usage

```rust
use forgetless::{Forgetless, Config};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let result = Forgetless::new()
        .config(Config::default().context_limit(128_000))
        .add(&large_content)
        .run()
        .await?;

    println!("{}", result.content);
    Ok(())
}
```

## Core Features

- **Smart Compression**: Intelligent content prioritization and compression to fit any token budget
- **Multi-Format Support**: PDF, images, text, code - all handled seamlessly with automatic extraction
- **Priority System**: Critical/High/Medium/Low/Minimal priority levels for fine-grained control
- **Query-Based Filtering**: Embedding similarity to your query ranks chunks and filters large file sets
- **Vision Processing**: Image analysis and description with GPU acceleration (Metal/CUDA)
- **Semantic Chunking**: Syntax-aware chunking for code and semantic boundaries for text
- **Embedding Support**: Vector-based similarity scoring for semantic retrieval
- **HTTP Server**: REST API for language-agnostic integration
- **MCP Server**: `optimize_context` and `count_tokens` tools for any MCP client

## Results

Measured with [`examples/budget_report.rs`](examples/budget_report.rs) on public inputs, one query each, 4,000-token budget, default features (CPU only). Tokens are cl100k_base. The chunks kept repeat exactly at the same commit; the output can differ by a token between runs because source sections print in hash map order (the largest count is shown).

| Input | Tokens in | Tokens out | Reduction | Chunks kept |
| --- | --- | --- | --- | --- |
| [NIST AI RMF 1.0](https://nvlpubs.nist.gov/nistpubs/ai/nist.ai.100-1.pdf), 48-page PDF | 22,349 | 3,844 | 82.8% | 4 of 26 |
| [OpenAssistant oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) chat log, 39 sessions | 23,257 | 3,863 | 83.4% | 5 of 22 |
| [SmolVLM paper](https://arxiv.org/abs/2504.05299) PDF + 28 figure PNGs | 22,514 | 3,920 | 82.6% | 17 of 49 |

The ratio follows the budget you set: Forgetless keeps whole chunks until the budget is nearly full. What it does not measure yet is whether an LLM answers as well from the smaller context; no accuracy results are published. Timings, hardware, the other budgets and the exact download commands are on the [benchmarks page](https://forgetless.org/docs/benchmarks).

## MCP Server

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

## When to Use It

Use Forgetless when you build one prompt from many sources (instructions, chat history, files, PDFs, screenshots) and it has to fit a hard token budget, when text must stay verbatim (code, tables, quotes), and when you want it in-process from Rust or locally over HTTP or MCP, on a CPU, without an API key.

Look elsewhere when:

- You need every token squeezed out of one prompt: token-level pruning such as LLMLingua-2 keeps pieces of more passages at the same size.
- You need proven task accuracy: Forgetless has published token and latency measurements only.
- Your agent's context is mostly shell or tool output: RTK and Headroom target that directly.
- You need retrieval over a large corpus: search first, then let Forgetless fit the results to the budget.
- Your PDFs are scans or your images carry the content: there is no OCR, and images become their name and size unless `vision_llm` is on.

## Comparison

From each project's own repository and docs, checked 2026-12-11. Details and sources: [Forgetless vs LLMLingua, Headroom and RTK](https://forgetless.org/docs/forgetless-vs-alternatives).

Each cell is marked against the other tools in its row: ✓ better, ~ partly or with a catch, – worse. Matching marks mean the same; unmarked cells describe without ranking.

| | Forgetless | [LLMLingua](https://github.com/microsoft/LLMLingua) | [Headroom](https://github.com/headroomlabs-ai/headroom) | [RTK](https://github.com/rtk-ai/rtk) |
| --- | --- | --- | --- | --- |
| Language / runtime | Rust crate | Python 3.8+ | Python 3.11+ with a Rust core | Rust binary |
| In-process Rust library | ✓ Yes | – No | – Not documented | – No ("an application, not a library API") |
| HTTP server | ✓ Yes (`forgetless-server`) | – No | ✓ Yes (LLM API proxy) | ✓ Optional `rtk-proxy` daemon |
| MCP server | ✓ Yes (`forgetless-mcp`) | – No | ✓ Yes | – No |
| Inputs | ✓ Text, code, Markdown, PDF, images, bytes | – Text prompts, context lists, JSON | ✓ Messages, tool output, logs, JSON, RAG chunks, files, code, images | – Shell command output |
| Query-aware filtering | ✓ Yes (embeddings) | ✓ Yes (LongLLMLingua) | ✓ Yes (BM25 / embeddings) | – No, per-command filters |
| GPU | ✓ Not needed; optional for local SmolLM2/SmolVLM | ~ Optional (CUDA default, CPU, MPS) | ✓ Optional (CPU default) | Not stated |
| License | ✓ MIT | ✓ MIT | ✓ Apache-2.0 | ~ Apache-2.0 CLI, BUSL-1.1 engine and proxy |

## Documentation

For detailed documentation and examples, visit:
- [Getting Started](https://forgetless.org/getting-started)
- [API Reference](https://forgetless.org/api)

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

Project Link: [https://github.com/pzzaworks/forgetless](https://github.com/pzzaworks/forgetless)
