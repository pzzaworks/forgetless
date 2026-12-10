//! Budget report: token statistics and timings for fixed, reproducible workloads.
//!
//! Run with: cargo run --release --example budget_report
//!
//! Two workload sets, both deterministic for a given commit:
//!
//! 1. Synthetic: the exact generators and settings of `benches/core.rs`, so the
//!    token figures here pair with the timings `cargo bench --bench core` reports.
//! 2. Repository source: every `src/**/*.rs` file plus `README.md` of this crate,
//!    added as files with one query, at several budgets. Real code and prose,
//!    no download needed.
//!
//! Token counts use the crate's default tokenizer (cl100k_base). Timings are wall
//! clock on the current machine. The embedding model and its LRU cache are
//! process-wide, so the model is loaded once up front and reported separately,
//! and repeat runs reuse cached embeddings for text they have already seen.

use forgetless::{embed_text, Config, Forgetless, OptimizedContext, TokenCounter, WithPriority};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Repeat runs per repository budget; the median is reported.
const REPEATS: usize = 5;

/// Budgets for the repository source workload.
const REPO_BUDGETS: [usize; 4] = [2_000, 4_000, 8_000, 16_000];

const REPO_QUERY: &str = "How does Forgetless score chunks and select them within the token budget?";

// =============================================================================
// Synthetic data (copied verbatim from benches/core.rs)
// =============================================================================

fn generate_conversation(messages: usize) -> String {
    let mut conv = String::new();
    let topics = [
        "transformer architectures and self-attention mechanisms",
        "diffusion models for image generation",
        "reinforcement learning from human feedback",
        "large language model scaling laws",
    ];

    for i in 0..messages {
        let topic = topics[i % topics.len()];
        conv.push_str(&format!(
            "[User {}]: Can you explain {} in detail?\n\n\
             [Assistant {}]: {} is a fundamental concept in modern AI. \
             The underlying mechanism relies on mathematical transformations. \
             Practical applications include NLP, computer vision, and multimodal systems. \
             Recent advances focus on scaling and efficiency.\n\n",
            i + 1,
            topic,
            i + 1,
            topic
        ));
    }
    conv
}

fn generate_document(thousands_of_tokens: usize) -> String {
    let content = r#"
# Research Document

## Introduction
This document explores fundamental concepts in artificial intelligence systems.
The transformer architecture has revolutionized sequence modeling tasks.
Self-attention mechanisms enable models to capture long-range dependencies.

## Methodology
Our approach combines multiple state-of-the-art techniques for optimal performance.
Sparse attention patterns reduce computational complexity from O(n²) to O(n log n).
Mixed precision training accelerates throughput while maintaining numerical stability.

## Results
| Model | Parameters | Accuracy | Latency |
|-------|------------|----------|---------|
| Base  | 125M       | 78.3%    | 45ms    |
| Large | 350M       | 82.1%    | 112ms   |
| XL    | 1.3B       | 85.7%    | 287ms   |

## Discussion
Scaling behavior follows predictable power laws.
Efficiency gains through architectural innovations remain crucial.
Future directions include novel attention mechanisms and emergent capabilities.

"#;
    content.repeat(thousands_of_tokens)
}

// =============================================================================
// Synthetic workloads (same inputs, budgets and queries as benches/core.rs)
// =============================================================================

/// One synthetic run: the raw tokens of everything handed to the builder
/// (before chunking and deduplication) and the optimizer's result.
struct SyntheticRun {
    raw_tokens: usize,
    result: OptimizedContext,
}

async fn large_scale(counter: &TokenCounter, doc_size: usize, messages: usize, query: &str) -> SyntheticRun {
    let system = "You are an AI assistant.";
    let doc = generate_document(doc_size);
    let conv = generate_conversation(messages);
    let raw_tokens = counter.count_many(&[system, &conv, &doc]);
    let result = Forgetless::new()
        .config(Config::default().context_limit(128_000))
        .add(WithPriority::critical(system))
        .add(WithPriority::high(&conv))
        .add(&doc)
        .query(query)
        .run()
        .await
        .expect("large_scale workload failed");
    SyntheticRun { raw_tokens, result }
}

async fn compression(counter: &TokenCounter, target: usize) -> SyntheticRun {
    let doc = generate_document(500);
    let raw_tokens = counter.count(&doc);
    let result = Forgetless::new()
        .config(Config::default().context_limit(target))
        .add(&doc)
        .query("Summarize")
        .run()
        .await
        .expect("compression workload failed");
    SyntheticRun { raw_tokens, result }
}

async fn priorities(counter: &TokenCounter) -> SyntheticRun {
    let system = "SYSTEM: You are an AI.";
    let doc = generate_document(200);
    let conv = generate_conversation(50);
    let raw_tokens = counter.count_many(&[system, &conv, &doc]);
    let result = Forgetless::new()
        .config(Config::default().context_limit(32_000))
        .add(WithPriority::critical(system))
        .add(WithPriority::high(&conv))
        .add(WithPriority::low(&doc))
        .query("Focus on important parts")
        .run()
        .await
        .expect("priorities workload failed");
    SyntheticRun { raw_tokens, result }
}

// =============================================================================
// Repository source workload
// =============================================================================

/// Every `.rs` file under `dir`, recursively, in sorted order.
fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()))
        .map(|entry| entry.expect("cannot read directory entry").path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            out.push(path);
        }
    }
}

fn repository_files() -> Vec<String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    rust_files(&root.join("src"), &mut files);
    files.push(root.join("README.md"));
    files
        .into_iter()
        .map(|path| path.to_string_lossy().into_owned())
        .collect()
}

async fn repository(files: &[String], budget: usize) -> OptimizedContext {
    Forgetless::new()
        .config(Config::default().context_limit(budget))
        .add_files(files.iter().map(String::as_str))
        .query(REPO_QUERY)
        .run()
        .await
        .expect("repository workload failed")
}

// =============================================================================
// Reporting
// =============================================================================

fn median_ms(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    let mid = samples.len() / 2;
    if samples.len().is_multiple_of(2) {
        (samples[mid - 1] + samples[mid]) / 2.0
    } else {
        samples[mid]
    }
}

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1_000.0
}

/// The chunks a run kept, as (source, chunk id) pairs in a stable order. The
/// output string groups sources through a HashMap, so its section order can
/// differ between runs even when the selection is identical.
fn selection(result: &OptimizedContext) -> Vec<(String, u64)> {
    let mut kept: Vec<(String, u64)> = result
        .chunks
        .iter()
        .map(|scored| {
            let source = scored.chunk.source.clone().unwrap_or_default();
            (source, scored.chunk.id)
        })
        .collect();
    kept.sort();
    kept
}

/// "n" when every run produced the same count, otherwise "min-max".
fn token_range(counts: &[usize]) -> String {
    let min = counts.iter().min().copied().unwrap_or_default();
    let max = counts.iter().max().copied().unwrap_or_default();
    if min == max {
        min.to_string()
    } else {
        format!("{min}-{max}")
    }
}

fn yes_no(value: bool) -> &'static str {
    if value {
        "yes"
    } else {
        "no"
    }
}

fn synthetic_row(name: &str, budget: usize, run: &SyntheticRun) {
    let stats = &run.result.stats;
    println!(
        "| {name} | {budget} | {} | {} | {} | {:.2}x | {} / {} | {} |",
        run.raw_tokens,
        stats.input_tokens,
        stats.output_tokens,
        run.result.compression_ratio(),
        stats.chunks_selected,
        stats.chunks_processed,
        yes_no(stats.output_tokens <= budget),
    );
}

#[tokio::main]
async fn main() {
    println!("# Forgetless budget report");
    println!();
    println!("forgetless {}", env!("CARGO_PKG_VERSION"));
    println!();

    // Load the embedding model once so no workload below pays for it.
    let start = Instant::now();
    embed_text("warm-up").expect("embedding model failed to load");
    println!("First embedding call (loads the model): {:.0} ms", elapsed_ms(start));
    println!();

    // Repository workload first, so its first pass starts with an empty embedding cache.
    let files = repository_files();
    let counter = TokenCounter::default();
    let given_tokens: usize = files
        .iter()
        .map(|file| {
            let text = std::fs::read_to_string(file)
                .unwrap_or_else(|e| panic!("cannot read {file}: {e}"));
            counter.count(&text)
        })
        .sum();

    println!("## Repository source ({} files, query set)", files.len());
    println!();
    println!("Raw tokens in the files given: {given_tokens}");
    println!();
    println!("| Budget | Tokens read | Output tokens | Ratio vs files given | Chunks selected / processed | Within budget | First run ms | Repeat median ms |");
    println!("| --- | --- | --- | --- | --- | --- | --- | --- |");
    for budget in REPO_BUDGETS {
        let start = Instant::now();
        let result = repository(&files, budget).await;
        let first_ms = elapsed_ms(start);

        let kept = selection(&result);
        let mut output_tokens = vec![result.stats.output_tokens];
        let mut repeats = Vec::with_capacity(REPEATS);
        for _ in 0..REPEATS {
            let start = Instant::now();
            let again = repository(&files, budget).await;
            repeats.push(elapsed_ms(start));
            assert_eq!(
                selection(&again),
                kept,
                "repository workload selected different chunks between runs"
            );
            output_tokens.push(again.stats.output_tokens);
        }

        let stats = &result.stats;
        let largest_output = output_tokens.iter().max().copied().unwrap_or_default();
        println!(
            "| {budget} | {} | {} | {:.2}x | {} / {} | {} | {:.0} | {:.0} |",
            stats.input_tokens,
            token_range(&output_tokens),
            given_tokens as f64 / largest_output.max(1) as f64,
            stats.chunks_selected,
            stats.chunks_processed,
            yes_no(largest_output <= budget),
            first_ms,
            median_ms(repeats),
        );
    }
    println!();

    println!("## Synthetic workloads (benches/core.rs)");
    println!();
    println!("Raw tokens count everything handed to the builder. Input tokens count the chunks left after");
    println!("chunking, which drops duplicate chunks, so repeated text is counted once.");
    println!();
    println!("| Workload | Budget | Raw tokens given | Input tokens | Output tokens | Ratio | Chunks selected / processed | Within budget |");
    println!("| --- | --- | --- | --- | --- | --- | --- | --- |");
    synthetic_row(
        "large_scale/500K_to_128K",
        128_000,
        &large_scale(&counter, 500, 50, "Summarize the key findings").await,
    );
    synthetic_row(
        "large_scale/1M_to_128K",
        128_000,
        &large_scale(&counter, 1000, 100, "What are the main contributions?").await,
    );
    for target in [128_000, 64_000, 32_000, 16_000] {
        synthetic_row(
            &format!("compression/500K_to/{target}"),
            target,
            &compression(&counter, target).await,
        );
    }
    synthetic_row("priorities/mixed", 32_000, &priorities(&counter).await);
}
