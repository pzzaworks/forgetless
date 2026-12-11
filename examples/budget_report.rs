//! Budget report: token statistics and timings for fixed, reproducible workloads.
//!
//! Run with: cargo run --release --example budget_report
//!
//! Three workload sets, all deterministic for a given commit and input files:
//!
//! 1. Synthetic: the exact generators and settings of `benches/core.rs`, so the
//!    token figures here pair with the timings `cargo bench --bench core` reports.
//! 2. Repository source: every `src/**/*.rs` file plus `README.md` of this crate,
//!    added as files with one query, at several budgets. Real code and prose,
//!    no download needed.
//! 3. Public documents (optional): a PDF, a chat log and an image-heavy paper,
//!    each with one query, at several budgets. They are downloaded once into a
//!    directory outside the repository and found through `FORGETLESS_PUBLIC_DATA`:
//!
//! ```bash
//! D=/path/to/forgetless-public-data
//! mkdir -p "$D/nist" "$D/oasst2" "$D/smolvlm/figures"
//!
//! # PDF: NIST AI 100-1, AI Risk Management Framework 1.0 (US government work)
//! curl -L -o "$D/nist/nist.ai.100-1.pdf" https://nvlpubs.nist.gov/nistpubs/ai/nist.ai.100-1.pdf
//!
//! # Chat log: the first 1,000 rows of the OpenAssistant oasst2 validation split (Apache-2.0)
//! for off in 0 100 200 300 400 500 600 700 800 900; do
//!   curl -o "$D/oasst2/rows_$off.json" \
//!     "https://datasets-server.huggingface.co/rows?dataset=OpenAssistant%2Foasst2&config=default&split=validation&offset=$off&length=100"
//! done
//!
//! # Image-heavy document: the SmolVLM paper, arXiv:2504.05299v1 (CC BY 4.0), plus its
//! # raster figures of at least 200x200 pixels, extracted with poppler's pdfimages
//! curl -L -o "$D/smolvlm/smolvlm-2504.05299v1.pdf" https://arxiv.org/pdf/2504.05299v1
//! pdfimages -png "$D/smolvlm/smolvlm-2504.05299v1.pdf" "$D/smolvlm/img"
//! pdfimages -list "$D/smolvlm/smolvlm-2504.05299v1.pdf" \
//!   | awk 'NR > 2 && $3 == "image" && $4 >= 200 && $5 >= 200 { printf "%03d\n", $2 }' \
//!   | while read -r n; do mv "$D/smolvlm/img-$n.png" "$D/smolvlm/figures/figure-$n.png"; done
//! rm -f "$D"/smolvlm/img-*.png
//!
//! FORGETLESS_PUBLIC_DATA="$D" cargo run --release --example budget_report
//! ```
//!
//! The chat log is built from the oasst2 rows here: every English conversation
//! tree becomes one session, followed from its first message along the
//! best-ranked reply, skipping deleted and review-rejected messages. Images are
//! read with `vision_llm` off, so each one becomes its file name and size.
//!
//! Token counts use the crate's default tokenizer (cl100k_base). Timings are wall
//! clock on the current machine. The embedding model and its LRU cache are
//! process-wide, so the model is loaded once up front and reported separately,
//! and repeat runs reuse cached embeddings for text they have already seen.

use forgetless::{
    embed_text, read_file_content, Config, Forgetless, OptimizedContext, TokenCounter, WithPriority,
};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Repeat runs per budget for the query workloads; the median is reported.
const REPEATS: usize = 5;

/// Budgets for the repository source workload.
const REPO_BUDGETS: [usize; 4] = [2_000, 4_000, 8_000, 16_000];

const REPO_QUERY: &str =
    "How does Forgetless score chunks and select them within the token budget?";

/// Directory holding the downloaded public documents (see the module docs).
const PUBLIC_DATA_ENV: &str = "FORGETLESS_PUBLIC_DATA";

/// Budgets for the public document workloads.
const PUBLIC_BUDGETS: [usize; 3] = [2_000, 4_000, 8_000];

const PDF_QUERY: &str = "What are the four functions of the AI RMF Core and what does each one do?";

const CHAT_QUERY: &str =
    "What did we discuss about serving files from a downloads folder with Flask?";

const PAPER_QUERY: &str = "How does SmolVLM reduce the number of visual tokens per image?";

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

async fn large_scale(
    counter: &TokenCounter,
    doc_size: usize,
    messages: usize,
    query: &str,
) -> SyntheticRun {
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
// Repository source files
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

// =============================================================================
// Query workloads (repository source and public documents)
// =============================================================================

/// One query-driven workload: files read lazily by the builder, plus optional
/// text added directly (a chat log, for example).
struct Workload {
    name: String,
    files: Vec<String>,
    text: Option<String>,
    query: &'static str,
}

impl Workload {
    /// Raw tokens of everything given: each file as the crate extracts it
    /// (PDF text, an image's name and size, source as-is) plus the direct text.
    fn given_tokens(&self, counter: &TokenCounter) -> usize {
        let files: usize = self
            .files
            .iter()
            .map(|file| {
                let (text, _) = read_file_content(Path::new(file))
                    .unwrap_or_else(|| panic!("cannot read {file}"));
                counter.count(&text)
            })
            .sum();
        files + self.text.as_deref().map_or(0, |text| counter.count(text))
    }

    async fn run(&self, budget: usize) -> OptimizedContext {
        let mut builder = Forgetless::new()
            .config(Config::default().context_limit(budget))
            .add_files(self.files.iter().map(String::as_str))
            .query(self.query);
        if let Some(text) = &self.text {
            builder = builder.add(text);
        }
        builder
            .run()
            .await
            .unwrap_or_else(|e| panic!("{} workload failed: {e}", self.name))
    }
}

fn repository() -> Workload {
    Workload {
        name: "repository".to_string(),
        files: repository_files(),
        text: None,
        query: REPO_QUERY,
    }
}

/// Every file in `dir` with the given extension, in sorted order.
fn files_with_extension(dir: &Path, extension: &str) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()))
        .map(|entry| entry.expect("cannot read directory entry").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == extension))
        .collect();
    files.sort();
    files
}

fn path_string(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

/// One page of rows from the Hugging Face datasets-server `/rows` endpoint.
#[derive(Deserialize)]
struct RowsPage {
    rows: Vec<RowEntry>,
}

#[derive(Deserialize)]
struct RowEntry {
    row: Message,
}

/// The oasst2 message fields the chat log needs.
#[derive(Deserialize)]
struct Message {
    message_id: String,
    parent_id: Option<String>,
    role: String,
    lang: String,
    rank: Option<u32>,
    created_date: String,
    text: String,
    deleted: bool,
    review_result: Option<bool>,
}

/// Turn oasst2 rows into a plain-text chat log. Each English conversation tree
/// is one session, followed from its first message along the best-ranked reply
/// (rank 0 first, unranked replies last, then by creation time). Deleted and
/// review-rejected messages are skipped.
fn oasst2_chat_log(dir: &Path) -> (String, usize) {
    let mut messages: Vec<Message> = Vec::new();
    for file in files_with_extension(dir, "json") {
        let raw = std::fs::read_to_string(&file)
            .unwrap_or_else(|e| panic!("cannot read {}: {e}", file.display()));
        let page: RowsPage = serde_json::from_str(&raw).unwrap_or_else(|e| {
            panic!("{} is not a datasets-server rows page: {e}", file.display())
        });
        messages.extend(page.rows.into_iter().map(|entry| entry.row));
    }
    messages.retain(|message| !message.deleted && message.review_result != Some(false));

    let mut replies: HashMap<&str, Vec<&Message>> = HashMap::new();
    for message in &messages {
        if let Some(parent) = message.parent_id.as_deref() {
            replies.entry(parent).or_default().push(message);
        }
    }
    for children in replies.values_mut() {
        children.sort_by(|a, b| {
            (a.rank.unwrap_or(u32::MAX), &a.created_date)
                .cmp(&(b.rank.unwrap_or(u32::MAX), &b.created_date))
        });
    }

    let mut roots: Vec<&Message> = messages
        .iter()
        .filter(|message| message.parent_id.is_none() && message.lang == "en")
        .collect();
    roots.sort_by(|a, b| a.created_date.cmp(&b.created_date));

    let sessions: Vec<String> = roots
        .iter()
        .enumerate()
        .map(|(index, root)| {
            let mut turns = Vec::new();
            let mut current = Some(*root);
            while let Some(message) = current {
                let speaker = if message.role == "prompter" {
                    "User"
                } else {
                    "Assistant"
                };
                turns.push(format!("{speaker}: {}", message.text));
                current = replies
                    .get(message.message_id.as_str())
                    .and_then(|children| children.first().copied());
            }
            format!("## Session {}\n\n{}", index + 1, turns.join("\n\n"))
        })
        .collect();
    let count = sessions.len();
    (sessions.join("\n\n"), count)
}

/// The public document workloads, or `None` when `FORGETLESS_PUBLIC_DATA` is unset.
fn public_workloads() -> Option<Vec<Workload>> {
    let root = PathBuf::from(std::env::var_os(PUBLIC_DATA_ENV)?);

    let pdf = Workload {
        name: "NIST AI 100-1 PDF (48 pages)".to_string(),
        files: vec![path_string(&root.join("nist/nist.ai.100-1.pdf"))],
        text: None,
        query: PDF_QUERY,
    };

    let (chat, sessions) = oasst2_chat_log(&root.join("oasst2"));
    let chat = Workload {
        name: format!("oasst2 chat log ({sessions} sessions)"),
        files: Vec::new(),
        text: Some(chat),
        query: CHAT_QUERY,
    };

    let paper_dir = root.join("smolvlm");
    let mut paper_files = vec![path_string(&paper_dir.join("smolvlm-2504.05299v1.pdf"))];
    let figures = files_with_extension(&paper_dir.join("figures"), "png");
    let figure_count = figures.len();
    paper_files.extend(figures.iter().map(|path| path_string(path)));
    let paper = Workload {
        name: format!("SmolVLM paper PDF + {figure_count} figure PNGs"),
        files: paper_files,
        text: None,
        query: PAPER_QUERY,
    };

    Some(vec![pdf, chat, paper])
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

/// Run a query workload at each budget: one first run, then `REPEATS` identical
/// runs that must select the same chunks. Prints one Markdown table.
async fn budget_table(workload: &Workload, counter: &TokenCounter, budgets: &[usize]) {
    let given_tokens = workload.given_tokens(counter);

    println!("Query: {}", workload.query);
    println!();
    println!("Raw tokens in the inputs given: {given_tokens}");
    println!();
    println!("| Budget | Tokens read | Output tokens | Ratio vs inputs given | Reduction | Chunks selected / processed | Within budget | First run ms | Repeat median ms |");
    println!("| --- | --- | --- | --- | --- | --- | --- | --- | --- |");
    for &budget in budgets {
        let start = Instant::now();
        let result = workload.run(budget).await;
        let first_ms = elapsed_ms(start);

        let kept = selection(&result);
        let mut output_tokens = vec![result.stats.output_tokens];
        let mut repeats = Vec::with_capacity(REPEATS);
        for _ in 0..REPEATS {
            let start = Instant::now();
            let again = workload.run(budget).await;
            repeats.push(elapsed_ms(start));
            assert_eq!(
                selection(&again),
                kept,
                "{} workload selected different chunks between runs",
                workload.name
            );
            output_tokens.push(again.stats.output_tokens);
        }

        let stats = &result.stats;
        let largest_output = output_tokens.iter().max().copied().unwrap_or_default();
        let given = given_tokens.max(1) as f64;
        println!(
            "| {budget} | {} | {} | {:.2}x | {:.1}% | {} / {} | {} | {:.0} | {:.0} |",
            stats.input_tokens,
            token_range(&output_tokens),
            given / largest_output.max(1) as f64,
            100.0 * (1.0 - largest_output as f64 / given),
            stats.chunks_selected,
            stats.chunks_processed,
            yes_no(largest_output <= budget),
            first_ms,
            median_ms(repeats),
        );
    }
    println!();
}

#[tokio::main]
async fn main() {
    println!("# Forgetless budget report");
    println!();
    println!("forgetless {}", env!("CARGO_PKG_VERSION"));
    println!(
        "Target: {} {}, {} threads available",
        std::env::consts::OS,
        std::env::consts::ARCH,
        std::thread::available_parallelism().map_or(1, |n| n.get()),
    );
    println!();

    // Load the embedding model once so no workload below pays for it.
    let start = Instant::now();
    embed_text("warm-up").expect("embedding model failed to load");
    println!(
        "First embedding call (loads the model): {:.0} ms",
        elapsed_ms(start)
    );
    println!();

    // Repository workload first, so its first pass starts with an empty embedding cache.
    let counter = TokenCounter::default();
    let repository = repository();
    println!("## Repository source ({} files)", repository.files.len());
    println!();
    budget_table(&repository, &counter, &REPO_BUDGETS).await;

    match public_workloads() {
        Some(workloads) => {
            for workload in &workloads {
                println!("## Public document: {}", workload.name);
                println!();
                budget_table(workload, &counter, &PUBLIC_BUDGETS).await;
            }
        }
        None => {
            println!("Public document workloads skipped: set {PUBLIC_DATA_ENV} (see the example's docs).");
            println!();
        }
    }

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
