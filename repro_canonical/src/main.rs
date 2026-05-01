// Canonical reproducer for huggingface/tokenizers#1900.
//
// Compares two ways to tokenize a large batch of large documents:
//   1) "Worker pool" — N rayon worker threads sharing M tokenizer instances
//      (`--threads-per-tokenizer M`), each thread routes to its group's
//      tokenizer. This is the manual-sharding shape that originally
//      outperformed `encode_batch` in tokenizers#1900.
//   2) `Tokenizer::encode_batch` — the stock parallel implementation in
//      tokenizers.
//
// Plus a drop-site A/B (`emul-drop-main` vs `emul-drop-worker`) that mirrors
// upstream `encode_batch`'s scope/queue shape but lets you control whether
// each `Encoding` is dropped on the main thread (as `encode_batch` does
// today) or on the worker thread that allocated it. Run `--method diag` for
// all four side-by-side; this isolates the cross-thread-free cost identified
// in @sebpop's 2026-04-27 reply on #1900.
//
// Build by pointing `repro_canonical/Cargo.toml`'s `tokenizers` path at one
// of the trees set up by `setup.sh`:
//     vendor/tokenizers-baseline   (no fixes — origin/main parent of #2028)
//     vendor/tokenizers-fix1       (#2028 merged)
//     vendor/tokenizers-fix2       (#2028 + #2029)
// `run_bench.sh <baseline|fix1|fix2>` does the path rewrite for you.

use anyhow::{Context, Result};
use rayon::prelude::*;
use std::cell::UnsafeCell;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;
use tokenizers::{Encoding, Tokenizer};

// ---------------------------------------------------------------------------
// Lock-free batch work distribution helpers, mirroring fix2's
// vendor/tokenizers-fix2/tokenizers/src/utils/batch.rs (which is `pub(crate)`,
// so we re-implement byte-identically here so the two emulated variants below
// share identical scope/queue code with the upstream `encode_batch`).
// ---------------------------------------------------------------------------

const WINDOWS_PER_THREAD: usize = 4;
const MAX_WINDOW_SIZE: usize = 8;

#[repr(C, align(64))]
struct AlignedCounter(AtomicUsize);

struct BatchWorkQueue {
    next: AlignedCounter,
    total: usize,
    window_size: usize,
}

impl BatchWorkQueue {
    fn new(total: usize, num_threads: usize) -> Self {
        let target_windows = num_threads.saturating_mul(WINDOWS_PER_THREAD).max(1);
        let window_size = total.div_ceil(target_windows).clamp(1, MAX_WINDOW_SIZE);
        Self {
            next: AlignedCounter(AtomicUsize::new(0)),
            total,
            window_size,
        }
    }
    fn claim_window(&self) -> Option<(usize, usize)> {
        let start = self.next.0.fetch_add(self.window_size, Ordering::Relaxed);
        if start >= self.total {
            return None;
        }
        Some((start, (start + self.window_size).min(self.total)))
    }
}

struct ResultVec<T>(Vec<UnsafeCell<Option<T>>>);
unsafe impl<T: Send> Sync for ResultVec<T> {}
impl<T> ResultVec<T> {
    fn new(len: usize) -> Self {
        Self((0..len).map(|_| UnsafeCell::new(None)).collect())
    }
    fn set(&self, index: usize, value: T) {
        // SAFETY: queue guarantees disjoint indices per thread.
        unsafe { *self.0[index].get() = Some(value); }
    }
    fn into_vec(self) -> Vec<T> {
        self.0
            .into_iter()
            .map(|cell| cell.into_inner().expect("result slot was never written"))
            .collect()
    }
}

#[derive(Debug, Clone, Copy, clap::ValueEnum)]
enum Method {
    WorkerPool,
    EncodeBatch,
    Both,
    /// Emulated encode_batch (rayon::scope + atomic-window queue + slot vec),
    /// Encodings sent back to main and dropped there. Sanity-anchor for
    /// `EmulDropWorker` — the only difference between them is the drop site.
    EmulDropMain,
    /// Emulated encode_batch identical to `EmulDropMain`, except each
    /// Encoding is consumed (read len + dropped) inside the worker thread
    /// instead of being shipped back to main. Tests sebpop's cross-thread
    /// free hypothesis (#1900 reply 2026-04-27): if cross-thread free is the
    /// dominant cost, this should approach `worker_pool` throughput.
    EmulDropWorker,
    /// Run all four (worker_pool, encode_batch, emul_drop_main, emul_drop_worker)
    /// in series and print a comparison block with ratios.
    Diag,
}

#[derive(Debug, Clone, Copy, clap::ValueEnum)]
enum DataMode {
    /// Original-issue.md script: random a-zA-Z, no whitespace.
    /// Yields essentially one giant pre-token per doc (very low cache hit rate).
    RandomLetters,
    /// Short words separated by spaces; vocabulary fixed by `--word-vocab-size`.
    /// Exercises the BPE cache (many short repeated pre-tokens).
    RepeatedWords,
}

#[derive(clap::Parser, Debug)]
#[command(version, about = "Canonical tokenizers#1900 reproducer")]
struct Args {
    /// Path to a tokenizer.json file
    #[arg(short = 't', long)]
    tokenizer: PathBuf,

    /// Number of synthetic documents
    #[arg(long, default_value = "10000")]
    count: usize,

    /// Bytes per synthetic document
    #[arg(long, default_value = "204800")]
    length: usize,

    /// Number of rayon worker threads (0 = num_cpus)
    #[arg(short = 'w', long, default_value = "0")]
    workers: usize,

    /// Threads sharing one tokenizer instance in the worker-pool method
    #[arg(long, default_value = "32")]
    threads_per_tokenizer: usize,

    /// Batch size for encode_batch
    #[arg(short = 'b', long, default_value = "1024")]
    batch_size: usize,

    /// Which method(s) to run
    #[arg(long, value_enum, default_value = "both")]
    method: Method,

    /// Data shape
    #[arg(long, value_enum, default_value = "random-letters")]
    data: DataMode,

    /// Vocabulary size for the repeated-words mode
    #[arg(long, default_value = "2048")]
    word_vocab_size: usize,

    /// Word length for the repeated-words mode
    #[arg(long, default_value = "8")]
    word_len: usize,

    /// PRNG seed for synthetic data
    #[arg(long, default_value = "42")]
    seed: u64,
}

fn generate_random_letters(count: usize, length: usize, seed: u64) -> Vec<String> {
    use rand::{Rng, SeedableRng};
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    eprintln!("[INFO] Generating {count} random-letters strings × {length} bytes");
    (0..count)
        .map(|_| {
            (0..length)
                .map(|_| {
                    let idx = rng.gen_range(0u8..52);
                    if idx < 26 { (b'a' + idx) as char } else { (b'A' + idx - 26) as char }
                })
                .collect()
        })
        .collect()
}

fn generate_repeated_words(
    count: usize,
    length: usize,
    seed: u64,
    vocab_size: usize,
    word_len: usize,
) -> Vec<String> {
    use rand::{Rng, SeedableRng};
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    eprintln!(
        "[INFO] Generating {count} repeated-words strings × {length} bytes (vocab={vocab_size}, word_len={word_len})"
    );
    let vocab: Vec<String> = (0..vocab_size)
        .map(|_| {
            (0..word_len)
                .map(|_| {
                    let idx = rng.gen_range(0u8..52);
                    if idx < 26 { (b'a' + idx) as char } else { (b'A' + idx - 26) as char }
                })
                .collect()
        })
        .collect();

    (0..count)
        .map(|_| {
            let mut s = String::with_capacity(length + word_len + 1);
            while s.len() < length {
                if !s.is_empty() {
                    s.push(' ');
                }
                s.push_str(&vocab[rng.gen_range(0..vocab.len())]);
            }
            s.truncate(length);
            s
        })
        .collect()
}

struct Stats {
    docs: AtomicUsize,
    tokens: AtomicU64,
    bytes: AtomicU64,
    start: Instant,
}

impl Stats {
    fn new() -> Self {
        Self {
            docs: AtomicUsize::new(0),
            tokens: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
            start: Instant::now(),
        }
    }
    fn add(&self, t: usize, b: usize) {
        self.docs.fetch_add(1, Ordering::Relaxed);
        self.tokens.fetch_add(t as u64, Ordering::Relaxed);
        self.bytes.fetch_add(b as u64, Ordering::Relaxed);
    }
    fn report(&self, label: &str) -> f64 {
        let elapsed = self.start.elapsed().as_secs_f64();
        let d = self.docs.load(Ordering::Relaxed);
        let t = self.tokens.load(Ordering::Relaxed);
        let b = self.bytes.load(Ordering::Relaxed) as f64;
        println!(
            "[{label}] docs={d} ({:.1}/s) tokens={t} ({:.1}/s) bytes={:.2}MiB ({:.2}MiB/s) elapsed={:.2}s",
            d as f64 / elapsed,
            t as f64 / elapsed,
            b / (1024.0 * 1024.0),
            b / (1024.0 * 1024.0) / elapsed,
            elapsed,
        );
        elapsed
    }
}

fn worker_pool(
    tokenizer: &Tokenizer,
    texts: &[String],
    num_workers: usize,
    threads_per_tokenizer: usize,
) -> Result<f64> {
    let stats = Stats::new();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_workers)
        .build()
        .context("rayon pool")?;

    let json = tokenizer.to_string(false).map_err(|e| anyhow::anyhow!("serialize: {e}"))?;
    let json = Arc::new(json);

    let num_groups = num_workers.div_ceil(threads_per_tokenizer);
    eprintln!("[INFO] worker_pool: {num_workers} workers, {num_groups} tokenizer groups");
    let tokenizers: Vec<Arc<Tokenizer>> = (0..num_groups)
        .map(|_| Arc::new(Tokenizer::from_bytes(json.as_bytes()).expect("clone tokenizer")))
        .collect();
    let tokenizers = Arc::new(tokenizers);

    let counter = Arc::new(AtomicUsize::new(0));

    pool.install(|| {
        texts.par_iter().for_each(|text| {
            thread_local! {
                static THREAD_ID: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
            }
            let tid = THREAD_ID.with(|c| {
                if let Some(v) = c.get() {
                    v
                } else {
                    let v = counter.fetch_add(1, Ordering::Relaxed);
                    c.set(Some(v));
                    v
                }
            });
            let group = tid / threads_per_tokenizer.max(1);
            let tok = &tokenizers[group.min(tokenizers.len() - 1)];
            if let Ok(enc) = tok.encode(text.as_str(), false) {
                stats.add(enc.get_ids().len(), text.len());
            }
        });
    });

    Ok(stats.report("worker_pool"))
}

fn encode_batch(tokenizer: &Tokenizer, texts: &[String], batch_size: usize) -> Result<f64> {
    let stats = Stats::new();
    for chunk in texts.chunks(batch_size) {
        let inputs: Vec<&str> = chunk.iter().map(|s| s.as_str()).collect();
        let encs = tokenizer
            .encode_batch(inputs, false)
            .map_err(|e| anyhow::anyhow!("encode_batch: {e}"))?;
        for (i, e) in encs.iter().enumerate() {
            stats.add(e.get_ids().len(), chunk[i].len());
        }
    }
    Ok(stats.report("encode_batch"))
}

/// Emulated `encode_batch` that mirrors fix2's `run_batch` shape (rayon::scope
/// + atomic-window queue + per-slot ResultVec) but uses only public
/// `Tokenizer::encode`.  Two modes, switched by `drop_on_worker`:
///
/// * `false` ("drop-on-main"): each worker writes its `Encoding` into a
///   pre-allocated slot vec; after the scope ends, main thread iterates the
///   slots, reads stats, and drops the `Encoding`s.  Free path runs on a
///   different thread from alloc.
/// * `true` ("drop-on-worker"): each worker reads `get_ids().len()` and drops
///   its `Encoding` immediately, never returning it to main.  Free path runs
///   on the allocating thread.
///
/// All other code (queue, scope, encode call) is byte-identical between the
/// two modes.  This isolates the cross-thread-free cost claimed in sebpop's
/// 2026-04-27 reply on #1900.
fn encode_batch_emulated(
    tokenizer: &Tokenizer,
    texts: &[String],
    batch_size: usize,
    num_workers: usize,
    drop_on_worker: bool,
) -> Result<f64> {
    let label = if drop_on_worker { "emul_drop_worker" } else { "emul_drop_main" };
    let stats = Stats::new();

    // Use a dedicated rayon pool so the scope sees `num_workers` workers,
    // matching the global pool that real `encode_batch` runs on.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_workers)
        .build()
        .context("rayon pool")?;

    pool.install(|| {
        for chunk in texts.chunks(batch_size) {
            let n = chunk.len();
            if n == 0 {
                continue;
            }
            let num_threads = num_workers.min(n);
            let queue = BatchWorkQueue::new(n, num_threads);

            if drop_on_worker {
                // No slot vec: each worker reads len + drops Encoding locally.
                rayon::scope(|s| {
                    for _ in 0..num_threads {
                        let queue = &queue;
                        let stats = &stats;
                        s.spawn(move |_| {
                            while let Some((start, end)) = queue.claim_window() {
                                for i in start..end {
                                    let text = chunk[i].as_str();
                                    if let Ok(enc) = tokenizer.encode(text, false) {
                                        // Read stats BEFORE drop; Encoding goes
                                        // out of scope at the end of the loop
                                        // body, so its `Vec<u32>` allocations
                                        // are freed on the worker thread.
                                        stats.add(enc.get_ids().len(), text.len());
                                        // explicit drop, for clarity
                                        drop(enc);
                                    }
                                }
                            }
                        });
                    }
                });
            } else {
                // Slot vec — Encodings travel back to main, freed on main.
                let results: ResultVec<Encoding> = ResultVec::new(n);
                rayon::scope(|s| {
                    for _ in 0..num_threads {
                        let queue = &queue;
                        let results = &results;
                        s.spawn(move |_| {
                            while let Some((start, end)) = queue.claim_window() {
                                for i in start..end {
                                    let text = chunk[i].as_str();
                                    if let Ok(enc) = tokenizer.encode(text, false) {
                                        results.set(i, enc);
                                    }
                                }
                            }
                        });
                    }
                });
                // Iterate + drop on main, exactly like the user code in
                // `encode_batch` above.
                let encs = results.into_vec();
                for (i, e) in encs.iter().enumerate() {
                    stats.add(e.get_ids().len(), chunk[i].len());
                }
                // `encs` dropped here on main thread — this is the cross-thread free.
            }
        }
    });

    Ok(stats.report(label))
}

fn main() -> Result<()> {
    use clap::Parser;
    let args = Args::parse();
    let workers = if args.workers == 0 { num_cpus::get() } else { args.workers };

    println!("[INFO] tokenizers crate path: see Cargo.toml");
    println!("[INFO] workers={workers}, threads_per_tokenizer={}, batch_size={}",
             args.threads_per_tokenizer, args.batch_size);

    let tokenizer = Tokenizer::from_file(&args.tokenizer)
        .map_err(|e| anyhow::anyhow!("load tokenizer: {e}"))?;

    let texts = match args.data {
        DataMode::RandomLetters => generate_random_letters(args.count, args.length, args.seed),
        DataMode::RepeatedWords => generate_repeated_words(
            args.count,
            args.length,
            args.seed,
            args.word_vocab_size,
            args.word_len,
        ),
    };
    let total_mb: f64 = texts.iter().map(|s| s.len() as f64).sum::<f64>() / (1024.0 * 1024.0);
    println!("[INFO] generated {} docs, total {:.2} MiB", texts.len(), total_mb);

    // Warm-up: tokenize one doc with each method to load any per-process state.
    let _ = tokenizer.encode(texts[0].as_str(), false);
    let _ = tokenizer.encode_batch(vec![texts[0].as_str()], false);

    let (wp, eb) = match args.method {
        Method::WorkerPool => (Some(worker_pool(&tokenizer, &texts, workers, args.threads_per_tokenizer)?), None),
        Method::EncodeBatch => (None, Some(encode_batch(&tokenizer, &texts, args.batch_size)?)),
        Method::Both => {
            let a = worker_pool(&tokenizer, &texts, workers, args.threads_per_tokenizer)?;
            let b = encode_batch(&tokenizer, &texts, args.batch_size)?;
            (Some(a), Some(b))
        }
        Method::EmulDropMain => {
            let t = encode_batch_emulated(&tokenizer, &texts, args.batch_size, workers, false)?;
            (None, Some(t))
        }
        Method::EmulDropWorker => {
            let t = encode_batch_emulated(&tokenizer, &texts, args.batch_size, workers, true)?;
            (Some(t), None) // park in `wp` slot purely so the comparison block doesn't fire
        }
        Method::Diag => {
            // Run all four in series; print a comparison block.
            let wp_t = worker_pool(&tokenizer, &texts, workers, args.threads_per_tokenizer)?;
            let eb_t = encode_batch(&tokenizer, &texts, args.batch_size)?;
            let dm_t = encode_batch_emulated(&tokenizer, &texts, args.batch_size, workers, false)?;
            let dw_t = encode_batch_emulated(&tokenizer, &texts, args.batch_size, workers, true)?;
            println!("\n=== Diag comparison ===");
            println!("worker_pool      : {:.2}s", wp_t);
            println!("encode_batch     : {:.2}s", eb_t);
            println!("emul_drop_main   : {:.2}s", dm_t);
            println!("emul_drop_worker : {:.2}s", dw_t);
            println!("encode_batch / worker_pool      : {:.2}x", eb_t / wp_t);
            println!("emul_drop_main / worker_pool    : {:.2}x", dm_t / wp_t);
            println!("emul_drop_worker / worker_pool  : {:.2}x", dw_t / wp_t);
            println!("emul_drop_main / emul_drop_worker (cross-thread-free overhead): {:.2}x", dm_t / dw_t);
            return Ok(());
        }
    };

    if let (Some(w), Some(e)) = (wp, eb) {
        println!("\n=== Comparison ===");
        println!("worker_pool : {:.2}s", w);
        println!("encode_batch: {:.2}s", e);
        println!("speedup (worker_pool / encode_batch): {:.2}x", e / w);
    }

    Ok(())
}
