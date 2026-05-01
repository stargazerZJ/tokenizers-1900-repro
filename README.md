# tokenizers-1900-repro

A standalone reproducer for [huggingface/tokenizers#1900][issue-1900] —
"`Tokenizer::encode_batch` is several times slower than a manual rayon
worker pool over `Tokenizer::encode` on many-core x86_64."

The bench compares two API shapes a real user can write today:

- **`worker_pool`**: `rayon::ThreadPoolBuilder` + `par_iter().for_each(...)`
  consuming each `Encoding` inside the closure (allocated and freed on the
  same worker thread).
- **`encode_batch`**: stock `Tokenizer::encode_batch(texts, false)` per chunk,
  returning `Vec<Encoding>` to the caller (allocated on workers, freed on
  main).

…plus a drop-site A/B (`emul-drop-main` vs `emul-drop-worker`) that mirrors
upstream `encode_batch`'s scope/queue shape but lets you control where the
`Encoding` is dropped. This isolates the cross-thread-free cost identified
in @sebpop's 2026-04-27 reply on #1900.

Findings against `huggingface/tokenizers` PRs [#2028][pr-2028] (merged) and
[#2029][pr-2029] (open) on a 128-core dual-socket Xeon 8375C are in
[REPORT.md](REPORT.md). Headline: neither fix closes the gap on this
hardware; the residual 2.8–5.3× difference is explained entirely by glibc's
cross-thread-free path.

[issue-1900]: https://github.com/huggingface/tokenizers/issues/1900
[pr-2028]: https://github.com/huggingface/tokenizers/pull/2028
[pr-2029]: https://github.com/huggingface/tokenizers/pull/2029

## Quick start

```bash
./setup.sh   # fetch tarballs of the three vendored tokenizers trees + tokenizer.json
./run_bench.sh fix2 -w $(nproc) --threads-per-tokenizer 32 -b 1024 --method diag
```

`setup.sh` is idempotent (tarballs cached under `.cache/`). On a 128-core
host the diag run takes ~90 s end-to-end against `--data random-letters`.
For a quick smoke test on a small box:

```bash
./run_bench.sh fix2 -w 8 --threads-per-tokenizer 8 -b 256 \
  --count 200 --length 8192 --method diag
```

Numbers are most informative on Linux + glibc. macOS / musl / non-x86_64 will
exhibit the same *direction* but different *magnitudes*; see "Limitations".

## Variants (`run_bench.sh <variant>`)

| Variant    | Tokenizers commit | What it represents                                  |
|------------|-------------------|-----------------------------------------------------|
| `baseline` | `618eb38`         | Parent of #2028 — no fix.                           |
| `fix1`     | `bcdd25b9`        | #2028 merged into main (BPE cache `RwLock` fix).    |
| `fix2`     | `bcdd25b9` + diff | `fix1` plus the patch from PR #2029 (sebpop, scope/queue rework). |

`run_bench.sh` rewrites `repro_canonical/Cargo.toml`'s `tokenizers` path
dependency before `cargo build --release`, so each variant is a fresh build
against the corresponding vendor tree.

## What the bench measures (`--method`)

| `--method`           | What it does                                                        |
|----------------------|---------------------------------------------------------------------|
| `worker-pool`        | `par_iter().for_each(|t| tok.encode(t, false))` — drops on worker.  |
| `encode-batch`       | Stock `Tokenizer::encode_batch(texts, false)` per chunk.            |
| `both`               | Both of the above, in series, with a comparison block.              |
| `emul-drop-main`     | Emulated `encode_batch` (rayon::scope + atomic-window queue + slot vec) where the `Encoding` is shipped back to main and dropped there. Sanity-anchor: should match real `encode_batch` to within ~3%. |
| `emul-drop-worker`   | Same scope/queue code as `emul-drop-main`; the only difference is that each `Encoding` is consumed (read len, then dropped) inside the worker thread. Isolates the cross-thread-free cost. |
| `diag` *(recommended)* | Runs all four above in one process and prints a comparison block with ratios. This is the single most informative invocation — it reproduces every headline number in [REPORT.md](REPORT.md)'s drop-site A/B section in one go. |

## Workloads (`--data`)

- **`random-letters`** — random a-zA-Z, no whitespace. Yields one giant
  pre-token per doc; near-zero BPE cache hit rate. Exercises the encode hot
  path.
- **`repeated-words`** — short pseudo-words (vocabulary fixed by
  `--word-vocab-size`, length by `--word-len`) separated by spaces. Many
  short repeated pre-tokens; cache fires aggressively. Exercises the cache
  + memory-pressure path.

The two workloads respond very differently to the fixes (see
[REPORT.md](REPORT.md)); always run both before drawing conclusions.

## Reproducing the report

The headline `worker_pool` vs `encode_batch` table per variant:

```bash
for v in baseline fix1 fix2; do
  ./run_bench.sh "$v" -w 120 --threads-per-tokenizer 32 -b 1024 \
    --count 10000 --length 204800 --data random-letters --method both
done
# Repeat with --data repeated-words --count 5000 --length 102400 \
#   --word-vocab-size 2048 --word-len 8
```

The drop-site A/B (the experiment that confirms cross-thread free is
the entire residual gap):

```bash
./run_bench.sh fix2 -w 120 --threads-per-tokenizer 32 -b 1024 --method diag
./run_bench.sh fix2 -w 120 --threads-per-tokenizer 32 -b 1024 --method diag \
  --count 5000 --length 102400 --data repeated-words \
  --word-vocab-size 2048 --word-len 8
```

Adjust `-w` to your core count.

## Allocator one-liners

The cross-thread-free cost is allocator-dependent. Swap by `LD_PRELOAD`
without rebuilding:

```bash
# jemalloc (Debian/Ubuntu): apt install libjemalloc2
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2 \
  ./run_bench.sh fix2 -w $(nproc) --threads-per-tokenizer 32 -b 1024 --method diag

# mimalloc: apt install libmimalloc2.0  (or build from source)
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libmimalloc.so.2.0 \
  ./run_bench.sh fix2 -w $(nproc) --threads-per-tokenizer 32 -b 1024 --method diag
```

On the report's hardware, jemalloc roughly halves the cross-thread-free
overhead vs glibc; mimalloc is mixed (helps the cache-friendly workload,
slightly hurts random-letters). See [REPORT.md](REPORT.md)'s allocator-swap
table for the full numbers. Useful as a near-term workaround until upstream
fix lands.

## `MALLOC_ARENA_MAX` one-liner

To see the mechanical signature of arena-mutex contention on the
destination thread's free path (glibc only):

```bash
for n in 1 8 32 128; do
  MALLOC_ARENA_MAX=$n ./run_bench.sh fix2 -w $(nproc) -b 1024 \
    --method encode-batch
done
```

`MALLOC_ARENA_MAX=1` should produce a catastrophic slowdown (≈ 30× on the
report's box). See [REPORT.md](REPORT.md)'s arena-sweep table for the full numbers.

## Limitations / hardware

The numbers in [REPORT.md](REPORT.md) come from a 128-core dual-socket Intel
Xeon Platinum 8375C. The *direction* of the asymmetry — `worker_pool` faster
than `encode_batch` because of cross-thread free — should reproduce widely
on Linux + glibc + many cores. Magnitudes vary with core count, NUMA
topology, allocator, and workload shape. The bench is not a benchmark in the
criterion sense (single shot, no warm-up beyond one tokenize call); use
`--quick`-style small inputs for CI and the workload sizes from
[REPORT.md](REPORT.md) for serious measurement.

## Layout

```
.
├── README.md                       # this file
├── REPORT.md                       # full findings against #2028 / #2029
├── LICENSE                         # Apache-2.0
├── NOTICE                          # attribution for vendored upstream material
├── setup.sh                        # fetch + extract + patch the vendor trees
├── run_bench.sh                    # variant-switching wrapper around cargo run --release
├── repro_canonical/                # the bench itself (single Rust binary)
│   ├── Cargo.toml
│   └── src/main.rs
├── data/
│   └── download.sh                 # fetch qwen25-7b.tokenizer.json (hf-mirror fallback)
└── .cache/
    ├── pr2028.diff                 # cached for reference; setup.sh fetches the merged commit instead
    └── pr2029.diff                 # applied to vendor/tokenizers-fix2 by setup.sh
```

`vendor/`, `target/`, `*.tar.gz`, and the tokenizer file are gitignored.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
