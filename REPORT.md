# Reproduction of huggingface/tokenizers#1900 against PRs #2028 and #2029

## Setup

- Host: 128-core dual-socket Intel Xeon Platinum 8375C, 2 NUMA nodes (0-31,64-95 / 32-63,96-127), 2 TiB RAM, no container limits.
- Tokenizer: `Qwen/Qwen2.5-7B-Instruct` (`data/qwen25-7b.tokenizer.json`).
- Reproducer: `repro_canonical/src/main.rs`, modeled on the script in [issue #1900](https://github.com/huggingface/tokenizers/issues/1900) (uses only public `Tokenizer::encode` / `Tokenizer::encode_batch` API). Two methods compared:
  - **`worker_pool`**: explicit `rayon::ThreadPoolBuilder::new().num_threads(W).build()`, then `texts.par_iter().for_each(|t| tok.encode(t, false))`. With `--threads-per-tokenizer M`, a thread routes to one of `ceil(W/M)` cloned tokenizer instances.
  - **`encode_batch`**: vanilla `Tokenizer::encode_batch(texts, false)`, called per chunk of `--batch-size`.
- Three vendored copies of `huggingface/tokenizers` under `vendor/`, set up by `./setup.sh`:
  - `tokenizers-baseline` — commit `618eb38` (parent of #2028 — no fix)
  - `tokenizers-fix1`     — commit `bcdd25b9` (#2028 merged into main)
  - `tokenizers-fix2`     — `bcdd25b9` + the patch from PR #2029

## Headline result

**Neither fix closes the encode_batch / worker-pool gap on this workload.**
Both PRs together only narrow `encode_batch` by ~10–22%; `worker_pool` (manual sharding) remains 2.8–5.5× faster than `encode_batch` across all variants tested.

## Workload A — issue #1900's reproducer script (random ASCII letters)

`-w 120 --threads-per-tokenizer 32 -b 1024 --count 10000 --length 204800 --data random-letters`

| Variant                | worker_pool | encode_batch | gap   |
|------------------------|-------------|--------------|-------|
| baseline (618eb38)     | 16.83 s     | 42.16 s      | 2.51× |
| +#2028 (bcdd25b9)      | 15.32 s     | 44.30 s      | 2.89× |
| +#2028 +#2029 (sebpop) | 15.76 s     | 44.15 s      | 2.80× |

`encode_batch` is essentially unchanged across variants. The ~10% noise in `worker_pool` is run-to-run jitter (re-runs of fix2 produced 15.73 / 16.49 s).

The gap reported on #1900 (~3×) reproduces; neither fix moves the needle.

## Workload B — repeated-words (cache-friendly: many short repeated pre-tokens)

`-w 120 --threads-per-tokenizer 32 -b 1024 --count 5000 --length 102400 --data repeated-words --word-vocab-size 2048 --word-len 8`

| Variant                | worker_pool | encode_batch | gap   | encode_batch Δ vs baseline |
|------------------------|-------------|--------------|-------|---------------------------|
| baseline               | 5.93 s      | 26.16 s      | 4.41× | —                         |
| +#2028                 | 5.66 s      | 23.44 s      | 4.14× | +12% throughput           |
| +#2028 +#2029          | 5.69 s      | 21.39 s      | 3.76× | +22% throughput           |

This is the workload where the fixes are *supposed* to shine (the BPE cache fires). #2028+#2029 give a real but modest improvement to `encode_batch`. The gap to `worker_pool` shrinks from 4.41× to 3.76× — still very far from "matches or exceeds."

## Probes that explain why

All on `+#2028 +#2029`, repeated-words workload:

- **The gap is not about per-instance cache sharding.** With `--threads-per-tokenizer 120` (all 120 threads share one tokenizer), `worker_pool` actually gets *faster* (4.53 s, gap = 5.52×). After #2028 every thread has its own thread-local cache, so a single shared `Tokenizer` is enough.
- **`encode_batch` is sensitive to batch size.** Holding all `Encoding`s for a chunk allocates a lot:

  | batch_size | encode_batch elapsed |
  |------------|----------------------|
  | 64         | 17.83 s              |
  | 256        | 16.37 s              |
  | 1024       | 21.02 s              |
  | 5000       | 21.63 s              |

  Smaller batches (256) help by ~18%, but even at the best batch size `encode_batch` is still ~3.6× slower than `worker_pool`.

## Interpretation

The remaining gap between `encode_batch` and the manual worker-pool path is explained neither by the BPE cache `RwLock` (#2028) nor by rayon's parallel-iterator dispatch (#2029) on this hardware / workload combination:

- On Workload A (long pre-tokens, near-zero cache hits) #2028 has no surface to improve and #2029's per-item dispatch cost is dwarfed by inner BPE work.
- On Workload B (cache-friendly), #2028 and #2029 do help in absolute terms (consistent with the +47–62% / +13–15% reported on aarch64 in the PRs), but the gap to `worker_pool` is much larger than what either patch removes.

The diagnostics below pin down the actual cause.

---

## Diagnostics — testing sebpop's 2026-04-27 reply

In the 2026-04-27 reply on #1900 sebpop attributed the residual 3.6–5.5× gap
to two effects: **(1)** per-scope rayon wake/sleep traffic (each `encode_batch`
call issues one `rayon::scope` per chunk, waking every worker), and **(2)**
cross-thread free of `Encoding` (allocated by workers, freed on main when the
caller iterates the returned `Vec<Encoding>`). This section tests both.

All runs below are on `+#2028 +#2029` (`vendor/tokenizers-fix2`), 120 workers
on 128 cores. Reproducer extends the bench with `--method emul-drop-main |
emul-drop-worker | diag`.

### Drop-site A/B (the central experiment)

The bench ships an `encode_batch_emulated` that mirrors fix2's
`run_batch` shape (`rayon::scope` + atomic-window queue + per-slot `ResultVec`)
but uses only public `Tokenizer::encode`. It has two modes that differ **only
in where the `Encoding` is dropped**:

- `emul_drop_main`: workers write each `Encoding` into a slot vec; main
  iterates and drops them. (Same lifetime as upstream `encode_batch`.)
- `emul_drop_worker`: workers read `get_ids().len()` and drop locally.

Sanity check: `emul_drop_main` should match real `encode_batch`. It does
(within 1–3%), confirming the emulation is faithful — so any time difference
between `emul_drop_main` and `emul_drop_worker` is attributable to drop-site
alone.

| Workload         | worker_pool | encode_batch | emul_drop_main | emul_drop_worker | drop-site overhead (main / worker) |
|------------------|-------------|--------------|-----------------|------------------|-------------------------------------|
| random-letters   | 15.93 s     | 41.93 s      | 42.35 s         | **15.25 s**      | **2.78×**                           |
| repeated-words   |  5.27 s     | 20.53 s      | 21.06 s         |  **3.96 s**      | **5.32×**                           |

`emul_drop_worker` matches (or beats) `worker_pool` on both workloads. **The
entire `encode_batch`-vs-`worker_pool` gap is explained by where the
`Encoding` is freed.** Sebpop's claim (2) is fully corroborated.

Reproduce: `./run_bench.sh fix2 -w $(nproc) --threads-per-tokenizer 32 -b 1024 --method diag`
(prints the four-row comparison block at the end). Switch `--data
repeated-words` for the second row.

### Allocator swap (mimalloc, jemalloc)

> The numbers below were collected with one-off `LD_PRELOAD=...` invocations
> of the same bench binary (no allocator-specific build needed). See the
> README's "Allocator one-liners" section for reproducer commands.

random-letters:

| Allocator | worker_pool | encode_batch | emul_drop_main | emul_drop_worker | drop-site overhead |
|-----------|-------------|--------------|----------------|------------------|--------------------|
| glibc     | 15.93 s     | 41.93 s      | 42.35 s        | 15.25 s          | 2.78×              |
| mimalloc  | 16.69 s     | 47.37 s      | 50.82 s        | 15.31 s          | 3.32×              |
| jemalloc  | 14.92 s     | 30.16 s      | 27.89 s        | 14.06 s          | **1.98×**          |

repeated-words:

| Allocator | worker_pool | encode_batch | emul_drop_main | emul_drop_worker | drop-site overhead |
|-----------|-------------|--------------|----------------|------------------|--------------------|
| glibc     |  5.27 s     | 20.53 s      | 21.06 s        |  3.96 s          | 5.32×              |
| mimalloc  |  3.47 s     | 10.25 s      | 10.87 s        |  2.89 s          | 3.76×              |
| jemalloc  |  3.51 s     |  6.04 s      |  5.92 s        |  2.85 s          | **2.07×**          |

Two takeaways:

- **jemalloc materially closes the gap.** Cross-thread-free overhead drops
  to ~2× (from glibc's 2.8–5.3×). `encode_batch` wall time falls 28% on
  random-letters and 71% on repeated-words. This is consistent with
  jemalloc's per-arena background tcache flushing (cross-thread-free
  payloads land in a per-arena bin with much less mutex contention than
  glibc's arena lock).
- **mimalloc is mixed.** On the cache-friendly workload it speeds
  *everything* up, but the cross-thread-free **ratio** stays high — and on
  random-letters, `emul_drop_main` is actually worse than glibc. mimalloc
  defers cross-thread frees onto a per-heap concurrent free list, which
  helps when allocation pressure also drops, but does not eliminate the
  drop-site asymmetry.

In all three allocators the qualitative result is the same: **drop-on-worker
matches worker_pool; drop-on-main does not.** The choice of allocator
controls the *magnitude* of the asymmetry, not its existence.

### `MALLOC_ARENA_MAX` sweep (glibc only)

> Reproduce by prefixing `run_bench.sh` with `MALLOC_ARENA_MAX=N` (see
> README's `MALLOC_ARENA_MAX` one-liner section).

Encode_batch on the random-letters workload, varying glibc's arena cap:

| `MALLOC_ARENA_MAX` | encode_batch elapsed |
|--------------------|----------------------|
| 1                  | 1274.60 s            |
| 8                  |  236.02 s            |
| 32                 |   51.50 s            |
| 128 (default)      |   41.88 s            |

With one arena, every cross-thread free serializes through one mutex; the
slowdown is catastrophic at 120 threads. The default (`8 × ncpus`, capped at
`128`) is the only thing keeping the asymmetry to ~2.8× rather than ~30×.
This is the mechanical signature of "free runs on a different thread than
alloc": cost goes as a function of arena contention, not allocator quality
per se.

### Scope-wakeup probe (sebpop's claim (1))

> Tracepoints (`syscalls:sys_enter_futex`) require elevated privileges on
> the host the report's numbers were collected on
> (`/proc/sys/kernel/perf_event_paranoid = 4`), so `perf record -e syscalls:`
> wasn't available. Used `strace -f -c -e trace=futex` instead. Reproduce
> with: `strace -f -c -e trace=futex ./run_bench.sh fix2 --method encode-batch
> --count 500 --length 51200 -w 120 -b <BATCH>`. strace adds heavy overhead so
> its elapsed-time numbers from these runs are *not* meaningful, but the
> syscall counts are reliable.

500 docs × 51200 B, `-w 120`, varying batch size:

| batch_size | num chunks | futex syscalls (process-wide) |
|------------|------------|-------------------------------|
| 64         | 8          | 13,702                        |
| 256        | 2          |  6,054                        |
| 1024       | 1          |  3,772                        |
| 5000       | 1          |  3,012                        |

Each additional `rayon::scope` adds ~1,500 futex calls — roughly one
wake+sleep per active worker. The scaling is approximately linear in the
number of chunks, exactly as sebpop predicted: per-scope wake/sleep traffic
is `O(num_workers × num_scopes)`.

But the U-shaped batch-size sweep from the headline section
(b=64 → 17.83 s, b=256 → 16.37 s, b=1024 → 21.02 s, b=5000 → 21.63 s) does
**not** track futex count monotonically: futex count *decreases* from b=256
to b=5000 while elapsed time *increases*. So at b ≥ 1024 the dominant cost
flips from per-scope wake/sleep to per-chunk memory pressure (more
`Encoding`s alive at once at the moment the main thread frees them). This
is the crossover sebpop described.

### Summary — what sebpop got right, and what to do about it

- **Cross-thread free (claim 2): confirmed.** It is the entire
  `encode_batch`/`worker_pool` gap on this hardware. Recycling `Encoding`
  buffers (or returning them to a worker-local freelist) would close it.
- **Per-scope wake/sleep (claim 1): confirmed mechanism, but second-order
  on this hardware.** Real, scales with chunk count, but only dominates at
  small batch sizes where memory pressure is also low. A persistent
  barrier-based pool that issues one wake-up for the whole call (instead of
  one per chunk) would help most on small-batch workloads.
- **Allocator angle:** users running tokenizers under glibc with
  `encode_batch` on many-core x86_64 will see most of the gap close just
  by switching to jemalloc — useful as a near-term workaround while the
  upstream fixes land. mimalloc helps less on this workload.

## Reproducing the numbers

See `README.md` for variant/method/workload reference and one-line commands.
The headline tables come from `--method both` runs against each of the three
`run_bench.sh` variants (`baseline`, `fix1`, `fix2`); the diagnostics tables come
from `--method diag` (drop-site A/B), `LD_PRELOAD=` (allocator swap), and
`MALLOC_ARENA_MAX=` (arena sweep) prefixes; the futex counts come from
`strace -f -c -e trace=futex` against the bench binary.
