#!/usr/bin/env bash
# Run repro_canonical against one of the three vendored tokenizers copies.
# Usage: ./run_bench.sh <baseline|fix1|fix2> [extra args...]
set -euo pipefail

cd "$(dirname "$0")"

variant="${1:?usage: run_bench.sh <baseline|fix1|fix2> [args]}"
shift

case "$variant" in
  baseline) vendor="vendor/tokenizers-baseline" ;;
  fix1)     vendor="vendor/tokenizers-fix1" ;;
  fix2)     vendor="vendor/tokenizers-fix2" ;;
  *) echo "unknown variant: $variant" >&2; exit 2 ;;
esac

# Rewrite the path the canonical bench depends on, then build.
# Use a non-greedy replacement: only swap the "tokenizers-*" segment of the path.
sed -i "s|tokenizers-[a-zA-Z0-9_]\+|$(basename "$vendor")|" repro_canonical/Cargo.toml

(cd repro_canonical && cargo build --release --quiet)

mkdir -p results
out="results/${variant}.log"
echo "[INFO] running variant=${variant}, log=${out}"
./repro_canonical/target/release/repro_canonical \
  --tokenizer data/qwen25-7b.tokenizer.json \
  "$@" 2>&1 | tee "${out}"
