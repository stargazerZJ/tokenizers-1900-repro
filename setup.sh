#!/usr/bin/env bash
# Fetch and prepare the three vendored tokenizers trees that run_bench.sh
# switches between. Idempotent: tarballs are cached in .cache/, vendor trees
# are wiped and re-extracted on each run.
set -euo pipefail

cd "$(dirname "$0")"

# Pinned shas, matching what the report's numbers were reproduced against:
BASELINE_SHA=618eb38      # parent of huggingface/tokenizers#2028
FIX1_SHA=bcdd25b9         # #2028 merged into main

mkdir -p vendor .cache

fetch() {
  local sha="$1" dest="$2"
  local tarball=".cache/${sha}.tar.gz"
  if [[ ! -f "$tarball" ]]; then
    echo "[setup] fetching huggingface/tokenizers @ $sha"
    # codeload.github.com works even where github.com:443 is firewalled.
    curl -fL "https://codeload.github.com/huggingface/tokenizers/tar.gz/${sha}" -o "$tarball"
  else
    echo "[setup] using cached $tarball"
  fi
  rm -rf "$dest"
  mkdir -p "$dest"
  tar -xzf "$tarball" -C "$dest" --strip-components=1
}

fetch "$BASELINE_SHA" vendor/tokenizers-baseline
fetch "$FIX1_SHA"     vendor/tokenizers-fix1

# fix2 = fix1 + the patch from PR #2029 (sebpop's open PR).
echo "[setup] building vendor/tokenizers-fix2 (= fix1 + PR #2029)"
rm -rf vendor/tokenizers-fix2
cp -r vendor/tokenizers-fix1 vendor/tokenizers-fix2
( cd vendor/tokenizers-fix2 && patch -p1 < ../../.cache/pr2029.diff )

# Tokenizer file: only fetch if missing, and try huggingface.co first with a
# short timeout, falling back to hf-mirror.com (the latter is what works in
# environments where huggingface.co is blocked).
if [[ ! -f data/qwen25-7b.tokenizer.json ]]; then
  echo "[setup] downloading tokenizer.json"
  bash data/download.sh
else
  echo "[setup] using existing data/qwen25-7b.tokenizer.json"
fi

cat <<'EOF'

[setup] done.

Try:
  ./run_bench.sh fix2 -w $(nproc) --threads-per-tokenizer 32 -b 1024 --method diag

See README.md for the full list of variants and methods, and REPORT.md for
the headline findings.
EOF
