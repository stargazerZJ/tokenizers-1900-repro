#!/usr/bin/env bash
# Download Qwen/Qwen2.5-7B-Instruct's tokenizer.json. Apache-2.0 licensed.
# Tries huggingface.co first (short timeout), falls back to hf-mirror.com if
# huggingface.co is unreachable from your network.
set -euo pipefail
cd "$(dirname "$0")"

URL_PRIMARY="https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/resolve/main/tokenizer.json"
URL_MIRROR="https://hf-mirror.com/Qwen/Qwen2.5-7B-Instruct/resolve/main/tokenizer.json"

if curl -fL --connect-timeout 5 "$URL_PRIMARY" -o qwen25-7b.tokenizer.json 2>/dev/null; then
  echo "[download] from huggingface.co"
else
  echo "[download] huggingface.co unreachable; falling back to hf-mirror.com"
  curl -fL "$URL_MIRROR" -o qwen25-7b.tokenizer.json
fi

ls -lh qwen25-7b.tokenizer.json
