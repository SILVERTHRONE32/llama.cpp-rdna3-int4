#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# INT4_KV: f16 or q8_0 (q8_0 needs -DGGML_CUDA_FA_QUANTS=q8_0-q8_0), INT4_CTX: context size,
# INT4_ALIAS: model name the server reports, INT4_CKPT: recurrent-state checkpoints kept in host RAM (0 = fastest prompt processing, more lets long chats reuse the cache)
kv="${INT4_KV:-f16}"
exec "$script_dir/run.sh" llama-server \
    --alias "${INT4_ALIAS:-qwen3.8-27b-int4}" --host 127.0.0.1 --port 8080 \
    -tb 12 -b 2048 -ub 512 -c "${INT4_CTX:-65536}" -np 1 -ctk "$kv" -ctv "$kv" -fa on \
    --metrics --perf --timeout 3600 --no-cache-idle-slots --cache-ram 0 \
    --ctx-checkpoints "${INT4_CKPT:-0}" --fit on --fit-target 664 --spec-type none "$@"
