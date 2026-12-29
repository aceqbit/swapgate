#!/bin/sh
# Download an open model and serve it with llama.cpp. Usage: serve_model.sh NAME IMAGE:TAG PORT
set -e
mkdir -p models
[ -f "models/$1.gguf" ] || python scripts/pull_model.py "$2" "models/$1.gguf"
SERVER=${LLAMA_SERVER:-llama-server}
nohup "$SERVER" -m "models/$1.gguf" --port "$3" -c "${CTX:-16384}" -np "${SLOTS:-6}" -t "$(nproc)" \
  --jinja --cache-ram "${CACHE_MB:-2000}" > "models/$1.log" 2>&1 &
for i in $(seq 120); do curl -sf "localhost:$3/health" >/dev/null && exit 0; sleep 1; done
tail -20 "models/$1.log"; exit 1
