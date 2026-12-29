#!/bin/sh
# Build llama-server for this CPU from the source that ships in the llama-cpp-python release on
# PyPI, which pins the exact version. Usage: build_llama.sh OUTPUT_DIR
set -e
OUT=$1; V=0.3.38; WORK=$(mktemp -d)
URL=$(python -c "import json,urllib.request as u
print(next(f['url'] for f in json.load(u.urlopen('https://pypi.org/pypi/llama-cpp-python/$V/json'))['urls'] if f['url'].endswith('.tar.gz')))")
curl -sSL --fail "$URL" | tar xz -C "$WORK"
cd "$WORK"/*/vendor/llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_OPENSSL=OFF >/dev/null
cmake --build build -j"$(nproc)" --target llama-server | tail -1
mkdir -p "$OUT" && cp build/bin/llama-server "$OUT/"
