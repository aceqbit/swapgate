"""Download an open model (GGUF) from Docker's official ai/ namespace. No account needed.

    python scripts/pull_model.py ai/qwen3:4b-instruct-2507-q4_K_M model.gguf
"""

import json
import subprocess
import sys
import urllib.request

REGISTRY = "https://registry-1.docker.io/v2"
ACCEPT = "application/vnd.oci.image.manifest.v1+json"


def get(url: str, headers: dict | None = None) -> dict:
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {})) as r:
        return json.load(r)


def main(ref: str, out: str) -> None:
    repo, tag = ref.split(":")
    token = get("https://auth.docker.io/token?service=registry.docker.io"
                f"&scope=repository:{repo}:pull")["token"]
    manifest = get(f"{REGISTRY}/{repo}/manifests/{tag}",
                   {"Authorization": f"Bearer {token}", "Accept": ACCEPT})
    layer = next(x for x in manifest["layers"]
                 if "gguf" in x["mediaType"] or "weight" in x["mediaType"])
    subprocess.run(["curl", "-sSL", "--fail", "-H", f"Authorization: Bearer {token}", "-o", out,
                    f"{REGISTRY}/{repo}/blobs/{layer['digest']}"], check=True)
    want = layer["digest"].split(":")[1]
    got = subprocess.run(["sha256sum", out], capture_output=True, text=True, check=True).stdout
    if not got.startswith(want):
        raise SystemExit("checksum mismatch")
    print(f"{ref} -> {out} ({layer['size'] / 1e9:.1f} GB, checksum ok)")


if __name__ == "__main__":
    main(*sys.argv[1:])
