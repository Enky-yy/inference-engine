#!/usr/bin/env python3
"""Download a model snapshot into ./models/<name>.

We deliberately pull *weights and tokenizer only* -- no PyTorch .bin files, no
training data, no ONNX exports. That is everything an inference engine needs.

Usage:
    python scripts/download_model.py                      # Qwen/Qwen3-0.6B
    python scripts/download_model.py --repo Qwen/Qwen3-0.6B --name Qwen3-0.6B
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPO = "Qwen/Qwen3-0.6B"

# Everything needed to run inference, and nothing else.
ALLOW_PATTERNS = [
    "*.json",
    "*.safetensors",
    "*.model",
    "*.txt",
    "tokenizer*",
    "vocab*",
    "merges*",
]


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=DEFAULT_REPO, help="HuggingFace repo id")
    ap.add_argument("--name", default=None, help="local folder name (default: repo tail)")
    args = ap.parse_args()

    name = args.name or args.repo.split("/")[-1]
    target = REPO_ROOT / "models" / name

    if (target / "config.json").exists() and list(target.glob("*.safetensors")):
        size = sum(f.stat().st_size for f in target.rglob("*") if f.is_file())
        print(f"Already present: {target} ({human(size)})")
        return

    target.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {args.repo} -> {target}")
    snapshot_download(
        repo_id=args.repo,
        local_dir=target,
        allow_patterns=ALLOW_PATTERNS,
        ignore_patterns=["*.bin", "*.pth", "*.gguf", "*.onnx*", "*.msgpack", "*.h5"],
    )

    # snapshot_download creates a symlink-style cache dir inside local_dir; drop it.
    for junk in (".cache",):
        p = target / junk
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)

    size = sum(f.stat().st_size for f in target.rglob("*") if f.is_file())
    print(f"Done: {target} ({human(size)})")
    for f in sorted(target.iterdir()):
        if f.is_file():
            print(f"  {f.name:32s} {human(f.stat().st_size):>10s}")


if __name__ == "__main__":
    main()
