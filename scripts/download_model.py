"""Download a pinned checkpoint or just tokenizer/config files for reanalysis."""
import argparse

import quantlang
from quantlang import ROOT
from quantlang.io import load_json
from huggingface_hub import snapshot_download

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--tokenizer-only", action="store_true")
    args = parser.parse_args()
    revisions = load_json(ROOT / "manifests/access.json")["models"]
    if args.model not in revisions or not revisions[args.model].get("revision"):
        parser.error("Model must have a pinned revision in manifests/access.json")
    patterns = ["*.json", "*.txt", "*.model", "*.jinja", "LICENSE", "README.md"]
    if not args.tokenizer_only:
        patterns.append("*.safetensors")
    # Hugging Face handles the user's own optional HF_TOKEN/cache credentials.
    # Never read another user's token path or persist credentials in this repo.
    print(snapshot_download(args.model, revision=revisions[args.model]["revision"],
                            allow_patterns=patterns, max_workers=2))


if __name__ == "__main__":
    main()
