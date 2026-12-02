#!/usr/bin/env python3
"""Collect/freeze or revalidate the complete AI cross-review evidence bundle."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quantlang import ROOT
from quantlang.ai_review import collect_ai_review, load_validated_ai_review, validate_ai_review_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["collect", "validate"])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    if args.command == "collect":
        result = collect_ai_review(args.run, root=args.root, manifest_path=args.manifest)
    else:
        result = validate_ai_review_run(args.run, root=args.root)["verification"]
        manifest = args.manifest or args.root / "manifests/paraphrase-ai-review.json"
        if manifest.exists():
            _, provenance = load_validated_ai_review(manifest, root=args.root)
            result["evidence_manifest_sha256"] = provenance["evidence_manifest_sha256"]
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
