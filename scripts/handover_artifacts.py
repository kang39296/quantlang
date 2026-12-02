"""Lossless, checkpoint-free transfer of measured scores; never runs inference."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

FORMAT = "quantlang-measured-score-bundle-v1"
REQUIRED = {"record_key", "token_hash", "model", "precision", "model_revision",
            "dataset_revision", "score_a", "score_b", "score_c", "score_d"}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(stream.read()).hexdigest()


def read_tables(files):
    # Early shards stored float64 and later shards float32. Widening retains
    # every measured value; a forced float32 cast could lose information.
    return pa.concat_tables([pq.ParquetFile(p).read() for p in files],
                            promote_options="permissive").combine_chunks().replace_schema_metadata(None)


def validate_table(table):
    if not REQUIRED.issubset(table.column_names):
        raise ValueError("Missing measured score or identity columns")
    keys = table["record_key"].to_pylist()
    if any(not isinstance(k, str) or not k for k in keys) or len(keys) != len(set(keys)):
        raise ValueError("Missing or duplicate inference keys")
    if table["token_hash"].null_count:
        raise ValueError("Missing token hashes")


def write_table(path, table):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(table, temporary, compression="zstd", row_group_size=2048)
    if not table.equals(pq.ParquetFile(temporary).read(), check_metadata=False):
        raise ValueError("Score values changed during serialization")
    temporary.replace(path)


def pack(root):
    destination = root / "results/handover"
    destination.mkdir(parents=True, exist_ok=True)
    entries = []
    for directory in sorted((root / "results/raw").glob("*/*")):
        files = sorted(directory.glob("*.parquet"))
        if not files:
            continue
        model, precision = directory.parent.name, directory.name
        print(f"Packing {model}/{precision}: {len(files)} shards", flush=True)
        table = read_tables(files)
        validate_table(table)
        if set(table["precision"].to_pylist()) != {precision}:
            raise ValueError("Precision does not match source directory")
        if {v.split("/")[-1] for v in table["model"].to_pylist()} != {model}:
            raise ValueError("Model does not match source directory")
        path = destination / f"{model}-{precision}.parquet"
        write_table(path, table)
        entries.append({"file": path.name, "model_directory": model, "precision": precision,
                        "rows": table.num_rows, "source_shards": len(files),
                        "source_bytes": sum(p.stat().st_size for p in files),
                        "bytes": path.stat().st_size, "sha256": sha256(path),
                        "model_revisions": sorted(set(table["model_revision"].to_pylist())),
                        "dataset_revisions": sorted(set(table["dataset_revision"].to_pylist()))})
        print(f"Verified all columns and values: {table.num_rows} rows, {path.stat().st_size} bytes", flush=True)
    if not entries:
        raise ValueError("No measured scores found; refusing an empty bundle")
    manifest = {"format": FORMAT, "total_rows": sum(e["rows"] for e in entries),
                "description": "All measured raw columns and values, compacted without inference; original shards retained locally",
                "entries": entries}
    path = destination / "manifest.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(path)
    return manifest


def verified_bundles(root):
    directory = root / "results/handover"
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["format"] != FORMAT:
        raise ValueError("Unsupported score bundle format")
    if not manifest["entries"] or sum(e["rows"] for e in manifest["entries"]) != manifest["total_rows"]:
        raise ValueError("Incorrect bundle row totals")
    seen = set()
    for entry in manifest["entries"]:
        model, precision = entry["model_directory"], entry["precision"]
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", model) or model in {".", ".."} or precision not in {"fp16", "nf4", "fp4"}:
            raise ValueError("Invalid bundle destination")
        if entry["file"] != f"{model}-{precision}.parquet" or (model, precision) in seen:
            raise ValueError("Invalid or repeated bundle entry")
        seen.add((model, precision))
        path = directory / entry["file"]
        if path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
            raise ValueError(f"Score bundle checksum mismatch: {path.name}")
        table = pq.ParquetFile(path).read()
        validate_table(table)
        if table.num_rows != entry["rows"] or set(table["precision"].to_pylist()) != {precision}:
            raise ValueError("Bundle identity or row count mismatch")
        if {v.split("/")[-1] for v in table["model"].to_pylist()} != {model}:
            raise ValueError("Bundle model identity mismatch")
        yield entry, table


def restore(root):
    # Check every checksum before creating any raw files.
    bundles = list(verified_bundles(root))
    added = 0
    for entry, table in bundles:
        directory = root / "results/raw" / entry["model_directory"] / entry["precision"]
        files = sorted(directory.glob("*.parquet"))
        if files:
            existing = read_tables(files)
            validate_table(existing)
            old = existing.to_pandas().set_index("record_key")
            new = table.to_pandas().set_index("record_key")
            overlap = old.index.intersection(new.index)
            columns = sorted(set(old.columns) | set(new.columns))
            try:
                pd.testing.assert_frame_equal(old.reindex(index=overlap, columns=columns),
                                              new.reindex(index=overlap, columns=columns),
                                              check_dtype=False, check_exact=True)
            except AssertionError as error:
                raise ValueError("Existing scores conflict with the bundle; no overwrite allowed") from error
            table = table.filter(pc.invert(pc.is_in(table["record_key"], value_set=existing["record_key"])))
        if table.num_rows:
            path = directory / f"handover-{entry['sha256'][:16]}.parquet"
            if path.exists():
                raise ValueError("Restore destination already exists; refusing overwrite")
            write_table(path, table)
            added += table.num_rows
        print(f"{entry['model_directory']}/{entry['precision']}: restored {table.num_rows}, already present {entry['rows'] - table.num_rows}", flush=True)
    return added


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["pack", "verify", "restore"])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    if args.action == "pack":
        manifest = pack(args.root)
        print(f"Packed {manifest['total_rows']} measured scores")
    elif args.action == "restore":
        print(f"Restored {restore(args.root)} previously absent measured scores")
    else:
        count = sum(table.num_rows for _, table in verified_bundles(args.root))
        print(f"Verified {count} measured scores; no model or GPU required")


if __name__ == "__main__":
    main()
