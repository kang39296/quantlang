import hashlib
import json
import os
import time
import uuid
from pathlib import Path

import pandas as pd

KEY_FIELDS = ("dataset_revision", "sample_id", "language", "model_revision", "precision",
              "condition", "template_id", "prompt_hash", "protocol_version")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, default=str, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def freeze_json(path, value):
    path = Path(path)
    if path.exists():
        if load_json(path) != value:
            raise RuntimeError(f"Refusing to change frozen manifest: {path}")
    else:
        atomic_json(path, value)


def atomic_parquet(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_parquet(tmp, index=False)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


def event(path, **kwargs):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps({"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            **kwargs}, default=str, ensure_ascii=False) + "\n")
        f.flush()


def record_key(row):
    return digest({k: row[k] for k in KEY_FIELDS})


class ShardStore:
    """Atomic append-only shards; exact protocol/prompt identity controls resumption."""
    def __init__(self, directory, validate_tokens=False):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.keys = set()
        self.validate_tokens=validate_tokens
        self.token_hashes={}
        for p in sorted(self.directory.glob("*.parquet")):
            frame = pd.read_parquet(p, columns=["record_key","token_hash"] if validate_tokens else ["record_key"])
            values = frame.record_key.tolist()
            if len(values) != len(set(values)) or self.keys.intersection(values):
                raise ValueError(f"Duplicate inference keys in {p}")
            self.keys.update(values)
            if validate_tokens:
                self.token_hashes.update(zip(values,frame.token_hash))

    def already_complete(self,row):
        key=record_key(row)
        if key not in self.keys:
            return False
        if self.validate_tokens and (not isinstance(row.get("token_hash"),str) or self.token_hashes.get(key)!=row["token_hash"]):
            raise ValueError("Stored inference token hash differs; exact baseline reuse refused")
        return True

    def write(self, rows):
        if not rows:
            return
        keys = [record_key(r) for r in rows]
        if len(set(keys)) != len(keys) or self.keys.intersection(keys):
            raise ValueError("Duplicate inference write")
        records = [dict(r, record_key=k) for r, k in zip(rows, keys)]
        if self.validate_tokens and any(not isinstance(r.get("token_hash"),str) or not r["token_hash"] for r in rows):
            raise ValueError("Inference storage requires exact token hashes")
        frame = pd.DataFrame(records)
        for column in ["score_a", "score_b", "score_c", "score_d"]:
            if column in frame:
                frame[column] = frame[column].astype("float32")
        atomic_parquet(self.directory / f"{time.time_ns()}-{uuid.uuid4().hex[:8]}.parquet", frame)
        self.keys.update(keys)
        if self.validate_tokens:
            self.token_hashes.update((k,r["token_hash"]) for k,r in zip(keys,rows))


def read_shards(directory):
    files = sorted(Path(directory).glob("*.parquet"))
    if not files:
        return pd.DataFrame()
    frame = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    if frame.record_key.duplicated().any():
        raise ValueError("Duplicate raw inference keys")
    return frame
