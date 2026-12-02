import importlib.util
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from quantlang.io import ShardStore, read_shards, record_key

SPEC = importlib.util.spec_from_file_location(
    "handover_artifacts", Path(__file__).resolve().parents[1] / "scripts/handover_artifacts.py")
handover = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(handover)


def measured_row(sid):
    row = {"sample_id": sid, "language": "en", "subject": "synthetic-test",
           "model": "test/model", "model_revision": "model-revision",
           "dataset_revision": "data-revision", "precision": "fp16",
           "condition": "original", "template_id": "none", "prompt_hash": sid,
           "protocol_version": "unit-test", "token_hash": "tokens-" + sid,
           "score_a": 1.25, "score_b": -0.5, "score_c": 0.0, "score_d": 2.0,
           "prompt_text": "질문 " + sid, "correct": False, "input_tokens": 13}
    return dict(row, record_key=record_key(row))


def study(tmp_path):
    source, clone = tmp_path / "source", tmp_path / "clone"
    raw = source / "results/raw/model/fp16"
    raw.mkdir(parents=True)
    for i in range(2):
        row = measured_row(str(i))
        if i:
            row["source_correction_hash"] = "late-added-column"
        frame = pd.DataFrame([row])
        if i:
            frame[["score_a", "score_b", "score_c", "score_d"]] = frame[["score_a", "score_b", "score_c", "score_d"]].astype("float32")
        frame.to_parquet(raw / f"{i}.parquet", index=False)
    manifest = handover.pack(source)
    shutil.copytree(source / "results/handover", clone / "results/handover")
    return source, clone, manifest


def test_round_trip_preserves_every_value_and_resume_identity(tmp_path):
    source, clone, manifest = study(tmp_path)
    assert manifest["total_rows"] == 2
    assert handover.restore(clone) == 2
    before = read_shards(source / "results/raw/model/fp16")
    after = read_shards(clone / "results/raw/model/fp16")
    pd.testing.assert_frame_equal(before, after, check_dtype=False, check_exact=True)
    store = ShardStore(clone / "results/raw/model/fp16", validate_tokens=True)
    assert all(store.already_complete(measured_row(str(i))) for i in range(2))
    assert handover.restore(clone) == 0


def test_restore_adds_only_missing_records(tmp_path):
    _, clone, _ = study(tmp_path)
    directory = clone / "results/raw/model/fp16"
    directory.mkdir(parents=True)
    pd.DataFrame([measured_row("0")]).to_parquet(directory / "existing.parquet", index=False)
    assert handover.restore(clone) == 1
    assert len(read_shards(directory)) == 2
    assert handover.restore(clone) == 0


def test_existing_score_conflict_is_not_overwritten(tmp_path):
    _, clone, _ = study(tmp_path)
    directory = clone / "results/raw/model/fp16"
    directory.mkdir(parents=True)
    path = directory / "existing.parquet"
    row = dict(measured_row("0"), score_a=999.0)
    pd.DataFrame([row]).to_parquet(path, index=False)
    original = path.read_bytes()
    with pytest.raises(ValueError, match="conflict"):
        handover.restore(clone)
    assert path.read_bytes() == original
    assert len(list(directory.glob("*.parquet"))) == 1


def test_checksum_failure_blocks_restore(tmp_path):
    _, clone, manifest = study(tmp_path)
    path = clone / "results/handover" / manifest["entries"][0]["file"]
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        handover.restore(clone)
    assert not (clone / "results/raw").exists()


def test_invalid_destination_blocks_restore(tmp_path):
    _, clone, _ = study(tmp_path)
    path = clone / "results/handover/manifest.json"
    manifest = json.loads(path.read_text())
    manifest["entries"][0]["model_directory"] = "../../escape"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="destination"):
        handover.restore(clone)


def test_pack_rejects_duplicate_inference_keys(tmp_path):
    source, _, _ = study(tmp_path)
    directory = source / "results/raw/model/fp16"
    shutil.copyfile(directory / "0.parquet", directory / "duplicate.parquet")
    with pytest.raises(ValueError, match="duplicate"):
        handover.pack(source)


@pytest.mark.parametrize("tokenizer_only", [False, True])
def test_download_uses_frozen_revision_and_excludes_weights_when_requested(tmp_path, monkeypatch, tokenizer_only):
    spec = importlib.util.spec_from_file_location(
        "handover_download", Path(__file__).resolve().parents[1] / "scripts/download_model.py")
    download = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(download)
    (tmp_path / "manifests").mkdir()
    (tmp_path / "manifests/access.json").write_text(json.dumps({
        "models": {"test/model": {"revision": "frozen-revision"}}}))
    monkeypatch.setattr(download, "ROOT", tmp_path)
    calls = []
    monkeypatch.setattr(download, "snapshot_download", lambda *a, **kw: calls.append((a, kw)))
    args = ["download_model.py", "--model", "test/model"]
    if tokenizer_only:
        args.append("--tokenizer-only")
    monkeypatch.setattr("sys.argv", args)
    download.main()
    assert calls[0][0] == ("test/model",)
    assert calls[0][1]["revision"] == "frozen-revision"
    assert ("*.safetensors" in calls[0][1]["allow_patterns"]) is not tokenizer_only
