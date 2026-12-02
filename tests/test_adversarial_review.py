"""Fail closed on detached, incomplete, or untraceable AI-review artifacts."""
import csv
import importlib.util
import json
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location(
    "collect_adversarial_review", Path(__file__).parents[1] / "scripts/collect_adversarial_review.py")
review_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review_module)


@pytest.fixture
def review_run(tmp_path):
    # Artificial provenance fixture only; never included in research data.
    row = dict(sample_id="unit-test/1", language="en", original="Which values are positive?",
               options_json='["one","two","three","four"]', gold_answer="A",
               short_variant="Which values are positive?", long_variant="Which values are nonnegative?",
               reviewer="", approved="")
    source = tmp_path / "source.csv"
    with source.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    hashed = review_module.text_hash(row)
    (tmp_path / "manifest.json").write_text(json.dumps({
        "source_sha256": review_module.sha256(source.read_bytes()),
        "rows": 1, "batches": [{"batch": 1, "rows": 1}]}))
    (tmp_path / "input-1.jsonl").write_text(json.dumps({**row, "text_sha256": hashed}) + "\n")
    review = {"sample_id": row["sample_id"], "language": "en", "text_sha256": hashed,
              "reviewer": "adversarial_paraphrases_1",
              "short": {"status": "no_issue_detected", "severity": "none", "categories": [],
                        "reason_ko": "인위적 테스트", "evidence": []},
              "long": {"status": "issue_found", "severity": "high", "categories": ["meaning_change"],
                       "reason_ko": "인위적 테스트", "evidence": [{"original": "positive", "variant": "nonnegative"}]}}
    (tmp_path / "review-1.jsonl").write_text(json.dumps(review) + "\n")
    return tmp_path, source, review


def test_collection_preserves_source_and_never_adds_approvals(review_run):
    run, source, _ = review_run
    before = source.read_bytes()
    summary = review_module.collect(run, source)
    assert source.read_bytes() == before
    assert summary["human_approval_fields_modified"] is False
    with (run / "priority-queue.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 1 and rows[0]["ai_priority"] == "1_issue_found"
    assert "approved" not in rows[0] and "reviewer" not in rows[0]


@pytest.mark.parametrize("corruption", ["source", "duplicate", "hash", "quote", "missing"])
def test_review_must_remain_bound_to_exact_complete_source(review_run, corruption):
    run, source, review = review_run
    if corruption == "source":
        source.write_text(source.read_text().replace("positive", "negative"))
    elif corruption == "duplicate":
        with (run / "review-1.jsonl").open("a") as file:
            file.write(json.dumps(review) + "\n")
    elif corruption == "missing":
        (run / "review-1.jsonl").write_text("")
    else:
        if corruption == "hash":
            review["text_sha256"] = "wrong"
        elif corruption == "quote":
            review["long"]["evidence"][0]["variant"] = "invented quotation"
        (run / "review-1.jsonl").write_text(json.dumps(review) + "\n")
    with pytest.raises(ValueError):
        review_module.collect(run, source)
    assert not (run / "summary.json").exists()
