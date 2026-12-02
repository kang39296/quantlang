"""Repair staging must preserve source identities and concurrent human review."""
import copy
import csv
import importlib.util
import json
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location(
    "adversarial_repair", Path(__file__).parents[1] / "scripts/adversarial_repair.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.fixture
def repair_run(tmp_path):
    # Artificial fixtures only, never used as research observations.
    run = tmp_path / "repair-run"
    run.mkdir()
    row = dict(sample_id="unit-test/1", language="en", original="Which value is positive?",
               options_json='["a","b","c","d"]', gold_answer="A",
               short_variant="Which value is positive?", long_variant="Which value is nonnegative?",
               short_actual_tokens="5", long_actual_tokens="5", draft_protocol="test-only",
               draft_generator="test-only", reviewer="", reviewer_2="", semantic_equivalence="",
               answer_preserved="", hint_added="", approved="", reason="Pending")
    with (run / "worklist-before.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        writer.writeheader(); writer.writerow(row)
    (run / "manifest.json").write_text(json.dumps({
        "source_sha256": module.sha((run / "worklist-before.csv").read_bytes()),
        "batches": [{"batch": 1, "rows": 1}]}))
    text_hash = module.text_hash(row)
    item = {**{k: row[k] for k in ["sample_id", "language", "original", "short_variant", "long_variant"]},
            "flagged_variants": ["long"], "text_sha256": text_hash}
    edit = {"sample_id": row["sample_id"], "language": "en", "text_sha256": text_hash,
            "editor": "adversarial_paraphrases_3",
            "short": {"action": "not_flagged", "text": row["short_variant"], "reason_ko": "테스트"},
            "long": {"action": "revised", "text": "Which of these values is positive?", "reason_ko": "테스트"}}
    (run / "edit-input-1.jsonl").write_text(json.dumps(item) + "\n")
    (run / "edits-1.jsonl").write_text(json.dumps(edit) + "\n")
    checks, edits = module.stage(run, 1)
    finding = {"status": "no_issue_detected", "severity": "none", "categories": [], "evidence": [], "reason_ko": "테스트"}
    review = {"sample_id": row["sample_id"], "language": "en", "text_sha256": checks[0]["text_sha256"],
              "reviewer": "adversarial_paraphrases_2", "short": copy.deepcopy(finding), "long": copy.deepcopy(finding)}
    (run / "rechecks-1.jsonl").write_text(json.dumps(review) + "\n")
    return run, row, edit, review


def test_apply_is_idempotent_and_does_not_approve(repair_run):
    run, row, _, _ = repair_run
    staged, edits, reviews = module.verify_checks(run, 1)
    before = {module.key(row): copy.deepcopy(row)}
    current = [copy.deepcopy(row)]
    result, changed, protected, applied = module.merge_rows(current, before, staged, edits, reviews, "test-run", len)
    assert len(changed) == 1 and not protected and len(applied) == 1
    assert all(result[0][f] == row[f] for f in module.HUMAN_FIELDS)
    assert result[0]["long_variant"] == staged[module.key(row)]["long_variant"]
    _, changed_again, _, _ = module.merge_rows(result, before, staged, edits, reviews, "test-run", len)
    assert not changed_again


@pytest.mark.parametrize("field,value", [("approved", "true"), ("reviewer", "human"),
                                        ("reason", "Human uncertainty"), ("long_variant", "Human edit")])
def test_concurrent_human_work_is_never_overwritten(repair_run, field, value):
    run, row, _, _ = repair_run
    staged, edits, reviews = module.verify_checks(run, 1)
    current = copy.deepcopy(row)
    current[field] = value
    before = {module.key(row): row}
    result, changed, protected, applied = module.merge_rows([current], before, staged, edits, reviews, "test-run", len)
    assert not changed and not applied and protected == [module.key(row)]
    assert result[0] == current and result[0][field] == value


def test_unflagged_text_cannot_be_rewritten(repair_run):
    run, _, edit, _ = repair_run
    edit["short"] = {"action": "revised", "text": "Unauthorized variant", "reason_ko": "테스트"}
    (run / "edits-1.jsonl").write_text(json.dumps(edit) + "\n")
    with pytest.raises(ValueError, match="unflagged"):
        module.stage(run, 1)


@pytest.mark.parametrize("corruption", ["self_review", "quote", "missing"])
def test_verification_requires_other_agent_full_coverage_and_exact_evidence(repair_run, corruption):
    run, _, _, review = repair_run
    if corruption == "self_review":
        review["reviewer"] = "adversarial_paraphrases_3"
    elif corruption == "quote":
        review["long"].update(status="issue_found", severity="high", categories=["meaning_change"],
                              evidence=[{"original": "positive", "variant": "invented quote"}])
    text = "" if corruption == "missing" else json.dumps(review) + "\n"
    (run / "rechecks-1.jsonl").write_text(text)
    with pytest.raises(ValueError):
        module.verify_checks(run, 1)


def test_changed_original_or_gold_fails_even_outside_repair_subset(repair_run):
    run, row, _, _ = repair_run
    staged, edits, reviews = module.verify_checks(run, 1)
    second = {**row, "sample_id": "unit-test/2"}
    before = {module.key(row): row, module.key(second): copy.deepcopy(second)}
    second["gold_answer"] = "B"
    with pytest.raises(ValueError, match="Immutable"):
        module.merge_rows([copy.deepcopy(row), second], before, staged, edits, reviews, "test-run", len)


def test_followup_round_retains_previous_edit_and_review_artifacts(repair_run):
    run, row, edit, _ = repair_run
    preserved = {name: (run / name).read_bytes() for name in ["edits-1.jsonl", "check-input-1.jsonl", "rechecks-1.jsonl"]}
    manifest = json.loads((run / "manifest.json").read_text())
    manifest["selected_files"] = {"1": {"edit_input": "input-round2.jsonl", "edits": "edits-round2.jsonl",
        "check_input": "checks-round2.jsonl", "rechecks": "reviews-round2.jsonl", "allowed_editors": ["/root"]}}
    item = json.loads((run / "edit-input-1.jsonl").read_text())
    item["flagged_variants"].append("short")
    edit["editor"] = "/root"
    edit["short"].update(action="revised", text="Which listed value is positive?")
    (run / "manifest.json").write_text(json.dumps(manifest))
    (run / "input-round2.jsonl").write_text(json.dumps(item) + "\n")
    (run / "edits-round2.jsonl").write_text(json.dumps(edit) + "\n")
    checks, _ = module.stage(run, 1)
    assert checks[0]["short_variant"] == "Which listed value is positive?"
    assert (run / "checks-round2.jsonl").exists()
    assert all((run / name).read_bytes() == raw for name, raw in preserved.items())
