"""Synthetic provenance fixtures; these files never enter research artifacts."""
import copy
import csv
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from quantlang.ai_review import (FLAGS, GUIDE, KNOWN_SOURCE_ISSUES, PROTOCOL_VERSION,
                                REVIEWER_INSTRUCTIONS, TEXT_FIELDS, collect_ai_review,
                                load_validated_ai_review, sha256, text_hash,
                                validate_ai_review_run)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def finding():
    return {"verdict": "pass", **dict(zip(FLAGS, (True, True, False, False))),
            "reason_ko": "합성 문항의 one/two 대상과 의문 조건을 보존했다.",
            "evidence": [], "suggested_fix": ""}


def review(row, label, round_number):
    return {"review_id": f"{label}:{round_number}:{row['sample_id']}:{row['language']}",
            "sample_id": row["sample_id"], "language": row["language"],
            "text_sha256": text_hash(row), "reviewer_id": "reviewer-" + label,
            "round": round_number, "short": finding(), "long": finding()}


def save_reviews(run, label, round_number, rows):
    directory = run / f"reviewer-{label}"
    write_jsonl(directory / f"review-round{round_number}.jsonl", rows)
    write_jsonl(directory / f"raw-round{round_number}-part1.jsonl", rows)


def make_run(root, *, known=False):
    run = root / "results" / "synthetic-review"
    run.mkdir(parents=True)
    (root / "manifests").mkdir()
    (root / "data").mkdir()
    for relative in (GUIDE, REVIEWER_INSTRUCTIONS):
        (root / relative).write_text("Synthetic unit-test policy only\n", encoding="utf-8")
    ids = [f"synthetic/test/{n}" for n in range(200)]
    if known:
        ids[:2] = sorted({k[0] for k in KNOWN_SOURCE_ISSUES})
    source = []
    for i, sid in enumerate(ids):
        for lang in ("en", "ko"):
            source.append({"sample_id": sid, "language": lang,
                           "original": f"Synthetic {i} {lang}: one or two?",
                           "options_json": json.dumps(["one", "two", "세", "four"], ensure_ascii=False),
                           "gold_answer": "A", "short_variant": f"Synthetic {i} {lang}: one or two?",
                           "long_variant": f"Synthetic {i} {lang}: one or two, which is asked?",
                           "reviewer": "", "reviewer_2": "", "semantic_equivalence": "",
                           "answer_preserved": "", "hint_added": "", "approved": "",
                           "reason": "Human approval pending"})
    write_csv(run / "worklist-before.csv", source)
    write_csv(root / "manifests/paraphrase_review.csv", source)
    write_json(root / "manifests/splits.json", {"paraphrase": ids})
    write_json(root / "manifests/access.json", {"dataset": {"revision": "synthetic-fixture-revision"}})
    aligned = [{"sample_id": r["sample_id"], "language": r["language"], "question": r["original"],
                **dict(zip(("option_" + a for a in "abcd"), json.loads(r["options_json"]))),
                "answer": r["gold_answer"]} for r in source]
    pd.DataFrame(aligned).to_parquet(root / "data/aligned.parquet", index=False)
    roles = {}
    for label, agent in (("a", "reviewer-a"), ("b", "reviewer-b"), ("c", "adjudicator-c")):
        (run / f"start-{label}.txt").write_text(f"Actual synthetic start for {agent}\n")
        roles[label] = {"agent_id": agent, "role": "reviewer" if label != "c" else "adjudicator",
                        "fork_turns": "none", "start_message": f"start-{label}.txt",
                        "model_checkpoint": "unavailable", "conversation_id": "unavailable"}
    config = {"protocol_version": PROTOCOL_VERSION, "review_type": "ai_cross_review", "human_validated": False,
              "expected_rows": 400, "expected_ids": 200, "reviewers_per_row": 2,
              "max_followup_rounds": 2, "holm_family_size": 3, "languages": ["en", "ko"],
              "dataset_revision": "synthetic-fixture-revision", "roles": roles,
              "source_author_ids": ["synthetic-draft-author"], "access_boundary": "test fixture",
              "raw_response_definition": "synthetic judgment objects before parsing",
              "source_sha256": sha256((run / "worklist-before.csv").read_bytes()),
              "guide_sha256": sha256((root / GUIDE).read_bytes()),
              "reviewer_instructions_sha256": sha256((root / REVIEWER_INSTRUCTIONS).read_bytes())}
    write_json(run / "run-manifest.json", config)
    for label in ("a", "b"):
        inputs = [{**{k: r[k] for k in TEXT_FIELDS}, "text_sha256": text_hash(r)} for r in source]
        if label == "b":
            inputs.reverse()
        write_jsonl(run / f"input-{label}-round0.jsonl", inputs)
        save_reviews(run, label, 0, [review(r, label, 0) for r in inputs])
    for name in ("issues", "edits", "adjudication"):
        write_jsonl(run / f"{name}.jsonl", [])
    return run, source


@pytest.fixture
def review_run(tmp_path):
    run, source = make_run(tmp_path)
    return tmp_path, run, source


def mutate_review(run, label, change, *, both=True):
    path = run / f"reviewer-{label}/review-round0.jsonl"
    rows = read_jsonl(path)
    change(rows)
    write_jsonl(path, rows)
    if both:
        write_jsonl(run / f"reviewer-{label}/raw-round0-part1.jsonl", rows)
    return rows


def source_evidence(row):
    return [{"field": "original", "quote": row["original"], "explanation_ko": "합성 원문 대조"}]


def add_issue(run, row, *, status="open", source=False, review_refs=None, kind=None):
    issue = {"issue_id": "issue-one", "sample_id": row["sample_id"], "language": row["language"],
             "variant": "source" if source else "short", "text_sha256": text_hash(row),
             "review_refs": review_refs or [], "status": status, "reason_ko": "합성 원문 또는 의미 문제"}
    adjudication = {"adjudication_id": "adjudication-one", "sample_id": row["sample_id"],
                    "language": row["language"], "issue_ids": [issue["issue_id"]],
                    "agent_id": "adjudicator-c", "text_sha256": text_hash(row), "round": 0,
                    "reason_ko": "합성 이슈의 원문 근거 검토", "evidence": source_evidence(row), "sources": []}
    if status != "open":
        issue.update(resolution_text_sha256=text_hash(row), resolution_round=0,
                     adjudication_id=adjudication["adjudication_id"])
        adjudication.update(resolution_kind=kind or "finding_incorrect", resolution_ko="구체적인 합성 대조 근거")
        adjudication["evidence"].append({"field": "short_variant", "quote": row["short_variant"],
                                         "explanation_ko": "합성 현재 변형 대조"})
    write_jsonl(run / "issues.jsonl", [issue])
    write_jsonl(run / "adjudication.jsonl", [adjudication])
    return issue, adjudication


def add_followup(run, source_row, round_number, *, changed=False):
    root = run.parents[1]
    previous = source_row if round_number == 1 else read_jsonl(run / f"input-a-round{round_number - 1}.jsonl")[0]
    row = {k: previous[k] for k in TEXT_FIELDS}
    if changed:
        row["short_variant"] += f" Follow-up {round_number}."
    row["text_sha256"] = text_hash(row)
    for label in ("a", "b"):
        write_jsonl(run / f"input-{label}-round{round_number}.jsonl", [row])
        save_reviews(run, label, round_number, [review(row, label, round_number)])
    if changed:
        edits = read_jsonl(run / "edits.jsonl")
        edits.append({"edit_id": f"edit-{round_number}", "sample_id": row["sample_id"], "language": row["language"],
                      "round": round_number, "author_id": "adjudicator-c", "editor_id": "adjudicator-c",
                      "before_text_sha256": text_hash(previous), "after_text_sha256": text_hash(row),
                      "before": {k: previous[k] for k in ("short_variant", "long_variant")},
                      "after": {k: row[k] for k in ("short_variant", "long_variant")}, "reason_ko": "합성 수정"})
        write_jsonl(run / "edits.jsonl", edits)
        current = list(csv.DictReader((root / "manifests/paraphrase_review.csv").open()))
        for value in current:
            if (value["sample_id"], value["language"]) == (row["sample_id"], row["language"]):
                value.update({k: row[k] for k in ("short_variant", "long_variant")})
        write_csv(root / "manifests/paraphrase_review.csv", current)
    return row


def test_legacy_row_hash_compatibility(review_run):
    _, _, rows = review_run
    spec = importlib.util.spec_from_file_location("legacy", Path(__file__).parents[1] / "scripts/collect_adversarial_review.py")
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    assert text_hash(rows[0]) == legacy.text_hash(rows[0])


def test_complete_review_freezes_idempotently_and_preserves_human_fields(review_run):
    root, run, _ = review_run
    source_before = (run / "worklist-before.csv").read_bytes()
    csv_before = (root / "manifests/paraphrase_review.csv").read_bytes()
    result = collect_ai_review(run, root=root)
    assert result["initial_row_judgments"] == 800
    assert result["initial_variant_judgments"] == 1600
    assert result["n_included_ids"] == 200
    manifest_path = root / "manifests/paraphrase-ai-review.json"
    frozen = manifest_path.read_bytes()
    assert collect_ai_review(run, root=root) == result
    assert manifest_path.read_bytes() == frozen
    rows, provenance = load_validated_ai_review(root=root)
    assert len(rows) == 400 and all(r["approved"] == r["reviewer"] == "" for r in rows)
    assert provenance["human_validated"] is False
    assert provenance["evidence_manifest_sha256"] == sha256(frozen)
    assert (run / "worklist-before.csv").read_bytes() == source_before
    assert (root / "manifests/paraphrase_review.csv").read_bytes() == csv_before


@pytest.mark.parametrize("corruption", ["missing_review", "duplicate_review", "missing_raw", "raw_changed",
                                         "raw_round_bool", "stale_hash", "wrong_agent", "round_bool", "missing_input",
                                         "source_bytes", "source_content", "changed_current", "human_approval",
                                         "gold", "input_leak", "unaligned", "missing_pair", "policy"])
def test_initial_evidence_and_source_fail_closed(review_run, corruption):
    root, run, source = review_run
    if corruption in {"missing_review", "duplicate_review", "raw_changed", "stale_hash", "wrong_agent", "round_bool"}:
        def change(rows):
            if corruption == "missing_review":
                rows.pop()
            elif corruption == "duplicate_review":
                rows[-1] = copy.deepcopy(rows[0])
            elif corruption == "raw_changed":
                rows[0]["short"]["reason_ko"] += " parsed alteration"
            elif corruption == "stale_hash":
                rows[0]["text_sha256"] = "0" * 64
            elif corruption == "wrong_agent":
                rows[0]["reviewer_id"] = "reviewer-b"
            elif corruption == "round_bool":
                rows[0]["round"] = False
        mutate_review(run, "a", change, both=corruption != "raw_changed")
    elif corruption == "raw_round_bool":
        path = run / "reviewer-a/raw-round0-part1.jsonl"
        raw = read_jsonl(path)
        raw[0]["round"] = False
        write_jsonl(path, raw)
    elif corruption == "missing_raw":
        (run / "reviewer-a/raw-round0-part1.jsonl").unlink()
    elif corruption == "missing_input":
        (run / "input-b-round0.jsonl").unlink()
    elif corruption == "source_bytes":
        with (run / "worklist-before.csv").open("a") as stream:
            stream.write("\n")
    elif corruption == "source_content":
        source[0]["original"] = "tampered"
        write_csv(run / "worklist-before.csv", source)
    elif corruption in {"changed_current", "human_approval", "gold"}:
        field = {"changed_current": "short_variant", "human_approval": "approved", "gold": "gold_answer"}[corruption]
        source[0][field] = "true" if field == "approved" else "tampered"
        write_csv(root / "manifests/paraphrase_review.csv", source)
    elif corruption == "input_leak":
        inputs = read_jsonl(run / "input-a-round0.jsonl")
        inputs[0]["previous_verdict"] = "pass"
        write_jsonl(run / "input-a-round0.jsonl", inputs)
    elif corruption == "unaligned":
        aligned = pd.read_parquet(root / "data/aligned.parquet")
        aligned.loc[0, "question"] = "tampered"
        aligned.to_parquet(root / "data/aligned.parquet", index=False)
    elif corruption == "missing_pair":
        write_csv(root / "manifests/paraphrase_review.csv", source[:-1])
    elif corruption == "policy":
        (root / GUIDE).write_text("changed policy")
    with pytest.raises(ValueError):
        collect_ai_review(run, root=root)
    assert not (root / "manifests/paraphrase-ai-review.json").exists()


@pytest.mark.parametrize("corruption", ["string_bool", "integer_bool", "contradictory_pass", "fabricated_quote",
                                         "missing_reason", "nonpass_missing_variant_quote"])
def test_variant_flags_and_quotes_are_strict(review_run, corruption):
    root, run, source = review_run
    def change(rows):
        f = rows[0]["short"]
        if corruption == "string_bool":
            f["hint_added"] = "false"
        elif corruption == "integer_bool":
            f["answer_preserved"] = 1
        elif corruption == "contradictory_pass":
            f["semantic_equivalence"] = False
        elif corruption == "fabricated_quote":
            f["evidence"] = [{"field": "original", "quote": "invented passage", "explanation_ko": "없는 인용"}]
        elif corruption == "missing_reason":
            f["reason_ko"] = "  "
        else:
            f.update(verdict="revise", semantic_equivalence=False, evidence=source_evidence(source[0]))
    mutate_review(run, "a", change)
    with pytest.raises(ValueError):
        collect_ai_review(run, root=root)


@pytest.mark.parametrize("corruption", ["same_agents", "author_reviewer", "inherited_context", "missing_start", "unknown_checkpoint"])
def test_role_separation_and_actual_start_evidence(review_run, corruption):
    root, run, _ = review_run
    path = run / "run-manifest.json"
    config = json.loads(path.read_text())
    if corruption == "same_agents":
        config["roles"]["b"]["agent_id"] = config["roles"]["a"]["agent_id"]
    elif corruption == "author_reviewer":
        config["source_author_ids"].append("reviewer-a")
    elif corruption == "inherited_context":
        config["roles"]["a"]["fork_turns"] = "all"
    elif corruption == "missing_start":
        (run / "start-a.txt").unlink()
    else:
        del config["roles"]["a"]["model_checkpoint"]
    write_json(path, config)
    with pytest.raises(ValueError):
        collect_ai_review(run, root=root)


def test_nonpass_is_incomplete_without_issue_and_c_record(review_run):
    root, run, source = review_run
    def change(rows):
        rows[0]["short"].update(verdict="uncertain", source_ambiguity=True,
                                semantic_equivalence=None, answer_preserved=None,
                                evidence=source_evidence(source[0]))
    rows = mutate_review(run, "a", change)
    with pytest.raises(ValueError, match="ledger"):
        collect_ai_review(run, root=root)
    issue, _ = add_issue(run, source[0], source=True, review_refs=[rows[0]["review_id"]])
    write_jsonl(run / "adjudication.jsonl", [])
    with pytest.raises(ValueError, match="adjudication"):
        collect_ai_review(run, root=root)


def test_open_issue_blocks_current_dual_pass_and_pairs_exclusion(review_run):
    root, run, source = review_run
    rows = mutate_review(run, "a", lambda rows: rows[0]["short"].update(
        verdict="uncertain", source_ambiguity=True, evidence=source_evidence(source[0])))
    add_issue(run, source[0], source=True, review_refs=[rows[0]["review_id"]])
    # Reassessment without changing text still consumes round 1.
    add_followup(run, source[0], 1)
    result = collect_ai_review(run, root=root)
    assert result["n_included_ids"] == 199 and result["followup_row_judgments"] == 2
    included, provenance = load_validated_ai_review(root=root)
    assert len(included) == 398
    excluded = provenance["exclusions"]
    assert {d["exclusion_code"] for d in excluded} == {"source_ambiguity", "paired_language_exclusion"}
    assert all(not d["included"] for d in excluded)


@pytest.mark.parametrize("corruption", ["third_round", "changed_without_edit", "reviewer_edits", "bad_edit_hash",
                                         "missing_b", "stale_review", "skipped_round"])
def test_followup_rounds_and_edit_chain_fail_closed(review_run, corruption):
    root, run, source = review_run
    add_followup(run, source[0], 1, changed=corruption in {"changed_without_edit", "reviewer_edits", "bad_edit_hash"})
    if corruption == "third_round":
        add_followup(run, source[0], 2)
        add_followup(run, source[0], 3)
    elif corruption == "changed_without_edit":
        write_jsonl(run / "edits.jsonl", [])
    elif corruption in {"reviewer_edits", "bad_edit_hash"}:
        edits = read_jsonl(run / "edits.jsonl")
        edits[0]["editor_id" if corruption == "reviewer_edits" else "before_text_sha256"] = "reviewer-a"
        write_jsonl(run / "edits.jsonl", edits)
    elif corruption == "missing_b":
        (run / "reviewer-b/review-round1.jsonl").unlink()
    elif corruption == "stale_review":
        path = run / "reviewer-a/review-round1.jsonl"
        rows = read_jsonl(path)
        rows[0]["text_sha256"] = "wrong"
        save_reviews(run, "a", 1, rows)
    elif corruption == "skipped_round":
        add_followup(run, source[0], 2)
        for path in (run / "input-a-round1.jsonl", run / "input-b-round1.jsonl",
                     run / "reviewer-a/review-round1.jsonl", run / "reviewer-b/review-round1.jsonl",
                     run / "reviewer-a/raw-round1-part1.jsonl", run / "reviewer-b/raw-round1-part1.jsonl"):
            path.unlink()
    with pytest.raises(ValueError):
        collect_ai_review(run, root=root)


def test_changed_and_unchanged_rounds_are_replayed(review_run):
    root, run, source = review_run
    changed = add_followup(run, source[0], 1, changed=True)
    add_followup(run, source[0], 2)
    assert collect_ai_review(run, root=root)["followup_row_judgments"] == 4
    included, provenance = load_validated_ai_review(root=root)
    assert included[0]["short_variant"] == changed["short_variant"]
    assert provenance["final_decisions"][0]["final_round"] == 2


def test_known_source_ambiguities_require_ledger_and_cannot_close_from_pass(tmp_path):
    root = tmp_path
    run, source = make_run(root, known=True)
    with pytest.raises(ValueError, match="Known source"):
        collect_ai_review(run, root=root)
    issues, adjudications = [], []
    for row in source:
        if (row["sample_id"], row["language"]) in KNOWN_SOURCE_ISSUES:
            issue, adjudication = add_issue(run, row, source=True, status="resolved", kind="finding_incorrect")
            issue["issue_id"] += row["language"]
            adjudication["adjudication_id"] += row["language"]
            issue["adjudication_id"] = adjudication["adjudication_id"]
            adjudication["issue_ids"] = [issue["issue_id"]]
            issues.append(issue)
            adjudications.append(adjudication)
    write_jsonl(run / "issues.jsonl", issues)
    write_jsonl(run / "adjudication.jsonl", adjudications)
    with pytest.raises(ValueError, match="Source ambiguity"):
        collect_ai_review(run, root=root)


def test_resolved_issue_needs_matching_substantive_closure(review_run):
    root, run, source = review_run
    initial = mutate_review(run, "a", lambda rows: rows[0]["short"].update(
        verdict="revise", semantic_equivalence=False,
        evidence=source_evidence(source[0]) + [{"field": "short_variant", "quote": source[0]["short_variant"],
                                                "explanation_ko": "합성 문제 변형"}]))
    current = add_followup(run, source[0], 1, changed=True)
    issue, adjudication = add_issue(run, source[0], status="resolved", review_refs=[initial[0]["review_id"]])
    issue.update(resolution_round=1, resolution_text_sha256=text_hash(current))
    adjudication.update(round=1, text_sha256=text_hash(current), resolution_kind="text_change")
    adjudication["evidence"][-1]["quote"] = current["short_variant"]
    write_jsonl(run / "issues.jsonl", [issue])
    write_jsonl(run / "adjudication.jsonl", [adjudication])
    assert validate_ai_review_run(run, root=root)["verification"]["n_included_ids"] == 200
    adjudication.pop("resolution_ko")
    write_jsonl(run / "adjudication.jsonl", [adjudication])
    with pytest.raises(ValueError, match="substantive"):
        collect_ai_review(run, root=root)


def test_source_ambiguity_can_close_only_with_recorded_source_evidence(review_run):
    root, run, source = review_run
    initial = mutate_review(run, "a", lambda rows: rows[0]["short"].update(
        verdict="uncertain", source_ambiguity=True, evidence=source_evidence(source[0])))
    add_followup(run, source[0], 1)
    issue, adjudication = add_issue(run, source[0], source=True, status="resolved",
                                    kind="source_verified", review_refs=[initial[0]["review_id"]])
    issue["resolution_round"] = 1
    adjudication["round"] = 1
    write_jsonl(run / "issues.jsonl", [issue])
    write_jsonl(run / "adjudication.jsonl", [adjudication])
    with pytest.raises(ValueError, match="Source ambiguity"):
        validate_ai_review_run(run, root=root)
    # Synthetic citation validates the schema only and makes no research claim.
    adjudication["sources"] = [{"url": "https://example.org/synthetic-primary-source",
                                 "claim_ko": "합성 원문의 지시 대상", "evidence_ko": "합성 출처의 직접 설명"}]
    write_jsonl(run / "adjudication.jsonl", [adjudication])
    assert validate_ai_review_run(run, root=root)["verification"]["n_included_ids"] == 200


def test_stale_closed_issue_requires_current_hash_closure(review_run):
    root, run, source = review_run
    initial = mutate_review(run, "a", lambda rows: rows[0]["short"].update(
        verdict="revise", semantic_equivalence=False,
        evidence=source_evidence(source[0]) + [{"field": "short_variant", "quote": source[0]["short_variant"],
                                               "explanation_ko": "합성 대조"}]))
    add_followup(run, source[0], 1)
    issue, adjudication = add_issue(run, source[0], status="dismissed_with_evidence",
                                    review_refs=[initial[0]["review_id"]])
    write_jsonl(run / "issues.jsonl", [issue])
    write_jsonl(run / "adjudication.jsonl", [adjudication])
    add_followup(run, source[0], 2, changed=True)
    with pytest.raises(ValueError, match="closure does not apply"):
        collect_ai_review(run, root=root)


def test_source_revision_is_bound_to_access_registry(review_run):
    root, run, _ = review_run
    config = json.loads((run / "run-manifest.json").read_text())
    config["dataset_revision"] = "unrelated-revision"
    write_json(run / "run-manifest.json", config)
    with pytest.raises(ValueError, match="Dataset revision"):
        collect_ai_review(run, root=root)


def test_new_author_must_be_registered_separately_from_reviewers(review_run):
    root, run, source = review_run
    add_followup(run, source[0], 1, changed=True)
    edits = read_jsonl(run / "edits.jsonl")
    edits[0]["author_id"] = "unregistered-author"
    write_jsonl(run / "edits.jsonl", edits)
    with pytest.raises(ValueError, match="role registry"):
        collect_ai_review(run, root=root)


@pytest.mark.parametrize("corruption", ["source", "policy", "start", "raw", "decision", "manifest_decision",
                                         "artifact_path", "symlink", "extra_round", "manifest_roles"])
def test_frozen_loader_detects_file_manifest_and_path_tampering(review_run, corruption):
    root, run, _ = review_run
    collect_ai_review(run, root=root)
    manifest_path = root / "manifests/paraphrase-ai-review.json"
    manifest = json.loads(manifest_path.read_text())
    if corruption in {"source", "policy", "start", "raw", "decision"}:
        path = {"source": run / "worklist-before.csv", "policy": root / GUIDE,
                "start": run / "start-a.txt", "raw": run / "reviewer-a/raw-round0-part1.jsonl",
                "decision": run / "final-decisions.jsonl"}[corruption]
        with path.open("a") as stream:
            stream.write(" ")
    elif corruption == "manifest_decision":
        manifest["final_decisions"][0]["included"] = False
        write_json(manifest_path, manifest)
    elif corruption == "manifest_roles":
        manifest["roles"]["a"]["agent_id"] = "altered-agent"
        write_json(manifest_path, manifest)
    elif corruption == "artifact_path":
        manifest["artifacts"]["../outside.json"] = "0" * 64
        write_json(manifest_path, manifest)
    elif corruption == "symlink":
        start = run / "start-a.txt"
        target = root / "copied-start.txt"
        target.write_bytes(start.read_bytes())
        start.unlink()
        start.symlink_to(target)
    elif corruption == "extra_round":
        write_jsonl(run / "input-a-round3.jsonl", [])
    with pytest.raises(ValueError):
        load_validated_ai_review(root=root)


def test_freeze_rejects_existing_different_manifest(review_run):
    root, run, _ = review_run
    manifest = root / "manifests/paraphrase-ai-review.json"
    write_json(manifest, {"existing": "must not overwrite"})
    before = manifest.read_bytes()
    with pytest.raises(RuntimeError, match="frozen manifest"):
        collect_ai_review(run, root=root)
    assert manifest.read_bytes() == before


@pytest.mark.parametrize("tamper", [None, "bytes", "path", "missing_registration"])
def test_document_cleanup_preserves_frozen_evidence_and_fails_on_tampering(review_run, tamper):
    root, run, _ = review_run
    collect_ai_review(run, root=root)
    manifest_path = root / "manifests/paraphrase-ai-review.json"
    frozen = manifest_path.read_bytes()
    manifest = json.loads(frozen)
    documents = {}
    for relative, expected in manifest["artifacts"].items():
        if not relative.endswith(".md"):
            continue
        original = root / relative
        target = f"manifests/document-evidence/{expected}.txt"
        destination = root / target
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(original.read_bytes())
        documents[relative] = {"sha256": expected, "path": target}
        original.unlink()
    registry = {"format": "hash-preserving-document-relocations-v1", "documents": documents}
    if tamper == "bytes":
        (root / documents[GUIDE]["path"]).write_text("Changed policy")
    elif tamper == "path":
        documents[GUIDE]["path"] = "../outside.txt"
    elif tamper == "missing_registration":
        del documents[GUIDE]
    write_json(root / "manifests/document-relocations.json", registry)
    if tamper:
        with pytest.raises(ValueError):
            load_validated_ai_review(root=root)
    else:
        assert len(load_validated_ai_review(root=root)[0]) == 400
        assert collect_ai_review(run, root=root)["n_included_ids"] == 200
        assert not list(root.rglob("*.md"))
        assert manifest_path.read_bytes() == frozen


@pytest.mark.parametrize("relative",["instruction-a-round1.txt","reviewer-a/external-evidence-round0.json",
                                     "adjudicator-c/raw-judgments-round1-part001.jsonl",
                                     "reviewer-a/format-repair-round1.json",
                                     "reviewer-a/raw-round1-part003-original-invalid.txt",
                                     "adjudicator-c/ledger-before-round1/issues.jsonl"])
def test_followup_instructions_and_external_sources_are_hash_bound(review_run,relative):
    root,run,_=review_run
    path=run/relative
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text("Synthetic instruction/source evidence only\n")
    collect_ai_review(run,root=root)
    path.write_text("Changed after freeze\n")
    with pytest.raises(ValueError,match="hash changed"):
        load_validated_ai_review(root=root)


def test_round_staging_is_idempotent_and_preserves_protected_fields(review_run):
    root,run,source=review_run
    spec=importlib.util.spec_from_file_location("prepare_review_round",Path(__file__).parents[1]/"scripts/prepare_paraphrase_review_round.py")
    stage=importlib.util.module_from_spec(spec);spec.loader.exec_module(stage)
    original={k:source[0][k] for k in TEXT_FIELDS}
    after={"short_variant":"A synthetic revised question?","long_variant":original["long_variant"]}
    edit={"edit_id":"unit-edit","sample_id":original["sample_id"],"language":original["language"],"round":1,
          "author_id":"adjudicator-c","editor_id":"adjudicator-c","before_text_sha256":text_hash(original),
          "after_text_sha256":text_hash({**original,**after}),
          "before":{k:original[k] for k in after},"after":after,"reason_ko":"합성 편집 기록"}
    write_jsonl(run/"edits.jsonl",[edit])
    result=stage.prepare(run,1,root=root)
    assert result["changed_rows_this_apply"]==1 and result["recheck_rows"]==1
    assert stage.prepare(run,1,root=root)["changed_rows_this_apply"]==0
    current=list(csv.DictReader((root/"manifests/paraphrase_review.csv").open()))
    assert current[0]["short_variant"]==after["short_variant"]
    for old,new in zip(source,current):
        assert all(old[k]==new[k] for k in old if k not in after)
    assert read_jsonl(run/"input-a-round1.jsonl")==read_jsonl(run/"input-b-round1.jsonl")
    current[0]["reviewer"]="human-concurrent-edit"
    write_csv(root/"manifests/paraphrase_review.csv",current)
    with pytest.raises(ValueError,match="Protected"):
        stage.prepare(run,1,root=root)


@pytest.mark.parametrize("tamper",[False,True])
def test_compact_original_judgments_are_losslessly_bound_to_parsed_records(review_run,tamper):
    root,run,source=review_run
    config=json.loads((run/"run-manifest.json").read_text())
    config["roles"]["a"]["raw_formats"]={"0":"compact-indexed-v1"}
    write_json(run/"run-manifest.json",config)
    rows=read_jsonl(run/"reviewer-a/review-round0.jsonl")
    fields=["verdict",*FLAGS,"reason_ko","evidence","suggested_fix"]
    compact=[]
    for n,row in enumerate(rows,1):
        row["review_id"]=f"reviewer-a:round0:{row['sample_id']}:{row['language']}"
        compact.append({"n":n,"short":[row["short"][f] for f in fields],"long":[row["long"][f] for f in fields]})
    write_jsonl(run/"reviewer-a/review-round0.jsonl",rows)
    if tamper:
        compact[0]["short"][5]="Changed judgment reasoning"
    write_jsonl(run/"reviewer-a/raw-round0-part1.jsonl",compact)
    if tamper:
        with pytest.raises(ValueError,match="Raw/parsed"):
            validate_ai_review_run(run,root=root)
    else:
        assert collect_ai_review(run,root=root)["n_included_ids"]==200
        assert len(load_validated_ai_review(root=root)[0])==400
