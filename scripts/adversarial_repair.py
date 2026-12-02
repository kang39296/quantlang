"""Stage AI draft repairs, verify with a different agent, preserve human work.

No approval, experiment inference, outcome lookup, or sample selection occurs.
"""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path


TEXT_FIELDS = ["sample_id", "language", "original", "options_json", "gold_answer",
               "short_variant", "long_variant"]
HUMAN_FIELDS = ["reviewer", "reviewer_2", "semantic_equivalence", "answer_preserved",
                "hint_added", "approved", "reason"]
EDITORS = {1: "adversarial_paraphrases_3", 2: "adversarial_paraphrases_1", 3: "adversarial_paraphrases_2"}
VERIFIERS = {1: "adversarial_paraphrases_2", 2: "adversarial_paraphrases_3", 3: "adversarial_paraphrases_1"}
ACTIONS = {"revised", "not_flagged", "unchanged_flag_not_supported", "unresolved_requires_human"}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def text_hash(row):
    return sha(json.dumps({k: row[k] for k in TEXT_FIELDS}, ensure_ascii=False, sort_keys=True).encode())


def read_csv(path):
    return list(csv.DictReader(io.StringIO(path.read_text())))


def key(row):
    return row["sample_id"], row["language"]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def unique(rows):
    mapped = {key(row): row for row in rows}
    if len(mapped) != len(rows):
        raise ValueError("Duplicate question/language key")
    return mapped


def atomic_text(path, text):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text)
    temp.replace(path)


def metadata(run):
    manifest = json.loads((run / "manifest.json").read_text())
    before = run / "worklist-before.csv"
    if sha(before.read_bytes()) != manifest["source_sha256"]:
        raise ValueError("Repair source snapshot changed")
    return manifest, unique(read_csv(before))


def selected_file(run, manifest, batch, kind):
    defaults = {"edit_input": f"edit-input-{batch}.jsonl", "edits": f"edits-{batch}.jsonl",
                "check_input": f"check-input-{batch}.jsonl", "rechecks": f"rechecks-{batch}.jsonl"}
    return run / manifest.get("selected_files", {}).get(str(batch), {}).get(kind, defaults[kind])


def stage(run, batch):
    """Validate complete edits before exposing revised text to a fresh verifier."""
    manifest, originals = metadata(run)
    inputs = unique(read_jsonl(selected_file(run, manifest, batch, "edit_input")))
    edits = unique(read_jsonl(selected_file(run, manifest, batch, "edits")))
    expected_count = next(b["rows"] for b in manifest["batches"] if b["batch"] == batch)
    if len(inputs) != expected_count or set(inputs) != set(edits):
        raise ValueError("Incomplete or unexpected repair coverage")
    checks = []
    for identity, item in inputs.items():
        original, edit = originals[identity], edits[identity]
        if edit["text_sha256"] != text_hash(original) or item["text_sha256"] != text_hash(original):
            raise ValueError(f"Repair source hash mismatch: {identity}")
        if any(item[k] != original[k] for k in ["original", "short_variant", "long_variant"]):
            raise ValueError("Editor input differs from source snapshot")
        allowed_editors = manifest.get("selected_files", {}).get(str(batch), {}).get("allowed_editors", [EDITORS[batch]])
        if edit["editor"] not in allowed_editors:
            raise ValueError("Wrong editor identity")
        current = {k: original[k] for k in TEXT_FIELDS}
        for variant in ("short", "long"):
            change = edit[variant]
            if change["action"] not in ACTIONS or not isinstance(change["text"], str) or not change["text"].strip() or not change["reason_ko"].strip():
                raise ValueError(f"Invalid repair action/text/reason: {identity}/{variant}")
            changed = change["text"] != original[variant + "_variant"]
            if (change["action"] == "revised") != changed:
                raise ValueError(f"Repair action contradicts text: {identity}/{variant}")
            flagged = variant in item["flagged_variants"]
            if (change["action"] == "not_flagged") != (not flagged):
                raise ValueError(f"Repair changed an unflagged variant: {identity}/{variant}")
            current[variant + "_variant"] = change["text"]
        current["text_sha256"] = text_hash(current)
        checks.append(current)
    path = selected_file(run, manifest, batch, "check_input")
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in checks)
    if path.exists() and path.read_text() != text:
        raise ValueError("Staged text changed; preserve the previous round before restaging")
    if not path.exists():
        atomic_text(path, text)
    return checks, edits


def verify_checks(run, batch):
    manifest, _ = metadata(run)
    checks, edits = stage(run, batch)
    expected = unique(checks)
    reviews = unique(read_jsonl(selected_file(run, manifest, batch, "rechecks")))
    if set(reviews) != set(expected):
        raise ValueError("Recheck coverage mismatch")
    for identity, review in reviews.items():
        current = expected[identity]
        if review["text_sha256"] != current["text_sha256"] or review["reviewer"] != VERIFIERS[batch]:
            raise ValueError("Recheck detached from text or wrong verifier")
        if review["reviewer"] == edits[identity]["editor"]:
            raise ValueError("Editor cannot verify their own repair")
        for variant in ("short", "long"):
            finding = review[variant]
            status = finding["status"]
            if status not in {"issue_found", "uncertain", "no_issue_detected"} or not finding["reason_ko"].strip():
                raise ValueError("Invalid recheck status/reason")
            if finding["severity"] not in {"none", "low", "medium", "high"}:
                raise ValueError("Invalid recheck severity")
            if status == "no_issue_detected":
                if finding["severity"] != "none" or finding["categories"] or finding["evidence"]:
                    raise ValueError("Contradictory no-issue recheck")
            elif finding["severity"] == "none" or not finding["categories"] or not finding["evidence"]:
                raise ValueError("Issue/uncertainty requires concrete evidence")
            for evidence in finding["evidence"]:
                if not evidence["original"] or evidence["original"] not in current["original"]:
                    raise ValueError(f"Original quote not exact: {identity}/{variant}")
                if not evidence["variant"] or evidence["variant"] not in current[variant + "_variant"]:
                    raise ValueError(f"Variant quote not exact: {identity}/{variant}")
    return expected, edits, reviews


def human_changed(current, before):
    return any(current.get(field, "") != before.get(field, "") for field in HUMAN_FIELDS) or any(
        current.get(field, "").strip() for field in HUMAN_FIELDS if field != "reason")


def merge_rows(current_rows, before, staged, edits, reviews, run_name, count_tokens):
    """Conservative merge; preserve any human decision or changed draft text."""
    current = unique(current_rows)
    if set(current) != set(before):
        raise ValueError("Worklist IDs/row coverage changed")
    for identity, row in current.items():
        if any(row[k] != before[identity][k] for k in TEXT_FIELDS[:5]):
            raise ValueError(f"Immutable original/option/gold field changed: {identity}")
    changed_variants, protected, applied = [], [], []
    for identity, proposed in staged.items():
        row, original = current[identity], before[identity]
        if any(row[k] != original[k] for k in TEXT_FIELDS[:5]):
            raise ValueError(f"Immutable original/option/gold field changed: {identity}")
        already = row.get("ai_repair_run", "") == run_name
        if already and text_hash(row) == proposed["text_sha256"]:
            applied.append(identity)
            continue
        if human_changed(row, original) or text_hash(row) != text_hash(original):
            protected.append(identity)
            continue
        for variant in ("short", "long"):
            if edits[identity][variant]["action"] == "revised":
                row[variant + "_variant"] = proposed[variant + "_variant"]
                row[variant + "_actual_tokens"] = str(count_tokens(proposed[variant + "_variant"]))
                changed_variants.append((*identity, variant))
        row["ai_repair_run"] = run_name
        row["ai_recheck_status"] = row_status(reviews[identity])
        if any(edits[identity][v]["action"] == "revised" for v in ("short", "long")):
            row["draft_protocol"] = original.get("draft_protocol", "") + "/adversarial-repair-v1"
            row["draft_generator"] = original.get("draft_generator", "") + ";repair_editor=" + edits[identity]["editor"]
        applied.append(identity)
    return current_rows, changed_variants, protected, applied


def row_status(review):
    statuses = {review[v]["status"] for v in ("short", "long")}
    if "issue_found" in statuses:
        return "1_issue_found"
    if "uncertain" in statuses:
        return "2_uncertain"
    return "3_no_issue_detected"


def apply(run, root, tokenizer):
    manifest, before = metadata(run)
    staged, edits, reviews = {}, {}, {}
    for batch in manifest["batches"]:
        check, edit, review = verify_checks(run, batch["batch"])
        if set(staged).intersection(check):
            raise ValueError("Repair batches overlap")
        staged.update(check); edits.update(edit); reviews.update(review)
    source = root / manifest["source"]
    raw = source.read_bytes()
    current_rows = read_csv(source)
    preserved_human = {key(row): {k: row.get(k, "") for k in HUMAN_FIELDS} for row in current_rows}
    count_tokens = lambda text: len(tokenizer.encode(text, add_special_tokens=False))
    run_name = str(run.relative_to(root))
    rows, changed, protected, applied = merge_rows(current_rows, before, staged, edits, reviews, run_name, count_tokens)
    fields = list(current_rows[0])
    for field in ("ai_repair_run", "ai_recheck_status"):
        if field not in fields:
            fields.append(field)
        for row in rows:
            row.setdefault(field, "")
    for row in rows:
        if any(row.get(k, "") != preserved_human[key(row)][k] for k in HUMAN_FIELDS):
            raise ValueError("Attempt to change a human review field")
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader(); writer.writerows(rows)
    if source.read_bytes() != raw:
        raise ValueError("Worklist changed during merge; abort without overwriting human work")
    if buffer.getvalue().encode() != raw:
        atomic_text(source, buffer.getvalue())
    all_reviews = {}
    old_run = root / manifest["previous_review_run"]
    for batch in range(1, 4):
        all_reviews.update(unique(read_jsonl(old_run / f"review-{batch}.jsonl")))
    all_reviews.update({identity: review for identity, review in reviews.items() if identity in applied})
    queue = []
    for row in rows:
        identity = key(row)
        review = all_reviews[identity]
        matches = review["text_sha256"] == text_hash(row)
        item = {k: row[k] for k in TEXT_FIELDS}
        item.update(ai_priority=row_status(review) if matches else "0_human_text_changed_AI_review_stale",
                    ai_review_current=matches, ai_repair_run=row["ai_repair_run"])
        source_note = next((note["reason_ko"] for note in manifest.get("source_clarification", [])
                            if (note["sample_id"], note["language"]) == identity), "")
        item["source_clarification_ko"] = source_note
        if source_note:
            item["ai_priority"] = "0_source_clarification_required"
        for variant in ("short", "long"):
            item["before_" + variant + "_variant"] = before[identity][variant + "_variant"]
            item["ai_" + variant + "_status"] = review[variant]["status"] if matches else "stale"
            item["ai_" + variant + "_reason_ko"] = review[variant]["reason_ko"] if matches else "사람의 변경을 보존함; AI 판정은 현재 문장에 적용되지 않음"
            item["ai_" + variant + "_evidence"] = json.dumps(review[variant]["evidence"], ensure_ascii=False) if matches else "[]"
            item["ai_" + variant + "_repair_reason_ko"] = edits.get(identity, {}).get(variant, {}).get("reason_ko", "처음 AI 검토에서 지적 없음; 수정 대상 아님")
        queue.append(item)
    queue.sort(key=lambda row: (row["ai_priority"], row["sample_id"], row["language"]))
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(queue[0]), lineterminator="\n")
    writer.writeheader(); writer.writerows(queue)
    atomic_text(run / "current-priority-queue.csv", buffer.getvalue())
    attention = [row for row in queue if row["ai_priority"] != "3_no_issue_detected"]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(queue[0]), lineterminator="\n")
    writer.writeheader(); writer.writerows(attention)
    atomic_text(run / "needs-human-attention.csv", buffer.getvalue())
    total_changes = sum(row[v + "_variant"] != before[key(row)][v + "_variant"] for row in rows if key(row) in applied for v in ("short", "long"))
    changed_rows = sum(any(row[v + "_variant"] != before[key(row)][v + "_variant"] for v in ("short", "long")) for row in rows if key(row) in applied)
    summary = {"protocol": manifest["protocol"], "source_before_sha256": manifest["source_sha256"],
               "source_after_sha256": sha(source.read_bytes()), "target_rows": len(staged),
               "changed_variants_total_since_snapshot": total_changes, "changed_rows_total_since_snapshot": changed_rows,
               "applied_or_already_applied_rows": len(applied), "human_protected_rows": protected,
               "changed_variants_this_execution": len(changed),
               "editor_actions": dict(Counter(edit[v]["action"] for edit in edits.values() for v in ("short", "long"))),
               "current_AI_row_status": dict(Counter(row["ai_priority"] for row in queue)),
               "human_fields_preserved": True, "original_questions_options_gold_preserved": True,
               "all_source_ids_retained": len(rows), "human_approval_or_outcome_inference": False,
               "limitations": "AI rechecking is fallible; no-issue verdicts are not human semantic approval; unchanged rows reuse exact-text prior AI reviews"}
    atomic_text(run / "summary.json", json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    counts = summary["current_AI_row_status"]
    lines = ["# AI 지적 수정 및 교차 검토", "",
             f"기존 AI 검토의 지적·불확실 판정이 있던 {len(staged)}행을 수정 대상으로 삼았다. 원문·선택지·정답과 모든 문항 ID를 유지하고, 실제로 {changed_rows}행의 {total_changes}개 변형을 변경했다.", "",
             "수정 작성자와 다른 에이전트가 수정 대상 행의 두 변형을 원문과 다시 대조했다. 1차 분담 편집 입력에는 선택지·정답이 없었으며, 조정 에이전트의 추가 수정은 원문·선택지를 참고했다. 편집에 평가 결과를 사용하지 않았다. 변경하지 않은 행은 텍스트 해시가 일치하는 기존 AI 판정을 재사용했다.", "",
             "| 현재 행별 AI 판정 | 행 수 |", "|---|---:|",
             f"| 원문 자체의 의미 확인 필요 | {counts.get('0_source_clarification_required', 0)} |",
             f"| 문제 제기 | {counts.get('1_issue_found', 0)} |",
             f"| 판단 불확실 | {counts.get('2_uncertain', 0)} |",
             f"| 문제 미발견 | {counts.get('3_no_issue_detected', 0)} |", "",
             "[남은 문제·불확실 항목](needs-human-attention.csv) · [현재 전체 우선순위 목록](current-priority-queue.csv) · [사람이 판정할 원본 CSV](../../../manifests/paraphrase_review.csv)", "",
             "문제 미발견은 사람 승인이나 의미 동치성의 입증이 아니다. 사람 판정 열은 변경하지 않았고, Experiment 3B 추론은 실행하지 않았다. 사람이 이미 수정·판정한 행이 있다면 자동 덮어쓰기에서 보호한다.", "",
             "## 남은 항목", ""]
    for item in attention:
        reasons = [f"{v}: {item['ai_' + v + '_reason_ko']}" for v in ("short", "long")
                   if item["ai_" + v + "_status"] != "no_issue_detected"]
        if item["source_clarification_ko"]:
            reasons.insert(0, item["source_clarification_ko"])
        lines.append(f"- `{item['sample_id']}` ({item['language']}): " + " / ".join(reasons))
    if not attention:
        lines.append("이번 AI 재검토에서 추가 문제·불확실 항목을 제기하지 않았다. 사람의 최종 확인은 필요하다.")
    lines += ["", "원본 작업표와 수정 전후 문장, 편집 사유, 작성자/교차 검토자 식별자, 인용 근거와 해시는 이 실행 폴더에 보존되어 있다. 모델 서비스의 정확한 체크포인트 식별자는 제공되지 않았으므로 작성 과정을 완전히 재생성할 수는 없으며, 최종 승인 입력은 실험 전에 별도로 동결한다.", ""]
    if (run / "source-clarification-context.csv").exists():
        lines += ["[두 문항의 데이터셋 영어·한국어 원문](source-clarification-context.csv)을 참고할 수 있다. 번역도 오류가 있을 수 있으므로 참고 자료로 사용하며, 원본 질문·선택지·정답을 직접 수정하지 않는다.", ""]
    atomic_text(run / "summary_ko.md", "\n".join(lines))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare-check", "apply"])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=[1, 2, 3])
    args = parser.parse_args()
    if args.action == "prepare-check":
        if args.batch is None:
            parser.error("prepare-check requires --batch")
        checks, _ = stage(args.run, args.batch)
        print("Prepared independent verification rows:", len(checks))
    else:
        from quantlang import ROOT
        from quantlang.prompts import tokenizer_for
        tokenizer, _ = tokenizer_for("Qwen/Qwen2.5-3B-Instruct")
        print(json.dumps(apply(args.run.resolve(), ROOT, tokenizer), ensure_ascii=False, indent=2))
