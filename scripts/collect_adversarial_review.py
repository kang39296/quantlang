"""Validate and collate independent AI critiques without approving any draft.

Only reviewer JSONL files are inputs. The source worklist is read-only; hashes
bind every critique to the exact text reviewed. No inference scores are read.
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
STATUSES = {"issue_found", "uncertain", "no_issue_detected"}
SEVERITIES = {"high": 3, "medium": 2, "low": 1, "none": 0}
CATEGORIES = {"meaning_change", "missing_condition", "added_hint", "language_failure",
              "notation", "source_ambiguity", "other"}


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def text_hash(row):
    return sha256(json.dumps({k: row[k] for k in TEXT_FIELDS}, ensure_ascii=False,
                             sort_keys=True).encode())


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def key(row):
    return row["sample_id"], row["language"]


def validate(run, source):
    manifest = json.loads((run / "manifest.json").read_text())
    raw = source.read_bytes()
    if sha256(raw) != manifest["source_sha256"]:
        raise ValueError("Source worklist changed since review allocation; preserve the old run.")
    source_rows = list(csv.DictReader(io.StringIO(raw.decode())))
    originals = {key(r): r for r in source_rows}
    if len(originals) != len(source_rows):
        raise ValueError("Duplicate source question/language key")
    combined = []
    seen = set()
    for batch in manifest["batches"]:
        number = batch["batch"]
        inputs = read_jsonl(run / f"input-{number}.jsonl")
        expected = {key(r): r for r in inputs}
        reviews = read_jsonl(run / f"review-{number}.jsonl")
        if len(expected) != batch["rows"] or len(reviews) != batch["rows"]:
            raise ValueError(f"Batch {number} row count mismatch")
        batch_seen = set()
        for review in reviews:
            identity = key(review)
            if identity not in expected or identity in seen or identity in batch_seen:
                raise ValueError(f"Unexpected or duplicate review key: {identity}")
            original = originals[identity]
            expected_hash = text_hash(original)
            if expected[identity]["text_sha256"] != expected_hash or review["text_sha256"] != expected_hash:
                raise ValueError(f"Reviewed text hash mismatch: {identity}")
            if any(expected[identity][k] != original[k] for k in TEXT_FIELDS):
                raise ValueError(f"Input text differs from source: {identity}")
            if review["reviewer"] != f"adversarial_paraphrases_{number}":
                raise ValueError(f"Wrong reviewer identity: {identity}")
            for variant in ("short", "long"):
                finding = review[variant]
                status = finding["status"]
                if status not in STATUSES or finding["severity"] not in SEVERITIES:
                    raise ValueError(f"Invalid status/severity: {identity}/{variant}")
                if not set(finding["categories"]).issubset(CATEGORIES):
                    raise ValueError(f"Unknown issue category: {identity}/{variant}")
                if not finding["reason_ko"].strip():
                    raise ValueError(f"Missing reasoning: {identity}/{variant}")
                if status == "no_issue_detected":
                    if finding["severity"] != "none" or finding["categories"] or finding["evidence"]:
                        raise ValueError(f"Contradictory no-issue finding: {identity}/{variant}")
                elif finding["severity"] == "none" or not finding["categories"] or not finding["evidence"]:
                    raise ValueError(f"Issue/uncertainty needs severity, category and evidence: {identity}/{variant}")
                for evidence in finding["evidence"]:
                    for label, text in (("original", original["original"]),
                                        ("variant", original[variant + "_variant"])):
                        quote = evidence[label]
                        if not quote or quote not in text:
                            raise ValueError(f"Evidence is not an exact excerpt: {identity}/{variant}/{label}: {quote!r}")
            combined.append((original, review))
            batch_seen.add(identity)
        if batch_seen != set(expected):
            raise ValueError(f"Missing batch {number} reviews")
        seen.update(batch_seen)
    if seen != set(originals) or len(combined) != manifest["rows"]:
        raise ValueError("Review coverage is not exactly the full source worklist")
    return manifest, combined


def priority(review):
    findings = [review[v] for v in ("short", "long")]
    if any(f["status"] == "issue_found" for f in findings):
        return "1_issue_found"
    if any(f["status"] == "uncertain" for f in findings):
        return "2_uncertain"
    return "3_no_issue_detected"


def atomic_text(path, text):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def collect(run, source):
    manifest, combined = validate(run, source)
    combined.sort(key=lambda pair: (priority(pair[1]),
                  -max(SEVERITIES[pair[1][v]["severity"]] for v in ("short", "long")),
                  pair[0]["sample_id"], pair[0]["language"]))
    queue = []
    for original, review in combined:
        row = {k: original[k] for k in TEXT_FIELDS}
        row.update({"ai_priority": priority(review), "ai_reviewer": review["reviewer"],
                    "reviewed_text_sha256": review["text_sha256"]})
        for variant in ("short", "long"):
            for field in ("status", "severity", "categories", "reason_ko", "evidence", "suggested_fix_ko"):
                value = review[variant].get(field, "")
                row[f"ai_{variant}_{field}"] = json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
        queue.append(row)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(queue[0]))
    writer.writeheader()
    writer.writerows(queue)
    atomic_text(run / "priority-queue.csv", buffer.getvalue())
    atomic_text(run / "all-reviews.jsonl", "".join(json.dumps({"source": o, "ai_review": r}, ensure_ascii=False) + "\n" for o, r in combined))
    row_counts = Counter(priority(review) for _, review in combined)
    variant_counts = Counter(review[v]["status"] for _, review in combined for v in ("short", "long"))
    category_counts = Counter(category for _, review in combined for v in ("short", "long") for category in review[v]["categories"])
    summary = {"review_type": "AI adversarial screening; not human semantic validation",
               "source_sha256": manifest["source_sha256"], "reviewed_rows": len(combined),
               "input_files_sha256": {f"input-{b['batch']}.jsonl": sha256((run / f"input-{b['batch']}.jsonl").read_bytes()) for b in manifest["batches"]},
               "review_files_sha256": {f"review-{b['batch']}.jsonl": sha256((run / f"review-{b['batch']}.jsonl").read_bytes()) for b in manifest["batches"]},
               "reviewed_variants": 2 * len(combined), "row_priority_counts": dict(row_counts),
               "variant_status_counts": dict(variant_counts), "variant_category_counts": dict(category_counts),
               "human_approval_fields_modified": False, "source_worklist_modified": False,
               "inference_run": False, "evidence_quote_checks": "all flagged excerpts matched exact reviewed text",
               "known_limitations": ["one AI reviewer per row; no independent double review",
                                     "delegated agents may share an underlying model and correlated biases",
                                     "both false positives and missed errors remain possible",
                                     "no-issue verdicts do not establish semantic equivalence",
                                     f"no outcome-based sample selection; all {len(combined)} rows retained"]}
    atomic_text(run / "summary.json", json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    lines = ["# 패러프레이즈 적대적 AI 검토", "",
             f"{len(combined)}행의 원문·짧은 변형·긴 변형을 {len(manifest['batches'])}개 에이전트가 분담하여 검토했다. 총 {summary['reviewed_variants']}개 변형이며, 각 행은 AI 한 명이 검토했다.", "",
             "| 행별 우선순위 | 행 수 |", "|---|---:|"]
    for status, label in (("1_issue_found", "AI가 구체적 문제를 제기함"),
                          ("2_uncertain", "AI 판단 불확실"),
                          ("3_no_issue_detected", "이번 비교에서 문제를 발견하지 못함")):
        lines.append(f"| {label} | {row_counts[status]} |")
    lines += ["", "[검토 우선순위 CSV](priority-queue.csv)에는 원문·두 변형·사유·직접 인용·수정 지침이 있다. 원본은 변경하지 않았으며 모든 행을 유지했다.", "",
              "아래는 AI가 제기한 문제의 예시이며, 확정된 전문가 판정은 아니다. 수정안도 자동 적용하지 않았다.", ""]
    for original, review in combined[:10]:
        if priority(review) == "3_no_issue_detected":
            break
        reasons = [f"{v}: {review[v]['reason_ko']}" for v in ("short", "long") if review[v]["status"] != "no_issue_detected"]
        lines.append(f"- `{original['sample_id']}` ({original['language']}): " + " / ".join(reasons))
    lines += ["", "이 결과는 사람의 의미 보존 승인과 구분한다. '문제 미발견'도 동치성을 입증하지 않는다. 인간 검토 필드와 실험 설정은 변경하지 않았고, Experiment 3B 추론을 수행하지 않았다.", "",
              "원본 해시·행 중복/누락·검토 대상 텍스트 해시·이슈 인용문 일치를 검사했다. 세 에이전트의 원본 판정은 `review-1.jsonl`~`review-3.jsonl`에 남겼다.", "",
              "검토 범위·전문 용어 판단 근거·한계: [검토자 1 기록](reviewer-1-notes.md), [검토자 2 기록과 공식 출처](reviewer-2-notes.md), [검토자 3 기록](reviewer-3-notes.md).", ""]
    atomic_text(run / "summary_ko.md", "\n".join(lines))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=Path("manifests/paraphrase_review.csv"))
    args = parser.parse_args()
    print(json.dumps(collect(args.run, args.source), ensure_ascii=False, indent=2))
