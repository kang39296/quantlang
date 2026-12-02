"""Append C's actual round1 judgments and validate the proposed last round."""
from __future__ import annotations

import collections
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import tempfile

RUN = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from quantlang.ai_review import _evidence, _validate_edits, _validate_issues, text_hash

AGENT = "/root/paraphrase_cross_adjudicator_c"
NAMES = ("issues.jsonl", "adjudication.jsonl", "edits.jsonl")
BACKUP = RUN / "adjudicator-c/ledger-before-round1"


def parse(raw):
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def read(name):
    return parse((RUN / name).read_text(encoding="utf-8"))


def dump(rows):
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for r in rows)


def evidence(raw, row):
    result = [dict(zip(("field", "quote", "explanation_ko"), item)) for item in raw]
    fields = _evidence(result, row)
    assert fields & {"original", "option_a", "option_b", "option_c", "option_d", "gold_answer"}
    return result, fields


def main():
    baselines = {name: (BACKUP / name if (BACKUP / name).exists() else RUN / name).read_text(encoding="utf-8") for name in NAMES}
    old = {name: parse(raw) for name, raw in baselines.items()}
    issues = [dict(i) for i in old["issues.jsonl"]]
    issue_by_id = {i["issue_id"]: i for i in issues}
    assert len(issues) == len(issue_by_id) == 249
    assert len(old["adjudication.jsonl"]) == 142 and len(old["edits.jsonl"]) == 56
    tasks, initial = read("adjudication-input-round1.jsonl"), read("initial-issues-round1.jsonl")
    judgments = read("adjudicator-c/raw-judgments-round1-part001.jsonl")
    assert len(tasks) == len(judgments) == 4 and len(initial) == 6
    assert sorted(j["row_index"] for j in judgments) == list(range(4))
    assert not (set(issue_by_id) & {i["issue_id"] for i in initial})
    initial_by_id = {i["issue_id"]: i for i in initial}
    assert len(initial_by_id) == 6
    assert set(initial_by_id) == {i["issue_id"] for task in tasks for i in task["issues"]}
    new_adjudications, new_edits, staged = [], [], {}
    refreshed_ids, new_resolved, new_open = [], [], []
    round1_input = {(r["sample_id"], r["language"]): r for r in read("input-a-round1.jsonl")}
    for judgment in sorted(judgments, key=lambda j: j["row_index"]):
        task = tasks[judgment["row_index"]]
        before = task["source"]
        key = (before["sample_id"], before["language"])
        identity = dict(zip(("sample_id", "language"), key))
        assert text_hash(before) == task["text_sha256"] == round1_input[key]["text_sha256"]
        assert all(before[k] == round1_input[key][k] for k in before)
        after = dict(before)
        action = judgment["action"]
        assert action in {"open", "edit"}
        if action == "edit":
            assert set(judgment["after"]).issubset({"short_variant", "long_variant"})
            after.update(judgment["after"])
            assert text_hash(after) != text_hash(before)
            assert all(after[k] == before[k] for k in before if k not in {"short_variant", "long_variant"})
            new_edits.append({"edit_id": f"c:round2:{key[0]}:{key[1]}", **identity, "round": 2,
                              "author_id": AGENT, "editor_id": AGENT,
                              "before_text_sha256": text_hash(before), "after_text_sha256": text_hash(after),
                              "before": {v: before[v] for v in ("short_variant", "long_variant")},
                              "after": {v: after[v] for v in ("short_variant", "long_variant")},
                              "reason_ko": judgment["reason_ko"]})
            staged[key] = after
        else:
            assert "after" not in judgment and not judgment.get("prior_closures")
        quotes, fields = evidence(judgment["evidence"], after)
        for source_issue in task["issues"]:
            iid = source_issue["issue_id"]
            item = dict(initial_by_id[iid])
            assert item["text_sha256"] == text_hash(before)
            assert item["review_refs"] == source_issue["review_refs"]
            assert (item["sample_id"], item["language"]) == key
            round_number = 2 if action == "edit" else 1
            aid = f"c:round{round_number}:{key[0]}:{key[1]}:new:{item['variant']}"
            adjudication = {"adjudication_id": aid, **identity, "issue_ids": [iid], "agent_id": AGENT,
                            "text_sha256": text_hash(after), "round": round_number,
                            "reason_ko": judgment["reason_ko"], "evidence": quotes, "sources": []}
            item["reason_ko"] += "\nC 후속 검토: " + judgment["reason_ko"]
            if action == "edit":
                assert all(f["source_ambiguity"] is False for f in source_issue["findings"])
                assert item["variant"] + "_variant" in fields
                assert before[item["variant"] + "_variant"] != after[item["variant"] + "_variant"]
                adjudication.update(resolution_kind="text_change", resolution_ko=judgment["reason_ko"])
                item.update(status="resolved", exclusion_code=None, resolution_text_sha256=text_hash(after),
                            resolution_round=2, adjudication_id=aid)
                new_resolved.append(iid)
            else:
                item.update(status="open", exclusion_code=judgment["exclusion_code"])
                new_open.append(iid)
            new_adjudications.append(adjudication)
            issues.append(item)
            issue_by_id[iid] = item
        # These confirmations retain the actual correction from discovery to final text.
        # They never claim that an unchanged round1 variant was newly edited in round2.
        prior = judgment.get("prior_closures", [])
        if action == "edit":
            required = {i["issue_id"] for i in old["issues.jsonl"]
                        if (i["sample_id"], i["language"]) == key and i["status"] != "open"}
            assert {p["issue_id"] for p in prior} == required
        for confirmation in prior:
            iid = confirmation["issue_id"]
            item = issue_by_id[iid]
            assert item["status"] == "resolved"
            aid = f"c:round2:{key[0]}:{key[1]}:refresh:{item['variant']}"
            quotes, fields = evidence(confirmation["evidence"], after)
            assert item["variant"] + "_variant" in fields
            old_edit = next(e for e in old["edits.jsonl"] if (e["sample_id"], e["language"]) == key and e["round"] == 1)
            variant_field = item["variant"] + "_variant"
            assert old_edit["before"][variant_field] != after[variant_field]
            new_adjudications.append({"adjudication_id": aid, **identity, "issue_ids": [iid], "agent_id": AGENT,
                                      "text_sha256": text_hash(after), "round": 2,
                                      "reason_ko": confirmation["reason_ko"], "evidence": quotes, "sources": [],
                                      "resolution_kind": "text_change", "resolution_ko": confirmation["reason_ko"]})
            item.update(resolution_text_sha256=text_hash(after), resolution_round=2, adjudication_id=aid)
            item["reason_ko"] += "\nC 최종 문구 재확인: " + confirmation["reason_ko"]
            refreshed_ids.append(iid)
    assert len(new_resolved) == 2 and len(new_open) == 4 and len(refreshed_ids) == 3
    assert len(new_edits) == 2 and len(staged) == 2 and len(new_adjudications) == 9
    all_adjudications = old["adjudication.jsonl"] + new_adjudications
    all_edits = old["edits.jsonl"] + new_edits
    assert len({a["adjudication_id"] for a in all_adjudications}) == len(all_adjudications)
    assert len({e["edit_id"] for e in all_edits}) == len(all_edits)
    assert len(issue_by_id) == len(issues) == 255
    outputs = {"issues.jsonl": dump(issues),
               "adjudication.jsonl": baselines["adjudication.jsonl"] + dump(new_adjudications),
               "edits.jsonl": baselines["edits.jsonl"] + dump(new_edits)}
    assert parse(outputs["adjudication.jsonl"])[:142] == old["adjudication.jsonl"]
    assert parse(outputs["edits.jsonl"])[:56] == old["edits.jsonl"]
    source = {(r["sample_id"], r["language"]): r for r in read("input-a-round0.jsonl")}
    current, inputs, by_id, roles = {k: dict(v) for k, v in source.items()}, {}, {}, {"c": {"agent_id": AGENT}}
    for label in ("a", "b"):
        for r in (0, 1):
            actual_input = read(f"input-{label}-round{r}.jsonl")
            for row in actual_input:
                key = (row["sample_id"], row["language"])
                inputs[label, r, key] = row
                if label == "a": current[key] = dict(row)
            reviews = read(f"reviewer-{label}/review-round{r}.jsonl")
            roles[label] = {"agent_id": reviews[0]["reviewer_id"]}
            for review in reviews:
                assert review["review_id"] not in by_id
                by_id[review["review_id"]] = review
        for key, row in staged.items():
            planned = dict(row, text_sha256=text_hash(row))
            inputs[label, 2, key] = planned
            if label == "a": current[key] = planned
    assert len(by_id) == 912
    # Validate candidate ledgers against actual round0/1 judgments and planned in-memory round2.
    with tempfile.TemporaryDirectory(prefix="quantlang-c-round1-") as directory:
        candidate = Path(directory)
        for name, content in outputs.items(): (candidate / name).write_text(content, encoding="utf-8")
        validated_edits = _validate_edits(candidate, source, current, inputs, roles)
        validated_issues, validated_adjudications = _validate_issues(candidate, source, inputs, by_id, roles)
    for name, content in outputs.items():
        assert (RUN / name).read_text(encoding="utf-8") in {baselines[name], content}, "Ledger changed while preparing update"
    BACKUP.mkdir(parents=True, exist_ok=True)
    for name, raw in baselines.items():
        backup = BACKUP / name
        if backup.exists(): assert backup.read_text(encoding="utf-8") == raw
        else:
            with backup.open("x", encoding="utf-8", newline="") as stream: stream.write(raw)
    for name, content in outputs.items():
        if (RUN / name).read_text(encoding="utf-8") != content:
            (RUN / name).write_text(content, encoding="utf-8", newline="")
    report = {
        "agent_id": AGENT, "processed_new_rows": 4, "processed_new_issues": 6,
        "new_issues_resolved": 2, "new_issues_open": 4,
        "edited_rows_round2": 2, "edited_variants_round2": 2, "round2_input_rows_planned": 2,
        "prior_issue_closures_refreshed": refreshed_ids,
        "total_issues": len(validated_issues), "total_adjudications": len(validated_adjudications),
        "total_edits": len(validated_edits),
        "issue_status_counts": dict(collections.Counter(i["status"] for i in issues)),
        "actual_review_rows_used_for_validation": len(by_id),
        "schema_checks_passed": ["_validate_edits", "_validate_issues"],
        "schema_validation_scope": "Actual round0/round1 reviews plus proposed in-memory round2 inputs; final A/B round2 reviews are pending",
        "source_csv_written": False, "ab_files_written": False, "external_sources_accessed": 0,
        "before_sha256": {name: hashlib.sha256(raw.encode()).hexdigest() for name, raw in baselines.items()},
        "after_sha256": {name: hashlib.sha256(raw.encode()).hexdigest() for name, raw in outputs.items()},
        "preservation": "Original issue discovery hashes/references retained; old issue snapshot backed up; previous adjudication/edit bytes preserved as exact prefixes; three closure references updated with explicit prior-text-change evidence",
    }
    report_path = RUN / "adjudicator-c/schema-validation-round1-plan.json"
    serialized = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if report_path.exists(): assert report_path.read_text(encoding="utf-8") == serialized
    else:
        with report_path.open("x", encoding="utf-8") as stream: stream.write(serialized)
    print(serialized)


if __name__ == "__main__":
    main()
