"""Compile the preserved, model-authored C records without changing source CSVs."""
from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path
import sys

RUN = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from quantlang.ai_review import TEXT_FIELDS, _evidence, text_hash

AGENT = "/root/paraphrase_cross_adjudicator_c"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def dump(rows):
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for row in rows)


def immutable_write(path, content):
    if path.exists():
        assert path.read_text(encoding="utf-8") == content, f"Refusing overwrite: {path}"
    else:
        with path.open("x", encoding="utf-8", newline="") as stream:
            stream.write(content)


def main():
    inputs = read_jsonl(RUN / "adjudication-input-round0.jsonl")
    initial = read_jsonl(RUN / "initial-issues-round0.jsonl")
    raw_paths = sorted((RUN / "adjudicator-c").glob("raw-judgments-part*.jsonl"))
    raw = [item for path in raw_paths for item in read_jsonl(path)]
    assert len(inputs) == len(raw) == 142 and len(initial) == 249
    assert sorted(j["row_index"] for j in raw) == list(range(142))
    initial_by_id = {i["issue_id"]: i for i in initial}
    assert len(initial_by_id) == len(initial)
    embedded_ids = [i["issue_id"] for row in inputs for i in row["issues"]]
    assert len(embedded_ids) == len(set(embedded_ids)) == 249
    assert set(embedded_ids) == set(initial_by_id)
    updated = {}
    adjudications, edits = [], []
    for judgment in sorted(raw, key=lambda j: j["row_index"]):
        n = judgment["row_index"]
        row = inputs[n]
        before = row["source"]
        assert set(before) == set(TEXT_FIELDS)
        assert text_hash(before) == row["text_sha256"]
        key = {k: before[k] for k in ("sample_id", "language")}
        after = dict(before)
        action = judgment["action"]
        assert action in {"edit", "open"}
        assert judgment["reason_ko"].strip()
        if action == "edit":
            assert judgment["after"]
            assert set(judgment["after"]).issubset({"short_variant", "long_variant"})
            after.update(judgment["after"])
            assert all(after[k] == before[k] for k in TEXT_FIELDS[:5])
            assert text_hash(after) != text_hash(before)
            for issue in row["issues"]:
                assert issue["variant"] in {"short", "long"}
                assert before[issue["variant"] + "_variant"] != after[issue["variant"] + "_variant"]
                assert all(f["source_ambiguity"] is False for f in issue["findings"])
            edits.append({
                "edit_id": f"c:round1:{before['sample_id']}:{before['language']}",
                **key, "round": 1, "author_id": AGENT, "editor_id": AGENT,
                "before_text_sha256": text_hash(before), "after_text_sha256": text_hash(after),
                "before": {k: before[k] for k in ("short_variant", "long_variant")},
                "after": {k: after[k] for k in ("short_variant", "long_variant")},
                "reason_ko": judgment["reason_ko"],
            })
        else:
            assert "after" not in judgment
        evidence = [dict(zip(("field", "quote", "explanation_ko"), item)) for item in judgment["evidence"]]
        fields = _evidence(evidence, after)
        assert fields & {"original", "option_a", "option_b", "option_c", "option_d", "gold_answer"}
        round_number = 1 if action == "edit" else 0
        aid = f"c:round{round_number}:{before['sample_id']}:{before['language']}"
        ids = [i["issue_id"] for i in row["issues"]]
        adjudication = {
            "adjudication_id": aid, **key, "issue_ids": ids, "agent_id": AGENT,
            "text_sha256": text_hash(after), "round": round_number,
            "reason_ko": judgment["reason_ko"], "evidence": evidence, "sources": [],
        }
        if action == "edit":
            adjudication.update(resolution_kind="text_change", resolution_ko=judgment["reason_ko"])
        adjudications.append(adjudication)
        for issue in row["issues"]:
            iid = issue["issue_id"]
            assert iid not in updated
            item = dict(initial_by_id[iid])
            assert all(item[k] == before[k] for k in ("sample_id", "language"))
            assert item["variant"] == issue["variant"]
            assert item["review_refs"] == issue["review_refs"]
            assert item["text_sha256"] == text_hash(before)
            item["reason_ko"] += "\nC 검토: " + judgment["reason_ko"]
            if action == "edit":
                assert item["variant"] + "_variant" in fields
                item.update(status="resolved", exclusion_code=None,
                            resolution_text_sha256=text_hash(after), resolution_round=1,
                            adjudication_id=aid)
            else:
                item.update(status="open", exclusion_code=judgment.get("exclusion_code", "source_ambiguity"))
            updated[iid] = item
    issues = [updated[i["issue_id"]] for i in initial]
    assert len(issues) == len(set(i["issue_id"] for i in issues)) == 249
    assert len(adjudications) == len(set(a["adjudication_id"] for a in adjudications)) == 142
    assert len(edits) == len(set(e["edit_id"] for e in edits)) == 56
    assert {i for a in adjudications for i in a["issue_ids"]} == set(initial_by_id)
    for key in (("high_school_biology/test/302", "ko"), ("professional_psychology/test/212", "en")):
        assert any((i["sample_id"], i["language"]) == key and i["variant"] == "source" and i["status"] == "open" for i in issues)
    outputs = {"issues.jsonl": dump(issues), "adjudication.jsonl": dump(adjudications), "edits.jsonl": dump(edits)}
    # No output is written until all raw judgments, quotations, identities and chains validate.
    for name, content in outputs.items():
        immutable_write(RUN / name, content)
    verification = {
        "agent_id": AGENT, "reviewed_rows": len(inputs), "initial_issues_preserved": len(issues),
        "adjudications": len(adjudications), "issue_status_counts": dict(collections.Counter(i["status"] for i in issues)),
        "edited_rows": len(edits), "edited_variants": sum(sum(e["before"][v] != e["after"][v] for v in e["before"]) for e in edits),
        "round1_recheck_rows": len(edits), "external_sources_accessed": 0,
        "checks": ["all 142 rows have model-authored raw judgments", "all 249 original issues retained and referenced", "unique row/issue/adjudication/edit IDs", "seven-field source hashes", "exact quotations against current or proposed text", "immutable original/options/gold/ID/language", "affected variant changed for each text-change closure", "all source-ambiguity discoveries remain open", "known ATP, and 2 response source issues open", "no source CSV or A/B file writes"],
        "scope": "C round0 adjudication and round1 proposed edits; A/B final re-review pending; no eligibility/freeze claim",
        "output_sha256": {name: hashlib.sha256(content.encode("utf-8")).hexdigest() for name, content in outputs.items()},
        "raw_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in raw_paths},
    }
    immutable_write(RUN / "adjudicator-c/validation-round0.json", json.dumps(verification, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    print(json.dumps(verification, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
