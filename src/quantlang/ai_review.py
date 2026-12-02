"""Fail-closed provenance guard for the exploratory AI paraphrase review.

This module checks recorded evidence; it does not make semantic judgments or
populate the human approval columns. All paths in a frozen bundle are relative
to the research root, and all review rounds are replayed at every load.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

from . import ROOT
from .io import freeze_json

PROTOCOL_VERSION = "paraphrase-ai-cross-review-v1"
TEXT_FIELDS = ("sample_id", "language", "original", "options_json", "gold_answer",
               "short_variant", "long_variant")
IMMUTABLE_FIELDS = TEXT_FIELDS[:5]
FLAGS = ("semantic_equivalence", "answer_preserved", "hint_added", "source_ambiguity")
VERDICTS = {"pass", "revise", "reject", "uncertain"}
EXCLUSION_CODES = {"semantic_change", "answer_changed", "added_hint", "source_ambiguity",
                   "reviewer_uncertainty", "language_or_format_error", "review_disagreement"}
KNOWN_SOURCE_ISSUES = {("high_school_biology/test/302", "ko"),
                       ("professional_psychology/test/212", "en")}
GUIDE = "manifests/PARAPHRASE_REVIEW_GUIDE_KO.md"
REVIEWER_INSTRUCTIONS = "manifests/PARAPHRASE_AI_REVIEWER_INSTRUCTIONS.md"


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def text_hash(row: dict) -> str:
    """Use the historical collector's exact, non-compact JSON serialization."""
    _require(all(isinstance(row.get(k), str) for k in TEXT_FIELDS), "Text fields must be strings")
    return sha256(json.dumps({k: row[k] for k in TEXT_FIELDS},
                             ensure_ascii=False, sort_keys=True).encode("utf-8"))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def _identity(value):
    _require(isinstance(value, dict), "Expected an object")
    _require(_nonempty(value.get("sample_id")) and value.get("language") in {"en", "ko"},
             "Invalid sample ID/language")
    return value["sample_id"], value["language"]


def _strict_json(raw):
    def pairs(items):
        result = {}
        for k, v in items:
            _require(k not in result, f"Duplicate JSON object key: {k}")
            result[k] = v
        return result

    def constant(value):
        raise ValueError(f"Invalid JSON constant: {value}")

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def _jsonl(path):
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            row = _strict_json(line)
            _require(isinstance(row, dict), f"Expected JSON object: {path}:{number}")
            rows.append((row, number))
    return rows


def _csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        _require(reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames)),
                 "Missing/duplicate CSV columns")
        rows = list(reader)
        _require(all(None not in row and all(v is not None for v in row.values()) for row in rows),
                 "Malformed CSV record")
    return rows


def _path(root, relative, *, exists=True):
    """Reject aliases, traversal, absolute paths, and symlinks, even within root."""
    _require(isinstance(relative, str) and relative, "Artifact path is missing")
    rel = Path(relative)
    _require(not rel.is_absolute() and ".." not in rel.parts and rel.as_posix() == relative,
             f"Unsafe artifact path: {relative}")
    path = root / rel
    _require(path.resolve().is_relative_to(root), f"Artifact escapes root: {relative}")
    _require(not any(p.is_symlink() for p in (path, *path.parents) if p != root.parent),
             f"Symlink artifact path: {relative}")
    # Documentation can be removed from the working tree without changing an
    # already frozen evidence bundle. Resolve only explicitly relocated .md
    # bytes, with a content-addressed destination and an exact hash check.
    if not path.exists() and rel.suffix.lower() == ".md":
        registry_relative = "manifests/document-relocations.json"
        if (root / registry_relative).exists():
            registry = _strict_json(_path(root, registry_relative).read_text(encoding="utf-8"))
            _require(registry.get("format") == "hash-preserving-document-relocations-v1" and
                     isinstance(registry.get("documents"), dict), "Invalid document relocation registry")
            record = registry["documents"].get(relative)
            if record is not None:
                _require(isinstance(record, dict), "Invalid document relocation")
                expected = record.get("sha256")
                _require(isinstance(expected, str) and len(expected) == 64 and
                         all(c in "0123456789abcdef" for c in expected), "Invalid relocated document hash")
                target = f"manifests/document-evidence/{expected}.txt"
                _require(record.get("path") == target, "Unsafe relocated document path")
                path = _path(root, target)
                _require(sha256(path.read_bytes()) == expected, "Relocated document hash changed")
    if exists:
        _require(path.is_file(), f"Missing artifact: {relative}")
    return path


def _relative(root, path):
    path = Path(path)
    if not path.is_absolute():
        path = root / path
    try:
        relative = path.relative_to(root).as_posix()
    except ValueError as error:
        raise ValueError(f"Path outside research root: {path}") from error
    _path(root, relative, exists=False)
    return relative


def _index(rows, label):
    result = {}
    for row in rows:
        key = _identity(row)
        _require(key not in result, f"Duplicate {label}: {key}")
        result[key] = row
    return result


def _evidence(evidence, row):
    _require(isinstance(evidence, list), "Evidence must be a list")
    options = _strict_json(row["options_json"])
    _require(isinstance(options, list) and len(options) == 4 and
             all(isinstance(v, str) for v in options), "Options must contain four strings")
    fields = {k: row[k] for k in ("original", "short_variant", "long_variant", "gold_answer")}
    fields.update(zip(("option_" + a for a in "abcd"), options))
    seen = set()
    for item in evidence:
        _require(isinstance(item, dict), "Evidence item must be an object")
        field, quote = item.get("field"), item.get("quote")
        _require(field in fields and _nonempty(quote) and quote in fields[field],
                 "Evidence quote must be an exact nonempty excerpt of its field")
        _require(_nonempty(item.get("explanation_ko")), "Evidence explanation missing")
        seen.add(field)
    return seen


def validate_finding(finding: dict, row: dict, variant: str) -> None:
    """Check one variant without treating fluent wording as semantic approval."""
    _require(isinstance(finding, dict) and finding.get("verdict") in VERDICTS,
             "Invalid variant verdict")
    for flag in FLAGS:
        _require(flag in finding and (finding[flag] is None or type(finding[flag]) is bool),
                 f"Review flag must be JSON boolean/null: {flag}")
    _require(_nonempty(finding.get("reason_ko")), "Variant reasoning missing")
    _require(isinstance(finding.get("suggested_fix"), str), "suggested_fix must be a string")
    fields = _evidence(finding.get("evidence"), row)
    if finding["verdict"] == "pass":
        _require(tuple(finding[k] for k in FLAGS) == (True, True, False, False),
                 "Pass conflicts with equivalence/answer/hint/source flags")
        _require(not finding["suggested_fix"].strip(), "Pass cannot request a correction")
    else:
        source_fields = {"original", "option_a", "option_b", "option_c", "option_d", "gold_answer"}
        _require(bool(fields & source_fields), "Nonpass needs source evidence")
        if finding["source_ambiguity"] is False:
            _require("original" in fields and variant + "_variant" in fields,
                     "Nonpass needs original and corresponding variant quotations")


def _artifact_inventory(root, run, roles):
    paths = {run / name for name in ("worklist-before.csv", "run-manifest.json",
                                     "adjudication.jsonl", "edits.jsonl", "issues.jsonl")}
    paths.update(root / name for name in (GUIDE, REVIEWER_INSTRUCTIONS,
                 "manifests/paraphrase_review.csv", "manifests/splits.json", "manifests/access.json",
                 "data/aligned.parquet"))
    for role in roles.values():
        paths.add(run / role["start_message"])
    # Preserve actual follow-up assignments as well as initial role starts.
    paths.update(run.glob("instruction-*.txt"))
    paths.update(p for p in run.glob("**/external-evidence-*") if p.is_file())
    paths.update(run.glob("adjudication-input-round*.jsonl"))
    paths.update(run.glob("initial-issues-round*.jsonl"))
    paths.update(run.glob("adjudicator-c/raw-judgments*.jsonl"))
    paths.update(run.glob("adjudicator-c/*.py"))
    paths.update(run.glob("adjudicator-c/*validation-*.json"))
    paths.update(run.glob("adjudicator-c/ledger-before-round*/*.jsonl"))
    paths.update(run.glob("input-*-round*.jsonl"))
    for label in ("a", "b"):
        directory = run / f"reviewer-{label}"
        paths.update(directory.glob("*.py"))
        paths.update(directory.glob("verification-*.json"))
        paths.update(directory.glob("validation-*.json"))
        paths.update(directory.glob("audit-*.json"))
        paths.update(directory.glob("format-repair-*.json"))
        paths.update(directory.glob("raw-*-original-*.txt"))
        paths.update(directory.glob("review-round*.jsonl"))
        paths.update(directory.glob("raw-round*-part*.jsonl"))
    return {_relative(root, p): sha256(_path(root, _relative(root, p)).read_bytes())
            for p in sorted(paths)}


def _validate_source(root, run, config):
    source_path = run / "worklist-before.csv"
    _require(sha256(source_path.read_bytes()) == config.get("source_sha256"),
             "Immutable source worklist hash changed")
    source = _index(_csv(source_path), "source row")
    current = _index(_csv(root / "manifests/paraphrase_review.csv"), "current row")
    splits = _strict_json((root / "manifests/splits.json").read_text(encoding="utf-8"))
    ids = splits.get("paraphrase")
    _require(isinstance(ids, list) and len(ids) == len(set(ids)) == 200,
             "Frozen paraphrase split must contain exactly 200 unique IDs")
    expected = {(sid, lang) for sid in ids for lang in ("en", "ko")}
    _require(set(source) == set(current) == expected and len(source) == 400,
             "Worklists must cover exactly 400 frozen en/ko rows")
    # CPU-only dataset identity check; importing inference/model code is unnecessary.
    import pandas as pd
    aligned = pd.read_parquet(root / "data/aligned.parquet")
    subset = aligned[aligned.sample_id.isin(ids) & aligned.language.isin(["en", "ko"])]
    originals = _index(subset.to_dict("records"), "aligned dataset row")
    _require(set(originals) == expected, "Aligned dataset coverage differs from frozen split")
    for key, row in source.items():
        text_hash(row)
        text_hash(current[key])
        _require(set(row) == set(current[key]), "Current CSV columns changed")
        _require(all(current[key][k] == row[k] for k in row
                     if k not in {"short_variant", "long_variant"}),
                 f"Immutable source/human CSV fields changed: {key}")
        original = originals[key]
        _require(row["original"] == original["question"] and
                 _strict_json(row["options_json"]) == [original["option_" + a] for a in "abcd"] and
                 row["gold_answer"] == original["answer"],
                 f"Original/options/gold differ from aligned dataset: {key}")
        _require(row["short_variant"].strip() and row["long_variant"].strip(), "Missing variant text")
    return source, current


def _validate_roles(config, run, root):
    roles = config.get("roles")
    _require(isinstance(roles, dict) and {"a", "b"}.issubset(roles), "A/B roles missing")
    authors = config.get("source_author_ids")
    _require(isinstance(authors, list) and authors and all(_nonempty(a) and a != "unavailable" for a in authors)
             and len(authors) == len(set(authors)), "Source author registry missing/duplicated")
    identities = []
    for name, role in roles.items():
        _require(isinstance(role, dict) and _nonempty(role.get("agent_id")) and
                 role["agent_id"] != "unavailable", "Actual role agent identity missing")
        _require(_nonempty(role.get("model_checkpoint")) and _nonempty(role.get("conversation_id")),
                 "Model/checkpoint/conversation availability must be recorded")
        _require(_nonempty(role.get("role")), "Role description missing")
        if name in {"a", "b"}:
            _require(role.get("fork_turns") == "none", "Reviewer inherited parent context")
            _require(role["agent_id"] not in authors, "Source author cannot review own text")
        start = role.get("start_message")
        _require(_nonempty(start), "Actual start message missing")
        _path(root, _relative(root, run / start))
        _require(not Path(start).is_absolute() and ".." not in Path(start).parts,
                 "Start message must be inside review run")
        identities.append(role["agent_id"])
    _require(len(identities) == len(set(identities)), "Role agent identities must be distinct")
    return roles


def _validate_reviews(root, run, config, source, roles):
    reviews, inputs, by_id, refs = {}, {}, {}, {}
    expected_files = set()
    for round_number in range(3):
        round_inputs = {}
        for label in ("a", "b"):
            input_path = run / f"input-{label}-round{round_number}.jsonl"
            review_path = run / f"reviewer-{label}/review-round{round_number}.jsonl"
            raw_paths = sorted((run / f"reviewer-{label}").glob(f"raw-round{round_number}-part*.jsonl"))
            exists = input_path.exists() or review_path.exists() or bool(raw_paths)
            _require(round_number != 0 or exists, "Initial full review files missing")
            if not exists:
                continue
            _require(input_path.is_file() and review_path.is_file() and raw_paths,
                     "Round input, original response, and parsed judgments are all required")
            expected_files.update([input_path, review_path, *raw_paths])
            expected = _index([r for r, _ in _jsonl(input_path)], "round input")
            _require(bool(expected), "Empty review round")
            _require(set(expected).issubset(source), "Unexpected round input identity")
            if round_number == 0:
                _require(set(expected) == set(source), "Round 0 must cover every source row")
            for key, row in expected.items():
                _require(set(row) == set(TEXT_FIELDS) | {"text_sha256"}, "Round input contains unapproved fields")
                _require(row["text_sha256"] == text_hash(row), "Round input text hash mismatch")
                _require(all(row[k] == source[key][k] for k in IMMUTABLE_FIELDS),
                         "Round input changed original/options/gold/identity")
                if round_number == 0:
                    _require(text_hash(row) == text_hash(source[key]), "Initial input differs from snapshot")
                else:
                    _require((label, round_number - 1, key) in inputs, "Skipped follow-up round")
                inputs[label, round_number, key] = row
            round_inputs[label] = expected
            parsed = _jsonl(review_path)
            _require(len(parsed) == len(expected), "Round judgment coverage/count mismatch")
            raw = [r for p in raw_paths for r, _ in _jsonl(p)]
            _require(len(raw) == len(parsed), "Raw response coverage/count mismatch")
            format_name=roles[label].get("raw_formats",{}).get(str(round_number),"full-json-v1")
            _require(format_name in {"full-json-v1","compact-indexed-v1"},"Unknown recorded raw response format")
            if format_name=="compact-indexed-v1":
                raw=[normalize_compact_review(r,list(expected.values()),roles[label]["agent_id"],round_number) for r in raw]
            raw_by_id = {}
            for review in raw:
                rid = review.get("review_id")
                _require(_nonempty(rid) and rid not in raw_by_id, "Missing/duplicate raw review ID")
                raw_by_id[rid] = review
            seen = set()
            review_file_sha = sha256(review_path.read_bytes())
            for review, line in parsed:
                key, rid = _identity(review), review.get("review_id")
                _require(key in expected and key not in seen, "Unexpected/duplicate parsed review")
                _require(_nonempty(rid) and rid not in by_id, "Missing/duplicate parsed review ID")
                _require(type(review.get("round")) is int and review["round"] == round_number,
                         "Review round mismatch/limit exceeded")
                _require(review.get("reviewer_id") == roles[label]["agent_id"], "Wrong reviewer identity")
                _require(review.get("text_sha256") == expected[key]["text_sha256"], "Stale review text hash")
                _require(json.dumps(raw_by_id.get(rid), sort_keys=True, ensure_ascii=False) ==
                         json.dumps(review, sort_keys=True, ensure_ascii=False),
                         "Raw/parsed judgment content hash mismatch")
                for variant in ("short", "long"):
                    validate_finding(review.get(variant), expected[key], variant)
                seen.add(key)
                reviews[label, round_number, key] = review
                by_id[rid] = review
                refs[rid] = {"review_id": rid, "reviewer_id": review["reviewer_id"],
                             "path": _relative(root, review_path), "line": line,
                             "file_sha256": review_file_sha}
            _require(seen == set(expected) and set(raw_by_id) == {r["review_id"] for r, _ in parsed},
                     "Missing/unexpected review judgments")
        _require(not round_inputs or set(round_inputs) == {"a", "b"}, "Both reviewers must review every performed round")
        if round_inputs:
            _require(round_inputs["a"] == round_inputs["b"], "A/B round inputs differ")
    discovered = set(run.glob("input-*-round*.jsonl"))
    for label in ("a", "b"):
        discovered.update((run / f"reviewer-{label}").glob("review-round*.jsonl"))
        discovered.update((run / f"reviewer-{label}").glob("raw-round*-part*.jsonl"))
    _require(discovered == expected_files, "Unexpected round/reviewer artifacts or follow-up limit exceeded")
    _require(sum(1 for _, r, _ in reviews if r == 0) == 800, "All initial 800 row judgments are required")
    return reviews, inputs, by_id, refs


def normalize_compact_review(raw,inputs,reviewer_id,round_number):
    """Losslessly parse indexed agent-authored judgments; never infer a verdict.

    The original compact records and authoring helper stay hash-bound. Common
    IDs/hashes are copied from the exact ordered input. Every finding field is
    present in the raw eight-element vector and compared with parsed output.
    """
    _require(set(raw) in [{"n","both"},{"n","short","long"}],"Invalid compact response fields")
    n=raw.get("n")
    _require(type(n) is int and 1<=n<=len(inputs),"Invalid compact input position")
    source=inputs[n-1]
    row={k:source[k] for k in ["sample_id","language","text_sha256"]}
    row.update(review_id=f"{reviewer_id}:round{round_number}:{source['sample_id']}:{source['language']}",
               reviewer_id=reviewer_id,round=round_number)
    fields=["verdict",*FLAGS,"reason_ko","evidence","suggested_fix"]
    for variant in ["short","long"]:
        values=raw.get("both",raw.get(variant))
        _require(isinstance(values,list) and len(values)==len(fields),"Incomplete compact finding vector")
        row[variant]=dict(zip(fields,values))
    return row


def _validate_edits(run, source, current, inputs, roles):
    reviewers = {roles[k]["agent_id"] for k in ("a", "b")}
    agents = {r["agent_id"] for r in roles.values()}
    edits, edit_ids = {}, set()
    for edit, _ in _jsonl(run / "edits.jsonl"):
        key, round_number = _identity(edit), edit.get("round")
        _require(type(round_number) is int and round_number in {1, 2}, "Edit round exceeds protocol limit")
        eid = edit.get("edit_id")
        _require(_nonempty(eid) and eid not in edit_ids and (round_number, key) not in edits,
                 "Missing/duplicate edit identity")
        edit_ids.add(eid)
        _require(_nonempty(edit.get("author_id")) and _nonempty(edit.get("editor_id")) and
                 edit["author_id"] not in reviewers and edit["editor_id"] not in reviewers,
                 "Reviewer cannot author/edit reviewed text")
        _require(edit["editor_id"] in agents and edit["author_id"] in agents,
                 "Author/editor is not in role registry")
        _require(_nonempty(edit.get("reason_ko")), "Edit reason missing")
        _require(("a", round_number, key) in inputs, "Edit lacks independent follow-up judgments")
        before, after = inputs["a", round_number - 1, key], inputs["a", round_number, key]
        _require(edit.get("before_text_sha256") == text_hash(before) and
                 edit.get("after_text_sha256") == text_hash(after) and text_hash(before) != text_hash(after),
                 "Edit hash chain mismatch")
        fields = {"short_variant", "long_variant"}
        _require(edit.get("before") == {k: before[k] for k in fields} and
                 edit.get("after") == {k: after[k] for k in fields}, "Edit before/after text mismatch")
        edits[round_number, key] = edit
    for key in source:
        rounds = [r for label, r, k in inputs if label == "a" and k == key]
        for r in rounds:
            if r:
                changed = text_hash(inputs["a", r, key]) != text_hash(inputs["a", r - 1, key])
                _require(changed == ((r, key) in edits), "Changed text requires an exact author/editor edit record")
        _require(text_hash(current[key]) == text_hash(inputs["a", max(rounds), key]),
                 "Current CSV differs from final reviewed text")
    return edits


def _validate_issues(run, source, inputs, by_id, roles):
    versions = {(key, text_hash(row)): row for (_, _, key), row in inputs.items()}
    issues, adjudications = {}, {}
    reviewers = {roles[k]["agent_id"] for k in ("a", "b")}
    agents = {r["agent_id"] for r in roles.values()}
    for item, _ in _jsonl(run / "adjudication.jsonl"):
        key, aid = _identity(item), item.get("adjudication_id")
        _require(_nonempty(aid) and aid not in adjudications, "Missing/duplicate adjudication ID")
        _require(item.get("agent_id") in agents - reviewers, "Adjudicator must be distinct from A/B")
        r = item.get("round")
        _require(type(r) is int and r in {0, 1, 2} and ("a", r, key) in inputs and
                 item.get("text_sha256") == inputs["a", r, key]["text_sha256"],
                 "Adjudication hash/round mismatch")
        _require(_nonempty(item.get("reason_ko")), "Adjudication reason missing")
        _evidence(item.get("evidence"), versions[key, item["text_sha256"]])
        _require(isinstance(item.get("issue_ids"), list) and item["issue_ids"] and
                 all(_nonempty(i) for i in item["issue_ids"]) and
                 len(item["issue_ids"]) == len(set(item["issue_ids"])), "Adjudication issue references missing/duplicated")
        _require(isinstance(item.get("sources"), list), "Adjudication sources must be recorded (possibly empty)")
        for citation in item["sources"]:
            _require(isinstance(citation, dict), "Invalid source citation")
            url = urlparse(citation.get("url", ""))
            _require(url.scheme in {"http", "https"} and bool(url.netloc) and
                     _nonempty(citation.get("claim_ko")) and _nonempty(citation.get("evidence_ko")),
                     "Source citation needs URL, checked claim, and evidence")
        adjudications[aid] = item
    coverage = set()
    for issue, _ in _jsonl(run / "issues.jsonl"):
        key, iid = _identity(issue), issue.get("issue_id")
        _require(key in source and _nonempty(iid) and iid not in issues, "Missing/duplicate/unexpected issue ID")
        _require(issue.get("variant") in {"short", "long", "source"}, "Invalid issue variant")
        _require((key, issue.get("text_sha256")) in versions, "Issue discovery hash not reviewed")
        _require(issue.get("status") in {"open", "resolved", "dismissed_with_evidence"}, "Invalid issue status")
        _require(_nonempty(issue.get("reason_ko")), "Issue reasoning missing")
        _require(issue.get("exclusion_code") is None or issue["exclusion_code"] in EXCLUSION_CODES,
                 "Unknown issue exclusion code")
        references = issue.get("review_refs")
        _require(isinstance(references, list) and all(_nonempty(r) for r in references) and
                 len(references) == len(set(references)), "Invalid issue review references")
        _require(references or (key in KNOWN_SOURCE_ISSUES and issue["variant"] == "source"),
                 "Issue needs discovery review references")
        for rid in references:
            _require(rid in by_id, "Unknown issue review reference")
            review = by_id[rid]
            _require(_identity(review) == key and review["text_sha256"] == issue["text_sha256"],
                     "Issue discovery review hash/identity mismatch")
            variants = ("short", "long") if issue["variant"] == "source" else (issue["variant"],)
            for variant in variants:
                if review[variant]["verdict"] != "pass":
                    if issue["variant"] != "source" or review[variant]["source_ambiguity"] is not False:
                        coverage.add((rid, variant))
        linked = [a for a in adjudications.values() if iid in a["issue_ids"]]
        _require(linked and all(_identity(a) == key for a in linked), "Every issue needs separate C adjudication")
        if issue["status"] != "open":
            aid = issue.get("adjudication_id")
            _require(aid in adjudications and iid in adjudications[aid]["issue_ids"], "Issue closure adjudication missing")
            decision = adjudications[aid]
            r, resolved_hash = issue.get("resolution_round"), issue.get("resolution_text_sha256")
            _require(type(r) is int and r in {0, 1, 2} and ("a", r, key) in inputs and
                     resolved_hash == inputs["a", r, key]["text_sha256"] and
                     decision["text_sha256"] == resolved_hash and decision["round"] == r,
                     "Issue closure hash/round mismatch")
            _require(all(by_id[rid]["round"] <= r for rid in references), "Issue resolved before discovery")
            kind = decision.get("resolution_kind")
            _require(kind in {"text_change", "finding_incorrect", "source_verified"} and
                     _nonempty(decision.get("resolution_ko")), "Issue closure needs substantive resolution evidence")
            fields = _evidence(decision["evidence"], versions[key, resolved_hash])
            _require(bool(fields & {"original", "option_a", "option_b", "option_c", "option_d", "gold_answer"}),
                     "Issue closure needs exact source evidence")
            is_source = issue["variant"] == "source"
            is_source = is_source or any(by_id[rid][v]["source_ambiguity"] is not False
                                        for rid in references for v in
                                        (("short", "long") if issue["variant"] == "source" else (issue["variant"],)))
            if is_source:
                _require(kind == "source_verified" and bool(decision["sources"]),
                         "Source ambiguity cannot close from dual pass or paraphrase edits")
            elif issue["variant"] in {"short", "long"}:
                _require(issue["variant"] + "_variant" in fields,
                         "Issue closure needs corresponding variant evidence")
            if kind == "text_change":
                before, after = versions[key, issue["text_sha256"]], versions[key, resolved_hash]
                _require(issue["text_sha256"] != resolved_hash and issue["variant"] in {"short", "long"} and
                         before[issue["variant"] + "_variant"] != after[issue["variant"] + "_variant"],
                         "Text-change closure must change the affected variant")
        issues[iid] = issue
    for aid, item in adjudications.items():
        _require(set(item["issue_ids"]).issubset(issues), "Adjudication references an unknown issue")
    for key in KNOWN_SOURCE_ISSUES & set(source):
        _require(any(_identity(i) == key and i["variant"] == "source" for i in issues.values()),
                 "Known source ambiguity missing from issue ledger")
    for rid, review in by_id.items():
        for variant in ("short", "long"):
            _require(review[variant]["verdict"] == "pass" or (rid, variant) in coverage,
                     "Nonpass judgment missing from per-issue ledger")
    return issues, adjudications


def _exclusion_code(findings, open_issues):
    for issue in open_issues:
        code = issue.get("exclusion_code")
        if code is not None:
            _require(code in EXCLUSION_CODES, "Unknown issue exclusion code")
            return code
    if any(i["variant"] == "source" for i in open_issues) or any(f["source_ambiguity"] is not False for f in findings):
        return "source_ambiguity"
    for flag, value, code in (("answer_preserved", False, "answer_changed"),
                               ("hint_added", True, "added_hint"),
                               ("semantic_equivalence", False, "semantic_change")):
        if any(f[flag] is value for f in findings):
            return code
    if any(f["verdict"] == "uncertain" or any(f[k] is None for k in FLAGS) for f in findings):
        return "reviewer_uncertainty"
    return "review_disagreement"


def validate_ai_review_run(run: Path, *, root: Path = ROOT) -> dict:
    """Replay all 400 rows, review rounds, edits and issue closures without writes."""
    root = Path(root).resolve()
    run = root / _relative(root, run)
    config_path = _path(root, _relative(root, run / "run-manifest.json"))
    config = _strict_json(config_path.read_text(encoding="utf-8"))
    _require(config.get("protocol_version") == PROTOCOL_VERSION and config.get("review_type") == "ai_cross_review"
             and config.get("human_validated") is False, "Wrong AI review protocol/type")
    for name, expected in (("expected_rows", 400), ("expected_ids", 200),
                           ("reviewers_per_row", 2), ("max_followup_rounds", 2), ("holm_family_size", 3)):
        _require(type(config.get(name)) is int and config[name] == expected, f"Protocol setting changed: {name}")
    _require(config.get("languages") == ["en", "ko"], "Protocol languages changed")
    _require(_nonempty(config.get("dataset_revision")), "Dataset revision missing")
    access = _strict_json(_path(root, "manifests/access.json").read_text(encoding="utf-8"))
    _require(config["dataset_revision"] == access.get("dataset", {}).get("revision"),
             "Dataset revision differs from frozen access manifest")
    _require(_nonempty(config.get("access_boundary")) and _nonempty(config.get("raw_response_definition")),
             "Access/raw response limitations must be recorded")
    for field, relative in (("guide_sha256", GUIDE), ("reviewer_instructions_sha256", REVIEWER_INSTRUCTIONS)):
        _require(config.get(field) == sha256(_path(root, relative).read_bytes()), "Review policy hash changed")
    roles = _validate_roles(config, run, root)
    # Inventory early: required evidence must exist even when there are no issues/edits.
    artifacts = _artifact_inventory(root, run, roles)
    source, current = _validate_source(root, run, config)
    reviews, inputs, by_id, refs = _validate_reviews(root, run, config, source, roles)
    edits = _validate_edits(run, source, current, inputs, roles)
    issues, adjudications = _validate_issues(run, source, inputs, by_id, roles)
    decisions = {}
    for key in sorted(source):
        final_round = max(r for label, r, k in reviews if label == "a" and k == key)
        final = [reviews[label, final_round, key] for label in ("a", "b")]
        findings = [review[v] for review in final for v in ("short", "long")]
        row_issues = [i for i in issues.values() if _identity(i) == key]
        open_issues = [i for i in row_issues if i["status"] == "open"]
        eligible = all(f["verdict"] == "pass" for f in findings) and not open_issues
        # A closure for an earlier version is stale after any later edit.
        if eligible:
            _require(all(i["resolution_text_sha256"] == text_hash(current[key]) for i in row_issues),
                     "Issue closure does not apply to current text")
        reasons = [f["reason_ko"] for f in findings if f["verdict"] != "pass"]
        reasons += [i["reason_ko"] for i in open_issues]
        decisions[key] = {"sample_id": key[0], "language": key[1], "text_sha256": text_hash(current[key]),
                          "final_round": final_round, "row_status": "ai_eligible" if eligible else "ai_ineligible",
                          "included": eligible, "exclusion_code": None if eligible else _exclusion_code(findings, open_issues),
                          "reason_ko": "두 독립 AI 검토자가 현재 두 변형을 통과 판정했고 열린 이슈가 없음; 사람 검증 없음"
                          if eligible else " / ".join(dict.fromkeys(reasons)),
                          "issue_ids": sorted(i["issue_id"] for i in row_issues),
                          "review_refs": [refs[r["review_id"]] for r in final]}
    for key, decision in decisions.items():
        other = decisions[key[0], "ko" if key[1] == "en" else "en"]
        if decision["included"] and other["row_status"] == "ai_ineligible":
            decision.update(included=False, exclusion_code="paired_language_exclusion",
                            reason_ko="대응 언어 제외: " + other["reason_ko"],
                            paired_decision_ref={k: other[k] for k in
                                                 ("sample_id", "language", "text_sha256", "exclusion_code")})
        _require(decision["included"] or _nonempty(decision["reason_ko"]), "Exclusion reason missing")
    final_decisions = list(decisions.values())
    included_ids = {d["sample_id"] for d in final_decisions if d["included"]}
    verification = {"protocol_version": PROTOCOL_VERSION, "review_type": "ai_cross_review", "human_validated": False,
                    "source_rows": 400, "original_ids": 200, "initial_row_judgments": 800,
                    "initial_variant_judgments": 1600, "total_row_judgments": len(reviews),
                    "followup_row_judgments": len(reviews) - 800,
                    "n_included_ids": len(included_ids), "n_excluded_ids": 200 - len(included_ids),
                    "row_status_counts": dict(sorted(Counter(d["row_status"] for d in final_decisions).items())),
                    "exclusion_counts": dict(sorted(Counter(d["exclusion_code"] for d in final_decisions if not d["included"]).items())),
                    "issue_status_counts": dict(sorted(Counter(i["status"] for i in issues.values()).items())),
                    "edits": len(edits), "adjudications": len(adjudications),
                    "checks": "exact coverage, dataset/source immutability, raw/parsed equality, role separation, current hashes, quotes, boolean/pass flags, round limit, issue closures, paired inclusion",
                    "human_approval_fields_modified": False}
    _require(artifacts == _artifact_inventory(root, run, roles), "Evidence changed during validation")
    return {"config": config, "run_path": _relative(root, run), "artifacts": artifacts,
            "final_decisions": final_decisions, "verification": verification,
            "included_rows": [current[k] for k in sorted(current) if decisions[k]["included"]]}


def _json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _jsonl_text(rows):
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for r in rows)


def _immutable_text(path, value):
    if path.exists():
        _require(path.read_text(encoding="utf-8") == value, f"Refusing to change immutable output: {path}")
    else:
        # Exclusive creation preserves evidence if two collectors are accidentally run.
        with path.open("x", encoding="utf-8", newline="") as stream:
            stream.write(value)


def _outputs(result):
    decisions, v = result["final_decisions"], result["verification"]
    buffer = io.StringIO(newline="")
    fields = ["sample_id", "language", "row_status", "exclusion_code", "reason_ko", "text_sha256"]
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows({k: d[k] for k in fields} for d in decisions if not d["included"])
    summary = ("# 독립 AI 교차 검토 기록\n\n"
               f"원래 200 ID / 400행을 A/B가 모두 검토했다. 최초 800행 판정 / 1,600변형 판정. "
               f"후속 행 판정 {v['followup_row_judgments']}개, 편집 {v['edits']}행.\n\n"
               f"포함 {v['n_included_ids']} ID, 제외 {v['n_excluded_ids']} ID. 영어·한국어를 ID별 함께 포함·제외했다. "
               "제외 표본을 대체하지 않았다.\n\n"
               "이 기록은 사람 검증 없는 AI 교차 검토이며 탐색적 보조 근거다. 독립 문맥은 모델·전문가의 "
               "독립성을 보장하지 않는다. 두 검토자가 같은 오류를 놓칠 수 있으며 의미 동치성의 증명이 아니다. "
               "원문 문제와 불확실성에 따른 제외는 선택 편향과 정밀도 저하를 만들 수 있다. "
               "길이 목표는 승인·제외 기준으로 쓰지 않았으며 실제 토큰 길이와 목표 실패율은 프롬프트 생성 단계에서 별도로 보고한다. "
               "기존 Holm 3검정 가족과 main/context 결과는 유지한다.\n")
    return {"final-decisions.jsonl": _jsonl_text(decisions), "exclusions.csv": buffer.getvalue(),
            "verification.json": _json_text(v), "summary_ko.md": summary}


def _manifest_payload(root, result):
    config = result["config"]
    artifacts = dict(result["artifacts"])
    for filename in _outputs(result):
        relative = result["run_path"] + "/" + filename
        artifacts[relative] = sha256(_path(root, relative).read_bytes())
    return {"protocol_version": PROTOCOL_VERSION, "review_type": "ai_cross_review", "human_validated": False,
            "status": "ai-cross-reviewed; no human validation", "evidence_class": "exploratory supporting evidence",
            "run_path": result["run_path"], "dataset_revision": config["dataset_revision"],
            "source_sha256": config["source_sha256"], "roles": config["roles"],
            "source_author_ids": config["source_author_ids"], "artifacts": dict(sorted(artifacts.items())),
            "final_decisions": result["final_decisions"], "verification": result["verification"]}


def collect_ai_review(run: Path, *, root: Path = ROOT, manifest_path: Path | None = None) -> dict:
    """Validate complete evidence, write immutable summaries and freeze its bundle."""
    root = Path(root).resolve()
    result = validate_ai_review_run(run, root=root)
    run = root / result["run_path"]
    for filename, content in _outputs(result).items():
        path = _path(root, _relative(root, run / filename), exists=False)
        _immutable_text(path, content)
    manifest_path = manifest_path or root / "manifests/paraphrase-ai-review.json"
    manifest_path = _path(root, _relative(root, manifest_path), exists=False)
    payload = _manifest_payload(root, result)
    freeze_json(manifest_path, payload)
    return result["verification"]


def load_validated_ai_review(manifest_path: Path | None = None, *, root: Path = ROOT) -> tuple[list[dict], dict]:
    """Return included current CSV rows and provenance only after full replay."""
    root = Path(root).resolve()
    manifest_path = manifest_path or root / "manifests/paraphrase-ai-review.json"
    relative = _relative(root, manifest_path)
    manifest_file = _path(root, relative)
    manifest = _strict_json(manifest_file.read_text(encoding="utf-8"))
    artifacts = manifest.get("artifacts")
    _require(isinstance(artifacts, dict) and bool(artifacts), "Frozen artifact registry missing")
    for name, expected_hash in artifacts.items():
        _require(sha256(_path(root, name).read_bytes()) == expected_hash, f"Frozen artifact hash changed: {name}")
    run_relative = manifest.get("run_path")
    _require(isinstance(run_relative, str), "Frozen run path missing")
    _path(root, run_relative + "/run-manifest.json")
    result = validate_ai_review_run(root / run_relative, root=root)
    for filename, expected in _outputs(result).items():
        _require(_path(root, run_relative + "/" + filename).read_text(encoding="utf-8") == expected,
                 f"Derived review output changed: {filename}")
    _require(_manifest_payload(root, result) == manifest, "Frozen evidence manifest differs from replayed review")
    provenance = {"review_type": "ai_cross_review", "human_validated": False,
                  "status": "ai-cross-reviewed; no human validation", "evidence_class": "exploratory supporting evidence",
                  "run": result["run_path"],
                  "evidence_manifest_path": relative, "evidence_manifest_sha256": sha256(manifest_file.read_bytes()),
                  "final_decisions": result["final_decisions"],
                  "exclusions": [d for d in result["final_decisions"] if not d["included"]],
                  "n_included_ids": result["verification"]["n_included_ids"],
                  "n_excluded_ids": result["verification"]["n_excluded_ids"],
                  "dataset_revision": result["config"]["dataset_revision"]}
    return result["included_rows"], provenance
