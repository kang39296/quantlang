import collections
import re
import unicodedata
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

from . import ROOT, PROTOCOL
from .io import atomic_json, atomic_parquet, digest, freeze_json, load_json

LANGUAGES = ["en", "ko", "vi", "zh", "es"]
DATASET = "CohereLabs/Global-MMLU"
MODELS = ["Qwen/Qwen2.5-3B-Instruct", "google/gemma-3-4b-it", "google/gemma-3-1b-it"]


def normalize_option(text):
    # Letter case and compatibility forms can carry scientific meaning (Bb vs bb, x² vs x2).
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def access():
    cached = ROOT / "manifests/access.json"
    if cached.exists():
        print("Reusing frozen access/revision manifest", flush=True)
        return load_json(cached)
    api = HfApi()
    result = {"dataset": {}, "models": {}}
    info = api.dataset_info(DATASET)
    result["dataset"] = {"id": DATASET, "revision": info.sha,
                         "files": [s.rfilename for s in info.siblings],
                         "license": info.card_data.to_dict().get("license") if info.card_data else None}
    for name in MODELS:
        entry = {"id": name}
        try:
            model = api.model_info(name)
            entry.update(revision=model.sha, gated=model.gated,
                         license=model.card_data.to_dict().get("license") if model.card_data else None)
            config = hf_hub_download(name, "config.json", revision=model.sha)
            entry.update(accessible=True, config=load_json(config))
        except Exception as e:
            # Exceptions contain repo URLs/status, never log auth headers or token values.
            entry.update(accessible=False, error_type=type(e).__name__, error=str(e))
        result["models"][name] = entry
        print(name, "accessible:", entry["accessible"], flush=True)
    freeze_json(ROOT / "manifests/access.json", result)
    return result


def stratified_ids(items, n, seed=42):
    """Exact proportional allocation, largest remainder; deterministic hash ranking."""
    if n > len(items):
        raise ValueError(f"Requested {n} IDs from {len(items)}")
    groups = collections.defaultdict(list)
    for sid, subject in items:
        groups[subject].append(sid)
    total = len(items)
    quotas = {s: int(n * len(ids) / total) for s, ids in groups.items()}
    order = sorted(groups, key=lambda s: (-(n * len(groups[s]) / total - quotas[s]), s))
    for s in order[:n - sum(quotas.values())]:
        quotas[s] += 1
    selected = []
    for subject in sorted(groups):
        selected.extend(sorted(groups[subject], key=lambda sid: digest([seed, sid]))[:quotas[subject]])
    return sorted(selected)


def align(frames):
    required = ["sample_id", "subject", "question", "option_a", "option_b", "option_c",
                "option_d", "answer", "is_annotated", "cultural_sensitivity_label"]
    audit = {"languages": {}, "exclusions": []}
    ca_sets = []
    indexed = {}
    for lang, frame in frames.items():
        missing = set(required) - set(frame.columns)
        if missing:
            raise ValueError(f"Missing columns {lang}: {missing}")
        if frame.sample_id.duplicated().any():
            raise ValueError(f"Duplicate stable ID in {lang}")
        ca = frame[frame.is_annotated.eq(True) & frame.cultural_sensitivity_label.eq("CA")]
        ca_sets.append(set(ca.sample_id))
        audit["languages"][lang] = {"test_rows": len(frame), "CA_rows": len(ca),
                                         "labels": frame.cultural_sensitivity_label.value_counts().to_dict()}
        indexed[lang] = ca.set_index("sample_id", drop=False)
    common = set.intersection(*ca_sets)
    audit["common_CA_before_integrity"] = len(common)
    for lang, idx in indexed.items():
        for sid in sorted(set(idx.index) - common):
            audit["exclusions"].append({"sample_id": sid, "language": lang, "reason": "not_common_CA"})
    valid = []
    for sid in sorted(common):
        rows = [idx.loc[sid] for idx in indexed.values()]
        reasons = []
        if len({r.subject for r in rows}) != 1:
            reasons.append("subject_mismatch")
        if len({r.answer for r in rows}) != 1 or rows[0].answer not in "ABCD":
            reasons.append("answer_mismatch_or_invalid")
        for lang, row in zip(indexed, rows):
            for col in ["question", "option_a", "option_b", "option_c", "option_d"]:
                if not isinstance(row[col], str) or not row[col].strip():
                    reasons.append(f"empty_{lang}_{col}")
        if reasons:
            audit["exclusions"].append({"sample_id": sid, "language": "all", "reason": ";".join(reasons)})
        else:
            valid.append(sid)
    aligned = pd.concat([idx.loc[valid].assign(language=lang) for lang, idx in indexed.items()], ignore_index=True)
    audit["common_CA_after_integrity"] = len(valid)
    return aligned, audit


def prepare():
    provenance = load_json(ROOT / "manifests/access.json")
    rev = provenance["dataset"]["revision"]
    files = provenance["dataset"]["files"]
    frames = {}
    chosen = {}
    for lang in LANGUAGES:
        matches = [p for p in files if p.startswith(lang + "/") and "test" in p and p.endswith(".parquet")]
        if not matches:
            raise ValueError(f"No verified test parquet for {lang}; inspect repository schema")
        chosen[lang] = matches
        paths = [hf_hub_download(DATASET, f, repo_type="dataset", revision=rev) for f in matches]
        frames[lang] = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
        print(lang, len(frames[lang]), frames[lang].cultural_sensitivity_label.value_counts().to_dict(), flush=True)
    aligned, audit = align(frames)
    aligned["dataset_revision"] = rev
    by_id = aligned[aligned.language.eq("en")][["sample_id", "subject"]]
    items = list(by_id.itertuples(index=False, name=None))
    pilot = stratified_ids(items, 100)
    main = sorted(set(by_id.sample_id) - set(pilot))
    rest = [(s, subj) for s, subj in items if s in set(main)]
    context = stratified_ids(rest, min(300, len(rest)), seed=43)
    paraphrase = stratified_ids(rest, min(200, len(rest)), seed=44)
    second = stratified_ids(rest, min(500, len(rest)), seed=45)
    nested = [(s, subj) for s, subj in rest if s in set(context) & set(second)]
    second_context = stratified_ids(nested, min(100, len(nested)), seed=46)
    # Guarantee 100 nested in context; full second benchmark can include these IDs additionally.
    if len(second_context) < min(100, len(context)):
        nested = [(s, subj) for s, subj in rest if s in set(context)]
        second_context = stratified_ids(nested, min(100, len(nested)), seed=46)
    splits = {"protocol_version": PROTOCOL, "seed": 42, "dataset_revision": rev,
              "sampling": "subject-proportional largest remainder, SHA256 rank",
              "pilot": pilot, "main": main, "context": context,
              "paraphrase": paraphrase, "second": second, "second_context": second_context}
    freeze_json(ROOT / "manifests/splits.json", splits)
    audit.update(dataset=DATASET, revision=rev, source_files=chosen,
                 split_counts={k: len(splits[k]) for k in ["pilot", "main", "context", "paraphrase", "second", "second_context"]})
    freeze_json(ROOT / "manifests/data_audit.json", audit)
    atomic_parquet(ROOT / "data/aligned.parquet", aligned)
    aligned.groupby(["language", "subject"]).size().rename("N").to_csv(ROOT / "results/tables/data_counts.csv")
    pd.DataFrame(audit["exclusions"], columns=["sample_id", "language", "reason"]).to_csv(ROOT / "manifests/exclusions.csv", index=False)
    sample_ids = sorted(by_id.sample_id, key=lambda x: digest(["inspection", x]))[:5]
    aligned[aligned.sample_id.isin(sample_ids)][["sample_id", "language", "subject", "question", "option_a", "option_b", "option_c", "option_d", "answer"]].to_csv(ROOT / "manifests/translation_inspection.csv", index=False)
    print(audit["split_counts"], flush=True)
    return splits
