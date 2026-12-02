"""Outcome-blind textual QC. Does not alter frozen primary IDs or model inputs."""
import itertools
import re
import unicodedata

import pandas as pd

from quantlang import ROOT
from quantlang.io import freeze_json, load_json, event
from quantlang.data import normalize_option


def normalize(text):
    return normalize_option(text)


frame=pd.read_parquet(ROOT/"data/aligned.parquet")
rows=[]
for r in frame.to_dict("records"):
    for a,b in itertools.combinations("abcd",2):
        if normalize(r["option_"+a])==normalize(r["option_"+b]):
            rows.append({"sample_id":r["sample_id"],"language":r["language"],"duplicate_labels":a.upper()+b.upper(),
                         "option_text":r["option_"+a],"gold_is_duplicate":r["answer"].lower() in (a,b)})
ids=sorted({r["sample_id"] for r in rows})
splits=load_json(ROOT/"manifests/splits.json")
freeze_json(ROOT/"manifests/duplicate-option-audit-v2.json",{
    "timing":"After primary freeze and FP16 main completion, before inspecting any main paired outcomes",
    "trigger":"Deterministic five-ID translation inspection revealed ko college_medicine/test/61 options C and D both I와 IV",
    "rule":"Any exact duplicate among options after Unicode NFC and whitespace collapse/strip, CASE SENSITIVE, in any selected language",
    "supersedes":"v1 casefold/NFKC rule retained in duplicate-option-audit.json; it falsely conflated biologically distinct Bb vs bb allele symbols. Revised before inspecting main paired outcomes, using text-only evidence.",
    "source":"Aligned dataset text only; no logits, accuracy or sensitivity accessed",
    "primary_policy":"Retain all frozen primary IDs; no reordering/correction or inference repetition",
    "sensitivity_policy":"Secondary original-input FE analysis excludes all flagged IDs symmetrically across languages/precisions; report as post-freeze textual QC",
    "flagged_ids":ids,"N_flagged":len(ids),"N_main_flagged":len(set(ids)&set(splits["main"])),
    "N_pilot_flagged":len(set(ids)&set(splits["pilot"])),"details":rows})
pd.DataFrame(rows).to_csv(ROOT/"manifests/duplicate-option-details-v2.csv",index=False)
event(ROOT/"results/logs/qc-audit-events.jsonl",kind="text_only_duplicate_option_audit",version=2,
      N_flagged=len(ids),N_main_flagged=len(set(ids)&set(splits["main"])),
      note="Primary sample unchanged; no model outcome used. Supersedes casefold false positives.")
print("Outcome-blind duplicate-option flags:",len(ids),"IDs; main",len(set(ids)&set(splits["main"])),"pilot",len(set(ids)&set(splits["pilot"])))
