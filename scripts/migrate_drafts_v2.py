"""Preserve a superseded authoring version; reset only unchanged machine drafts."""
import argparse
from datetime import datetime,timezone
import hashlib

import pandas as pd

from quantlang import ROOT
from quantlang.interventions import SYSTEM_REVIEW_REASONS
from quantlang.io import atomic_json,load_json

parser=argparse.ArgumentParser()
parser.add_argument("--source-version",choices=["v1","v2"],default="v1")
args=parser.parse_args()
next_version="v2" if args.source_version=="v1" else "v3"
record=ROOT/f"manifests/paraphrase-draft-{next_version}-migration.json"
if record.exists():
    print("Migration already recorded; no edits")
    raise SystemExit(0)
path=ROOT/"manifests/paraphrase_review.csv"
review=pd.read_csv(path,keep_default_na=False)
archive=ROOT/f"manifests/archive/paraphrase_review-draft-{args.source_version}.csv"
archive.parent.mkdir(exist_ok=True)
if archive.exists():
    raise RuntimeError("Archive already exists without migration record; inspect before proceeding")
archive.write_bytes(path.read_bytes())
cleared=0
source=ROOT/"results/paraphrase_drafts"
if args.source_version!="v1":
    source=source/args.source_version
for artifact in source.glob("*.json"):
    if artifact.name.endswith(("-metadata.json","-error.json")):
        continue
    d=load_json(artifact)
    mask=review.sample_id.eq(d["sample_id"])&review.language.eq(d["language"])
    i=review.index[mask][0]
    human_fields=["approved","reviewer","reviewer_2","semantic_equivalence","answer_preserved","hint_added"]
    untouched=all(not str(review.loc[i,c]).strip() for c in human_fields)
    same=all(str(review.loc[i,c])==str(d[c]) for c in ["short_variant","long_variant"])
    auto_reason=not str(review.loc[i,"reason"]).strip() or str(review.loc[i,"reason"]).strip() in SYSTEM_REVIEW_REASONS
    if untouched and same and auto_reason:
        for c in ["short_variant","long_variant","short_actual_tokens","long_actual_tokens","reason"]:
            review.loc[i,c]=""
        cleared+=1
tmp=path.with_suffix(".csv.tmp")
review.to_csv(tmp,index=False)
tmp.replace(path)
atomic_json(record,{"created_utc":datetime.now(timezone.utc).isoformat(),"archived_review_csv":str(archive.relative_to(ROOT)),
    "archived_sha256":hashlib.sha256(archive.read_bytes()).hexdigest(),"unchanged_machine_draft_rows_reset":cleared,
    "source_version":args.source_version,"source_artifacts_preserved":True,
    "next_protocol":"draft-v2-editor-question-only" if next_version=="v2" else "draft-v3-7b-editor-question-only",
    "reason":"Spot checks found answer-like outputs or added statements. No paraphrase outcome was evaluated. Next version uses editing-only instructions with no options/gold and a deterministic bilingual functional check; v3 additionally uses a larger hardware-budgeted local generator and statement-count constraints.",
    "human_review_still_required":True})
print("Archived",args.source_version,"CSV and reset",cleared,"unchanged machine-draft rows; human edits preserved")
