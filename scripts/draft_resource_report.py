"""Separate GPU/resource history for text authoring, including failed versions."""
import csv
import json

import pandas as pd

from quantlang import ROOT
from quantlang.analysis import table

root=ROOT/"results/paraphrase_drafts"
rows=[]
for path in sorted(root.rglob("*-metadata.json")):
    meta=json.loads(path.read_text())
    run_id=meta.get("run_id",path.name.removesuffix("-metadata.json"))
    log=ROOT/f"results/logs/{run_id}.jsonl"
    events=[json.loads(s) for s in log.read_text().splitlines() if s.strip()] if log.exists() else []
    physical=[]
    for e in events:
        if e.get("kind")=="gpu_sample" and e.get("returncode")==0:
            try:
                physical.append(float(next(csv.reader([e["stdout"].strip().splitlines()[0]]))[1]))
            except (KeyError,ValueError,IndexError):
                pass
    finish=[e for e in events if e.get("kind")=="draft_finish"]
    progress=[e for e in events if e.get("kind")=="draft_progress"]
    latest=finish[-1] if finish else (progress[-1] if progress else {})
    rows.append({"run_id":run_id,"model":meta["model"],"precision":meta["precision"],
        "draft_protocol":meta.get("draft_protocol","v1 options-shown attempt"),
        "pending_rows_at_start":meta.get("pending_rows"),
        "succeeded":finish[-1]["succeeded"] if finish else None,
        "failed":finish[-1]["failed"] if finish else None,
        "elapsed_seconds_last_logged":latest.get("elapsed_seconds"),"generated_tokens_last_logged":latest.get("generated_tokens"),
        "peak_allocated_logged_GiB":latest.get("peak_allocated_bytes",0)/2**30,
        "peak_reserved_logged_GiB":latest.get("peak_reserved_bytes",0)/2**30,
        "sampled_physical_peak_MiB":max(physical) if physical else None,
        "status":"finished authoring; human review pending" if finish else "interrupted or active; retained artifacts"})
table(pd.DataFrame(rows),"draft-authoring-resource-use")
print(pd.DataFrame(rows).to_string(index=False))
