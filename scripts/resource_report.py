import csv
import json
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds

from quantlang import ROOT

records=[]
raw_stats={}
for directory in sorted((ROOT/"results/raw").glob("*/*")):
    files=sorted(directory.glob("*.parquet"))
    if not files:
        continue
    frame=ds.dataset([str(p) for p in files],format="parquet").to_table(columns=[
        "run_id","peak_allocated_bytes","peak_reserved_bytes","runtime_seconds_per_prompt_amortized"]).to_pandas()
    for run_id,p in frame.groupby("run_id"):
        seconds=p.runtime_seconds_per_prompt_amortized.sum()
        raw_stats[run_id]={"stored_prompt_rows":len(p),"forward_scoring_seconds":seconds,
                           "forward_prompts_per_second":len(p)/seconds,
                           "peak_allocated_raw_GiB":p.peak_allocated_bytes.max()/2**30,
                           "peak_reserved_raw_GiB":p.peak_reserved_bytes.max()/2**30}
for metadata in sorted((ROOT/"results/logs").glob("*-metadata.json")):
    meta=json.loads(metadata.read_text())
    log=metadata.with_name(metadata.name.replace("-metadata.json",".jsonl"))
    if not log.exists():
        continue
    rows=[json.loads(s) for s in log.read_text().splitlines() if s.strip()]
    gpu=[]
    for row in rows:
        if row.get("kind")=="gpu_sample" and row.get("returncode")==0:
            try:
                values=next(csv.reader([row["stdout"].strip().splitlines()[0]]))
                gpu.append(float(values[1]))
            except (ValueError,IndexError,KeyError):
                pass
    finish=[r for r in rows if r.get("kind")=="finish"]
    progress=[r for r in rows if r.get("kind")=="progress"]
    records.append({"run_id":meta["run_id"],"model":meta["model"],"precision":meta["precision"],
                    "split":meta["args"]["split"],"completed_this_run":finish[-1]["completed"] if finish else None,
                    "run_seconds_excluding_load":finish[-1]["elapsed_seconds"] if finish else None,
                    "sampled_physical_peak_MiB":max(gpu) if gpu else None,"physical_samples":len(gpu),
                    "sample_interval_seconds":2,
                    "peak_allocated_logged_GiB":max([r["peak_allocated"] for r in progress],default=0)/2**30,
                    "peak_reserved_logged_GiB":max([r["peak_reserved"] for r in progress],default=0)/2**30,
                    "status":"finished" if finish and not finish[-1]["stopped"] else "active_or_stopped",
                    **raw_stats.get(meta["run_id"],{})})
pd.DataFrame(records).to_csv(ROOT/"results/tables/resource-use.csv",index=False)
print(pd.DataFrame(records).to_string(index=False))
