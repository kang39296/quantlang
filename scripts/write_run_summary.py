"""Finalize run/coverage summaries from actual artifacts, including reuse counts."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone

import pandas as pd
import pyarrow.parquet as pq

from quantlang import ROOT
from quantlang.analysis import table
from quantlang.io import atomic_json,digest,load_json

resources=pd.read_csv(ROOT/"results/tables/resource-use.csv")
draft_resources=pd.read_csv(ROOT/"results/tables/draft-authoring-resource-use.csv")
coverage=load_json(ROOT/"paper/draft_provenance.json")["coverage"]
smokes=[]
for path in sorted((ROOT/"manifests").glob("smoke-*.json")):
    s=load_json(path)
    smokes.append({"model":s["metadata"]["model"],"precision":s["metadata"]["precision"],
                   "status":s["status"],"N_pilot_prompts":len(s["comparisons"]),
                   "max_full_vs_final_logit_difference":max(r["full_final_max_abs"] for r in s["comparisons"]),
                   "latest_batch_vs_single_max_logit_difference":s["padding_batch_max_abs"],
                   "latest_batch_diagnostic_passed":s["batching_approved"],
                   "actual_experiment_batch_size":s["experimental_batch_size"]})
table(pd.DataFrame(smokes),"scoring-smoke-summary")
raw=[]
for directory in sorted((ROOT/"results/raw").glob("*/*")):
    if not directory.is_dir():
        continue
    files=sorted(directory.glob("*.parquet"))
    with ThreadPoolExecutor(max_workers=8) as pool:
        counts=list(pool.map(lambda p:pq.read_metadata(p).num_rows,files))
    raw.append({"model":directory.parent.name,"precision":directory.name,
                "shards":len(files),"stored_prompt_rows":sum(counts),
                "max_rows_per_shard":max(counts,default=0)})
frame=pd.DataFrame(raw)
if int(resources.stored_prompt_rows.sum())!=int(frame.stored_prompt_rows.sum()):
    raise RuntimeError("Per-run scanned rows and independent Parquet metadata counts disagree")
cutoff=datetime.now(timezone.utc).isoformat()
status={"generated_utc":cutoff,"primary_config_hash":digest(load_json(ROOT/"configs/main.frozen.json")),
        "coverage":coverage,"all_nonparaphrase_coverage_complete":all(r["missing"]==0 for r in coverage if r["split"]!="paraphrase"),
        "all_recorded_coverage_complete":all(r["missing"]==0 for r in coverage),
        "raw_storage":raw,"stored_forced_choice_prompt_rows":int(frame.stored_prompt_rows.sum()),
        "coverage_instances_including_reuse":sum(r["complete"] for r in coverage),
        "paraphrase_status":load_json(ROOT/"results/paraphrase-draft-status.json"),
        "paper_submitted":False,"report_format":"course/graduation research report"}
atomic_json(ROOT/"results/research-status.json",status)
marker="<!-- GENERATED RUN SUMMARY -->"
path=ROOT/"RUNS.md"
prefix=path.read_text().split(marker)[0].rstrip()
summary=(f"\n\n{marker}\n\n## Measured execution summary\n\nArtifact cutoff: {cutoff}. "
    "The underlying per-run JSONL, metadata and console logs retain exact commands, packages, checkpoint revisions, GPU samples and errors.\n\n"
    "### Frozen-condition coverage\n\n"+pd.DataFrame(coverage).to_markdown(index=False)+
    "\n\n### Actual stored forced-choice inference\n\n"+frame.to_markdown(index=False)+
    f"\n\nStored prompt evaluations: **{status['stored_forced_choice_prompt_rows']}**. "
    f"Summed condition coverage: **{status['coverage_instances_including_reuse']}**; exact original-input baselines are reused across experiment subsets. "
    "Smoke/throughput diagnostic forwards and text-authoring generation are separate and are not included in this stored forced-choice count.\n\n"
    "### Measured resources\n\n"+resources.to_markdown(index=False,floatfmt=".3f")+
    "\n\nPhysical GPU memory is sampled every 2 seconds, including the desktop and CUDA context; it differs from PyTorch allocated/reserved memory. "
    "Exact per-prompt allocated/reserved maxima are scanned from raw records; progress-only maxima are separately labeled. Forward-scoring time includes input construction, synchronization and score transfer. Wall timing is a feasibility measurement with precision conditions executed sequentially, not a controlled speed/energy benchmark.\n\n"
    "### Separate text-authoring resources\n\n"+draft_resources.to_markdown(index=False,floatfmt=".3f")+
    "\n\nAuthoring includes retained failed/superseded versions and unreviewed drafts. These are not additional quantization-benchmark outcomes. Interrupted runs report their last logged progress, not a fabricated completion time.\n\n"
    "### Errors and deviations retained\n\n"
    "- Restricted sandbox DNS/GPU access failed initially; authorized execution provided access without driver changes.\n"
    "- Initial NF4 batch agreement exceeded the fixed tolerance; every experiment uses batch1, including FP16 and FP4. All final-position/full-forward smoke comparisons passed.\n"
    "- Anonymous Gemma requests returned HTTP401. Automatic approval review first rejected reading the existing credential; that command did not execute. Explicit user authorization then resolved official access/download. The 1B fallback followed the frozen memory-only rule.\n"
    "- The first Gemma preparation imported HF before project-cache setup and failed; imports/cache order was corrected before authenticated download.\n"
    "- Table filename extension handling was corrected and analyses regenerated from saved logits; no inference was repeated for this reporting fix.\n"
    "- Post-freeze text-only duplicate-option audits and the corrected case-sensitive secondary sensitivity are documented in DECISIONS.md; primary IDs remain frozen.\n"
    "- The original paraphrase guard rejected incomplete human approvals as designed. The user later authorized an explicit independent AI-review amendment; completed evidence and exact text/token identity are required by the new guard. AI review never populates human approval fields.\n"
    "- An interim report assembly attempted before coverage refresh was complete and correctly refused stale/incomplete coverage; later assembly uses the refreshed measured provenance.\n\n"
    "- Draft authoring v1/v2 produced answers or added statements. They were stopped/superseded, preserved, and replaced by v3 authoring with a separate budgeted7B generator. Semantic/hint/source risks were handled under the amended AI cross-review protocol; any completed3B outcomes are separately identified in measured coverage. Human validation remains unavailable.\n"
    "- LaTeX underscore escaping was corrected and tables re-exported from unchanged measured CSVs.\n\n"
    "### Paraphrase review provenance and report\n\n"+str(status["paraphrase_status"])+
    "\n\nThe user selected a course/graduation report. English section drafts and the assembled report are in paper/. No external submission occurred. "
    "Reproduction commands and exact resume behavior are documented in README.md.\n")
path.write_text(prefix+summary)
print({k:v for k,v in status.items() if k not in ["coverage","raw_storage"]})
