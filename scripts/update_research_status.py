"""Refresh current measured coverage without generating a manuscript or backups."""
from datetime import datetime, timezone
import hashlib

import pyarrow.parquet as pq

from quantlang import ROOT
from quantlang.analysis import MODEL, audit
from quantlang.io import atomic_json, load_json

status=load_json(ROOT/'results/research-status.json')
status['coverage']=audit(MODEL)+audit('google/gemma-3-1b-it')
status['all_recorded_coverage_complete']=all(r['missing']==0 for r in status['coverage'])
status['all_nonparaphrase_coverage_complete']=all(r['missing']==0 for r in status['coverage'] if r['split']!='paraphrase')
status['all_planned_experiments_complete']=status['all_recorded_coverage_complete'] and any(r['split']=='paraphrase' for r in status['coverage'])
storage=[]
for directory in sorted((ROOT/'results/raw').glob('*/*')):
    files=list(directory.glob('*.parquet'))
    if not files:continue
    counts=[pq.ParquetFile(path).metadata.num_rows for path in files]
    storage.append({'model':directory.parent.name,'precision':directory.name,'shards':len(files),
                    'stored_prompt_rows':sum(counts),'max_rows_per_shard':max(counts)})
status['raw_storage']=storage
status['stored_forced_choice_prompt_rows']=sum(r['stored_prompt_rows'] for r in storage)
status['coverage_instances_including_reuse']=sum(r['complete'] for r in status['coverage'])
review=ROOT/'results/paraphrase-draft-status.json'
status['paraphrase_status']=load_json(review) if review.exists() else {'status':'awaiting_new_data_and_review'}
paraphrase_coverage=[row for row in status['coverage'] if row['split']=='paraphrase']
status['paraphrase_status']['inference_complete']=(len(paraphrase_coverage)==2 and all(row['missing']==0 for row in paraphrase_coverage))
approval=ROOT/'manifests/paraphrase-approved.json'
if approval.exists():
    approved=load_json(approval)
    status['paraphrase_status']['review_type']=approved.get('review_type','human')
    status['paraphrase_status']['approved_ids']=len({row['sample_id'] for row in approved['decisions']})
    status['paraphrase_status']['inference_permitted']=True
    provenance=ROOT/'results/processed/paraphrase-Qwen2.5-3B-Instruct-nf4-analysis-provenance.json'
    analyzed=False
    if provenance.exists():
        measured=load_json(provenance)
        analyzed=(measured.get('approval_manifest_sha256')==hashlib.sha256(approval.read_bytes()).hexdigest()
                  and measured.get('N_ids')==status['paraphrase_status']['approved_ids'])
        if not analyzed:
            raise ValueError('Stored paraphrase analysis differs from the final reviewed experiment')
    status['paraphrase_status']['analysis_complete']=analyzed
    if status['paraphrase_status']['inference_complete']:
        status['paraphrase_status']['status']='complete' if analyzed else 'inference_complete_analysis_pending'
    status['all_planned_experiments_complete'] &= analyzed
if review.exists():
    atomic_json(review,status['paraphrase_status'])
status['generated_utc']=datetime.now(timezone.utc).isoformat()
atomic_json(ROOT/'results/research-status.json',status)
