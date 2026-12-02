"""Export and import explicit human judgments bound to exact current text."""
import json
from pathlib import Path

import pandas as pd

from . import ROOT
from .interventions import validate_review_original
from .io import atomic_json, digest, load_json
from .paraphrase_constraints import REVISION, assess_variant
from .prompts import tokenizer_for

TEXT_FIELDS = ['sample_id', 'language', 'original', 'options_json', 'gold_answer', 'short_variant', 'long_variant']


def reviewed_hash(row):
    return digest({field: row[field] for field in TEXT_FIELDS})


def read_current(root=ROOT):
    root = Path(root)
    frame = pd.read_csv(root / 'manifests/paraphrase_review.csv', keep_default_na=False)
    ids = load_json(root / 'manifests/splits.json')['paraphrase']
    if frame.duplicated(['sample_id', 'language']).any() or set(zip(frame.sample_id, frame.language)) != {(i,l) for i in ids for l in ['en','ko']}:
        raise ValueError('Current worklist must cover the complete paired source selection')
    from .paraphrase_sources import effective_sources
    sources = effective_sources(root).set_index(['sample_id','language'])
    for row in frame.to_dict('records'):
        validate_review_original(row, sources.loc[(row['sample_id'],row['language'])].to_dict())
        if row.get('draft_protocol') != REVISION:
            raise ValueError('Unexpected current draft revision')
    return frame, sources


def payload(root=ROOT, uncertain_only=False):
    frame, sources = read_current(root)
    total_rows=len(frame)
    if uncertain_only:
        frame=frame[frame.reviewer.astype(str).str.strip().ne('') & frame.approved.eq('')]
    tok, _ = tokenizer_for('Qwen/Qwen2.5-3B-Instruct')
    rows = []
    for r in frame.to_dict('records'):
        source = sources.loc[(r['sample_id'],r['language'])].to_dict()
        source.update(sample_id=r['sample_id'], language=r['language'])
        checks = {v:assess_variant(tok,source,r[v+'_variant'],v) for v in ['short','long']}
        previous=None
        if str(r.get('reviewer','')).strip():
            previous={'sample_id':r['sample_id'],'language':r['language'],'text_hash':reviewed_hash(r),
                      'decision':'pass' if str(r.get('approved','')).lower()=='true' else
                                 'exclude' if str(r.get('approved','')).lower()=='false' else 'uncertain',
                      'reason':r.get('reason','')}
        rows.append({**{f:r[f] for f in TEXT_FIELDS}, 'text_hash':reviewed_hash(r),
                     'previous_judgment':previous,
                     'checks':checks, 'ready':all(c['eligible'] for c in checks.values()),
                     'ai_precheck_status':r.get('ai_precheck_status','pending'),
                     'ai_precheck_reason':r.get('ai_precheck_reason',''),
                     'human_review_note_ko':r.get('human_review_note_ko',''),
                     'duplicate_options':str(r.get('source_duplicate_option_flag','')).lower()=='true'})
    reviewers={str(v).strip() for v in frame.reviewer if str(v).strip()}
    return {'revision':REVISION, 'rows':rows,
            'view_mode':'uncertain_only' if uncertain_only else 'all',
            'previous_reviewer':next(iter(reviewers)) if len(reviewers)==1 else '',
            'omitted_rows':total_rows-len(frame)}


def apply_judgments(document, root=ROOT):
    root = Path(root)
    if (root/'manifests/paraphrase-approved.json').exists():
        raise ValueError('Approval is already frozen; do not overwrite reviewed decisions')
    if (document.get('revision') != REVISION or document.get('format') != 'quantlang-human-judgments-v1'
            or document.get('personally_reviewed') is not True):
        raise ValueError('Missing human attestation or incorrect judgment format/revision')
    reviewer = document.get('reviewer','')
    if not isinstance(reviewer,str) or not reviewer.strip():
        raise ValueError('An explicit reviewer name is required')
    entries = document.get('judgments')
    if not isinstance(entries,list) or not entries:
        raise ValueError('No explicit human judgments supplied')
    frame,sources = read_current(root)
    current = {(r['sample_id'],r['language']):r for r in frame.to_dict('records')}
    tok,_ = tokenizer_for('Qwen/Qwen2.5-3B-Instruct')
    updates={}
    for judgment in entries:
        key=(judgment.get('sample_id'),judgment.get('language'))
        if key in updates or key not in current:
            raise ValueError('Duplicate or unknown judgment key')
        row=current[key]
        if judgment.get('text_hash') != reviewed_hash(row):
            raise ValueError('Reviewed text has changed; human judgment cannot transfer to edited text')
        decision=judgment.get('decision')
        reason=judgment.get('reason','')
        if decision not in ['pass','exclude','uncertain'] or not isinstance(reason,str):
            raise ValueError('Unsupported human decision')
        if decision != 'pass' and not reason.strip():
            raise ValueError('Exclusion/uncertainty requires a reason')
        if decision == 'pass':
            source=sources.loc[key].to_dict()
            source.update(sample_id=key[0], language=key[1])
            for variant in ['short','long']:
                if not assess_variant(tok,source,row[variant+'_variant'],variant)['eligible']:
                    raise ValueError('Human approval cannot bypass hard mechanical eligibility')
        updates[key]={'reviewer':reviewer.strip(),'approved':'true' if decision=='pass' else 'false' if decision=='exclude' else '',
                      'semantic_equivalence':'true' if decision=='pass' else '',
                      'answer_preserved':'true' if decision=='pass' else '',
                      'hint_added':'false' if decision=='pass' else '', 'reason':reason.strip()}
    for index,row in frame.iterrows():
        update=updates.get((row.sample_id,row.language))
        if update:
            for field,value in update.items():
                frame.loc[index,field]=value
    path=root/'manifests/paraphrase_review.csv'
    temporary=path.with_suffix('.csv.tmp')
    frame.to_csv(temporary,index=False)
    temporary.replace(path)
    summary={'revision':REVISION,'reviewer':reviewer.strip(),'imported_judgments':len(updates),
             'human_decided_rows':int(frame.approved.isin(['true','false']).sum()),
             'human_approved_rows':int(frame.approved.eq('true').sum()),
             'human_uncertain_rows':int((frame.reviewer.ne('')&frame.approved.eq('')).sum())}
    atomic_json(root/'manifests/paraphrase-human-review-status.json',summary)
    return summary
