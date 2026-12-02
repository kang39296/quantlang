"""Validate staged feedback responses without replacing reviewed benchmark data."""
import json
import hashlib
from datetime import datetime,timezone
from pathlib import Path

import pandas as pd

from . import ROOT
from .human_review import TEXT_FIELDS, read_current, reviewed_hash
from .io import atomic_json, digest, load_json
from .paraphrase_constraints import REVISION, require_pair
from .prompts import tokenizer_for


def repair_payload(root=ROOT):
    root=Path(root)
    proposals=load_json(root/'manifests/paraphrase-feedback-repairs.json')
    if proposals.get('format')!='quantlang-feedback-repair-proposals-v1' or proposals.get('revision')!=REVISION:
        raise ValueError('Unsupported feedback proposal format')
    frame,_=read_current(root)
    current={(r['sample_id'],r['language']):r for r in frame.to_dict('records')}
    pending={key for key,r in current.items() if r['reviewer'].strip() and r['approved']==''}
    items=proposals['items']
    keys=[(item['sample_id'],item['language']) for item in items]
    if len(set(keys))!=len(keys) or set(keys)!=pending:
        raise ValueError('Feedback responses must cover the exact unresolved human selection')
    tok,_=tokenizer_for('Qwen/Qwen2.5-3B-Instruct')
    rows=[]
    for item in items:
        key=(item['sample_id'],item['language']);before=item['before'];after=item['after']
        if (reviewed_hash(current[key])!=item['previous_text_hash'] or
                any(current[key][f]!=before[f] for f in TEXT_FIELDS) or current[key]['reason']!=item['feedback']):
            raise ValueError('Feedback response is stale relative to human-reviewed text or note')
        if any(after[f]!=before[f] for f in ['sample_id','language','gold_answer']):
            raise ValueError('Feedback correction must preserve identity and gold label')
        if reviewed_hash(after)!=item['proposed_text_hash']:
            raise ValueError('Feedback proposal text hash mismatch')
        if item['status'] not in ['correction_proposed','unresolved_source_exclusion_proposed']:
            raise ValueError('Unsupported feedback response status')
        if not item['response'].strip() or not item['feedback'].strip():
            raise ValueError('Missing feedback or response')
        reference=current[(item['sample_id'],'en')]
        if (item['reference']['text_hash']!=reviewed_hash(reference)
                or item['reference']['question']!=reference['original']
                or item['reference']['options_json']!=reference['options_json']):
            raise ValueError('Feedback source reference differs from pinned English text')
        options=json.loads(after['options_json'])
        if len(options)!=4 or any(not isinstance(v,str) or not v.strip() for v in options):
            raise ValueError('Four explicit answer options required')
        source={'sample_id':key[0],'language':key[1],'question':after['original'],
                'answer':after['gold_answer'],**{'option_'+a:v for a,v in zip('abcd',options)}}
        checks=require_pair(tok,source,after['short_variant'],after['long_variant'])
        changed=any(before[f]!=after[f] for f in TEXT_FIELDS)
        if changed!=(item['status']=='correction_proposed'):
            raise ValueError('Feedback correction status must match the actual text changes')
        labels={'original':'기준문','short_variant':'축약문','long_variant':'확장문','options_json':'선택지'}
        changes=[{'label':label,'before':before[field],'after':after[field]}
                 for field,label in labels.items() if before[field]!=after[field]]
        rows.append({**after,'text_hash':reviewed_hash(after),'checks':checks,'ready':True,
                     'previous_judgment':None,'previous_feedback':item['feedback'],
                     'repair_status':item['status'],'repair_response':item['response'],
                     'repair_reference':item['reference'],'repair_changes':changes,
                     'proposal_item_hash':digest(item),'duplicate_options':len(set(options))<4,
                     'ai_precheck_status':'pending_human_reassessment'})
    proposal_hash=digest(proposals)
    reviewed=root/'manifests/paraphrase-feedback-review.json'
    if reviewed.exists():
        evidence=load_json(reviewed)
        if evidence.get('proposal_set_hash')!=proposal_hash:
            raise ValueError('Recorded repair decisions refer to a different proposal set')
        explicit={(r['sample_id'],r['language']):r for r in evidence['judgments']}
        for row in rows:
            judgment=explicit.get((row['sample_id'],row['language']))
            if judgment:
                if judgment['text_hash']!=row['text_hash'] or judgment['proposal_item_hash']!=row['proposal_item_hash']:
                    raise ValueError('Recorded repair decision text has changed')
                row['previous_judgment']=judgment
    reviewers={current[key]['reviewer'].strip() for key in keys}
    return {'revision':REVISION,'rows':rows,'view_mode':'feedback_repairs',
            'previous_reviewer':next(iter(reviewers)) if len(reviewers)==1 else '',
            'omitted_rows':len(frame)-len(rows),'proposal_set_hash':proposal_hash,
            'judgment_format':'quantlang-human-repair-judgments-v1',
            'correction_count':sum(item['status']=='correction_proposed' for item in items),
            'unresolved_count':sum(item['status']=='unresolved_source_exclusion_proposed' for item in items)}


def apply_repair_judgments(document,root=ROOT):
    """Record explicit proposal judgments; promotion remains a separate data step."""
    root=Path(root)
    if (root/'manifests/paraphrase-approved.json').exists():
        raise ValueError('Approval is already frozen; do not change source correction proposals')
    if (document.get('format')!='quantlang-human-repair-judgments-v1'
            or document.get('revision')!=REVISION or document.get('personally_reviewed') is not True
            or document.get('review_scope')!='source_correction_and_variant_equivalence'):
        raise ValueError('Explicit human source-correction review attestation required')
    reviewer=document.get('reviewer','')
    if not isinstance(reviewer,str) or not reviewer.strip():
        raise ValueError('An explicit reviewer name is required')
    current=repair_payload(root)
    if document.get('proposal_set_hash')!=current['proposal_set_hash']:
        raise ValueError('Reviewed correction proposal set has changed')
    entries=document.get('judgments')
    if not isinstance(entries,list) or not entries:
        raise ValueError('No explicit repair judgments supplied')
    by_key={(r['sample_id'],r['language']):r for r in current['rows']}
    updates={}
    for judgment in entries:
        key=(judgment.get('sample_id'),judgment.get('language'))
        if key not in by_key or key in updates:
            raise ValueError('Unknown or duplicate repair judgment')
        row=by_key[key]
        if judgment.get('text_hash')!=row['text_hash'] or judgment.get('proposal_item_hash')!=row['proposal_item_hash']:
            raise ValueError('Reviewed repair text or response has changed')
        decision=judgment.get('decision');reason=judgment.get('reason','')
        if decision not in ['pass','exclude','uncertain'] or not isinstance(reason,str):
            raise ValueError('Unsupported repair decision')
        if decision!='pass' and not reason.strip():
            raise ValueError('Exclusion/uncertainty requires a reason')
        updates[key]={**{f:judgment[f] for f in ['sample_id','language','text_hash','proposal_item_hash','decision']},
                      'reason':reason.strip(),'reviewer':reviewer.strip(),'personally_reviewed':True}
    judgments={key:row['previous_judgment'] for key,row in by_key.items() if row['previous_judgment']}
    judgments.update(updates)
    result={'format':'quantlang-validated-feedback-review-v1','revision':REVISION,
            'proposal_set_hash':current['proposal_set_hash'],'review_scope':document['review_scope'],
            'judgments':sorted(judgments.values(),key=lambda r:(r['sample_id'],r['language'])),
            'active_data_promoted':False,'inference_permitted':False}
    atomic_json(root/'manifests/paraphrase-feedback-review.json',result)
    return {'imported_judgments':len(updates),'reviewed_proposal_rows':len(judgments),
            'approved_proposal_rows':sum(r['decision']=='pass' for r in judgments.values()),
            'excluded_proposal_rows':sum(r['decision']=='exclude' for r in judgments.values()),
            'uncertain_proposal_rows':sum(r['decision']=='uncertain' for r in judgments.values()),
            'active_data_promoted':False,'inference_permitted':False}


def finalize_repair_review(root=ROOT, exclusion_instruction=None):
    """Commit final human decisions and source corrections before UI cleanup.

    A later explicit instruction can override the downloaded pass decisions for
    the preidentified unresolved source problems, always paired by question ID.
    A small journal makes the multi-file replacement restartable.
    """
    from .paraphrase_sources import FIELDS
    root=Path(root)
    pending=root/'manifests/.paraphrase-finalization.pending.json'
    if (root/'manifests/paraphrase-approved.json').exists():
        raise ValueError('Final human approval is already frozen')
    if not pending.exists():
        document=repair_payload(root)
        proposals=load_json(root/'manifests/paraphrase-feedback-repairs.json')
        evidence=load_json(root/'manifests/paraphrase-feedback-review.json')
        frame,_=read_current(root)
        rows={(r['sample_id'],r['language']):r for r in frame.to_dict('records')}
        decisions={(r['sample_id'],r['language']):r['previous_judgment'] for r in document['rows']}
        if any(not r or r['decision']=='uncertain' for r in decisions.values()):
            raise ValueError('Every feedback response needs a final explicit human decision')
        unresolved={item['sample_id'] for item in proposals['items']
                    if item['status']=='unresolved_source_exclusion_proposed'}
        excluded={key[0] for key,r in decisions.items() if r['decision']=='exclude'}
        if exclusion_instruction is not None:
            if not isinstance(exclusion_instruction,str) or not exclusion_instruction.strip():
                raise ValueError('An explicit user exclusion instruction is required')
            excluded.update(unresolved)
        reasons={item['sample_id']:item['response'] for item in proposals['items']
                 if item['status']=='unresolved_source_exclusion_proposed'}
        sources={(r['sample_id'],r['language']):r for r in pd.read_parquet(root/'data/aligned.parquet').to_dict('records')}
        overlay=[]
        for item in proposals['items']:
            key=(item['sample_id'],item['language']);judgment=decisions[key]
            if key[0] in excluded:
                continue
            if judgment['decision']!='pass':
                raise ValueError('No implicit approval of repair proposals')
            row=rows[key];row.update(item['after'])
            row.update(reviewer=judgment['reviewer'],approved='true',semantic_equivalence='true',
                       answer_preserved='true',hint_added='false',reason=judgment['reason'])
            row['human_review_note_ko']=''
            row['ai_precheck_status']='superseded_by_final_human_review'
            row['ai_peer_reviewed']=False
            row['ai_precheck_reason']='Revised after feedback; explicit final human source and variant review completed'
            if item['status']=='correction_proposed':
                canonical=sources[key]
                after={'question':row['original'],**{'option_'+a:v for a,v in zip('abcd',json.loads(row['options_json']))}}
                overlay.append({'sample_id':key[0],'language':key[1],
                    'before':{f:canonical[f] for f in FIELDS},'after':after,
                    'gold_answer':canonical['answer'],'reason':item['response'],
                    'reviewer':judgment['reviewer'],'human_approved':True,
                    'reviewed_text_hash':reviewed_hash(row),'proposal_item_hash':digest(item)})
        reviewers={r['reviewer'] for r in decisions.values()}
        if len(reviewers)!=1:
            raise ValueError('Specify the named reviewer for paired exclusion adjudication')
        reviewer=next(iter(reviewers))
        for key,row in rows.items():
            if key[0] in excluded:
                row.update(reviewer=reviewer,approved='false',semantic_equivalence='',answer_preserved='',hint_added='',
                           machine_status='excluded_source_integrity',
                           reason='원문 문제에 대한 최종 사용자 제외 지시 및 en/ko 대응 제외: '+reasons.get(key[0],'명시적 사람 제외 판단'))
            elif row['approved']!='true' or not row['reviewer'].strip():
                raise ValueError('Unreviewed row remains in final worklist')
        tok,_=tokenizer_for('Qwen/Qwen2.5-3B-Instruct')
        for key,row in rows.items():
            if row['approved']!='true':continue
            source={**sources[key],'question':row['original'],
                    **{'option_'+a:v for a,v in zip('abcd',json.loads(row['options_json']))}}
            checks=require_pair(tok,source,row['short_variant'],row['long_variant'])
            for variant,check in checks.items():
                row.update({variant+'_actual_tokens':check['question_tokens'],variant+'_input_tokens':check['input_tokens'],
                            variant+'_target_min':check['target_min'],variant+'_target_max':check['target_max'],variant+'_checks':''})
            row.update(original_question_tokens=checks['short']['original_question_tokens'],
                       original_input_tokens=checks['short']['original_input_tokens'],machine_status='human_review_complete')
        result=pd.DataFrame(list(rows.values()),columns=frame.columns)
        counts=result.groupby('sample_id').approved.apply(lambda v:set(v))
        if any(len(v)!=1 for v in counts):raise ValueError('Final inclusion must be paired in en/ko')
        review={'format':'quantlang-final-human-review-v1','revision':REVISION,'status':'complete',
            'review_type':'human','human_validated':True,'completed_utc':datetime.now(timezone.utc).isoformat(),
            'reviewer':reviewer,'human_decided_rows':len(result),'human_approved_rows':int(result.approved.eq('true').sum()),
            'human_excluded_rows':int(result.approved.eq('false').sum()),'human_uncertain_rows':0,
            'retained_ids':int(sum(v=={'true'} for v in counts)), 'excluded_ids':sorted(excluded),
            'source_corrected_rows':len(overlay),'inference_complete':False,
            'approval_evidence':{'proposal_set_hash':document['proposal_set_hash'],
                'downloaded_feedback_judgments':evidence['judgments'],
                'initial_judgment_file_sha256':proposals['human_judgment_file_sha256'],
                'later_user_instruction':exclusion_instruction,
                'instruction_scope':'Pairwise exclusion of the preidentified unresolved source IDs; overrides earlier downloaded pass judgments'},
            'final_review_text_hash':digest([reviewed_hash(r) for r in rows.values()])}
        corrected={'format':'quantlang-paraphrase-source-corrections-v1','revision':REVISION,
            'base_dataset_revision':next(iter(sources.values()))['dataset_revision'],
            'review_type':'human','human_validated':True,
            'scope':'Paraphrase baseline, short and long only; benchmark canonical data unchanged',
            'corrections':overlay}
        atomic_json(pending,{'before_csv_sha256':hashlib.sha256((root/'manifests/paraphrase_review.csv').read_bytes()).hexdigest(),
                             'csv':result.to_csv(index=False),'corrections':corrected,'review':review})
    journal=load_json(pending)
    active=root/'manifests/paraphrase_review.csv'
    final_hash=hashlib.sha256(journal['csv'].encode()).hexdigest()
    if hashlib.sha256(active.read_bytes()).hexdigest() not in {journal['before_csv_sha256'],final_hash}:
        raise ValueError('Active human work changed during finalization; refusing overwrite')
    atomic_json(root/'manifests/paraphrase-source-corrections.json',journal['corrections'])
    temporary=active.with_suffix('.csv.tmp');temporary.write_text(journal['csv']);temporary.replace(active)
    read_current(root)
    atomic_json(root/'manifests/paraphrase-human-review-status.json',journal['review'])
    pending.unlink()
    return journal['review']
