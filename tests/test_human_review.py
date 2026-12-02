import copy
import json

import pandas as pd
import pytest

import quantlang.human_review as review
from quantlang.paraphrase_constraints import REVISION


class Tokenizer:
    def encode(self,text,add_special_tokens=False):
        return text.split()

    def apply_chat_template(self,messages,tokenize=False,add_generation_prompt=True):
        return messages[0]['content']+' assistant'


@pytest.fixture
def worklist(tmp_path,monkeypatch):
    (tmp_path/'manifests').mkdir();(tmp_path/'data').mkdir()
    (tmp_path/'manifests/splits.json').write_text(json.dumps({'paraphrase':['id1']}))
    sources=[];rows=[]
    for language in ['en','ko']:
        source={'sample_id':'id1','language':language,'question':'one two three four five six seven eight nine ten?',
                'answer':'A',**{'option_'+a:a for a in 'abcd'}}
        sources.append(source)
        row={'sample_id':'id1','language':language,'original':source['question'],
             'options_json':json.dumps(list('abcd')),'gold_answer':'A',
             'short_variant':'one two three four five six seven?',
             'long_variant':'one two three four five six seven eight nine ten eleven twelve thirteen?',
             'draft_protocol':REVISION}
        row.update({f:'' for f in ['reviewer','reviewer_2','semantic_equivalence','answer_preserved','hint_added','approved','reason']})
        rows.append(row)
    pd.DataFrame(sources).to_parquet(tmp_path/'data/aligned.parquet',index=False)
    pd.DataFrame(rows).to_csv(tmp_path/'manifests/paraphrase_review.csv',index=False)
    monkeypatch.setattr(review,'tokenizer_for',lambda model:(Tokenizer(),'revision'))
    document={'format':'quantlang-human-judgments-v1','revision':REVISION,'reviewer':'Test person',
              'personally_reviewed':True,'judgments':[{'sample_id':'id1','language':'en','decision':'pass',
                  'text_hash':review.reviewed_hash(rows[0]),'reason':''}]}
    return tmp_path,rows,document


def test_partial_human_import_never_approves_unreviewed_language(worklist):
    root,rows,document=worklist
    result=review.apply_judgments(document,root)
    assert result['human_decided_rows']==result['human_approved_rows']==1
    actual=pd.read_csv(root/'manifests/paraphrase_review.csv',keep_default_na=False)
    assert actual.iloc[0].approved=='true'
    assert actual.iloc[1].approved==actual.iloc[1].reviewer==''


def test_stale_text_judgment_is_rejected_without_overwriting(worklist):
    root,rows,document=worklist
    path=root/'manifests/paraphrase_review.csv';before=path.read_bytes()
    document['judgments'][0]['text_hash']='stale'
    with pytest.raises(ValueError,match='text has changed'):
        review.apply_judgments(document,root)
    assert path.read_bytes()==before


def test_human_import_cannot_bypass_token_constraints(worklist):
    root,rows,document=worklist
    rows[0]['short_variant']=rows[0]['original']
    pd.DataFrame(rows).to_csv(root/'manifests/paraphrase_review.csv',index=False)
    document['judgments'][0]['text_hash']=review.reviewed_hash(rows[0])
    with pytest.raises(ValueError,match='mechanical eligibility'):
        review.apply_judgments(document,root)


def test_missing_personal_attestation_is_rejected(worklist):
    root,rows,document=worklist;document['personally_reviewed']=False
    with pytest.raises(ValueError,match='attestation'):
        review.apply_judgments(document,root)


def test_uncertainty_stays_pending_and_requires_reason(worklist):
    root,rows,document=worklist
    document['judgments'][0].update(decision='uncertain',reason='Source ambiguity')
    result=review.apply_judgments(document,root)
    assert result['human_approved_rows']==0 and result['human_uncertain_rows']==1


def test_uncertain_export_keeps_previous_note_and_omits_passed_language(worklist):
    root,rows,document=worklist
    document['judgments'].append({'sample_id':'id1','language':'ko','decision':'uncertain',
        'text_hash':review.reviewed_hash(rows[1]),'reason':'기존 검토 메모'})
    review.apply_judgments(document,root)
    before=(root/'manifests/paraphrase_review.csv').read_bytes()
    exported=review.payload(root,uncertain_only=True)
    assert len(exported['rows'])==1 and exported['rows'][0]['language']=='ko'
    assert exported['rows'][0]['previous_judgment']['reason']=='기존 검토 메모'
    assert exported['rows'][0]['previous_judgment']['decision']=='uncertain'
    assert exported['omitted_rows']==1 and exported['previous_reviewer']=='Test person'
    assert (root/'manifests/paraphrase_review.csv').read_bytes()==before


def test_review_html_round_trips_mathematical_symbols_and_script_text():
    import importlib.util
    import re
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'scripts/paraphrase_human_review.py'
    spec=importlib.util.spec_from_file_location('review_page_test',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    document={'rows':[{'original':'x < y; </script><script>literal text</script>'}]}
    html=module.render_document(document)
    embedded=re.search(r'<script id="dataset" type="application/json">(.*?)</script>',html,re.S).group(1)
    assert json.loads(embedded)==document
    assert '<' not in embedded


def feedback_fixture(worklist,monkeypatch):
    import quantlang.feedback_repairs as repairs
    from quantlang.io import atomic_json
    root,rows,document=worklist
    document['judgments'][0].update(decision='uncertain',reason='부분군 관계 확인 필요')
    review.apply_judgments(document,root)
    before={f:rows[0][f] for f in review.TEXT_FIELDS}
    after={**before,'original':before['original'].replace('one','first')}
    item={'sample_id':'id1','language':'en','before':before,'after':after,
          'status':'correction_proposed','feedback':'부분군 관계 확인 필요','response':'누락된 관계를 명시하는 수정 제안',
          'previous_text_hash':review.reviewed_hash(before),'proposed_text_hash':review.reviewed_hash(after),
          'reference':{'question':before['original'],'options_json':before['options_json'],
                       'text_hash':review.reviewed_hash(before)}}
    path=root/'manifests/paraphrase-feedback-repairs.json'
    proposals={'format':'quantlang-feedback-repair-proposals-v1','revision':REVISION,'items':[item]}
    atomic_json(path,proposals)
    monkeypatch.setattr(repairs,'tokenizer_for',lambda model:(Tokenizer(),'revision'))
    return root,repairs,proposals,path


def test_feedback_export_shows_actual_correction_without_transfer_of_human_decision(worklist,monkeypatch):
    root,repairs,proposals,path=feedback_fixture(worklist,monkeypatch)
    active=root/'manifests/paraphrase_review.csv';before=active.read_bytes()
    exported=repairs.repair_payload(root)
    assert exported['rows'][0]['original'].startswith('first')
    assert exported['rows'][0]['previous_feedback']=='부분군 관계 확인 필요'
    assert exported['rows'][0]['previous_judgment'] is None
    assert exported['rows'][0]['repair_changes'][0]['before'].startswith('one')
    assert exported['judgment_format']=='quantlang-human-repair-judgments-v1'
    assert active.read_bytes()==before


def test_feedback_export_rejects_stale_human_note(worklist,monkeypatch):
    from quantlang.io import atomic_json
    root,repairs,proposals,path=feedback_fixture(worklist,monkeypatch)
    proposals['items'][0]['feedback']='changed note'
    atomic_json(path,proposals)
    with pytest.raises(ValueError,match='stale'):
        repairs.repair_payload(root)


def test_feedback_source_repair_cannot_change_gold_label(worklist,monkeypatch):
    from quantlang.io import atomic_json
    root,repairs,proposals,path=feedback_fixture(worklist,monkeypatch)
    item=proposals['items'][0];item['after']['gold_answer']='B'
    item['proposed_text_hash']=review.reviewed_hash(item['after'])
    atomic_json(path,proposals)
    with pytest.raises(ValueError,match='gold label'):
        repairs.repair_payload(root)


def test_feedback_repair_must_meet_bounds_of_corrected_baseline(worklist,monkeypatch):
    from quantlang.io import atomic_json
    root,repairs,proposals,path=feedback_fixture(worklist,monkeypatch)
    item=proposals['items'][0];item['after']['short_variant']=item['after']['original']
    item['proposed_text_hash']=review.reviewed_hash(item['after'])
    atomic_json(path,proposals)
    with pytest.raises(ValueError,match='mechanical eligibility'):
        repairs.repair_payload(root)


def test_feedback_judgment_records_only_explicit_proposals_without_promoting_active_data(worklist,monkeypatch):
    root,repairs,proposals,path=feedback_fixture(worklist,monkeypatch)
    active=root/'manifests/paraphrase_review.csv';before=active.read_bytes()
    payload=repairs.repair_payload(root);row=payload['rows'][0]
    judgment={f:row[f] for f in ['sample_id','language','text_hash','proposal_item_hash']}
    judgment.update(decision='pass',reason='')
    document={'format':payload['judgment_format'],'revision':REVISION,'reviewer':'Test person',
              'personally_reviewed':True,'review_scope':'source_correction_and_variant_equivalence',
              'proposal_set_hash':payload['proposal_set_hash'],'judgments':[judgment]}
    result=repairs.apply_repair_judgments(document,root)
    assert result['approved_proposal_rows']==1 and not result['active_data_promoted']
    assert not result['inference_permitted'] and active.read_bytes()==before
    assert repairs.repair_payload(root)['rows'][0]['previous_judgment']['decision']=='pass'
    assert not (root/'manifests/paraphrase-approved.json').exists()


def test_stale_proposal_set_does_not_record_repair_approval(worklist,monkeypatch):
    root,repairs,proposals,path=feedback_fixture(worklist,monkeypatch)
    document={'format':'quantlang-human-repair-judgments-v1','revision':REVISION,'reviewer':'Test person',
              'personally_reviewed':True,'review_scope':'source_correction_and_variant_equivalence',
              'proposal_set_hash':'old proposal hash','judgments':[{}]}
    with pytest.raises(ValueError,match='proposal set has changed'):
        repairs.apply_repair_judgments(document,root)
    assert not (root/'manifests/paraphrase-feedback-review.json').exists()


def source_overlay_fixture(worklist):
    from quantlang.io import atomic_json
    root,rows,_=worklist
    source_path=root/'data/aligned.parquet'
    frame=pd.read_parquet(source_path);frame['dataset_revision']='pinned-source'
    frame.to_parquet(source_path,index=False)
    original=frame.iloc[0].to_dict()
    from quantlang.paraphrase_sources import FIELDS
    before={f:original[f] for f in FIELDS}
    correction={'sample_id':'id1','language':'en','before':before,
                'after':{**before,'question':before['question'].replace('one','first')},
                'gold_answer':'A','reviewer':'Test person','human_approved':True}
    value={'format':'quantlang-paraphrase-source-corrections-v1','human_validated':True,
           'review_type':'human','base_dataset_revision':'pinned-source','corrections':[correction]}
    path=root/'manifests/paraphrase-source-corrections.json';atomic_json(path,value)
    return root,path,value


def test_paraphrase_source_overlay_preserves_canonical_file_and_other_language(worklist):
    from quantlang.paraphrase_sources import effective_sources
    root,path,value=source_overlay_fixture(worklist)
    canonical=root/'data/aligned.parquet';before=canonical.read_bytes()
    corrected=effective_sources(root).set_index('language')
    assert corrected.loc['en','question'].startswith('first')
    assert corrected.loc['ko','question'].startswith('one')
    assert corrected.loc['en','source_correction_hash'] and not corrected.loc['ko','source_correction_hash']
    assert canonical.read_bytes()==before


def test_source_overlay_rejects_unapproved_correction(worklist):
    from quantlang.io import atomic_json
    from quantlang.paraphrase_sources import effective_sources
    root,path,value=source_overlay_fixture(worklist)
    value['corrections'][0]['human_approved']=False;atomic_json(path,value)
    with pytest.raises(ValueError,match='approval required'):
        effective_sources(root)


def test_source_overlay_rejects_canonical_source_mismatch(worklist):
    from quantlang.io import atomic_json
    from quantlang.paraphrase_sources import effective_sources
    root,path,value=source_overlay_fixture(worklist)
    value['corrections'][0]['before']['question']='a different source';atomic_json(path,value)
    with pytest.raises(ValueError,match='pinned canonical source'):
        effective_sources(root)


def test_frozen_approval_blocks_later_judgment_overwrite(worklist):
    root,rows,document=worklist
    (root/'manifests/paraphrase-approved.json').write_text('{}')
    with pytest.raises(ValueError,match='already frozen'):
        review.apply_judgments(document,root)


def revision_script(monkeypatch,root):
    import importlib.util
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'scripts/revise_paraphrases.py'
    spec=importlib.util.spec_from_file_location('revision_promotion_test',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    monkeypatch.setattr(module,'ROOT',root)
    monkeypatch.setattr(module,'WORKLIST',root/'manifests/paraphrase_review.next.csv')
    return module


def test_invalid_replacement_keeps_previous_active_worklist(worklist,monkeypatch):
    root,rows,document=worklist;module=revision_script(monkeypatch,root)
    active=root/'manifests/paraphrase_review.csv';before=active.read_bytes()
    rows[0]['short_variant']=rows[0]['original']
    for row in rows:row.update(ai_precheck_status='prechecked',ai_peer_reviewed=True)
    pd.DataFrame(rows).to_csv(module.WORKLIST,index=False)
    sources=pd.read_parquet(root/'data/aligned.parquet').to_dict('records')
    with pytest.raises(ValueError,match='mechanical eligibility'):
        module.promote(Tokenizer(),sources)
    assert active.read_bytes()==before and module.WORKLIST.exists()


def test_complete_replacement_is_promoted_without_automatic_human_approval(worklist,monkeypatch):
    root,rows,document=worklist;module=revision_script(monkeypatch,root)
    for row in rows:row.update(ai_precheck_status='prechecked',ai_peer_reviewed=True)
    pd.DataFrame(rows).to_csv(module.WORKLIST,index=False)
    sources=pd.read_parquet(root/'data/aligned.parquet').to_dict('records')
    module.promote(Tokenizer(),sources)
    assert not module.WORKLIST.exists()
    ready=json.loads((root/'manifests/paraphrase-revision-ready.json').read_text())
    assert ready['mechanically_ready_rows']==2 and not ready['human_validated']
    active=pd.read_csv(root/'manifests/paraphrase_review.csv',keep_default_na=False)
    assert active.approved.eq('').all()


def editor_fixture(worklist,monkeypatch):
    from quantlang.io import atomic_json,digest
    root,rows,_=worklist
    module=revision_script(monkeypatch,root)
    state=root/'candidate-state'
    monkeypatch.setattr(module,'STATE',state)
    directory=state/'editor-review';directory.mkdir(parents=True)
    sources=pd.read_parquet(root/'data/aligned.parquet').to_dict('records')
    for part in range(3):
        inputs=[];outputs=[];peers=[]
        if part<len(sources):
            source=sources[part];row=rows[part]
            inputs=[{'source':source,'text_hash':digest(row)}]
            outputs=[{'sample_id':source['sample_id'],'language':source['language'],
                      'source_text_hash':digest(row),'short':row['short_variant'],'long':row['long_variant'],
                      'semantic_status':'prechecked','reason':'','editorial_attempts':{'short':1,'long':1}}]
            peer={'source':source,'short':row['short_variant'],'long':row['long_variant']}
            peer['candidate_hash']=digest(peer);peers=[peer]
            atomic_json(state/(module.row_key(source)+'.json'),{
                'variants':{v:{'attempts':0} for v in ['short','long']}})
        for prefix,values in [('input',inputs),('output',outputs),('peer-input',peers)]:
            (directory/f'{prefix}-{part}.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in values))
        atomic_json(directory/f'peer-review-{part}.json',{'reviewed_rows':len(peers),'issues':[]})
    return module,sources,directory


def test_valid_peer_repair_does_not_clear_source_uncertainty(worklist,monkeypatch):
    module,sources,directory=editor_fixture(worklist,monkeypatch)
    peer=json.loads((directory/'peer-input-0.jsonl').read_text())
    issue={'sample_id':'id1','language':'en','candidate_hash':peer['candidate_hash'],
           'severity':'uncertain','variant':'long','reason':'Source interval remains ambiguous',
           'suggested_text':peer['long'].replace('thirteen?','fourteen?')}
    (directory/'peer-review-0.json').write_text(json.dumps({'reviewed_rows':1,'issues':[issue]}))
    module.collect_editor(Tokenizer(),sources)
    staged=pd.read_csv(module.WORKLIST,keep_default_na=False)
    assert staged.iloc[0].ai_precheck_status=='uncertain'
    assert staged.iloc[0].long_variant==issue['suggested_text']
    assert staged.approved.eq('').all()


def test_peer_source_substitution_is_rejected_before_writing_candidates(worklist,monkeypatch):
    from quantlang.io import digest
    module,sources,directory=editor_fixture(worklist,monkeypatch)
    state_path=module.STATE/(module.row_key(sources[0])+'.json')
    before=state_path.read_bytes()
    peer=json.loads((directory/'peer-input-0.jsonl').read_text())
    peer['source']['answer']='B'
    peer['candidate_hash']=digest({k:peer[k] for k in ['source','short','long']})
    (directory/'peer-input-0.jsonl').write_text(json.dumps(peer)+'\n')
    with pytest.raises(ValueError,match='identity changed'):
        module.collect_editor(Tokenizer(),sources)
    assert state_path.read_bytes()==before and not module.WORKLIST.exists()
