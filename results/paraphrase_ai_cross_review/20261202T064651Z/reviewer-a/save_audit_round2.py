import hashlib
import json
from collections import Counter
from pathlib import Path

root=Path('/home/cg-tuf/quantlang/results/paraphrase_ai_cross_review/20261202T064651Z')
out=root/'reviewer-a'
source=[json.loads(s) for s in (root/'input-a-round2.jsonl').read_text().splitlines()]
parts=sorted(out.glob('raw-round2-part*.jsonl'))
raw=[json.loads(s) for p in parts for s in p.read_text().splitlines()]
assert len(raw)==len(source)==2
assert len({r['review_id'] for r in raw})==2
assert len({(r['sample_id'],r['language']) for r in raw})==2
assert len({r['text_sha256'] for r in raw})==2
common={'review_id','sample_id','language','text_sha256','reviewer_id','round','short','long'}
fields={'verdict','semantic_equivalence','answer_preserved','hint_added','source_ambiguity','reason_ko','evidence','suggested_fix'}
counts=Counter()
by_variant={'short':Counter(),'long':Counter()}
quotes=0
for item,row in zip(source,raw):
    assert set(row)==common
    assert row['reviewer_id']=='/root/paraphrase_cross_reviewer_a' and row['round']==2
    assert row['review_id']==f"/root/paraphrase_cross_reviewer_a:round2:{item['sample_id']}:{item['language']}"
    for key in ['sample_id','language','text_sha256']:
        assert row[key]==item[key]
    assert len(row['text_sha256'])==64
    int(row['text_sha256'],16)
    texts={k:item[k] for k in ['original','short_variant','long_variant','gold_answer']}
    texts.update({f'option_{chr(97+i)}':v for i,v in enumerate(json.loads(item['options_json']))})
    for variant in ['short','long']:
        j=row[variant]
        assert set(j)==fields
        assert j['verdict'] in ['pass','revise','reject','uncertain']
        flags=[j[k] for k in ['semantic_equivalence','answer_preserved','hint_added','source_ambiguity']]
        assert all(v is None or type(v)is bool for v in flags)
        if j['verdict']=='pass':
            assert flags==[True,True,False,False]
        else:
            assert j['evidence']
            assert any(e['field']=='original' for e in j['evidence'])
            assert any(e['field']==variant+'_variant' for e in j['evidence'])
        assert type(j['reason_ko'])is str and j['reason_ko'].strip()
        assert type(j['suggested_fix'])is str
        for e in j['evidence']:
            assert set(e)=={'field','quote','explanation_ko'}
            assert e['quote'] and e['quote'] in texts[e['field']]
            assert e['explanation_ko'].strip()
            quotes+=1
        counts[j['verdict']]+=1
        by_variant[variant][j['verdict']]+=1
target=out/'review-round2.jsonl'
if target.exists():
    previous=[json.loads(s) for s in target.read_text().splitlines()]
    assert previous==raw, 'Completed round2 judgments must not be overwritten'
else:
    with target.open('x') as file:
        for row in raw:
            file.write(json.dumps(row,ensure_ascii=False)+'\n')
saved=[json.loads(s) for s in target.read_text().splitlines()]
assert saved==raw
summary={
    'reviewer_id':'/root/paraphrase_cross_reviewer_a','round':2,
    'input_rows':2,'reviewed_rows':2,'reviewed_variants':4,'all_complete':True,
    'raw_parts':len(parts),
    'verdict_counts':{k:counts[k] for k in ['pass','revise','reject','uncertain']},
    'counts_by_variant':{v:{k:c[k] for k in ['pass','revise','reject','uncertain']} for v,c in by_variant.items()},
    'exact_evidence_quotes_checked':quotes,
    'validation':{'complete_raw_objects':True,'raw_cumulative_equal':True,'input_hashes_preserved':True,'all_items_present':True,'no_duplicates':True,'required_fields':True,'boolean_or_null':True,'pass_constraints':True,'exact_quote_substrings':True},
    'accessed_outside_assigned_materials':False,'external_fact_checking_used':False,
    'preservation_note_ko':'공통 필드와 short/long 판단 전체를 포함한 원본 JSON 객체를 먼저 raw 파일에 작성한 뒤 동일 객체를 누적 저장했다. 서비스 전송 전문이나 숨은 추론을 저장한 것은 아니다.',
    'artifact_sha256':{'review-round2.jsonl':hashlib.sha256(target.read_bytes()).hexdigest(), **{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in parts}}
}
(out/'audit-round2.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(summary,ensure_ascii=False,indent=2))
