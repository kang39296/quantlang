import hashlib
import json
from collections import Counter
from pathlib import Path

root=Path('/home/cg-tuf/quantlang/results/paraphrase_ai_cross_review/20261202T064651Z')
out=root/'reviewer-a'
inputs=[json.loads(s) for s in (root/'input-a-round1.jsonl').read_text().splitlines()]
reviews=[json.loads(s) for s in (out/'review-round1.jsonl').read_text().splitlines()]
parts=sorted(out.glob('raw-round1-part*.jsonl'))
raw=[json.loads(s) for p in parts for s in p.read_text().splitlines()]
assert len(inputs)==len(reviews)==len(raw)==56
assert reviews==raw
assert len({r['review_id'] for r in reviews})==56
assert len({(r['sample_id'],r['language']) for r in reviews})==56
assert len({r['text_sha256'] for r in reviews})==56
common={'review_id','sample_id','language','text_sha256','reviewer_id','round','short','long'}
fields={'verdict','semantic_equivalence','answer_preserved','hint_added','source_ambiguity','reason_ko','evidence','suggested_fix'}
counts=Counter()
by_variant={'short':Counter(),'long':Counter()}
quotes=0
for source,row in zip(inputs,reviews):
    assert set(row)==common
    assert row['reviewer_id']=='/root/paraphrase_cross_reviewer_a' and row['round']==1
    assert row['review_id']==f"/root/paraphrase_cross_reviewer_a:round1:{source['sample_id']}:{source['language']}"
    for key in ['sample_id','language','text_sha256']:
        assert row[key]==source[key]
    assert len(row['text_sha256'])==64
    int(row['text_sha256'],16)
    texts={k:source[k] for k in ['original','short_variant','long_variant','gold_answer']}
    texts.update({f'option_{chr(97+i)}':v for i,v in enumerate(json.loads(source['options_json']))})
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
        assert j['reason_ko'].strip()
        assert type(j['suggested_fix'])is str
        for e in j['evidence']:
            assert set(e)=={'field','quote','explanation_ko'}
            assert e['quote'] and e['quote'] in texts[e['field']]
            assert e['explanation_ko'].strip()
            quotes+=1
        counts[j['verdict']]+=1
        by_variant[variant][j['verdict']]+=1
summary={
    'reviewer_id':'/root/paraphrase_cross_reviewer_a','round':1,
    'input_rows':56,'reviewed_rows':56,'reviewed_variants':112,'all_complete':True,
    'raw_parts':len(parts),
    'verdict_counts':{k:counts[k] for k in ['pass','revise','reject','uncertain']},
    'counts_by_variant':{v:{k:c[k] for k in ['pass','revise','reject','uncertain']} for v,c in by_variant.items()},
    'exact_evidence_quotes_checked':quotes,
    'validation':{'complete_raw_objects':True,'raw_cumulative_equal':True,'input_hashes_preserved':True,'all_items_present':True,'no_duplicates':True,'required_fields':True,'boolean_or_null':True,'pass_constraints':True,'exact_quote_substrings':True,'issue_original_variant_quotes':True},
    'format_repair_ko':'part003의 수정 범위 문자열 앞 suggested_fix 키 두 개가 빠진 최초 파일을 raw-round1-part003-original-invalid.txt에 보존하고 해당 키만 추가했다. 판정·사유·인용·수정 범위 문자열 내용은 변경하지 않았다.',
    'accessed_outside_assigned_materials':False,'external_fact_checking_used':False,
    'preservation_note_ko':'공통 필드와 short/long 판단 전체를 포함한 원본 JSON 객체를 먼저 raw 파일에 작성한 뒤 동일 객체를 누적 저장했다. 서비스 전송 전문이나 숨은 추론은 저장한 것이 아니다.',
    'artifact_sha256':{'review-round1.jsonl':hashlib.sha256((out/'review-round1.jsonl').read_bytes()).hexdigest(), **{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in parts},'raw-round1-part003-original-invalid.txt':hashlib.sha256((out/'raw-round1-part003-original-invalid.txt').read_bytes()).hexdigest()}
}
(out/'audit-round1.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(summary,ensure_ascii=False,indent=2))
