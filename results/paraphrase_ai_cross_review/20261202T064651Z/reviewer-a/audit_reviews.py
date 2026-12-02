import hashlib
import json
from collections import Counter
from pathlib import Path

root = Path('/home/cg-tuf/quantlang/results/paraphrase_ai_cross_review/20261202T064651Z')
out = root / 'reviewer-a'
inputs = [json.loads(x) for x in (root / 'input-a-round0.jsonl').read_text().splitlines()]
reviews = [json.loads(x) for x in (out / 'review-round0.jsonl').read_text().splitlines()]
raw_files = sorted(out.glob('raw-round0-part*.jsonl'))
raw = [json.loads(x) for path in raw_files for x in path.read_text().splitlines()]
assert len(inputs) == len(reviews) == len(raw) == 400
assert sorted(x['n'] for x in raw) == list(range(1,401))
assert len({(r['sample_id'],r['language']) for r in reviews}) == 400
assert len({r['review_id'] for r in reviews}) == 400
assert len({r['text_sha256'] for r in reviews}) == 400
fields = ['verdict','semantic_equivalence','answer_preserved','hint_added','source_ambiguity','reason_ko','evidence','suggested_fix']
counts = Counter()
by_variant = {'short': Counter(), 'long': Counter()}
evidence_count = 0
for n, (source, record, authored) in enumerate(zip(inputs,reviews,raw),1):
    assert authored['n'] == n
    assert record.keys() == {'sample_id','language','text_sha256','review_id','reviewer_id','round','short','long'}
    assert record['reviewer_id'] == '/root/paraphrase_cross_reviewer_a'
    assert record['round'] == 0
    for key in ['sample_id','language','text_sha256']:
        assert record[key] == source[key], (n,key)
    assert len(record['text_sha256']) == 64
    int(record['text_sha256'],16)
    options = json.loads(source['options_json'])
    texts = {k:source[k] for k in ['original','short_variant','long_variant','gold_answer']}
    texts.update({f'option_{chr(97+i)}':s for i,s in enumerate(options)})
    for variant in ['short','long']:
        judgment = record[variant]
        assert set(judgment) == set(fields)
        assert judgment == dict(zip(fields,authored.get('both',authored.get(variant))))
        assert judgment['verdict'] in ['pass','revise','reject','uncertain']
        assert all(judgment[k] is None or type(judgment[k]) is bool for k in fields[1:5])
        assert type(judgment['reason_ko']) is str and judgment['reason_ko'].strip()
        assert type(judgment['suggested_fix']) is str
        if judgment['verdict']=='pass':
            assert [judgment[k] for k in fields[1:5]] == [True,True,False,False]
        else:
            assert judgment['evidence']
        for evidence in judgment['evidence']:
            assert set(evidence) == {'field','quote','explanation_ko'}
            assert evidence['field'] in texts
            assert evidence['quote'] and evidence['quote'] in texts[evidence['field']], (n,variant,evidence)
            assert evidence['explanation_ko'].strip()
            evidence_count += 1
        counts[judgment['verdict']] += 1
        by_variant[variant][judgment['verdict']] += 1
summary = {
    'reviewer_id':'/root/paraphrase_cross_reviewer_a',
    'round':0,
    'input_rows':400,
    'reviewed_rows':400,
    'reviewed_variants':800,
    'all_complete':True,
    'raw_parts':len(raw_files),
    'verdict_counts':{k:counts[k] for k in ['pass','revise','reject','uncertain']},
    'counts_by_variant':{v:{k:c[k] for k in ['pass','revise','reject','uncertain']} for v,c in by_variant.items()},
    'evidence_quotes_checked':evidence_count,
    'validation':{'required_fields':True,'boolean_or_null':True,'pass_constraints':True,'input_hashes_preserved':True,'unique_review_ids':True,'unique_sample_language':True,'unique_text_hashes':True,'all_raw_parsed_judgments_equal':True,'exact_quote_substrings':True},
    'accessed_outside_assigned_materials':False,
    'external_fact_checking_used':False,
    'raw_preservation_note_ko':'직접 작성한 명시적 개별 판정 JSON을 파싱 전에 raw-round0-part001~020.jsonl로 보존했다. 서비스 전송 전문이나 숨은 추론을 저장한 것은 아니다.',
    'artifact_sha256':{'review-round0.jsonl':hashlib.sha256((out/'review-round0.jsonl').read_bytes()).hexdigest(), **{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in raw_files}},
}
(out/'audit-round0.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(summary,ensure_ascii=False,indent=2))
