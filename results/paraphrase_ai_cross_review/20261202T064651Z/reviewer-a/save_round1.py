import json
import sys
from pathlib import Path

root = Path('/home/cg-tuf/quantlang/results/paraphrase_ai_cross_review/20261202T064651Z')
out = root / 'reviewer-a'
inputs = {}
for line in (root / 'input-a-round1.jsonl').open():
    item = json.loads(line)
    key = (item['sample_id'],item['language'])
    assert key not in inputs
    inputs[key] = item
target = out / 'review-round1.jsonl'
previous = [json.loads(x) for x in target.read_text().splitlines()] if target.exists() else []
seen = {(x['sample_id'],x['language']):x for x in previous}
fields = {'verdict','semantic_equivalence','answer_preserved','hint_added','source_ambiguity','reason_ko','evidence','suggested_fix'}
rows = [json.loads(x) for x in Path(sys.argv[1]).read_text().splitlines()]
pending = []
for row in rows:
    assert set(row) == {'review_id','sample_id','language','text_sha256','reviewer_id','round','short','long'}
    key = (row['sample_id'],row['language'])
    source = inputs[key]
    assert row['text_sha256'] == source['text_sha256']
    assert row['reviewer_id'] == '/root/paraphrase_cross_reviewer_a'
    assert row['round'] == 1
    assert row['review_id'] == f"/root/paraphrase_cross_reviewer_a:round1:{row['sample_id']}:{row['language']}"
    options = json.loads(source['options_json'])
    texts = {k:source[k] for k in ['original','short_variant','long_variant','gold_answer']}
    texts.update({f'option_{chr(97+i)}':v for i,v in enumerate(options)})
    for variant in ['short','long']:
        j = row[variant]
        assert set(j) == fields
        assert j['verdict'] in ['pass','revise','reject','uncertain']
        flags = [j[k] for k in ['semantic_equivalence','answer_preserved','hint_added','source_ambiguity']]
        assert all(v is None or type(v) is bool for v in flags)
        if j['verdict'] == 'pass':
            assert flags == [True,True,False,False]
        else:
            assert j['evidence']
        assert j['reason_ko'].strip()
        assert type(j['suggested_fix']) is str
        for e in j['evidence']:
            assert set(e) == {'field','quote','explanation_ko'}
            assert e['quote'] and e['quote'] in texts[e['field']], (key,variant,e)
            assert e['explanation_ko'].strip()
    if key in seen:
        assert seen[key] == row, 'Completed judgment must not be overwritten'
    else:
        assert row['review_id'] not in {x['review_id'] for x in seen.values()}
        pending.append(row)
        seen[key] = row
with target.open('a') as file:
    for row in pending:
        file.write(json.dumps(row,ensure_ascii=False)+'\n')
print(json.dumps({'added':len(pending),'total':len(seen)},ensure_ascii=False))
