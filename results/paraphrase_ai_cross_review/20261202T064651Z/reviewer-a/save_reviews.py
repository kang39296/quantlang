import json
import sys
from pathlib import Path

ROOT = Path('/home/cg-tuf/quantlang/results/paraphrase_ai_cross_review/20261202T064651Z')
OUT = ROOT / 'reviewer-a'
REVIEWER = '/root/paraphrase_cross_reviewer_a'
FIELDS = ['verdict', 'semantic_equivalence', 'answer_preserved', 'hint_added', 'source_ambiguity', 'reason_ko', 'evidence', 'suggested_fix']
source = [json.loads(s) for s in (ROOT / 'input-a-round0.jsonl').read_text().splitlines()]
destination = OUT / 'review-round0.jsonl'
old = [json.loads(s) for s in destination.read_text().splitlines()] if destination.exists() else []
seen = {(x['sample_id'], x['language']): x['text_sha256'] for x in old}
pending = []
for line in Path(sys.argv[1]).read_text().splitlines():
    raw = json.loads(line)
    item = source[raw['n'] - 1]
    key = (item['sample_id'], item['language'])
    if key in seen:
        assert seen[key] == item['text_sha256'], 'Existing hash differs'
        continue
    row = {k: item[k] for k in ['sample_id', 'language', 'text_sha256']}
    row.update(review_id=f"{REVIEWER}:round0:{item['sample_id']}:{item['language']}", reviewer_id=REVIEWER, round=0)
    options = json.loads(item['options_json'])
    texts = {k: item[k] for k in ['original', 'short_variant', 'long_variant', 'gold_answer']}
    texts.update({f'option_{chr(97+i)}': v for i, v in enumerate(options)})
    for variant in ['short', 'long']:
        values = raw.get('both', raw.get(variant))
        assert isinstance(values, list) and len(values) == len(FIELDS), (raw['n'], variant)
        judgment = dict(zip(FIELDS, values))
        assert judgment['verdict'] in ['pass', 'revise', 'reject', 'uncertain']
        assert all(v is None or type(v) is bool for v in values[1:5])
        if judgment['verdict'] == 'pass':
            assert values[1:5] == [True, True, False, False]
        assert judgment['reason_ko'].strip()
        if judgment['verdict'] != 'pass':
            assert judgment['evidence']
        for evidence in judgment['evidence']:
            assert set(evidence) == {'field', 'quote', 'explanation_ko'}
            assert evidence['quote'] and evidence['quote'] in texts[evidence['field']], (raw['n'], evidence)
        row[variant] = judgment
    pending.append(row)
    seen[key] = item['text_sha256']
with destination.open('a') as target:
    for row in pending:
        target.write(json.dumps(row, ensure_ascii=False) + '\n')
print(json.dumps({'added': len(pending), 'total': len(old)+len(pending)}, ensure_ascii=False))
