import json,pathlib
BASE=pathlib.Path('results/paraphrase_ai_cross_review/20261202T064651Z'); OUT=BASE/'reviewer-b'
ROWS=[json.loads(s) for s in (BASE/'input-b-round1.jsonl').read_text().splitlines()]
RID='/root/paraphrase_cross_reviewer_b'
def P(reason,original_quote,side,variant_quote):
 return dict(verdict='pass',semantic_equivalence=True,answer_preserved=True,hint_added=False,source_ambiguity=False,reason_ko=reason,evidence=[dict(field='original',quote=original_quote,explanation_ko='비교 대상인 원문의 조건이다.'),dict(field=side+'_variant',quote=variant_quote,explanation_ko='해당 조건이 현재 변형에도 유지된다.')],suggested_fix='')
def J(verdict,sem,ans,hint,source,reason,evidence,fix=''):
 return dict(verdict=verdict,semantic_equivalence=sem,answer_preserved=ans,hint_added=hint,source_ambiguity=source,reason_ko=reason,evidence=[dict(field=f,quote=q,explanation_ko=e) for f,q,e in evidence],suggested_fix=fix)
def save(part,entries):
 dest=OUT/'review-round1.jsonl';old=[json.loads(s) for s in dest.read_text().splitlines()] if dest.exists() else []
 seen={(r['sample_id'],r['language']):r for r in old};new=[]
 for num,short,long in entries:
  src=ROWS[num-1];key=(src['sample_id'],src['language']);assert key not in seen,('already complete',key)
  fields={**src,**{f'option_{c}':o for c,o in zip('abcd',json.loads(src['options_json']))}}
  for v in (short,long):
   assert set(v)=={'verdict','semantic_equivalence','answer_preserved','hint_added','source_ambiguity','reason_ko','evidence','suggested_fix'}
   assert v['verdict'] in ('pass','revise','reject','uncertain')
   flags=[v[k] for k in ('semantic_equivalence','answer_preserved','hint_added','source_ambiguity')];assert all(x is None or type(x) is bool for x in flags)
   if v['verdict']=='pass':assert flags==[True,True,False,False]
   assert v['reason_ko'] and v['evidence']
   for e in v['evidence']:assert e['quote'] and e['quote'] in fields[e['field']],(num,e)
  row=dict(review_id=f'{RID}:round1:{src["sample_id"]}:{src["language"]}',sample_id=src['sample_id'],language=src['language'],text_sha256=src['text_sha256'],reviewer_id=RID,round=1,short=short,long=long)
  new.append(row);seen[key]=row
 raw=OUT/f'raw-round1-part{part:03d}.jsonl';assert not raw.exists()
 body=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in new)
 raw.write_text(body)
 with dest.open('a') as f:f.write(body)
 print('saved_round1',len(new),'total',len(old)+len(new))
