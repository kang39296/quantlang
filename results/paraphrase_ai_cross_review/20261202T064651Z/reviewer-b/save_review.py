import json, pathlib
BASE=pathlib.Path('results/paraphrase_ai_cross_review/20261202T064651Z')
OUT=BASE/'reviewer-b'
ROWS=[json.loads(s) for s in (BASE/'input-b-round0.jsonl').read_text().splitlines()]
RID='/root/paraphrase_cross_reviewer_b'
def P(reason):
 return dict(verdict='pass',semantic_equivalence=True,answer_preserved=True,hint_added=False,source_ambiguity=False,reason_ko=reason,evidence=[],suggested_fix='')
def J(verdict,sem,ans,hint,source,reason,evidence,fix=''):
 return dict(verdict=verdict,semantic_equivalence=sem,answer_preserved=ans,hint_added=hint,source_ambiguity=source,reason_ko=reason,evidence=[dict(field=f,quote=q,explanation_ko=e) for f,q,e in evidence],suggested_fix=fix)
def save(part, entries):
 old=[]
 dest=OUT/'review-round0.jsonl'
 if dest.exists(): old=[json.loads(s) for s in dest.read_text().splitlines()]
 seen={(r['sample_id'],r['language']):r for r in old}
 new=[]
 for num,short,long in entries:
  row=ROWS[num-1]; key=(row['sample_id'],row['language'])
  if key in seen: raise ValueError(('already reviewed',num))
  opts=json.loads(row['options_json']); fields={**row,**{f'option_{c}':o for c,o in zip('abcd',opts)}}
  for val in (short,long):
   assert set(val)=={'verdict','semantic_equivalence','answer_preserved','hint_added','source_ambiguity','reason_ko','evidence','suggested_fix'}
   assert all(val[k] is None or type(val[k]) is bool for k in ['semantic_equivalence','answer_preserved','hint_added','source_ambiguity'])
   if val['verdict']=='pass': assert [val[k] for k in ['semantic_equivalence','answer_preserved','hint_added','source_ambiguity']]==[True,True,False,False]
   else: assert val['evidence']
   for e in val['evidence']: assert e['quote'] and e['quote'] in fields[e['field']],(num,e)
  result=dict(review_id=f'{RID}:round0:{row["sample_id"]}:{row["language"]}',sample_id=row['sample_id'],language=row['language'],text_sha256=row['text_sha256'],reviewer_id=RID,round=0,short=short,long=long)
  new.append(result); seen[key]=result
 raw=OUT/f'raw-round0-part{part:03d}.jsonl'
 assert not raw.exists()
 body=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in new)
 raw.write_text(body)
 with dest.open('a') as f:f.write(body)
 print('saved',len(new),'total',len(old)+len(new))
