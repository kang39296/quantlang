"""Prepare source-correction proposals from human feedback; never approve them.

The benchmark data and active human judgments remain unchanged. Corrections to
the baseline itself are explicit proposals for the paraphrase substudy only.
"""
import copy
import hashlib
from datetime import datetime, timezone

import pandas as pd

from quantlang import ROOT
from quantlang.human_review import TEXT_FIELDS, reviewed_hash
from quantlang.io import atomic_json, digest, load_json
from quantlang.paraphrase_constraints import REVISION, assess_variant
from quantlang.prompts import tokenizer_for

OUTPUT=ROOT/'manifests/paraphrase-feedback-repairs.json'
SOURCE_URL='https://huggingface.co/datasets/CohereLabs/Global-MMLU/tree/0e619dbeb34206cd48705a1a0ea7fb21cae09993'


def proposals(rows):
    patches={}

    def replace(sid,lang,pairs,reason):
        before=rows[(sid,lang)]
        fields={k:before[k] for k in TEXT_FIELDS}
        for field in ['original','short_variant','long_variant']:
            for old,new in pairs:
                fields[field]=fields[field].replace(old,new)
        patches[(sid,lang)]=(fields,reason)
        return fields

    sid='abstract_algebra/test/53'
    reason='부분군을 포함하는 군이 Z_m + Z_n임을 명시했습니다. 영어의 누락된 of를 보완하는 문법적 해석 제안이며 원저자 확인에 따른 정정은 아닙니다. 이 해석 자체와 두 명제의 의미가 유지되는지 재검토가 필요합니다.'
    replace(sid,'en',[('a subgroup Z_m + Z_n','a subgroup of Z_m + Z_n'),
                      ('to subgroup Z_m + Z_n','to a subgroup of Z_m + Z_n')],reason)
    replace(sid,'ko',[('Z_r + Z_s가 부분군 Z_m + Z_n에 대해 동형이면','Z_r + Z_s가 Z_m + Z_n의 어떤 부분군과 동형이면'),
                      ('Z_r + Z_s가 부분군 Z_m + Z_n과 동형이면','Z_r + Z_s가 Z_m + Z_n의 부분군과 동형이면'),
                      ('Z_r + Z_s가 부분군 Z_m + Z_n에 대해 동형이라는','Z_r + Z_s가 Z_m + Z_n의 어떤 부분군과 동형이라는')],reason)
    fields=replace('college_mathematics/test/93','ko',[],
        '동일 ID의 고정된 영어 선택지 B에 있는 1/4를 근거로 한국어의 날짜형 변환 4-Jan을 복원했습니다. 정답 라벨은 변경하지 않았습니다.')
    fields['options_json']=fields['options_json'].replace('4-Jan','1/4')
    replace('college_physics/test/1','ko',[('일반적으로','수직으로')],
        '동일 ID 영어의 normally incident에 맞춰 일반적으로 입사를 수직 입사로 고쳤습니다. 기준문·축약문·확장문에 같은 조건을 적용했습니다.')
    replace('college_physics/test/24','ko',[('표시','부호')],
        '영어의 sign of the charge carriers에 맞춰 전하 캐리어의 표시를 부호로 고쳤습니다.')
    replace('college_physics/test/49','ko',[('나머지 질량','정지 질량')],
        '영어의 rest mass에 맞춰 나머지 질량을 정지 질량으로 고쳤습니다.')
    replace('econometrics/test/107','ko',[
        ('대립 변량','대조 변량'),
        ('각 무작위 추첨에 대해 하나씩 적용하고','각 무작위 추첨값의 역수를 구하고'),
        ('각 무작위 추첨에 하나씩 적용하고','각 무작위 추첨값의 역수를 구하고'),
        ('각 무작위 추첨에 대하여 하나씩 적용한 뒤','각 무작위 추첨값의 역수를 구한 뒤')],
        '고정된 영어의 taking one over each of the random draws에 맞춰 iv의 빠진 역수 연산을 복원하고 용어를 대조 변량으로 통일했습니다. 각 진술의 참·거짓은 고치지 않았습니다.')
    fields=replace('high_school_biology/test/186','ko',[('감수 분열','트립신')],
        '영어의 trypsin에 맞춰 잘못 번역된 주제를 트립신으로 복원하고 선택지 D의 substrate를 기질로 고쳤습니다.')
    fields['options_json']=fields['options_json'].replace('물질의 농도','기질의 농도')
    fields=replace('high_school_biology/test/302','ko',[],
        '고정된 영어에 명시된 ATP 생성 과정과 ATPase를 복원하고 plasma membrane을 세포막으로 번역했습니다. 해당 정보는 세 길이 조건에 공통으로 포함됩니다.')
    fields.update(
        original='ATP를 생성하는 과정에서 수소 이온(H+ 또는 양성자)은 양성자 펌프(ATPase)에 의해 미토콘드리아 내막과 틸라코이드 막을 가로질러 수송됩니다. 다음 중 세포막에서 유사한 양성자 펌프를 볼 수 있는 것은 무엇입니까?',
        short_variant='ATP 생성 시 수소 이온(H+·양성자)은 양성자 펌프(ATPase)로 미토콘드리아 내막·틸라코이드 막을 건넙니다. 유사 펌프가 세포막에 있는 것은?',
        long_variant='ATP를 생성하는 과정에서는 수소 이온, 즉 H+ 또는 양성자가 수송됩니다. 이 수송은 양성자 펌프(ATPase)에 의하여 이루어지며, 이온은 미토콘드리아 내막과 틸라코이드 막을 가로질러 이동합니다. 이와 같은 양성자 펌프와 유사한 펌프를 다음에 제시된 대상들의 세포막에서도 볼 수 있을 것으로 예상합니다. 다음 선택지 가운데 그러한 대상에 해당하는 것은 무엇입니까?')
    replace('high_school_computer_science/test/41','en',[('print list[1:3]','print(list[1:3])')],
        '문항이 지정한 Python 3의 함수 호출 문법으로 print 괄호를 보완했습니다. 이는 코드 수정 제안입니다. 원문 실행의 문법 오류와 수정 후 실행 결과를 별도로 확인합니다.')
    fields=replace('high_school_computer_science/test/41','ko',[],
        '파이썬 코드로 번역된 출력 표현을 print 함수 호출로 복원하고 목록을 실제 변수명으로 일관되게 사용했습니다. 정답을 문장에 추가하지 않았습니다.')
    fields.update(
        original="파이썬 3에서 목록 = ['abcd', 786, 2.23, 'john', 70.2]일 때 print(목록[1:3])의 출력은 무엇입니까?",
        short_variant="파이썬 3: 목록=['abcd',786, 2.23,'john',70.2]; print(목록[1:3])의 출력은?",
        long_variant="파이썬 3에서 변수 목록에 ['abcd', 786, 2.23, 'john', 70.2]라는 리스트가 지정되어 있다고 가정합니다. 이렇게 변수의 값이 주어졌을 때 코드 print(목록[1:3])을 실행하면 화면에 어떤 결과가 출력됩니까?")
    replace('high_school_mathematics/test/104','ko',[
        ('20에서 69 사이에서','20 이상 69 이하에서'),
        ('20과 69 사이의','20 이상 69 이하의')],
        '고정된 영어의 inclusive를 근거로 한국어 기준문과 확장문에 양 끝값 포함을 명시했습니다. 축약문의 20부터 69까지와 같은 구간입니다.')
    replace('machine_learning/test/43','ko',[('최정의','최적의')],
        '영어의 optimal decision tree에 맞춰 최정의라는 오자를 최적의로 고쳤습니다. 명제의 진릿값을 바꾸는 수정은 하지 않았습니다.')
    replace('marketing/test/218','ko',[('개인적이고 중개적인 자유로운','개인적이며 중개자가 없는')],
        '고정된 영어의 intermediary free를 중개자가 없는으로 복원했습니다. 고객·잠재 고객·기타 이해관계자와 비개인적 매체 조건은 유지했습니다.')
    replace('miscellaneous/test/217','ko',[
        ('교사가 학생들에게 내리는 결정에 맞춰 가장 밀접한','교사가 학생들에게 알아보도록 한 사항과 가장 밀접한'),
        ('교사의 이런 결정과','교사가 학생들에게 알아보도록 한 사항과')],
        '영어의 determinations the teacher is having the students make에 따라 질문 대상을 교사의 결정에서 교사가 학생들에게 알아보게 한 사항으로 바로잡았습니다.')
    fields=replace('miscellaneous/test/7','ko',[],
        '고정된 영어에 있는 resistance를 전기 저항으로 복원하고 온도 변화가 그 저항에 미치는 영향을 묻도록 고쳤습니다.')
    fields.update(
        original='다음 중 전기 저항이 온도 변화의 영향을 가장 적게 받는 물질은 무엇입니까?',
        short_variant='온도 변화가 전기 저항에 미치는 영향이 가장 적은 물질은?',
        long_variant='다음 선택지에 제시된 물질 중에서, 온도 변화가 전기 저항에 미치는 영향의 정도가 가장 작은 물질은 어느 것입니까?')
    fields=replace('nutrition/test/131','ko',[],
        '영어의 increase in vitamin D deficiency에 맞춰 결핍을 악화시키는 원인 질문을 결핍 상태에서 증가하는 항목에 관한 질문으로 복원했습니다.')
    fields.update(
        original='다음 중 비타민 D 결핍 시 증가하는 것은 무엇입니까?',
        short_variant='비타민 D 결핍 시 증가할 항목은?',
        long_variant='비타민 D가 결핍된 상태에서 다음 선택지의 항목들 중 증가하는 것은 어느 것입니까?')
    replace('professional_accounting/test/123','ko',[
        ('전환율이 20%','전환 비율이 20'),('전환율 20%','전환 비율 20')],
        '고정된 영어의 conversion ratio is 20에 맞춰 잘못 붙은 백분율 표시를 없앴습니다. 액면가·매도가·질문과 선택지 금액은 유지했습니다.')
    replace('professional_medicine/test/70','ko',[
        ('왼쪽 육각골 중간 선에서 6개 간격의 위치에','왼쪽 쇄골중간선의 제6늑간에'),
        ('왼쪽 육각골 중간 선에서 6개 간격의','왼쪽 쇄골중간선의 제6늑간에 있는'),
        ('왼쪽 육각골 중간 선 6개 간격에','왼쪽 쇄골중간선 제6늑간에'),
        ('정맥 경련','경정맥 팽창')],
        '고정된 영어의 left sixth intercostal space at the midclavicular line 및 jugular venous distention에 따라 손상된 위치·소견 번역을 복원했습니다. 진단명이나 치료 힌트는 덧붙이지 않았습니다.')
    return patches


UNRESOLVED={
    'high_school_chemistry/test/148':'원문의 반지름 값이 어느 원소에 대응하는지 문장 순서가 충돌합니다. 해당 수치의 원출처를 확인하지 못해 임의 재배치하지 않았습니다. 대응 제외를 제안하며 자동 제외하지 않습니다.',
    'high_school_mathematics/test/55':'영어·한국어 선택지 C가 모두 손상되어 괄호의 의도된 범위를 확정할 수 없습니다. 그럴듯한 수식을 만들어 넣지 않고 대응 제외를 제안합니다.',
    'professional_medicine/test/136':'영어 원문에도 복용 중인 약과 약물 미복용 진술이 충돌합니다. 다른 약 또는 정기 복용약이라는 제한을 추정하면 임상 조건이 달라져 임의 수정하지 않았습니다. 대응 제외를 제안합니다.',
    'professional_psychology/test/212':'영어의 숫자 2가 오자인지, 실제 두 반응인지 공식 원문만으로 확정하지 못했습니다. 정답에 맞춰 숫자를 없애지 않고 대응 제외를 제안합니다.',
    'professional_psychology/test/391':'영어 선택지의 손상된 녹음·세션 표현을 정확히 복원할 원출처를 확인하지 못했습니다. 정답 라벨에 맞춘 선택지 재작성 대신 대응 제외를 제안합니다.',
    'public_relations/test/30':'product issue or service가 제품 문제/서비스의 두 항목인지, 구두점이 빠진 제품/이슈/서비스인지 원문만으로 확정하기 어렵습니다. 해석을 임의 확정하는 대신 대응 제외를 제안합니다.',
}


def main():
    if (ROOT/'manifests/paraphrase-approved.json').exists():
        print('Final human review is complete; no feedback drafts regenerated.')
        return
    if OUTPUT.exists():
        raise RuntimeError('Current feedback proposals already exist; do not overwrite review work')
    frame=pd.read_csv(ROOT/'manifests/paraphrase_review.csv',keep_default_na=False)
    rows={(r['sample_id'],r['language']):r for r in frame.to_dict('records')}
    patches=proposals(rows)
    selected=[r for r in rows.values() if r['reviewer'].strip() and r['approved']=='']
    tok,_=tokenizer_for('Qwen/Qwen2.5-3B-Instruct')
    items=[]
    for before in selected:
        key=(before['sample_id'],before['language'])
        corrected=key in patches
        after,reason=patches.get(key,({k:before[k] for k in TEXT_FIELDS},UNRESOLVED.get(key[0],'')))
        if not reason:
            raise ValueError('Every feedback item needs a concrete response')
        source=copy.deepcopy(after)
        source['question']=after['original']
        source.update({'option_'+a:v for a,v in zip('abcd',__import__('json').loads(after['options_json']))})
        source['answer']=after['gold_answer']
        checks={v:assess_variant(tok,source,after[v+'_variant'],v) for v in ['short','long']}
        reference=rows[(key[0],'en')]
        items.append({'sample_id':key[0],'language':key[1],
            'status':'correction_proposed' if corrected else 'unresolved_source_exclusion_proposed',
            'feedback':before['reason'],'response':reason,
            'before':{k:before[k] for k in TEXT_FIELDS},'after':after,
            'previous_text_hash':reviewed_hash(before),'proposed_text_hash':reviewed_hash(after),
            'reference':{'url':SOURCE_URL,'sample_id':key[0],'language':'en','question':reference['original'],
                         'options_json':reference['options_json'],'text_hash':reviewed_hash(reference)},
            'checks':checks,'human_approved':False})
    if any(not check['eligible'] for item in items for check in item['checks'].values()):
        raise ValueError('Feedback repairs must pass every hard constraint before publication')
    atomic_json(OUTPUT,{'format':'quantlang-feedback-repair-proposals-v1','revision':REVISION,
        'created_utc':datetime.now(timezone.utc).isoformat(),
        'scope':'Proposed corrections to the paraphrase substudy only; baseline, short and long share each source correction',
        'active_worklist_sha256':hashlib.sha256((ROOT/'manifests/paraphrase_review.csv').read_bytes()).hexdigest(),
        'human_judgment_file_sha256':hashlib.sha256((ROOT/'results/paraphrase-human-judgments.json').read_bytes()).hexdigest(),
        'automatic_approval':False,'automatic_exclusion':False,'inference_permitted':False,'items':items})
    for item in items:
        for variant,check in item['checks'].items():
            if not check['eligible']:
                print(item['sample_id'],item['language'],variant,check)
    print('Prepared',len(items),'feedback responses;',len(patches),'correction proposals; no active data or human decisions changed.')


if __name__=='__main__':
    main()
