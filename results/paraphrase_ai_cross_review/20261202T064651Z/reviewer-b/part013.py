import runpy,json,pathlib
h=runpy.run_path('results/paraphrase_ai_cross_review/20261202T064651Z/reviewer-b/save_review.py');P=h['P'];J=h['J'];save=h['save']
r251=J('uncertain',True,None,False,True,'논문명과 거짓 진술 선택은 그대로 유지한다. 원 논문은 DANE의 DNS 키 고정과 TLS stripping 방지용 HTTPS-only 고정을 구분하여 C의 타당성이 불분명하므로 A만 정답인지 유보한다. 확인 URL: https://css.csail.mit.edu/6.5660/2024/readings/sok-ssl-https.pdf', [('original','which of the following statements are false','논문에 근거한 거짓 판정이다.'),('option_c','DANE makes it difficult for an adversary to launch a SSL stripping attack.','논문은 DANE 키 고정과 HTTPS-only 고정을 별도로 설명하여 이 주장에 추가 전제가 필요한지 확인해야 한다.')],'논문에서 DANE의 TLS stripping 방어 범위와 단일 정답 구성을 확인할 범위이다.')
r253=J('uncertain',True,None,False,True,'지정 논문과 거짓 진술 선택을 유지한다. 1차 논문에서 DANE DNS 키 고정과 HTTPS-only 고정의 기능을 구분하므로 C의 SSL 스트리핑 방어 주장을 포함해 정답의 단일성을 확신하기 어렵다. 확인 URL: https://css.csail.mit.edu/6.5660/2024/readings/sok-ssl-https.pdf', [('original','어느 서술이 거짓입니까?','단일 거짓 진술을 고른다.'),('option_c','DANE은 공격자가 SSL 스트리핑 공격을 실행하기 어렵게 합니다.','논문의 별도 키 고정·HTTPS-only 기능 구분과의 대응을 확인해야 한다.')],'DANE의 방어 기능과 지정 정답을 원 논문 기준으로 확인할 범위이다.')
notes={'sample_ids':['computer_security/test/29:en','computer_security/test/29:ko'],'url':'https://css.csail.mit.edu/6.5660/2024/readings/sok-ssl-https.pdf','source':'Jeremy Clark and Paul C. van Oorschot, IEEE S&P 2013 원 논문, MIT 강의 저장 사본','findings_ko':'IV.A의 DV/EV 구분, V.A의 TLS stripping 설명, V.C의 DANE DNS 키 고정과 HTTPS-only 고정 구분을 읽었다. DANE 키 고정만으로 C의 stripping 방어를 단정할지 불명확하여 원문 정답을 유보했다.','access_note':'외부 1차 논문만 열었으며 다른 프로젝트 파일은 열지 않았다.'}
pathlib.Path('results/paraphrase_ai_cross_review/20261202T064651Z/reviewer-b/external-evidence-round0.json').write_text(json.dumps(notes,ensure_ascii=False,indent=2)+'\n')
save(13,[
(241,P('비공집합 K⊂R^n,n>1과 I컴팩트→모든연속실함수유계·II역·III연결성의 번호·조건을 유지한다.'),P('세 명제와 전칭의 범위, 차원·비공집합 조건 및 반드시 참인 조합 선택을 보존한다.')),
(242,P('멸종 코끼리 관련·양면의 세로 홈·뾰족한 돌칼이라는 식별 조건을 유지한다.'),P('양면·홈 방향·뾰족한 형태·멸종 코끼리 연관을 모두 보존한다.')),
(243,P('전환사채 액면500·판매520·전환비율20과 전환가격 질문을 모두 유지한다.'),J('revise',False,True,False,False,'액면500·시가520·비율20과 전환가25는 유지하지만 debenture를 일반 convertible bond로 바꾸어 무담보 사채라는 종류 한정을 없앤다.', [('original','convertible debenture','무담보 사채의 종류를 특정한다.'),('long_variant','convertible bond','전환채권 일반으로 표현하여 무담보 속성이 생략된다.')],'채권의 구체적 종류를 일반화한 범위를 점검할 필요가 있다.')),
(244,P('사형 폐지 반대와 폐지→과밀→추가 교도소 및 신축을 원하지 않는다는 논증을 보존한다.'),P('주장의 순서와 두 조건문·마지막 부정적 의향 및 결론 식별 과제를 유지한다.')),
(245,P('빈칸·제품의 외재 성질 네 예시와 심리적/사회적 욕구 충족 정도를 모두 유지한다.'),P('색·포장·일관성·연상과 외재성 및 두 욕구의 충족 정도를 보존한다.')),
(246,P('톰이 모은 캔 수의 네 배를 대수식으로 고르는 연산·상황을 유지한다.'),P('캔 수집자 톰과 4배라는 양적 관계를 보존한다.')),
(247,P('하치조신경 차단 중 바늘의 이상적 경로라는 미완성 문장을 유지한다.'),P('하치조신경 차단 과정·바늘·이상적 경우라는 조건과 보기 완성 관계를 보존한다.')),
(248,P('심장주기를 구성하는 단계의 조합을 고르는 정의 질문을 유지한다.'),P('심장주기의 단계 구성이라는 대상을 보존하며 수축기/이완기 설명을 추가하지 않는다.')),
(249,P('법원 사법승인을 받아 관습이 법이 된다는 견해와 이를 지지하는 학파 질문을 유지한다.'),P('법원 승인이라는 조건·관습의 법적 지위 획득 및 학파 선택을 보존한다.')),
(250,P('일반적 고전적 조건화의 CS/US 최적 제시 시간이라는 경향·최상급을 보존한다.'),P('일반적 최적 자극 제시 시간을 유지하며 간격의 효과라는 질문 맥락만 풀어쓰고 지연 답은 알려주지 않는다.')),
(251,r251,r251),
(252,P('염색체 불안정성 증후군에 해당하지 않는 것을 묻는 부정을 보존한다.'),P('염색체 불안정성 증후군이 아닌 항목을 선택하는 범위와 A를 유지한다.')),
(253,r253,r253),
(254,P('분명히 구분된 업무와 멀리 있는 라인관리자를 가진 작업 집단이라는 조건을 유지한다.'),P('근로자의 분리 업무·멀리 있는 라인관리자라는 두 특성을 보존한다.')),
(255,P('똑똑하면 성공·많은 대학진학자의 기초지식 부족·성공 기대 의문이라는 추론을 그대로 둔다.'),P('대학 진학 동기 의문과 지능→성공, 지식 부족에서 성과를 부정하는 논증 흐름을 보존한다.')),
(256,P('인간 유전물질을 구성하는 물질이라는 질문을 유지한다.'),P('인간 유전물질의 성분을 묻는 원문 범위와 DNA A를 보존한다.')),
(257,P('네트워크 침입 탐지와 실시간 트래픽 분석이라는 두 기능을 보존한다.'),P('두 네트워크 보안 기능을 다루는 선택지를 묻고 Snort를 미리 알려주지 않는다.')),
(258,P('비타민D 결핍에서 증가하는 항목이라는 결핍·증가 방향을 유지한다.'),P('비타민D 부족 상황에서 증가할 혈장 항목을 고르는 조건을 보존한다.')),
(259,P('트립신에 대한 옳지 않은 진술을 고르는 대상·부정을 유지한다.'),P('트립신의 설명 중 부정확한 것을 찾는 범위와 넓은pH C를 유지한다.')),
(260,P('수직선의 A=−20과 B가 A보다5작다는 상대 관계·올바른 B 진술 선택을 유지한다.'),J('revise',True,True,True,False,'A=−20과5단위 차이는 유지하지만 5작다를 왼쪽5단위로 해석해 주어 보기의 좌우 판단에 직접 단서를 더한다.', [('original','point B is 5 less than point A','수치 비교만 주어진다.'),('long_variant','5 units to the left of point A','수직선의 방향을 미리 판정한다.'),('option_c','is to the left of point A','정답의 방향 정보를 제공한다.')],'수치 비교를 방향으로 해석해 제공한 범위를 점검할 필요가 있다.'))
])
