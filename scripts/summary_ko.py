"""Korean reading guide populated exclusively from completed saved results."""
import pandas as pd

from quantlang import ROOT
from quantlang.io import load_json

status=load_json(ROOT/"results/research-status.json")
tables=ROOT/"results/tables"
def slope(name,quantizer,outcome="jsd",split="main"):
    f=pd.read_csv(tables/f"{split}-{name}-{quantizer}-regressions.csv")
    return f[f.specification.eq("D")&f.term.eq("log_tokens")&f.outcome.eq(outcome)].iloc[0]
def ci(point,low,high,digits=4):
    return f"{point:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"

qwen="Qwen2.5-3B-Instruct"
nf=slope(qwen,"nf4")
fp=slope(qwen,"fp4")
drift=slope(qwen,"fp4","centered_drift")
gemma=slope("gemma-3-1b-it","nf4",split="second")
context=pd.read_csv(tables/f"context-{qwen}-nf4-primary-contrast.csv").query("metric == 'jsd'").iloc[0]
review=load_json(ROOT/"results/paraphrase-draft-status.json")
repair=review.get("additional_AI_repair")
repair_note=(f"추가 AI 수정으로 {repair['changed_rows']}행의 {repair['changed_variants']}개 변형을 변경하고 작성자와 다른 에이전트가 교차 검토했습니다. 이는 사람 승인이 아닙니다. [수정 요약과 현재 우선 확인 목록](../{repair['run']}/summary_ko.md)을 참고하세요." if repair else "")
failure_note=(f"이 중 **{review['known_failed_authoring_rows']}행은 알려진 언어 오류로 수동 재작성**이 필요합니다. 나머지 **{review['candidate_rows_excluding_known_failed_authoring']}행도 미검증 후보**입니다." if review['known_failed_authoring_rows'] else "현재 작업표에서 등록된 과거 언어 오류의 텍스트 해시와 일치하는 행은 없습니다. 수정된 문장의 의미 보존이 입증됐다는 뜻은 아닙니다.")
para_complete=all(any(r['model']=="Qwen/Qwen2.5-3B-Instruct" and r['split']=="paraphrase" and r['precision']==p and r['missing']==0 for r in status['coverage']) for p in ['fp16','nf4'])
ai_review=review.get('ai_cross_review')
if para_complete:
    p=pd.read_csv(tables/f"paraphrase-{qwen}-nf4-primary-contrast.csv").query("metric == 'jsd'").iloc[0]
    paraphrase_note=(f"독립 AI 교차 검토를 거친 **{int(p.N_ids)}개 대응 ID**의 실험3B를 완료했습니다. 긴 질문−짧은 질문의 JSD 변화는 **{ci(p.estimate,p.ci_low,p.ci_high)} nats**입니다. 사람에 의한 의미 검증은 없으며, 설계 변경을 밝힌 탐색적 보조 결과입니다. 기존3검정 Holm 가족은 유지했습니다. 언어별·원문 대비 비교, 실제 길이와 목표 실패율도 저장했습니다.")
    corrected=pd.read_csv(tables/"confirmatory-tests.csv").query("test == 'paraphrase_long_short'").iloc[0]
    targets=pd.read_csv(tables/"paraphrase-target-attainment.csv").query("condition != 'original'")
    total=int(targets.N.sum());misses=int((targets.N*(1-targets.target_met_rate)).sum().round())
    ordering=pd.read_csv(tables/f"paraphrase-{qwen}-nf4-length-order-summary.csv")
    paraphrase_note+=(f" 원 p값은 {corrected.p_raw:.3f}, Holm 보정 p값은 {corrected.p_holm:.3f}입니다. 목표 길이 범위를 벗어난 변형은 **{misses}/{total}개({100*misses/total:.1f}%)**이며 모두 유지했습니다. 실제 short<original<long 순서는 "+
        ", ".join(f"{r.language} {100*r.strict_order_fraction:.1f}%" for r in ordering.itertuples())+"에서만 성립했습니다. 조작 강도가 약하고 일정하지 않아 무효과나 동치성을 입증하지 못합니다.")
    language_jsd=pd.read_csv(tables/f"paraphrase-{qwen}-nf4-all-contrasts.csv").query("contrast == 'long_minus_short' and metric == 'jsd' and language != 'pooled'")
    paraphrase_note+=(" 언어별 보조 JSD 추정치는 "+", ".join(f"{r.language} {ci(r.estimate,r.ci_low,r.ci_high)}" for r in language_jsd.itertuples())+"입니다. 이 주변 신뢰구간으로 언어 간 차이 검정이나 전체 효과 검정을 대체하지 않습니다.")
elif ai_review:
    paraphrase_note=f"AI 전수 교차 검토를 마쳤으며 {ai_review['n_included_ids']}개 ID를 포함하고 {ai_review['n_excluded_ids']}개 ID를 제외했습니다. 실험3B의 완전한 추론·분석 결과는 아직 없습니다."
else:
    paraphrase_note="사람 검토 인력을 구할 수 없어 개정된 독립 AI 교차 검토 절차로 진행 중입니다. 최종 검토가 완료되지 않았으므로 실험3B 결과를 채워 넣지 않았습니다."
rows=[]
for quantizer in ["nf4","fp4"]:
    s=pd.read_csv(tables/f"main-{qwen}-{quantizer}-summary.csv")
    for language in ["en","ko","vi","zh","es"]:
        p=s[s.language.eq(language)].set_index("metric")
        a=p.loc["accuracy_drop_pp"]
        j=p.loc["jsd"]
        rows.append({"언어":language,"형식":quantizer.upper(),"N":int(a.N_ids),
            "정확도 손실 pp [95% CI]":ci(a.estimate,a.ci_low,a.ci_high,2),
            "JSD nats [95% CI]":ci(j.estimate,j.ci_low,j.ci_high)})

text=f"""# 수업·졸업 연구 보고서 읽기 안내

실제 결과를 바탕으로 작성한 영문 통합본은 [report.md](report.md)입니다. Methods·Results·Discussion 개별 파일과 PDF/SVG/PNG 그래프, CSV/LaTeX 표도 저장했습니다. 외부 제출은 하지 않았습니다.

## 수행 범위

RTX 4060 Laptop GPU와 프로젝트 전용 Python 3.10 환경에서 고유 강제선택 추론 **{status['stored_forced_choice_prompt_rows']:,}건**을 저장했습니다. Qwen 3B의 pilot 100개 ID, 본 실험 1,939개 ID×5개 언어×FP16/NF4/FP4, 문맥 실험 300개 ID, Gemma 1B의 원문 500개 ID 및 문맥 100개 ID 검증을 완료했습니다. 정확히 같은 원문 입력은 재사용했습니다. GPU 사용량·리비전·오류·설정·실행 기록은 보존했습니다.

## 주요 관찰

수치는 점추정치 [95% 신뢰구간]입니다. 질문 ID 단위로 대응시켰고, 주요 검정의 Holm 보정은 별도 표에 있습니다.

- NF4의 질문·언어 고정효과 및 FP16 margin 조정 후 길이 두 배당 JSD 변화: **{ci(nf.effect_per_doubling,nf.doubling_ci_low,nf.doubling_ci_high)} nats**. 구간이 0을 포함합니다. 무효과가 입증된 것은 아닙니다.
- 문맥 +128 목표 토큰 대비 원문의 JSD 변화: **{ci(context.estimate,context.ci_low,context.ci_high)} nats**, 300개 ID. 문맥은 내용·위치·주의 패턴도 바꾸므로 순수 토큰 수의 인과 효과가 아닙니다.
- FP4의 조정 JSD 길이 효과: **{ci(fp.effect_per_doubling,fp.doubling_ci_low,fp.doubling_ci_high)} nats**. 반면 보조 중심화 로짓 변화량의 길이 효과는 **{ci(drift.effect_per_doubling,drift.doubling_ci_low,drift.doubling_ci_high)} RMS 로짓 단위**로 양의 연관을 보였습니다. 이 보조 결과는 주요 JSD 검정과 구분해야 합니다.
- Gemma 1B의 조정 JSD 길이 효과: **{ci(gemma.effect_per_doubling,gemma.doubling_ci_low,gemma.doubling_ci_high)} nats**, 500개 ID. 크기·학습·아키텍처·언어 지원도 달라 토크나이저 효과를 분리하지 못합니다.
- NF4의 각 비영어 언어에서 영어의 정확도 손실을 뺀 차이는 네 비교 모두 신뢰구간에 0을 포함했습니다. 일부 언어의 JSD 차이와 정확도 손실 차이는 별개의 결과입니다.
- NF4는 정확도가 낮아졌지만 평균 정답 조건부 음의 로그확률 손실은 다섯 언어 모두 감소했습니다(D<0). 따라서 모든 지표를 한꺼번에 ‘손상’이라고 부를 수 없습니다. 확률 보정(calibration)이 향상됐다는 뜻은 아닙니다.

## 언어별 Qwen 결과

{pd.DataFrame(rows).to_markdown(index=False)}

FP4는 같은 문항·체크포인트·FP16 기준을 사용하는 NF4보다 정확도 손실과 JSD가 컸습니다. 형식 간 대응 비교와 길이 계수 차이의 신뢰구간은 `quantizer-paired-*` 표에 있습니다. 모든 보조 비교를 새로운 주요 검정으로 해석하지 않았습니다.

## 패러프레이즈 검토와 실험3B

검토용 문항/언어 행은 400개이며, 두 변형이 채워진 행은 **{review['rows_with_both_drafts']}개**, 사람 승인 행은 **{review['human_approved_rows']}개**입니다. 별도 7B NF4 모델이 작성한 초안은 의미·힌트·수학 조건 오류가 있을 수 있습니다. 구조 경고가 없다고 유효한 패러프레이즈가 되는 것은 아닙니다. 길이 목표 미달·초과도 삭제하지 않고 보고합니다.

{failure_note} 실패 문항을 작업 목록에서 삭제하지 않았습니다.

{repair_note}

{paraphrase_note}

{("AI 검토에서 포함한 ID는 " + str(ai_review['n_included_ids']) + "개, 제외한 ID는 " + str(ai_review['n_excluded_ids']) + "개입니다. 제외는 영어·한국어를 함께 적용했고 대체 문항은 넣지 않았습니다. " ) if ai_review else ""}두 에이전트가 모두 놓치는 오류가 가능하므로 동치성 입증이나 순수 길이 인과 효과로 해석하지 않습니다. 사용자가 문항400행을 직접 판정할 필요는 없습니다. [최신 검토 절차](../manifests/PARAPHRASE_REVIEW_GUIDE_KO.md)와 보존된 근거를 참고하세요.

재현·재개 명령은 [README](../README.md), 실행 요약은 [RUNS](../RUNS.md), 설계 변경과 한계는 [DECISIONS](../DECISIONS.md)와 [LIMITATIONS](../LIMITATIONS.md)에 있습니다.
"""
(ROOT/"paper/summary_ko.md").write_text(text)
print("Wrote measured Korean reading guide")
