"""Build a local review page or import the person's downloaded judgments."""
import argparse
import json
from pathlib import Path

from quantlang import ROOT
from quantlang.human_review import apply_judgments, payload


TEMPLATE = r'''<!doctype html>
<html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>질문 변형 직접 검토</title>
<style>
body{font-family:system-ui,sans-serif;margin:24px auto;max-width:1400px;padding:0 20px;background:#f5f6f8;color:#18212b}
header,.lang{background:white;border:1px solid #d7dee7;border-radius:12px;padding:20px;margin-bottom:18px}
h1{font-size:24px}h2{font-size:20px}button,select,input{font-size:16px;padding:9px;margin:4px;border:1px solid #abb6c5;border-radius:6px}
button{cursor:pointer;background:white}button:disabled{opacity:.4;cursor:default}.pass{background:#e8f7ed}.exclude{background:#fff0ed}
.grid{display:grid;grid-template-columns:1fr 1fr 1fr;gap:14px}.text{white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.65;background:#f8fafc;border:1px solid #e0e4ea;padding:14px;border-radius:8px}
.tokens{color:#526071;font-size:14px}.warn{color:#9c2718}.reason{width:75%;box-sizing:border-box}#summary{font-weight:600}nav{position:sticky;top:0;background:#f5f6f8;padding:8px 0;z-index:2}
@media(max-width:1000px){.grid{grid-template-columns:1fr}.reason{width:100%}}
</style>
<header><h1>질문 변형 직접 검토</h1>
<p id="scopeNote"></p>
<p>각 언어의 원문·축약문·확장문을 읽고 <b>같은 질문인지, 정답이 유지되는지, 힌트나 조건이 추가·삭제되지 않았는지</b> 확인하세요. 숫자·단위·부정·수량 표현·빈칸·수식에 주의하세요.</p>
<p>원문이 모호하거나 해당 분야의 정답 보존을 판단하기 어려우면 <b>판단 불가</b>를 선택하세요. 자동 검사는 의미 동치를 보증하지 않습니다. 한 언어를 제외하면 같은 ID의 다른 언어도 대응 제외해야 합니다.</p>
<label>검토자 이름 <input id="reviewer" autocomplete="name"></label>
<label><input type="checkbox" id="attest">내가 직접 확인한 항목만 판단했다.</label>
<p>판단은 이 브라우저에 임시 저장됩니다. <b>판단 파일 다운로드</b>로 파일을 보관한 뒤 가져오기 명령으로 적용하세요. 학습·추론 결과는 표시하지 않습니다.</p>
<button id="download">판단 파일 다운로드</button><button id="importBtn">저장한 판단 불러오기</button><input type="file" id="importFile" accept="application/json" hidden>
<p id="summary"></p></header>
<nav><button id="prev">이전</button><select id="which"></select><button id="next">다음</button><button id="pending">다음 미검토</button><button id="passPair">이 ID의 네 변형 확인·모두 통과</button><button id="excludePair">이 ID 양 언어 제외</button></nav>
<main id="content"></main>
<script id="dataset" type="application/json">__DATA__</script>
<script>
'use strict';
const data=JSON.parse(document.getElementById('dataset').textContent);
const ids=[...new Set(data.rows.map(r=>r.sample_id))];
const repairing=data.view_mode==='feedback_repairs';
const revisiting=data.view_mode==='uncertain_only'||repairing;
const storage='quantlang-v4-human-judgments'+(repairing?'-feedback-'+data.proposal_set_hash:revisiting?'-uncertain':'');
let saved={};try{saved=JSON.parse(localStorage.getItem(storage)||'{}')}catch(e){}
for(const r of data.rows){if(!saved[r.text_hash]&&r.previous_judgment)saved[r.text_hash]=r.previous_judgment}
let index=0;
const $=id=>document.getElementById(id);
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
$('reviewer').value=localStorage.getItem(storage+'-reviewer')||data.previous_reviewer||'';
if(revisiting){document.title='판단 불가 항목 재검토';document.querySelector('h1').textContent=document.title;$('scopeNote').textContent=`이전에 판단 불가로 남긴 ${data.rows.length}개 언어별 문항(${ids.length}개 ID)만 표시합니다. 나머지 ${data.omitted_rows}개 판단은 이 파일에서 변경하지 않습니다.`;$('pending').textContent='다음 미해결'}
if(repairing){document.title='피드백 반영 수정안 검토';document.querySelector('h1').textContent=document.title;$('scopeNote').textContent=`${data.correction_count}개 수정안과 정정을 확정하지 못한 ${data.unresolved_count}개의 처리 제안을 표시합니다. 이전 메모에 대한 조치와 변경 전후를 확인하세요. 기준문·선택지 수정은 3B 실험용 제안이며 아직 데이터나 기존 ${data.omitted_rows}개 판단에 적용되지 않았습니다. 통과 판단은 수정된 기준문·선택지의 타당성과 두 변형의 의미·정답 보존을 함께 확인했다는 뜻입니다.`}
$('which').innerHTML=ids.map((id,i)=>`<option value="${i}">${i+1}/${ids.length} · ${data.rows.some(r=>r.sample_id===id&&r.ai_precheck_status==='uncertain')?'⚠ ':''}${esc(id)}</option>`).join('');
function rowStatus(r){return saved[r.text_hash]?.decision||'pending'}
function persist(){localStorage.setItem(storage,JSON.stringify(saved));localStorage.setItem(storage+'-reviewer',$('reviewer').value)}
function summary(){let count={pass:0,exclude:0,uncertain:0,pending:0};data.rows.forEach(r=>count[rowStatus(r)]++);$('summary').textContent=`${data.rows.length}개 언어별 문항 · 통과 ${count.pass} · 제외 ${count.exclude} · 판단 불가 ${count.uncertain} · 미검토 ${count.pending} · 자동 검사 통과 ${data.rows.filter(r=>r.ready).length}`}
function render(){
 $('which').value=index;$('prev').disabled=index===0;$('next').disabled=index===ids.length-1;
 const rows=data.rows.filter(r=>r.sample_id===ids[index]);
 $('passPair').textContent=rows.length===2?'화면의 영어·한국어 네 변형 통과':'화면의 이 언어 두 변형 통과';
 $('excludePair').textContent=rows.length===2?'화면의 양 언어 제외':'화면의 이 언어 제외';
 $('passPair').disabled=!rows.every(r=>r.ready);
 $('content').innerHTML=rows.map((r,j)=>{
 const checks=r.checks;const value=saved[r.text_hash]||{};
 const panel=(label,text,info)=>`<section><h3>${label}</h3><p class="tokens">${info}</p><div class="text">${esc(text)}</div></section>`;
 const counts=v=>`${checks[v].question_tokens}토큰 / 목표 ${checks[v].target_min}–${checks[v].target_max} · 실제 입력 ${checks[v].input_tokens}토큰`;
 return `<article class="lang"><h2>${r.language==='en'?'영어':'한국어'} · ${esc(r.sample_id)}</h2>
 <p>${r.ready?'자동 길이·형식 검사 통과':'<span class="warn">생성 또는 수정 필요 — 통과 처리 불가</span>'} · 현재 판단: <b>${({pass:'통과',exclude:'제외',uncertain:'판단 불가',pending:'미검토'})[rowStatus(r)]}</b></p>
 ${repairing?`<p><b>이전 검토 메모:</b> ${esc(r.previous_feedback)}</p><p><b>${r.repair_status==='correction_proposed'?'수정 제안':'원문 문제 미해결 · 제외 제안(미적용)'}:</b> ${esc(r.repair_response)}</p><details><summary>변경 전후 및 근거 보기</summary>${r.repair_changes.map(c=>`<h3>${esc(c.label)}</h3><div class="text"><b>변경 전</b>\n${esc(c.before)}\n\n<b>수정안</b>\n${esc(c.after)}</div>`).join('')}<h3>대조한 고정 영어 원문</h3><div class="text">${esc(r.repair_reference.question)}\n\n선택지: ${esc(r.repair_reference.options_json)}</div></details>`:''}
 ${r.duplicate_options?'<p class="warn">원문 선택지 중복 표시가 있습니다. 원문 자체의 타당성을 확인하세요.</p>':''}
 ${r.ai_precheck_status==='uncertain'?`<p class="warn">원문 확인 필요: ${esc(r.human_review_note_ko||r.ai_precheck_reason)}</p>`:''}
 <div class="grid">${panel(repairing&&r.repair_status==='correction_proposed'?'기준문 수정안':'원문',r.original,`${checks.short.original_question_tokens}토큰 · 실제 입력 ${checks.short.original_input_tokens}토큰`)}${panel('축약문',r.short_variant,counts('short'))}${panel('확장문',r.long_variant,counts('long'))}</div>
 <details ${revisiting?'open':''}><summary>선택지와 데이터셋 정답</summary><div class="text">${JSON.parse(r.options_json).map((s,i)=>esc('ABCD'[i]+'. '+s)).join('\n')}\n정답 표기: ${esc(r.gold_answer)}</div></details>
 ${r.ready?'':`<p class="warn">자동 검사: ${esc([...checks.short.issues,...checks.long.issues].join(', '))}</p>`}
 <p><input class="reason" id="reason${j}" placeholder="제외·판단 불가 사유, 또는 검토 메모" value="${esc(value.reason||'')}"></p>
 <button class="pass" data-row="${j}" data-action="pass" ${r.ready?'':'disabled'}>통과: 의미·정답 유지, 힌트 없음</button>
 <button class="exclude" data-row="${j}" data-action="exclude">제외</button><button data-row="${j}" data-action="uncertain">판단 불가</button><button data-row="${j}" data-action="clear">판단 취소</button></article>`;
 }).join('');
 $('content').querySelectorAll('button[data-action]').forEach(b=>b.onclick=()=>{
 const r=rows[Number(b.dataset.row)],action=b.dataset.action,reason=$('reason'+b.dataset.row).value.trim();
 if(action==='clear'){delete saved[r.text_hash];persist();render();return}
 if(!$('reviewer').value.trim()){alert('검토자 이름을 입력하세요.');return}
 if(action!=='pass'&&!reason){alert('사유를 기록하세요.');return}
 saved[r.text_hash]={sample_id:r.sample_id,language:r.language,text_hash:r.text_hash,decision:action,reason};persist();render();
 });summary();
}
$('prev').onclick=()=>{index--;render()};$('next').onclick=()=>{index++;render()};$('which').onchange=()=>{index=Number($('which').value);render()};
$('pending').onclick=()=>{for(let n=1;n<=ids.length;n++){const candidate=(index+n)%ids.length;if(data.rows.some(r=>r.sample_id===ids[candidate]&&(rowStatus(r)==='pending'||(revisiting&&rowStatus(r)==='uncertain')))){index=candidate;render();return}}alert('미해결 항목이 없습니다.')};
$('reviewer').onchange=persist;
$('passPair').onclick=()=>{if(!$('reviewer').value.trim()){alert('검토자 이름을 입력하세요.');return}for(const r of data.rows.filter(r=>r.sample_id===ids[index])){if(!r.ready)return;saved[r.text_hash]={sample_id:r.sample_id,language:r.language,text_hash:r.text_hash,decision:'pass',reason:''}}persist();render()};
$('excludePair').onclick=()=>{if(!$('reviewer').value.trim()){alert('검토자 이름을 입력하세요.');return}const reason=prompt('현재 화면에 표시된 항목의 제외 사유를 기록하세요.');if(!reason?.trim())return;for(const r of data.rows.filter(r=>r.sample_id===ids[index]))saved[r.text_hash]={sample_id:r.sample_id,language:r.language,text_hash:r.text_hash,decision:'exclude',reason:reason.trim()};persist();render()};
$('download').onclick=()=>{
 if(!$('reviewer').value.trim()||!$('attest').checked){alert('검토자 이름과 직접 검토 확인이 필요합니다.');return}
 const judgments=data.rows.map(r=>saved[r.text_hash]?{...saved[r.text_hash],...(repairing?{proposal_item_hash:r.proposal_item_hash}:{})}:null).filter(Boolean);if(!judgments.length){alert('저장할 판단이 없습니다.');return}
 const result={format:data.judgment_format||'quantlang-human-judgments-v1',revision:data.revision,reviewer:$('reviewer').value.trim(),personally_reviewed:true,judgments,...(repairing?{proposal_set_hash:data.proposal_set_hash,review_scope:'source_correction_and_variant_equivalence'}:{})};
 const url=URL.createObjectURL(new Blob([JSON.stringify(result,null,2)],{type:'application/json'}));
 const a=document.createElement('a');a.href=url;a.download=repairing?'paraphrase-feedback-judgments.json':revisiting?'paraphrase-uncertain-judgments.json':'paraphrase-human-judgments.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
$('importBtn').onclick=()=>$('importFile').click();
$('importFile').onchange=async e=>{try{const incoming=JSON.parse(await e.target.files[0].text());if(incoming.revision!==data.revision||incoming.format!==(data.judgment_format||'quantlang-human-judgments-v1')||(repairing&&incoming.proposal_set_hash!==data.proposal_set_hash))throw Error('파일 형식 또는 수정안 버전이 다릅니다.');const hashes=new Set(data.rows.map(r=>r.text_hash));let loaded=0;for(const r of incoming.judgments){if(hashes.has(r.text_hash)&&['pass','exclude','uncertain'].includes(r.decision)){saved[r.text_hash]=r;loaded++}}$('reviewer').value=incoming.reviewer||'';persist();render();alert(`${loaded}개 판단을 불러왔습니다. 변경된 문항의 과거 판단은 적용하지 않았습니다.`)}catch(error){alert(error.message)}};
render();
</script></html>'''


def render_document(document):
    encoded=json.dumps(document,ensure_ascii=False).replace('<',chr(92)+'u003c')
    return TEMPLATE.replace('__DATA__',encoded)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['export','import'])
    parser.add_argument('file',nargs='?',type=Path)
    selection=parser.add_mutually_exclusive_group()
    selection.add_argument('--uncertain-only',action='store_true',help='Export only explicit unresolved human judgments')
    selection.add_argument('--feedback-repairs',action='store_true',help='Review corrected proposals and responses to human feedback')
    args=parser.parse_args()
    if args.action=='import':
        if args.file is None:
            parser.error('import requires the human judgment JSON file')
        judgments=json.loads(args.file.read_text())
        if judgments.get('format')=='quantlang-human-repair-judgments-v1':
            from quantlang.feedback_repairs import apply_repair_judgments
            result=apply_repair_judgments(judgments)
        else:
            result=apply_judgments(judgments)
        print(json.dumps(result,ensure_ascii=False))
        return
    if (ROOT/'manifests/paraphrase-approved.json').exists():
        parser.error('Final human review is complete and frozen; review pages are no longer needed')
    if args.feedback_repairs:
        from quantlang.feedback_repairs import repair_payload
        document=repair_payload()
    else:
        document=payload(uncertain_only=args.uncertain_only)
    if not document['rows']:
        parser.error('No unresolved human judgments to export')
    output=args.file or ROOT/('results/paraphrase_uncertain_review.html' if args.uncertain_only or args.feedback_repairs else 'results/paraphrase_human_review.html')
    temporary=output.with_name(output.name+'.tmp')
    temporary.write_text(render_document(document))
    temporary.replace(output)
    print(json.dumps({'file':str(output),'rows':len(document['rows']),
                      'mechanically_ready':sum(r['ready'] for r in document['rows'])},ensure_ascii=False))


if __name__=='__main__':
    main()
