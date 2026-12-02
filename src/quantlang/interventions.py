import hashlib
import json
import pandas as pd

from . import ROOT
from .io import atomic_parquet, digest, freeze_json, load_json
from .prompts import prompt_record, serialize, tokenizer_for

SYSTEM_REVIEW_REASONS={
    "Draft creation and human review pending",
    "Unreviewed local draft recovered from durable artifact; human review pending",
    *(f"Unreviewed local Qwen {p} draft; human review expected 2026-11-30; do not approve automatically" for p in ["FP16","NF4"]),
}

# Authored neutral scene descriptions, fixed independently of questions or answers.
# Whole-sentence prefixes avoid unnatural truncation. These are interventions, not observations.
PASSAGES = {
"en": [
    "The room was quiet in the afternoon. A curtain moved gently beside the open window. Soft light reached the wooden floor. A small table stood near the wall. An empty cup rested beside a folded cloth. Outside, leaves stirred along the path. Someone walked past without stopping. The door remained open to the hall. Later the light grew softer and the shadows moved across the room. A chair was pushed back toward the table. The cloth was folded again and placed on the shelf. Everything was left ready for the next morning. A breeze entered before the window was closed. The hallway became quiet as the evening settled in. A coat hung by the entrance and a bag stood underneath it.",
    "A person took a leisurely walk through the neighborhood. The pavement was dry and the air felt mild. A gate stood open beside a garden. Trees cast shadows along the fence. At the corner, someone paused to look down the street. A bicycle leaned against a low wall. The walk continued past closed doors and quiet yards. Nearby, a curtain shifted behind a window. Clouds drifted above the rooftops. The path curved toward a small open space. A bench stood beside the path where fallen leaves had gathered. After a brief pause the person turned toward home. The streets remained calm during the return walk. At the entrance a coat was taken off and hung on a hook. The shoes were left neatly by the door.",
    "A notebook lay open on a desk. Its pages were blank and the cover felt smooth. A pen rested beside it on a cloth mat. Light from the window fell across the corner of the desk. Someone moved the notebook away from the edge and straightened the mat. A drawer was opened and then closed. The pen was placed inside a small case. The chair made a faint sound as it moved across the floor. Later the notebook was shut and put on a shelf. The desk was wiped with a clean cloth. The mat was left flat to dry. A nearby curtain was pulled aside to let in the evening light. After a while the chair was returned to its place. The room was left tidy and quiet."
],
"ko": [
    "오후의 방은 조용했다. 열린 창문 옆에서 커튼이 가볍게 움직였다. 부드러운 빛이 나무 바닥에 닿았다. 벽 가까이 작은 탁자가 놓여 있었다. 접어 둔 천 옆에는 빈 컵이 있었다. 밖에서는 길가의 나뭇잎이 흔들렸다. 누군가 멈추지 않고 창밖을 지나갔다. 복도로 이어지는 문은 열린 채였다. 시간이 지나자 빛이 은은해지고 바닥의 그림자가 옮겨 갔다. 의자를 탁자 쪽으로 밀어 넣었다. 천을 다시 접어 선반에 올려놓았다. 다음 날 아침을 위해 주변을 정리했다. 창문을 닫기 전에 바람이 잠시 들어왔다. 저녁이 되자 복도도 조용해졌다. 입구에는 외투가 걸려 있었고 그 아래에 가방이 놓여 있었다.",
    "한 사람이 동네를 천천히 걸었다. 보도는 말라 있었고 공기는 온화했다. 정원 옆의 대문이 열려 있었다. 나무 그림자가 울타리를 따라 드리워졌다. 모퉁이에서 잠시 멈추어 길을 바라보았다. 낮은 담벼락에는 자전거가 기대어 있었다. 닫힌 문과 조용한 마당을 지나 계속 걸었다. 가까운 창문 안에서는 커튼이 살짝 흔들렸다. 지붕 위로 구름이 흘러갔다. 길은 작은 공터 쪽으로 굽어졌다. 길가의 벤치 주변에 낙엽이 모여 있었다. 잠시 쉰 뒤 집을 향해 돌아섰다. 돌아오는 동안에도 거리는 차분했다. 집 입구에서 외투를 벗어 고리에 걸었다. 신발을 문 옆에 가지런히 놓았다.",
    "책상 위에 공책이 펼쳐져 있었다. 종이에는 아무것도 적혀 있지 않았고 표지는 매끄러웠다. 천으로 된 받침 옆에 펜이 놓여 있었다. 창문으로 들어온 빛이 책상 모서리에 비쳤다. 누군가 공책을 가장자리에서 안쪽으로 옮기고 받침을 바로 놓았다. 서랍을 열었다가 닫았다. 펜을 작은 필통 안에 넣었다. 의자가 바닥 위로 움직이며 희미한 소리를 냈다. 나중에 공책을 덮어서 선반에 올렸다. 깨끗한 천으로 책상을 닦았다. 받침은 마르도록 평평하게 두었다. 저녁 빛이 들어오도록 가까운 커튼을 옆으로 당겼다. 잠시 뒤 의자를 원래 자리에 놓았다. 방은 정돈된 채 조용히 남아 있었다."
],
"vi": [
    "Căn phòng yên tĩnh vào buổi chiều. Tấm rèm khẽ lay bên cửa sổ đang mở. Ánh sáng dịu chiếu xuống sàn gỗ. Một chiếc bàn nhỏ đặt gần tường. Chiếc cốc rỗng nằm cạnh tấm khăn đã gấp. Bên ngoài, lá cây lay động dọc lối đi. Có người đi ngang mà không dừng lại. Cánh cửa dẫn ra hành lang vẫn mở. Một lúc sau ánh sáng dịu hơn và bóng nắng dịch chuyển trong phòng. Chiếc ghế được đẩy lại gần bàn. Tấm khăn được gấp lại rồi đặt lên kệ. Mọi thứ đã được thu xếp cho sáng hôm sau. Một làn gió lùa vào trước khi cửa sổ đóng lại. Hành lang trở nên yên ắng khi trời tối dần. Chiếc áo khoác treo gần lối vào và chiếc túi đặt phía dưới.",
    "Một người thong thả đi dạo quanh khu phố. Vỉa hè khô ráo và không khí dễ chịu. Cánh cổng mở bên một khu vườn. Cây cối đổ bóng dọc hàng rào. Ở góc phố, người ấy dừng lại nhìn xuống đường. Một chiếc xe đạp tựa vào bức tường thấp. Cuộc dạo bộ tiếp tục qua những cánh cửa đóng và khoảng sân yên tĩnh. Gần đó, tấm rèm khẽ chuyển động sau cửa sổ. Mây trôi trên mái nhà. Con đường uốn về một khoảng đất nhỏ. Một chiếc ghế dài nằm cạnh lối đi nơi lá rụng tụ lại. Sau một lát nghỉ, người ấy quay về nhà. Những con phố vẫn yên ả trên đường về. Đến cửa, chiếc áo khoác được cởi ra và treo lên móc. Đôi giày được đặt ngay ngắn bên cửa.",
    "Một cuốn sổ đang mở trên bàn. Những trang giấy còn trống và bìa sổ nhẵn. Cây bút nằm bên cạnh trên một tấm lót vải. Ánh sáng từ cửa sổ chiếu qua góc bàn. Có người dịch cuốn sổ vào phía trong và chỉnh lại tấm lót. Ngăn kéo được mở rồi đóng lại. Cây bút được cất vào một chiếc hộp nhỏ. Chiếc ghế phát ra tiếng động nhẹ khi di chuyển trên sàn. Sau đó cuốn sổ được gấp lại và đặt lên kệ. Mặt bàn được lau bằng một tấm khăn sạch. Tấm lót được trải phẳng để khô. Tấm rèm gần đó được kéo sang bên để đón ánh chiều. Một lúc sau chiếc ghế được đặt lại chỗ cũ. Căn phòng được để lại gọn gàng và yên tĩnh."
]}


def build_context(model):
    tok, revision = tokenizer_for(model)
    splits = load_json(ROOT / "manifests/splits.json")
    data = pd.read_parquet(ROOT / "data/aligned.parquet")
    texts = {}
    calibration = []
    for lang, families in PASSAGES.items():
        pilot = data[data.language.eq(lang) & data.sample_id.isin(splits["pilot"])].sort_values("sample_id").iloc[0].to_dict()
        base_len = len(tok.encode(serialize(tok, pilot), add_special_tokens=False))
        for f, passage in enumerate(families):
            sentences = passage.split(". ")
            prefixes = []
            for n in range(1, len(sentences)+1):
                prefix = ". ".join(sentences[:n])
                if not prefix.endswith("."):
                    prefix += "."
                added = len(tok.encode(serialize(tok, pilot, prefix), add_special_tokens=False))-base_len
                prefixes.append((prefix, added))
            for target in [32, 64, 128]:
                text, added = min(prefixes, key=lambda pair: (abs(pair[1]-target), pair[1]))
                if model != "Qwen/Qwen2.5-3B-Instruct":
                    # Cross-family intervention must reuse TEXT, not independently retarget length.
                    qwen = load_json(ROOT / "manifests/context-texts-Qwen2.5-3B-Instruct.json")
                    text = qwen["texts"][f"{lang}/{f}/{target}"]
                    added = len(tok.encode(serialize(tok, pilot, text), add_special_tokens=False))-base_len
                texts[f"{lang}/{f}/{target}"] = text
                calibration.append({"language": lang, "template_id": str(f), "target": target, "actual_added_pilot": added, "text": text})
    # Text manifest remains immutable once prepared; no model outcomes enter calibration.
    freeze_json(ROOT / f"manifests/context-texts-{model.split('/')[-1]}.json", {
        "source": "authored neutral scene descriptions, whole-sentence prefixes; no human external review",
        "selection": "closest actual serialized token difference on first sorted pilot ID per language" if model == "Qwen/Qwen2.5-3B-Instruct" else "identical frozen Qwen text reused; lengths measured with second tokenizer",
        "model_revision": revision, "texts": texts, "calibration": calibration})
    subset = data[data.language.isin(PASSAGES) & data.sample_id.isin(splits["context"])]
    records = []
    for row in subset.to_dict("records"):
        base = prompt_record(tok, row, revision, model)
        base.update(actual_added_tokens=0, target_added_tokens=0)
        records.append(base)
        for target in [32, 64, 128]:
            for f in range(3):
                rec = prompt_record(tok, row, revision, model, texts[f"{row['language']}/{f}/{target}"],
                                    f"context_{target}", str(f))
                rec.update(actual_added_tokens=rec["input_tokens"]-base["input_tokens"], target_added_tokens=target)
                records.append(rec)
    path = ROOT / f"manifests/prompts-{model.split('/')[-1]}-context.parquet"
    frame = pd.DataFrame(records)
    if path.exists():
        if pd.read_parquet(path).token_hash.tolist() != frame.token_hash.tolist():
            raise RuntimeError("Frozen context prompt identity changed")
    else:
        atomic_parquet(path, frame)
    pd.DataFrame(calibration).to_csv(ROOT / f"results/tables/context_calibration-{model.split('/')[-1]}.csv", index=False)
    frame.groupby(["language", "condition", "template_id"]).actual_added_tokens.agg(["min", "mean", "max"]).to_csv(ROOT / f"results/tables/context_actual_lengths-{model.split('/')[-1]}.csv")
    print("Context prompts including reusable originals:", len(records), flush=True)


def prepare_review(model):
    tok, _ = tokenizer_for(model)
    splits = load_json(ROOT / "manifests/splits.json")
    frame = pd.read_parquet(ROOT / "data/aligned.parquet")
    frame = frame[frame.language.isin(["en", "ko"]) & frame.sample_id.isin(splits["paraphrase"])]
    rows = []
    for r in frame.to_dict("records"):
        n = len(tok.encode(r["question"], add_special_tokens=False))
        rows.append({"sample_id": r["sample_id"], "language": r["language"], "original": r["question"],
                     "options_json": __import__("json").dumps([r["option_"+a] for a in "abcd"], ensure_ascii=False),
                     "gold_answer": r["answer"], "original_question_tokens": n,
                     "short_target_min": round(n*.70), "short_target_max": round(n*.85),
                     "long_target_min": round(n*1.30), "long_target_max": round(n*1.60),
                     "short_variant": "", "long_variant": "", "short_actual_tokens": "", "long_actual_tokens": "",
                     "reviewer": "", "reviewer_2": "", "semantic_equivalence": "", "answer_preserved": "",
                     "hint_added": "", "approved": "", "reason": "Draft creation and human review pending"})
    out = ROOT / "manifests/paraphrase_review.csv"
    if not out.exists():
        pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Review worklist: {len(rows)} question/language rows; no variants approved or evaluated", flush=True)


def boolean_review(value):
    text = str(value).strip().lower()
    if text in ["true", "yes", "1"]:
        return True
    if text in ["false", "no", "0"]:
        return False
    raise ValueError("Human review decision incomplete; approved must explicitly be true/false")


def validate_review_original(review,original):
    if review["original"] != original["question"]:
        raise ValueError("Original question in review table was modified")
    options=[original["option_"+a] for a in "abcd"]
    if json.loads(review["options_json"]) != options or review["gold_answer"] != original["answer"]:
        raise ValueError("Original options or gold label in review table were modified")


def build_paraphrase(model, review_mode="human"):
    """Freeze explicit human decisions or independently validated AI evidence."""
    if review_mode not in {"human", "ai"}:
        raise ValueError("Unknown paraphrase review mode")
    review = pd.read_csv(ROOT / "manifests/paraphrase_review.csv", keep_default_na=False)
    splits = load_json(ROOT / "manifests/splits.json")
    expected = {(sid, lang) for sid in splits["paraphrase"] for lang in ["en", "ko"]}
    if review.duplicated(["sample_id", "language"]).any() or set(zip(review.sample_id, review.language)) != expected:
        raise ValueError("Review table must cover all frozen en/ko question IDs exactly once")
    ai_provenance = None
    if review_mode == "ai":
        from .ai_review import load_validated_ai_review
        ai_rows, ai_provenance = load_validated_ai_review(root=ROOT)
        ai_keys = {(r["sample_id"], r["language"]) for r in ai_rows}
        approved = [(r.sample_id, r.language) in ai_keys for r in review.itertuples()]
    else:
        approved = [boolean_review(v) for v in review.approved]
    revised_policy = ROOT / "configs/paraphrase-revision.frozen.json"
    strict_revision = load_json(revised_policy).get("revision") if revised_policy.exists() else None
    if strict_revision:
        from .paraphrase_constraints import REVISION
        if strict_revision != REVISION or review_mode != "human":
            raise ValueError("Revised 3B requires its explicit human review protocol")
        if "draft_protocol" not in review or set(review.draft_protocol) != {REVISION}:
            raise ValueError("A complete revised worklist must be promoted before human approval")
        decisions_by_id = {}
        for r, ok in zip(review.to_dict("records"), approved):
            decisions_by_id.setdefault(r["sample_id"], []).append(ok)
        if any(any(values) and not all(values) for values in decisions_by_id.values()):
            raise ValueError("Revised 3B needs paired en/ko inclusion; record paired exclusions explicitly")
    tok, revision = tokenizer_for(model)
    from .paraphrase_sources import effective_sources,correction_receipt
    aligned = effective_sources(ROOT).set_index(["sample_id", "language"])
    records, exclusions, decisions = [], [], []
    for r, ok in zip(review.to_dict("records"), approved):
        original = aligned.loc[(r["sample_id"], r["language"])].to_dict()
        original.update(sample_id=r["sample_id"], language=r["language"])
        validate_review_original(r,original)
        if review_mode == "ai" and not ok:
            continue
        if review_mode == "human" and not r["reviewer"].strip():
            raise ValueError("Named human reviewer required for every decision")
        if not ok:
            if not r["reason"].strip() or r["reason"].strip() in SYSTEM_REVIEW_REASONS:
                raise ValueError("Exclusion needs a recorded review reason")
            exclusions.append({k:r[k] for k in ["sample_id", "language", "reviewer", "reason"]})
            continue
        if review_mode == "human" and (not boolean_review(r["semantic_equivalence"]) or not boolean_review(r["answer_preserved"]) or boolean_review(r["hint_added"])):
            raise ValueError("Approval conflicts with equivalence, answer-preservation or hint decision")
        if not r["short_variant"].strip() or not r["long_variant"].strip():
            raise ValueError("Approved paraphrase text missing")
        if strict_revision:
            from .paraphrase_constraints import require_pair
            require_pair(tok, original, r["short_variant"], r["long_variant"])
        base = prompt_record(tok, original, revision, model)
        base.update(question_token_ratio=1., target_met=True)
        records.append(base)
        for variant, bounds in [("short", (.70, .85)), ("long", (1.30, 1.60))]:
            rec = prompt_record(tok, original, revision, model, condition="paraphrase_"+variant,
                                question=r[variant+"_variant"])
            ratio = rec["question_tokens"]/base["question_tokens"]
            rec.update(question_token_ratio=ratio, target_met=bounds[0] <= ratio <= bounds[1])
            records.append(rec)
        decisions.append(r)
    if not decisions:
        raise ValueError("No eligible reviewed paraphrases; Experiment 3B remains unavailable")
    manifest = {
        "status":"human-approved complete worklist", "model_revision":revision,
        "decisions":decisions, "exclusions":exclusions,
        "policy":"Target misses retained and reported; no outcome-based selection; no Vietnamese human reviewer"}
    if review_mode == "ai":
        evidence_path = ROOT / "manifests/paraphrase-ai-review.json"
        manifest.update(status="ai-cross-reviewed; no human validation", review_type="ai_cross_review",
                        human_validated=False, evidence_class="exploratory supporting evidence",
                        review_evidence_sha256=hashlib.sha256(evidence_path.read_bytes()).hexdigest(),
                        review_provenance=ai_provenance,
                        policy="Paired en/ko eligible IDs only; target misses retained; no outcome-based selection")
        manifest["exclusions"] = ai_provenance["exclusions"]
    if strict_revision:
        manifest.update(revision=strict_revision, review_type="human",
                        human_validated=True,
                        evidence_class="revised exploratory experiment; explicit human review",
                        revision_policy_sha256=hashlib.sha256(revised_policy.read_bytes()).hexdigest(),
                        policy="Hard question-token ranges and serialized short<original<long; paired en/ko; no outcome-based selection")
    if correction_receipt(ROOT):
        manifest['source_corrections_sha256']=correction_receipt(ROOT)
        manifest['source_correction_scope']='Paraphrase baseline, short and long only; canonical benchmark unchanged'
    review_receipt=ROOT/'manifests/paraphrase-human-review-status.json'
    if review_receipt.exists():
        manifest['human_review_receipt_sha256']=hashlib.sha256(review_receipt.read_bytes()).hexdigest()
    freeze_json(ROOT / "manifests/paraphrase-approved.json", manifest)
    frame = pd.DataFrame(records)
    path = ROOT / f"manifests/prompts-{model.split('/')[-1]}-paraphrase.parquet"
    if path.exists() and pd.read_parquet(path).token_hash.tolist() != frame.token_hash.tolist():
        raise ValueError("Frozen approved paraphrases changed")
    if not path.exists():
        atomic_parquet(path, frame)
    if review_mode == "ai":
        selected=set(splits["paraphrase"])
        retained={r["sample_id"] for r in decisions}
        composition=pd.read_parquet(ROOT/"data/aligned.parquet")
        composition=composition[composition.sample_id.isin(selected)&composition.language.eq("en")].copy()
        composition["retained"]=composition.sample_id.isin(retained)
        composition.groupby("subject").agg(selected_ids=("sample_id","size"),retained_ids=("retained","sum")).assign(
            excluded_ids=lambda f:f.selected_ids-f.retained_ids).to_csv(ROOT/"results/tables/paraphrase-review-subject-counts.csv")
        final=pd.DataFrame(ai_provenance["final_decisions"])
        final.groupby(["language","exclusion_code"],dropna=False).size().rename("N_rows").to_csv(ROOT/"results/tables/paraphrase-review-language-decisions.csv")
    frame.groupby(["language", "condition"]).agg(N=("sample_id", "size"), actual_ratio=("question_token_ratio", "mean"),
                                                  target_met_rate=("target_met", "mean")).to_csv(ROOT / "results/tables/paraphrase-target-attainment.csv")
    print("Frozen reviewed prompts:", len(frame), "review mode:", review_mode, flush=True)


def validate_frozen_paraphrase(model):
    """Revalidate approval, exact reviewed text and frozen prompt identity before use."""
    approval_path = ROOT / "manifests/paraphrase-approved.json"
    if not approval_path.exists():
        raise RuntimeError("Paraphrase approval manifest absent")
    approval = load_json(approval_path)
    from .paraphrase_sources import effective_sources,correction_receipt
    if approval.get('source_corrections_sha256')!=correction_receipt(ROOT):
        raise ValueError('Frozen paraphrase source correction evidence changed')
    if approval.get('human_review_receipt_sha256'):
        receipt=ROOT/'manifests/paraphrase-human-review-status.json'
        if not receipt.exists() or hashlib.sha256(receipt.read_bytes()).hexdigest()!=approval['human_review_receipt_sha256']:
            raise ValueError('Frozen final human review receipt changed')
    revised_policy = ROOT / "configs/paraphrase-revision.frozen.json"
    if revised_policy.exists():
        from .paraphrase_constraints import REVISION
        if (approval.get("revision") != REVISION or approval.get("review_type") != "human"
                or approval.get("revision_policy_sha256") != hashlib.sha256(revised_policy.read_bytes()).hexdigest()):
            raise ValueError("Revised 3B approval/policy mismatch")
    if approval.get("review_type") == "ai_cross_review":
        from .ai_review import load_validated_ai_review
        rows, provenance = load_validated_ai_review(root=ROOT)
        evidence = ROOT / "manifests/paraphrase-ai-review.json"
        if hashlib.sha256(evidence.read_bytes()).hexdigest() != approval.get("review_evidence_sha256"):
            raise ValueError("Frozen paraphrase review evidence changed")
        if approval.get("status") != "ai-cross-reviewed; no human validation" or approval.get("human_validated") is not False:
            raise ValueError("AI review provenance misrepresented")
        if approval.get("review_provenance") != provenance or approval.get("exclusions") != provenance["exclusions"]:
            raise ValueError("AI approval provenance/exclusions differ from validated evidence")
        fields = ["sample_id", "language", "original", "options_json", "gold_answer", "short_variant", "long_variant"]
        current = sorted(({k:r[k] for k in fields} for r in rows), key=lambda r:(r["sample_id"],r["language"]))
        frozen = sorted(({k:r[k] for k in fields} for r in approval["decisions"]), key=lambda r:(r["sample_id"],r["language"]))
        if current != frozen:
            raise ValueError("Frozen paraphrase text differs from reviewed evidence")
    else:
        if approval.get("status") != "human-approved complete worklist":
            raise ValueError("Unsupported paraphrase approval source")
        review=pd.read_csv(ROOT/"manifests/paraphrase_review.csv",keep_default_na=False)
        ids=load_json(ROOT/"manifests/splits.json")["paraphrase"]
        keys={(sid,lang) for sid in ids for lang in ["en","ko"]}
        if review.duplicated(["sample_id","language"]).any() or set(zip(review.sample_id,review.language))!=keys:
            raise ValueError("Human review coverage changed")
        current_decisions=[]
        for r in review.to_dict("records"):
            ok=boolean_review(r["approved"])
            if not str(r["reviewer"]).strip():
                raise ValueError("Named human reviewer missing")
            if ok:
                if not boolean_review(r["semantic_equivalence"]) or not boolean_review(r["answer_preserved"]) or boolean_review(r["hint_added"]):
                    raise ValueError("Human approval conflicts with review findings")
                current_decisions.append(r)
            elif not str(r["reason"]).strip() or r["reason"] in SYSTEM_REVIEW_REASONS:
                raise ValueError("Human exclusion reason missing")
        sort=lambda r:(r["sample_id"],r["language"])
        if sorted(current_decisions,key=sort)!=sorted(approval["decisions"],key=sort):
            raise ValueError("Frozen human approval differs from explicit CSV decisions")
    tok, revision = tokenizer_for(model)
    if revision != approval["model_revision"]:
        raise ValueError("Paraphrase model revision changed")
    aligned = effective_sources(ROOT).set_index(["sample_id", "language"])
    expected = []
    for r in approval["decisions"]:
        original = aligned.loc[(r["sample_id"], r["language"])].to_dict()
        original.update(sample_id=r["sample_id"], language=r["language"])
        validate_review_original(r, original)
        if revised_policy.exists():
            from .paraphrase_constraints import require_pair
            require_pair(tok, original, r["short_variant"], r["long_variant"])
        for variant in [None, "short", "long"]:
            expected.append(prompt_record(tok, original, revision, model,
                condition="original" if variant is None else "paraphrase_"+variant,
                question=None if variant is None else r[variant+"_variant"]))
    frame = pd.read_parquet(ROOT / f"manifests/prompts-{model.split('/')[-1]}-paraphrase.parquet")
    fields = ["sample_id", "language", "condition", "template_id", "prompt_hash", "token_hash", "model_revision", "dataset_revision",
              "subject", "answer", "model", "tokenizer_revision", "protocol_version", "input_tokens", "question_tokens",
              "question_options_tokens", "template_overhead_tokens", "context_text", "prompt_text"]
    if correction_receipt(ROOT):
        fields.append('source_correction_hash')
    sort = ["sample_id", "language", "condition"]
    actual = frame[fields].sort_values(sort).reset_index(drop=True)
    wanted = pd.DataFrame(expected)[fields].sort_values(sort).reset_index(drop=True)
    if not actual.equals(wanted):
        raise ValueError("Frozen paraphrase prompt identity differs from approved text")
    expected_by_key = {(r["sample_id"],r["language"],r["condition"]):r for r in expected}
    for r in frame.to_dict("records"):
        target = expected_by_key[(r["sample_id"],r["language"],r["condition"])]
        if list(r["input_ids"]) != target["input_ids"] or list(r["candidate_ids"]) != target["candidate_ids"]:
            raise ValueError("Frozen paraphrase input/candidate token IDs changed")
    return approval
