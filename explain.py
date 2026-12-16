"""판정 이유 설명. 이미 나온 결과(모델 점수, 파일 흔적, 글의 구간·근거)를 사람이 읽기 쉽게 정리한다.

모델을 더 부르지 않는다. 판정을 바꾸지도 않는다. 판정은 verdict.py 의 규칙이 이미 끝냈고, 여기서는 '왜' 만 말한다.
"""
import config
import verdict


def score_text(score: float) -> str:
    """낮은 점수의 차이는 의미가 적어 '25점 미만'으로만, 아주 높은 점수는 확정처럼 읽히지 않게 '99점 이상'으로 보여 준다."""
    if score < config.HUMAN_LINE:
        return f"{config.HUMAN_LINE * 100:.0f}점 미만"
    return "99점 이상" if score >= 0.99 else f"{score * 100:.0f}점"


def _name(model: str) -> str:
    return model.split("/")[-1]


def _model_reasons(votes: list[dict]) -> tuple[list[str], list[str]]:
    """모델별 점수를 한 줄씩으로 묶어 AI 쪽 / 사람 쪽에 넣는다. 애매한 점수는 어느 쪽에도 넣지 않는다."""
    ai = [f"{_name(v['model'])} {score_text(v['ai'])}" for v in votes if v["ai"] >= config.AI_LINE]
    human = [f"{_name(v['model'])} {score_text(v['ai'])}" for v in votes if v["ai"] <= config.HUMAN_LINE]
    return ([f"AI 쪽으로 본 모델: {' · '.join(ai)}"] if ai else [], [f"사람 쪽으로 본 모델: {' · '.join(human)}"] if human else [])


def _unique(items: list[str], limit: int = 5) -> list[str]:
    seen, out = set(), []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out[:limit]


def for_image(r: dict) -> dict:
    """{'summary', 'ai': [...], 'human': [...], 'notes': [...]}"""
    ai, human = _model_reasons(r["votes"])
    by_trace = any(t["side"] == "ai" for t in r["traces"])
    for t in r["traces"]:
        if t["side"] == "ai":
            ai.insert(0, t["text"])
        elif t["side"] == "camera":
            human.append(t["text"])

    notes = []
    if r["verdict"] == verdict.AI and not by_trace:
        notes.append("모델의 추정일 뿐이에요. 시험에서 배경이 흐린 실제 사진을 AI로 본 경우가 있었어요.")
    if r["verdict"] == verdict.HUMAN:
        notes.append("AI 흔적이 적다는 뜻이지 진짜 사진이라는 증거는 아니에요. 다듬거나 압축한 AI 이미지는 놓칠 수 있어요.")
    if r["verdict"] == verdict.HOLD:
        notes.append("점수가 애매하거나 모델끼리 의견이 갈리면 억지로 고르지 않고 판단을 보류해요.")
    if r.get("small"):
        notes.append("이미지가 작아서 신뢰도가 낮아요.")
    if not any(t["side"] in ("ai", "camera") for t in r["traces"]):
        notes.append("파일에 남은 흔적이 없어요. 메신저나 SNS를 거치면 지워지니, 흔적이 없다는 것만으로는 판단하지 않았어요.")
    if r["errors"]:
        notes.append(f"응답하지 못한 모델이 {len(r['errors'])}개 있어서 나머지 모델 의견만으로 판정했어요.")

    n = len(r["votes"])
    if by_trace:
        summary = "파일에 생성 도구가 남긴 흔적이 있어서 AI가 만든 이미지로 봤어요. 모델 추정보다 강한 근거예요."
    elif r["verdict"] == verdict.AI:
        summary = f"판별 모델 {n}개의 평균이 {score_text(r['score'])}이고 의견이 일치해서 AI가 만들었을 가능성이 높다고 봤어요."
    elif r["verdict"] == verdict.HUMAN:
        summary = f"판별 모델 {n}개의 평균이 {score_text(r['score'])}이고 의견이 일치해서 AI 생성 흔적이 적다고 봤어요."
    else:
        summary = r["reason"]
    return {"summary": summary, "ai": _unique(ai), "human": _unique(human), "notes": notes}


def for_text(r: dict) -> dict:
    ai, human = _model_reasons(r["votes"])
    for v in r["votes"]:
        for s in v.get("signals", []):
            line = f"“{s['quote']}” — {s['reason']}"
            (ai if s["side"] == "ai" else human).append(line)

    sections = r.get("sections", [])
    if len(sections) > 1:
        high = [f"구간 {i}({score_text(s['ai'])})" for i, s in enumerate(sections, 1) if s["ai"] is not None and s["ai"] >= config.SECTION_AI]
        low = [f"구간 {i}({score_text(s['ai'])})" for i, s in enumerate(sections, 1) if s["ai"] is not None and s["ai"] <= config.SECTION_HUMAN]
        if high:
            ai.append("AI로 의심된 구간: " + " · ".join(high))
        if low:
            human.append("사람 쪽으로 본 구간: " + " · ".join(low))

    stats = r.get("stats") or {}
    if stats.get("sentences", 0) >= 4:         # 문장 수가 적으면 수치가 의미 없다
        if stats["variation"] >= 0.6:
            human.append(f"[참고] 문장 길이가 들쭉날쭉해요. 사람 글에서 흔한 모습이에요")
        elif stats["variation"] <= 0.3:
            ai.append(f"[참고] 문장 길이가 비슷비슷해요. AI 글에서 흔한 모습이에요")

    notes = ["문체만 보고 한 추정이에요. 사람이 다듬은 AI 글은 놓치고, 법률·공문서처럼 원래 딱딱한 글은 구별하기 어려워요."]
    if r["verdict"] == verdict.HOLD:
        notes.append("점수가 애매하거나 모델끼리 의견이 갈리면 억지로 고르지 않고 판단을 보류해요.")
    if r.get("short"):
        notes.append("글이 짧을수록 정확도가 떨어져요.")
    if r.get("cut"):
        notes.append("글이 길어 앞부분만 분석했어요.")
    if r["errors"]:
        notes.append(f"응답하지 못한 모델이 {len(r['errors'])}개 있어서 나머지 모델 의견만으로 판정했어요.")

    n = len(r["votes"])
    if r["verdict"] == verdict.MIXED:
        summary = "구간마다 점수가 크게 달라서, AI가 쓴 것 같은 부분과 사람이 쓴 것 같은 부분이 섞여 있다고 봤어요."
    elif r["verdict"] == verdict.AI:
        summary = f"심사 모델 {n}개의 평균이 {score_text(r['score'])}이고 의견이 일치해서 AI가 쓴 글일 가능성이 높다고 봤어요."
    elif r["verdict"] == verdict.HUMAN:
        summary = f"심사 모델 {n}개의 평균이 {score_text(r['score'])}이고 의견이 일치해서 AI가 쓴 흔적이 적다고 봤어요."
    else:
        summary = r["reason"]
    return {"summary": summary, "ai": _unique(ai, 5), "human": _unique(human, 5), "notes": notes}
