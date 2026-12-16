"""여러 모델의 AI 확률을 하나의 판정으로 합친다. 판정은 모델이 아니라 이 코드의 고정 규칙이 한다.

의견이 갈리거나 근거가 모자라면 억지로 고르지 않고 '판단 보류'로 둔다.
"""
import config

AI, HUMAN, HOLD, MIXED = "AI 생성 가능성 높음", "AI 흔적이 적음", "판단 보류", "일부 구간이 AI로 의심됨"


def combine(votes: list[dict], ai_line: float = config.AI_LINE) -> dict:
    """votes: [{'model', 'ai'}] → {'verdict', 'score', 'spread', 'reason'}"""
    scores = [v["ai"] for v in votes]
    score = sum(scores) / len(scores)
    spread = max(scores) - min(scores)
    if len(scores) < config.MIN_VOTES:
        verdict, reason = HOLD, "응답한 모델이 1개뿐이라 판정하지 않았어요."
    elif spread > config.MAX_SPREAD:
        ai_side = sum(s >= 0.5 for s in scores)
        verdict, reason = HOLD, f"모델끼리 의견이 크게 갈렸어요. {len(scores)}개 중 {ai_side}개가 AI 쪽이에요."
    elif score >= ai_line:
        verdict, reason = AI, "모델들이 공통으로 AI 생성 쪽이라고 봤어요."
    elif score <= config.HUMAN_LINE:
        verdict, reason = HUMAN, "모델들이 공통으로 AI 생성 흔적이 적다고 봤어요."
    else:
        verdict, reason = HOLD, "AI 확률이 중간이라 어느 쪽이라고 말하기 어려워요."
    return {"verdict": verdict, "score": score, "spread": spread, "reason": reason}


def combine_sections(votes: list[dict], count: int) -> list[float | None]:
    """구간마다 모델 점수의 평균. 두 모델 이상이 답하지 않았거나 의견이 크게 갈린 구간은 None."""
    out = []
    for i in range(1, count + 1):
        s = [v["sections"][str(i)] for v in votes if str(i) in v.get("sections", {})]
        ok = len(s) >= config.MIN_VOTES and max(s) - min(s) <= config.MAX_SPREAD
        out.append(sum(s) / len(s) if ok else None)
    return out


def is_mixed(sections: list[float | None]) -> bool:
    """AI 같은 구간과 사람 같은 구간이 함께 있는가."""
    known = [s for s in sections if s is not None]
    return any(s >= config.SECTION_AI for s in known) and any(s <= config.SECTION_HUMAN for s in known)


def confidence(result: dict, votes: list[dict], *, short: bool = False, specialist: bool = True) -> str:
    """판정의 신뢰도 (통계로 보정한 값이 아니라 의견 수·일치도로 정한 단계)."""
    if result["verdict"] == HOLD or short:
        return "낮음"
    extreme = result["score"] >= 0.9 or result["score"] <= 0.1
    if specialist and len(votes) >= 3 and result["spread"] <= 0.2 and extreme:
        return "높음"
    return "보통"
