"""허깅페이스 Inference 호출 래퍼: 오류 구분, 예비 모델 투입, 결과 저장, 사용량 기록.

오류 원문은 화면이나 로그에 남기지 않고 '종류'만 다룬다 (토큰이나 입력 내용이 섞이지 않게).
"""
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import InferenceClient

import cache
import config

KIND_TEXT = {
    "rate_limit": "사용 한도 초과(429)", "credits": "크레딧 소진(402)", "forbidden": "모델 사용 권한 없음(403)",
    "bad_request": "요청 형식 오류", "not_found": "모델을 찾을 수 없음", "server": "서버 오류",
    "timeout": "시간 초과", "bad_format": "응답 형식 오류", "error": "알 수 없는 오류",
}


class AuthError(Exception):
    """HF_TOKEN 이 없거나 잘못됨 (다른 모델로 바꿔도 소용없다)."""


class ModelError(Exception):
    def __init__(self, model: str, kind: str):
        self.model, self.kind = model, kind
        super().__init__(f"{model.split('/')[-1]}: {KIND_TEXT.get(kind, kind)}")


class BadAnswer(ValueError):
    """모델이 쓸 수 없는 답을 줌. 이미 쓴 토큰도 사용량에 넣기 위해 함께 전달한다."""
    def __init__(self, message: str, tokens: int):
        self.tokens = tokens
        super().__init__(message)


class AllModelsFailed(Exception):
    def __init__(self, errors: list[ModelError]):
        self.errors = errors
        super().__init__(" / ".join(str(e) for e in errors))

    @property
    def kinds(self) -> set[str]:
        return {e.kind for e in self.errors}


# ---------- 사용량 ----------
_lock = threading.Lock()
_usage: list[dict] = []


def _record(stage: str, model: str, tokens: int, seconds: float, cached: bool) -> None:
    with _lock:
        _usage.append({"stage": stage, "model": model, "tokens": tokens, "seconds": round(seconds, 1), "cached": cached})


def usage_log() -> list[dict]:
    with _lock:
        return list(_usage)


# ---------- 오류 구분 ----------
def classify_error(e: Exception) -> str:
    status = getattr(getattr(e, "response", None), "status_code", None)
    by_status = {401: "auth", 402: "credits", 403: "forbidden", 404: "not_found", 400: "bad_request",
                 413: "bad_request", 422: "bad_request", 429: "rate_limit"}
    if status in by_status:
        return by_status[status]
    if isinstance(status, int) and status >= 500:
        return "server"
    if isinstance(e, TimeoutError) or "timeout" in type(e).__name__.lower():
        return "timeout"
    if isinstance(e, (ValueError, KeyError, TypeError)):
        return "bad_format"
    return "error"


def _make_client(model: str):
    return InferenceClient(model=model, token=os.environ["HF_TOKEN"], timeout=config.REQUEST_TIMEOUT)


def call(model: str, stage: str, cache_key: str, fn) -> dict:
    """fn(client) → (결과 dict, 토큰 수). 저장된 결과가 있으면 호출하지 않는다. 실패하면 ModelError."""
    saved = cache.get(cache_key)
    if saved is not None:
        _record(stage, model, 0, 0, True)
        return saved
    if not os.getenv("HF_TOKEN", "").strip():
        raise AuthError("HF_TOKEN 이 없어요. .env 파일을 확인해 주세요.")
    started = time.time()
    try:
        result, tokens = fn(_make_client(model))
    except Exception as e:
        kind = classify_error(e)
        _record(stage, model, getattr(e, "tokens", 0), time.time() - started, False)
        if kind == "auth":
            raise AuthError("HF_TOKEN 이 올바르지 않아요. 허깅페이스에서 토큰을 다시 확인해 주세요.") from None
        raise ModelError(model, kind) from None
    _record(stage, model, tokens, time.time() - started, False)
    cache.put(cache_key, result)
    return result


def panel(models: list[str], voters: int, ask) -> tuple[list[dict], list[ModelError]]:
    """앞의 voters 개 모델에 동시에 묻고, 실패한 자리는 예비 모델로 채운다. (의견들, 실패들)"""
    def run(m):
        try:
            return ask(m)
        except ModelError as e:
            return e

    with ThreadPoolExecutor(max(1, voters)) as ex:
        answers = list(ex.map(run, models[:voters]))
    for m in models[voters:]:
        if sum(isinstance(a, dict) for a in answers) >= voters:
            break
        answers.append(run(m))
    votes = [a for a in answers if isinstance(a, dict)]
    errors = [a for a in answers if isinstance(a, ModelError)]
    if not votes:
        raise AllModelsFailed(errors)
    return votes, errors


# ---------- 응답 해석 ----------
AI_LABELS = {"artificial", "ai", "fake", "ai-generated", "aigenerated", "generated", "chatgpt"}
HUMAN_LABELS = {"human", "hum", "real", "nature", "authentic"}


def ai_probability(labels) -> float:
    """모델마다 다른 이름표(artificial/human, ai/hum, FAKE/REAL …)를 'AI 확률' 하나로 통일한다."""
    for item in labels:
        name = str(item.label).strip().lower().replace("_", "-")
        if name in AI_LABELS:
            return min(1.0, max(0.0, float(item.score)))
        if name in HUMAN_LABELS:
            return min(1.0, max(0.0, 1 - float(item.score)))
    raise ValueError("모르는 이름표")


def chat_json(client, messages: list[dict], max_tokens: int) -> tuple[dict, int]:
    """JSON 답을 받는다. 추론 모델이 생각에 토큰을 다 써서 답이 비거나 잘리면 한도를 늘려 한 번만 더 시도한다."""
    used = 0
    for limit in (max_tokens, max_tokens * 3):
        r = client.chat_completion(messages=messages, max_tokens=limit, temperature=0)
        used += getattr(getattr(r, "usage", None), "total_tokens", 0) or 0
        try:
            return extract_json(r.choices[0].message.content or ""), used
        except ValueError:
            continue
    raise BadAnswer("JSON 답을 받지 못함", used)


def extract_json(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    start = text.find("{")
    if start < 0:
        raise ValueError("JSON 객체가 없음")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    return obj
