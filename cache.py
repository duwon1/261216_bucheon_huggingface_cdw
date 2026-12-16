"""모델 응답을 파일로 저장해 같은 입력을 다시 호출하지 않는다 (비용 0).

입력 원본은 저장하지 않는다. 파일 이름은 입력의 해시이고, 내용은 모델의 판정 결과(글은 짧은 인용 포함)다.
"""
import hashlib
import json
import time
from pathlib import Path

import config

DIR = Path(__file__).parent / "cache"


def key(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        b = p if isinstance(p, bytes) else str(p).encode("utf-8")
        h.update(len(b).to_bytes(8, "big") + b)
    return h.hexdigest()


def get(k: str):
    try:
        saved = json.loads((DIR / f"{k}.json").read_text(encoding="utf-8"))
        if time.time() - saved["t"] > config.CACHE_TTL_HOURS * 3600:
            return None
        return saved["v"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def put(k: str, value) -> None:
    try:
        DIR.mkdir(exist_ok=True)
        (DIR / f"{k}.json").write_text(json.dumps({"t": time.time(), "v": value}, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass        # 저장하지 못해도 판별은 계속된다
