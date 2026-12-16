"""설정 모음. 모델은 .env 로 바꿀 수 있다 (쉼표로 여러 개, 앞에서부터 사용하고 실패하면 다음 모델)."""
import os


def _models(env_name: str, default: list[str]) -> list[str]:
    return [m.strip() for m in os.getenv(env_name, "").split(",") if m.strip()] or default


# 이미지: AI 이미지 판별 전용 모델 2개가 동시에 투표한다.
# 판별 모델 5개를 정답 있는 12장으로 시험해 정답이 가장 많았던 2개만 남겼다 (11/12, 10/12). 나머지는 6/12 이하였다.
IMAGE_MODELS = _models("HF_IMAGE_MODELS", [
    "haywoodsloan/ai-image-detector-deploy",
    "Ateeqq/ai-vs-human-image-detector",
])
IMAGE_VOTERS = 2

# 글: 서로 다른 계열의 LLM 2개가 동시에 심사한다.
# 후보 5개를 정답 있는 글 7개로 시험해 정답이 가장 많고 사람 글을 AI 로 오판하지 않은 2개만 남겼다 (각 6/7).
TEXT_MODELS = _models("HF_TEXT_MODELS", [
    "google/gemma-4-31B-it",
    "zai-org/GLM-5.3",
])
TEXT_VOTERS = 2

# 이미지에서 눈으로 확인할 부분을 설명하는 비전 모델 (사용자가 버튼을 눌렀을 때만 호출)
EXPLAIN_MODELS = _models("HF_EXPLAIN_MODELS", [
    "google/gemma-4-31B-it",
    "google/gemma-4-26B-A4B-it",
])

# 판정 기준 (AI 확률의 평균)
AI_LINE = 0.75          # 이상이면 'AI 생성 가능성 높음'
HUMAN_LINE = 0.25       # 이하면 'AI 흔적이 적음'
MAX_SPREAD = 0.50       # 모델 의견 차이가 이보다 크면 '판단 보류'
MIN_VOTES = 2           # 의견이 이보다 적으면 '판단 보류'
SECTION_AI = 0.75       # 글의 구간을 'AI 의심'으로 칠하는 기준
SECTION_HUMAN = 0.40    # 글의 일부 구간만 AI 같다고 말하려면, 이 값 이하인 구간도 있어야 한다

# 입력 제한과 토큰 절약
IMAGE_MAX_SIDE = 1024
IMAGE_SMALL_SIDE = 512  # 긴 변이 이보다 작으면 신뢰도가 낮다고 알린다
EXPLAIN_MAX_SIDE = 768
MAX_UPLOAD_MB = 30
TEXT_MIN = 100          # 이보다 짧으면 판별하지 않는다
TEXT_SHORT = 300        # 이보다 짧으면 신뢰도가 낮다고 알린다
TEXT_MAX = 10000        # 앞에서부터 이만큼만 보낸다
SECTION_MIN = 80        # 이보다 짧은 문단은 옆 문단과 합친다
SECTION_SIZE = 400      # 긴 문단은 문장 경계에서 이 정도로 나눈다
SECTION_LIMIT = 20
TEXT_MAX_TOKENS = 1200
EXPLAIN_MAX_TOKENS = 500
REQUEST_TIMEOUT = 60
CACHE_TTL_HOURS = 24 * 7   # 같은 입력은 저장된 결과를 쓴다 (호출 0회)
