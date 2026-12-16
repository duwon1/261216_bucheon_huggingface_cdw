"""AI 판별기 화면 (Streamlit). 실행: streamlit run app.py"""
import html
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")     # config 가 모델 설정을 읽기 전에 불러온다

import streamlit as st

import config
import examples
import explain
import hf
import image_check
import text_check
import verdict

st.set_page_config(page_title="AI 판별기", page_icon="🔎", layout="centered")
side = st.sidebar.container()


SIZES = {"작게": 0.92, "보통": 1.02, "크게": 1.2, "아주 크게": 1.4}
SPACES = {"좁게": 1.55, "보통": 1.85, "넓게": 2.2}


def readable() -> str:
    """읽기 설정(글자 크기·줄 간격·굵기)을 인라인 스타일로 만든다. 한글은 단어 중간에서 줄을 바꾸지 않는다."""
    weight = 700 if st.session_state.get("view_bold") else 400
    return (f"word-break:keep-all;overflow-wrap:break-word;font-weight:{weight};"
            f"font-size:{SIZES[st.session_state.get('view_size', '보통')]}rem;"
            f"line-height:{SPACES[st.session_state.get('view_space', '보통')]}")


def render_sidebar() -> None:
    with side:
        with st.expander("🔤 보기 설정 (설명·구간 글)"):
            st.radio("글자 크기", list(SIZES), index=1, key="view_size", horizontal=True)
            st.radio("줄 간격", list(SPACES), index=1, key="view_space", horizontal=True)
            st.checkbox("글자 굵게", key="view_bold")
        st.subheader("🧮 이번 서버 실행의 사용량")
        log = hf.usage_log()
        real = [u for u in log if not u["cached"]]
        a, b = st.columns(2)
        a.metric("모델 호출", f"{len(real)}회")
        b.metric("저장된 결과 사용", f"{len(log) - len(real)}회")
        st.metric("LLM 토큰", f"{sum(u['tokens'] for u in real):,}")
        st.caption("같은 이미지나 글은 저장된 결과를 써서 다시 호출하지 않아요.")
        st.subheader("🤖 사용 모델")
        st.caption("투표 모델은 함께 판별해요. 한 모델이 실패하면 남은 모델의 의견만으로 판정하고, 그러면 ‘판단 보류’가 나올 수 있어요.")
        for title, models in (("이미지 판별", config.IMAGE_MODELS), ("글 심사", config.TEXT_MODELS),
                              ("이미지 설명", config.EXPLAIN_MODELS)):
            st.markdown(f"**{title}**  \n" + "  \n".join(f"`{m}`" for m in models))


def show_failure(e: Exception) -> None:
    """오류 종류마다 사용자가 할 일을 알려 준다."""
    if isinstance(e, hf.AuthError):
        st.error(f"🔑 {e}")
    elif isinstance(e, hf.AllModelsFailed):
        if "credits" in e.kinds:
            st.error("💳 허깅페이스 크레딧을 모두 썼어요(402). 크레딧이 다시 채워진 뒤 이용해 주세요.")
        elif "rate_limit" in e.kinds:
            st.error("⏳ 사용 한도를 넘었어요(429). 잠시 기다렸다가 다시 시도해 주세요.")
        else:
            st.error("모든 모델이 응답하지 못했어요. 잠시 뒤 다시 시도해 주세요.")
        st.caption(str(e))
    else:
        st.warning(str(e))


ICONS = {verdict.AI: "🤖", verdict.HUMAN: "🙂", verdict.HOLD: "⚖️", verdict.MIXED: "🧩"}


score_text = explain.score_text


def _why_item(x: str) -> str:
    """이유 한 줄. 글에서 따온 문장은 짧게 자르고 옅은 바탕에 두며, 이유는 다음 줄에 보통 굵기로 보여 준다."""
    if x.startswith("“") and "” — " in x:
        quote, reason = x[1:].split("” — ", 1)
        quote = quote if len(quote) <= 40 else quote[:40] + "…"
        return (f'<li style="margin-bottom:1.1rem"><span style="background:rgba(128,128,128,.22);padding:.15rem .5rem;'
                f'border-radius:4px;font-weight:500">“{html.escape(quote)}”</span>'
                f'<div style="margin-top:.45rem">{html.escape(reason)}</div></li>')
    return f'<li style="margin-bottom:1.1rem">{html.escape(x)}</li>'


def _why_card(title: str, items: list[str], rgb: str) -> str:
    body = ("<ul style='margin:.9rem 0 0;padding-left:1.4rem'>" + "".join(_why_item(x) for x in items) + "</ul>"
            if items else "<div style='margin-top:.6rem;opacity:.6'>해당하는 근거를 찾지 못했어요.</div>")
    return (f'<div style="border-left:5px solid rgb({rgb});background:rgba({rgb},.12);padding:1.1rem 1.3rem .3rem;'
            f'margin:1rem 0;border-radius:6px;{readable()}"><b style="font-size:1.12em;font-weight:700">{title}</b>{body}</div>')


def show_why(w: dict) -> None:
    """판정 이유: 요약 → AI라고 본 이유 → 사람이 만든 것으로 본 이유 → (접어 둔) 알아 둘 점."""
    st.subheader("🧐 왜 이렇게 판정했나요?")
    st.info(w["summary"])
    st.html(_why_card("🤖 AI라고 본 이유", w["ai"], "255,150,0") + _why_card("🙂 사람이 만든 것으로 본 이유", w["human"], "0,170,100"))
    if w["notes"]:
        with st.expander("⚠️ 알아 둘 점"):
            for x in w["notes"]:
                st.markdown(f"- {plain(x)}")


def report(r: dict, kind: str) -> str:
    """내려받을 결과 보고서. 원문은 넣지 않는다."""
    why = explain.for_image(r) if kind == "이미지" else explain.for_text(r)
    lines = [f"# AI 판별 결과 ({kind})", "", f"- 판정: {r['verdict']}", f"- 평균 AI 점수: {score_text(r['score'])}",
             f"- 신뢰도: {r['confidence']}", "", "## 왜 이렇게 판정했나요?", why["summary"], "",
             "### AI라고 본 이유"] + [f"- {x}" for x in why["ai"] or ["해당하는 근거를 찾지 못했어요."]] + [
             "", "### 사람이 만든 것으로 본 이유"] + [f"- {x}" for x in why["human"] or ["해당하는 근거를 찾지 못했어요."]] + [
             "", "### 알아 둘 점"] + [f"- {x}" for x in why["notes"]] + ["", "## 모델별 점수"]
    lines += [f"- {v['model']}: {score_text(v['ai'])}" for v in r["votes"]]
    if r.get("traces"):
        lines += ["", "## 파일에 남은 흔적"] + [f"- {t['text']}" for t in r["traces"]]
    if len(r.get("sections", [])) > 1:
        lines += ["", "## 구간별 점수"] + [f"- 구간 {i}: " + ("의견 갈림" if s["ai"] is None else f"{s['ai'] * 100:.0f}점")
                                       for i, s in enumerate(r["sections"], 1)]
    return "\n".join(lines + ["", "> 점수는 통계적 추정이며 증거가 아닙니다. 이 결과만으로 사람을 단정하거나 불이익을 주지 마세요."])


def show_sections(sections: list[dict]) -> None:
    """원문을 구간별로 칠해 보여 준다. 색만으로 구분하지 않게 이름표도 붙인다."""
    parts = []
    for i, s in enumerate(sections, 1):
        if s["ai"] is None:
            color, name = "128,128,128", "의견 갈림"
        elif s["ai"] >= config.SECTION_AI:
            color, name = "255,150,0", f"AI 의심 {s['ai'] * 100:.0f}점"
        elif s["ai"] <= config.SECTION_HUMAN:
            color, name = "0,170,100", "사람 쪽"
        else:
            color, name = "128,128,128", "애매함"
        parts.append(f'<div style="background:rgba({color},.16);border-left:4px solid rgb({color});padding:.9rem 1.1rem;'
                     f'margin-bottom:.8rem;border-radius:4px;{readable()}"><small><b>구간 {i} · {name}</b></small><br>'
                     f'{html.escape(s["text"].strip()).replace(chr(10), "<br>")}</div>')
    st.markdown("**구간별 결과**")
    st.html("".join(parts))


def show_verdict(r: dict, what: str) -> None:
    box = {verdict.AI: st.error, verdict.HUMAN: st.success}.get(r["verdict"], st.warning)
    icon = ICONS[r["verdict"]]
    box(f"### {icon} {r['verdict']}\n{r['reason']}")
    a, b, c = st.columns(3)
    a.metric("평균 AI 점수", score_text(r["score"]))
    b.metric("신뢰도", r["confidence"], help="의견을 낸 모델 수, 의견 일치, 입력 크기로 정한 단계예요. 정답 확률이 아니에요.")
    c.metric("의견 차이", f"{r['spread'] * 100:.0f}점")
    st.markdown("**모델별 점수** (100에 가까울수록 AI 쪽)")
    for v in r["votes"]:
        st.progress(v["ai"], text=f"{v['model'].split('/')[-1]} · {score_text(v['ai'])}")
    if r["errors"]:
        st.caption("응답하지 못한 모델: " + " / ".join(str(e) for e in r["errors"]))
    st.caption(f"⚠️ 점수는 통계적 추정이지 증거가 아니에요. 이 결과만으로 {what} 만든 사람을 단정하거나 불이익을 주지 마세요.")


def image_tab() -> None:
    up = st.file_uploader(f"이미지 1장 (JPG·PNG·WEBP, {config.MAX_UPLOAD_MB}MB 이하)", type=["jpg", "jpeg", "png", "webp"])
    if up:
        data, image_id = up.getvalue(), up.file_id
    elif st.toggle("예시 이미지로 해 보기 (AI로 만든 카페 사진)", key="example_image"):
        data, image_id = examples.IMAGE.read_bytes(), "example"
    else:
        st.session_state.pop("image", None)
        return
    try:
        st.image(data, width=320)
    except Exception:       # 깨진 파일은 판별 버튼을 눌렀을 때 이유를 알려 준다
        st.caption("미리 보기를 만들 수 없는 파일이에요.")
    if st.button("🔎 이미지 판별하기", type="primary", key="btn_image"):
        st.session_state.pop("image", None)
        try:
            with st.spinner("판별 모델들이 보고 있어요… (처음엔 모델을 깨우느라 느릴 수 있어요)"):
                st.session_state["image"] = {"id": image_id, "result": image_check.check(data)}
        except (image_check.ImageError, hf.AuthError, hf.AllModelsFailed) as e:
            show_failure(e)
    saved = st.session_state.get("image")
    if not saved or saved["id"] != image_id:
        return
    r = saved["result"]
    show_verdict(r, "이미지를")
    show_why(explain.for_image(r))
    if r["small"]:
        st.info(f"이미지가 작아(긴 변 {config.IMAGE_SMALL_SIDE}px 미만) 신뢰도가 낮아요. 가능하면 원본 파일로 확인해 보세요.")
    st.markdown("**파일에 남은 흔적**")
    for t in r["traces"]:
        st.markdown(f"- {({'ai': '🤖', 'camera': '📷'}).get(t['side'], 'ℹ️')} {t['text']}")

    if st.button("👀 눈으로 확인할 부분 보기", key="btn_explain", help="비전 모델을 1번 더 호출해요"):
        try:
            with st.spinner("이미지를 살펴보는 중…"):
                saved["points"] = image_check.explain(data)
        except (image_check.ImageError, hf.AuthError, hf.AllModelsFailed) as e:
            show_failure(e)
    if "points" in saved:
        if saved["points"]:
            for p in saved["points"]:
                st.markdown("- **{}**: {}".format(*(plain(p[k]) for k in ("where", "what"))))
        else:
            st.write("특별히 어색한 부분을 찾지 못했어요.")
        st.caption("직접 확대해서 확인해 보라는 안내이고, 위 판정에는 쓰지 않아요.")
    st.download_button("📄 결과 내려받기", report(r, "이미지"), "ai-check-image.md", "text/markdown", key="dl_image")


def plain(s: str) -> str:
    """모델이나 사용자의 글이 마크다운(링크·이미지)으로 해석되지 않게 한다."""
    for ch in "\\`*_[]<>#|$~!":
        s = s.replace(ch, "\\" + ch)
    return s


def text_tab() -> None:
    text = st.text_area("판별할 글", height=220, key="text_input",
                        placeholder=f"글을 붙여 넣어 주세요. ({config.TEXT_MIN}자 이상, 앞에서부터 {config.TEXT_MAX:,}자까지 분석)")
    st.caption(f"{len(text.strip()):,}자")
    go, example = st.columns([1, 2])
    example.button("예시 글 넣기 (옛 소설 + AI 글)", key="btn_example",
                   on_click=lambda: st.session_state.update(text_input=examples.MIXED))
    if go.button("🔎 글 판별하기", type="primary", key="btn_text"):
        st.session_state.pop("text", None)
        try:
            with st.spinner("서로 다른 모델이 글을 읽고 있어요…"):
                st.session_state["text"] = {"id": text, "result": text_check.check(text)}
        except (text_check.TextError, hf.AuthError, hf.AllModelsFailed) as e:
            show_failure(e)
    saved = st.session_state.get("text")
    if not saved or saved["id"] != text:
        return
    r = saved["result"]
    show_verdict(r, "글을")
    show_why(explain.for_text(r))
    if r["short"]:
        st.info(f"글이 {config.TEXT_SHORT}자보다 짧아 신뢰도가 낮아요. 더 긴 글로 확인해 보세요.")
    if r["cut"]:
        st.info(f"글이 길어 앞 {config.TEXT_MAX:,}자만 분석했어요.")
    if len(r["sections"]) > 1:
        show_sections(r["sections"])
    signals = [(v["model"], s) for v in r["votes"] for s in v["signals"]]
    if signals:
        st.markdown("**모델이 주목한 부분**")
        for model, s in signals:
            st.markdown(f"- {'🤖' if s['side'] == 'ai' else '🙂'} “{plain(s['quote'])}”: {plain(s['reason'])} "
                        f"({model.split('/')[-1]})")
    s = r["stats"]
    st.caption(f"참고 수치(판정에는 쓰지 않음): 문장 {s['sentences']}개 · 평균 {s['mean_length']}자 · 문장 길이 변화 {s['variation']}")
    st.download_button("📄 결과 내려받기", report(r, "글"), "ai-check-text.md", "text/markdown", key="dl_text")


st.title("🔎 AI 판별기")
st.write("이미지나 글이 AI로 만들어졌는지, **여러 허깅페이스 모델의 의견을 모아** 알려 드려요. 의견이 갈리면 억지로 고르지 않고 ‘판단 보류’라고 말해요.")

if not os.getenv("HF_TOKEN", "").strip():
    st.error("🔑 HF_TOKEN 이 없어요. `.env.example` 을 `.env` 로 복사하고 허깅페이스 토큰을 넣은 뒤 다시 실행해 주세요.")
    st.stop()

tab_image, tab_text = st.tabs(["🖼️ 이미지", "📝 글"])
with tab_image:
    image_tab()
with tab_text:
    text_tab()
st.divider()
st.caption("🔒 올린 이미지와 글은 판별을 위해 허깅페이스로 전송돼요. 이 앱은 원본을 저장하지 않고, 판별 결과(인용한 문장 일부 포함)만 보관해요. 민감한 개인정보는 넣지 마세요.")
render_sidebar()
