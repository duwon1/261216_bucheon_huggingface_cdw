"""가짜 모델로만 돌린다. 실제 호출도, 토큰도, 비용도 없다."""
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

from PIL import Image
from PIL.PngImagePlugin import PngInfo
from streamlit.testing.v1 import AppTest

import cache
import config
import examples
import explain
import hf
import image_check
import text_check
import verdict

KO = "오늘은 비가 와서 장화를 신고 시장에 다녀왔다. 두부 가게 아저씨가 덤을 주셨다. " * 5
EN = "The quick brown fox jumps over the lazy dog near the river bank today. " * 5


class HTTPError(Exception):
    def __init__(self, status):
        super().__init__("secret-token-in-message")
        self.response = NS(status_code=status)


def labels(ai, name="artificial"):
    return [NS(label=name, score=ai), NS(label="human", score=1 - ai)]


def chat(p=90, signals=(), raw=None):
    content = raw if raw is not None else json.dumps({"ai_probability": p, "signals": list(signals)})
    return NS(choices=[NS(message=NS(content=content))], usage=NS(total_tokens=100))


def png(**text):
    info = PngInfo()
    for k, v in text.items():
        info.add_text(k, v)
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "white").save(buf, "PNG", pnginfo=info)
    return buf.getvalue()


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.calls, self.replies = [], {}

        def client(model):
            def reply(*a, **k):
                self.calls.append(model)
                r = self.replies[model]
                r = r.pop(0) if isinstance(r, list) and r and not hasattr(r[0], "label") else r
                if isinstance(r, Exception):
                    raise r
                return r
            self.client = NS(image_classification=reply, text_classification=reply, chat_completion=reply, headers={})
            return self.client

        for p in (mock.patch.object(cache, "DIR", Path(tmp.name)), mock.patch.object(hf, "_make_client", client),
                  mock.patch.dict(os.environ, {"HF_TOKEN": "x"}), mock.patch.object(hf, "_usage", []),
                  mock.patch.object(config, "IMAGE_MODELS", ["a", "b", "c", "spare"]),
                  mock.patch.object(config, "IMAGE_VOTERS", 3),
                  mock.patch.object(config, "TEXT_MODELS", ["t1", "t2", "t3"]),
                  mock.patch.object(config, "EXPLAIN_MODELS", ["v1", "v2"])):
            p.start()
            self.addCleanup(p.stop)


class VerdictTests(unittest.TestCase):
    def v(self, *scores):
        return verdict.combine([{"model": "m", "ai": s} for s in scores])["verdict"]

    def test_rules(self):
        self.assertEqual(self.v(0.9, 0.8, 0.95), verdict.AI)
        self.assertEqual(self.v(0.1, 0.2), verdict.HUMAN)
        self.assertEqual(self.v(0.5, 0.6), verdict.HOLD)

    def test_disagreement_is_hold_even_if_mean_is_high(self):
        self.assertEqual(self.v(1.0, 1.0, 1.0, 0.3), verdict.HOLD)

    def test_single_vote_is_hold(self):
        self.assertEqual(self.v(0.99), verdict.HOLD)


class HfTests(Base):
    def test_labels_are_unified(self):
        for name in ("artificial", "ai", "FAKE", "ChatGPT"):
            self.assertAlmostEqual(hf.ai_probability([NS(label=name, score=0.9)]), 0.9)
        for name in ("human", "hum", "REAL"):
            self.assertAlmostEqual(hf.ai_probability([NS(label=name, score=0.9)]), 0.1)
        with self.assertRaises(ValueError):
            hf.ai_probability([NS(label="LABEL_0", score=1)])

    def test_error_kinds(self):
        for status, kind in {401: "auth", 402: "credits", 403: "forbidden", 404: "not_found", 429: "rate_limit", 503: "server"}.items():
            self.assertEqual(hf.classify_error(HTTPError(status)), kind)
        self.assertEqual(hf.classify_error(TimeoutError()), "timeout")

    def test_json_in_noise(self):
        self.assertEqual(hf.extract_json('<think>{x}</think>네: {"a": 1} 끝'), {"a": 1})


class ImageTests(Base):
    def test_vote_and_cache(self):
        self.replies = {m: labels(0.9) for m in "abc"}
        self.assertEqual(image_check.check(png())["verdict"], verdict.AI)
        self.assertEqual(self.client.headers["Content-Type"], "image/jpeg")     # 실제로 겪은 400 오류 방지
        image_check.check(png())
        self.assertEqual(len(self.calls), 3)            # 두 번째는 호출 0회

    def test_spare_fills_failed_seat_and_hides_raw_error(self):
        self.replies = {"a": HTTPError(429), "b": labels(0.1), "c": labels(0.1), "spare": labels(0.1)}
        r = image_check.check(png())
        self.assertEqual([v["model"] for v in r["votes"]], ["b", "c", "spare"])
        self.assertNotIn("secret", " ".join(str(e) for e in r["errors"]))

    def test_all_failed(self):
        self.replies = {m: HTTPError(402) for m in ("a", "b", "c", "spare")}
        with self.assertRaises(hf.AllModelsFailed) as c:
            image_check.check(png())
        self.assertEqual(c.exception.kinds, {"credits"})

    def test_bad_token_stops(self):
        self.replies = {m: HTTPError(401) for m in ("a", "b", "c", "spare")}
        with self.assertRaises(hf.AuthError):
            image_check.check(png())
        self.assertNotIn("spare", self.calls)

    def test_generator_trace_overrides_models(self):
        self.replies = {m: labels(0.1) for m in "abc"}
        self.assertEqual(image_check.check(png(parameters="a cat\nSteps: 20, Sampler: Euler"))["verdict"], verdict.AI)

    def test_gps_is_not_sent(self):
        img, exif = Image.new("RGB", (32, 32)), Image.Exif()
        exif[0x010F], exif[0x0110] = "Apple", "iPhone"
        buf = io.BytesIO()
        img.save(buf, "JPEG", exif=exif)
        opened = image_check._open(buf.getvalue())
        self.assertEqual(image_check.find_traces(buf.getvalue(), opened)[0]["side"], "camera")
        self.assertEqual(len(Image.open(io.BytesIO(image_check._jpeg(opened, 100))).getexif()), 0)

    def test_bad_files(self):
        for data in (b"", b"not an image", png()[:40]):
            with self.assertRaises(image_check.ImageError):
                image_check.check(data)

    def test_explain_falls_back(self):
        self.replies = {"v1": HTTPError(500), "v2": chat(raw='{"points": [{"where": "손", "what": "손가락 수"}, {"bad": 1}]}')}
        self.assertEqual(image_check.explain(png()), [{"where": "손", "what": "손가락 수"}])


    def test_phone_mpo_accepted(self):
        buf, img = io.BytesIO(), Image.new("RGB", (40, 40), "red")
        img.save(buf, "MPO", save_all=True, append_images=[img])
        self.assertEqual(image_check._open(buf.getvalue()).format, "MPO")

    def test_transparent_becomes_white(self):
        sent = Image.open(io.BytesIO(image_check._jpeg(Image.new("RGBA", (8, 8), (0, 0, 0, 0)), 100)))
        self.assertGreater(min(sent.getpixel((4, 4))), 250)

    def test_free_text_is_not_generator_evidence(self):
        for meta in ({"description": "imagen de midjourney"}, {"workflow": "office"}, {"software": "Adobe Photoshop"}):
            data = png(**meta)
            self.assertNotIn("ai", [t["side"] for t in image_check.find_traces(data, image_check._open(data))])

    def test_small_image_is_low_confidence(self):
        self.replies = {m: labels(0.99) for m in "abc"}
        r = image_check.check(png())
        self.assertTrue(r["small"])
        self.assertEqual(r["confidence"], "낮음")


class SectionTests(Base):
    def test_split_keeps_every_character(self):
        for t in (KO, EN * 30, "짧다\n" * 50, examples.MIXED, "가" * 3000, "a. " * 1000, "\n\n첫 줄" + KO):
            parts = text_check.split_sections(t)
            self.assertEqual("".join(parts), t)
            self.assertLessEqual(len(parts), config.SECTION_LIMIT)

    def answer(self, total, *parts):
        return chat(raw=json.dumps({"ai_probability": total, "sections": [{"id": i, "ai": p} for i, p in enumerate(parts, 1)]}))

    def test_mixed(self):
        self.replies = {"t1": self.answer(60, 10, 90), "t2": self.answer(60, 20, 85)}
        r = text_check.check(examples.MIXED)
        self.assertEqual((r["verdict"], r["confidence"]), (verdict.MIXED, "보통"))

    def test_disagreed_section_is_not_mixed(self):
        self.replies = {"t1": self.answer(50, 10, 100), "t2": self.answer(50, 10, 30)}
        r = text_check.check(examples.MIXED)
        self.assertIsNone(r["sections"][1]["ai"])
        self.assertEqual(r["verdict"], verdict.HOLD)

    def test_broken_sections_ignored(self):
        out = text_check.parse_judgement({"ai_probability": 10, "sections": [{"id": 1, "ai": 999}, "x", {"id": 2, "ai": 50}]}, KO)
        self.assertEqual(out["sections"], {"2": 0.5})


class TextTests(Base):
    def test_two_judges(self):
        self.replies = {"t1": chat(10), "t2": chat(20)}
        r = text_check.check(KO)
        self.assertEqual((r["verdict"], len(r["votes"])), (verdict.HUMAN, 2))

    def test_scores_below_the_line_are_held(self):
        self.replies = {"t1": chat(72), "t2": chat(70)}
        self.assertEqual(text_check.check(KO)["verdict"], verdict.HOLD)

    def test_fake_quotes_dropped(self):
        sig = [{"quote": "장화를 신고", "reason": "구체적", "side": "human"}, {"quote": "글에 없는 말", "reason": "x", "side": "ai"}]
        self.replies = {"t1": chat(10, sig), "t2": chat(10)}
        self.assertEqual([s["quote"] for s in text_check.check(KO)["votes"][0]["signals"]], ["장화를 신고"])

    def test_empty_answer_retried_then_next_model(self):
        self.replies = {"t1": [chat(raw=""), chat(10)], "t2": chat(raw=""), "t3": chat(10)}
        self.assertEqual([v["model"] for v in text_check.check(KO)["votes"]], ["t1", "t3"])

    def test_out_of_range_rejected(self):
        for p in (150, -1, "90", None, True):
            with self.assertRaises(ValueError):
                text_check.parse_judgement({"ai_probability": p}, KO)

    def test_short_text_never_calls(self):
        with self.assertRaises(text_check.TextError):
            text_check.check("짧은 글")
        self.assertEqual(self.calls, [])


class ExplainTests(Base):
    def image(self, scores, traces=(), **extra):
        ids = ["haywoodsloan/ai-image-detector-deploy", "Ateeqq/ai-vs-human-image-detector"]
        votes = [{"model": ids[i], "ai": a} for i, a in enumerate(scores)]
        r = {**verdict.combine(votes), "votes": votes, "errors": [], "traces": list(traces), "small": False}
        r.update(extra)
        return r

    def test_image_ai_by_models(self):
        w = explain.for_image(self.image([0.99, 0.9]))
        self.assertEqual(len(w["ai"]), 1)                       # 모델 점수는 한 줄로 묶는다
        self.assertIn("ai-image-detector-deploy", w["ai"][0])
        self.assertIn("ai-vs-human-image-detector", w["ai"][0])
        self.assertEqual(w["human"], [])
        self.assertIn("추정", " ".join(w["notes"]))

    def test_image_trace_comes_first_and_is_stronger(self):
        t = [{"side": "ai", "text": "생성 도구 흔적"}]
        w = explain.for_image(self.image([0.1, 0.1], t, verdict=verdict.AI))
        self.assertEqual(w["ai"][0], "생성 도구 흔적")
        self.assertIn("흔적", w["summary"])

    def test_image_human_has_camera_and_caveat(self):
        t = [{"side": "camera", "text": "카메라 정보: Apple"}]
        w = explain.for_image(self.image([0.01, 0.02], t))
        self.assertEqual(len(w["human"]), 2)
        self.assertIn("증거", " ".join(w["notes"]))

    def test_image_hold_explains_disagreement(self):
        r = self.image([0.99, 0.01])
        w = explain.for_image(r)
        self.assertEqual((len(w["ai"]), len(w["human"])), (1, 1))
        self.assertIn("갈렸", w["summary"])

    def text(self, **extra):
        votes = [{"model": "google/gemma-4-31B-it", "ai": .9, "signals": [{"quote": "첫째", "reason": "기계적 나열", "side": "ai"},
                                                      {"quote": "장화", "reason": "구체적 경험", "side": "human"}]},
                 {"model": "zai-org/GLM-5.3", "ai": .8, "signals": [{"quote": "첫째", "reason": "기계적 나열", "side": "ai"}]}]
        r = {**verdict.combine(votes), "votes": votes, "errors": [], "sections": [], "stats": {"sentences": 6, "variation": .2},
             "short": False, "cut": False}
        r.update(extra)
        return r

    def test_text_signals_split_by_side_and_deduped(self):
        w = explain.for_text(self.text())
        self.assertEqual(sum("첫째" in x for x in w["ai"]), 1)
        self.assertTrue(any("장화" in x for x in w["human"]))
        self.assertTrue(any("[참고]" in x for x in w["ai"]))

    def test_text_mixed_lists_sections(self):
        r = self.text(verdict=verdict.MIXED, sections=[{"text": "a", "ai": .02}, {"text": "b", "ai": .98}])
        w = explain.for_text(r)
        self.assertTrue(any("구간 2" in x for x in w["ai"]))
        self.assertTrue(any("구간 1" in x for x in w["human"]))
        self.assertIn("섞여", w["summary"])

    def test_text_notes_for_short_cut_and_failed_models(self):
        r = self.text(short=True, cut=True, errors=[hf.ModelError("google/gemma-4-31B-it", "timeout")])
        notes = " ".join(explain.for_text(r)["notes"])
        for word in ("짧을수록", "앞부분", "응답하지 못한"):
            self.assertIn(word, notes)

    def test_stats_ignored_for_few_sentences(self):
        w = explain.for_text(self.text(stats={"sentences": 2, "variation": .0}))
        self.assertFalse(any("[참고]" in x for x in w["ai"]))


class UiTests(Base):
    APP = str(Path(__file__).parent.parent / "app.py")

    def test_text_flow(self):
        self.replies = {"t1": chat(90), "t2": chat(95)}
        at = AppTest.from_file(self.APP, default_timeout=30).run()
        at.text_area(key="text_input").set_value(KO)
        at.button(key="btn_text").click().run()
        self.assertFalse(at.exception)
        self.assertIn(verdict.AI, at.error[0].value)

    def test_example_shows_sections_escaped_and_report(self):
        self.replies = {m: chat(raw=json.dumps({"ai_probability": 60, "sections": [{"id": 1, "ai": 10}, {"id": 2, "ai": 90}]}))
                        for m in ("t1", "t2")}
        at = AppTest.from_file(self.APP, default_timeout=30).run()
        at.button(key="btn_example").click().run()
        self.assertEqual(at.text_area(key="text_input").value, examples.MIXED)
        at.button(key="btn_text").click().run()
        self.assertFalse(at.exception)
        self.assertIn(verdict.MIXED, at.warning[0].value)

    def test_example_image_flow(self):
        self.replies = {m: labels(0.99) for m in "abc"}
        at = AppTest.from_file(self.APP, default_timeout=30).run()
        at.toggle(key="example_image").set_value(True).run()
        at.button(key="btn_image").click().run()
        self.assertFalse(at.exception)
        self.assertIn(verdict.AI, at.error[0].value)
        self.assertTrue(any("왜 이렇게 판정했나요?" in x.value for x in at.subheader))

    def test_limit_message(self):
        self.replies = {m: HTTPError(429) for m in ("t1", "t2", "t3")}
        at = AppTest.from_file(self.APP, default_timeout=30).run()
        at.text_area(key="text_input").set_value(KO)
        at.button(key="btn_text").click().run()
        self.assertFalse(at.exception)
        self.assertIn("429", at.error[0].value)

    def test_missing_token(self):
        with mock.patch.dict(os.environ, {"HF_TOKEN": ""}):
            at = AppTest.from_file(self.APP, default_timeout=30).run()
        self.assertIn("HF_TOKEN", at.error[0].value)


if __name__ == "__main__":
    unittest.main()
