"""شكل رد المستشار: نص عادي بأرقام لاتينية ونسبة ASCII، من غير markdown.

الواجهة بتعرض الرد زي ما هو، فالموديل لما بيرجّع ** أو ٪ أو أرقام عربية بيطلع
شكل مكسور على الشاشة.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app import advisor as advisor_module
from app.advisor import SYSTEM_INSTRUCTION, clean_answer
from app.main import app

MESSY = """**أهم 3 عوامل:**

## النتيجة
- **3 ليالي**: +٪٢٣.٩
* **غرفة نوم**: +٪11
- **4 ضيوف**: +٨.٧٪

_ملاحظة_: الأرقام من الموديل.`"""

LISTING = {
    "city": "Berlin",
    "latitude": 52.52,
    "longitude": 13.405,
    "room_type": "Entire home/apt",
    "property_type": "Entire rental unit",
    "accommodates": 4,
    "bedrooms": 2,
    "bathrooms": 1,
}


@pytest.fixture(scope="module")
def api():
    with TestClient(app) as test_client:
        yield test_client


# ------------------------------------------------------------------ clean_answer


def test_clean_answer_turns_arabic_digits_and_percent_into_ascii():
    out = clean_answer("3 ليالي: +٪٢٣.٩ و 4 ضيوف: +٨.٧٪")
    assert "23.9%" in out
    assert "8.7%" in out
    assert "٪" not in out
    assert not any("\u0660" <= ch <= "\u0669" for ch in out)


def test_clean_answer_strips_markdown_but_keeps_lines():
    out = clean_answer(MESSY)
    assert "**" not in out
    assert "*" not in out
    assert "#" not in out
    assert "`" not in out
    assert "_" not in out
    # كل عامل في سطر لوحده، والنقط بتبدأ بشرطة مطبوعة
    lines = [line for line in out.split("\n") if line.strip()]
    assert lines[0] == "أهم 3 عوامل:"
    assert "النتيجة" in lines[1]
    assert lines[2].startswith("• ")
    assert "+23.9%" in lines[2]
    assert "+11%" in lines[3]
    assert "+8.7%" in lines[4]


def test_clean_answer_keeps_arabic_text_readable():
    out = clean_answer("سعر الليلة **مرتفع** بسبب الموقع")
    assert out == "سعر الليلة مرتفع بسبب الموقع"


def test_clean_answer_handles_blank_and_none():
    assert clean_answer("") == ""
    assert clean_answer(None) == "   " .strip()


def test_clean_answer_collapses_extra_blank_lines():
    assert clean_answer("a\n\n\n\nb") == "a\n\nb"


# --------------------------------------------------------------------- /advisor


def _fake_gemini(monkeypatch, reply: str):
    calls: list[str] = []

    def fake(api_key, model, user_message, thinking_level="low"):
        calls.append(user_message)
        return reply

    monkeypatch.setattr(advisor_module, "call_gemini", fake)
    return calls


def test_advisor_endpoint_returns_plain_text(api, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-format-789")
    calls = _fake_gemini(monkeypatch, MESSY)

    r = api.post(
        "/advisor",
        json={
            "listing": LISTING,
            "question": "اشرحلي أهم 3 عوامل رفعت سعر الوحدة دي، وإيه اللي أقدر أعمله يزوّد السعر",
        },
    )
    assert r.status_code == 200
    answer = r.json()["answer"]
    assert "**" not in answer and "٪" not in answer
    assert "+23.9%" in answer
    assert "\n" in answer
    assert "test-key-format-789" not in r.text
    # السؤال العربي بيوصل للموديل زي ما هو
    assert "اشرحلي أهم 3 عوامل" in calls[0]


# ---------------------------------------------------------------- system prompt


def test_system_instruction_asks_for_plain_text_and_ascii_numbers():
    text = SYSTEM_INSTRUCTION
    assert "plain text only" in text
    assert "No markdown" in text
    assert "own line" in text
    assert "Latin digits" in text
    assert "percent sign" in text
    # قواعد الأمانة القديمة لسه موجودة
    assert "Use ONLY the numbers provided below" in text
    assert "Never invent prices, revenues, occupancy or market stats" in text


def test_request_body_carries_the_same_instruction():
    body = advisor_module.build_request_body("question", "gemini-3-flash-preview")
    assert body["system_instruction"]["parts"][0]["text"] == SYSTEM_INSTRUCTION
