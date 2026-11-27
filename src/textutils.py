"""데이터 준비, 분석, 학습, 데모가 함께 쓰는 텍스트 처리 함수."""

import re

TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")

# 직관으로 고른 스포일러 단서 단어. 규칙 기반 기준선(baseline)에 쓴다.
SPOILER_CUES = [
    "dies", "died", "die", "death", "dead", "killed", "kills", "kill", "murder", "murdered",
    "ending", "ends", "end up", "ended up", "in the end", "turns out", "turned out",
    "reveal", "revealed", "reveals", "twist", "finally", "spoiler", "spoilers",
    "married", "marries", "pregnant", "betray", "betrayed", "killer",
]
CUE_RE = re.compile(r"\b(" + "|".join(re.escape(c) for c in SPOILER_CUES) + r")\b", re.I)


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


def split_sentences(text):
    """데모 입력용 간단한 문장 분리기 (마침표/물음표/느낌표 + 공백 기준, 줄바꿈도 경계)."""
    parts = []
    for para in re.split(r"\n+", text.strip()):
        parts.extend(s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[\"'A-Z0-9(])", para))
    return [p for p in parts if p]


def has_cue(text):
    return bool(CUE_RE.search(text))
