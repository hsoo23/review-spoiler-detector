"""스포일러 자동 가림막 데모.

사용법:
    streamlit run app.py
"""

import html
import sys
from pathlib import Path

import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from textutils import split_sentences  # noqa: E402

EXAMPLE = (
    "I picked this up after a friend recommended it and I couldn't put it down. "
    "The writing is gorgeous and the world-building is some of the best I've read this year. "
    "Halfway through, it turns out that Marcus has been working for the queen the whole time. "
    "In the end, Elena dies saving her brother, which completely broke my heart. "
    "Still, I'd recommend it to anyone who loves slow-burn fantasy. Five stars!"
)


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models" / "spoiler_lr.joblib")


st.set_page_config(page_title="스포일러 자동 가림막", page_icon="🙈", layout="centered")
st.markdown(
    """
    <style>
    .review { font-size: 1.08rem; line-height: 1.9; }
    .spoiler { filter: blur(6px); background: #f3d9cc; border-radius: 4px;
               padding: 1px 3px; cursor: pointer; transition: filter .15s; }
    .spoiler:hover { filter: none; }
    .prob { font-size: .72rem; color: #8a8983; vertical-align: super; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🙈 스포일러 자동 가림막")
st.caption("영어 책/영화 리뷰를 넣으면 스포일러로 의심되는 문장만 가립니다. 가려진 문장에 마우스를 올리면 보입니다.")

model = load_model()
text = st.text_area("리뷰 입력 (English)", EXAMPLE, height=180)
sens = st.slider("민감도 (높을수록 더 많이 가림)", 0.0, 1.0, 0.5, 0.05)
# 민감도 0.5 = 학습 때 검증셋에서 F1이 최대였던 임계값
threshold = min(0.99, max(0.01, model.threshold * (2 * (1 - sens)) if sens >= 0.5
                         else model.threshold + (1 - model.threshold) * (0.5 - sens) * 2))
show_prob = st.checkbox("문장별 스포일러 확률 표시", value=False)

sents = split_sentences(text)
if sents:
    n = len(sents)
    rel = [i / (n - 1) if n > 1 else 0.0 for i in range(n)]
    probs = model.predict_proba(sents, rel, [n] * n)

    parts, masked = [], []
    for s, p, r in zip(sents, probs, rel):
        tag = f'<span class="prob">{p:.2f}</span>' if show_prob else ""
        if p >= threshold:
            parts.append(f'<span class="spoiler" title="스포일러 의심 ({p:.0%})">{html.escape(s)}</span>{tag}')
            masked.append((s, p, r))
        else:
            parts.append(html.escape(s) + tag)
    st.markdown(f'<div class="review">{" ".join(parts)}</div>', unsafe_allow_html=True)
    st.write(f"**{len(masked)} / {n}** 문장을 가렸습니다.")

    if masked:
        with st.expander("왜 가렸나요? (스포일러 쪽으로 기여한 단어)"):
            for s, p, r in masked:
                words = model.explain(s, r, n)
                st.markdown(f"- `{p:.0%}` " + ", ".join(f"**{w}**" for w, _ in words) if words else f"- `{p:.0%}` (위치/문자 패턴 기반)")
