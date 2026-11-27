"""스포일러 자동 가림막 데모.

사용법:
    streamlit run app.py
"""

import html
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from textutils import split_sentences  # noqa: E402

DEMO = ROOT / "data" / "demo"
EXAMPLE = (
    "I picked this up after a friend recommended it and I couldn't put it down. "
    "The writing is gorgeous and the world-building is some of the best I've read this year. "
    "Halfway through, it turns out that Marcus has been working for the queen the whole time. "
    "In the end, Elena dies saving her brother, which completely broke my heart. "
    "Still, I'd recommend it to anyone who loves slow-burn fantasy. Five stars!"
)

st.set_page_config(page_title="스포일러 자동 가림막", page_icon="🙈", layout="centered")
st.markdown(
    """
    <style>
    .review { font-size: 1.02rem; line-height: 1.85; }
    .card { border: 1px solid #e4e3de; border-radius: 10px; padding: 14px 16px; margin-bottom: 12px; }
    .meta { font-size: .8rem; color: #8a8983; margin-bottom: 6px; }
    .spoiler { filter: blur(6px); background: #f3d9cc; border-radius: 4px; padding: 1px 3px;
               cursor: pointer; transition: filter .15s; }
    .spoiler:hover { filter: none; }
    .tp { background: #f3d9cc; border-radius: 4px; padding: 1px 3px; }
    .fp { background: #dbe8f8; border-radius: 4px; padding: 1px 3px; }
    .fn { border-bottom: 2.5px solid #e34948; }
    .prob { font-size: .7rem; color: #8a8983; vertical-align: super; }
    .legend span { margin-right: 14px; font-size: .85rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models" / "spoiler_v2.joblib")


@st.cache_resource
def load_item_lookup():
    from item_specificity import lookup_from_frame
    return lookup_from_frame(pd.read_csv(DEMO / "item_spec.csv.gz", dtype={"book_id": str}, keep_default_na=False))


@st.cache_data
def load_demo():
    books = pd.read_csv(DEMO / "books.csv", dtype={"book_id": str})
    reviews = pd.read_csv(DEMO / "reviews.csv.gz", dtype={"book_id": str}, keep_default_na=False)
    return books, reviews


@st.cache_data
def predict_book(book_id):
    _, reviews = load_demo()
    d = reviews[reviews.book_id == book_id].copy()
    d["prob"] = load_model().predict_df(d, load_item_lookup())
    return d


def threshold_from(sens, base):
    """민감도 0.5 = 학습 때 검증셋 F1 최대 임계값. 0이면 거의 안 가리고, 1이면 많이 가린다."""
    return float(np.interp(sens, [0, 0.5, 1], [0.95, base, 0.1]))


def render(sents, probs, th, labels=None, show_prob=False):
    parts = []
    for i, (s, p) in enumerate(zip(sents, probs)):
        tag = f'<span class="prob">{p:.2f}</span>' if show_prob else ""
        s = html.escape(s)
        masked = p >= th
        if labels is None:
            cls = "spoiler" if masked else ""
        else:  # 정답 비교 모드
            y = labels[i]
            cls = {(1, 1): "tp", (0, 1): "fp", (1, 0): "fn", (0, 0): ""}[(y, int(masked))]
        parts.append(f'<span class="{cls}">{s}</span>{tag}' if cls else s + tag)
    return " ".join(parts)


model = load_model()
item_lookup = load_item_lookup()
st.title("🙈 스포일러 자동 가림막")
st.caption("리뷰에서 스포일러로 의심되는 문장만 가립니다. 가려진 문장에 마우스를 올리면 보입니다.")

sens = st.sidebar.slider("민감도 (높을수록 더 많이 가림)", 0.0, 1.0, 0.5, 0.05)
th = threshold_from(sens, model.threshold)
show_prob = st.sidebar.checkbox("문장별 스포일러 확률 표시")
st.sidebar.caption(f"현재 임계값: 확률 {th:.2f} 이상이면 가림")

tab_book, tab_free = st.tabs(["📚 책 골라서 리뷰 읽기", "✍️ 리뷰 직접 입력"])

with tab_book:
    books, _ = load_demo()
    label = books.apply(lambda b: f"{b.title} — {b.author} [{b.genre}]", axis=1)
    choice = st.selectbox("읽고 싶은 책", label.tolist())
    book = books.iloc[label.tolist().index(choice)]
    d = predict_book(book.book_id)
    d["masked"] = (d.prob >= th).astype(int)

    st.caption("모델이 학습 때 한 번도 보지 못한 책입니다 (테스트셋). Goodreads 실제 리뷰.")
    top_words = sorted(item_lookup.get(book.book_id, {}).items(), key=lambda kv: -kv[1])[:12]
    if top_words:
        st.markdown("**이 책의 작품 고유 단어** (다른 책 리뷰에는 드문 단어 · 스포일러 판단에 활용): "
                    + " ".join(f"`{w}`" for w, _ in top_words))
    c1, c2, c3 = st.columns(3)
    c1.metric("리뷰", f"{d.review_id.nunique()}개")
    c2.metric("가린 문장", f"{d.masked.sum()} / {len(d)}")
    tp = int(((d.label == 1) & (d.masked == 1)).sum())
    c3.metric("실제 스포일러 중 가린 비율", f"{tp / max(d.label.sum(), 1):.0%}")

    compare = st.toggle("정답과 비교하기 (작성자가 단 스포일러 태그)")
    if compare:
        st.markdown(
            '<div class="legend"><span class="tp">맞게 가림</span><span class="fp">괜히 가림</span>'
            '<span class="fn">놓친 스포일러</span></div>', unsafe_allow_html=True)
        prec = tp / max(d.masked.sum(), 1)
        st.caption(f"이 책 기준 Precision {prec:.0%} · Recall {tp / max(d.label.sum(), 1):.0%}")

    only_masked = st.checkbox("가려진 문장이 있는 리뷰만 보기", value=True)
    groups = [g for _, g in d.groupby("review_id", sort=False)]
    if only_masked:
        groups = [g for g in groups if g.masked.any()]
    per_page = 8
    pages = max(1, -(-len(groups) // per_page))
    page = st.number_input("페이지", 1, pages, 1) if pages > 1 else 1
    for g in groups[(page - 1) * per_page: page * per_page]:
        g = g.sort_values("sent_idx")
        stars = "★" * int(g.rating.iloc[0]) + "☆" * (5 - int(g.rating.iloc[0]))
        body = render(g.text.tolist(), g.prob.tolist(), th,
                      labels=g.label.tolist() if compare else None, show_prob=show_prob)
        st.markdown(f'<div class="card"><div class="meta">{stars} · {len(g)}문장 중 {g.masked.sum()}문장 가림</div>'
                    f'<div class="review">{body}</div></div>', unsafe_allow_html=True)
    if not groups:
        st.info("현재 민감도에서는 가려진 리뷰가 없습니다.")

with tab_free:
    books, _ = load_demo()
    opts = ["(선택 안 함)"] + books.title.tolist()
    which = st.selectbox("어떤 책의 리뷰인가요? (고르면 작품 고유 단어를 활용)", opts)
    book_id = None if which == opts[0] else books.book_id.iloc[opts.index(which) - 1]
    text = st.text_area("리뷰 입력 (English)", EXAMPLE, height=180)
    sents = split_sentences(text)
    if sents:
        n = len(sents)
        d = pd.DataFrame({"text": sents, "sent_idx": range(n), "n_sents": n, "review_id": "r0", "book_id": book_id})
        probs = model.predict_df(d, item_lookup if book_id else None)
        st.markdown(f'<div class="card"><div class="review">{render(sents, probs, th, show_prob=show_prob)}</div></div>',
                    unsafe_allow_html=True)
        masked = [(s, p, i) for i, (s, p) in enumerate(zip(sents, probs)) if p >= th]
        st.write(f"**{len(masked)} / {n}** 문장을 가렸습니다.")
        if masked:
            with st.expander("왜 가렸나요? (스포일러 쪽으로 기여한 단어)"):
                for s, p, i in masked:
                    words, item = model.explain(s, book_id, item_lookup)
                    detail = ", ".join(f"**{w}**" for w, _ in words) if words else "(문맥/위치 기반)"
                    if item:
                        detail += " · 작품 고유 단어: " + ", ".join(f"**{w}**" for w, _ in item)
                    st.markdown(f"- `{p:.0%}` {detail}")
