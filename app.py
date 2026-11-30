"""리뷰 스포일러 탐지기 데모.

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
PER_PAGE_BOOKS = 12
PER_PAGE_REVIEWS = 8
NO_COVER = "nophoto"
EXAMPLE = (
    "I picked this up after a friend recommended it and I couldn't put it down. "
    "The writing is gorgeous and the world-building is some of the best I've read this year. "
    "Halfway through, it turns out that Marcus has been working for the queen the whole time. "
    "In the end, Elena dies saving her brother, which completely broke my heart. "
    "Still, I'd recommend it to anyone who loves slow-burn fantasy. Five stars!"
)

st.set_page_config(page_title="리뷰 스포일러 탐지기", page_icon="🙈", layout="wide")
st.markdown(
    """
    <style>
    .block-container { max-width: 1100px; }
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
    .cover { width: 100% !important; max-width: 100% !important; height: auto; aspect-ratio: 2 / 3; object-fit: cover !important; border-radius: 6px;
             border: 1px solid #e4e3de; background: #f1f0ec; }
    .cover-empty { width: 100%; aspect-ratio: 2 / 3; border-radius: 6px; background: #f1f0ec;
                   display: flex; align-items: center; justify-content: center; text-align: center;
                   padding: 10px; font-size: .85rem; color: #5f5e5a; border: 1px solid #e4e3de; }
    .btitle { font-weight: 600; font-size: .92rem; line-height: 1.3; margin-top: 6px;
              display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
    .bauthor { font-size: .8rem; color: #8a8983; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .badge { display: inline-block; font-size: .72rem; padding: 1px 7px; border-radius: 999px; margin-right: 4px; }
    .badge-test { background: #e1f3ea; color: #166b47; }
    .badge-train { background: #f1f0ec; color: #5f5e5a; }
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
def load_books():
    books = pd.read_csv(DEMO / "books.csv", dtype={"book_id": str}, keep_default_na=False)
    books["search"] = (books.title + " " + books.author).str.lower()
    return books


@st.cache_data
def load_reviews():
    return pd.read_csv(DEMO / "reviews.csv.gz", dtype={"book_id": str}, keep_default_na=False)


@st.cache_data
def reviews_of(book_id):
    reviews = load_reviews()
    return reviews[reviews.book_id == book_id].copy()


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


def cover_html(book):
    if book.image_url and NO_COVER not in book.image_url:
        return f'<img class="cover" src="{html.escape(book.image_url)}" loading="lazy">'
    return f'<div class="cover-empty">{html.escape(book.title)}</div>'


def split_badge(split):
    if split == "test":
        return '<span class="badge badge-test">처음 보는 책</span>'
    return '<span class="badge badge-train">학습에 쓰인 책</span>'


def open_book(book_id):
    st.session_state.book_id = book_id
    st.query_params["book"] = book_id


def close_book():
    st.session_state.book_id = None
    st.query_params.clear()


# ---------------------------------------------------------------- 화면

model = load_model()
item_lookup = load_item_lookup()
books = load_books()
if "book_id" not in st.session_state:
    q = st.query_params.get("book")
    st.session_state.book_id = q if q in set(books.book_id) else None

st.title("🙈 리뷰 스포일러 탐지기")
st.caption("책을 고르면 Goodreads 리뷰가 스포일러 문장만 가려진 채로 나옵니다. 가려진 문장에 마우스를 올리면 보입니다.")

sens = st.sidebar.slider("민감도 (높을수록 더 많이 가림)", 0.0, 1.0, 0.5, 0.05)
th = threshold_from(sens, model.threshold)
show_prob = st.sidebar.checkbox("문장별 스포일러 확률 표시")
st.sidebar.caption(f"현재 임계값: 확률 {th:.2f} 이상이면 가림")
st.sidebar.divider()
st.sidebar.caption(
    f"책 {len(books):,}권 · 리뷰 {books.n_reviews.sum():,}개. "
    "모든 리뷰는 모델이 학습 때 보지 못한 리뷰입니다. "
    "'처음 보는 책'은 그 책의 리뷰가 학습에 하나도 쓰이지 않은 책입니다. "
    "두 그룹의 성능은 거의 같습니다 (F1 0.505 vs 0.504)."
)

tab_book, tab_free = st.tabs(["📚 책 둘러보기", "✍️ 리뷰 직접 입력"])


def book_list():
    c1, c2, c3 = st.columns([3, 2, 1.3])
    query = c1.text_input("제목이나 저자로 검색", placeholder="예: harry potter, gone girl, king")
    genres = sorted(g for g in books.genre.unique() if g)
    picked = c2.multiselect("장르", genres)
    only_test = c3.toggle("처음 보는 책만", help="모델이 학습 때 이 책의 리뷰를 하나도 보지 못한 책")

    view = books
    if query.strip():
        for w in query.lower().split():
            view = view[view.search.str.contains(w, regex=False)]
    if picked:
        view = view[view.genre.isin(picked)]
    if only_test:
        view = view[view.split == "test"]

    if st.button("🎲 아무 책이나 골라 주세요"):
        pool = view if len(view) else books
        open_book(pool.sample(1).book_id.iloc[0])
        st.rerun()

    if view.empty:
        st.info("검색 결과가 없습니다. 데이터셋(Goodreads 인기 도서)에 없는 책이면 '리뷰 직접 입력' 탭을 써 보세요.")
        return
    pages = -(-len(view) // PER_PAGE_BOOKS)
    st.caption(f"{len(view):,}권 (인기순)")
    page = st.number_input("페이지", 1, pages, 1, key="book_page") if pages > 1 else 1
    chunk = view.iloc[(page - 1) * PER_PAGE_BOOKS: page * PER_PAGE_BOOKS]
    for start in range(0, len(chunk), 6):
        cols = st.columns(6)
        for col, b in zip(cols, chunk.iloc[start: start + 6].itertuples()):
            with col:
                st.markdown(
                    f'{cover_html(b)}<div class="btitle">{html.escape(b.title)}</div>'
                    f'<div class="bauthor">{html.escape(b.author)}</div>'
                    f'<div>{split_badge(b.split)}</div>', unsafe_allow_html=True)
                st.button("리뷰 보기", key=f"open_{b.book_id}", on_click=open_book, args=(b.book_id,),
                          use_container_width=True)


def book_detail(book_id):
    book = books[books.book_id == book_id].iloc[0]
    st.button("← 책 목록으로", on_click=close_book)

    left, right = st.columns([1, 4])
    with left:
        st.markdown(cover_html(book), unsafe_allow_html=True)
    with right:
        year = f" · {int(float(book.publication_year))}" if book.publication_year else ""
        st.subheader(book.title)
        st.markdown(f"{html.escape(book.author)}{year} · {book.genre} &nbsp; {split_badge(book.split)}",
                    unsafe_allow_html=True)
        top_words = sorted(item_lookup.get(book_id, {}).items(), key=lambda kv: -kv[1])[:12]
        if top_words:
            st.markdown("**이 책의 작품 고유 단어** (다른 책 리뷰에는 드문 단어 · 스포일러 판단에 활용): "
                        + " ".join(f"`{w}`" for w, _ in top_words))

    d = reviews_of(book_id)
    d["masked"] = (d.prob >= th).astype(int)
    c1, c2, c3 = st.columns(3)
    c1.metric("리뷰", f"{d.review_id.nunique()}개")
    c2.metric("가린 문장", f"{d.masked.sum()} / {len(d)}")
    tp = int(((d.label == 1) & (d.masked == 1)).sum())
    c3.metric("실제 스포일러 중 가린 비율", f"{tp / max(d.label.sum(), 1):.0%}")

    compare = st.toggle("정답과 비교하기 (리뷰 작성자가 단 스포일러 태그)")
    if compare:
        st.markdown(
            '<div class="legend"><span class="tp">맞게 가림</span><span class="fp">괜히 가림</span>'
            '<span class="fn">놓친 스포일러</span></div>', unsafe_allow_html=True)
        prec = tp / max(d.masked.sum(), 1)
        st.caption(f"이 책 기준 Precision {prec:.0%} · Recall {tp / max(d.label.sum(), 1):.0%}")

    only_masked = st.checkbox("가려진 문장이 있는 리뷰만 보기", value=False)
    groups = [g for _, g in d.groupby("review_id", sort=False)]
    if only_masked:
        groups = [g for g in groups if g.masked.any()]
    pages = max(1, -(-len(groups) // PER_PAGE_REVIEWS))
    page = st.number_input("페이지", 1, pages, 1, key=f"review_page_{book_id}") if pages > 1 else 1
    for g in groups[(page - 1) * PER_PAGE_REVIEWS: page * PER_PAGE_REVIEWS]:
        g = g.sort_values("sent_idx")
        stars = "★" * int(g.rating.iloc[0]) + "☆" * (5 - int(g.rating.iloc[0]))
        n_masked = int(g.masked.sum())
        status = f"{len(g)}문장 중 {n_masked}문장 가림" if n_masked else f"{len(g)}문장 · 스포일러 없음"
        body = render(g.text.tolist(), g.prob.tolist(), th,
                      labels=g.label.tolist() if compare else None, show_prob=show_prob)
        st.markdown(f'<div class="card"><div class="meta">{stars} · {status}</div>'
                    f'<div class="review">{body}</div></div>', unsafe_allow_html=True)
    if not groups:
        st.info("현재 민감도에서는 가려진 리뷰가 없습니다.")


with tab_book:
    if st.session_state.book_id:
        book_detail(st.session_state.book_id)
    else:
        book_list()

with tab_free:
    st.caption("목록에 없는 책이나 영화 리뷰도 붙여 넣으면 가려 줍니다.")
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
