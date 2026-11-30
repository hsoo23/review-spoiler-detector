"""작품 고유 단어 점수 (item-specificity, Wan et al. 2019의 DF-IIF 아이디어).

    score(w, b) = DF(w, b) × IIF(w)
    DF(w, b) = (단어 w가 등장한 책 b의 리뷰 수) / (책 b의 리뷰 수 + SMOOTH)
    IIF(w)   = log(전체 책 수 / 단어 w가 리뷰에 등장한 책 수)

'이 책의 리뷰에는 자주 나오지만 다른 책 리뷰에는 드문 단어'(인물 이름, 고유 사건 등)가 높은 점수를 받는다.
라벨은 전혀 쓰지 않고 리뷰 텍스트만 쓰므로, 실제 서비스에서도 이미 올라온 리뷰들로 계산할 수 있다.

출력:
    data/processed/item_spec.parquet   (학습용: 샘플에 등장하는 모든 책)

데모용 표(data/demo/item_spec.csv.gz)는 build_demo_data.py가 같은 build()를 불러서 따로 만든다.

사용법:
    python src/item_specificity.py --reviews-per-book 30
"""

import argparse
import gzip
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from prepare_data import RAW
from textutils import tokenize

ROOT = Path(__file__).resolve().parents[1]
SMOOTH = 5
MIN_REVIEWS = 2  # 한 리뷰에만 나온 단어는 '책의 특징'이라 보기 어려우므로 제외
STOP = set(ENGLISH_STOP_WORDS)


def build(book_ids, reviews_per_book, seed=0):
    rng = random.Random(seed)
    seen = Counter()
    texts = defaultdict(list)  # 책마다 리뷰 텍스트를 reservoir sampling
    with gzip.open(RAW, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            b = r["book_id"]
            if b not in book_ids:
                continue
            seen[b] += 1
            text = " ".join(s for _, s in r["review_sentences"])
            if len(texts[b]) < reviews_per_book:
                texts[b].append(text)
            else:
                j = rng.randrange(seen[b])
                if j < reviews_per_book:
                    texts[b][j] = text

    df_count = {}  # book -> Counter(word -> 등장 리뷰 수)
    book_freq = Counter()  # word -> 등장 책 수
    for b, docs in texts.items():
        c = Counter()
        for d in docs:
            c.update({w for w in tokenize(d) if len(w) >= 3 and w not in STOP})
        df_count[b] = c
        book_freq.update(c.keys())

    n_books = len(texts)
    rows = []
    for b, c in df_count.items():
        n = len(texts[b])
        for w, k in c.items():
            if k >= MIN_REVIEWS:
                rows.append((b, w, k / (n + SMOOTH) * math.log(n_books / book_freq[w])))
    out = pd.DataFrame(rows, columns=["book_id", "word", "score"])
    print(f"책 {n_books:,}권, (책, 단어) 쌍 {len(out):,}개")
    return out


def lookup_from_frame(df):
    """book_id -> {word: score} 딕셔너리."""
    return {b: dict(zip(g.word, g.score)) for b, g in df.groupby("book_id")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reviews-per-book", type=int, default=30)
    args = ap.parse_args()

    sample_ids = set(pd.read_csv(ROOT / "data" / "processed" / "sentences.csv.gz",
                                 usecols=["book_id"], dtype=str).book_id)
    # IIF는 전체 책 기준이어야 하므로 스포일러 데이터셋의 모든 책으로 계산
    all_ids = set((ROOT / "data" / "raw" / "spoiler_book_ids.txt").read_text().split())

    table = build(all_ids, args.reviews_per_book)
    # 제목·저자 단어("maze", "runner", "riordan")는 감상 문장에도 흔히 나와 스포일러 단서가 아니므로 제외
    books = pd.read_csv(ROOT / "data" / "processed" / "books.csv", dtype={"book_id": str}, keep_default_na=False)
    banned = {}
    for r in books.itertuples():
        toks = set(tokenize(f"{r.title_full} {r.author}"))
        banned[r.book_id] = toks | {t + "'s" for t in toks}
    keep = [w not in banned.get(b, ()) for b, w in zip(table.book_id, table.word)]
    print(f"제목·저자 단어 제외: {len(table) - sum(keep):,}쌍")
    table = table[keep]
    table = table[table.book_id.isin(sample_ids)]
    table.to_parquet(ROOT / "data" / "processed" / "item_spec.parquet")

    # 확인용: 평점 수가 많은 책 5권의 작품 고유 단어
    books["ratings_count"] = pd.to_numeric(books.ratings_count, errors="coerce").fillna(0)
    popular = books[books.book_id.isin(sample_ids)].nlargest(5, "ratings_count")
    for r in popular.itertuples():
        top = table[table.book_id == r.book_id].nlargest(12, "score").word.tolist()
        print(f"{r.title_full[:40]}: {top}")


if __name__ == "__main__":
    main()
