"""'책 둘러보기' 데모용 카탈로그: 인기 도서 N권의 리뷰 + 미리 계산한 스포일러 확률.

원본 스포일러 데이터셋에서 리뷰가 충분한 인기 도서를 골라 책마다 스포일러 포함·미포함 리뷰를 일부씩 가져오고,
학습된 모델로 문장별 확률을 미리 계산해 둔다 (앱에서 책을 고르면 바로 뜨도록).

정직한 데모를 위한 규칙
- 학습에 쓰인 리뷰(prepare_data 샘플 중 train 분할)는 하나도 넣지 않는다 → 데모의 모든 리뷰는 모델이 처음 보는 리뷰
- 책 자체는 학습셋 책(train)과 테스트셋 책(test)이 섞인다. books.csv의 split 열로 구분해 앱에 배지로 표시한다

출력: data/demo/books.csv, data/demo/reviews.csv.gz, data/demo/item_spec.csv.gz (git에 포함)

사용법:
    python src/build_demo_data.py --n-books 1000
"""

import argparse
import gzip
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import joblib
import pandas as pd

from genres import primary_genres
from item_specificity import build as build_item_spec
from item_specificity import lookup_from_frame
from prepare_data import RAW, split_of
from textutils import tokenize

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "demo"
ITEM_TOP = 150  # 데모 용량을 줄이기 위해 책마다 작품 고유 단어 상위 150개만 저장


def load_reviews(book_ids, exclude):
    by_book = defaultdict(lambda: {True: [], False: []})
    with gzip.open(RAW, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["book_id"] in book_ids and r["review_id"] not in exclude:
                by_book[r["book_id"]][bool(r["has_spoiler"])].append(r)
    return by_book


def item_spec_for(books, all_ids, reviews_per_book=30):
    """학습 때와 같은 방식(IIF는 전체 책 기준, 제목·저자 단어 제외)으로 계산."""
    table = build_item_spec(all_ids, reviews_per_book)
    table = table[table.book_id.isin(set(books.book_id))]
    banned = {r.book_id: set(tokenize(f"{r.title_full} {r.author}")) for r in books.itertuples()}
    banned = {b: t | {w + "'s" for w in t} for b, t in banned.items()}
    return table[[w not in banned.get(b, ()) for b, w in zip(table.book_id, table.word)]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-books", type=int, default=1000)
    ap.add_argument("--min-spoiler", type=int, default=5, help="책마다 필요한 최소 스포일러 리뷰 수")
    ap.add_argument("--max-spoiler", type=int, default=15)
    ap.add_argument("--max-clean", type=int, default=15)
    args = ap.parse_args()
    rng = random.Random(0)

    sample = pd.read_csv(ROOT / "data" / "processed" / "sentences.csv.gz",
                         usecols=["review_id", "split"], dtype=str).drop_duplicates()
    train_reviews = set(sample.review_id[sample.split == "train"])
    print(f"학습에 쓰인 리뷰 {len(train_reviews):,}개는 데모에서 제외")

    books = pd.read_csv(ROOT / "data" / "processed" / "books.csv", dtype={"book_id": str}, keep_default_na=False)
    books = books[(books.title_full != "") & (books.author != "")]
    books["ratings_count"] = pd.to_numeric(books.ratings_count, errors="coerce").fillna(0)
    by_book = load_reviews(set(books.book_id), train_reviews)

    ok = {b for b, v in by_book.items() if len(v[True]) >= args.min_spoiler and len(v[False]) >= 3}
    chosen = books[books.book_id.isin(ok)].sort_values("ratings_count", ascending=False)
    # 같은 제목의 다른 판본은 가장 인기 있는 하나만
    chosen = chosen.drop_duplicates("title_full").head(args.n_books).copy()

    rows = []
    for b in chosen.book_id:
        picked = rng.sample(by_book[b][True], min(args.max_spoiler, len(by_book[b][True])))
        picked += rng.sample(by_book[b][False], min(args.max_clean, len(by_book[b][False])))
        for r in picked:
            sents = [(int(lbl), s.strip()) for lbl, s in r["review_sentences"] if s.strip()]
            for i, (lbl, text) in enumerate(sents):
                rows.append({"book_id": b, "review_id": r["review_id"], "rating": r["rating"],
                             "sent_idx": i, "n_sents": len(sents), "label": lbl, "text": text})
    rv = pd.DataFrame(rows)

    all_ids = set((ROOT / "data" / "raw" / "spoiler_book_ids.txt").read_text().split())
    item = item_spec_for(chosen, all_ids)

    print("문장별 스포일러 확률 계산 중...", flush=True)
    model = joblib.load(ROOT / "models" / "spoiler_v2.joblib")
    rv["prob"] = model.predict_df(rv, lookup_from_frame(item)).round(4)

    genre_of = primary_genres(chosen.book_id)
    chosen["genre"] = chosen.book_id.map(genre_of).fillna("일반 소설")
    chosen["split"] = chosen.book_id.map(split_of)
    stats = rv.groupby("book_id").agg(n_reviews=("review_id", "nunique"))
    meta = chosen.join(stats, on="book_id")[
        ["book_id", "title_full", "author", "genre", "publication_year", "image_url",
         "ratings_count", "average_rating", "split", "n_reviews"]
    ].rename(columns={"title_full": "title"})
    meta["ratings_count"] = meta.ratings_count.astype(int)

    OUT.mkdir(parents=True, exist_ok=True)
    meta.to_csv(OUT / "books.csv", index=False)
    rv.to_csv(OUT / "reviews.csv.gz", index=False)
    # 확률은 전체 표로 계산했고, 저장은 앱 표시·직접 입력용으로 상위 단어만
    small = item.sort_values("score", ascending=False).groupby("book_id").head(ITEM_TOP)
    small.assign(score=small.score.round(4)).to_csv(OUT / "item_spec.csv.gz", index=False)
    print(f"책 {len(meta)}권 (테스트셋 {(meta.split == 'test').sum()}권), 리뷰 {rv.review_id.nunique():,}개, "
          f"문장 {len(rv):,}개 (스포일러 {rv.label.mean():.1%})")
    print(meta[["title", "genre", "split"]].head(20).to_string())


if __name__ == "__main__":
    sys.exit(main())
