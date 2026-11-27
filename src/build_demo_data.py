"""'책 선택' 데모용 데이터: 테스트셋 책(모델이 학습 때 보지 못한 책)의 리뷰와 정답 라벨.

원본에서 테스트 분할에 속한 책 중 스포일러 리뷰가 충분한 인기 도서를 골라,
책마다 스포일러 포함 리뷰와 미포함 리뷰를 일부씩 가져온다.

출력: data/demo/books.csv, data/demo/reviews.csv.gz (git에 포함되는 작은 파일)

사용법:
    python src/build_demo_data.py --n-books 60
"""

import argparse
import gzip
import json
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd

from genres import primary_genres
from prepare_data import RAW, split_of

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "demo"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-books", type=int, default=60)
    ap.add_argument("--max-spoiler", type=int, default=25)
    ap.add_argument("--max-clean", type=int, default=15)
    args = ap.parse_args()
    rng = random.Random(0)

    books = pd.read_csv(ROOT / "data" / "processed" / "books.csv", dtype={"book_id": str})
    test_books = set(books.book_id[books.book_id.map(split_of) == "test"])

    by_book = defaultdict(lambda: {True: [], False: []})
    with gzip.open(RAW, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["book_id"] in test_books:
                by_book[r["book_id"]][bool(r["has_spoiler"])].append(r)

    cand = books[books.book_id.isin([b for b, v in by_book.items() if len(v[True]) >= 10])]
    chosen = cand.sort_values("ratings_count", ascending=False).head(args.n_books)

    rows = []
    for b in chosen.book_id:
        picked = rng.sample(by_book[b][True], min(args.max_spoiler, len(by_book[b][True])))
        picked += rng.sample(by_book[b][False], min(args.max_clean, len(by_book[b][False])))
        for r in picked:
            sents = [(int(l), s.strip()) for l, s in r["review_sentences"] if s.strip()]
            for i, (lbl, text) in enumerate(sents):
                rows.append({"book_id": b, "review_id": r["review_id"], "rating": r["rating"],
                             "sent_idx": i, "n_sents": len(sents), "label": lbl, "text": text})

    genre_of = primary_genres(chosen.book_id)
    meta = chosen.assign(genre=chosen.book_id.map(genre_of))[
        ["book_id", "title_full", "author", "genre", "publication_year", "image_url", "ratings_count"]
    ].rename(columns={"title_full": "title"})

    OUT.mkdir(parents=True, exist_ok=True)
    meta.to_csv(OUT / "books.csv", index=False)
    rv = pd.DataFrame(rows)
    rv.to_csv(OUT / "reviews.csv.gz", index=False)
    print(f"책 {len(meta)}권, 리뷰 {rv.review_id.nunique():,}개, 문장 {len(rv):,}개 (스포일러 {rv.label.mean():.1%})")
    print(meta[["title", "genre"]].head(20).to_string())


if __name__ == "__main__":
    main()
