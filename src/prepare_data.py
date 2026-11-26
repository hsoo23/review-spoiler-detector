"""Goodreads 스포일러 데이터셋에서 리뷰를 샘플링해 문장 단위 데이터로 펼친다.

원본: https://mengtingwan.github.io/data/goodreads (Wan et al., ACL 2019)
각 리뷰는 review_sentences = [[label, sentence], ...] 형태로 문장별 스포일러 라벨을 가진다.

전체 약 138만 리뷰 중 스포일러가 있는 리뷰는 소수이므로,
스포일러 포함 리뷰와 미포함 리뷰를 따로 무작위 추출(reservoir sampling)해서 섞는다.
train/test는 book_id 기준으로 나눠 같은 책의 리뷰가 양쪽에 들어가지 않게 한다.

사용법:
    python src/prepare_data.py --n-spoiler 20000 --n-clean 20000
"""

import argparse
import gzip
import hashlib
import json
import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "goodreads_reviews_spoiler.json.gz"
OUT_DIR = ROOT / "data" / "processed"


def reservoir_sample(path, n_spoiler, n_clean, seed):
    rng = random.Random(seed)
    pools = {True: [], False: []}
    limits = {True: n_spoiler, False: n_clean}
    seen = {True: 0, False: 0}

    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            key = bool(r["has_spoiler"])
            seen[key] += 1
            pool, k = pools[key], limits[key]
            item = {
                "review_id": r["review_id"],
                "book_id": r["book_id"],
                "rating": r["rating"],
                "has_spoiler": key,
                "sentences": r["review_sentences"],
            }
            if len(pool) < k:
                pool.append(item)
            else:
                j = rng.randrange(seen[key])
                if j < k:
                    pool[j] = item

    print(f"원본 리뷰 수: 스포일러 포함 {seen[True]:,} / 미포함 {seen[False]:,}")
    return pools[True] + pools[False], seen


def split_of(book_id, test_ratio=0.2):
    h = int(hashlib.md5(book_id.encode()).hexdigest(), 16)
    return "test" if (h % 1000) / 1000 < test_ratio else "train"


def flatten(reviews):
    rows = []
    for r in reviews:
        sents = [(int(lbl), s.strip()) for lbl, s in r["sentences"] if s.strip()]
        n = len(sents)
        for i, (lbl, text) in enumerate(sents):
            rows.append(
                {
                    "review_id": r["review_id"],
                    "book_id": r["book_id"],
                    "rating": r["rating"],
                    "review_has_spoiler": r["has_spoiler"],
                    "sent_idx": i,
                    "n_sents": n,
                    "rel_pos": i / (n - 1) if n > 1 else 0.0,
                    "label": lbl,
                    "text": text,
                    "split": split_of(r["book_id"]),
                }
            )
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-spoiler", type=int, default=20000)
    ap.add_argument("--n-clean", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    reviews, seen = reservoir_sample(RAW, args.n_spoiler, args.n_clean, args.seed)
    df = flatten(reviews)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "sentences.csv.gz", index=False)
    with open(OUT_DIR / "source_stats.json", "w") as f:
        json.dump({"reviews_with_spoiler": seen[True], "reviews_without_spoiler": seen[False]}, f, indent=2)

    print(f"샘플 리뷰 {len(reviews):,}개 → 문장 {len(df):,}개")
    print(df.groupby("split")["label"].agg(["count", "mean"]).rename(columns={"mean": "spoiler_ratio"}))


if __name__ == "__main__":
    main()
