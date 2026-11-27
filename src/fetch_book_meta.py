"""스포일러 데이터셋에 등장하는 책의 메타데이터(제목, 저자, 표지, 장르)만 추출한다.

goodreads_books.json.gz(약 2GB)는 디스크에 저장하지 않고 스트리밍으로 읽으면서 필요한 책만 남긴다.
장르는 goodreads_book_genres_initial.json.gz(사용자 선반 이름 기반 10개 대분류)를 쓴다.

data/raw/spoiler_book_ids.txt(스포일러 데이터셋의 book_id 목록)와 장르 파일이 없으면 먼저 만든다/받는다.

사용법:
    python src/fetch_book_meta.py
"""

import gzip
import json
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "books.csv"
BASE = "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/"


def stream_books(ids):
    keep = {}
    with urllib.request.urlopen(BASE + "goodreads_books.json.gz") as resp:
        with gzip.GzipFile(fileobj=resp) as gz:
            for n, line in enumerate(gz, 1):
                b = json.loads(line)
                if b["book_id"] in ids:
                    keep[b["book_id"]] = {
                        "book_id": b["book_id"],
                        "title": b.get("title_without_series") or b.get("title"),
                        "title_full": b.get("title"),
                        "author_id": (b.get("authors") or [{}])[0].get("author_id"),
                        "image_url": b.get("image_url"),
                        "publication_year": b.get("publication_year"),
                        "ratings_count": b.get("ratings_count"),
                        "average_rating": b.get("average_rating"),
                        "description": (b.get("description") or "")[:1000],
                    }
                if n % 200_000 == 0:
                    print(f"  {n:,}권 읽음, {len(keep):,}권 확보", flush=True)
    return keep


def load_genres(ids):
    out = {}
    with gzip.open(RAW / "goodreads_book_genres_initial.json.gz", "rt") as f:
        for line in f:
            g = json.loads(line)
            if g["book_id"] in ids and g["genres"]:
                ranked = sorted(g["genres"].items(), key=lambda kv: -kv[1])
                out[g["book_id"]] = {"genre": ranked[0][0], "genres_all": "|".join(k for k, _ in ranked)}
    return out


def load_authors(author_ids):
    names = {}
    with urllib.request.urlopen(BASE + "goodreads_book_authors.json.gz") as resp:
        with gzip.GzipFile(fileobj=resp) as gz:
            for line in gz:
                a = json.loads(line)
                if a["author_id"] in author_ids:
                    names[a["author_id"]] = a["name"]
    return names


def ensure_inputs():
    ids_path = RAW / "spoiler_book_ids.txt"
    if not ids_path.exists():
        ids = set()
        with gzip.open(RAW / "goodreads_reviews_spoiler.json.gz", "rt", encoding="utf-8") as f:
            for line in f:
                i = line.find('"book_id": "') + 12
                ids.add(line[i:line.index('"', i)])
        ids_path.write_text("\n".join(sorted(ids)))
    genres = RAW / "goodreads_book_genres_initial.json.gz"
    if not genres.exists():
        urllib.request.urlretrieve(BASE + genres.name, genres)
    return set(ids_path.read_text().split())


def main():
    ids = ensure_inputs()
    print(f"대상 책 {len(ids):,}권")
    books = stream_books(ids)
    genres = load_genres(ids)
    authors = load_authors({b["author_id"] for b in books.values() if b["author_id"]})

    df = pd.DataFrame(books.values())
    df["author"] = df.author_id.map(authors)
    g = pd.DataFrame.from_dict(genres, orient="index").rename_axis("book_id").reset_index()
    df = df.merge(g, on="book_id", how="left")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"저장: {OUT} ({len(df):,}권, 장르 있음 {df.genre.notna().sum():,}권)")


if __name__ == "__main__":
    main()
