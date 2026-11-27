"""책의 대표 장르 결정.

goodreads_book_genres_initial의 장르는 사용자 선반 이름을 10개 대분류로 묶은 득표 수다.
거의 모든 소설에 'fiction'이 최다 득표로 붙으므로, fiction을 제외한 최다 득표 장르를 대표 장르로 쓴다.
"""

import gzip
import json
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "goodreads_book_genres_initial.json.gz"

SHORT = {
    "fantasy, paranormal": "판타지",
    "young-adult": "YA(청소년)",
    "romance": "로맨스",
    "mystery, thriller, crime": "추리·스릴러",
    "history, historical fiction, biography": "역사·전기",
    "comics, graphic": "만화",
    "non-fiction": "논픽션",
    "children": "아동",
    "fiction": "일반 소설",
    "poetry": "시",
}


def primary_genres(book_ids):
    ids = {str(b) for b in book_ids}
    out = {}
    with gzip.open(RAW, "rt") as f:
        for line in f:
            g = json.loads(line)
            if g["book_id"] in ids and g["genres"]:
                ranked = [k for k, _ in sorted(g["genres"].items(), key=lambda kv: -kv[1]) if k != "fiction"]
                out[g["book_id"]] = SHORT.get(ranked[0] if ranked else "fiction")
    return out
