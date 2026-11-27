"""스포일러 문장은 언어적으로 무엇이 다른가? - 탐색적 텍스트 분석.

출력: figures/*.png, results/eda_stats.json

사용법:
    python src/eda.py
"""

import gzip
import json
import math
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot_style as ps
from genres import primary_genres
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from textutils import has_cue, tokenize

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "sentences.csv.gz"
FIG = ROOT / "figures"
RES = ROOT / "results"

MID_CAP_RE = re.compile(r"(?<=[a-z,;:] )[A-Z][a-z]+")  # 문장 중간의 대문자 단어 ≈ 고유명사(인물/장소)
FIRST_PERSON_RE = re.compile(r"\b(?:I|I'm|I've|me|my)\b")
OPINION_RE = re.compile(
    r"\b(?:love|loved|like|liked|enjoy|enjoyed|recommend|boring|favorite|favourite|"
    r"stars?|rating|read|reading|writing|author|writer|book|series)\b",
    re.I,
)
PRESENT_3SG_RE = re.compile(r"\b(?:he|she|they|it)\s+\w+s\b", re.I)  # 줄거리 요약식 현재형 ("she finds")


def log_odds_dirichlet(counts_a, counts_b, prior, alpha0=None):
    """Monroe et al. (2008) informative Dirichlet prior log-odds의 z-score."""
    n_a, n_b = sum(counts_a.values()), sum(counts_b.values())
    total_prior = sum(prior.values())
    a0 = alpha0 or total_prior
    out = {}
    for w, pw in prior.items():
        a = pw / total_prior * a0
        ya, yb = counts_a.get(w, 0), counts_b.get(w, 0)
        la = math.log((ya + a) / (n_a + a0 - ya - a))
        lb = math.log((yb + a) / (n_b + a0 - yb - a))
        out[w] = (la - lb) / math.sqrt(1 / (ya + a) + 1 / (yb + a))
    return out


def fig_position(df):
    d = df[df.n_sents >= 5].copy()
    d["bin"] = np.minimum((d.rel_pos * 10).astype(int), 9)
    rates = d[d.review_has_spoiler].groupby("bin").label.mean() * 100
    x = (rates.index + 0.5) * 10

    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(x, rates.values, color=ps.SPOILER, marker="o", markersize=7,
            markeredgecolor=ps.SURFACE, markeredgewidth=2)
    peak = int(np.argmax(rates.values))
    for xi, yi in [(x[0], rates.values[0]), (x[peak], rates.values[peak]), (x[-1], rates.values[-1])]:
        ax.annotate(f"{yi:.0f}%", (xi, yi), textcoords="offset points", xytext=(0, 10),
                    ha="center", color=ps.TEXT, fontsize=10)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, max(rates.values) * 1.25)
    ax.set_xlabel("리뷰 안에서 문장의 위치 (%, 0 = 처음, 100 = 끝)")
    ax.set_ylabel("스포일러 문장 비율 (%)")
    ax.set_title("스포일러는 리뷰 후반부에 몰리고, 마지막 문장에선 줄어든다", pad=22)
    ax.text(0, 1.02, "스포일러 포함 리뷰 중 5문장 이상인 리뷰 기준 (마지막은 보통 별점/총평)",
            transform=ax.transAxes, fontsize=9, color=ps.TEXT_2, va="bottom")
    ps.save(fig, FIG / "01_position.png")
    return {f"{int(k*10)}-{int(k*10+10)}%": round(v, 2) for k, v in rates.items()}


def fig_logodds(train, k=15):
    ca, cb = Counter(), Counter()
    for text, lbl in zip(train.text, train.label):
        (ca if lbl == 1 else cb).update(tokenize(text))
    prior = ca + cb
    prior = Counter({w: c for w, c in prior.items() if c >= 20})
    # 사전분포 강도를 코퍼스 크기로 두면 소수 클래스(스포일러)가 과평활화되므로 작게 고정
    z = log_odds_dirichlet(ca, cb, prior, alpha0=1000)
    s = pd.Series(z).sort_values()
    top_sp, top_cl = s.tail(k)[::-1], s.head(k)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), sharex=False)
    for ax, ser, color, title in [
        (axes[0], top_cl, ps.CLEAN, "일반 문장에 특징적인 단어"),
        (axes[1], top_sp, ps.SPOILER, "스포일러 문장에 특징적인 단어"),
    ]:
        vals = ser.abs().values
        ax.barh(range(len(ser)), vals, color=color, height=0.7)
        ax.set_yticks(range(len(ser)), ser.index)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=12)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("log-odds z-score (|z|)")
    fig.suptitle("단어 수준 비교: Log-odds ratio (informative Dirichlet prior)",
                 x=0.01, ha="left", fontweight="bold", color=ps.TEXT)
    ps.save(fig, FIG / "02_logodds_words.png")
    return {"spoiler": top_sp.round(2).to_dict(), "clean": top_cl.round(2).to_dict()}


def fig_length(df):
    lens = df.text.map(lambda t: len(tokenize(t)))
    bins = np.arange(0, 61, 2)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for lbl, color, name in [(0, ps.CLEAN, "일반"), (1, ps.SPOILER, "스포일러")]:
        v = lens[df.label == lbl].clip(upper=60)
        ax.hist(v, bins=bins, density=True, histtype="step", color=color, linewidth=2,
                label=f"{name} (중앙값 {int(v.median())}단어)")
    ax.set_xlabel("문장 길이 (단어 수, 60 이상은 60으로 묶음)")
    ax.set_ylabel("비율 (밀도)")
    ax.set_title("문장 길이는 거의 차이가 없다 → 길이보다 '내용'이 단서")
    ax.legend()
    ps.save(fig, FIG / "03_length.png")
    return {
        "median_tokens_spoiler": float(lens[df.label == 1].median()),
        "median_tokens_clean": float(lens[df.label == 0].median()),
    }


def fig_features(df):
    feats = {
        "고유명사 추정\n(문장 중간 대문자 단어)": df.text.str.contains(MID_CAP_RE),
        "줄거리식 현재형\n(he/she/they + 동사-s)": df.text.str.contains(PRESENT_3SG_RE),
        "스포일러 단서 단어\n(dies, ending, twist…)": df.text.map(has_cue),
        "1인칭 표현\n(I, my, me)": df.text.str.contains(FIRST_PERSON_RE),
        "감상/평가 어휘\n(loved, boring, author…)": df.text.str.contains(OPINION_RE),
    }
    rows = []
    for name, mask in feats.items():
        rows.append((name, mask[df.label == 1].mean() * 100, mask[df.label == 0].mean() * 100))
    rows = pd.DataFrame(rows, columns=["feature", "spoiler", "clean"])

    y = np.arange(len(rows))
    h = 0.36
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(y - h / 2 - 0.01, rows.spoiler, height=h, color=ps.SPOILER, label="스포일러 문장")
    ax.barh(y + h / 2 + 0.01, rows.clean, height=h, color=ps.CLEAN, label="일반 문장")
    for yi, (s, c) in enumerate(zip(rows.spoiler, rows.clean)):
        ax.text(s + 0.8, yi - h / 2, f"{s:.0f}%", va="center", fontsize=9, color=ps.TEXT)
        ax.text(c + 0.8, yi + h / 2, f"{c:.0f}%", va="center", fontsize=9, color=ps.TEXT_2)
    ax.set_yticks(y, rows.feature)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("해당 특징을 가진 문장 비율 (%)")
    ax.set_title("스포일러 문장은 '인물' 이야기, 일반 문장은 '나와 책' 이야기")
    ax.set_xlim(0, max(rows.spoiler.max(), rows.clean.max()) * 1.3)
    ax.legend(loc="center right")
    ps.save(fig, FIG / "04_linguistic_features.png")
    return rows.round(2).to_dict(orient="records")


def fig_genre_rate(genre_of):
    """원본 전체(약 138만 리뷰)에서 장르별 스포일러 포함 리뷰 비율."""
    raw = ROOT / "data" / "raw" / "goodreads_reviews_spoiler.json.gz"
    rows = []
    with gzip.open(raw, "rt") as f:
        for line in f:
            i = line.find('"book_id": "') + 12
            g = genre_of.get(line[i:line.index('"', i)])
            if g:
                rows.append((g, '"has_spoiler": true' in line))
    d = pd.DataFrame(rows, columns=["genre", "has_spoiler"])
    t = d.groupby("genre").has_spoiler.agg(["mean", "size"])
    t = t[t["size"] >= 5000].sort_values("mean")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(t.index, t["mean"] * 100, color=ps.SPOILER, height=0.6)
    for yi, (m, n) in enumerate(zip(t["mean"], t["size"])):
        ax.text(m * 100 + 0.15, yi, f"{m*100:.1f}%  (리뷰 {n:,}개)", va="center", fontsize=9, color=ps.TEXT_2)
    ax.set_xlim(0, t["mean"].max() * 100 * 1.45)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("스포일러를 포함한 리뷰 비율 (%)")
    ax.set_title("어떤 장르의 리뷰가 스포일러를 많이 담나", pad=22)
    ax.text(0, 1.02, "원본 전체 리뷰 기준, 리뷰 5,000개 이상 장르", transform=ax.transAxes,
            fontsize=9, color=ps.TEXT_2, va="bottom")
    ps.save(fig, FIG / "07_genre_rate.png")
    return {g: {"spoiler_review_ratio": round(float(m), 4), "n_reviews": int(n)} for g, (m, n) in t.iterrows()}


def fig_genre_words(df, genres=("로맨스", "추리·스릴러", "판타지", "YA(청소년)", "역사·전기"), k=10):
    """장르별 스포일러 특징 단어: 해당 장르의 스포일러 문장 vs 다른 장르의 스포일러 문장.

    같은 장르의 일반 문장과 비교하면 모든 장르에서 died/killed 같은 공통 단어만 나오므로,
    '이 장르의 스포일러는 무엇에 관한 것인가'를 보려고 다른 장르의 스포일러와 비교한다.
    """
    stop = set(ENGLISH_STOP_WORDS) | {"does", "did", "yes", "guy", "didn't", "don't", "just",
                                      "really", "he's", "she's", "it's", "that's", "can't"}
    sp = df[df.label == 1]
    cnt = {g: Counter() for g in sp.genre.dropna().unique()}
    for text, g in zip(sp.text, sp.genre):
        if g in cnt:
            cnt[g].update(w for w in tokenize(text) if len(w) >= 3 and w not in stop)

    fig, axes = plt.subplots(1, len(genres), figsize=(13, 4.2))
    out = {}
    for ax, g in zip(axes, genres):
        other = sum((c for name, c in cnt.items() if name != g), Counter())
        prior = Counter({w: c for w, c in (cnt[g] + other).items() if c >= 15})
        z = pd.Series(log_odds_dirichlet(cnt[g], other, prior, alpha0=1000)).sort_values().tail(k)[::-1]
        out[g] = z.round(2).to_dict()
        ax.barh(range(k), z.values, color=ps.SPOILER, height=0.65)
        ax.set_yticks(range(k), z.index, fontsize=11)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_title(g, fontsize=12)
        ax.set_xlabel("log-odds z", fontsize=9)
    fig.suptitle("장르마다 스포일러의 내용이 다르다 (다른 장르의 스포일러 문장과 비교)",
                 x=0.01, ha="left", fontweight="bold", color=ps.TEXT)
    ps.save(fig, FIG / "08_genre_words.png")
    return out

def main():
    ps.apply()
    plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)

    df = pd.read_csv(DATA, keep_default_na=False)  # "NA", "null" 같은 문장을 결측값으로 읽지 않도록
    train = df[df.split == "train"]

    stats = {
        "n_reviews": int(df.review_id.nunique()),
        "n_books": int(df.book_id.nunique()),
        "n_sentences": int(len(df)),
        "spoiler_sentence_ratio": round(float(df.label.mean()), 4),
        "spoiler_sentence_ratio_in_spoiler_reviews": round(float(df[df.review_has_spoiler].label.mean()), 4),
    }
    stats["position"] = fig_position(df)
    stats["logodds_top"] = fig_logodds(train)
    stats["length"] = fig_length(df)
    stats["features"] = fig_features(df)

    all_ids = (ROOT / "data" / "raw" / "spoiler_book_ids.txt").read_text().split()
    genre_of = primary_genres(all_ids)
    df["genre"] = df.book_id.astype(str).map(genre_of)
    stats["genre_rate"] = fig_genre_rate(genre_of)
    stats["genre_words"] = fig_genre_words(df)

    with open(RES / "eda_stats.json", "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in stats.items() if k not in ("logodds_top", "genre_words")}, indent=2, ensure_ascii=False))
    print("spoiler words:", list(stats["logodds_top"]["spoiler"]))
    print("clean words:", list(stats["logodds_top"]["clean"]))


if __name__ == "__main__":
    main()
