"""spaCy로 본 스포일러 문장의 영어 문법적 특징.

eda.py의 정규식 근사(문장 중간 대문자 = 고유명사, he/she + 동사-s = 현재형)를
spaCy의 품사 태깅·개체명 인식(NER)·의존 구문 분석으로 다시 측정한다.

1. 주어가 누구인가: 문장의 중심 동사(ROOT)의 주어(nsubj)를
   나/우리 · 등장인물(he/she/they, 인물 개체명, 고유명사) · 책/작가 · 기타로 분류
2. 시제: 중심 동사의 형태(VBZ/VBP = 현재, VBD = 과거, will/would 등 조동사 = 미래·가정)
3. 누가 무엇을 했나: (주어, 동사 원형) 쌍의 log-odds 비교. 인물 이름은 [인물]로 묶는다
4. 정규식 vs spaCy: 고유명사 추정 정규식이 PERSON 개체명·PROPN 품사와 얼마나 일치하는지
   (뉴스로 학습된 NER은 Katniss, Dumbledore 같은 소설 속 이름을 자주 놓치므로 PROPN도 함께 본다)

출력: figures/10_subject_tense.png, figures/11_subject_verb.png, results/linguistic_stats.json

사용법:
    python -m spacy download en_core_web_md
    python src/linguistic.py --n 25000   # 클래스별 문장 수 (약 3~5분)
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spacy

import plot_style as ps
from eda import MID_CAP_RE, log_odds_dirichlet

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "sentences.csv.gz"
FIG = ROOT / "figures"
RES = ROOT / "results"

FIRST = {"i", "we", "me", "us"}
CHAR_PRON = {"he", "she", "they", "him", "her", "them"}
BOOK_WORDS = {"book", "novel", "story", "series", "author", "writer", "writing", "plot", "ending",
              "character", "characters", "this", "it", "that", "chapter", "sequel", "trilogy"}
FUTURE_MD = {"will", "would", "'ll", "wo", "shall"}

SUBJ_ORDER = ["나/우리 (I, we)", "등장인물 (he, she, 이름)", "책/작가 (it, this book)", "기타", "주어 없음"]
TENSE_ORDER = ["현재형 (dies, finds)", "과거형 (died, found)", "will/would", "기타"]


def root_of(sent):
    return next((t for t in sent if t.dep_ == "ROOT"), None)


def subject_of(root):
    for c in root.children:
        if c.dep_ in ("nsubj", "nsubjpass"):
            return c
    # "I loved it and couldn't put it down" 처럼 등위 동사면 첫 동사의 주어를 따라간다
    if root.dep_ == "conj":
        return subject_of(root.head)
    return None


def subj_class(subj):
    if subj is None:
        return "주어 없음"
    w = subj.lower_
    if w in FIRST:
        return "나/우리 (I, we)"
    if w in CHAR_PRON or subj.ent_type_ == "PERSON" or subj.pos_ == "PROPN":
        return "등장인물 (he, she, 이름)"
    if w in BOOK_WORDS or subj.lemma_.lower() in BOOK_WORDS:
        return "책/작가 (it, this book)"
    return "기타"


def subj_key(subj):
    """(주어, 동사) 쌍에 쓸 주어 표기. 인물 이름은 하나로 묶는다."""
    if subj.ent_type_ == "PERSON" or (subj.pos_ == "PROPN" and subj.lower_ not in BOOK_WORDS):
        return "[인물]"
    w = subj.lower_
    if w in FIRST | CHAR_PRON | BOOK_WORDS | {"you", "everyone", "nobody", "everything", "nothing"}:
        return {"him": "he", "her": "she", "them": "they", "me": "i", "us": "we"}.get(w, w)
    return None


def tense_class(root):
    aux = [c for c in root.children if c.dep_ in ("aux", "auxpass")]
    if any(a.lower_ in FUTURE_MD for a in aux):
        return "will/would"
    tagged = aux[0] if aux else root  # "has been killed" → has(VBZ), "was killed" → was(VBD)
    if tagged.tag_ in ("VBZ", "VBP"):
        return "현재형 (dies, finds)"
    if tagged.tag_ == "VBD":
        return "과거형 (died, found)"
    return "기타"


def analyze(texts, nlp, n_process):
    rows = []
    for doc in nlp.pipe(texts, batch_size=512, n_process=n_process):
        root = root_of(doc)
        has_person = any(e.label_ == "PERSON" for e in doc.ents)
        has_propn = any(t.pos_ == "PROPN" for t in doc)
        if root is None:
            rows.append(("주어 없음", "기타", None, has_person, has_propn))
            continue
        subj = subject_of(root)
        pair = None
        if subj is not None and root.pos_ in ("VERB", "AUX"):
            k = subj_key(subj)
            if k:
                pair = f"{k} {root.lemma_.lower()}"
        rows.append((subj_class(subj), tense_class(root), pair, has_person, has_propn))
    return pd.DataFrame(rows, columns=["subj", "tense", "pair", "has_person", "has_propn"])


def stacked(ax, table, order, colors, title):
    left = np.zeros(len(table))
    for cat, color in zip(order, colors):
        v = table[cat].values * 100
        ax.barh(range(len(table)), v, left=left, color=color, height=0.6, label=cat,
                edgecolor=ps.SURFACE, linewidth=1.5)
        for i, (start, x) in enumerate(zip(left, v)):
            if x >= 6:
                ax.text(start + x / 2, i, f"{x:.0f}%", ha="center", va="center", fontsize=9.5,
                        color="white" if color not in ("#d9d8d3", "#ecebe7") else ps.TEXT)
        left += v
    ax.set_yticks(range(len(table)), table.index)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.grid(False)
    ax.set_title(title, fontsize=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=len(order), fontsize=8.5,
              handlelength=1, columnspacing=1)


def fig_subject_tense(feats, labels):
    names = {1: "스포일러 문장", 0: "일반 문장"}
    subj = pd.crosstab(labels.map(names), feats.subj, normalize="index").reindex(
        index=["스포일러 문장", "일반 문장"], columns=SUBJ_ORDER, fill_value=0)
    tense = pd.crosstab(labels.map(names), feats.tense, normalize="index").reindex(
        index=["스포일러 문장", "일반 문장"], columns=TENSE_ORDER, fill_value=0)

    fig, axes = plt.subplots(2, 1, figsize=(9, 5.6))
    stacked(axes[0], subj, SUBJ_ORDER, [ps.CLEAN, ps.SPOILER, "#1baf7a", "#d9d8d3", "#ecebe7"],
            "중심 동사의 주어는 누구인가 (의존 구문 분석: nsubj)")
    stacked(axes[1], tense, TENSE_ORDER, [ps.SPOILER, ps.CLEAN, "#eda100", "#d9d8d3"],
            "중심 동사의 시제 (품사 태그: VBZ/VBP, VBD, MD) → 차이 없음")
    fig.suptitle("spaCy로 본 문법 차이: 주어는 다르지만(인물 ↑, 책 ↓) 시제는 같다",
                 x=0.01, ha="left", fontweight="bold", color=ps.TEXT)
    ps.save(fig, FIG / "10_subject_tense.png")
    return {"subject": subj.round(4).to_dict(orient="index"), "tense": tense.round(4).to_dict(orient="index")}


def fig_pairs(feats, labels, k=14):
    ca = Counter(feats.pair[(labels == 1).values].dropna())
    cb = Counter(feats.pair[(labels == 0).values].dropna())
    prior = Counter({w: c for w, c in (ca + cb).items() if c >= 15})
    z = pd.Series(log_odds_dirichlet(ca, cb, prior, alpha0=1000)).sort_values()
    top_sp, top_cl = z.tail(k)[::-1], z.head(k)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5.4))
    for ax, ser, color, title in [
        (axes[0], top_cl, ps.CLEAN, "일반 문장에 특징적인 (주어, 동사)"),
        (axes[1], top_sp, ps.SPOILER, "스포일러 문장에 특징적인 (주어, 동사)"),
    ]:
        ax.barh(range(len(ser)), ser.abs().values, color=color, height=0.7)
        ax.set_yticks(range(len(ser)), ser.index)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("log-odds z-score (|z|)")
    fig.suptitle("누가 무엇을 했나: 의존 구문에서 뽑은 (주어, 동사 원형) 쌍",
                 x=0.01, ha="left", fontweight="bold", color=ps.TEXT)
    ps.save(fig, FIG / "11_subject_verb.png")
    return {"spoiler": top_sp.round(2).to_dict(), "clean": top_cl.round(2).to_dict()}


def regex_vs_ner(texts, feats):
    """정규식 고유명사 추정이 spaCy PERSON 개체명과 얼마나 일치하는가."""
    rx = texts.str.contains(MID_CAP_RE).values
    ner = feats.has_person.values
    return {
        "ner_person_rate": round(float(ner.mean()), 4),
        "regex_propn_rate": round(float(rx.mean()), 4),
        "regex_recall_of_person": round(float((rx & ner).sum() / max(ner.sum(), 1)), 4),
        "regex_precision_for_person": round(float((rx & ner).sum() / max(rx.sum(), 1)), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=25000, help="클래스별 문장 수")
    ap.add_argument("--n-process", type=int, default=4)
    args = ap.parse_args()

    ps.apply()
    plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    df = pd.read_csv(DATA, keep_default_na=False)
    train = df[df.split == "train"]
    sample = pd.concat([g.sample(min(args.n, len(g)), random_state=0) for _, g in train.groupby("label")])
    sample = sample.reset_index(drop=True)

    nlp = spacy.load("en_core_web_md")
    print(f"spaCy {spacy.__version__} / {nlp.meta['name']} · 문장 {len(sample):,}개 분석 중...", flush=True)
    feats = analyze(sample.text.tolist(), nlp, args.n_process)

    stats = {"n_sentences": len(sample)}
    stats.update(fig_subject_tense(feats, sample.label))
    stats["pairs"] = fig_pairs(feats, sample.label)
    for col in ("has_person", "has_propn"):
        stats[col + "_rate"] = {
            "spoiler": round(float(feats[col][sample.label == 1].mean()), 4),
            "clean": round(float(feats[col][sample.label == 0].mean()), 4),
        }
    stats["regex_vs_ner"] = regex_vs_ner(sample.text, feats)

    with open(RES / "linguistic_stats.json", "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in stats.items() if k != "pairs"}, indent=2, ensure_ascii=False))
    print("spoiler pairs:", list(stats["pairs"]["spoiler"]))
    print("clean pairs:", list(stats["pairs"]["clean"]))


if __name__ == "__main__":
    main()
