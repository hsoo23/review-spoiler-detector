"""문장 단위 스포일러 분류기: 규칙 기반 → TF-IDF+LR → TF-IDF+LR+위치 특징 비교.

출력: models/spoiler_lr.joblib, results/metrics.json, figures/05_*.png

사용법:
    python src/train.py
"""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)

import plot_style as ps
from model import SpoilerModel
from textutils import has_cue

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "sentences.csv.gz"
FIG = ROOT / "figures"
RES = ROOT / "results"
MODELS = ROOT / "models"


def metrics(y, prob, pred):
    return {
        "precision": round(precision_score(y, pred, zero_division=0), 4),
        "recall": round(recall_score(y, pred), 4),
        "f1": round(f1_score(y, pred), 4),
        "roc_auc": round(roc_auc_score(y, prob), 4) if prob is not None else None,
        "pr_auc": round(average_precision_score(y, prob), 4) if prob is not None else None,
    }


def best_threshold(y, prob):
    p, r, t = precision_recall_curve(y, prob)
    f1 = 2 * p * r / np.clip(p + r, 1e-9, None)
    return float(t[np.argmax(f1[:-1])])


def train_eval(train, test, use_position):
    # 학습 데이터의 15%를 검증용으로 떼서 임계값(threshold)을 정한다 (책 단위 분리 유지)
    books = train.book_id.unique()
    rng = np.random.default_rng(0)
    val_books = set(rng.choice(books, size=int(len(books) * 0.15), replace=False))
    tr, va = train[~train.book_id.isin(val_books)], train[train.book_id.isin(val_books)]

    m = SpoilerModel(use_position=use_position).fit(tr.text, tr.rel_pos, tr.n_sents, tr.label)
    m.threshold = best_threshold(va.label, m.predict_proba(va.text, va.rel_pos, va.n_sents))

    # 최종 모델은 전체 학습 데이터로 다시 학습하고, 검증에서 정한 임계값을 유지한다
    th = m.threshold
    m = SpoilerModel(use_position=use_position).fit(train.text, train.rel_pos, train.n_sents, train.label)
    m.threshold = th
    prob = m.predict_proba(test.text, test.rel_pos, test.n_sents)
    return m, prob


def fig_pr(y, curves, rule_pred):
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for (name, prob), color in zip(curves.items(), [ps.CLEAN, ps.SPOILER]):
        p, r, _ = precision_recall_curve(y, prob)
        ax.plot(r, p, color=color, label=f"{name} (PR-AUC {average_precision_score(y, prob):.2f})")
    # 규칙 기반은 확률이 아니라 예/아니오만 내므로 곡선이 아닌 점 하나
    rp, rr = precision_score(y, rule_pred), recall_score(y, rule_pred)
    ax.plot([rr], [rp], "o", color=ps.NEUTRAL, markersize=9, markeredgecolor=ps.SURFACE,
            markeredgewidth=2, label="규칙 기반 (단서 단어)")
    ax.axhline(y.mean(), color=ps.NEUTRAL, linestyle="--", linewidth=1)
    ax.text(0.01, y.mean() - 0.05, f"무작위로 가릴 때 ({y.mean():.2f})", color=ps.TEXT_2, fontsize=9)
    ax.set_xlabel("Recall (스포일러를 얼마나 잡아냈나)")
    ax.set_ylabel("Precision (가린 것 중 진짜 스포일러)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Precision-Recall 곡선 (테스트셋)")
    ax.legend(loc="upper right", fontsize=9)
    ps.save(fig, FIG / "05_pr_curve.png")


def fig_confusion(y, pred, name):
    cm = confusion_matrix(y, pred)
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    labels = ["일반", "스포일러"]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("예측")
    ax.set_ylabel("정답")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else ps.TEXT, fontsize=12)
    ax.set_title(f"혼동 행렬: {name}", fontsize=11)
    ps.save(fig, FIG / "06_confusion.png")
    return cm.tolist()


def main():
    ps.apply()
    plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    for d in (FIG, RES, MODELS):
        d.mkdir(exist_ok=True)

    df = pd.read_csv(DATA, keep_default_na=False)  # "NA", "null" 같은 문장을 결측값으로 읽지 않도록
    train, test = df[df.split == "train"], df[df.split == "test"]
    y = test.label.values
    print(f"train {len(train):,} / test {len(test):,} 문장, test 스포일러 비율 {y.mean():.3f}")

    results = {}

    rule_pred = test.text.map(has_cue).astype(int).values
    results["규칙 기반 (단서 단어)"] = metrics(y, None, rule_pred)

    m_text, p_text = train_eval(train, test, use_position=False)
    results["TF-IDF + LR"] = metrics(y, p_text, (p_text >= m_text.threshold).astype(int))
    results["TF-IDF + LR"]["threshold"] = round(m_text.threshold, 3)

    m_pos, p_pos = train_eval(train, test, use_position=True)
    pred_pos = (p_pos >= m_pos.threshold).astype(int)
    results["TF-IDF + LR + 위치"] = metrics(y, p_pos, pred_pos)
    results["TF-IDF + LR + 위치"]["threshold"] = round(m_pos.threshold, 3)

    print(pd.DataFrame(results).T.to_string())

    test.assign(prob_text=p_text, prob_pos=p_pos, rule=rule_pred).to_csv(RES / "test_predictions.csv.gz", index=False)
    fig_pr(y, {"TF-IDF + LR": p_text, "TF-IDF + LR + 위치": p_pos}, rule_pred)
    cm = fig_confusion(y, pred_pos, "TF-IDF + LR + 위치")

    # 오답 사례: 발표에서 한계 분석용
    t = test.assign(prob=p_pos, pred=pred_pos)
    errors = {
        "false_negative": t[(t.label == 1) & (t.pred == 0)].nsmallest(15, "prob")[["text", "prob"]].to_dict("records"),
        "false_positive": t[(t.label == 0) & (t.pred == 1)].nlargest(15, "prob")[["text", "prob"]].to_dict("records"),
    }

    with open(RES / "metrics.json", "w") as f:
        json.dump({"test": results, "confusion_matrix": cm}, f, indent=2, ensure_ascii=False)
    with open(RES / "error_examples.json", "w") as f:
        json.dump(errors, f, indent=2, ensure_ascii=False)
    joblib.dump(m_pos, MODELS / "spoiler_lr.joblib")
    print("저장 완료: models/spoiler_lr.joblib")


if __name__ == "__main__":
    main()
