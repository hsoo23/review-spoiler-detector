"""문장 단위 스포일러 분류기 학습·평가.

규칙 기반 → 문장만(TF-IDF+LR) → +위치 → +문맥 → +작품 고유 단어 순서로 특징을 늘려 가며 비교한다.
1단계(TF-IDF+LR)는 책 단위 3-fold out-of-fold 확률로 2단계 학습 데이터를 만들고,
2단계(Gradient Boosting)는 1단계 확률과 위치·문맥·작품 특징을 받는다.

출력: models/spoiler_v2.joblib, results/metrics.json, results/error_examples.json, figures/05,06,09

사용법:
    python src/train.py               # 전체 (약 20분)
    python src/train.py --reuse-stage1  # 1단계 결과 캐시를 재사용해 2단계만 다시 학습 (약 2분)
"""

import argparse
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
from item_specificity import lookup_from_frame
from model import ITEM_COLS, VARIANTS, SpoilerModelV2, best_threshold, stage2_features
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


def fig_pr(y, curves, rule_pred):
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for (name, prob), color in zip(curves.items(), ["#2a78d6", "#1baf7a", "#eda100", ps.SPOILER]):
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
    ax.legend(loc="upper right", fontsize=8.5)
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


def fig_ablation(results, final_name):
    names = list(results)
    f1 = [results[k]["f1"] for k in names]
    colors = [ps.SPOILER if k == final_name else ps.NEUTRAL if k.startswith(("규칙", "(참고)")) else ps.CLEAN
              for k in names]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.barh(range(len(names)), f1, color=colors, height=0.6)
    for i, v in enumerate(f1):
        ax.text(v + 0.008, i, f"{v:.3f}", va="center", fontsize=10, color=ps.TEXT)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlim(0, max(f1) * 1.2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("F1 (테스트셋, 처음 보는 책)")
    ax.set_title("문맥(앞뒤 문장)을 볼 때 가장 크게 오른다")
    ps.save(fig, FIG / "09_ablation.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-stage1", action="store_true")
    args = ap.parse_args()

    ps.apply()
    plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    for d in (FIG, RES, MODELS):
        d.mkdir(exist_ok=True)

    df = pd.read_csv(DATA, keep_default_na=False, dtype={"book_id": str})  # "NA" 같은 문장을 결측값으로 읽지 않도록
    train = df[df.split == "train"].reset_index(drop=True)
    test = df[df.split == "test"].reset_index(drop=True)
    y = test.label.values
    print(f"train {len(train):,} / test {len(test):,} 문장, test 스포일러 비율 {y.mean():.3f}")
    item_lookup = lookup_from_frame(pd.read_parquet(ROOT / "data" / "processed" / "item_spec.parquet"))

    cache = RES / "stage1_cache.joblib"
    if args.reuse_stage1 and cache.exists():
        stage1, oof, p_test = joblib.load(cache)
        print("1단계 캐시 사용")
    else:
        base = SpoilerModelV2()
        oof = base.oof_stage1(train)
        stage1 = base.fit_stage1(train).stage1
        p_test = stage1.predict_proba(test.text, None, None)
        joblib.dump((stage1, oof, p_test), cache)

    f_train = stage2_features(train, oof, item_lookup)
    f_test = stage2_features(test, p_test, item_lookup)

    results = {}
    rule_pred = test.text.map(has_cue).astype(int).values
    results["규칙 기반 (단서 단어)"] = metrics(y, None, rule_pred)

    probs, models = {}, {}
    for name, cols in VARIANTS.items():
        m = SpoilerModelV2(cols=cols)
        m.stage1 = stage1
        m.fit_stage2(f_train, train.label.values, train.book_id.values)
        prob = m.stage2.predict_proba(f_test[cols])[:, 1]
        results[name] = metrics(y, prob, (prob >= m.threshold).astype(int))
        results[name]["threshold"] = round(m.threshold, 3)
        probs[name], models[name] = prob, m
        print(f"  {name}: F1 {results[name]['f1']:.3f}, ROC-AUC {results[name]['roc_auc']:.3f}")

    final_name = list(VARIANTS)[-1]
    final = models[final_name]
    # 책 정보가 없을 때(직접 입력 모드)의 성능도 따로 기록
    no_item = f_test[final.cols].copy()
    no_item[ITEM_COLS] = np.nan
    p_no_item = final.stage2.predict_proba(no_item)[:, 1]
    results["(참고) 최종 모델, 책 정보 없이"] = metrics(y, p_no_item, (p_no_item >= final.threshold).astype(int))

    print(pd.DataFrame(results).T.to_string())

    pred = (probs[final_name] >= final.threshold).astype(int)
    test.assign(**{f"prob_{i}": p for i, p in enumerate(probs.values())}, rule=rule_pred) \
        .to_csv(RES / "test_predictions.csv.gz", index=False)
    fig_pr(y, probs, rule_pred)
    cm = fig_confusion(y, pred, "최종 모델")
    fig_ablation(results, final_name)

    t = test.assign(prob=probs[final_name], pred=pred)
    errors = {
        "false_negative": t[(t.label == 1) & (t.pred == 0)].nsmallest(15, "prob")[["text", "prob"]].to_dict("records"),
        "false_positive": t[(t.label == 0) & (t.pred == 1)].nlargest(15, "prob")[["text", "prob"]].to_dict("records"),
    }
    with open(RES / "metrics.json", "w") as f:
        json.dump({"test": results, "confusion_matrix": cm}, f, indent=2, ensure_ascii=False)
    with open(RES / "error_examples.json", "w") as f:
        json.dump(errors, f, indent=2, ensure_ascii=False)
    joblib.dump(final, MODELS / "spoiler_v2.joblib")
    print("저장 완료: models/spoiler_v2.joblib")


def redraw_ablation():
    """학습 없이 results/metrics.json으로 09번 그림만 다시 그린다."""
    ps.apply()
    plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
    results = json.load(open(RES / "metrics.json"))["test"]
    fig_ablation(results, list(VARIANTS)[-1])


if __name__ == "__main__":
    main()
