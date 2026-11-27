"""스포일러 문장 분류 모델 (학습 스크립트와 데모 앱이 공유).

SpoilerModel    : 1단계. 문장 하나만 보는 TF-IDF(단어 + 문자 n-gram) + 로지스틱 회귀
SpoilerModelV2  : 2단계 스태킹. 1단계 확률 + 앞뒤 문장(문맥) + 위치 + 작품 고유 단어 점수
                  → Gradient Boosting
"""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict

from textutils import tokenize


def pos_features(rel_pos, n_sents):
    rel_pos = np.asarray(rel_pos, dtype=float)
    return csr_matrix(np.column_stack([rel_pos, rel_pos ** 2, np.log1p(np.asarray(n_sents, dtype=float)) / 5]))


def rel_position(df):
    return np.where(df.n_sents > 1, df.sent_idx / (df.n_sents - 1).clip(lower=1), 0.0)


class SpoilerModel:
    """TF-IDF(단어 1~2gram + 문자 3~5gram) + (선택) 위치 특징 + 로지스틱 회귀."""

    def __init__(self, use_position=True, C=4.0):
        self.use_position = use_position
        self.word = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200_000,
                                    sublinear_tf=True, token_pattern=r"(?u)\b\w[\w']*\b")
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5,
                                    max_features=200_000, sublinear_tf=True)
        self.clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000, solver="liblinear")
        self.threshold = 0.5

    def _X(self, texts, rel_pos, n_sents, fit=False):
        f = (lambda v, t: v.fit_transform(t)) if fit else (lambda v, t: v.transform(t))
        parts = [f(self.word, texts), f(self.char, texts)]
        if self.use_position:
            parts.append(pos_features(rel_pos, n_sents))
        return hstack(parts).tocsr()

    def fit(self, texts, rel_pos, n_sents, y):
        self.clf.fit(self._X(texts, rel_pos, n_sents, fit=True), y)
        return self

    def predict_proba(self, texts, rel_pos, n_sents):
        return self.clf.predict_proba(self._X(texts, rel_pos, n_sents))[:, 1]

    def predict_df(self, df, item_lookup=None):
        return self.predict_proba(df.text.tolist(), rel_position(df), df.n_sents.values)

    def explain(self, text, k=5):
        """문장에서 스포일러 쪽으로 가장 크게 기여한 단어 n-gram."""
        xw = self.word.transform([text])
        coef = self.clf.coef_[0][: len(self.word.vocabulary_)]
        names = self.word.get_feature_names_out()
        contrib = xw.multiply(coef).tocsr()
        idx = contrib.indices[np.argsort(-contrib.data)][:k]
        return [(names[i], float(contrib[0, i])) for i in idx if contrib[0, i] > 0]


# ---------------------------------------------------------------- 2단계 특징

POSITION_COLS = ["rel_pos", "sent_idx", "n_sents", "n_tokens"]
CONTEXT_COLS = ["p_prev", "p_next", "p_prev2", "p_next2", "max_before", "max_after", "review_mean", "review_max"]
ITEM_COLS = ["item_max", "item_top3", "item_n_high"]
ITEM_HIGH = 1.0


def item_features(texts, book_ids, item_lookup):
    out = np.full((len(texts), 3), np.nan)
    if item_lookup is None:
        return out
    for i, (t, b) in enumerate(zip(texts, book_ids)):
        table = item_lookup.get(str(b))
        if table is None:
            continue
        s = sorted((table.get(w, 0.0) for w in set(tokenize(t))), reverse=True)
        s = s or [0.0]
        out[i] = [s[0], sum(s[:3]), sum(v >= ITEM_HIGH for v in s)]
    return out


def stage2_features(df, p, item_lookup=None):
    """df: review_id, sent_idx, n_sents, text, (book_id). p: 1단계 확률. 행 순서는 df와 동일하게 유지."""
    d = pd.DataFrame({"review_id": df.review_id.values, "sent_idx": df.sent_idx.values,
                      "n_sents": df.n_sents.values, "p": p}, index=np.arange(len(df)))
    d["rel_pos"] = rel_position(d)
    d["n_tokens"] = [len(tokenize(t)) for t in df.text]
    d = d.sort_values(["review_id", "sent_idx"])
    g = d.groupby("review_id", sort=False).p
    d["p_prev"], d["p_next"] = g.shift(1), g.shift(-1)
    d["p_prev2"], d["p_next2"] = g.shift(2), g.shift(-2)
    d["max_before"] = g.transform(lambda s: s.shift(1).cummax())
    d["max_after"] = g.transform(lambda s: s[::-1].shift(1).cummax()[::-1])
    d["review_mean"], d["review_max"] = g.transform("mean"), g.transform("max")
    d = d.sort_index()
    books = df.book_id.values if "book_id" in df else [None] * len(df)
    d[ITEM_COLS] = item_features(df.text.tolist(), books, item_lookup)
    d["logit"] = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    return d


VARIANTS = {
    "문장만 (TF-IDF+LR)": ["logit"],
    "+ 위치": ["logit"] + POSITION_COLS,
    "+ 위치 + 문맥": ["logit"] + POSITION_COLS + CONTEXT_COLS,
    "+ 위치 + 문맥 + 작품 고유 단어": ["logit"] + POSITION_COLS + CONTEXT_COLS + ITEM_COLS,
}


def best_threshold(y, prob):
    from sklearn.metrics import precision_recall_curve
    p, r, t = precision_recall_curve(y, prob)
    f1 = 2 * p * r / np.clip(p + r, 1e-9, None)
    return float(t[np.argmax(f1[:-1])])


class SpoilerModelV2:
    def __init__(self, cols=None, n_folds=3, item_dropout=0.2, seed=0):
        self.cols = cols or VARIANTS["+ 위치 + 문맥 + 작품 고유 단어"]
        self.n_folds, self.item_dropout, self.seed = n_folds, item_dropout, seed
        self.stage1 = SpoilerModel(use_position=False)
        self.threshold = 0.5

    def oof_stage1(self, df, log=print):
        """책 단위 K-fold로 1단계 out-of-fold 확률을 만든다 (2단계 학습 데이터의 누수 방지)."""
        oof = np.zeros(len(df))
        for k, (tr, va) in enumerate(GroupKFold(self.n_folds).split(df, groups=df.book_id)):
            m = SpoilerModel(use_position=False).fit(df.text.iloc[tr], None, None, df.label.iloc[tr])
            oof[va] = m.predict_proba(df.text.iloc[va], None, None)
            log(f"  1단계 fold {k + 1}/{self.n_folds} 완료")
        return oof

    def fit_stage1(self, df):
        self.stage1.fit(df.text, None, None, df.label)
        return self

    def fit_stage2(self, feats, y, groups):
        X = feats[self.cols].copy()
        if self.item_dropout and any(c in self.cols for c in ITEM_COLS):
            # 책 정보 없이(직접 입력) 쓰는 경우도 학습시키기 위해 일부 행의 작품 특징을 비운다
            drop = np.random.default_rng(self.seed).random(len(X)) < self.item_dropout
            X.loc[drop, [c for c in ITEM_COLS if c in self.cols]] = np.nan
        self.stage2 = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                                                     class_weight="balanced", random_state=self.seed)
        cv = cross_val_predict(self.stage2, X, y, groups=groups, cv=GroupKFold(3), method="predict_proba")[:, 1]
        self.threshold = best_threshold(y, cv)
        self.stage2.fit(X, y)
        return self

    def predict_df(self, df, item_lookup=None):
        if "review_id" not in df:
            df = df.assign(review_id="r0")
        p = self.stage1.predict_proba(df.text.tolist(), None, None)
        feats = stage2_features(df, p, item_lookup)
        return self.stage2.predict_proba(feats[self.cols])[:, 1]

    def explain(self, text, book_id=None, item_lookup=None, k=5):
        words = self.stage1.explain(text, k)
        item = []
        if item_lookup and book_id is not None and str(book_id) in item_lookup:
            # 점수 규모가 책마다 다르므로 설명에는 '그 책의 상위 15개 고유 단어'에 드는지를 쓴다
            table = item_lookup[str(book_id)]
            top = dict(sorted(table.items(), key=lambda kv: -kv[1])[:15])
            item = sorted({(w, top[w]) for w in tokenize(text) if w in top}, key=lambda x: -x[1])[:k]
        return words, item
