"""스포일러 문장 분류 모델 (학습 스크립트와 데모 앱이 공유)."""

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def pos_features(rel_pos, n_sents):
    rel_pos = np.asarray(rel_pos, dtype=float)
    return csr_matrix(np.column_stack([rel_pos, rel_pos ** 2, np.log1p(np.asarray(n_sents, dtype=float)) / 5]))


class SpoilerModel:
    """TF-IDF(단어 1~2gram + 문자 3~5gram) + 위치 특징 + 로지스틱 회귀."""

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

    def explain(self, text, rel_pos, n_sents, k=5):
        """문장에서 스포일러 쪽으로 가장 크게 기여한 단어 n-gram."""
        xw = self.word.transform([text])
        coef = self.clf.coef_[0][: len(self.word.vocabulary_)]
        names = self.word.get_feature_names_out()
        contrib = xw.multiply(coef).tocsr()
        idx = contrib.indices[np.argsort(-contrib.data)][:k]
        return [(names[i], float(contrib[0, i])) for i in idx if contrib[0, i] > 0]
