"""
Phase 3 特徵工程：字元 n-gram、word+char 合併、NB-SVM、SVD 降維。
所有特徵都包在 sklearn Pipeline 裡，交叉驗證時只在訓練 fold 上 fit（避免資料洩漏）。
"""
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from src.baselines import word_tfidf
from src.data import SEED


def char_tfidf(max_features=300_000):
    """
    字元 2-5 gram：把 "stupid" 拆成 "st","stu","stup",... 等片段。
    好處：拼錯字、刻意變形（"stuuupid"、"f*ck"）仍會共用很多片段，模型還認得出來。
    char_wb 表示只在單字內部切片段（字和字之間的空白當邊界）。
    """
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=5,
                           max_features=max_features, sublinear_tf=True,
                           strip_accents="unicode", lowercase=True, dtype=np.float32)


def word_char():
    """把 word 和 char 的 TF-IDF 左右拼接在一起（共約 50 萬個特徵）。"""
    return FeatureUnion([("word", word_tfidf()), ("char", char_tfidf())])


class NBScaler(BaseEstimator, TransformerMixin):
    """
    NB-SVM 的核心（Wang & Manning 2012, "Baselines and Bigrams"）：
    對每個特徵算「在有毒留言中出現的比例 / 在無毒留言中出現的比例」取 log（r），
    再把特徵乘上 r。越偏向有毒（或無毒）的詞，權重被放得越大，
    之後交給 Logistic Regression 學，等於結合了 Naive Bayes 的先驗和線性模型的彈性。
    """
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        y = np.asarray(y)
        p = self.alpha + X[y == 1].sum(axis=0)
        q = self.alpha + X[y == 0].sum(axis=0)
        self.r_ = np.asarray(np.log((p / p.sum()) / (q / q.sum()))).ravel()
        return self

    def transform(self, X):
        return X.multiply(self.r_).tocsr() if sparse.issparse(X) else X * self.r_


def lr(C=4.0, class_weight=None):
    return LogisticRegression(C=C, solver="liblinear", max_iter=1000,
                              class_weight=class_weight, random_state=SEED)


def make_pipeline(name: str) -> Pipeline:
    """Phase 3 所有要比較的設定。名稱格式：特徵_模型_參數。"""
    # --- 正則化強度 C（越小 = 越強的正則化 = 越不容易過擬合） ---
    if name.startswith("word_lr_C"):
        return Pipeline([("feat", word_tfidf()), ("clf", lr(C=float(name.split("C")[-1])))])
    # --- 類別不平衡：balanced 會把少數類（有毒）的權重放大約 11.5 倍 ---
    if name == "word_lr_balanced":
        return Pipeline([("feat", word_tfidf()), ("clf", lr(class_weight="balanced"))])
    if name == "char_lr":
        return Pipeline([("feat", char_tfidf()), ("clf", lr())])
    if name == "wordchar_lr":
        return Pipeline([("feat", word_char()), ("clf", lr())])
    if name == "wordchar_nbsvm":
        return Pipeline([("feat", word_char()), ("nb", NBScaler()), ("clf", lr())])
    # --- SVD 降維：20 萬維壓到 k 維（類似文字版的 PCA，又稱 LSA） ---
    if name.startswith("word_svd"):
        k = int(name.replace("word_svd", "").split("_")[0])
        return Pipeline([("feat", word_tfidf()),
                         ("svd", TruncatedSVD(n_components=k, random_state=SEED)),
                         ("scale", StandardScaler()),
                         ("clf", LogisticRegression(C=1.0, max_iter=2000, random_state=SEED))])
    raise ValueError(name)


def n_features(pipe: Pipeline) -> int:
    """回傳最後進入分類器的特徵數。"""
    if "svd" in pipe.named_steps:
        return pipe.named_steps["svd"].n_components
    return int(pipe.named_steps["clf"].coef_.shape[1])
