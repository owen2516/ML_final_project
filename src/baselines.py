"""
Baseline 模型：TF-IDF 特徵 + Naive Bayes / kNN / Logistic Regression。

全部包成 sklearn Pipeline：交叉驗證時 TF-IDF 只會在「訓練 fold」上 fit，
驗證 fold 的文字不會影響詞彙表和 IDF 權重，避免資料洩漏。
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from src.data import SEED


def word_tfidf(max_features=200_000):
    """
    word 1-2 gram TF-IDF。
    - ngram_range=(1,2)：單字 + 相鄰兩字（例如 "not good"）
    - min_df=3：出現少於 3 則留言的詞丟掉（多半是錯字）
    - max_features：只保留最常出現的 20 萬個詞，控制特徵數和記憶體
    - sublinear_tf：詞頻取 log，避免同一個字重複很多次就權重爆大
    """
    return TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=max_features,
                           sublinear_tf=True, strip_accents="unicode", lowercase=True)


def make_model(name: str) -> Pipeline:
    if name == "nb":
        clf = MultinomialNB(alpha=0.1)
    elif name == "knn":
        # 文字向量用 cosine 距離；k 取 50 讓預測機率有較細的刻度（AUC 需要排序）
        clf = KNeighborsClassifier(n_neighbors=50, metric="cosine",
                                   algorithm="brute", n_jobs=-1)
    elif name == "lr":
        clf = LogisticRegression(C=4.0, solver="liblinear", max_iter=1000,
                                 random_state=SEED)
    else:
        raise ValueError(name)
    return Pipeline([("tfidf", word_tfidf()), ("clf", clf)])


MODEL_NAMES = {"nb": "Naive Bayes", "knn": "kNN (k=50)", "lr": "Logistic Regression"}
