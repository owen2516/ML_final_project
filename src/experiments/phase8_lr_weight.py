"""
Phase 8（偏見改善）：加重「提到族群但無毒」的留言，看 Logistic Regression 的偏見會不會下降。

1) pick：用 20% 訓練資料訓練，在「另外 20 萬筆沒用到的訓練資料」上選權重 w。
   不用 test_private 選，避免偷看考題。
2) full：用選好的 w、全部訓練資料訓練，只在 test_private 上評估一次。

執行：.venv/Scripts/python.exe -m src.experiments.phase8_lr_weight
"""
import json
import time

import pandas as pd

from src.baselines import word_tfidf
from src.data import IDENTITY_COLUMNS, ROOT, identity_weights, load, sample
from src.evaluate import final_metric
from src.features import lr

RES = ROOT / "results"


def main():
    full = load("train")
    tr = sample(full, 360_974)
    val = sample(full[~full["id"].isin(tr["id"])], 200_000)
    vec = word_tfidf()
    X, Xv = vec.fit_transform(tr["comment_text"]), vec.transform(val["comment_text"])
    mention = (val[IDENTITY_COLUMNS].fillna(0) >= 0.5).any(axis=1)
    rows = []
    for w in [1, 2, 3, 5, 8]:
        val["pred"] = lr().fit(X, tr["y"], sample_weight=identity_weights(tr, w)).predict_proba(Xv)[:, 1]
        m = final_metric(val)
        neg = val["y"] == 0
        rows.append({"w": w, **m, "fpr_identity": (val.loc[neg & mention, "pred"] >= .5).mean(),
                     "recall_identity": (val.loc[~neg & mention, "pred"] >= .5).mean()})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "phase8_lr_weight_validation.csv", index=False)
    w = int(df.loc[df["final_metric"].idxmax(), "w"])
    print("選到的權重 w =", w, flush=True)

    test = load("test_private")
    vec = word_tfidf()
    X = vec.fit_transform(full["comment_text"])
    t0 = time.time()
    clf = lr().fit(X, full["y"], sample_weight=identity_weights(full, w))
    test["pred"] = clf.predict_proba(vec.transform(test["comment_text"]))[:, 1]
    test[["id", "pred"]].to_parquet(RES / "predictions" / "lr_weighted_full_test_private.parquet", index=False)
    m = {k: float(v) for k, v in final_metric(test).items()}
    m.update(w=w, n_train=len(full), fit_s=time.time() - t0)
    (RES / "phase8_lr_weighted_full.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    print(m)


if __name__ == "__main__":
    main()
