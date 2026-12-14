"""
Phase 2 測速：每個模型只跑「一個 fold」，用來估算完整交叉驗證要多久。
執行：.venv/Scripts/python.exe -m src.experiments.phase2_timing
"""
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.baselines import make_model
from src.data import ROOT, SEED, load, sample
from src.evaluate import _auc


def one_fold(name, df):
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    tr, va = next(skf.split(df, df["y"]))
    model = make_model(name)
    t0 = time.time()
    model.fit(df["comment_text"].iloc[tr], df["y"].iloc[tr])
    t_fit = time.time() - t0
    t0 = time.time()
    p = model.predict_proba(df["comment_text"].iloc[va])[:, 1]
    t_pred = time.time() - t0
    auc = _auc(df["y"].iloc[va], p)
    n_feat = len(model.named_steps["tfidf"].vocabulary_)
    return dict(model=name, n=len(df), fit_s=t_fit, predict_s=t_pred,
                one_fold_s=t_fit + t_pred, val_auc=auc, n_features=n_feat)


def main():
    train = load("train")
    rows = []
    for name, n in [("nb", 200_000), ("lr", 200_000), ("knn", 50_000), ("knn", 200_000)]:
        df = sample(train, n)
        r = one_fold(name, df)
        r["est_50_folds_min"] = r["one_fold_s"] * 50 / 60
        print(r, flush=True)
        rows.append(r)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "phase2_timing.csv", index=False)


if __name__ == "__main__":
    main()
