"""
Phase 3：特徵工程比較（20 萬筆抽樣，5-fold 交叉驗證）

為什麼這裡用 5-fold x 1 次而不是 10-fold x 5 次？
Phase 2 顯示 20 萬筆上 AUC 的標準差只有約 0.004，設定之間的差距若大於這個數字就足以判斷；
要比較的設定很多，用 5-fold 讓總時間控制在合理範圍。最好的設定再用全量資料做 holdout。

執行：
    .venv/Scripts/python.exe -m src.experiments.phase3_features timing   # 每個設定只跑 1 fold 測速
    .venv/Scripts/python.exe -m src.experiments.phase3_features cv       # 正式比較
    .venv/Scripts/python.exe -m src.experiments.phase3_features holdout --config wordchar_nbsvm
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

from src.data import ROOT, SEED, load, sample
from src.evaluate import _auc, final_metric
from src.features import make_pipeline, n_features

RES = ROOT / "results"

CONFIGS = [
    "word_lr_C0.5", "word_lr_C1", "word_lr_C2", "word_lr_C4",
    "word_lr_balanced",
    "char_lr", "wordchar_lr", "wordchar_nbsvm",
    "word_svd100", "word_svd300",
]
# 字元特徵很吃記憶體，同時跑的 fold 數要少一點
HEAVY = {"char_lr", "wordchar_lr", "wordchar_nbsvm"}


def _fold(cfg, X, y, tr, va, i):
    pipe = make_pipeline(cfg)
    t0 = time.time()
    pipe.fit(X[tr], y[tr])
    fit_s = time.time() - t0
    rng = np.random.default_rng(i)
    tr_sub = rng.choice(tr, size=min(20_000, len(tr)), replace=False)
    return dict(config=cfg, fold=i, fit_s=fit_s, n_features=n_features(pipe),
                train_auc=_auc(y[tr_sub], pipe.predict_proba(X[tr_sub])[:, 1]),
                val_auc=_auc(y[va], pipe.predict_proba(X[va])[:, 1]))


def main(mode, configs, n=200_000):
    df = sample(load("train"), n)
    X, y = df["comment_text"].values, df["y"].values
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
    if mode == "timing":
        folds = folds[:1]
    rows = []
    for cfg in configs:
        t0 = time.time()
        jobs = 1 if mode == "timing" else (3 if cfg in HEAVY else 5)
        r = Parallel(n_jobs=jobs)(delayed(_fold)(cfg, X, y, tr, va, i)
                                  for i, (tr, va) in enumerate(folds))
        r = pd.DataFrame(r)
        rows.append(r)
        print(f"{cfg:20s} val {r.val_auc.mean():.4f}±{r.val_auc.std():.4f}  "
              f"train {r.train_auc.mean():.4f}  feat {int(r.n_features.mean()):>7,}  "
              f"fit/fold {r.fit_s.mean():6.1f}s  總計 {(time.time() - t0) / 60:.1f} 分",
              flush=True)
        pd.concat(rows).to_csv(RES / f"phase3_{mode}.csv", index=False)


def holdout(cfg):
    """全量訓練最佳設定，在 test_private 上評估並存預測。"""
    train, test = load("train"), load("test_private")
    pipe = make_pipeline(cfg)
    t0 = time.time()
    pipe.fit(train["comment_text"], train["y"])
    fit_s = time.time() - t0
    test["pred"] = pipe.predict_proba(test["comment_text"])[:, 1]
    m = final_metric(test)
    m.update(model=cfg, n_train=len(train), fit_s=fit_s, n_features=n_features(pipe))
    (RES / "predictions").mkdir(exist_ok=True)
    test[["id", "pred"]].to_parquet(RES / "predictions" / f"{cfg}_full_test_private.parquet",
                                    index=False)
    m = {k: float(v) if isinstance(v, (float, np.floating)) else v for k, v in m.items()}
    (RES / f"phase3_holdout_{cfg}.json").write_text(json.dumps(m, ensure_ascii=False, indent=2),
                                                     encoding="utf-8")
    print(m)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["timing", "cv", "holdout"])
    ap.add_argument("--configs", nargs="*", default=CONFIGS)
    ap.add_argument("--config")
    a = ap.parse_args()
    if a.mode == "holdout":
        holdout(a.config)
    else:
        main(a.mode, a.configs)
