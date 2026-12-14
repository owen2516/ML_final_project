"""
Phase 2：Baseline 交叉驗證 + 全量 holdout

1) 交叉驗證（抽樣資料）：RepeatedStratifiedKFold，10-fold x 5 次 = 50 次訓練
   - 同時記錄 train AUC 和 validation AUC，用來檢查過擬合
2) 全量 holdout：用全部 180 萬筆訓練，在 test_private_expanded 上評估
   （整體 AUC + 官方偏見指標），並存下預測值給 Phase 6 偏見分析使用

執行範例：
    .venv/Scripts/python.exe -m src.experiments.phase2_baselines cv --model lr --n 200000
    .venv/Scripts/python.exe -m src.experiments.phase2_baselines holdout --model lr
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import RepeatedStratifiedKFold

from src.baselines import make_model
from src.data import ROOT, SEED, load, sample
from src.evaluate import _auc, final_metric

RES = ROOT / "results"
PRED = RES / "predictions"


def _run_fold(name, X, y, tr, va, fold_id):
    """訓練一個 fold，回傳 train / validation AUC 和花費時間。"""
    model = make_model(name)
    t0 = time.time()
    model.fit(X[tr], y[tr])
    fit_s = time.time() - t0
    p_va = model.predict_proba(X[va])[:, 1]
    # train AUC 只取 2 萬筆估計，省時間（用來和 validation 比較是否過擬合）
    rng = np.random.default_rng(fold_id)
    tr_sub = rng.choice(tr, size=min(20_000, len(tr)), replace=False)
    p_tr = model.predict_proba(X[tr_sub])[:, 1]
    return dict(model=name, fold=fold_id, fit_s=fit_s,
                train_auc=_auc(y[tr_sub], p_tr), val_auc=_auc(y[va], p_va),
                n_features=len(model.named_steps["tfidf"].vocabulary_))


def run_cv(name, n, n_splits, n_repeats, n_jobs):
    df = sample(load("train"), n)
    X, y = df["comment_text"].values, df["y"].values
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                 random_state=SEED)
    t0 = time.time()
    rows = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(_run_fold)(name, X, y, tr, va, i)
        for i, (tr, va) in enumerate(cv.split(X, y)))
    res = pd.DataFrame(rows)
    res["n"] = n
    out = RES / f"phase2_cv_{name}_{n}.csv"
    res.to_csv(out, index=False)
    print(f"\n{name} n={n}: val AUC = {res.val_auc.mean():.4f} ± {res.val_auc.std():.4f}, "
          f"train AUC = {res.train_auc.mean():.4f}, 每 fold 訓練 {res.fit_s.mean():.1f}s, "
          f"總時間 {(time.time() - t0) / 60:.1f} 分鐘 -> {out.name}")


def run_holdout(name, n=None):
    train = load("train")
    if n:
        train = sample(train, n)
    test = load("test_private")
    model = make_model(name)
    t0 = time.time()
    model.fit(train["comment_text"], train["y"])
    fit_s = time.time() - t0
    test["pred"] = model.predict_proba(test["comment_text"])[:, 1]
    m = final_metric(test)
    m.update(model=name, n_train=len(train), fit_s=fit_s,
             n_features=len(model.named_steps["tfidf"].vocabulary_))
    PRED.mkdir(parents=True, exist_ok=True)
    tag = f"{name}_{n or 'full'}"
    test[["id", "pred"]].to_parquet(PRED / f"{tag}_test_private.parquet", index=False)
    (RES / f"phase2_holdout_{tag}.json").write_text(
        json.dumps({k: float(v) if isinstance(v, (np.floating, float)) else v
                    for k, v in m.items()}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(m)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cv", "holdout"])
    ap.add_argument("--model", required=True, choices=["nb", "knn", "lr"])
    ap.add_argument("--n", type=int, default=None, help="抽樣筆數（cv 預設 200000）")
    ap.add_argument("--splits", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=6, help="同時跑幾個 fold")
    a = ap.parse_args()
    if a.mode == "cv":
        run_cv(a.model, a.n or 200_000, a.splits, a.repeats, a.jobs)
    else:
        run_holdout(a.model, a.n)
