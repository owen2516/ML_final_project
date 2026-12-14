"""
Phase 7：整理所有模型的結果成一張總表 + 模型比較圖。

輸出：
- results/summary.csv          每個模型的整體 AUC、官方指標、特徵數/參數量、訓練時間、過擬合檢查
- figures/07_model_comparison.png

執行：.venv/Scripts/python.exe -m src.experiments.phase7_summary
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.data import ROOT

RES, FIG = ROOT / "results", ROOT / "figures"
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120

# Kaggle 排行榜參考值（private leaderboard）
# 來源：https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification/leaderboard
#       https://huggingface.co/unitary/toxic-bert （Detoxify 模型說明，引用第一名 0.94734、自家 0.93639）
LEADERBOARD = [
    {"model": "Kaggle 第 1 名（大型模型集成）", "final_metric": 0.94734},
    {"model": "Detoxify unbiased-toxic-roberta", "final_metric": 0.93639},
]


def _j(name):
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def cv_stats(path):
    p = RES / path
    if not p.exists():
        return {}
    d = pd.read_csv(p)
    return {"cv_val_auc": d.val_auc.mean(), "cv_val_auc_std": d.val_auc.std(),
            "cv_train_auc": d.train_auc.mean(), "cv_setting": path}


def bert_tag():
    for t in ["distilbert_n1804874", "distilbert_n360974"]:
        if (RES / f"phase4_{t}.json").exists():
            return t


def main():
    rows = []
    specs = [
        ("Naive Bayes (word TF-IDF)", "phase2_holdout_nb_full.json", "phase2_cv_nb_200000.csv"),
        ("Logistic Regression (word TF-IDF)", "phase2_holdout_lr_full.json",
         "phase2_cv_lr_200000.csv"),
        ("NB-SVM (word+char TF-IDF)", "phase3_holdout_wordchar_nbsvm.json", None),
    ]
    for name, hold, cv in specs:
        m = _j(hold)
        if m is None:
            continue
        rows.append({"model": name, "n_train": m["n_train"], "complexity": m["n_features"],
                     "complexity_type": "特徵數", "train_time_min": m["fit_s"] / 60,
                     "hardware": "CPU", **{k: m[k] for k in
                     ["overall_auc", "subgroup_auc_pmean", "bpsn_auc_pmean", "bnsp_auc_pmean",
                      "final_metric"]}, **(cv_stats(cv) if cv else {})})
    # NB-SVM 的 CV 是 Phase 3 的 5-fold
    if (RES / "phase3_cv.csv").exists():
        d = pd.read_csv(RES / "phase3_cv.csv")
        d = d[d.config == "wordchar_nbsvm"]
        for r in rows:
            if r["model"].startswith("NB-SVM"):
                r.update(cv_val_auc=d.val_auc.mean(), cv_val_auc_std=d.val_auc.std(),
                         cv_train_auc=d.train_auc.mean(), cv_setting="phase3 5-fold, n=200000")
    # kNN 只有 CV（5 萬筆）
    k = cv_stats("phase2_cv_knn_50000.csv")
    if k:
        rows.insert(0, {"model": "kNN k=50 (word TF-IDF)", "n_train": 50_000,
                        "complexity_type": "特徵數", "hardware": "CPU", **k})
    t = bert_tag()
    if t:
        m = _j(f"phase4_{t}.json")
        rows.append({"model": "DistilBERT (fine-tuned)", "n_train": m["n_train"],
                     "complexity": m["n_params"], "complexity_type": "參數量",
                     "train_time_min": m["train_s"] / 60, "hardware": "GPU RTX 4060",
                     "holdout_train_auc": m["train_auc"],
                     **{k: m[k] for k in ["overall_auc", "subgroup_auc_pmean", "bpsn_auc_pmean",
                                          "bnsp_auc_pmean", "final_metric"]}})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(df.round(4).to_string(index=False))

    # ---- 模型比較圖（只畫有 holdout 官方分數的模型 + 排行榜參考） ----
    plot = df.dropna(subset=["final_metric"])[["model", "overall_auc", "final_metric"]]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    y = range(len(plot))
    ax.barh([i + 0.2 for i in y], plot["overall_auc"], 0.4, label="整體 AUC", color="#4C72B0")
    ax.barh([i - 0.2 for i in y], plot["final_metric"], 0.4, label="官方最終分數",
            color="#C44E52")
    for i, (a, f) in enumerate(zip(plot["overall_auc"], plot["final_metric"])):
        ax.text(a, i + 0.2, f" {a:.3f}", va="center", fontsize=8)
        ax.text(f, i - 0.2, f" {f:.3f}", va="center", fontsize=8)
    for lb, ls in zip(LEADERBOARD, ["--", ":"]):
        ax.axvline(lb["final_metric"], color="gray", ls=ls,
                   label=f"{lb['model']} {lb['final_metric']:.4f}")
    ax.set_yticks(list(y))
    ax.set_yticklabels(plot["model"], fontsize=9)
    ax.set_xlim(0.78, 0.99)
    ax.set_xlabel("分數（test_private_expanded）")
    ax.set_title("模型比較：整體 AUC 與官方偏見指標")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "07_model_comparison.png")
    print("圖已存到 figures/07_model_comparison.png")


if __name__ == "__main__":
    main()
