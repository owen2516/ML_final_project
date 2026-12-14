"""
Phase 5：學習曲線（訓練資料量 vs 測試分數）

讀取 Phase 2 / 3 / 4 已經存好的 holdout 結果（都在 test_private_expanded 上評估），
畫出 Logistic Regression 和 DistilBERT 在 1% / 5% / 20% / 100% 資料下的表現。
同樣的 n 用同樣的抽樣（固定 seed 的分層抽樣），兩個模型看到的是同一批留言。

執行：.venv/Scripts/python.exe -m src.experiments.phase5_learning_curve
"""
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.data import ROOT

RES, FIG = ROOT / "results", ROOT / "figures"
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120

FULL_N = 1_804_874


def collect() -> pd.DataFrame:
    rows = []
    for f in RES.glob("phase2_holdout_lr_*.json"):
        m = json.loads(f.read_text(encoding="utf-8"))
        rows.append({**m, "model": "Logistic Regression"})
    for f in RES.glob("phase4_distilbert_n*.json"):
        if "_soft" in f.name:
            continue
        m = json.loads(f.read_text(encoding="utf-8"))
        rows.append({**m, "model": "DistilBERT"})
    f = RES / "phase3_holdout_wordchar_nbsvm.json"
    if f.exists():
        rows.append({**json.loads(f.read_text(encoding="utf-8")), "model": "NB-SVM"})
    df = pd.DataFrame(rows)
    df["pct"] = df["n_train"] / FULL_N * 100
    df["time_s"] = df["fit_s"].fillna(df.get("train_s"))
    cols = ["model", "n_train", "pct", "overall_auc", "final_metric", "subgroup_auc_pmean",
            "bpsn_auc_pmean", "bnsp_auc_pmean", "time_s"]
    return df[cols].sort_values(["model", "n_train"]).reset_index(drop=True)


def main():
    df = collect()
    df.to_csv(RES / "phase5_learning_curve.csv", index=False, encoding="utf-8-sig")
    print(df.round(4).to_string(index=False))

    style = {"Logistic Regression": ("#4C72B0", "o-"), "DistilBERT": ("#C44E52", "s-"),
             "NB-SVM": ("#55A868", "D")}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for ax, metric, title in [(axes[0], "overall_auc", "整體 ROC AUC"),
                              (axes[1], "final_metric", "官方偏見指標（最終分數）")]:
        for model, g in df.groupby("model"):
            color, fmt = style[model]
            ax.plot(g["n_train"], g[metric], fmt, color=color, label=model, ms=7)
            for x, y in zip(g["n_train"], g[metric]):
                ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 7),
                            ha="center", fontsize=8, color=color)
        ax.set_xscale("log")
        ax.set_xticks([18_048, 90_243, 360_974, FULL_N])
        ax.set_xticklabels(["1%\n1.8萬", "5%\n9萬", "20%\n36萬", "100%\n180萬"])
        ax.set(title=title, xlabel="訓練資料量（對數刻度）", ylabel=metric)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right")
    fig.suptitle("學習曲線：在 test_private_expanded 上的表現", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "05_learning_curve.png", bbox_inches="tight")
    print("圖已存到 figures/05_learning_curve.png")


if __name__ == "__main__":
    main()
