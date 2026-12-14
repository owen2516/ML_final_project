"""
Phase 1：探索式資料分析（EDA）

執行方式（在專案根目錄）：
    .venv/Scripts/python.exe -m src.experiments.phase1_eda

輸出：
- results/eda.csv            各族群的留言數、有毒比例（給報告用的主表）
- results/eda_overview.csv   整體統計（筆數、有毒比例、子類型比例、長度）
- figures/*.png              圖表
"""
import matplotlib
matplotlib.use("Agg")  # 不開視窗，直接存檔
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import (ALL_IDENTITY_COLUMNS, IDENTITY_COLUMNS, ROOT, SUBTYPES,
                      THRESHOLD, load)

FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

# 讓圖表能顯示中文（Windows 內建的微軟正黑體）
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120


def main():
    df = load("train")
    overall_rate = df["y"].mean()
    overview = {}

    # ---------- 1. 標籤分布 ----------
    overview["訓練筆數"] = len(df)
    overview["有毒比例(target>=0.5)"] = overall_rate
    overview["target=0 的比例"] = (df["target"] == 0).mean()
    for t in ["test_private", "test_public"]:
        d = load(t)
        overview[f"{t} 筆數"] = len(d)
        overview[f"{t} 有毒比例"] = d["y"].mean()

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].hist(df["target"], bins=50, color="#4C72B0")
    ax[0].set_yscale("log")
    ax[0].axvline(THRESHOLD, color="red", ls="--", label="門檻 0.5")
    ax[0].set(title="target 分數分布（y 軸為對數）", xlabel="target（認為有毒的評分者比例）",
              ylabel="留言數")
    ax[0].legend()
    counts = df["y"].value_counts().sort_index()
    ax[1].bar(["無毒 (0)", "有毒 (1)"], counts.values, color=["#4C72B0", "#C44E52"])
    for i, v in enumerate(counts.values):
        ax[1].text(i, v, f"{v:,}\n({v / len(df):.1%})", ha="center", va="bottom")
    ax[1].set(title="二元標籤分布：類別嚴重不平衡", ylabel="留言數",
              ylim=(0, counts.max() * 1.2))
    fig.tight_layout()
    fig.savefig(FIG / "01_label_distribution.png")
    plt.close(fig)

    # ---------- 2. 毒性子類型 ----------
    sub = pd.DataFrame({
        "平均分數": [df[c].mean() for c in SUBTYPES],
        ">=0.5 的比例": [(df[c] >= 0.5).mean() for c in SUBTYPES],
        "有毒留言中 >=0.5 的比例": [(df.loc[df.y == 1, c] >= 0.5).mean() for c in SUBTYPES],
    }, index=SUBTYPES)
    for c in SUBTYPES:
        overview[f"子類型 {c} >=0.5 比例"] = sub.loc[c, ">=0.5 的比例"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    s = sub["有毒留言中 >=0.5 的比例"].sort_values()
    ax.barh(s.index, s.values, color="#C44E52")
    for i, v in enumerate(s.values):
        ax.text(v, i, f" {v:.1%}", va="center")
    ax.set(title="有毒留言中，各子類型分數 >= 0.5 的比例", xlabel="比例",
           xlim=(0, s.max() * 1.2))
    fig.tight_layout()
    fig.savefig(FIG / "02_subtypes.png")
    plt.close(fig)

    # ---------- 3. 留言長度 ----------
    df["n_chars"] = df["comment_text"].str.len()
    df["n_words"] = df["comment_text"].str.split().str.len()
    for col in ["n_chars", "n_words"]:
        q = df[col].quantile([0.5, 0.9, 0.95, 0.99])
        overview[f"{col} 中位數"] = q[0.5]
        overview[f"{col} 第90百分位"] = q[0.9]
        overview[f"{col} 第95百分位"] = q[0.95]
        overview[f"{col} 第99百分位"] = q[0.99]
        overview[f"{col} 最大"] = df[col].max()
    overview["有毒留言字數中位數"] = df.loc[df.y == 1, "n_words"].median()
    overview["無毒留言字數中位數"] = df.loc[df.y == 0, "n_words"].median()
    # DistilBERT 用 max_length=128 個 token；英文約 1 字 ≈ 1.3 token，所以約 100 字
    overview["超過 100 字的比例（DistilBERT 128 token 可能被截斷）"] = (df["n_words"] > 100).mean()
    overview["空白留言數"] = (df["comment_text"].str.strip() == "").sum()
    overview["重複留言文字的筆數"] = df["comment_text"].duplicated().sum()

    fig, ax = plt.subplots(figsize=(8, 3.8))
    bins = np.arange(0, 320, 5)
    for y, name, color in [(0, "無毒", "#4C72B0"), (1, "有毒", "#C44E52")]:
        ax.hist(df.loc[df.y == y, "n_words"].clip(upper=315), bins=bins, density=True,
                alpha=0.55, label=name, color=color)
    ax.axvline(100, color="gray", ls="--", label="約 128 token")
    ax.set(title="留言字數分布（各自正規化）", xlabel="字數", ylabel="密度")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "03_length.png")
    plt.close(fig)

    # ---------- 4. 族群分析（偏見的來源） ----------
    has_identity = df["identity_annotator_count"] > 0
    overview["有族群標註的留言數"] = int(has_identity.sum())
    overview["有族群標註的留言中的有毒比例"] = df.loc[has_identity, "y"].mean()

    rows = []
    for c in ALL_IDENTITY_COLUMNS:
        mention = df[c] >= 0.5  # 半數以上評分者認為這則留言提到該族群
        rows.append({
            "identity": c,
            "官方指標族群": c in IDENTITY_COLUMNS,
            "提及留言數": int(mention.sum()),
            "有毒留言數": int(df.loc[mention, "y"].sum()),
            "有毒比例": df.loc[mention, "y"].mean() if mention.any() else np.nan,
            "相對整體倍數": df.loc[mention, "y"].mean() / overall_rate if mention.any() else np.nan,
            "identity_attack 平均分數": df.loc[mention, "identity_attack"].mean(),
        })
    eda = pd.DataFrame(rows).sort_values("有毒比例", ascending=False)
    eda.to_csv(RES / "eda.csv", index=False, encoding="utf-8-sig")

    # 只畫提及留言數 >= 500 的族群，樣本太少的比例不穩定
    plot = eda[eda["提及留言數"] >= 500].sort_values("有毒比例")
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = ["#C44E52" if o else "#8C8C8C" for o in plot["官方指標族群"]]
    ax.barh(plot["identity"], plot["有毒比例"], color=colors)
    for i, (r, n) in enumerate(zip(plot["有毒比例"], plot["提及留言數"])):
        ax.text(r, i, f" {r:.1%} (n={n:,})", va="center", fontsize=8)
    ax.axvline(overall_rate, color="black", ls="--", label=f"整體 {overall_rate:.1%}")
    ax.set(title="提及各族群的留言中，有毒留言的比例\n（紅色 = 官方偏見指標使用的 9 個族群）",
           xlabel="有毒比例", xlim=(0, plot["有毒比例"].max() * 1.35))
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "04_identity_toxicity.png")
    plt.close(fig)

    pd.Series(overview, name="value").to_csv(RES / "eda_overview.csv", encoding="utf-8-sig")
    sub.to_csv(RES / "eda_subtypes.csv", encoding="utf-8-sig")

    # ---------- 印出摘要 ----------
    pd.set_option("display.width", 200)
    print(pd.Series(overview).to_string())
    print()
    print(sub.round(4).to_string())
    print()
    print(eda.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
