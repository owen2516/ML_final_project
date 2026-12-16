"""
Phase 8 分析：（不訓練，只讀取已存好的預測）
1) compare：所有模型的官方分數、族群誤判率、族群有毒留言抓到率，
   並用 bootstrap 估計「改良版 - 原版」差異的 95% 信賴區間
2) errors：依評分者分歧程度、留言長度分組，看模型在哪裡比較容易錯

執行：.venv/Scripts/python.exe -m src.experiments.phase8_analysis
"""
import numpy as np
import pandas as pd

from src.data import IDENTITY_COLUMNS, ROOT, SEED, load
from src.evaluate import _auc, final_metric

RES = ROOT / "results"
PRED = RES / "predictions"
MODELS = {
    "LR": "lr_full", "LR + 族群加權": "lr_weighted_full",
    "NB-SVM": "wordchar_nbsvm_full",
    "TextCNN 20%": "textcnn_360974", "TextCNN": "textcnn_full",
    "DistilBERT 20%": "distilbert_n360974", "DistilBERT 20% + 族群加權": "weighted_n360974",
    "DistilBERT 20% + 原始分數": "soft_n360974", "DistilBERT": "distilbert_n1804874",
}
PAIRS = [("LR", "LR + 族群加權"), ("DistilBERT 20%", "DistilBERT 20% + 族群加權"),
         ("DistilBERT 20%", "DistilBERT 20% + 原始分數"), ("LR", "TextCNN"), ("NB-SVM", "TextCNN")]


def rates(d, m, mention, gay):
    """門檻 0.5 的誤判率（無毒卻判有毒）與抓到率（有毒且判有毒）。"""
    hit, y = d[m] >= 0.5, d["y"] == 1
    return {"fpr_none": hit[~mention & ~y].mean(), "fpr_identity": hit[mention & ~y].mean(),
            "fpr_gay": hit[gay & ~y].mean(), "recall_none": hit[~mention & y].mean(),
            "recall_identity": hit[mention & y].mean()}


def main(n_boot=300):
    d = load("test_private")
    for name, tag in MODELS.items():
        p = pd.read_parquet(PRED / f"{tag}_test_private.parquet")
        assert (p["id"].values == d["id"].values).all()
        d[name] = p["pred"].values
    idm = d[IDENTITY_COLUMNS].fillna(0) >= 0.5
    mention, gay = idm.any(axis=1), idm["homosexual_gay_or_lesbian"]
    rows = []
    for m in MODELS:
        # 誤判率會受「整體判得多寬鬆」影響，所以再算一個公平版：
        # 先調整門檻，讓未提及族群的誤判率固定為 1.5%，再比較提及族群時的誤判率
        none_neg = d.loc[~mention & (d["y"] == 0), m]
        t = np.quantile(none_neg, 1 - 0.015)
        rows.append({"model": m, **final_metric(d, m), **rates(d, m, mention, gay),
                     "fpr_identity_matched": (d.loc[mention & (d["y"] == 0), m] > t).mean(),
                     "recall_all_matched": (d.loc[d["y"] == 1, m] > t).mean()})
    out = pd.DataFrame(rows)
    out.to_csv(RES / "phase8_compare.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(out.round(4).to_string(index=False))

    # bootstrap：重複抽樣測試留言，同一批留言同時評兩個模型（成對比較）
    rng = np.random.default_rng(SEED)
    need = sorted({m for p in PAIRS for m in p})
    keep = d[["y"] + IDENTITY_COLUMNS + need]
    boots = []
    for _ in range(n_boot):
        b = keep.iloc[rng.integers(0, len(keep), len(keep))]
        boots.append({m: final_metric(b, m)["final_metric"] for m in need})
    b = pd.DataFrame(boots)
    rows = []
    for a, c in PAIRS:
        diff = b[c] - b[a]
        rows.append({"base": a, "new": c,
                     "diff": final_metric(d, c)["final_metric"] - final_metric(d, a)["final_metric"],
                     "ci_low": diff.quantile(.025), "ci_high": diff.quantile(.975)})
    bt = pd.DataFrame(rows)
    bt.to_csv(RES / "phase8_bootstrap.csv", index=False, encoding="utf-8-sig")
    print(bt.round(4).to_string(index=False))

    # 錯誤分析
    words = d["comment_text"].str.split().str.len()
    groups = {
        "分歧：全體一致（0 或 1）": d["target"].isin([0, 1]),
        "分歧：小（<0.3 或 ≥0.7）": ((d["target"] > 0) & (d["target"] < .3)) | ((d["target"] >= .7) & (d["target"] < 1)),
        "分歧：大（0.3–0.7）": (d["target"] >= .3) & (d["target"] < .7),
        "長度：1–20 字": words <= 20, "長度：21–50 字": (words > 20) & (words <= 50),
        "長度：51–100 字": (words > 50) & (words <= 100), "長度：超過 100 字": words > 100}
    rows = []
    for g, mask in groups.items():
        for m in ["LR", "NB-SVM", "TextCNN", "DistilBERT"]:
            s = d[mask]
            rows.append({"group": g, "n": len(s), "toxic_rate": s["y"].mean(), "model": m,
                         "auc": _auc(s["y"], s[m]), "error_rate": ((s[m] >= .5) != (s["y"] == 1)).mean()})
    e = pd.DataFrame(rows)
    e.to_csv(RES / "phase8_error_analysis.csv", index=False, encoding="utf-8-sig")
    print(e.pivot(index=["group", "n", "toxic_rate"], columns="model", values=["auc", "error_rate"]).round(3).to_string())


if __name__ == "__main__":
    main()
