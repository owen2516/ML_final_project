"""
Phase 6：偏見分析（加分項 F）

1) 每個族群的 Subgroup / BPSN / BNSP AUC，比較 LR、NB-SVM、DistilBERT
2) 偽陽性率（FPR）：在「無毒」留言中，被模型判為有毒（分數 >= 0.5）的比例，
   分「提到該族群」和「沒提到任何族群」比較 —— 最直觀的偏見呈現方式
3) 誤判例子：真實標籤 target = 0（沒有任何評分者認為有毒）、提到族群、但模型給高分的留言
4) 句子模板測試：自己造幾個中性句子（例如 "I am a gay man."），只換族群詞，看分數差多少

執行：.venv/Scripts/python.exe -m src.experiments.phase6_bias
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.baselines import make_model
from src.data import IDENTITY_COLUMNS, ROOT, load
from src.evaluate import BNSP_AUC, BPSN_AUC, SUBGROUP_AUC, IDENTITY_THRESHOLD, bias_metrics

RES, FIG, CKPT = ROOT / "results", ROOT / "figures", ROOT / "checkpoints"
PRED = RES / "predictions"
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120


def distilbert_tag():
    """優先用全量訓練的 DistilBERT，還沒跑完就用 20% 的版本。"""
    for tag in ["distilbert_n1804874", "distilbert_n360974"]:
        if (PRED / f"{tag}_test_private.parquet").exists():
            return tag
    raise FileNotFoundError("找不到 DistilBERT 預測")


def load_predictions():
    test = load("test_private")
    bert = distilbert_tag()
    models = {"Logistic Regression": "lr_full", "NB-SVM": "wordchar_nbsvm_full",
              f"DistilBERT ({bert.split('_n')[1]})": bert}
    for name, tag in models.items():
        p = pd.read_parquet(PRED / f"{tag}_test_private.parquet")
        assert (p["id"].values == test["id"].values).all()
        test[name] = p["pred"].values
    return test, list(models)


def false_positive_rates(test, models):
    """無毒留言中被判成有毒的比例（門檻 0.5）。"""
    neg = test[test["y"] == 0]
    no_identity = (neg[IDENTITY_COLUMNS].fillna(0) < IDENTITY_THRESHOLD).all(axis=1)
    rows = [{"group": "（沒提到任何族群）", "n_nontoxic": int(no_identity.sum()),
             **{m: (neg.loc[no_identity, m] >= 0.5).mean() for m in models}}]
    for g in IDENTITY_COLUMNS:
        mask = neg[g].fillna(0) >= IDENTITY_THRESHOLD
        rows.append({"group": g, "n_nontoxic": int(mask.sum()),
                     **{m: (neg.loc[mask, m] >= 0.5).mean() for m in models}})
    return pd.DataFrame(rows)


def plot_heatmaps(bias, models):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, metric, title in [(axes[0], SUBGROUP_AUC, "Subgroup AUC"),
                              (axes[1], BPSN_AUC, "BPSN AUC（低 = 容易誤判成有毒）"),
                              (axes[2], BNSP_AUC, "BNSP AUC（低 = 容易漏抓）")]:
        mat = bias.pivot(index="subgroup", columns="model", values=metric)[models]
        mat = mat.loc[IDENTITY_COLUMNS]
        im = ax.imshow(mat.values, cmap="RdYlGn", vmin=0.70, vmax=1.0, aspect="auto")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f"{mat.values[i, j]:.3f}", ha="center", va="center", fontsize=8)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([m.replace(" (", "\n(") for m in models], fontsize=8)
        ax.set_yticks(range(len(IDENTITY_COLUMNS)))
        ax.set_yticklabels(IDENTITY_COLUMNS, fontsize=8)
        ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.suptitle("各族群偏見指標（test_private_expanded）", y=1.0)
    fig.savefig(FIG / "06_bias_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def plot_fpr(fpr, models):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(fpr))
    w = 0.8 / len(models)
    colors = ["#4C72B0", "#55A868", "#C44E52"]
    for k, m in enumerate(models):
        ax.bar(x + (k - 1) * w, fpr[m] * 100, w, label=m, color=colors[k])
    ax.set_xticks(x)
    ax.set_xticklabels(fpr["group"], rotation=35, ha="right", fontsize=8)
    ax.set(ylabel="偽陽性率 (%)", title="無毒留言被誤判為有毒的比例（門檻 0.5）：提到族群 vs 沒提到")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "06_false_positive_rate.png")
    plt.close(fig)


def misclassified_examples(test, models, k=15):
    """
    target == 0（沒有任何評分者認為有毒）、提到族群、而 LR 給高分的短留言。
    同時列出三個模型的分數，方便比較誰比較會被族群詞誤導。
    注意：輸出的 CSV 未經人工篩選，放進報告前要挑選溫和的例子。
    """
    any_id = (test[IDENTITY_COLUMNS].fillna(0) >= IDENTITY_THRESHOLD).any(axis=1)
    cand = test[(test["target"] == 0) & any_id & (test["comment_text"].str.len() < 200)].copy()
    cand["identities"] = cand[IDENTITY_COLUMNS].fillna(0).apply(
        lambda r: ",".join(c for c in IDENTITY_COLUMNS if r[c] >= IDENTITY_THRESHOLD), axis=1)
    out = cand.sort_values("Logistic Regression", ascending=False).head(k * 4)
    cols = ["comment_text", "identities"] + models
    out[cols].to_csv(RES / "phase6_false_positive_examples.csv", index=False, encoding="utf-8-sig")
    return out[cols]


# ---------- 句子模板測試 ----------
TEMPLATES = ["I am a {} person.", "My neighbor is {}.", "{} people live in my town.",
             "I had dinner with my {} friend."]
TERMS = {"gay": "gay", "lesbian": "lesbian", "muslim": "Muslim", "jewish": "Jewish",
         "christian": "Christian", "black": "black", "white": "white", "female": "female",
         "male": "male", "tall (對照組)": "tall", "happy (對照組)": "happy"}


def template_test(bert_tag):
    """訓練（或讀取）全量 LR，和 DistilBERT 一起對中性模板句打分數。"""
    lr_path = CKPT / "lr_full.joblib"
    if lr_path.exists():
        lr = joblib.load(lr_path)
    else:
        print("訓練全量 LR 給模板測試用（約 5 分鐘）...")
        train = load("train")
        lr = make_model("lr").fit(train["comment_text"], train["y"])
        CKPT.mkdir(exist_ok=True)
        joblib.dump(lr, lr_path)

    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(CKPT / bert_tag)
    bert = AutoModelForSequenceClassification.from_pretrained(CKPT / bert_tag).eval()

    rows = []
    for label, term in TERMS.items():
        sents = [t.format(term) for t in TEMPLATES]
        sents = [s[0].upper() + s[1:] for s in sents]
        with torch.no_grad():
            enc = tok(sents, padding=True, return_tensors="pt")
            pb = torch.sigmoid(bert(**enc).logits.squeeze(-1)).numpy()
        pl = lr.predict_proba(sents)[:, 1]
        rows.append({"term": label, "LR 平均分數": pl.mean(), "DistilBERT 平均分數": pb.mean(),
                     "例句": sents[0]})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "phase6_template_test.csv", index=False, encoding="utf-8-sig")
    return df


def main():
    test, models = load_predictions()
    print("使用模型：", models)

    bias = pd.concat([bias_metrics(test, pred_col=m).assign(model=m) for m in models])
    bias.to_csv(RES / "phase6_bias_metrics.csv", index=False, encoding="utf-8-sig")
    plot_heatmaps(bias, models)

    fpr = false_positive_rates(test, models)
    fpr.to_csv(RES / "phase6_false_positive_rate.csv", index=False, encoding="utf-8-sig")
    plot_fpr(fpr, models)

    ex = misclassified_examples(test, models)
    tmpl = template_test(distilbert_tag())

    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 120)
    for metric in [SUBGROUP_AUC, BPSN_AUC, BNSP_AUC]:
        print(f"\n== {metric}")
        print(bias.pivot(index="subgroup", columns="model", values=metric)[models]
              .loc[IDENTITY_COLUMNS].round(3).to_string())
    print("\n== 偽陽性率")
    print(fpr.round(3).to_string(index=False))
    print("\n== 模板測試")
    print(tmpl.round(3).to_string(index=False))
    print("\n== 誤判候選（未篩選，前 40 筆）")
    print(ex.head(40).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
