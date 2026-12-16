"""
Phase 8（長留言）：DistilBERT 訓練時只讀前 128 個 token。
這裡不重新訓練，只在預測時讓它讀到 512 個 token，看長留言的分數會不會變好。

執行：.venv/Scripts/python.exe -m src.experiments.phase8_long_text
"""
import json

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data import ROOT, load
from src.evaluate import _auc, final_metric

RES, CKPT = ROOT / "results", ROOT / "checkpoints"
TAG = "distilbert_n1804874"


@torch.no_grad()
def main():
    d = load("test_private")
    tok = AutoTokenizer.from_pretrained(CKPT / TAG)
    model = AutoModelForSequenceClassification.from_pretrained(CKPT / TAG).eval().cuda()
    ids = tok(list(d["comment_text"]), truncation=True, max_length=512)["input_ids"]
    n_tok = np.array([len(i) for i in ids])
    order = np.argsort(n_tok)          # 長度相近的放同一批，減少補齊、加快速度
    pred = np.zeros(len(d))
    for i in range(0, len(d), 64):
        idx = order[i:i + 64]
        b = tok.pad({"input_ids": [ids[j] for j in idx]}, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            pred[idx] = torch.sigmoid(model(**b).logits.float().squeeze(-1)).cpu().numpy()
    d["p512"] = pred
    for name, tag in {"p128": TAG, "LR": "lr_full", "NB-SVM": "wordchar_nbsvm_full"}.items():
        d[name] = pd.read_parquet(RES / "predictions" / f"{tag}_test_private.parquet")["pred"].values
    d[["id", "p512"]].rename(columns={"p512": "pred"}).to_parquet(
        RES / "predictions" / f"{TAG}_len512_test_private.parquet", index=False)
    long = n_tok > 128
    out = {"n_long": int(long.sum()), "share_long": float(long.mean())}
    for m in ["p128", "p512", "LR", "NB-SVM"]:
        out[m] = {"auc_short": float(_auc(d.y[~long], d[m][~long])), "auc_long": float(_auc(d.y[long], d[m][long])),
                  **{k: float(v) for k, v in final_metric(d, m).items()}}
    # 成對 bootstrap：p512 比 p128 進步多少
    rng, diff = np.random.default_rng(42), []
    for _ in range(300):
        b = d.iloc[rng.integers(0, len(d), len(d))]
        diff.append(final_metric(b, "p512")["final_metric"] - final_metric(b, "p128")["final_metric"])
    out["diff_ci95"] = [float(x) for x in np.quantile(diff, [.025, .975])]
    (RES / "phase8_long_text.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
