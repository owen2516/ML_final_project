"""
Phase 8（長留言）確認實驗：讀 512 token 的想法是看過 test_private 才想到的，
所以再用從沒用過的 test_public 比較 128 和 512，確認不是碰巧。

執行：.venv/Scripts/python.exe -m src.experiments.phase8_confirm_public
"""
import json

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data import ROOT, load
from src.evaluate import final_metric

TAG = "distilbert_n1804874"


@torch.no_grad()
def main():
    d = load("test_public")
    tok = AutoTokenizer.from_pretrained(ROOT / "checkpoints" / TAG)
    model = AutoModelForSequenceClassification.from_pretrained(ROOT / "checkpoints" / TAG).eval().cuda()
    out = {}
    for max_len in (128, 512):
        ids = tok(list(d["comment_text"]), truncation=True, max_length=max_len)["input_ids"]
        order = np.argsort([len(i) for i in ids])
        pred = np.zeros(len(d))
        for i in range(0, len(d), 64):
            idx = order[i:i + 64]
            b = tok.pad({"input_ids": [ids[j] for j in idx]}, return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                pred[idx] = torch.sigmoid(model(**b).logits.float().squeeze(-1)).cpu().numpy()
        d["pred"] = pred
        out[max_len] = {k: float(v) for k, v in final_metric(d).items()}
    (ROOT / "results" / "phase8_confirm_public.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
