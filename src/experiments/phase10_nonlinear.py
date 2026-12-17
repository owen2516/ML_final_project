"""
Phase 10：非線性消融實驗（老師的加分項 H：問題是不是高度非線性？）

用組員的 TextCNN 架構（src/textcnn.py），比較三個版本。
資料、詞彙表、隨機種子、訓練方式全部相同，只改模型的非線性部分：

  relu_max     原本：卷積 → ReLU → 取全句最大值
  linear_max   拿掉 ReLU：卷積 → 取全句最大值（取最大值本身仍是非線性）
  linear_mean  完全線性：卷積 → 取全句平均（整個模型對詞向量是線性的）

如果拿掉非線性後分數明顯下降，就是「這個問題需要非線性」的證據。

有 NVIDIA 顯示卡會自動使用；沒有就用 CPU（比較慢，預設 5% 資料約 1–2 小時）。
不需要安裝 transformers，只需要 torch。

執行：
    .venv\\Scripts\\python -m src.experiments.phase10_nonlinear
    .venv\\Scripts\\python -m src.experiments.phase10_nonlinear --n 18048      # 1% 資料，快很多
    .venv\\Scripts\\python -m src.experiments.phase10_nonlinear --variants relu_max linear_mean
"""
import argparse
import copy
import random
import re
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.data import ROOT, SEED, load, sample
from src.evaluate import _auc, final_metric

RES = ROOT / "results"
TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[^\sa-z0-9]")  # 和 src/textcnn.py 相同的斷詞
PAD, UNK = 0, 1
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VARIANTS = {  # 名稱: (是否用 ReLU, 匯總方式)
    "relu_max": (True, "max"),
    "linear_max": (False, "max"),
    "linear_mean": (False, "mean"),
}
LABEL = {"relu_max": "原本（ReLU + 最大值）", "linear_max": "拿掉 ReLU", "linear_mean": "完全線性（平均）"}


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TextCNN(nn.Module):
    """和 src/textcnn.py 相同的架構，多了 act（要不要 ReLU）和 pool（最大值或平均）兩個開關。"""

    def __init__(self, n_vocab, act=True, pool="max", dim=300, n_filters=128, widths=(3, 4, 5), dropout=0.5):
        super().__init__()
        self.act, self.pool = act, pool
        self.emb = nn.Embedding(n_vocab, dim, padding_idx=PAD)
        self.convs = nn.ModuleList(nn.Conv1d(dim, n_filters, k) for k in widths)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(n_filters * len(widths), 1)

    def forward(self, x):
        length = (x != PAD).sum(1, keepdim=True)
        e = self.drop(self.emb(x)).transpose(1, 2)
        feats = []
        for conv in self.convs:
            h = conv(e)
            if self.act:
                h = torch.relu(h)
            pos = torch.arange(h.shape[2], device=x.device)[None]
            pad = (pos >= length.clamp(min=1))[:, None]  # 完全落在補齊區的視窗
            if self.pool == "max":
                feats.append(h.masked_fill(pad, float("-inf") if not self.act else 0).max(2).values)
            else:
                valid = (~pad).sum(2).clamp(min=1)
                feats.append(h.masked_fill(pad, 0).sum(2) / valid)
        return self.out(self.drop(torch.cat(feats, 1))).squeeze(1)


def encode(tokens, vocab, max_len):
    out = np.zeros((len(tokens), max_len), dtype=np.int32)
    for i, t in enumerate(tokens):
        ids = [vocab.get(w, UNK) for w in t[:max_len]]
        out[i, :len(ids)] = ids
    return torch.from_numpy(out)


def batches(X, size, perm=None):
    n = len(X)
    for i in range(0, n, size):
        idx = perm[i:i + size] if perm is not None else torch.arange(i, min(i + size, n))
        b = X[idx]
        yield idx, b[:, :max(5, int((b != PAD).sum(1).max()))].long().to(DEVICE)


@torch.no_grad()
def predict(model, X):
    model.eval()
    return np.concatenate([torch.sigmoid(model(b)).float().cpu().numpy() for _, b in batches(X, 1024)])


def train_one(name, n_vocab, X, y, Xv, val_y, epochs, batch_size):
    act, pool = VARIANTS[name]
    set_seed()
    model = TextCNN(n_vocab, act=act, pool=pool).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    best, hist, t0 = (-1, None, 0), [], time.time()
    for ep in range(1, epochs + 1):
        model.train()
        t1 = time.time()
        for idx, b in batches(X, batch_size, torch.randperm(len(X))):
            opt.zero_grad()
            loss_fn(model(b), y[idx].to(DEVICE)).backward()
            opt.step()
        auc = _auc(val_y, predict(model, Xv))
        hist.append(auc)
        print(f"  {name} epoch {ep}: 驗證 AUC {auc:.4f}（{(time.time() - t1) / 60:.1f} 分鐘）", flush=True)
        if auc > best[0]:
            best = (auc, copy.deepcopy(model.state_dict()), ep)
        else:
            break  # 和原本一樣：驗證分數下降就停止
    model.load_state_dict(best[1])
    return model, best[0], best[2], (time.time() - t0) / 60


def main(n, variants, epochs, batch_size, max_len):
    print(f"使用裝置：{DEVICE}；訓練資料 {n:,} 則；每則最多 {max_len} 個詞", flush=True)
    full, test = load("train"), load("test_private")
    df = sample(full, n).sample(frac=1, random_state=SEED).reset_index(drop=True)
    del full
    n_val = int(len(df) * 0.05)
    val, tr = df.iloc[:n_val], df.iloc[n_val:]

    tok = lambda s: [TOKEN.findall(t.lower()) for t in s]
    t_tr = tok(tr["comment_text"])
    cnt = Counter(w for t in t_tr for w in t)
    vocab = {w: i + 2 for i, (w, c) in enumerate(cnt.most_common(100_000)) if c >= 3}
    X = encode(t_tr, vocab, max_len)
    Xv = encode(tok(val["comment_text"]), vocab, max_len)
    Xt = encode(tok(test["comment_text"]), vocab, max_len)
    y = torch.tensor(tr["y"].to_numpy(), dtype=torch.float32)
    print(f"詞彙表 {len(vocab):,} 個詞；三個版本共用同一份資料和詞彙表\n", flush=True)

    rows = []
    for name in variants:
        print(f"== 訓練 {name}：{LABEL[name]}", flush=True)
        model, val_auc, best_ep, minutes = train_one(name, len(vocab) + 2, X, y, Xv, val["y"], epochs, batch_size)
        test["pred"] = predict(model, Xt)
        m = final_metric(test)
        rows.append({"版本": LABEL[name], "variant": name, "驗證 AUC": val_auc,
                     "訓練 AUC": _auc(tr["y"][:20000], predict(model, X[:20000])),
                     **m, "最佳 epoch": best_ep, "訓練分鐘": minutes})
        pd.DataFrame(rows).to_csv(RES / f"phase10_nonlinear_n{n}.csv", index=False, encoding="utf-8-sig")
        print(f"  → 官方分數 {m['final_metric']:.4f}，整體 AUC {m['overall_auc']:.4f}\n", flush=True)

    df = pd.DataFrame(rows)
    base = df.loc[df["variant"] == "relu_max", "final_metric"]
    if len(base):
        df["和原本差"] = df["final_metric"] - base.iloc[0]
    pd.set_option("display.width", 200)
    cols = ["版本", "overall_auc", "bpsn_auc_pmean", "final_metric", "和原本差", "訓練 AUC", "驗證 AUC", "訓練分鐘"]
    print("== 結果\n", df[[c for c in cols if c in df]].round(4).to_string(index=False))
    print(f"\n已存到 results/phase10_nonlinear_n{n}.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=90_244, help="訓練資料筆數（預設 5%%）")
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--max_len", type=int, default=128, help="每則留言最多讀幾個詞（原本 256；CPU 用 128 較快）")
    a = ap.parse_args()
    main(a.n, a.variants, a.epochs, a.batch_size, a.max_len)
