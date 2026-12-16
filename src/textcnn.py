"""
TextCNN（Kim 2014）：介於 TF-IDF 和 DistilBERT 之間的深度學習模型，從零開始訓練。

做法：每個詞先變成一個 300 維向量，再用寬度 3、4、5 的「滑動視窗」掃過句子，
每個視窗負責找一種片語（例如罵人的詞組），只留下全句最強的反應，最後合起來判斷。
和 TF-IDF 的差別：看得到詞的相鄰順序。和 DistilBERT 的差別：沒有事先讀過其他文章。

epoch 數用 5% 的驗證資料決定；test_private 只用來算最後分數。
執行：.venv/Scripts/python.exe -m src.textcnn            # 全部訓練資料
      .venv/Scripts/python.exe -m src.textcnn --n 360974
"""
import argparse
import copy
import json
import re
import time
from collections import Counter

import numpy as np
import torch
from torch import nn

from src.data import ROOT, SEED, load, sample
from src.evaluate import _auc, final_metric
from src.transformer import set_seed

RES = ROOT / "results"
TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[^\sa-z0-9]")
PAD, UNK = 0, 1


class TextCNN(nn.Module):
    def __init__(self, n_vocab, dim=300, n_filters=128, widths=(3, 4, 5), dropout=0.5):
        super().__init__()
        self.emb = nn.Embedding(n_vocab, dim, padding_idx=PAD)
        self.convs = nn.ModuleList(nn.Conv1d(dim, n_filters, k) for k in widths)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(n_filters * len(widths), 1)

    def forward(self, x):
        length = (x != PAD).sum(1, keepdim=True)
        e = self.drop(self.emb(x)).transpose(1, 2)
        feats = []
        for conv in self.convs:
            h = torch.relu(conv(e))
            # 遮住完全落在補齊（padding）區的視窗，結果才不會受同批留言長度影響
            pos = torch.arange(h.shape[2], device=x.device)[None]
            h = h.masked_fill((pos >= length.clamp(min=1))[:, None], 0)
            feats.append(h.max(2).values)
        return self.out(self.drop(torch.cat(feats, 1))).squeeze(1)


def encode(tokens, vocab, max_len):
    out = np.zeros((len(tokens), max_len), dtype=np.int32)
    for i, t in enumerate(tokens):
        ids = [vocab.get(w, UNK) for w in t[:max_len]]
        out[i, :len(ids)] = ids
    return torch.from_numpy(out)


def batches(X, size, perm=None):
    """依序取出每批資料，並裁掉整批都是補齊的尾巴（至少留 5，卷積才放得下）。"""
    n = len(X)
    for i in range(0, n, size):
        idx = perm[i:i + size] if perm is not None else torch.arange(i, min(i + size, n))
        b = X[idx]
        yield idx, b[:, :max(5, int((b != PAD).sum(1).max()))].long().cuda()


@torch.no_grad()
def predict(model, X):
    model.eval()
    return np.concatenate([torch.sigmoid(model(b)).float().cpu().numpy() for _, b in batches(X, 1024)])


def main(n=None, epochs=4, batch_size=256, max_len=256):
    set_seed()
    full, test = load("train"), load("test_private")
    df = sample(full, n) if n else full
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    n_val = int(len(df) * 0.05)
    val, tr = df.iloc[:n_val], df.iloc[n_val:]

    tok = lambda s: [TOKEN.findall(t.lower()) for t in s]
    t_tr = tok(tr["comment_text"])
    cnt = Counter(w for t in t_tr for w in t)
    # 詞彙表只用訓練資料建立：最常見的 10 萬個、至少出現 3 次的詞
    vocab = {w: i + 2 for i, (w, c) in enumerate(cnt.most_common(100_000)) if c >= 3}
    X = encode(t_tr, vocab, max_len)
    Xv, Xt = encode(tok(val["comment_text"]), vocab, max_len), encode(tok(test["comment_text"]), vocab, max_len)
    del t_tr, full
    y = torch.tensor(tr["y"].to_numpy(), dtype=torch.float32)

    model = TextCNN(len(vocab) + 2).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    best, hist, t0 = (-1, None), [], time.time()
    for ep in range(1, epochs + 1):
        model.train()
        t1 = time.time()
        for idx, b in batches(X, batch_size, torch.randperm(len(X))):
            opt.zero_grad()
            loss_fn(model(b), y[idx].cuda()).backward()
            opt.step()
        auc = _auc(val["y"], predict(model, Xv))
        hist.append({"epoch": ep, "val_auc": float(auc), "train_s": time.time() - t1})
        print(hist[-1], flush=True)
        if auc > best[0]:
            best = (auc, copy.deepcopy(model.state_dict()), ep)
        else:
            break  # 驗證分數開始下降就停止（early stopping）
    model.load_state_dict(best[1])

    tag = f"textcnn_{n or 'full'}"
    test["pred"] = predict(model, Xt)
    test[["id", "pred"]].to_parquet(RES / "predictions" / f"{tag}_test_private.parquet", index=False)
    m = {k: float(v) for k, v in final_metric(test).items()}
    m.update(model=tag, n_train=len(tr), n_vocab=len(vocab), best_epoch=best[2], history=hist,
             n_params=sum(p.numel() for p in model.parameters()), train_s=time.time() - t0,
             val_auc=float(best[0]), train_auc=float(_auc(tr["y"][:20000], predict(model, X[:20000]))))
    (RES / f"phase8_{tag}.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=4)
    a = ap.parse_args()
    main(a.n, a.epochs)
