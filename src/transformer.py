"""
Phase 4：微調預訓練語言模型 DistilBERT。

DistilBERT 是 BERT 的精簡版（6 層 Transformer，約 6,700 萬參數），
已經在大量英文文字上預先訓練過，懂得字詞在上下文中的意思。
我們只要在它最後接一個輸出層，用毒性資料「微調」（fine-tune）整個模型。

和 TF-IDF 模型最大的差別：TF-IDF 只看「出現哪些字」，
DistilBERT 看「字在句子裡怎麼被使用」，理論上比較能分辨
"I am gay"（陳述）和 "you are so gay"（貶低）這種差異。

執行範例（在專案根目錄）：
    .venv/Scripts/python.exe -m src.transformer --frac 0.05
"""
import argparse
import json
import math
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, get_linear_schedule_with_warmup)

from src.data import ROOT, SEED, identity_weights, load, sample
from src.evaluate import _auc, final_metric

MODEL_NAME = "distilbert-base-uncased"
RES = ROOT / "results"
CKPT = ROOT / "checkpoints"


def set_seed(seed=SEED):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TextDataset(torch.utils.data.Dataset):
    """先把所有文字轉成 token id（只做一次），訓練時直接取用。"""
    def __init__(self, texts, labels, tokenizer, max_length, weights=None):
        enc = tokenizer(list(texts), truncation=True, max_length=max_length)
        self.input_ids = enc["input_ids"]
        self.labels = np.asarray(labels, dtype=np.float32)
        # 每則留言在損失函數中的權重（沒指定就全部是 1）
        self.weights = (np.ones(len(self.labels), dtype=np.float32) if weights is None
                        else np.asarray(weights, dtype=np.float32))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {"input_ids": self.input_ids[i], "labels": self.labels[i],
                "weights": self.weights[i]}


def make_loader(df, tokenizer, max_length, batch_size, shuffle, label_col, weights=None):
    ds = TextDataset(df["comment_text"].values, df[label_col].values, tokenizer, max_length, weights)
    # 動態補齊（padding）：每個 batch 只補到該 batch 最長的長度，比固定補到 128 快很多
    collate = DataCollatorWithPadding(tokenizer)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate,
                      num_workers=0, generator=torch.Generator().manual_seed(SEED))


@torch.no_grad()
def predict(model, loader, device):
    """回傳每則留言「有毒」的機率（0~1）。"""
    model.eval()
    out = []
    for batch in tqdm(loader, desc="predict", leave=False):
        batch = {k: v.to(device) for k, v in batch.items() if k not in ("labels", "weights")}
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            logits = model(**batch).logits.float().squeeze(-1)
        out.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(out)


def train(frac=0.05, n=None, epochs=1, batch_size=32, lr=2e-5, max_length=128,
          soft_label=False, tag=None, id_weight=1.0):
    """
    frac / n：用多少比例（或多少筆）訓練資料
    id_weight：「提到族群但無毒」留言的權重，1 表示不加權（Phase 8 偏見改善實驗）
    soft_label：True 時用原始 0~1 分數（target）當訓練目標，False 用 0/1 標籤
    """
    set_seed()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    full = load("train")
    n = n or int(len(full) * frac)
    train_df = sample(full, n) if n < len(full) else full
    del full
    test = load("test_private")
    tag = tag or f"distilbert_n{n}{'_soft' if soft_label else ''}"
    print(f"[{tag}] 訓練 {len(train_df):,} 筆，裝置 {device}")

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    label_col = "target" if soft_label else "y"
    t0 = time.time()
    train_loader = make_loader(train_df, tok, max_length, batch_size, True, label_col,
                               identity_weights(train_df, id_weight))
    test_loader = make_loader(test, tok, max_length, 128, False, "y")
    # 訓練集抽 2 萬筆，用來算 train AUC（檢查過擬合）
    tr_eval = train_df.sample(min(20_000, len(train_df)), random_state=SEED)
    tr_eval_loader = make_loader(tr_eval, tok, max_length, 128, False, "y")
    print(f"tokenize 花了 {time.time() - t0:.0f} 秒")

    # num_labels=1：輸出一個分數，經過 sigmoid 變成「有毒」機率
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=1).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = epochs * len(train_loader)
    # 學習率先在前 6% 的步數由 0 慢慢升高（warmup），再線性下降到 0
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total_steps), total_steps)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")  # 半精度訓練，加速並省顯示記憶體
    loss_fn = torch.nn.BCEWithLogitsLoss(reduction="none")

    CKPT.mkdir(exist_ok=True)
    history = []
    t_train = time.time()
    for ep in range(epochs):
        model.train()
        pbar = tqdm(train_loader, desc=f"epoch {ep + 1}/{epochs}")
        running = 0.0
        for step, batch in enumerate(pbar):
            labels = batch.pop("labels").to(device)
            weights = batch.pop("weights").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                logits = model(**batch).logits.float().squeeze(-1)
            loss = (loss_fn(logits, labels) * weights).mean()
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running = 0.98 * running + 0.02 * loss.item() if step else loss.item()
            if step % 50 == 0:
                pbar.set_postfix(loss=f"{running:.4f}")
        # 每個 epoch 結束存 checkpoint（中斷時可以從這裡接著用）
        model.save_pretrained(CKPT / tag)
        tok.save_pretrained(CKPT / tag)
        history.append({"epoch": ep + 1, "train_loss": running})
    train_s = time.time() - t_train

    test["pred"] = predict(model, test_loader, device)
    train_auc = _auc(tr_eval["y"], predict(model, tr_eval_loader, device))
    m = final_metric(test)
    m.update(model=tag, n_train=len(train_df), n_params=n_params, train_s=train_s,
             samples_per_s=len(train_df) * epochs / train_s, train_auc=train_auc,
             epochs=epochs, lr=lr, batch_size=batch_size, max_length=max_length,
             soft_label=soft_label, id_weight=id_weight, history=history)
    (RES / "predictions").mkdir(parents=True, exist_ok=True)
    test[["id", "pred"]].to_parquet(RES / "predictions" / f"{tag}_test_private.parquet", index=False)
    m = {k: float(v) if isinstance(v, (np.floating,)) else v for k, v in m.items()}
    (RES / f"phase4_{tag}.json").write_text(json.dumps(m, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    print(json.dumps(m, ensure_ascii=False, indent=2))
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, default=0.05)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_length", type=int, default=128)
    ap.add_argument("--soft", action="store_true")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--id_weight", type=float, default=1.0)
    a = ap.parse_args()
    train(a.frac, a.n, a.epochs, a.batch_size, a.lr, a.max_length, a.soft, a.tag, a.id_weight)
