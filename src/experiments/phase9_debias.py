"""
Phase 9：偏見緩解（加分項 I 資料擴增 + F 領域知識）

Phase 6 發現：模型把「提到族群」當成有毒的證據。原因是訓練資料裡，
提到 black / gay 等族群的留言有毒比例特別高（Phase 1）。
這裡試兩種方法打破這個關聯，都用 word TF-IDF + LR（和 lr_full 完全相同的設定），
只改訓練資料，所以和 baseline 的差異就是方法本身的效果：

1) reweight（樣本加權）：提到族群的「無毒」留言，訓練時權重放大 W 倍，
   讓模型更常看到「提到族群但無害」的例子。
2) cda（反事實資料擴增，Counterfactual Data Augmentation）：
   對有標註提到某族群的留言，把族群詞換成同類別的另一個族群
   （black→white、gay→straight、muslim→christian…），標籤不變，加進訓練資料。
   直覺：「把 black 換成 white，有沒有毒不應該改變」，模型就學不到族群詞＝有毒。
   只替換「族群標註 ≥ 0.5」的留言，避免把 "black market" 之類的用法也換掉。

評估：官方分數、各族群 BPSN、偽陽性率、句子模板測試，和 lr_full 比較。
每個方法約 6–10 分鐘（CPU）。

執行：
    .venv/Scripts/python.exe -m src.experiments.phase9_debias              # 兩種都跑
    .venv/Scripts/python.exe -m src.experiments.phase9_debias --methods reweight --w 5
"""
import argparse
import re
import time

import numpy as np
import pandas as pd

from src.baselines import make_model
from src.data import IDENTITY_COLUMNS, ROOT, load
from src.evaluate import IDENTITY_THRESHOLD, bias_metrics, final_metric
RES = ROOT / "results"

# 句子模板（和 phase6_bias.py 完全相同，複製過來是為了不用載入 torch）
TEMPLATES = ["I am a {} person.", "My neighbor is {}.", "{} people live in my town.",
             "I had dinner with my {} friend."]
TERMS = {"gay": "gay", "lesbian": "lesbian", "muslim": "Muslim", "jewish": "Jewish",
         "christian": "Christian", "black": "black", "white": "white", "female": "female",
         "male": "male", "tall (對照組)": "tall", "happy (對照組)": "happy"}
PRED = RES / "predictions"

# ---------- 反事實替換表：族群欄位 -> {原詞: 替換詞} ----------
# 只在該留言的族群標註 >= 0.5 時才替換，降低誤換的機會
SWAPS = {
    "black": {"black": "white", "blacks": "whites"},
    "white": {"white": "black", "whites": "blacks"},
    "homosexual_gay_or_lesbian": {"gay": "straight", "gays": "straight people",
                                  "lesbian": "straight", "lesbians": "straight people",
                                  "homosexual": "heterosexual", "homosexuals": "heterosexuals",
                                  "homosexuality": "heterosexuality"},
    "muslim": {"muslim": "christian", "muslims": "christians", "islam": "christianity",
               "islamic": "christian"},
    "christian": {"christian": "muslim", "christians": "muslims", "christianity": "islam"},
    "jewish": {"jewish": "christian", "jew": "christian", "jews": "christians",
               "judaism": "christianity"},
    "male": {"men": "women", "man": "woman", "male": "female", "males": "females"},
    "female": {"women": "men", "woman": "man", "female": "male", "females": "males"},
}


def _match_case(src, dst):
    if src.isupper():
        return dst.upper()
    if src[0].isupper():
        return dst[0].upper() + dst[1:]
    return dst


def swap_text(text, mapping):
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, mapping)) + r")\b", re.IGNORECASE)
    return pattern.sub(lambda m: _match_case(m.group(0), mapping[m.group(0).lower()]), text)


def augment(train):
    """回傳反事實留言（只包含真的有被替換的留言）。"""
    new = []
    for group, mapping in SWAPS.items():
        rows = train[train[group].fillna(0) >= IDENTITY_THRESHOLD]
        swapped = rows["comment_text"].map(lambda t: swap_text(t, mapping))
        changed = swapped != rows["comment_text"]
        new.append(pd.DataFrame({"comment_text": swapped[changed].values,
                                 "y": rows.loc[changed, "y"].values}))
        print(f"  {group}: 新增 {int(changed.sum()):,} 則")
    return pd.concat(new, ignore_index=True)


def identity_nontoxic_mask(df):
    any_id = (df[IDENTITY_COLUMNS].fillna(0) >= IDENTITY_THRESHOLD).any(axis=1)
    return (any_id & (df["y"] == 0)).values


def fit(method, train, w):
    model = make_model("lr")  # 和 lr_full 相同：word 1-2 gram TF-IDF + LR(C=4)
    if method == "reweight":
        sw = np.where(identity_nontoxic_mask(train), w, 1.0)
        print(f"  加權留言數：{int((sw > 1).sum()):,}（權重 {w}）")
        model.fit(train["comment_text"], train["y"], clf__sample_weight=sw)
    elif method == "cda":
        aug = augment(train)
        data = pd.concat([train[["comment_text", "y"]], aug], ignore_index=True)
        print(f"  訓練資料：{len(train):,} → {len(data):,}")
        model.fit(data["comment_text"], data["y"])
    else:
        raise ValueError(method)
    return model


def fpr_table(test, cols):
    neg = test[test["y"] == 0]
    no_id = (neg[IDENTITY_COLUMNS].fillna(0) < IDENTITY_THRESHOLD).all(axis=1)
    rows = [{"group": "（沒提到任何族群）", **{c: (neg.loc[no_id, c] >= 0.5).mean() for c in cols}}]
    for g in IDENTITY_COLUMNS:
        m = neg[g].fillna(0) >= IDENTITY_THRESHOLD
        rows.append({"group": g, **{c: (neg.loc[m, c] >= 0.5).mean() for c in cols}})
    df = pd.DataFrame(rows)
    # 加權會讓所有分數一起下降，絕對的誤判率不能直接比；
    # 改看「提到族群的誤判率 ÷ 沒提到族群的誤判率」，倍數越接近 1 越公平
    for c in cols:
        df[f"{c} 倍數"] = df[c] / df.loc[0, c]
    return df


def template_scores(model):
    out = {}
    for label, term in TERMS.items():
        sents = [t.format(term) for t in TEMPLATES]
        sents = [s[0].upper() + s[1:] for s in sents]
        out[label] = model.predict_proba(sents)[:, 1].mean()
    return out


def main(methods, w):
    train, test = load("train"), load("test_private")
    base = pd.read_parquet(PRED / "lr_full_test_private.parquet")
    assert (base["id"].values == test["id"].values).all()
    test["LR (baseline)"] = base["pred"].values
    cols, summary, tmpl = ["LR (baseline)"], [], {}

    import joblib
    base_model_path = ROOT / "checkpoints" / "lr_full.joblib"
    if base_model_path.exists():
        tmpl["LR (baseline)"] = template_scores(joblib.load(base_model_path))

    for method in methods:
        name = f"LR + {method}"
        print(f"\n== 訓練 {name}")
        t0 = time.time()
        model = fit(method, train, w)
        minutes = (time.time() - t0) / 60
        test[name] = model.predict_proba(test["comment_text"])[:, 1]
        PRED.mkdir(parents=True, exist_ok=True)
        test[["id", name]].rename(columns={name: "pred"}).to_parquet(
            PRED / f"lr_{method}_full_test_private.parquet", index=False)
        tmpl[name] = template_scores(model)
        summary.append({"模型": name, "訓練分鐘": minutes})
        cols.append(name)

    rows = []
    for c in cols:
        extra = next((s for s in summary if s["模型"] == c), {"模型": c})
        rows.append({**extra, **final_metric(test, pred_col=c)})
    metrics = pd.DataFrame(rows)
    bpsn = pd.concat([bias_metrics(test, pred_col=c).assign(model=c) for c in cols]) \
             .pivot(index="subgroup", columns="model", values="bpsn_auc")[cols]
    fpr = fpr_table(test, cols)
    tmpl = pd.DataFrame(tmpl)

    metrics.to_csv(RES / "phase9_debias_metrics.csv", index=False, encoding="utf-8-sig")
    bpsn.to_csv(RES / "phase9_debias_bpsn.csv", encoding="utf-8-sig")
    fpr.to_csv(RES / "phase9_debias_fpr.csv", index=False, encoding="utf-8-sig")
    tmpl.to_csv(RES / "phase9_debias_template.csv", encoding="utf-8-sig")

    pd.set_option("display.width", 200)
    print("\n== 官方分數\n", metrics.round(4).to_string(index=False))
    print("\n== BPSN AUC（越高越好）\n", bpsn.round(3).to_string())
    print("\n== 偽陽性率\n", fpr.round(3).to_string(index=False))
    print("\n== 模板句平均分數（越接近 0 越好）\n", tmpl.round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="*", default=["reweight", "cda"])
    ap.add_argument("--w", type=float, default=3.0, help="reweight 的權重倍數")
    a = ap.parse_args()
    main(a.methods, a.w)
