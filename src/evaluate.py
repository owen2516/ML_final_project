"""
評估模組：整體 ROC AUC + 比賽官方的偏見指標。

為什麼不用準確率？有毒留言只占約 8%，全部猜「無毒」就有 92% 準確率。
ROC AUC 衡量「隨機挑一則有毒留言和一則無毒留言，模型給有毒那則較高分數的機率」，
不受類別比例和分類門檻影響。

官方偏見指標（Jigsaw Unintended Bias 比賽）：
  三種子指標（定義出自 Borkan et al. 2019, "Nuanced Metrics for Measuring
  Unintended Bias with Real Data for Text Classification", arXiv:1903.04561）：
  - Subgroup AUC：只看提到某族群的留言。分數低 = 模型在這個族群內分不清有毒/無毒。
  - BPSN AUC（Background Positive, Subgroup Negative）：
      「沒提到該族群的有毒留言」+「提到該族群的無毒留言」。
      分數低 = 模型會把「只是提到族群」的無毒留言判成有毒（偽陽性偏見）。
  - BNSP AUC（Background Negative, Subgroup Positive）：
      「沒提到該族群的無毒留言」+「提到該族群的有毒留言」。
      分數低 = 模型對提到該族群的有毒留言給分偏低（偽陰性偏見）。

  最終分數 = w0 * 整體AUC + Σ_a w_a * M_p(該子指標在各族群的分數)
  M_p 是冪平均（power mean）：M_p(m) = (平均(m_s ^ p)) ^ (1/p)
  p 為負數時，最差的族群會被放大懲罰。

  ⚠️ 下列參數（p、權重、門檻）是比賽通用設定，尚待和 Kaggle Evaluation 頁面核對：
  https://www.kaggle.com/competitions/jigsaw-unintended-bias-in-toxicity-classification/overview/evaluation
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data import IDENTITY_COLUMNS

POWER = -5                 # 冪平均的 p
OVERALL_WEIGHT = 0.25      # 整體 AUC 的權重 w0
SUBMETRIC_WEIGHT = 0.25    # 三個偏見子指標各自的權重
IDENTITY_THRESHOLD = 0.5   # 族群分數 >= 0.5 視為「提到該族群」

SUBGROUP_AUC = "subgroup_auc"
BPSN_AUC = "bpsn_auc"
BNSP_AUC = "bnsp_auc"


def _auc(y, p):
    """安全版 AUC：只有一種類別時無法計算，回傳 NaN。"""
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return np.nan
    return roc_auc_score(y, p)


def bias_metrics(df: pd.DataFrame, pred_col: str = "pred", label_col: str = "y",
                 identities=IDENTITY_COLUMNS) -> pd.DataFrame:
    """
    計算每個族群的 Subgroup / BPSN / BNSP AUC。
    df 需要有：預測分數欄位、0/1 標籤欄位、各族群分數欄位（空值視為沒提到）。
    """
    y = df[label_col].values
    p = df[pred_col].values
    rows = []
    for g in identities:
        in_g = (df[g].fillna(0) >= IDENTITY_THRESHOLD).values
        rows.append({
            "subgroup": g,
            "subgroup_size": int(in_g.sum()),
            SUBGROUP_AUC: _auc(y[in_g], p[in_g]),
            # BPSN：族群內的無毒 + 族群外的有毒
            BPSN_AUC: _auc(*_select(y, p, (in_g & (y == 0)) | (~in_g & (y == 1)))),
            # BNSP：族群內的有毒 + 族群外的無毒
            BNSP_AUC: _auc(*_select(y, p, (in_g & (y == 1)) | (~in_g & (y == 0)))),
        })
    return pd.DataFrame(rows)


def _select(y, p, mask):
    return y[mask], p[mask]


def power_mean(values, p=POWER):
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    return np.power(np.mean(np.power(v, p)), 1 / p)


def final_metric(df: pd.DataFrame, pred_col: str = "pred", label_col: str = "y") -> dict:
    """回傳整體 AUC、三個子指標的冪平均、比賽最終分數。"""
    overall = _auc(df[label_col], df[pred_col])
    bm = bias_metrics(df, pred_col, label_col)
    out = {"overall_auc": overall}
    score = OVERALL_WEIGHT * overall
    for m in [SUBGROUP_AUC, BPSN_AUC, BNSP_AUC]:
        out[f"{m}_pmean"] = power_mean(bm[m])
        score += SUBMETRIC_WEIGHT * out[f"{m}_pmean"]
    out["final_metric"] = score
    return out
