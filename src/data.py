"""
資料讀取模組：把 Kaggle 的 CSV 轉成 parquet，並提供統一的讀取函式。

使用的檔案：
- train.csv                  -> 訓練資料（標籤欄位叫 target）
- test_private_expanded.csv  -> 最終測試集（對應 Kaggle private leaderboard）
- test_public_expanded.csv   -> 額外的有標籤測試資料（對應 public leaderboard）

注意：all_data.csv 把 train 和 test 混在一起，不使用，避免資料洩漏。
"""
from pathlib import Path

import pandas as pd

# 專案根目錄（src/ 的上一層）
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PARQUET_DIR = DATA_DIR / "parquet"

SEED = 42  # 全專案固定的亂數種子

# 主標籤：0~1 分數，>= 0.5 視為有毒
LABEL = "target"
THRESHOLD = 0.5

# 毒性子類型
SUBTYPES = ["severe_toxicity", "obscene", "threat", "insult",
            "identity_attack", "sexual_explicit"]

# 比賽官方偏見指標使用的 9 個族群
IDENTITY_COLUMNS = [
    "male", "female", "homosexual_gay_or_lesbian", "christian", "jewish",
    "muslim", "black", "white", "psychiatric_or_mental_illness",
]

# 資料中所有的族群欄位（共 24 個）
ALL_IDENTITY_COLUMNS = [
    "asian", "atheist", "bisexual", "black", "buddhist", "christian", "female",
    "heterosexual", "hindu", "homosexual_gay_or_lesbian",
    "intellectual_or_learning_disability", "jewish", "latino", "male", "muslim",
    "other_disability", "other_gender", "other_race_or_ethnicity",
    "other_religion", "other_sexual_orientation", "physical_disability",
    "psychiatric_or_mental_illness", "transgender", "white",
]

# 我們要用到的欄位（其他像 likes、funny 等反應數據暫時不用）
KEEP_COLUMNS = ["id", "comment_text", LABEL] + SUBTYPES + ALL_IDENTITY_COLUMNS + [
    "identity_annotator_count", "toxicity_annotator_count"]

FILES = {
    "train": "train.csv",
    "test_private": "test_private_expanded.csv",
    "test_public": "test_public_expanded.csv",
}


def _convert(name: str) -> Path:
    """把一個 CSV 讀進來、統一欄位名稱，存成 parquet。"""
    out = PARQUET_DIR / f"{name}.parquet"
    df = pd.read_csv(DATA_DIR / FILES[name])
    # 測試檔的標籤欄位叫 toxicity，改名成和訓練資料一樣的 target
    if "toxicity" in df.columns:
        df = df.rename(columns={"toxicity": LABEL})
    # 用欄位「名稱」挑選（兩種檔案的欄位順序不同，不能用位置）
    df = df[KEEP_COLUMNS]
    df["comment_text"] = df["comment_text"].fillna("").astype(str)
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return out


def load(name: str = "train") -> pd.DataFrame:
    """
    讀取資料。name 可以是 'train'、'test_private'、'test_public'。
    第一次執行會把 CSV 轉成 parquet（約 1 分鐘），之後直接讀 parquet（幾秒）。
    會額外加上 y 欄位：target >= 0.5 為 1（有毒），否則為 0。
    """
    path = PARQUET_DIR / f"{name}.parquet"
    if not path.exists():
        print(f"第一次讀取 {name}，轉換成 parquet 中...")
        _convert(name)
    df = pd.read_parquet(path)
    df["y"] = (df[LABEL] >= THRESHOLD).astype(int)
    return df


def sample(df: pd.DataFrame, n: int, seed: int = SEED) -> pd.DataFrame:
    """依照有毒/無毒比例做分層抽樣，讓抽樣後的有毒比例和原資料一樣。"""
    frac = n / len(df)
    return (df.groupby("y", group_keys=False)
              .sample(frac=frac, random_state=seed)
              .reset_index(drop=True))



def identity_weights(df: pd.DataFrame, w: float):
    """
    偏見改善用的樣本權重：「提到 9 個族群之一、但無毒」的留言給 w，其他給 1，
    再除以平均值，讓整體權重的平均維持 1（不會等於偷偷改了學習率）。
    """
    mention = (df[IDENTITY_COLUMNS].fillna(0) >= 0.5).any(axis=1)
    out = ((mention & (df["y"] == 0)) * (w - 1.0) + 1.0).to_numpy()
    return out / out.mean()


if __name__ == "__main__":
    # 直接執行 python src/data.py 會把三個檔案都轉好
    for name in FILES:
        d = load(name)
        print(f"{name}: {len(d):,} 筆, 有毒比例 {d['y'].mean():.2%}")
