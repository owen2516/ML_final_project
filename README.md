# Jigsaw 惡意留言分類：效果與族群偏見比較

機器學習期末專題。用 180 萬則英文留言訓練模型判斷留言是否惡意，比較傳統機器學習和預訓練語言模型 DistilBERT，並檢查模型對不同族群是否公平。

**沒學過機器學習？** 請先看 [零基礎說明（PDF，8 頁）](Jigsaw專題_零基礎說明.pdf)。

## 結果

測試資料為 `test_private_expanded.csv`（97,320 則），模型都用全部訓練資料訓練。

| 模型 | 整體 AUC | 官方分數 | 訓練時間 |
|---|---|---|---|
| Naive Bayes | 0.868 | 0.823 | 3.8 分（CPU） |
| Logistic Regression | 0.946 | 0.894 | 5.4 分（CPU） |
| NB-SVM（詞 + 字元 n-gram） | 0.957 | 0.905 | 35.5 分（CPU） |
| **DistilBERT** | **0.966** | **0.924** | 117.5 分（RTX 4060） |

官方分數由整體 AUC 和三種族群偏見 AUC 組成，各占四分之一。

![模型比較](figures/07_model_comparison.png)

- **資料少時，預訓練模型優勢最大**：DistilBERT 只用 5% 的資料（0.905），就超過用全部資料的 Logistic Regression（0.894）。
- **模型有族群偏見**：無害的留言沒提到族群時，Logistic Regression 的誤判率是 1.1%；提到同性戀時是 12.0%。DistilBERT 分別是 1.6% 和 6.5%。

![無害留言的誤判率](figures/06_false_positive_rate.png)

完整數據與分析請見 [results/REPORT_NOTES.md](results/REPORT_NOTES.md)。

## 如何重現

在 Windows、Python 虛擬環境下執行過。DistilBERT 需要 NVIDIA 顯示卡。

1. 安裝套件：

   ```powershell
   python -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
   ```

2. 到 [Kaggle 比賽頁面](https://www.kaggle.com/competitions/jigsaw-unintended-bias-in-toxicity-classification)同意規則、下載資料，解壓縮到 `data/`。本倉庫不包含資料。

3. 在專案根目錄執行，例如：

   ```powershell
   .venv\Scripts\python -m src.experiments.phase1_eda
   .venv\Scripts\python -m src.experiments.phase2_baselines cv --model lr --n 200000
   .venv\Scripts\python -m src.experiments.phase2_baselines holdout --model lr
   .venv\Scripts\python -m src.experiments.phase3_features holdout --config wordchar_nbsvm
   .venv\Scripts\python -m src.transformer --frac 0.05
   ```

   其他實驗的指令寫在各程式開頭的說明。

## 資料夾

| 路徑 | 內容 |
|---|---|
| `src/` | 資料讀取、特徵、模型、評估指標 |
| `src/experiments/` | 各階段的實驗程式 |
| `results/` | 實驗數據（CSV、JSON）與分析筆記 |
| `figures/` | 圖表 |
| `docs/` | 產生零基礎說明 PDF 的程式 |

## 注意

資料集含有冒犯性的真實留言，本倉庫沒有收錄未經篩選的原始留言。
