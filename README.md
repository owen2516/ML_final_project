# Jigsaw 惡意留言分類：效果與族群偏見比較

機器學習期末專題。用 180 萬則英文留言訓練模型判斷留言是否惡意，比較傳統機器學習和預訓練語言模型 DistilBERT，並檢查模型對不同族群是否公平。

## 給組員：從哪裡開始

| 你想做什麼 | 看這裡 | 要安裝東西嗎 |
|---|---|---|
| 看懂整個專題 | [零基礎說明 PDF](Jigsaw專題_零基礎說明.pdf) | 不用 |
| 查報告要用的數據和分析 | [results/REPORT_NOTES.md](results/REPORT_NOTES.md) | 不用 |
| 拿圖表放進報告 | [figures/](figures/) | 不用 |
| 自己跑程式 | 下面的步驟 | 要 |

準備報告只需要前三項，**不用重跑實驗**。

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

## 如何執行程式

需要 Windows、Python 3.11 和約 10 GB 的硬碟空間。以下指令都在 PowerShell 執行。

### 1. 下載專案並安裝套件

```powershell
git clone https://github.com/owen2516/ML_final_project.git
cd ML_final_project
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

PyTorch 有好幾 GB，會下載一段時間。

### 2. 先試跑（不需要下載資料）

```powershell
.venv\Scripts\python -m src.experiments.phase7_summary
```

它會用倉庫裡已有的數據重新產生模型比較圖。沒有出現錯誤，就代表環境裝好了。

### 3. 下載資料

1. 登入 Kaggle，到[比賽頁面](https://www.kaggle.com/competitions/jigsaw-unintended-bias-in-toxicity-classification)同意比賽規則。
2. 在 Data 頁面下載全部資料（約 720 MB）。
3. 在專案裡建立 `data` 資料夾，把壓縮檔解壓縮進去，讓 `data\train.csv` 這個路徑存在。

### 4. 跑一個小實驗

```powershell
.venv\Scripts\python -m src.experiments.phase2_baselines holdout --model lr --n 18048
```

這會用 1% 的資料訓練 Logistic Regression，官方分數應該約為 0.802。第一次執行要先轉換資料格式，會多花一點時間。

### 5. 跑完整實驗（選做）

請照順序執行，因為後面的程式會用到前面的結果。時間是在 i5-14500 和 RTX 4060 上測得的訓練時間。

| 順序 | 指令（前面都要加 `.venv\Scripts\python -m`） | 做什麼 | 時間 |
|---|---|---|---|
| 1 | `src.experiments.phase1_eda` | 資料統計 | |
| 2 | `src.experiments.phase2_baselines holdout --model nb` | Naive Bayes | 約 4 分 |
| 3 | `src.experiments.phase2_baselines holdout --model lr` | Logistic Regression | 約 6 分 |
| 4 | `src.experiments.phase3_features holdout --config wordchar_nbsvm` | NB-SVM | 約 36 分 |
| 5 | `src.transformer --n 1804874` | DistilBERT（需要 NVIDIA 顯示卡） | 約 2 小時 |
| 6 | `src.experiments.phase5_learning_curve` | 學習曲線 | |
| 7 | `src.experiments.phase6_bias` | 族群偏見分析，需要先跑完 3、4、5 | |
| 8 | `src.experiments.phase7_summary` | 整理總表和比較圖 | |

交叉驗證等其他指令寫在各程式開頭的說明。

### 常見問題

- **沒有 NVIDIA 顯示卡**：跳過第 5 和第 7 項，其他都能跑。
- **出現 `No module named 'src'`**：要先 `cd` 到專案根目錄再執行。
- **用 Mac**：路徑改成 `.venv/bin/python`，`requirements.txt` 裡的 `torch` 要改成不含 `+cu128` 的版本。圖表的中文字型是微軟正黑體，在 Mac 上可能顯示成方框。我們沒有在 Mac 上測試過。
- **重跑會覆蓋 `results/` 和 `figures/` 裡的檔案**：想還原就執行 `git restore results figures`。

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
