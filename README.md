# Jigsaw 惡意留言分類：效果與族群偏見比較

機器學習期末專題。用 180 萬則英文留言訓練模型判斷留言是否惡意，比較傳統機器學習和預訓練語言模型 DistilBERT，並檢查模型對不同族群是否公平。

## 給組員：從哪裡開始

| 你想做什麼 | 看這裡 | 要安裝東西嗎 |
|---|---|---|
| 看懂整個專題 | [零基礎說明 PDF](Jigsaw專題_零基礎說明.pdf) | 不用 |
| 查報告要用的數據和分析 | [results/REPORT_NOTES.md](results/REPORT_NOTES.md) | 不用 |
| 看組員做的資料分析（重複留言、標註分歧、留言長度） | [phase_a_summary.md](phase_a_summary.md)（裡面連到的表格、圖片和程式不在這個倉庫） | 不用 |
| 拿圖表放進報告 | [figures/](figures/) | 不用 |
| 自己跑程式 | 下面的步驟 | 要 |

準備報告只需要前四項，**不用重跑實驗**。

## 結果

測試資料為 `test_private_expanded.csv`（97,320 則），模型都用全部訓練資料訓練（TextCNN 另外留 5% 當驗證資料）。

| 模型 | 整體 AUC | 官方分數 | 訓練時間 |
|---|---|---|---|
| Naive Bayes | 0.868 | 0.823 | 3.8 分（CPU） |
| Logistic Regression | 0.946 | 0.894 | 5.4 分（CPU） |
| NB-SVM（詞 + 字元 n-gram） | 0.957 | 0.905 | 35.5 分（CPU） |
| TextCNN | 0.952 | 0.901 | 約 20 分（RTX 4060） |
| DistilBERT，只讀前 128 個 token | 0.966 | 0.924 | 117.5 分（RTX 4060） |
| **DistilBERT，預測時讀到 512 個 token** | **0.971** | **0.932** | 同上，不用重新訓練 |

官方分數由整體 AUC 和三種族群偏見 AUC 組成，各占四分之一。

![模型比較](figures/07_model_comparison.png)

（這張圖還沒有加入 TextCNN 和 512 token 的結果。）

- **資料少時，預訓練模型優勢最大**：DistilBERT 只用 5% 的資料（0.905），就超過用全部資料的 Logistic Regression（0.894）。
- **模型有族群偏見**：無害的留言沒提到族群時，Logistic Regression 的誤判率是 1.1%；提到同性戀時是 12.0%。DistilBERT 分別是 1.6% 和 6.5%。

![無害留言的誤判率](figures/06_false_positive_rate.png)

### 延伸實驗

**1. 讓 DistilBERT 讀完長留言**：原本只讀前 128 個 token，約 16% 的留言會被切掉。這些長留言的 AUC 在改讀 512 個 token 後，從 0.889 升到 0.954。這個想法是看過 `test_private` 才想到的，所以另外用沒用過的 `test_public` 確認，官方分數也從 0.922 升到 0.931。

**2. 減少族群偏見**：訓練時加重「提到族群但無毒」的留言，或改用 0–1 的原始毒性分數訓練。下表的 DistilBERT 只用 20% 的資料。

| 模型 | 官方分數 | 誤判率：無毒、提到同性戀 | 抓到率：有毒、提到族群 |
|---|---|---|---|
| Logistic Regression | 0.894 | 12.0% | 42.8% |
| Logistic Regression + 族群加權 | 0.897 | 5.2% | 35.8% |
| DistilBERT 20% | 0.916 | 7.0% | 50.6% |
| DistilBERT 20% + 族群加權 | 0.920 | 2.9% | 41.4% |
| DistilBERT 20% + 原始分數 | 0.920 | 3.4% | 40.9% |

- 族群加權確實減少偏見，代價是漏掉更多提到族群的有毒留言。
- 原始分數的誤判率較低，主要是因為模型給分整體變低，不代表偏見明顯減少。

**3. 組員補做：換族群詞（Phase 9）**：把訓練資料裡的族群詞互換（例如 black 換成 white），產生新的留言加進訓練資料。結果無效：官方分數從 0.894 降到 0.891，無毒、提到同性戀的留言被誤判的比例只從 12.0% 降到 10.4%。同一個程式也測了加權 3 倍，結果和上面一致（0.896、3.9%）。

**4. 組員補做：非線性實驗（Phase 10，老師的加分項 H）**：用 20% 的資料訓練三個版本的 TextCNN，每則最多讀 128 個詞。

| 版本 | 官方分數 |
|---|---|
| 原本：有激活函數（ReLU），取整句最強的片語 | 0.890 |
| 拿掉激活函數，仍取最強的片語 | 0.892 |
| 完全線性：拿掉激活函數，改取整句平均 | 0.857 |

- 只拿掉激活函數沒有影響，因為「取最強的片語」本身也是非線性的。改成線性的平均後，分數明顯下降。
- 解讀：一則留言只要有一段很兇就算有毒，模型需要非線性的方式挑出那一段。不過平均也會稀釋關鍵字，所以下降不完全是線性本身造成的。

**5. 模型在哪裡容易錯**：評分者意見最分歧的留言，DistilBERT 錯約 29%；意見一致的只錯 0.4%。

每個 DistilBERT 設定只訓練過一次，所以小幅差距可能受訓練隨機性影響。數據在 `results/phase8_*`、`results/phase9_*` 和 `results/phase10_*`。

前面各階段的數據與分析請見 [results/REPORT_NOTES.md](results/REPORT_NOTES.md)。零基礎說明 PDF、書面報告草稿和 REPORT_NOTES 都還沒有加入延伸實驗，最佳分數仍寫 0.924。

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

延伸實驗要先跑完上表的 3、4、5：

| 順序 | 指令（前面都要加 `.venv\Scripts\python -m`） | 做什麼 |
|---|---|---|
| 9 | `src.experiments.phase8_lr_weight` | Logistic Regression + 族群加權 |
| 10 | `src.textcnn --n 360974`，再跑 `src.textcnn` | TextCNN（20% 和全部資料） |
| 11 | `src.transformer --n 360974` | DistilBERT 20%（比較基準） |
| 12 | `src.transformer --n 360974 --id_weight 2 --tag weighted_n360974` | DistilBERT + 族群加權 |
| 13 | `src.transformer --n 360974 --soft --tag soft_n360974` | DistilBERT + 原始分數 |
| 14 | `src.experiments.phase8_analysis` | 比較與錯誤分析，需要先跑完 9–13 |
| 15 | `src.experiments.phase8_long_text` | 讀 128 和 512 個 token 的比較 |
| 16 | `src.experiments.phase8_confirm_public` | 用 `test_public` 再確認一次 |
| 17 | `src.experiments.phase9_debias` | 加權與換族群詞（Logistic Regression），需要先跑完 3 |
| 18 | `src.experiments.phase10_nonlinear --n 360974` | 非線性實驗，三個版本的 TextCNN |

交叉驗證等其他指令寫在各程式開頭的說明。

### 常見問題

- **沒有 NVIDIA 顯示卡**：跳過第 5、7 項和第 10 到 16 項，第 18 項會改用 CPU、很慢，其他都能跑。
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
