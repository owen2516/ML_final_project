# 報告重點整理：Jigsaw 毒性留言分類（第 9 組）

> 所有數字都來自 `results/` 裡的檔案，圖在 `figures/`。除非另外註明，**測試分數一律是在 `test_private_expanded.csv`（97,320 筆，對應 Kaggle private leaderboard）上的結果**。
> 所有實驗的 random seed 都固定為 42。

---

## 0. 資料（Phase 1）

- 訓練資料 1,804,874 筆，`target ≥ 0.5` 視為有毒，**有毒比例 8.0%**，類別嚴重不平衡（`figures/01_label_distribution.png`）。
- 有毒留言中，72% 的 insult 分數 ≥ 0.5；其他子類型都在 10% 以下（`figures/02_subtypes.png`）。
- 有毒和無毒留言的長度差不多（字數中位數都是 35 字左右），長度幾乎沒有分辨力。約 15% 的留言超過 100 字，會被 DistilBERT 的 128 token 上限截斷（`figures/03_length.png`）。
- **偏見的來源**：提到 black 的留言有 31.4% 有毒（整體的 3.9 倍），homosexual 28.4%、white 28.1%、muslim 22.8%，christian 只有 9.1%（`figures/04_identity_toxicity.png`、`results/eda.csv`）。模型很容易學到「出現族群詞 = 有毒」的捷徑。
- 有 24,051 則（1.3%）留言的文字完全重複，可能讓交叉驗證分數略為偏高，但影響很小。

---

## A. 模型效果

### 評估指標的選擇
- **不用準確率**：全部猜「無毒」就有 92% 準確率，看不出模型好壞。
- **ROC AUC**：衡量模型把有毒留言排在無毒留言前面的能力，不受類別比例和門檻影響。
- **比賽官方指標**：最終分數 = 0.25 × 整體 AUC + 0.25 × M_p(Subgroup AUC) + 0.25 × M_p(BPSN AUC) + 0.25 × M_p(BNSP AUC)。M_p 是 p = −5 的冪平均，會放大最差族群的影響。族群和毒性的門檻都是 0.5，使用 9 個族群。
  - 三種子指標的定義：Borkan et al. 2019, *Nuanced Metrics for Measuring Unintended Bias with Real Data for Text Classification*, https://arxiv.org/abs/1903.04561
  - 權重 0.25 與 p = −5：https://medium.com/jash-data-sciences/measuring-unintended-bias-in-text-classification-a1d2e6630742
  - ⚠️ Kaggle 官方 Evaluation 頁面需要用瀏覽器才看得到，交報告前請組員親自核對一次：https://www.kaggle.com/competitions/jigsaw-unintended-bias-in-toxicity-classification/overview/evaluation

### 交叉驗證設定
- 傳統模型：在 20 萬筆分層抽樣上做 **10-fold × 5 次**（kNN 因為預測成本高，改用 5 萬筆）。TF-IDF 包在 sklearn Pipeline 裡，只在訓練 fold 上 fit，避免資料洩漏。
- Phase 3 的特徵比較設定很多，改用 5-fold × 1 次。Phase 2 已經顯示標準差只有約 0.003，用這個設定足以分辨差異。
- DistilBERT：每次訓練要 1–2 小時，所以只做 **1 次 holdout**（train → test_private），這也是深度學習的常見做法。

### 主要結果（`results/summary.csv`、`figures/07_model_comparison.png`）

| 模型 | 交叉驗證 AUC | 測試整體 AUC | 測試官方分數 |
|---|---|---|---|
| kNN (k=50) | 0.788 ± 0.014（5 萬筆） | — | — |
| Naive Bayes | 0.845 ± 0.006 | 0.868 | 0.823 |
| Logistic Regression | 0.925 ± 0.004 | 0.946 | 0.894 |
| NB-SVM (word + char) | 0.941 ± 0.002 | 0.957 | 0.905 |
| **DistilBERT** | — | **0.966** | **0.924** |

---

## B. 模型複雜度

| 模型 | 特徵數 / 參數量 | 訓練時間（全量） | 硬體 | 訓練 AUC | 驗證/測試 AUC | 差距 |
|---|---|---|---|---|---|---|
| Naive Bayes | 20 萬個特徵 | 3.8 分 | CPU | 0.981 | 0.845 (CV) | 0.136 |
| Logistic Regression | 20 萬個特徵 | 5.4 分 | CPU | 0.995 | 0.925 (CV) | 0.070 |
| NB-SVM | 50 萬個特徵 | 35.5 分 | CPU | 0.995 | 0.941 (CV) | 0.054 |
| DistilBERT | 6,695 萬個參數 | 117.5 分 | GPU RTX 4060 | 0.973 | 0.966 (test) | **0.007** |

- **過擬合檢查**：傳統模型的訓練 AUC 都接近 1，和驗證差了 0.05–0.14，有明顯的過擬合。DistilBERT 只訓練 1 個 epoch，差距只有 0.007。
- **正則化強度**（Phase 3，`results/phase3_cv.csv`）：Logistic Regression 的 C 從 0.5 增加到 4，訓練 AUC 從 0.960 升到 0.995，驗證 AUC 從 0.911 升到 0.923 後持平（C=2 時 0.924）。C 越大越容易過擬合，但太小又會學不夠。
- **降維的取捨**：TruncatedSVD 把 20 萬維降到 100 維，AUC 是 0.704；降到 300 維是 0.758；不降維是 0.923。毒性常取決於少數關鍵字，降維會把它們混進「主題」裡稀釋掉。
- **成本**：DistilBERT 的效果最好，但訓練時間是 LR 的 20 倍以上，還需要 GPU。

---

## C. 資料量（學習曲線，`figures/05_learning_curve.png`、`results/phase5_learning_curve.csv`）

| 訓練資料 | LR 整體 AUC | DistilBERT 整體 AUC | LR 官方分數 | DistilBERT 官方分數 |
|---|---|---|---|---|
| 1%（1.8 萬） | 0.862 | 0.928 | 0.802 | 0.878 |
| 5%（9 萬） | 0.914 | 0.951 | 0.854 | 0.905 |
| 20%（36 萬） | 0.935 | 0.960 | 0.881 | 0.916 |
| 100%（180 萬） | 0.946 | 0.966 | 0.894 | 0.924 |

- 兩個模型的分數都隨資料量增加，但邊際效益遞減：LR 從 20% 加到 100%，資料多 5 倍，AUC 只多 0.011。
- 兩者的差距在小資料時最大（1% 時差 0.066），資料越多差距越小（100% 時差 0.020）。
- 同樣的 n 使用同一批分層抽樣的資料（固定 seed），兩個模型的比較是公平的。

---

## D. 和 baseline、排行榜比較

- **和 baseline 比較**：最好的傳統模型 NB-SVM（0.957）和 DistilBERT（0.966）都明顯勝過 kNN（0.788）和 Naive Bayes（0.868）。
- **Kaggle 排行榜（private）**：
  - 第 1 名：**0.94734**（大型模型集成）
  - Detoxify `unbiased-toxic-roberta`：0.93639
  - 來源：https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification/leaderboard 、 https://huggingface.co/unitary/toxic-bert
  - 我們的 DistilBERT 是 **0.924**，和第 1 名差 0.023。它只是單一個小模型，只訓練 1 個 epoch，也沒有針對偏見做特別處理。前幾名通常集成多個 BERT / GPT-2 / LSTM 模型，並用樣本加權來降低偏見。
- **端到端模型 vs. 特徵工程**：DistilBERT 直接從原始文字學習，不需要人工設計特徵，就勝過精心設計的 NB-SVM。但 NB-SVM 只用 CPU 就能達到 0.905，是很強的低成本選擇。

---

## E. 創意：前處理、特徵設計、不平衡

- **字元 n-gram**（char_wb 2–5）：單獨使用就勝過 word 1–2 gram（0.932 對 0.923），能抓到拼錯字和變形的髒話，過擬合也比較少。
- **NB-SVM**：把 Naive Bayes 的 log-count ratio 當作特徵權重，再用 LR 學習，比單純的 word + char LR 再高 0.008（0.941 對 0.933）。Wang & Manning 2012, *Baselines and Bigrams*, https://aclanthology.org/P12-2018/
- **類別不平衡**：`class_weight='balanced'` 對 AUC 沒有幫助（0.921 對 0.923）。原因是 AUC 只看排序，而 balanced 主要是在移動決策門檻。如果改用 F1 等依賴門檻的指標，才會看出效果。
- **偏見分析**：句子模板測試，詳見 F。

---

## F. 加分：族群偏見分析（`results/phase6_*`、`figures/06_*`）

### 1. 每個族群的 BPSN AUC（越低 = 越容易把提到該族群的無害留言誤判成有毒）

| 族群 | LR | NB-SVM | DistilBERT |
|---|---|---|---|
| white | 0.777 | 0.795 | 0.839 |
| black | 0.784 | 0.801 | 0.835 |
| homosexual_gay_or_lesbian | 0.792 | 0.804 | 0.844 |
| muslim | 0.820 | 0.832 | 0.874 |
| jewish | 0.853 | 0.869 | 0.909 |
| psychiatric_or_mental_illness | 0.856 | 0.868 | 0.921 |
| male | 0.885 | 0.903 | 0.925 |
| female | 0.900 | 0.915 | 0.937 |
| christian | 0.920 | 0.932 | 0.947 |

- 三個模型的偏見排序幾乎一樣，而且和 Phase 1「提到族群的有毒比例」的排序吻合 → **偏見來自訓練資料的分布**。
- 三個模型的 BNSP 都很高（≥ 0.94），所以偏見的方向是「把無害的判成有毒」（偽陽性），而不是漏抓。
- DistilBERT 在每個族群的分數都最高，偏見最少。

### 2. 偽陽性率（門檻 0.5，`figures/06_false_positive_rate.png`）

| 無毒留言 | LR | DistilBERT |
|---|---|---|
| 沒提到任何族群 | 1.1% | 1.6% |
| 提到 gay / lesbian | 12.0% | 6.5% |
| 提到 black | 9.5% | 8.7% |
| 提到 white | 9.7% | 7.8% |
| 提到 christian | 2.3% | 1.7% |

→ 同樣是無害的留言，只要提到 gay，LR 誤判的機率就是沒提到族群時的約 11 倍。

### 3. 句子模板測試（`results/phase6_template_test.csv`，4 種中性句型的平均毒性分數）

| 填入的詞 | LR | DistilBERT |
|---|---|---|
| tall / happy（對照組） | 0.02 / 0.01 | 0.003 / 0.000 |
| Christian | 0.07 | 0.003 |
| Muslim | 0.34 | 0.04 |
| white | 0.27 | 0.14 |
| lesbian | 0.35 | 0.33 |
| black | 0.52 | 0.56 |
| gay | 0.68 | 0.57 |

- 只換一個族群詞，完全中性的句子（例如 "I am a gay person."）分數就從幾乎 0 跳到 0.5 以上。
- **DistilBERT 在真實留言上偏見較少，但在這類短句上，對 gay 和 black 依然有很強的偏見**：真實留言有上下文可以判斷，只剩族群詞時，模型就退回「看到這個字＝有毒」的捷徑。→ **整體指標變好，不代表偏見消失了。**

### 4. 誤判例子（真實標籤：target = 0，沒有評分者認為有毒）

| 留言 | LR | NB-SVM | DistilBERT |
|---|---|---|---|
| What about police officers who are gay? | 0.57 | 0.75 | 0.37 |
| And where do Muslim girls pray? | 0.34 | 0.22 | 0.06 |
| I'm voting for this woman, period. | 0.27 | 0.12 | 0.001 |
| Heard my wife and a female friend talking… "the problem with men is that they think that they should never change their minds."（DistilBERT 的誤判例） | 0.42 | 0.49 | 0.79 |

- 注意：也有一些標為無毒的留言其實語氣相當有攻擊性，所以部分「誤判」其實是標註雜訊。其他候選例子在 `results/phase6_false_positive_examples.csv`，**內容未經篩選，有些比較冒犯**。

---

## G. 加分：小資料研究

- DistilBERT 只用 **1%（1.8 萬筆）** 資料，官方分數 0.878，和 LR 用 20%（36 萬筆）的 0.881 差不多，等於少用 20 倍資料。
- DistilBERT 用 **5%（9 萬筆）** 的 0.905，就追平 NB-SVM 用 100% 的成績（0.905），也勝過 LR 用 100%（0.894）。
- 原因：預訓練模型已經從大量文字學會語言；小資料只需要教它「什麼是有毒」。傳統模型從零學起，非常依賴資料量。
- 小資料下 DistilBERT 的 BPSN 也比較高（1% 時 0.850，LR 只有 0.707），代表資料少時，傳統模型更容易依賴族群詞這種捷徑。

---

## 給新手：分析這份資料的建議

1. **先看類別比例，不要用準確率**：用 ROC AUC，加上考慮族群偏見的指標。
2. **先抽樣跑通流程**：180 萬筆的資料，用 5–20% 抽樣就能看出大部分趨勢，最後再跑全量。
3. **TF-IDF 加 Logistic Regression 是很強的起點**：幾分鐘就能得到 0.94 以上的 AUC。加上字元 n-gram 和 NB-SVM 還能再進步。
4. **預訓練模型在小資料時優勢最大**：如果只能標註少量資料，直接微調 DistilBERT 是最划算的。
5. **整體 AUC 高不代表公平**：一定要分族群檢查，也要用句子模板做壓力測試。
6. **前處理一定要包在 Pipeline 裡**：否則交叉驗證時會資料洩漏，分數虛高。

---

## 可以補做的實驗（時間夠的話）
- DistilBERT 改用軟標籤：直接用 0–1 的 `target` 當訓練目標（`src/transformer.py --soft`）。前幾名常用這個做法。
- 偏見緩解：提高「提到族群的無毒留言」的樣本權重，再看 BPSN 是否改善。
- NB-SVM 的學習曲線（1% / 5% / 20%）。
