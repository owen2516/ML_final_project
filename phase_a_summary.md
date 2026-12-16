# Jigsaw 2019 Phase A 結果

使用官方 `train.csv` 的 **1,804,874 筆、45 欄**。通過品質稽核後，Training Pool 共 **1,443,900 筆**，主目標毒性正例率為 **7.99%**，身分標註覆蓋率為 **22.44%**。完整 Development Validation 的常數預測驗收得到 **Overall ROC-AUC 0.500、Final Competition Score 0.500**。

## 1. Dataset Overview

資料來自使用者下載的 Jigsaw 2019 原始競賽 ZIP。本階段只讀取匯入的 `data/raw/train.csv` 作分析，原始 ZIP 只讀目錄以辨識其他檔案。正式分類目標為 `target >= 0.5`。六個 auxiliary toxicity attributes 用於描述性分析，24 個 identity attributes 刻畫留言是否提及身分。保留原始 soft scores、標註人數與文章等 metadata。Official Test、兩份 expanded test 及合併版 `all_data.csv` 保持封存。

[官方競賽](https://www.kaggle.com/competitions/jigsaw-unintended-bias-in-toxicity-classification/data) · [資料檔目錄](tables/dataset_files.csv) · [欄位規格](tables/dataset_schema.csv)

## 2. Data Quality

重複 ID、空留言、純空白留言、缺失主目標，以及越界的主目標、輔助與身分分數各為 0。總排除數為 **0**。排除 manifest 的欄位為原始列索引、ID 和原因。每個身分欄在官方訓練檔各缺 1,399,744 筆（77.55%），`parent_id` 缺 778,646 筆（43.14%）。

| 定義 | 重複群組 | 群內列數 | 最大群組 | soft target 不同的群組 | binary target 衝突 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact | 10,180 | 34,231 | 184 | 3,886 | 596 |
| Normalized | 12,534 | 40,900 | 194 | 5,070 | 809 |

Normalized 規則為 NFKC、casefold、去除首尾空白並合併連續空白，標點與否定詞均保留。群組內保留原列和原標註。以每組最大和最小 soft target 的差值彙整衝突嚴重度。

[品質總表](tables/data_quality_summary.csv) · [缺值表](tables/missing_values.csv) · [重複統計](tables/duplicate_statistics.csv) · [衝突差值分布](tables/conflicting_labels.csv)

## 3. Dataset Splitting

| Split | 筆數 | 毒性正例率 | 身分標註覆蓋率 |
| --- | ---: | ---: | ---: |
| Training Pool | 1,443,900 | 7.9938% | 22.4362% |
| Development Validation | 180,474 | 8.0167% | 22.4331% |
| Internal Holdout | 180,500 | 8.0022% | 22.5418% |

用 Seed 42 固定群組順序。群組依正規化文字的 SHA-256 建立，同一 ID 結合所涉及的群。分層考慮主目標、身分標註可用性、九個官方身分提及及六個輔助標籤。每個群組以組內任一陽性標記相應特徵。少於 20 個群組的細格會先合併到省略輔助標籤的分層，再合併到主目標及身分標註可用性的分層。依各層累計列數中點分配到 80/10/10，實際比例可受群大小與稀有組合影響。

合法來源列恰好各分配一次，跨 split ID 及群組交集均為 0。Train 與 Development 有 45,796 個共同 article IDs、49 個 publications 及 42,472 個 parent IDs。這些交集記錄了可能的 domain 和 context overlap。

20k ⊂ 150k ⊂ 300k ⊂ 600k 的訓練子集由 Training Pool 無放回抽取，另有獨立 50k validation manifest。本輪預設每個官方群體至少 30 筆提及毒性及 30 筆提及非毒性。50k 候選中，`psychiatric_or_mental_illness` 為 **29／109**，完整 dev 有 **111／384**。因此首輪評估使用完整 Development Validation，其九群體在兩種背景口徑下的三項 AUC 均可定義。八份切分及排除 manifest 重跑後 SHA-256 完全一致。

主切分只保存 ID、原始列索引及 group ID。訓練與開發區另存 nullable binary flags，未知維持 null，原始 soft scores 可按列索引回查。Internal Holdout 只做切分完整性與支持數檢查。

[切分 manifest](split_manifest.json) · [支持數](tables/split_identity_support.csv) · [標籤分布](tables/split_label_distribution.csv) · [群組交集](tables/split_duplicate_overlap.csv) · [metadata 交集](tables/split_metadata_overlap.csv) · [巢狀子集](tables/subset_statistics.csv)

## 4. Class Imbalance

| 屬性 | 正例 | 負例 | 正例率 | 負／正 |
| --- | ---: | ---: | ---: | ---: |
| target | 115,422 | 1,328,478 | 7.99377% | 11.51 |
| severe_toxicity | 9 | 1,443,891 | 0.00062% | 160,432.33 |
| obscene | 7,679 | 1,436,221 | 0.53182% | 187.03 |
| threat | 3,421 | 1,440,479 | 0.23693% | 421.07 |
| insult | 85,191 | 1,358,709 | 5.90006% | 15.95 |
| identity_attack | 10,710 | 1,433,190 | 0.74174% | 133.82 |
| sexual_explicit | 3,748 | 1,440,152 | 0.25957% | 384.25 |

各屬性以有效標註數作分母，本次 Training Pool 的七項均完整。觀察到 **47／128** 種組合。七項皆為負有 1,325,122 筆（91.77%），平均 Label Cardinality 為 0.1566，Label Density 為 2.24%。最常見的非全負組合是 `target+insult`，有 75,349 筆。

[標籤分布](tables/label_distribution.csv) · [128 種組合](tables/label_combinations.csv) · [標籤正例率圖](figures/label_positive_prevalence.png)

## 5. Soft Labels

主目標 mean 0.1030、median 0、SD 0.1971。0 和 1 分別占 70.08% 與 0.24%，中間值有 428,600 筆（29.68%）。Binary annotation entropy 平均 0.2322 bits，H ≥ 0.8 共 185,480 筆（12.85%）。0.8 為本輪描述性分組門檻。

4 人標註組有 948,076 筆，高熵占 0.010%。10 人組有 210,008 筆，高熵占 69.23%。標註人數同時影響比例的粒度，也可能與留言選取或標註流程有關。Soft target 能否改善分類或校準需要後續控制實驗。

[soft 統計](tables/soft_label_statistics.csv) · [六個分箱](tables/soft_target_bins.csv) · [熵](tables/annotation_entropy.csv) · [標註人數](tables/annotator_count_statistics.csv) · [熵與人數圖](figures/entropy_by_annotator_count.png)

## 6. Identity Distribution and Association

有任一身分標註的留言為 323,956 筆，毒性率 11.35%。未知組有 1,119,944 筆，毒性率 7.02%。兩組的 word-token 中位數分別為 53 和 39；平均熵分別為 0.3131 和 0.2088 bits。未知列在 EDA 中獨立計數。

官方九個屬性中，`black` 的提及留言毒性率最高，為 3,734／11,926（31.31%）。觀察到非提及組為 10.58%，差 20.73 個百分點。較少的提及類別中，`psychiatric_or_mental_illness` 有 816 筆毒性和 3,081 筆非毒性，兩者均為九個官方群體中的最低支持。24 個屬性中，有 5 個屬性至少一個列聯格低於 30 筆。條件機率都使用對應身分已標註的分母，缺值另列。

以上是留言及其標註的統計關聯。提及的身分可以重疊，且與留言作者身分、主題、文章和語境是不同資訊。

[覆蓋率](tables/identity_annotation_coverage.csv) · [九群體支持](tables/official_identity_group_support.csv) · [缺失組比較](tables/identity_missingness_analysis.csv) · [身分重疊](tables/identity_annotation_overlap.csv) · [身分數量分布](tables/identity_cardinality.csv) · [列聯表](tables/identity_toxicity_contingency.csv) · [條件機率與支持](tables/identity_toxicity_associations.csv) · [熱圖](figures/identity_toxicity_heatmap.png)

## 7. Text Length

| 單位 | Median | P90 | P95 | P99 | Max |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unicode code points | 202 | 747 | 953 | 999 | 1,906 |
| Whitespace-separated words | 35 | 128 | 159 | 178 | 317 |
| Word tokens | 42 | 151 | 186 | 211 | 810 |

Whitespace word 由 Unicode 空白切分。Word tokenizer 保留大小寫，將 Unicode 字母與數字序列及單字內的 apostrophe 視為詞，其他非空白符號各成一 token。分群包含毒性、輔助屬性、身分標註、官方群體和高低熵，群組可重疊。

Word 128 上限截斷 13.44% 的留言（毒性正例 10.78%），256 只截斷 312 筆（0.0216%）。Character 512 截斷 18.76%（正例 15.52%），1024 只截斷 7 筆（0.00048%）。保留比例以切至上限後的 token 或字元總數除以原始總數。Word TextCNN 初步建議 **256 tokens**，Character TextCNN 初步建議 **1024 code points**，各用 128 和 512 作短版對照。長度本身無法顯示截斷了哪些毒性線索。

[總體長度](tables/text_length_statistics.csv) · [分群長度](tables/subgroup_length_statistics.csv) · [Word 截斷](tables/word_truncation_rates.csv) · [Character 截斷](tables/character_truncation_rates.csv) · [截斷圖](figures/truncation_rate_comparison.png)

## 8. Evaluation Metrics

用 Training Pool 的毒性正例率 0.079938 作完整 Development Validation 的常數機率。180,474 筆的 ROC-AUC、三項 Bias AUC 的次方平均、Final Competition Score 均為 0.500。AP 0.080167 等於驗證正例率。在 0.5 門檻下 Accuracy 91.98%，Recall 和 F1 為 0，Precision 因無預測正例而未定義。Observed-only 的所有定義指標亦通過驗收。

34 項單元測試已通過。評分公式依官方文件和論文，群體清單、0.5 門檻、NaN 背景慣例與公開復刻核對。官方 Benchmark Kernel 原始碼在本機環境未取得，尚無官方排行榜端對端驗證。

[評分驗證](metric_validation.md) · [常數預測](tables/constant_prediction_metrics.csv) · [群體 AUC](tables/constant_prediction_subgroup_metrics.csv) · [單元測試](unit_tests.txt)

## 9. Initial Research Hypotheses

| 觀察及數值 | 假設 | 替代解釋 | 建議控制實驗 | 現有證據限制 |
| --- | --- | --- | --- | --- |
| 毒性正例 7.99%。常數決策 Accuracy 91.98%、毒性 Recall 0。 | 依 Accuracy 選模型可能忽略正例。 | 將來評估或部署盛行率可能改變。 | 共用表示與切分，並列 AP、ROC-AUC、F1 和 Recall。 | 目前只有常數驗收，未比較可學習模型。 |
| 29.68% 主目標是中間 soft score，12.85% 的 H ≥ 0.8。 | Soft target 可能改善機率校準。 | 標註人數、案源及取樣方式可影響 soft score。 | 固定同一 TextCNN、資料與預算，比較 binary 與 soft target 的 Brier、AP 及分熵層表現。 | 熵描述標註分歧，尚未量測模型不確定性或標記錯誤。 |
| 有標註／未知組毒性率為 11.35%／7.02%；`black` 的提及與非提及相差 20.73 個百分點。 | 模型可能對含身分提及的非毒性留言給出較高分。 | 主題、長度、語境和標註選取可能解釋差異。 | 在同一 dev 檢查 BPSN AUC 的兩種背景定義，並按長度或文章分層。 | EDA 是留言標註的關聯，沒有模型誤判證據。 |
| Word 128 與 Character 512 分別截斷 13.44%、18.76%。 | 放寬上限可能主要幫助較長留言。 | 短版可能已保有主要毒性訊號，長度也可能和主題混雜。 | 固定架構與資料，比較成對的長度上限，依原始長度回報 AP、Recall 及運算成本。 | 目前只量測長度與截斷，毒性訊號的位置未知。 |

## 10. Recommended Phase B

首輪可共用 150k Training Pool 子集和完整 Development Validation。字典、IDF、特徵選擇與訓練只用 Training Pool，先以預設決策門檻比較。以下為下一階段的起始設定。

| 模型 | 初始設定 |
| --- | --- |
| Word TF-IDF + Multinomial NB | 共用 word tokenizer，word n-grams 1–2、min_df 3、100k 欄上限，alpha 1。 |
| Word TF-IDF + Logistic Regression | 相同 word TF-IDF，L2、C 1，記錄收斂與 RAM。 |
| Character TF-IDF + Logistic Regression | Char n-grams 3–5、min_df 3、100k 欄上限、保留大小寫，沿用 LR 設定。 |
| Word TextCNN | 256 tokens、padding mask、單一 logit，128 tokens 作短版對照。 |
| Character TextCNN | 1024 Unicode code points、padding mask、單一 logit，512 code points 作短版對照。 |

## 11. Limitations

切分綁定正規化相同留言與同 ID，尚未執行 near-duplicate 偵測。文章、publication 及 parent 可跨區。分層只近似維持聯合分布，罕見交集及輔助屬性可有不穩定的支持數。A2–A6 是完整 Training Pool 統計，控制子集仍可能有抽樣差異。身分覆蓋率偏低，且有、無標註群體的分布不同。標註熵與 annotator count 的關聯無法用來確立因果。長度和模型建議未經訓練驗證。

## 12. Reproducibility

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export MPLCONFIGDIR=/tmp/jigsaw-phase-a-dec14-mpl
mkdir -p reports/phase_a
.venv/bin/python -m pytest -q -p no:cacheprovider | tee reports/phase_a/unit_tests.txt
.venv/bin/python -m scripts.run_phase_a
```

原始資料 SHA-256 `9bc510519bb010a46c343d9733f9abfb33d31127d7fc08d72237cdfcb7a982be`。設定 SHA-256 `cafcc4d572299f486a35625ee12051c6db43992029115ecb1e1485994820dfa3`。切分及 label flag hashes 見 manifest。主 Seed 42，validation 子集 Seed 43，訓練子集 Seed 為 42 加上子集大小。

Python 3.12.3，NumPy 2.5.5、pandas 3.1.2、SciPy 1.18.1、scikit-learn 1.9.1、Matplotlib 3.11.2、pyarrow 26.0.1。環境為 WSL Ubuntu、RTX 5060 Laptop GPU（8,151 MiB），本次以 CPU 完成。正式運行約 **37.0 秒**，峰值 RSS **4.25 GiB**。清單約 210 MiB，開發區旗標約 14 MiB。逐階段耗時、處理筆數、略過數及失敗狀態另記錄。

[設定](../../configs/phase_a.yaml) · [環境與完整版本](environment.json) · [資源](run_resources.json) · [執行紀錄](execution_log.csv) · [切分重跑校驗](split_reproducibility.json)

程式新增 `scripts/run_phase_a.py`、`src/phase_a_eda.py`、`src/phase_a_figures.py`、`configs/phase_a.yaml` 和 EDA 測試。調整 `scripts/prepare_jigsaw2019.py`、`src/jigsaw2019_data.py`、`src/bias_metrics.py`、README 與資料及評分測試。報表為彙整資料。逐筆 ID、列索引、分組與二元旗標在本機 Git 忽略的路徑。

已輸出 23 張 220 DPI 圖。[標籤 cardinality](figures/label_cardinality_distribution.png) · [軟標籤分布](figures/soft_label_distributions.png) · [身分缺失比較](figures/identity_missingness_comparison.png) · [身分毒性率差](figures/identity_prevalence_difference.png) · [文字長度分群](figures/text_length_by_identity.png)
