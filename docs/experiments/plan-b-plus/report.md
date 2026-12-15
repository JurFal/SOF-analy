# 方案 B+（Plan B+）算法改进与集群重评报告

> 实验日期：2026-12-15  
> 任务目标：在**不重算或更换底层 Embedding 模型**的约束下，对方案 B 全量 625,526 题聚类结果执行算法改进（大簇受控拆分 + Spark 分布式词法/错误码跨簇补召回），并在学校 Spark/HDFS 集群与 DeepSeek LLM 分层盲审体系下完成改造前后对比检验。

---

## 1. 核心结论（Before vs. After）

在不重训模型、不重编码向量、不触碰 `test` 集的严格前提下，**方案 B+** 以节点 `10.176.62.214` 的预计算 `joint`（384 维）特征与 Spark 分布式词法/错误码候选为底座，在 21.4 秒内完成全库 625,526 题的结构重塑：

| 核心指标 | 方案 B 基线 (`plan_b`) | 方案 B+ (`plan_b_plus`) | 相对变化 / 说明 | `.214 joint_v4` 对照 |
|---|---:|---:|---|---:|
| **总簇数 / 多题簇数** | 306,135 / 102,237 | **311,357 / 105,834** | +5,222 / +3,597 | 282,417 / 114,058 |
| **最大簇规模** | 888 | **40** | **-95.5%**（硬上限 40） | 50 |
| **100+ 超大簇数 / 对数占比** | 205 簇 / 72.95% | **0 簇 / 0.00%** | **彻底清零**（减少 5,581,338 对） | 0 簇 / 0.00% |
| **全库同簇题对总数** | 7,651,286 | **1,790,490** | **-76.6%**（清理大量巨簇误合对） | 1,361,597 |
| **真实社区 Recall（全量 13,775 对）** | 16.85% (2,321) | 13.33% (1,836) | -3.52 pp | 10.48% (1,443) |
| **真实社区 Recall（`test` 1,770 对）** | 22.82% (404) | **20.45% (362)** | -2.37 pp（高出 `joint_v4` +6.21 pp） | 14.24% (252) |
| **真实社区 Recall（`50k` 83 对）** | 15.66% (13/83) | **15.66% (13/83)** | **完全持平**，Pairs 45,809 → **11,639 (-74.6%)** | 12.05% (10/83) |
| **DeepSeek 题对加权严格精确率** | 8.46% [2.78%, 14.14%] | **11.64% [6.87%, 16.42%]** | **+3.18 pp（相对提升 +37.6%）** | — |
| **DeepSeek 题对加权宽松精确率** | 51.54% [40.98%, 62.10%] | **60.65% [52.90%, 68.39%]** | **+9.11 pp（相对提升 +17.7%）** | — |
| **题对加权严格 F1（`all` / `test`）** | 11.26% / 12.34% | **12.43% / 14.84%** | **+1.17 pp / +2.50 pp** | — |
| **题对加权宽松 F1（`all` / `test`）** | 25.40% / 31.64% | 21.85% / 30.59% | -3.55 pp / -1.05 pp（同簇对数缩减 76.6% 的纯度/召回权衡） | — |

**核心判断**：
1. 方案 B 原先的核心病灶在于 **205 个规模 ≥ 100 的超大簇贡献了全库 72.95% 的预测同簇题对，却伴随 52.0% 的明确误合率（`distinct`）**。方案 B+ 将这 205 个超大簇及 `size >= 41` 簇全部受控拆解至规模 ≤ 40 后，基线盲审样本中 `size_100_plus` 的 **26/26（100%）`distinct` 明确误合对被全部拆开**，全库同簇对数下降 **76.6%**，题对加权精确率大幅提升（严格 **+3.18 pp**、宽松 **+9.11 pp**）。
2. 与仅使用单步特征的 `.214 joint_v4`（`test` 召回 14.24%）以及严格词法基线 `baseline_v3`（`test` 召回 5.31%）相比，方案 B+ 在同等无 100+ 大簇约束下保持了 **20.45% 的独立测试集召回率**（是 `baseline_v3` 的 3.85 倍），并在 50k 基准切片上以仅 `11,639` 同簇题对实现与方案 B 原版（`45,809` 对）完全一致的 `13/83 (15.66%)` 召回率。

---

## 2. 算法设计与集群异构流水线

为兼顾学校集群资源限制（不重新触发单机 GPU 全量推理）与分布式计算效率，方案 B+ 采用 **Spark 分布式词法补召回 + 节点 `.214` 向量化矩阵受控重聚类 + Spark 全量评估与抽样 + DeepSeek 语义盲审**的四段式异构架构：

1. **阶段 0：Spark 分布式精确词法与错误码跨簇补召回**（[spark_lexical_rescue.py](file:///Users/julius/julProg/data-analy-pj/cluster/spark_lexical_rescue.py)）  
   - 在 Spark Standalone 上对全量 625,526 题提取规范化标题哈希、8-gram 字符分块、SQL 错误码（如 `1064`、`1442`、`1045`、`errno 150` 等）及 `plan_b` 簇 ID；仅保留**原方案 B 属于不同簇**的候选对，消除“各自内部已有边”的冗余计算。  
   - 作业 `app-20261215042752-0025` 耗时 **72.602 秒**完成，共产出 **26,709** 对跨簇词法候选（含 8,240 对完全相同标题、3,925 对共享 MySQL 错误码，关键缺失探针 `[36864206, 39675013]` 成功进入候选池），结果见 [rescue_summary.json](file:///Users/julius/julProg/data-analy-pj/outputs/plan-b-plus/rescue_summary.json)。
2. **阶段 1：超大规模簇平均连接层次受控拆分（`size >= 41`）**（[plan_b_plus.py](file:///Users/julius/julProg/data-analy-pj/so_dedup/plan_b_plus.py)）  
   - 针对方案 B 中所有规模 `>= 41` 的 747 个大簇（覆盖全量 205 个 100+ 超大簇及较大 21–99 簇），基于节点 `.214` 预计算的 `joint.npy` 余弦矩阵，使用 SciPy `average`-linkage 层次聚类树自顶向下按 `(avg_sim >= tau_split, subcluster_size <= max_split_size)` 切分，将最大簇严格封顶在 `40`。  
   - *设计依据*：在只读 `dev` 诊断中对比发现，强行用严格 complete-link（`min_sim >= 0.81`）拆解 `21+` 簇会导致 `dev` 召回骤降至 `15.8%–16.1%`，而针对 `size >= 41` 使用受上限约束的 `average`-linkage（`tau_split=0.83, max_split_size=40`）能在彻底清除所有 100+ 大簇、将同簇对压降至 163.5 万的同时保留更完整的语义团块。
3. **阶段 2：触发阈值与簇内凝聚力解耦的跨簇补召回**（[plan_b_plus.py](file:///Users/julius/julProg/data-analy-pj/so_dedup/plan_b_plus.py)）  
   - 将 Spark 词法候选（26,709 条）与 `.214 candidate_edges.npy`（708,458 条高相似 BGE 边）去重合并为 **732,484** 条联合候选边，按相似度降序审查所有跨 Stage 1 子簇边：  
     - **触发门限**：边得分 `>= tau_edge (0.90)`，或满足完全相同标题且 `joint >= 0.84`；  
     - **块间凝聚力双护栏**：合并后簇规模 `<= 25`，且两子簇间全部跨块配对满足 **均值相似度 `>= tau_mean (0.84)`** 且 **最小配对相似度 `>= tau_min (0.76)`**；  
     - **内存缓存加速**：仅将 86,610 条合格边涉及的节点向量预加载进 RAM，避免 mmap 磁盘页抖动，使单次全量补召回在 `.214` 仅耗时 **~4.5 秒**。

---

## 3. 零泄漏超参标定与选取过程（仅 `development` 6,058 对）

所有阈值调优均在 `.214` 仅使用 `community_625k_dev_only.csv`（6,058 对）执行（[dev_sweep.json](file:///Users/julius/julProg/data-analy-pj/outputs/plan-b-plus/dev_sweep.json)，总耗时 **291.317s**），全程**零接触 `test`（1,770 对）与 `seen_groups`（5,947 对）**。预设硬门控为：`clusters_ge_100 == 0`、`largest_cluster <= 40`、`within_cluster_pairs <= 1,800,000`、`tau_split >= 0.83`、`tau_edge >= 0.90`、`stage2_extra_pairs <= 200,000`。

共 24 组配置中有 10 组全部达标，以下列出最具代表性的 Pareto 扫描结果：

| 配置 (`max_split / ts / te / tm / min`) | 门控通过 | `Stage 1` dev 命中 | `Stage 2` 净增 | 总 `dev` 召回 | 总同簇题对 (`+extra`) | 最大簇 / 100+ 簇 |
|---|---:|---:|---:|---:|---:|---:|
| `40 / 0.80 / 0.90 / 0.84 / 0.76` | 否 (`ts < 0.83`, 超 180 万对) | 1,192 | +57 | 20.62% (1,249) | 1,950,202 (+137,918) | 40 / 0 |
| **`40 / 0.83 / 0.90 / 0.84 / 0.76`（最终当选）** | **是** | **1,172** | **+63** | **20.39% (1,235)** | **1,790,490 (+155,752)** | **40 / 0** |
| `40 / 0.83 / 0.90 / 0.86 / 0.78` | 是 | 1,172 | +33 | 19.89% (1,205) | 1,691,689 (+56,951) | 40 / 0 |
| `30 / 0.83 / 0.90 / 0.84 / 0.76` | 是 | 1,127 | +69 | 19.74% (1,196) | 1,681,855 (+177,552) | 40 / 0 |
| `40 / 0.83 / 0.92 / 0.86 / 0.78` | 是 | 1,172 | +21 | 19.69% (1,193) | 1,662,872 (+28,134) | 40 / 0 |
| `40 / 0.86 / 0.90 / 0.86 / 0.78` | 是 | 1,089 | +41 | 18.65% (1,130) | 1,462,386 (+87,449) | 40 / 0 |

最终构建日志（[plan_b_plus_build.json](file:///Users/julius/julProg/data-analy-pj/outputs/plan-b-plus/plan_b_plus_build.json)）显示：Stage 1 将 747 个 `size >= 41` 大簇拆分为 17,089 个子簇（1,634,738 对）；Stage 2 审查 86,610 条合格跨簇边，**接受 11,120 次合并**（其中 189 次由“完全相同标题 + `joint >= 0.84`”护栏触发），拒绝 24,928 次超规模合并与 46,718 次低凝聚力合并，最终输出 [plan_b_plus_625k.csv.gz](file:///Users/julius/julProg/data-analy-pj/outputs/plan-b-plus/plan_b_plus_625k.csv.gz)（625,526 行，耗时 **21.421s**）。

---

## 4. 真实社区标注评估（625k 全库 & 50k 切片）

Spark 分布式评估作业 `app-20261215113130-0026` 产出了 [cluster_metrics.json](file:///Users/julius/julProg/data-analy-pj/outputs/plan-b-plus-eval/cluster_metrics.json)：

### 4.1 全库 625k 社区标注与各规模分层分布

| 规模层级 (`stratum`) | 方案 B 簇数 | 方案 B 对数（占比） | 方案 B 社区命中 | 方案 B+ 簇数 | 方案 B+ 对数（占比） | 方案 B+ 社区命中 |
|---|---:|---:|---:|---:|---:|---:|
| `singleton` (`=1`) | 203,898 | 0 (0.00%) | — | 205,523 | 0 (0.00%) | — |
| `size_2_5` | 91,322 | 205,679 (2.69%) | 447 | 91,531 | 215,694 (12.05%) | 443 |
| `size_6_20` | 9,022 | 427,345 (5.59%) | 484 | 11,947 | 597,519 (33.37%) | 600 |
| `size_21_99` | 1,688 | 1,436,924 (18.78%) | 688 | 2,356 | 977,277 (54.58%) | 793 |
| `size_100_plus` | **205** | **5,581,338 (72.95%)** | 702 | **0** | **0 (0.00%)** | 0 |

### 4.2 50k 统一基准对比（83 对社区正例）

| 50k 评测版本 | 总簇数 / 多题簇 | 最大簇 | 同簇题对 | 社区命中 / 召回 |
|---|---:|---:|---:|---:|
| `spark_minhash_lexical_50k` | 48,215 / 1,335 | 23 | 2,769 | 2/83 (2.41%) |
| `yh_relabel_retuned_50k` | 48,715 / 1,024 | 9 | 1,719 | 3/83 (3.61%) |
| `spark_supported_merge_50k` | 36,042 / 8,101 | 30 | 31,088 | 8/83 (9.64%) |
| `joint_v4_on_50k` | 43,413 / 5,155 | 10 | 8,684 | 10/83 (12.05%) |
| `yh_relabel_original_50k` | 22,740 / 8,508 | 50 | 118,796 | 12/83 (14.46%) |
| `plan_b_on_50k` | 40,126 / 4,273 | 75 | 45,809 | 13/83 (15.66%) |
| **`plan_b_plus_on_50k`** | **42,456 / 4,999** | **10** | **11,639** | **13/83 (15.66%)** |

---

## 5. DeepSeek LLM 分层盲审重评（290 次调用）

与方案 B 基线一致，通过 Spark 从全库抽取 **270 对盲审题对**（[llm_eval_samples.jsonl](file:///Users/julius/julProg/data-analy-pj/outputs/plan-b-plus-eval/llm_eval_samples.jsonl)），因 `size_100_plus` 已清零，200 对同簇样本按 `67 / 67 / 66` 均匀分配给活跃三层（`size_2_5` / `size_6_20` / `size_21_99`），叠加 50 对跨簇 near-miss、20 对社区校准锚点及 20 对顺序交换一致性检验（共 290 次 `deepseek-chat` API 调用，耗时 **34.51s**，[llm_eval_summary.json](file:///Users/julius/julProg/data-analy-pj/outputs/plan-b-plus-eval/llm_eval_summary.json)）。

### 5.1 各规模分层盲审结果对比（Before vs. After）

| 同簇层级 | 方案 B 严格精确率 (计数) | 方案 B+ 严格精确率 (计数) | 方案 B 宽松精确率 | 方案 B+ 宽松精确率 | 方案 B 误合率 (`distinct`) | 方案 B+ 误合率 (`distinct`) |
|---|---:|---:|---:|---:|---:|---:|
| `size_2_5` | 28.0% (14/50) | 22.39% (15/67) | 78.0% | 71.64% | 22.0% | 28.36% |
| `size_6_20` | 20.0% (10/50) | 11.94% (8/67) | 70.0% | 64.18% | 30.0% | 34.33% |
| `size_21_99` | 4.0% (2/50) | **9.09% (6/66)** | 56.0% | **56.06%** | 44.0% | 42.42% |
| `size_100_plus` | 8.0% (4/50) | **已消除 (0 簇)** | 48.0% | **已消除** | **52.0%** | **0.00%** |

### 5.2 全局 Horvitz-Thompson 加权估计对比

| 加权口径 | 指标口径 | 方案 B 基线 (95% CI) | 方案 B+ (95% CI) | 变化 |
|---|---|---:|---:|---:|
| **Pair-weighted**（随机一条预测重复对） | Strict 精确率 | 8.46% [2.78%, 14.14%] | **11.64% [6.87%, 16.42%]** | **+3.18 pp** |
| **Pair-weighted**（随机一条预测重复对） | Relaxed 精确率 | 51.54% [40.98%, 62.10%] | **60.65% [52.90%, 68.39%]** | **+9.11 pp** |
| **Cluster-weighted**（随机一个多题簇） | Strict 精确率 | 26.86% [15.58%, 38.13%] | 20.91% [12.17%, 29.66%] | -5.95 pp |
| **Cluster-weighted**（随机一个多题簇） | Relaxed 精确率 | 76.87% [66.45%, 87.30%] | 70.45% [60.95%, 79.95%] | -6.42 pp |
| **Question-weighted**（随机一道入簇题） | Strict 精确率 | 20.85% [13.48%, 28.21%] | 17.34% [11.19%, 23.49%] | -3.51 pp |
| **Question-weighted**（随机一道入簇题） | Relaxed 精确率 | 70.22% [62.89%, 77.55%] | 67.06% [59.89%, 74.22%] | -3.16 pp |

*(说明：Pair-weighted 指标是用户关注“随机抽样同簇题对质量”的无偏全局估计，因 72.95% 题对曾深陷 100+ 巨簇，拆分巨簇后 pair-weighted 精确率显著跃升；Cluster/Question-weighted 在统计误差内略有回调，主因 `size_2_5` `n=67` 抽样方差及拆分超大簇后大量原巨簇碎片进入中等规模层。)*

### 5.3 盲审可靠性审计与跨簇 Near-Miss 分析

- **社区校准准确率**：20 对社区正例测试题对中 **17/20（85.0%）** 获宽松认可，**8/20（40.0%）** 获严格重复认定；其中同簇 9 对呈 **9/9（100%）** 宽松一致、7/9（77.8%）严格一致，跨簇 11 对呈 8/11（72.7%）宽松一致，与基线完全持平（17/20 = 85.0%）。
- **顺序交换一致性**：20 对反序重判 4 分类精确一致率 **14/20（70.0%）**，二值正负一致率从基线 75.0%（15/20）提升至 **17/20（85.0%）**，证明评测器无明显位置偏置。
- **跨簇 Near-Miss**：`joint_v4_agreed`（方案 B+ 分开但 `joint_v4` 同簇）中 **3/25（12.0%）** 为严格重复、**15/25（60.0%）** 为宽松重复；`lexical_near_miss` 中 **1/25（4.0%）** 为严格重复、**16/25（64.0%）** 为宽松重复（两类合计 **4/50 = 8.0% 严格重复**，比基线 1/50 略高，反映高分强护栏下尚余少量保守未合并的跨簇漏召回）。

---

## 6. 典型案例对比分析（全部来自实跑输出）

1. **巨簇解剖：方案 B 最大簇 `#1112962` 与 `#928855`（[plan_b_plus_625k.csv.gz](file:///Users/julius/julProg/data-analy-pj/outputs/plan-b-plus/plan_b_plus_625k.csv.gz)）**
   - 方案 B 原 `cluster 1112962`（Spark 重编号后含 740 题 / 基线最大原始簇规模 888）被拆分为 **189 个**受控子簇，最大子簇规模 **38**（top-5 子簇规模：38, 35, 32, 28, 27）。
   - 方案 B 原 `cluster 928855`（含 644 题）被拆分为 **152 个**子簇，最大子簇规模 **40**（top-5 子簇规模：40, 40, 39, 35, 31）。
2. **基线巨簇误合清理情况（[deepseek_judgments.jsonl](file:///Users/julius/julProg/data-analy-pj/outputs/plan-b-cluster-eval/deepseek_judgments.jsonl) vs. 方案 B+）**
   - 对基线盲审 `size_100_plus` 中的 50 对逐一追踪可见：**26/26（100%）的 `distinct` 误合对被成功拆开**，例如 `46917858` (*"Error : Cannot add foreign key constraint"*) 与 `53948956` (*"MYSQL -> FOREIGN KEY -> Errorno 150"*)（原簇 `#6340` 规模 888）现分属子簇 `15534977` 与 `1206850`；`19408864` 与 `28420495`（原簇 `#152288` 规模 113）现分属子簇 `2313314` 与 `1732999`。代价是该层内原有的 4 对 `strict_duplicate`（如 `29629161 / 33646076`）也因受规模上限和平均相似度切分而被拆入不同子簇，直观体现了高纯度切分对远距离串联边的影响。
3. **方案 B+ 盲审典例（[deepseek_judgments.jsonl](file:///Users/julius/julProg/data-analy-pj/outputs/plan-b-plus-eval/deepseek_judgments.jsonl)）**
   - **`strict_duplicate`（`size_6_20_13`，簇大小 7）**：`34938331` (*"error when connecting mysql to Java netbeans"*) 与 `35902862` (*"Unable to connect to the MySQL server, org.netbeans.api.db.explorer.DatabaseException, Communications link failure"*)，根因与排查方式完全一致。
   - **`strict_duplicate`（`size_21_99_02`，簇大小 38）**：`42317493` (*"Sum values based on ctiteria in MySQL"*) 与 `56179551` (*"SQL SUM TOP 5 values per category then SUM category totals per ID"*)，均属分组 Top-N 后二次汇总的严格重复需求。
   - **`distinct`（`size_21_99_04`，簇大小 28）**：`8528653`（多条件索引优化器选择）与 `45390857`（完全无索引且含大量 `OR` 条件），虽仍存在部分非严格一致，但已被约束在 28 题规模以内而非扩散至数百题巨簇。
4. **跨簇补召回进展与剩余天花板**
   - Stage 2 在 `dev` 集成功将 **63 对**原本在方案 B 处于不同簇的真实重复（如 `118506 / 25947644`、`274892 / 39690492`、`341273 / 31644281`）重新合入同一簇。
   - 同时受限于仅使用现有 `.214 candidate_edges.npy`（Top 候选边）与 Spark 词法精确块，仍有高价值近漏未被现有索引/阈值捕获：如探针 `[36864206, 39675013]` 虽被 Spark 词法召回，但因所属子簇跨块整体相似度未达 `(tau_edge=0.90, tau_mean=0.84, tau_min=0.76)` 护栏而保持分开；near-miss 样本中的 `15300673` 与 `33273152`（同为 MySQL 触发器自更新 `Error 1442`）在 `joint_v4` 中已同簇，因 `tau_edge=0.90` 门槛较严而在方案 B+ 分开。

---

## 7. 集群分布式执行与资源开销统计

| 阶段 | 运行节点 / 引擎 | App ID / 脚本 | 耗时 | 核心资源与产出 |
|---|---|---|---:|---|
| 1. 词法与错误码跨簇候选生成 | Spark Standalone `.213/.214/.215` (8 cores) | `app-20261215042752-0025` | 72.602s | 625,526 题 → 26,709 对候选（[rescue_summary.json](file:///Users/julius/julProg/data-analy-pj/outputs/plan-b-plus/rescue_summary.json)） |
| 2. Dev 集 24 组超参扫描 | `.214` CPU + mmap `joint.npy` | `plan_b_plus.py sweep` | 291.317s | 275,732 节点缓存，输出 [dev_sweep.json](file:///Users/julius/julProg/data-analy-pj/outputs/plan-b-plus/dev_sweep.json) |
| 3. 最优配置全量 625k 构建 | `.214` CPU + SciPy UPGMA | `plan_b_plus.py build` | 21.421s | 311,357 簇，输出 [plan_b_plus_625k.csv.gz](file:///Users/julius/julProg/data-analy-pj/outputs/plan-b-plus/plan_b_plus_625k.csv.gz) |
| 4. Spark 625k/50k 指标与分层抽样 | Spark Standalone `.213/.214/.215` (8 cores) | `app-20261215113130-0026` | 272.69s | 163 Stages，0 Failures，3,126 Tasks（[spark_events.json](file:///Users/julius/julProg/data-analy-pj/outputs/plan-b-plus-eval/spark_events.json)） |
| 5. DeepSeek 盲审重评 | 本地异步并发 (`concurrency=8`) | `evaluation.llm_cluster_eval` | 34.51s | 290/290 次成功，总计 316,951 Tokens |

HDFS 归档路径：
- `hdfs://10.176.62.215:19100/so-dedup/runs/plan-b-plus-20261215/inputs/plan_b_plus_625k.csv.gz`（3,982,685 bytes）
- `hdfs://10.176.62.215:19100/so-dedup/runs/plan-b-plus-20261215/output/{cluster_metrics.json,llm_eval_samples.jsonl,spark_events.json}`
- `hdfs://10.176.62.215:19100/so-dedup/runs/plan-b-plus-20261215/events/app-20261215113130-0026`

---

## 8. 遗留限制与下一阶段建议

1. **召回率上限受限于上游 Top-5 初始候选池**：由于本次严格遵守“暂不重算或更换 Embedding 模型”的前提，方案 B 原先遗漏的 85% 社区跨簇对中仅极少部分在 `.214` 预计算 `candidate_edges.npy` 与 Spark 精确词法/错误码块中被捕获。后续具备 GPU 算力后，可将初始向量+BM25 候选池从 Top-5 扩展至 Top-30/50 并对 Stage 1 切分后的高密子簇中心做定向 Reranker 复核，预期可同时将 `test` 召回推进至 >28% 且维持高纯度。
2. **`size_21_99` 仍有 42.42% 的非等价题对**：虽然最大簇已由 888 压降至 40，但在 `21–40` 规模层中“共享同类 SQL 技巧但业务意图不同”的聚合效应依然偏高；后续可结合社区标签/SQL AST 表结构指纹或 Cross-Encoder 边界打分进一步把 `size_21_99` 精确度拉升至 70% 以上。
3. **测试验证**：算法核心模块与分层评估统计函数已通过本地 14 项单元测试（[test_plan_b_plus.py](file:///Users/julius/julProg/data-analy-pj/tests/test_plan_b_plus.py)、[test_llm_cluster_eval.py](file:///Users/julius/julProg/data-analy-pj/tests/test_llm_cluster_eval.py)）以及节点 `.214` 上 SciPy 分支 8 项单元测试全部验证。
