# 方案 B 聚类效果集群试跑与 DeepSeek 分层语义评估报告

**实验日期**：2026-12-15  
**主基准**：方案 B（`azusa-nami/sof-analy`）625,526 题全量聚类产物 [`cluster-assignments.csv.gz`](file:///Users/julius/.gemini/antigravity/brain/0e1a0c15-46f1-4bc6-9732-87ff086d97dd/scratch/plan-b/results/cluster-assignments.csv.gz)  
**计算集群**：课程 5 节点集群（`10.176.62.211~215`，Spark 3.5.8 Standalone + HDFS 3.3.6，实测确认无 GPU）  
**LLM 语义评审模型**：DeepSeek `deepseek-chat`（官方 API，盲审 + 位置互换一致性 + 社区人工真值校准）

---

## 1. 集群实况与已有产物盘点

在提交本次 Spark 评测任务前，先对 `.213`、`.214`、`.215` 节点硬件资源及历史实验产物进行了现场核验：

| 节点 | 逻辑核 | 总内存 | 本次检查可用内存 | GPU | 已有关键数据与模型资产 |
|---|---:|---:|---:|---|---|
| `10.176.62.213` | 8 | 15.5 GiB | ~3.9 GiB | 无（`nvidia-smi` 不存在） | Spark Master（`:17077`）、Worker（2 核 / 3 GiB）、MiniLM、5k/50k 历史运行日志 |
| `10.176.62.214` | 4 | 7.6 GiB | ~4.3 GiB | 无（`nvidia-smi` 不存在） | Spark Worker（4 核 / 4 GiB）、`bge-small-en-v1.5`/`minilm`/`quora`、625k 全量产物 `clusters_joint_v4` 与 `clusters_baseline_v3` |
| `10.176.62.215` | 4 | 7.6 GiB | ~6.6 GiB | 无（`nvidia-smi` 不存在） | Spark Worker（4 核 / 4 GiB）、HDFS NameNode/DataNode（`hdfs://10.176.62.215:19100`）、原始 Parquet 与 50k Spark 产物 |

> [!NOTE]
> `.211` 节点仅注册 1 核 / 512 MiB；本次 Spark 作业设置 `--executor-memory 1280m --executor-cores 2 --total-executor-cores 8`，所有 Executor 均调度在 `.213`、`.214`、`.215` 上稳定执行。

### 分布式评测作业执行遥测

通过 [`cluster/spark_plan_b_eval.py`](file:///Users/julius/julProg/data-analy-pj/cluster/spark_plan_b_eval.py) 在集群上对 625,526 题全量与 50,000 题固定切片执行分布式指标计算与分层无偏抽样（应用 ID：`app-20261215033106-0024`，事件汇总见 [`spark_events.json`](file:///Users/julius/julProg/data-analy-pj/outputs/plan-b-cluster-eval/spark_events.json)）：

| 指标 | 实测结果 |
|---|---:|
| Spark 版本 / 总耗时 | Spark 3.5.8 / **190.384 秒**（Python 主脚本 190.353 秒） |
| 节点成功任务分布 | `.215`: 883 tasks · `.214`: 857 tasks · `.213`: 798 tasks（共 **2,538 tasks**） |
| 成功阶段数 / 失败数 | 133 stages / **0 failures** |
| HDFS 归档目录 | `hdfs://10.176.62.215:19100/so-dedup/runs/plan-b-eval-20261215/output/` |

---

## 2. 真实社区标注评估（Spark 集群全量复核）

以 Stack Overflow `PostLinks` 中两端均在语料内的 `LinkTypeId=3` 重复链接为真实社区标注（全量 625k 共 **13,775 对**，按重复组隔离切分为 `development` 6,058 对、`test` 1,770 对、`seen_groups` 5,947 对；其中语料内最大连通子组 `in_corpus_giant_comp` 含 3,188 对；50k 固定切片含 **83 对**），完整实测结果见 [`cluster_metrics.json`](file:///Users/julius/julProg/data-analy-pj/outputs/plan-b-cluster-eval/cluster_metrics.json)。

### 2.1 625,526 题全量对比：方案 B vs 集群已有 625k 方案

| 方案（625,526 题） | 总簇数 | 多题簇数 | 最大簇 | 簇内总题对 | 全部社区召回 (13,775) | 开发集召回 (6,058) | 独立测试集召回 (1,770) | Seen Groups (5,947) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **方案 B (`plan_b_625k`)** | 306,135 | 102,237 | 888 | 7,651,286 | **16.85%** (2,321) | **23.72%** (1,437) | **22.82%** (404) | **8.07%** (480) |
| **集群 `.214` (`joint_v4_625k`)** | 282,417 | 114,058 | 50 | 1,361,597 | 10.48% (1,443) | 16.31% (988) | 14.24% (252) | 3.41% (203) |
| **集群 `.214` (`baseline_v3_625k`)** | 565,851 | 44,329 | 38 | 97,011 | 3.59% (494) | 5.86% (355) | 5.31% (94) | 0.76% (45) |

核对结论：**集群 Spark 复算完全复现了方案 B 仓库报告的全部基线数字**（306,135 簇、最大簇 888、7,651,286 同簇题对、全部社区召回 2,321/13,775 = 16.85%、测试集召回 404/1,770 = 22.82%）。同时对比 `.214` 已有 CPU 全量产物可见：
- `joint_v4`（BGE-small-en-v1.5 + HNSW + 完全链接且上限 50 题）仅产生 136 万同簇题对（仅为方案 B 的 17.8%），即取得 14.24% 测试集召回；
- 方案 B 的测试集召回高出 `joint_v4` 8.58 个百分点，但代价是同簇题对膨胀了 **5.62 倍**，而这部分膨胀主要来自大簇。

### 2.2 方案 B 簇规模分层结构与社区命中分布

| 簇规模层 | 簇数（占多题簇） | 题目数（占入簇题） | 簇内题对（占总题对） | 社区正例命中数（占 2,321 命中） |
|---|---:|---:|---:|---:|
| `size_2_5`（2~5 题） | 91,322 (**89.32%**) | 231,894 (**55.00%**) | 205,679 (2.69%) | 447 (19.26%) |
| `size_6_20`（6~20 题） | 9,022 (8.82%) | 86,310 (20.47%) | 427,345 (5.59%) | 484 (20.85%) |
| `size_21_99`（21~99 题） | 1,688 (1.65%) | 64,074 (15.20%) | 1,436,924 (18.78%) | 688 (29.64%) |
| `size_100_plus`（≥100 题） | 205 (**0.20%**) | 39,350 (9.33%) | **5,581,338 (72.95%)** | **702 (30.25%)** |
| `singleton`（单题） | 203,898 (—) | 203,898 (—) | 0 (0%) | 0 (0%) |

> [!IMPORTANT]
> 仅占多题簇 **0.20%**（205 个）的 `size_100_plus` 大簇，贡献了方案 B **72.95%** 的簇内题对（5,581,338 对）和 **30.25%** 的社区正例召回（702/2,321）。这说明均匀抽样（按题对等概率）几乎完全被 205 个大簇主导，既无法代表 89.32% 的小簇质量，也解释了为何必须进行**按簇规模分层的质量检验**。

### 2.3 50,000 题固定切片横向对比（83 对真实社区标注）

在同一批 50,000 题（`sample-ids.txt`）与 83 对社区正例上，对比集群 HDFS 已有 Spark/重标定产物与全量方案切片投影：

| 方案（50,000 题切片） | 来源 | 总簇数 | 多题簇数 | 最大簇 | 簇内总题对 | 社区命中 (83 对) | 社区召回率 |
|---|---|---:|---:|---:|---:|---:|---:|
| `plan_b_on_50k` | 方案 B 全量结果投影至 50k | 40,126 | 4,273 | 75 | 45,809 | **13** | **15.66%** |
| `yh_relabel_original_50k` | HDFS `yh-relabel-50000` 原图 | 22,740 | 8,508 | 50 | 118,796 | 12 | 14.46% |
| `joint_v4_on_50k` | `.214` 全量 `joint_v4` 投影至 50k | 43,413 | 5,155 | 10 | 8,684 | 10 | 12.05% |
| `spark_supported_merge_50k` | HDFS `supported-merge` Spark 簇 | 36,042 | 8,101 | 30 | 31,088 | 8 | 9.64% |
| `yh_relabel_retuned_50k` | HDFS `yh-relabel` 重调阈值完全链接 | 48,715 | 1,024 | 9 | 1,719 | 3 | 3.61% |
| `spark_minhash_lexical_50k` | HDFS `scale-50000` Spark MinHash 词法 | 48,215 | 1,335 | 23 | 2,769 | 2 | 2.41% |
| `yh_relabel_content_50k` | HDFS `yh-relabel` 纯内容高阈值 | 49,910 | 82 | 4 | 99 | 0 | 0.00% |

*注：`plan_b_on_50k` 是将 625k 全量聚类的 50k 节点子图投影评估（未包含跨出 50k 边界的间接连通），方案 B 独立 50k 语料 GPU 重跑实验在 [`findings.md`](file:///Users/julius/.gemini/antigravity/brain/0e1a0c15-46f1-4bc6-9732-87ff086d97dd/scratch/plan-b/docs/experiments/gpu-dedup/findings.md) 中报告为 `20/83 (24.10%)`、`26,344` 对。此处清楚揭示了集群纯 Spark MinHash 词法版在真实社区标注上的严重不足（仅 `2/83 = 2.41%`）。*

---

## 3. DeepSeek 分层抽样 + LLM 语义检验

### 3.1 评估设计（[`evaluation/llm_cluster_eval.py`](file:///Users/julius/julProg/data-analy-pj/evaluation/llm_cluster_eval.py)）

针对“真实社区标注覆盖稀疏”和“均匀 30 对抽样受大簇主导且缺乏漏判检测”的问题，本实验构建了共 **290 次 `deepseek-chat` 盲审调用**的四维评估集（原始样本 [`llm_eval_samples.jsonl`](file:///Users/julius/julProg/data-analy-pj/outputs/plan-b-cluster-eval/llm_eval_samples.jsonl)，评审结果 [`deepseek_judgments.jsonl`](file:///Users/julius/julProg/data-analy-pj/outputs/plan-b-cluster-eval/deepseek_judgments.jsonl)，统计汇总 [`llm_eval_summary.json`](file:///Users/julius/julProg/data-analy-pj/outputs/plan-b-cluster-eval/llm_eval_summary.json)）：

1. **簇内分层无偏抽样（200 对）**：按 `size_2_5`、`size_6_20`、`size_21_99`、`size_100_plus` 四层各抽 50 对（每层内按簇内题对数 $s(s-1)/2$ 加权抽簇后均匀取对，保证层内对所有无序题对严格等概率）。
2. **跨簇高相似近邻漏判抽检（50 对）**：全部满足方案 B 判为不同簇——其中 25 对为 `.214` `joint_v4`（簇大小 2~50）合并但方案 B 拆分（`joint_v4_agreed`），25 对为标题罕见词倒排召回且标题 Jaccard ≥ 0.55（至少共享 3 个实词）但方案 B 与 `joint_v4` 均拆分的题对（`lexical_near_miss`）。
3. **社区真实重复校准集（20 对）**：从独立 `test` 集的 1,770 对社区标注中随机抽取 20 对作为盲审基准。
4. **位置互换一致性检验（20 对）**：从 4 个簇内层各取前 5 对，调换 Question A / B 顺序后再次盲审。

所有输入均通过 `clean_for_llm()` 剥离 `Possible Duplicate:` / `This question already has an answer here:` 等 Stack Overflow 提示框以防泄漏，随机化 A/B 顺序，且不向模型透露任何簇 ID、簇规模或标注来源。判定标签严格区分 **严格重复（`strict_duplicate`）**、**同解通用（`shared_solution`）**、**不同问题（`distinct`）** 与 **证据不足（`uncertain`）**。

### 3.2 评审可靠性与成本校准

| 检验维度 | 样本量 | 实测结果 | 解读 |
|---|---:|---|---|
| **SO 社区真值校准（全部 20 对）** | 20 | 宽松一致 **17/20 (85.0%)**（95% CI `[64.0%, 94.8%]`）；严格重复 **7/20 (35.0%)**；`distinct` 3/20 (15.0%) | 说明社区人工关链本身也有约一半属于“核心解法通用/规范问答（`shared_solution`）”，DeepSeek 对社区真实判重标准的覆盖度高 |
| **SO 校准分层（按方案 B 是否命中）** | 8 / 12 | 方案 B 命中组：**8/8 (100.0%)** 宽松一致（5 严格 + 3 通用）；方案 B 漏判组：**9/12 (75.0%)** 宽松一致（2 严格 + 7 通用） | DeepSeek 对方案 B 已找回的正例完全认可，同时能识别出社区链中存在少量较宽泛的泛化关联 |
| **A/B 顺序互换一致性** | 20 | 四分类完全一致 **14/20 (70.0%)**；二值一致（`strict+shared` vs `distinct`）**15/20 (75.0%)** | 5 对二值不一致全部发生在 `shared_solution <-> distinct` 边界（4 对位于 `size >= 6` 簇），`strict_duplicate` 与 `distinct` 之间 **0 次翻转** |
| **API 耗时与 Token 消耗** | 290 | 总耗时 **39.32s**；Prompt 294,487 tokens（缓存命中 36,480 + 未命中 258,007），Completion 33,998 tokens（共 **328,485 tokens**） | 极低成本且可 1 分钟内完成全量抽检，适合作为持续迭代回归闸门 |

### 3.3 方案 B 簇内分层语义精确率（200 对）

| 簇规模层 | 样本数 | `strict_duplicate` | `shared_solution` | `distinct` (误合) | 严格精确率 (95% Wilson CI) | 宽松精确率 (95% Wilson CI) |
|---|---:|---:|---:|---:|---:|---:|
| `size_2_5` | 50 | 14 | 25 | 11 (22.0%) | **28.0%** `[17.5%, 41.7%]` | **78.0%** `[64.8%, 87.2%]` |
| `size_6_20` | 50 | 10 | 25 | 15 (30.0%) | **20.0%** `[11.2%, 33.0%]` | **70.0%** `[56.2%, 80.9%]` |
| `size_21_99` | 50 | 2 | 26 | 22 (44.0%) | **4.0%** `[1.1%, 13.5%]` | **56.0%** `[42.3%, 68.8%]` |
| `size_100_plus` | 50 | 4 | 20 | **26 (52.0%)** | **8.0%** `[3.2%, 18.8%]` | **48.0%** `[34.8%, 61.5%]` |
| **4 层未加权汇总** | 200 | 30 | 96 | 74 (37.0%) | 15.0% `[10.7%, 20.6%]` | 63.0% `[56.1%, 69.4%]` |

**核心发现**：随着簇规模增大，**误合率（`distinct`）呈严格单调上升**（`22.0% → 30.0% → 44.0% → 52.0%`），而严格精确率从 `28.0%` 暴跌至 `4.0%–8.0%`。当簇超过 20 题时，宽松精确率已跌破 60%；超过 100 题时，**超过一半（52.0%）的同簇题对实际上是不同问题**。

### 3.4 Post-Stratified 全局估计与近似 F1

利用各层在全局中的实际占比，按 Horvitz-Thompson 分层估计公式计算三种口径的全局精确率、标准误（SE）、95% 置信区间及对应的近似 F1：

| 全局加权口径 | 口径含义 | 严格精确率 (95% CI) | 宽松精确率 (95% CI) | 近似 F1（搭配全部社区召回 16.85%） | 近似 F1（搭配测试集召回 22.82%） |
|---|---|---:|---:|---:|---:|
| **`pair_weighted`**（按 765 万题对占比加权） | 等同于题对均匀抽样，直接对齐方案 B 原 30 对审计 | **8.46%** `[2.78%, 14.14%]` | **51.54%** `[40.98%, 62.10%]` | 严格 11.26% / 宽松 **25.40%** | 严格 12.34% / 宽松 **31.64%** |
| **`cluster_weighted`**（按 10.2 万多题簇占比加权） | 衡量用户查看典型聚类簇的纯度 | **26.86%** `[15.58%, 38.13%]` | **76.87%** `[66.45%, 87.30%]` | 严格 20.71% / 宽松 **27.64%** | 严格 24.68% / 宽松 **35.20%** |
| **`question_weighted`**（按 42.2 万入簇题占比加权） | 衡量单道问题被分到正确同伙的概率 | **20.85%** `[13.48%, 28.21%]` | **70.22%** `[62.89%, 77.55%]` | 严格 18.64% / 宽松 **27.18%** | 严格 21.79% / 宽松 **34.45%** |

> [!WARNING]
> **对方案 B 原 80.0% 抽样精确率的关键修正**：方案 B 原报告使用 30 对均匀随机抽样得到 24/30 = **80.0%**（Wilson 95% CI `[62.7%, 90.5%]`）。在扩大样本至 200 对并控制 `100+` 大簇占比（72.95%）后，同一目标总体（`pair_weighted`）的宽松精确率实际为 **51.54%**（95% CI `[40.98%, 62.10%]`），**严格精确率更是低至 8.46%**。这证明原 30 对样本既存在小样本抽样上偏，又因宽泛合并口径掩盖了 205 个大簇的严重误合。

### 3.5 跨簇高相似近邻漏判分析（50 对）

| 近邻漏判来源（均被方案 B 拆入不同簇） | 样本数 | `strict_duplicate` | `shared_solution` | `distinct` | 潜在漏判率（严格 / 宽松） |
|---|---:|---:|---:|---:|---:|
| `joint_v4_agreed`（`.214` BGE+完全链接合并但 B 拆分） | 25 | 0 | 10 | 15 | 0.0% / **40.0%** `[23.4%, 59.3%]` |
| `lexical_near_miss`（标题 Jaccard ≥ 0.55 但 B 与 `joint_v4` 均拆分） | 25 | 1 | 14 | 10 | 4.0% / **60.0%** `[40.7%, 76.6%]` |
| **合计近邻抽检** | 50 | 1 | 24 | 25 | 2.0% / **50.0%** `[36.6%, 63.4%]` |

### 3.6 典型案例剖析（来自 DeepSeek 盲审记录）

- **典型严格重复（命中）**：
  - `size_6_20_11`（簇 `#792875`, size=17）：`[17834634]` *"Any Other Faster Execution Method For This MYSQL search query?"* vs `[50537859]` *"Better solution to using many "OR LIKE" operators in mysql?"* → `strict_duplicate` (conf=0.95)：均定位到大表多 `OR LIKE '%keyword%'` 性能瓶颈并寻求替代方案。
  - `size_21_99_18`（簇 `#3999232`, size=47）：`[24766580]` *"Accessible only by logged in users pages"* vs `[28071347]` *"Restrict access to page with session_start()"* → `strict_duplicate` (conf=0.90)：均问 PHP 登录后如何用 `session_start()` 保护页面并重定向。
- **典型同解通用（非严格重复，但解法共享）**：
  - `size_6_20_09`（簇 `#9555207`, size=6）：`[12924299]` *"Left Join only returning one row"* vs `[45170409]` *"Mysql. Left joint with count not working"* → `shared_solution` (conf=0.93)：均是 `LEFT JOIN + COUNT` 缺少按父表主键 `GROUP BY` 导致的聚合异常。
- **大簇 `100+` 典型误合（主题或报错表象相近，根因完全不同）**：
  - `size_100_plus_06`（簇 `#1112962`, size=740）：`[21569682]` *"Problems with sign in page"* vs `[22865458]` *"Can't select user from mysql table."* → `distinct` (conf=0.85)：前者是 PHP 未执行查询且比较未定义变量，后者是表名变量未展开引起的 SQL 语法错误。
  - `size_100_plus_07`（簇 `#3330188`, size=108）：`[17903708]` *"Sql match against multiple words"* vs `[28672848]` *"PDO SQLSTATE[42000]: Syntax error or access violation: 1064"* → `distinct` (conf=0.90)：前者询问 `AGAINST` 多词检索语法，后者是 `MATCH` 子句位置及占位符语法错误。
  - `size_100_plus_08`（簇 `#928855`, size=644）：`[5039112]` *"Problem with "Cannot add or update a child row: a foreign key constraint fails""* vs `[22122244]` *"Unable to add data into database with foreign key constraints"* → `distinct` (conf=0.85)：前者问外键子表插入整体流程，后者是空字符串未转 `NULL` 的特定报错。
- **跨簇高相似漏判案例**：
  - `near_miss_lexical_24`（Title Jaccard = `0.8889`，**方案 B 与 `joint_v4` 双双漏判**）：`[36864206]` *"SQLSTATE[HY000] [1698] Access denied for user 'root'@'localhost'"* vs `[39675013]` *"Magento 2 - SQLSTATE[HY000] [1698] Access denied for user 'root'@'localhost'"* → `strict_duplicate`：两题根因完全一致（MariaDB `unix_socket` 认证限制导致 PHP 应用无法用 `root` 密码登录）。
  - `near_miss_joint_v4_21`（`joint_v4` 合并但方案 B 拆分）：`[35388147]` *"Getting errors when adding a foreign and reference key in mysql"* vs `[48221279]` *"Mysql create table with two foreign keys referencing primary key"* → `shared_solution` (conf=0.82)：均因外键只引用了复合主键的部分列触发 `errno 150`。

---

## 4. 三仓库独立代码审查与对前期结论的评估

通过直接阅读原始仓库、方案 A（[`complete_link.py`](file:///Users/julius/.gemini/antigravity/brain/0e1a0c15-46f1-4bc6-9732-87ff086d97dd/scratch/plan-a/so_dedup/clustering/complete_link.py)、[`refinement.py`](file:///Users/julius/.gemini/antigravity/brain/0e1a0c15-46f1-4bc6-9732-87ff086d97dd/scratch/plan-a/so_dedup/clustering/refinement.py)、[`fusion.py`](file:///Users/julius/.gemini/antigravity/brain/0e1a0c15-46f1-4bc6-9732-87ff086d97dd/scratch/plan-a/so_dedup/similarity/fusion.py)）与方案 B（[`gpu_quota_candidates.py`](file:///Users/julius/.gemini/antigravity/brain/0e1a0c15-46f1-4bc6-9732-87ff086d97dd/scratch/plan-b/evaluation/experiments/gpu_quota_candidates.py)、[`representative_merge.py`](file:///Users/julius/.gemini/antigravity/brain/0e1a0c15-46f1-4bc6-9732-87ff086d97dd/scratch/plan-b/so_dedup/representative_merge.py)）源码及本次集群实验实测，对前期总结的四点结论进行独立校验：

1. **“候选召回不足是瓶颈”——完全合理，且已定位双层根因**
   - 方案 B 在 [`gpu_quota_candidates.py`](file:///Users/julius/.gemini/antigravity/brain/0e1a0c15-46f1-4bc6-9732-87ff086d97dd/scratch/plan-b/evaluation/experiments/gpu_quota_candidates.py#L65-L69) 中每题仅取 Top-5 配额（`B/E/E/E/B`）并叠加门控，最终无向候选仅 `1,542,494` 对（平均每题 2.47 条），即使加上 10% 两跳补召回，在 13,775 社区正例中的候选命中率也只有 **14.95%（2,060 对）**。
   - 本次 `lexical_near_miss` 抽检直接抓出了 `[36864206]` vs `[39675013]`（标题 Jaccard 高达 0.8889、精确匹配 `SQLSTATE[HY000] [1698]`）这类被完全漏掉的严格重复题。
2. **“大簇误合风险”——完全合理，且风险程度比原估计更严峻**
   - 方案 B 在 [`representative_merge.py`](file:///Users/julius/.gemini/antigravity/brain/0e1a0c15-46f1-4bc6-9732-87ff086d97dd/scratch/plan-b/so_dedup/representative_merge.py#L208-L213) 仅对 `size <= 3` 启用完全链接，一旦簇大于 3 题就退化为仅检查“中心题 + 中位题”最多 4 对。这在工程上虽然将打分量压到了线性，但当簇达到几十上百题时，仅靠两个点无法阻止“话题漂移（topic drift）”——如错误号 `1064`、`foreign key`、`PHP 登录` 各自滚雪球成数百题的巨簇。
   - **重要补充**：不能简单把大簇一刀切删除，因为 `size_100_plus` 也承载了 **30.25%（702/2,321）** 的全部社区召回。正确做法是**对大簇做结构约束与子簇劈分**，而不是直接放弃大簇。
3. **“评估可信度有限，需区分严格重复与相似解法”——完全合理，并被本次数据强力证实**
   - 即使在 SO 官方人工标注的 `test` 重复链接校准集中，DeepSeek 也判定仅 **35% 为严格同任务重复**、**50% 为共享核心解法（`shared_solution`）**，说明 SO 社区关链本身就是混合标准。
   - 方案 B 原 30 对抽样得到 80% 宽松精确率，而本次 200 对分层抽样表明，按题对加权真实宽松精确率为 **51.54%**、严格精确率为 **8.46%**；但按簇加权宽松精确率仍达 **76.87%**。把“簇级纯度”与“题对级纯度”、以及“严格判重”与“相似解法推荐”分开度量，才不会误判系统真实表现。
4. **“尚未对比方案 A 最强语义融合版，以及后续如何在课程集群部署”——需要修正对算力路径的预期**
   - 经代码核实，方案 A 最强的 `w=0.75` / 四特征融合 + 完全链接 + 局部重分组（[`refinement.py`](file:///Users/julius/.gemini/antigravity/brain/0e1a0c15-46f1-4bc6-9732-87ff086d97dd/scratch/plan-a/so_dedup/clustering/refinement.py)）是单机 NumPy/Numba 实现，仅在 50k 样本验证过，在 625k 上若不限制簇大小与补分预算，无法直接映射到 Spark 集群。
   - 同时本次实测确认课程 5 节点集群**无 GPU**且单机可用内存仅 3.9~6.6 GiB，而 `.214` 的 `joint_v4`（CPU `BGE-small-en-v1.5` + HNSW + 上限 50 完全链接）已经跑通 625k 全量并取得了 10.48% 社区召回、仅 136 万同簇题对。因此“以方案 B 为主线、融合方案 A 算法优势”的落地路线必须适配 **Spark 分布式 CPU 计算 + 轻量向量/API 或外部 GPU 异构推理**。

---

## 5. 下一阶段算法与分布式架构改进方案

结合 625k 全量与 50k 实测数据以及集群资源约束，下一阶段最值得投入的 4 项改进按优先级排序如下：

### 改进 1：扩大 Spark 分布式词法+错误码候选池（Top-5 → Top-30~50）并加轻量精筛层
- **针对问题**：解决当前 14.95% 的候选召回上限及 `near_miss_lexical_24` 类漏判。
- **具体做法**：在 Spark 集群上用“SQL 关键词/报错码签名（如 `1064`、`HY093`、`1698`、`errno 150`）+ 标题罕见词 BM25 倒排（跳过 DF > 200 高频桶）”替代 MinHash 单独召回（50k 实测 MinHash 社区召回仅 2.41%，BM25 明显更优）。每题生成 Top-30~50 候选后，用 Spark 分布式特征（标题/正文/去 `mysql` 标签/错误码精确匹配 + 轻量 CPU ONNX 句向量余弦，如 `bge-small-en-v1.5`）线性打分剪枝至每题 Top-12~15 进入最终判重，预计可将候选召回提升至 **30%+** 同时把重排成本控制在可承受范围内。

### 改进 2：针对 `size >= 21` 簇引入“多代表锚点 + 簇直径/最大规模约束 + 簇内社区拆分”
- **针对问题**：根治 `size_100_plus`（52.0% 误合率）与 `size_21_99`（44.0% 误合率）滚雪球误合。
- **具体做法**：
  1. **保留小簇优势**：沿用方案 B 的 `small_complete_link`（`size <= 3` 完全链接）与 `score_first` 边序；
  2. **升级中大簇核查**：当任意一侧簇规模 $\ge 4$ 时，不再只查 2 个代表题（中心+中位），而是抽取 **k = min(5, 簇内最远分位数样本)** 个代表题要求全部跨簇达标，或借鉴 `.214` `joint_v4` 设置硬上限 `max_cluster_size <= 40~50` 防止超级簇形成；
  3. **引入方案 A 局部重分组与大簇后处理拆分**：对现有的 205 个 $\ge 100$ 题大簇，直接基于边权图运行局部社区检测（如 Louvain/带阈值完全链接子图分裂或 [`refinement.py`](file:///Users/julius/.gemini/antigravity/brain/0e1a0c15-46f1-4bc6-9732-87ff086d97dd/scratch/plan-a/so_dedup/clustering/refinement.py) 的邻域最大团重划分），将“报错同号但根因不同”的巨簇拆分为高纯度子簇，从而在不丢掉那 702 对社区命中的前提下把大簇误合率从 52% 压至 20% 以内。

### 改进 3：双层输出口径（“严格去重簇”与“相似解法簇”）
- **针对问题**：严格重复仅占簇内正例的少部分（8.46% pair-weighted / 26.86% cluster-weighted），大量价值题对属于 `shared_solution`（核心解法通用）。
- **具体做法**：利用重排分数和判重特征分出两个阈值档位：高置信档（如融合严格判重分 + 高标题/报错一致约束）产出**严格重复合并簇**（控制最大簇 ≤ 25）；中置信档产出**相关问题/同解推荐边**用于检索展示与学习辅助，既满足课程系统高精度去重，又保留高召回检索价值。

### 改进 4：面向课程集群的异构流水线与自动化 LLM CI 闸门
- **集群架构落地**：
  - **Spark + HDFS（`.213/.214/.215`）**：承担 625k Parquet 清洗、SQL/报错码特征提取、分布式倒排候选生成、GraphFrames/连通子图切分，以及分层随机抽样（实测 190 秒即可跑完 625k 全量聚类的评估与抽样）。
  - **计算密集模型节点（`.214` 多核 CPU 或外部 GPU）**：通过 HDFS 中转候选 Parquet，离线批处理句向量（`bge-small-en-v1.5` / `Qwen3-Embedding`）与边界题对精排；对边界极不确定的 Top 临界提议可复用低成本 DeepSeek API 抽检/复核。
  - **标准化质量闸门**：将本次建立的 [`evaluation/llm_cluster_eval.py`](file:///Users/julius/julProg/data-analy-pj/evaluation/llm_cluster_eval.py)（13,775 社区召回 + 200 分层精确率 + 50 跨簇近邻漏判 + 20 社区校准 + 20 交换一致性）固化为后续每一轮算法改动的统一验收基线。
