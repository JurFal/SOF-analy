# 实验脚本

从项目根目录用 `python -m evaluation.experiments.<脚本名>` 运行。各脚本沿用实验时的输入和输出目录。

| 脚本 | 输入 | 产物 |
|---|---|---|
| `threshold_sweep` | 首轮 `outputs/local` 的构建结果 | `outputs/threshold-experiment/sweep.json` |
| `threshold_refine` | 首轮构建及阈值扫描结果 | 补充阈值区间后的 `sweep.json` |
| `sql_cleaning` | 首轮构建、阈值扫描和 `outputs/sql-cleaning/local` 的 SQL 清洗版构建 | `outputs/sql-cleaning/sweep.json` |
| `scoring_comparison` | `outputs/sql-cleaning/local` 的构建结果 | `outputs/scoring-experiment/comparison.json` |
| `cluster_comparison`、`cluster_report` | 固定样本的本地、集群和模型复核结果 | `outputs/cluster-migration/` 下的对照 JSON 和 Markdown 报告 |
| `fundamental_retrieval` | 固定样本和 MiniLM 权重 | BM25、向量、融合候选及召回对照 |
| `fundamental_dedup` | 固定候选和公开 PostLinks 样本 | 词法与监督判重、连通分量与正负证据聚类对照 |

早期阈值脚本的对照断言依赖当时的分词特征和构建产物。当前清洗器已经演进，新构建应按其候选分数重新评估。历史指标见 [阈值扫描](../../docs/experiments/threshold-experiment/findings.md) 和 [SQL 清洗复验](../../docs/experiments/sql-cleaning/findings.md)。集群复现实验见 [集群说明](../../cluster/README.md)。

BM25 两种样本规模的指标和复跑命令见 [5,000 与 50,000 题对照](../../docs/experiments/fundamental-50000/scale-comparison.md)。依赖和数据准备见 [50,000 题实验报告](../../docs/experiments/fundamental-50000/findings.md)。
