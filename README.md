# 大数据统计分析方法与实现 · 四道小实验

《大数据统计分析方法与实现》课程的 4 道小实验，由上一学年期末上机考题转化而来，数据为学习通提供的 `.sav` 文件。四道题均使用 **Python（Anaconda `statexp` 环境）** 完成，图表以 PNG 形式输出后再插入 Word 报告。

## 实验一览

| # | 实验 | 统计方法 | 数据 | 代码 |
|:--|:--|:--|:--|:--|
| 一 | 货运总量三元线性回归 | 多元线性回归（OLS）、F 检验、t 检验、拟合优度、点预测与区间预测 | `data/1.sav` | `exp1_reg.py` |
| 二 | 贝叶斯判别分析 | 线性判别函数、等/不等先验贝叶斯判别、回代法与交叉验证法估计误判概率 | `data/2-1.sav`（训练）、`data/2-2.sav`（待判） | `exp2_bayes.py`、`exp2_misdetail.py` |
| 三 | 系统聚类与 k 均值聚类 | 数据标准化、类平均法、离差平方和法（Ward）、k 均值聚类、聚合系数定类数 | `data/3.sav` | `exp3_cluster.py`、`exp3_kmeans.py` |
| 四 | 主成分分析 | 相关阵特征值分解、主成分个数与贡献率、载荷矩阵、主成分与原始变量相关性 | `data/4.sav` | `exp4_pca.py` |

各实验要点：

- **实验一**：研究货运总量 y（万吨）与工业生产总值 x₁、农业生产总值 x₂、居民非商品支出 x₃ 的关系，完成回归方程、方程显著性 F 检验、逐系数 t 检验、拟合优度检验四问；另对第 11 行缺少 y 的新样本作点预测与区间预测作为补充。
- **实验二**：用 `2-1.sav` 的 I 组/II 组样本建立线性判别函数，先按等先验（p₁=p₂）判别 `2-2.sav` 的待判样本；再用回代法与交叉验证法（刀切法）估计条件误判概率与平均误判率；最后改用 p₁=0.8、p₂=0.2 的不等先验，按最大后验概率原则重设阈值（由 0 变为 ln(0.2/0.8)=−1.3863）重新判别。
- **实验三**：55 个国家/地区、8 个男子径赛项目记录，各变量量纲不一致（秒/分）故先作标准化变换；分别用类平均法与离差平方和法作系统聚类并绘制聚类图，再用 k 均值法（K=5，50 组随机初始凝聚点取类内平方和最小解）聚类，并作两种方法的类别对照。
- **实验四**：美国 50 个州每 10 万人中七种犯罪率数据，基于相关系数阵求特征值，确定主成分个数、计算贡献率与累计贡献率，给出载荷矩阵（主成分方程系数）与主成分-原始变量相关系数。

## 目录结构

```
.
├── small_exp/
│   ├── exp1_reg.py              # 实验一 三元线性回归
│   ├── exp2_bayes.py            # 实验二 贝叶斯判别（第 1、3 问 + 误判概率）
│   ├── exp2_misdetail.py        # 实验二 误判概率明细表（第 2 问附图）
│   ├── exp3_cluster.py          # 实验三 系统聚类（类平均法 / Ward 法）
│   ├── exp3_kmeans.py           # 实验三 k 均值聚类
│   ├── exp4_pca.py              # 实验四 主成分分析
│   ├── data/                    # 原始数据（学习通 .sav 附件）
│   │   ├── 1.sav   2-1.sav   2-2.sav   3.sav   4.sav
│   ├── fig_q1/                  # 实验一输出图表（6 个 PNG）
│   ├── fig_q2/                  # 实验二输出图表（6 个 PNG）
│   ├── fig_q3/                  # 实验三输出图表（6 PNG + 1 CSV）
│   ├── fig_q4/                  # 实验四输出图表（4 PNG + 1 CSV）
│   └── 报告/
│       ├── 01_三元线性回归_修订版.docx
│       ├── 02_贝叶斯判别_修订版.docx
│       ├── 03_系统聚类与k均值_修订版.docx
│       ├── 04_主成分分析_修订版.docx
│       ├── 四道题合并版.docx
│       └── 四道题合并版.pdf
├── README.md
└── .gitignore
```

## 环境

- Python 3（Anaconda 环境 `statexp`）
- 依赖：`pyreadstat`（读取 SPSS `.sav`）、`numpy`、`pandas`、`scipy`、`matplotlib`

```powershell
conda activate statexp
pip install pyreadstat numpy pandas scipy matplotlib
```

> 说明：四个实验均只用到上述基础库，未使用 sklearn；聚类用 `scipy.cluster.hierarchy`，判别与回归为按公式手写实现，便于与教材公式逐项对照。

## 脚本与报告 / 图表的对应关系

| 脚本 | 输入数据 | 输出文件 | 对应报告章节 |
|:--|:--|:--|:--|
| `exp1_reg.py` | `data/1.sav` | `fig_q1/q1_1_coef.png`（回归系数表）、`q1_2_anova.png`（方差分析表）、`q1_3_summary.png`（汇总）、`q1_4_corr.png`（相关矩阵）、`q1_5_predict.png`（新样本预测）、`q1_residual.png`（残差图） | 报告 01 |
| `exp2_bayes.py` | `data/2-1.sav`、`data/2-2.sav` | `fig_q2/q2_1_coef.png`（组均值与判别系数）、`q2_1_pred.png`（等先验判别结果）、`q2_2_error.png`（回代法/交叉验证法误判概率）、`q2_3_pred_p08.png`（p₁=0.8 判别结果）、`q2_3_compare.png`（两种先验对照） | 报告 02 |
| `exp2_misdetail.py` | `data/2-1.sav`、`data/2-2.sav` | `fig_q2/q2_2_misdetail.png`（逐个样本误判明细，结果须与 `q2_2_error.png` 一致） | 报告 02 |
| `exp3_cluster.py` | `data/3.sav` | `fig_q3/q3_1_dendro_average.png`（类平均法聚类图）、`q3_1_dendro_ward.png`（Ward 法聚类图）、`q3_2_agglom.png`（聚合系数随分类数变化） | 报告 03 |
| `exp3_kmeans.py` | `data/3.sav` | `fig_q3/q3_3_result.csv`（K=5 分类结果，UTF-8-SIG）、`q3_3_members.png`（各类成员）、`q3_4_profile.png`（类重心剖面）、`q3_5_compare.png`（与系统聚类结果对照） | 报告 03 |
| `exp4_pca.py` | `data/4.sav` | `fig_q4/q4_1_loadings.csv`（载荷矩阵）、`q4_1_scree.png`（碎石图）、`q4_2_eigen.png`（特征值/贡献率表）、`q4_3_loadings.png`（载荷矩阵表）、`q4_4_corr_pc.png`（主成分与原始变量相关系数） | 报告 04 |

报告说明：

- `报告/01~04_*_修订版.docx` 为四个实验各自独立成册的课程提交版（含课程封面、评分表体例）。
- `报告/四道题合并版.docx` / `四道题合并版.pdf` 为四题合订版（统一封面、自动目录、跨实验综合结论），四章正文与四份单册同源、内容重复，仅编排方式不同。

## 运行方式

```powershell
conda activate statexp
cd small_exp

python exp1_reg.py        # 实验一 → fig_q1/
python exp2_bayes.py      # 实验二 → fig_q2/（先跑）
python exp2_misdetail.py  # 实验二误判明细 → fig_q2/q2_2_misdetail.png（后跑）
python exp3_cluster.py    # 实验三系统聚类 → fig_q3/
python exp3_kmeans.py     # 实验三 k 均值 → fig_q3/
python exp4_pca.py        # 实验四 → fig_q4/
```

各脚本相互独立，无先后依赖（`exp2_misdetail.py` 只读取原始数据独立重算，不依赖 `exp2_bayes.py` 的输出文件）；除 `fig_q3/` 由 `exp3_cluster.py` 与 `exp3_kmeans.py` 共同写入外，其余脚本各自独占一个图表目录。

> **注意（路径）**：脚本内的 `DATA` / `OUT` 常量是作者本机绝对路径
> `D:\bigdata_experiment_tangjinping\small_exp\data` 与 `D:\bigdata_experiment_tangjinping\small_exp\fig_q1~fig_q4`。
> **换机器运行前，需先把这些常量改为本地实际路径**（例如改为相对脚本所在目录的路径），否则会因找不到数据文件而报错。

## 数据来源

`data/` 下 5 个 `.sav` 文件为课程学习通资料中的原始附件，分别对应四道实验题；其中实验二拆分为训练集 `2-1.sav` 与待判样本 `2-2.sav`。
