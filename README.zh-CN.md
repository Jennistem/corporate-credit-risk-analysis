<h1 align="center">企业信用风险分析</h1>

<p align="center">
  Corporate Credit Risk Analysis
</p>

<p align="center">
  机器学习 · 统计模型验证 · 成本敏感型决策分析
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white" alt="Scikit-learn">
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white" alt="Jupyter">
  <img src="https://img.shields.io/badge/License-MIT-2EA44F" alt="MIT License">
</p>

<p align="center">
  <a href="README.md">English</a> |
  <strong>简体中文</strong>
</p>

## 项目简介

本项目基于真实的企业历史财务数据，对企业破产风险进行预测，并通过统计方法验证和比较不同模型的预测效果。在此基础上，进一步研究如何根据误判和漏判的成本调整风险筛查策略，为相关从业人员提供一套完整、可复现的量化分析流程。

在实际风控业务中，较高的模型准确率并不一定意味着较强的风险识别能力。以本项目所采用的数据集为例，破产企业仅占全部样本的 3.23%。若将所有企业均判定为非破产企业，模型准确率仍可达到 96.77%，但无法识别任何破产样本，因而难以满足实际风险筛查的需求。

## 主要研究结论

- **模型表现：** 在参与比较的各类模型中，经过超参数调优的随机森林取得了最高的平均精确率（Average Precision，AP）和 ROC AUC，分别为 0.446 和 0.942。
- **筛查效率：** 在漏判一家破产企业的成本为误判一家非破产企业的 50 倍这一假设条件下，调优后的随机森林平均将 23.2% 的企业纳入风险筛查范围，并识别出 92.7% 的破产样本。
- **模型调优的经济价值：** 随机森林经过超参数调优后，AP 提升约 7.0%。然而，在本项目设定的六种成本情景下，尚无充分的统计证据表明模型预测表现的提升能够带来额外的成本节约。

## 实验复现

本项目采用 Python 3.11 作为开发环境，建议使用 Conda 创建独立的运行环境，并按照以下步骤安装相关依赖。

```bash
git clone https://github.com/Jennistem/corporate-credit-risk-analysis.git
cd corporate-credit-risk-analysis

conda create -n credit-risk python=3.11 -y
conda activate credit-risk
python -m pip install -r requirements.txt

python -m ipykernel install --user --name credit-risk --display-name "Python (credit-risk)"

cd notebooks
jupyter notebook
```

启动 Jupyter 后，选择 `Python (credit-risk)` 内核，并按照以下顺序运行各 Notebook：

| Notebook | 主要内容 |
|---|---|
| [01 — 探索性数据分析](notebooks/01_exploratory_analysis.ipynb) | 数据质量检查、财务指标分布及相关性分析 |
| [02 — 模型训练与验证](notebooks/02_model_validation.ipynb) | 模型训练、嵌套交叉验证及模型间的统计比较 |
| [03 — 成本敏感型决策分析](notebooks/03_cost_sensitive_analysis.ipynb) | 分类阈值优化、成本敏感性分析及风险筛查效果评估 |

第二个 Notebook 涉及多轮模型训练，所需运行时间相对较长，并受计算设备性能影响。若实验运行过程中发生中断，可将 `RESUME_FROM_CHECKPOINT` 设置为 `True`，保存文件后从头运行，程序将尝试读取与当前实验配置相匹配的检查点。为确保运行安全，请仅使用由本地实验生成且来源可信的检查点文件。

若仅需复现成本分析部分，可直接运行第三个 Notebook，读取 `results/validation/` 中已有的实验结果，无需重新训练模型。

已生成的实验结果及可视化图表均保存在 [results/](results/) 目录下。

## 数据来源

本项目采用 UCI 机器学习数据库收录的[台湾企业破产预测数据集](https://doi.org/10.24432/C5004D)（Taiwanese Bankruptcy Prediction）。

| 数据概况 | 详情 |
|---|---:|
| 样本总数 | 6,819 |
| 财务指标数量 | 95 |
| 破产样本数 | 220 (3.23%) |
| 数据覆盖年份 | 1999–2009 年 |
| 数据使用许可 | CC BY 4.0 |

该数据集包含反映企业盈利能力、流动性、财务杠杆及营运资本等方面的财务指标。

有关数据来源、引用方式及使用许可的详细信息，请参阅[数据集说明](data/README.md)。

## 分析方法

```mermaid
flowchart TD
    A["企业历史财务数据"] --> B["探索性数据分析"]
    B --> C["模型训练与验证"]
    C --> D["模型表现的统计比较"]
    D --> E["分类阈值优化"]
    E --> F["经济成本与筛查效果评估"]
```

本项目选取逻辑回归和随机森林两类模型，分别比较其超参数调优前后的预测表现，并采用多数类分类器作为基准模型。

| 分析环节 | 具体方法 |
|---|---|
| 预测建模 | 引入类别权重的逻辑回归与随机森林 |
| 超参数调优 | 以 AP 为评价指标进行网格搜索 |
| 模型验证 | 重复分层嵌套交叉验证，外层采用 5 折交叉验证并重复 3 次，内层采用 3 折交叉验证 |
| 统计推断 | 配对模型比较，并采用考虑交叉验证结果相关性的近似修正置信区间 |
| 阈值优化 | 根据内层交叉验证的折外预测结果，选取使误分类成本最低的分类阈值 |
| 成本分析 | 比较不同误判与漏判成本假设下各模型的筛查表现 |

为避免数据泄漏，各轮实验中的数据预处理、超参数调优及分类阈值选择均在相应的外层训练集内完成，外层测试集仅用于评估模型表现。

## 实验结果

### 模型预测表现

下表汇总了各模型在 15 个外层测试折上的平均评价指标。

| 模型 | AP | ROC AUC | 查准率 | 召回率 | F1 |
|---|---:|---:|---:|---:|---:|
| 多数类基准模型 | 0.0323 | 0.5000 | 0.0000 | 0.0000 | 0.0000 |
| 逻辑回归 | 0.3411 | 0.8843 | 0.1725 | 0.7864 | 0.2827 |
| 逻辑回归（调优后） | 0.3709 | 0.9167 | 0.1726 | 0.8242 | 0.2851 |
| 随机森林 | 0.4166 | 0.9350 | 0.4781 | 0.3712 | 0.4140 |
| 随机森林（调优后） | **0.4458** | **0.9422** | 0.4472 | 0.4652 | **0.4390** |

除多数类基准模型外，上表中的查准率、召回率及 F1 均基于 0.5 的分类阈值计算。

![PR曲线](results/validation/precision_recall_curves.png)

考虑到破产样本在数据集中的占比较低，本项目采用 AP 作为主要模型评价指标。随机森林调优前后的 AP 差值约为 0.0292，相应的近似修正置信区间不包含零，为调优后模型预测表现的提升提供了一定的统计依据。

![模型间AP差值的置信区间](results/validation/paired_ap_confidence_intervals.png)

### 风险筛查与成本分析

在实际风险筛查过程中，漏判一家破产企业与误判一家非破产企业所产生的成本往往存在差异。因此，本项目不局限于采用 0.5 作为固定分类阈值，而是根据不同的成本假设对分类阈值进行优化。

实验采用以下成本函数：

$$
C_r=FP+rFN
$$

其中，$FP$ 表示误判数量，即被错误纳入风险筛查范围的非破产企业数量；$FN$ 表示漏判数量，即未被识别的破产企业数量；$r$ 表示单次漏判成本与单次误判成本之比。

实验分别取 $r=1,2,5,10,20,50$，以评估各模型在不同成本情景下的筛查表现。

![不同成本假设下的模型表现](results/cost_analysis/economic_cost_sensitivity.png)

实验结果显示，在采用优化阈值的各模型中，调优后的随机森林在六种成本情景中的五种取得了最低的平均成本。

在漏判成本为误判成本 50 倍的假设条件下，该模型的筛查表现如下：

| 评价指标 | 实验结果 |
|---|---:|
| 相较于不进行风险筛查的成本降幅 | 80.2% |
| 破产样本识别率 | 92.7% |
| 纳入风险筛查范围的企业占比 | 23.2% |
| 筛查查准率 | 13.1% |

上述成本降幅均根据实验设定的假设成本计算，不代表实际业务中已实现的成本节约。

尽管超参数调优改善了随机森林的预测表现，但在六种成本情景下，调优前后经济成本差值的近似修正置信区间均包含零。因此，预测指标的提升尚不足以证明模型调优能够带来额外的经济效益。

![随机森林调优前后的成本差异](results/cost_analysis/random_forest_economic_comparison.png)

完整实验结果及相关经济分析详见[研究报告](docs/research-findings.md)。

## 技术栈

Python · Pandas · NumPy · Scikit-learn · SciPy · Matplotlib · Seaborn · Joblib · Threadpoolctl · Jupyter

项目早期实验在 Microsoft Azure Machine Learning 平台上完成，后续研究及完整实验流程均支持本地运行，不依赖付费云计算资源。

## 目录结构

```text
corporate-credit-risk-analysis/
├── data/               # 原始数据及数据说明
├── docs/               # 项目文档及研究报告
├── notebooks/          # 可执行的分析代码
├── results/
│   ├── eda/            # 探索性数据分析结果
│   ├── validation/     # 模型验证结果
│   └── cost_analysis/  # 成本分析结果
├── requirements.txt
├── LICENSE
├── README.md
└── README.zh-CN.md
```

## 相关文档

- [项目设计方案](docs/project-design.md)
- [实验设计与评价标准](docs/experimental-protocol.md)
- [完整研究报告](docs/research-findings.md)
- [数学原理与统计方法](docs/mathematical-methodology.md)
- [数据集说明](data/README.md)

## 适用范围与局限性

- 本项目所采用的数据来自 1999–2009 年的台湾企业，研究结论未必适用于当前市场环境或其他地区的信贷业务。
- 本项目以企业破产作为衡量严重财务困境的代理指标，未涵盖实际信贷业务中的全部违约情形。
- 实验中的误判及漏判成本均为假设值，模型输出的预测分数亦未经违约概率（PD）验证，不宜直接作为违约概率使用。
- 统计推断采用近似修正置信区间，未进行多重比较校正。
- 成本优化目标尚未纳入实际业务中的人力、预算及筛查能力等资源约束。

本项目主要用于量化研究及分析方法参考。若需将相关模型或筛查策略应用于实际风控业务，仍需基于独立的外部数据开展进一步验证。

## 开源许可

本项目的源代码及原创文档采用 [MIT License](LICENSE)。

数据集采用 CC BY 4.0 许可，具体引用方式及署名要求详见[数据集说明](data/README.md)。
