 <h1 align="center">Corporate Credit Risk Analysis</h1>

<p align="center">
  Machine Learning · Statistical Validation · Cost-Sensitive Decision Making
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white" alt="Scikit-learn">
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white" alt="Jupyter">
  <img src="https://img.shields.io/badge/License-MIT-2EA44F" alt="MIT License">
</p>

<p align="center">
  <strong>English</strong> |
  <a href="README.zh-CN.md">简体中文</a>
</p>

---

A quantitative research project exploring how corporate financial data can support bankruptcy risk prediction and cost-effective screening decisions.

## Table of Contents

- [Project Overview](#project-overview)
- [Business Problem](#business-problem)
- [Analytical Framework](#analytical-framework)
- [Dataset](#dataset)
- [Key Findings and Business Implications](#key-findings-and-business-implications)
- [Methodology](#methodology)
- [Predictive Performance](#predictive-performance)
- [Economic Decision Analysis](#economic-decision-analysis)
- [Technical Stack](#technical-stack)
- [Repository Structure](#repository-structure)
- [Reproducibility](#reproducibility)
- [Documentation](#documentation)
- [Limitations](#limitations)
- [License](#license)


## Project Overview

Financial institutions need to assess the financial health of corporate borrowers before making lending and risk management decisions. However, identifying potentially distressed companies is challenging, particularly when bankruptcy is a relatively rare event.

This project develops a reproducible analytical framework that goes beyond conventional predictive modelling by investigating three fundamental questions:

- **Prediction:** Can financial indicators help identify companies at risk of bankruptcy?
- **Reliability:** How confident can we be that one predictive model performs better than another?
- **Decision-making:** How should financial institutions adjust their risk screening strategies when different types of prediction errors have different economic consequences?

Rather than simply identifying the model with the highest predictive accuracy, the project investigates how statistical evidence can be translated into economically meaningful decisions.

## Business Problem

### The Cost of Incorrect Risk Assessment

When assessing corporate financial risk, financial institutions face two competing risks:

| Type of Error | Business Scenario | Potential Consequence |
|---|---|---|
| False Negative (FN) | A financially distressed company is not identified as high-risk. | Missed warning signals and potential credit losses. |
| False Positive (FP) | A financially healthy company is incorrectly flagged as high-risk. | Unnecessary investigations, additional screening costs, and potentially missed lending opportunities. |

These errors do not necessarily have equal economic consequences. Missing a financially distressed borrower may be considerably more costly than conducting an unnecessary investigation.

For example, if missing a high-risk company is assumed to be ten times more costly than incorrectly flagging a healthy company, a financial institution may prefer a screening strategy that identifies more potential bankruptcies, even at the expense of additional investigations.

### Why Accuracy Alone Is Misleading

The dataset used in this project contains 6,819 corporate observations, of which only 220 represent bankrupt companies.

![Class Distribution](results/eda/class_distribution.png)

A model that classifies every company as non-bankrupt would achieve **96.77% accuracy while identifying none of the bankrupt companies**.

This illustrates why conventional accuracy is insufficient for evaluating financial risk models when the event of interest is rare.

The central challenge is therefore to balance predictive performance, statistical reliability, and the economic consequences of incorrect decisions.

## Analytical Framework

The project transforms historical corporate financial data into predictive assessments, statistically evaluated model comparisons, and cost-sensitive screening recommendations.

```mermaid
flowchart TD
    A["Historical Corporate Financial Data"]
    B["Exploratory Data Analysis"]
    C["Predictive Modelling"]
    D["Statistical Model Validation"]
    E["Cost-Sensitive Decision Optimization"]
    F["Economic and Operational Analysis"]
    G["Risk Screening Recommendations"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
```

The analytical workflow consists of three main stages:

| Stage | Analytical Tasks | Business Value |
|---|---|---|
| Exploratory Data Analysis | Examine financial indicators, class imbalance, distributions, and correlations. | Understand the characteristics of financially distressed companies and potential data quality issues. |
| Predictive Model Validation | Train and compare machine learning models, evaluate predictive performance, and quantify statistical uncertainty. | Identify promising risk assessment models and assess the reliability of their performance. |
| Cost-Sensitive Decision Analysis | Optimize classification thresholds under different economic assumptions and evaluate screening outcomes. | Support decisions about which screening strategy to adopt under different risk priorities. |

The final outputs include comparative model evaluations, statistical confidence intervals, economic sensitivity analyses, and business-oriented risk screening recommendations.

## Dataset

[Taiwanese Bankruptcy Prediction — UCI Machine Learning Repository](https://doi.org/10.24432/C5004D)

The dataset contains historical corporate financial indicators, including measures related to profitability, liquidity, leverage, and working capital.

| Characteristic | Value |
|---|---:|
| Observations | 6,819 |
| Financial predictors | 95 |
| Bankrupt observations | 220 |
| Non-bankrupt observations | 6,599 |
| Bankruptcy proportion | 3.23% |
| Historical period | 1999–2009 |
| License | CC BY 4.0 |

Corporate bankruptcy is used as an observable proxy for severe financial distress.

See [Dataset Documentation](data/README.md) for data provenance, attribution, and limitations.

## Key Findings and Business Implications

### High Accuracy Does Not Guarantee Effective Risk Detection

The majority-class baseline achieves 96.77% accuracy but fails to identify any bankrupt companies.

Models should therefore be evaluated using metrics that account for rare-event detection rather than relying on overall accuracy alone.

### More Advanced Models Can Improve Risk Identification

Tuned Random Forest achieves the strongest overall predictive performance among the evaluated models, with a mean Average Precision of 0.4458 and ROC AUC of 0.9422.

Hyperparameter tuning improves Random Forest's mean Average Precision by approximately 7.0%, with supporting evidence from approximate corrected confidence intervals.

This suggests that model selection and optimization can improve the ability to distinguish financially distressed companies from non-bankrupt companies.

### Screening Strategies Should Reflect Economic Priorities

Tuned Random Forest achieves the lowest observed mean economic cost in five of six hypothetical cost scenarios.

When missing a bankrupt company is assumed to be 50 times more costly than incorrectly flagging a non-bankrupt company, the optimized Tuned Random Forest strategy achieves:

| Outcome | Result |
|---|---:|
| Hypothetical cost savings relative to no screening | 80.2% |
| Bankruptcy detection rate | 92.7% |
| Screening workload | 23.2% of companies |
| Screening precision | 13.1% |

These results illustrate the trade-off between identifying more financially distressed companies and increasing the number of companies requiring investigation.

The reported savings are based on hypothetical misclassification costs, not realized financial savings.

### Better Predictions Do Not Necessarily Produce Better Financial Decisions

Although Random Forest hyperparameter tuning improves predictive performance, its incremental economic benefit remains statistically uncertain across the evaluated cost scenarios.

**Central finding:** Improvements in predictive performance do not necessarily translate into statistically distinguishable economic benefits.

Financial risk models should therefore be evaluated not only by their predictive capabilities but also by the reliability and economic consequences of the decisions they support.

## Methodology

### Model Selection

Five model configurations are evaluated to investigate the effects of model complexity and hyperparameter optimization.

| Model | Purpose |
|---|---|
| Majority Baseline | Establish a minimum performance benchmark. |
| Logistic Regression | Evaluate a conventional statistical classification approach. |
| Tuned Logistic Regression | Investigate the impact of regularization optimization. |
| Random Forest | Evaluate nonlinear relationships and interactions between financial indicators. |
| Tuned Random Forest | Investigate the impact of hyperparameter optimization on ensemble models. |

Class weighting is applied to predictive models to address the severe imbalance between bankrupt and non-bankrupt observations.

### Statistical and Computational Methods

| Component | Methods |
|---|---|
| Exploratory Analysis | Descriptive statistics, distribution analysis, Pearson and Spearman correlation |
| Predictive Modelling | Class-weighted Logistic Regression, Random Forest, hyperparameter optimization |
| Model Validation | Repeated nested stratified cross-validation (5 outer folds × 3 repetitions, 3 inner folds) |
| Performance Evaluation | Average Precision, ROC AUC, precision-recall analysis, confusion matrices |
| Statistical Inference | Paired model comparisons, approximate corrected cross-validation confidence intervals |
| Decision Optimization | Empirical cost minimization using inner out-of-fold predictions |
| Economic Analysis | Asymmetric loss functions, normalized costs, sensitivity analysis, model preference transitions |
| Operational Analysis | Bankruptcy detection rates, screening precision, screening workload |

Preprocessing, hyperparameter selection, and threshold optimization are conducted within the outer training partitions to prevent leakage into the corresponding outer test evaluations.

Repeated cross-validation and paired statistical comparisons are used to assess whether observed performance differences are consistent across different data partitions.

See the [Experimental Protocol](docs/experimental-protocol.md) and [Mathematical Methodology](docs/mathematical-methodology.md) for detailed methodological specifications.

## Predictive Performance

Mean performance across 15 outer cross-validation partitions:

| Model | Average Precision | ROC AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Majority Baseline | 0.0323 | 0.5000 | 0.0000 | 0.0000 | 0.0000 |
| Logistic Regression | 0.3411 | 0.8843 | 0.1725 | 0.7864 | 0.2827 |
| Tuned Logistic Regression | 0.3709 | 0.9167 | 0.1726 | 0.8242 | 0.2851 |
| Random Forest | 0.4166 | 0.9350 | 0.4781 | 0.3712 | 0.4140 |
| Tuned Random Forest | **0.4458** | **0.9422** | 0.4472 | 0.4652 | **0.4390** |

Threshold-dependent metrics use the conventional classification threshold of 0.5 for predictive models.

Average Precision is the primary evaluation metric because it emphasizes performance on the minority class. ROC AUC provides a complementary measure of the model's ability to distinguish bankrupt from non-bankrupt companies.

### Precision-Recall Analysis

![Precision-Recall Curves](results/validation/precision_recall_curves.png)

Precision-recall curves illustrate the trade-off between identifying more bankrupt companies and maintaining the accuracy of positive risk alerts.

### Statistical Reliability

![Paired Average Precision Confidence Intervals](results/validation/paired_ap_confidence_intervals.png)

Approximate corrected confidence intervals are used to evaluate paired differences in model performance while accounting for dependence between repeated cross-validation partitions.

These comparisons distinguish observed improvements from improvements supported by statistical evidence.

## Economic Decision Analysis

### From Predictions to Screening Decisions

A predictive model assigns a risk score to each company. A classification threshold determines whether that company is flagged for further investigation.

Lowering the threshold generally identifies more potentially distressed companies but also increases the number of false alarms. Raising the threshold reduces screening workload but may cause financially distressed companies to be overlooked.

Instead of relying exclusively on the conventional threshold of 0.5, this project investigates how thresholds can be optimized according to different economic priorities.

### Cost-Sensitive Optimization

The economic objective is defined as:

$$
C_r=FP+rFN
$$

where:

- $FP$ represents the number of false-positive classifications.
- $FN$ represents the number of false-negative classifications.
- $r$ represents the relative cost of a false negative compared with a false positive.

Six hypothetical cost ratios are evaluated: 1, 2, 5, 10, 20, and 50.

Classification thresholds are selected using inner out-of-fold predictions and evaluated on the corresponding outer test partitions.

### Economic Sensitivity Analysis

![Economic Cost Sensitivity](results/cost_analysis/economic_cost_sensitivity.png)

The analysis compares optimized screening strategies against conventional classification thresholds, no screening, and universal screening.

The preferred model depends on the assumed economic consequences of incorrect classifications.

### Operational Trade-offs

![Operational Sensitivity](results/cost_analysis/operational_sensitivity.png)

Higher false-negative costs generally favor more sensitive screening strategies.

However, identifying more financially distressed companies also increases operational screening requirements. The appropriate strategy therefore depends on both economic priorities and the practical implications of additional investigations.

### Statistical vs. Economic Value of Model Tuning

![Random Forest Economic Comparison](results/cost_analysis/random_forest_economic_comparison.png)

Although Random Forest tuning improves predictive performance, none of the six approximate corrected confidence intervals for its incremental economic benefit exclude zero.

This distinction highlights the importance of evaluating predictive performance, statistical uncertainty, and downstream decision outcomes jointly.

See [Research Findings](docs/research-findings.md) for detailed results, economic interpretations, and recommendations.

## Technical Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Statistical Computing | SciPy |
| Data Visualization | Matplotlib, Seaborn |
| Parallel Computing | Joblib, Threadpoolctl |
| Analytical Environment | Jupyter Notebook |
| Cloud Computing | Microsoft Azure Machine Learning (preliminary experiments) |
| Version Control | Git, GitHub |

Preliminary experiments were conducted using Microsoft Azure Machine Learning. The extended analytical workflow is local-first and does not require paid cloud infrastructure.

## Repository Structure

```text
corporate-credit-risk-analysis/
├── data/
│   ├── data.csv
│   └── README.md
├── docs/
│   ├── project-design.md
│   ├── experimental-protocol.md
│   ├── research-findings.md
│   └── mathematical-methodology.md
├── notebooks/
│   ├── 01_exploratory_analysis.ipynb
│   ├── 02_model_validation.ipynb
│   └── 03_cost_sensitive_analysis.ipynb
├── results/
│   ├── eda/
│   ├── validation/
│   └── cost_analysis/
├── .gitignore
├── LICENSE
├── requirements.txt
└── README.md
```

## Reproducibility

Python 3.11 is recommended.

Clone the repository and create an isolated computational environment:

```bash
git clone https://github.com/Jennistem/corporate-credit-risk-analysis.git
cd corporate-credit-risk-analysis

conda create -n credit-risk python=3.11 -y
conda activate credit-risk

python -m pip install -r requirements.txt

python -m ipykernel install --user --name credit-risk --display-name "Python (credit-risk)"
```

Launch Jupyter from the notebooks directory:

```bash
cd notebooks
jupyter notebook
```

Select the `Python (credit-risk)` kernel and execute the notebooks in sequence.

| Notebook | Purpose |
|---|---|
| [01 — Exploratory Data Analysis](notebooks/01_exploratory_analysis.ipynb) | Dataset characteristics and financial indicator analysis |
| [02 — Predictive Model Validation](notebooks/02_model_validation.ipynb) | Model training, nested cross-validation, and statistical inference |
| [03 — Cost-Sensitive Decision Analysis](notebooks/03_cost_sensitive_analysis.ipynb) | Economic optimization, sensitivity analysis, and operational implications |

Notebook 02 performs computationally intensive nested cross-validation. Execution time depends on available hardware.

### Checkpoint Management

By default, Notebook 02 runs the complete experiment from scratch.

Local checkpoints are saved after each completed outer partition to support recovery from interrupted experiments. Checkpoint filenames incorporate a SHA-256 fingerprint derived from the dataset, notebook code, and selected software versions.

To resume an interrupted experiment:

1. Set `RESUME_FROM_CHECKPOINT = True` in Notebook 02.
2. Save the notebook before execution.
3. Run the notebook from the beginning.

Only checkpoints generated under the matching experiment fingerprint are eligible for reuse. Resume only from trusted, locally generated checkpoints.

Checkpoint files are excluded from version control. Published CSV records and visualizations remain available in the results directory.

Notebook 03 uses the experimental outputs generated by Notebook 02.

Generated tables and visualizations are available in the [results directory](results/).

## Documentation

| Document | Description |
|---|---|
| [Project Design](docs/project-design.md) | Research objectives, scope, and analytical framework |
| [Experimental Protocol](docs/experimental-protocol.md) | Validation design, evaluation criteria, and experimental assumptions |
| [Research Findings](docs/research-findings.md) | Detailed empirical results, economic implications, and recommendations |
| [Mathematical Methodology](docs/mathematical-methodology.md) | Mathematical formulations and statistical foundations |
| [Dataset Documentation](data/README.md) | Data provenance, attribution, and limitations |

## Limitations

- The dataset represents historical Taiwanese companies and may not generalize to contemporary lending portfolios.
- Corporate bankruptcy is used as a proxy for severe financial distress rather than a comprehensive definition of credit default.
- Economic costs are hypothetical and do not represent realized financial losses or savings.
- Classification scores are not validated estimates of Probability of Default (PD).
- Corrected confidence intervals are approximate and unadjusted for multiple comparisons.
- Operational screening workload is evaluated, but explicit resource capacity constraints are not incorporated into the optimization objective.
- Independent external validation is required before practical deployment.

This project is intended as a reproducible analytical research study rather than a production-grade or regulatory credit risk model.

## License

The source code and original project documentation are licensed under the [MIT License](LICENSE).

The underlying dataset is separately licensed under Creative Commons Attribution 4.0 International (CC BY 4.0). See [Dataset Documentation](data/README.md) for attribution and licensing details.
