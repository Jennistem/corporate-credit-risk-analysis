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



## Overview

A reproducible quantitative study of corporate bankruptcy prediction, statistical model validation, and cost-sensitive risk screening.

Identifying financially distressed companies involves two competing risks: overlooking potential bankruptcies and unnecessarily investigating non-bankrupt companies. With only 3.23% bankrupt observations in the dataset, a naive classifier achieves 96.77% accuracy without detecting a single bankruptcy.


## Key Findings

- **Predictive performance:** Tuned Random Forest achieves the highest Average Precision (0.446) and ROC AUC (0.942) among the evaluated models.
- **Screening efficiency:** At a hypothetical 50:1 false-negative to false-positive cost ratio, Tuned Random Forest detects 92.7% of bankruptcies while flagging 23.2% of companies for screening, on average.
- **Economic value:** Random Forest tuning improves Average Precision by 7.0%, but its incremental economic benefit is not statistically distinguishable from zero across the six evaluated cost scenarios.

## Quick Start

Requires Python 3.11 and Conda.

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

Select the `Python (credit-risk)` kernel and run the notebooks in sequence:

| Notebook | Description |
|---|---|
| [01 — Exploratory Analysis](notebooks/01_exploratory_analysis.ipynb) | Financial indicators, class imbalance, and correlation analysis |
| [02 — Model Validation](notebooks/02_model_validation.ipynb) | Nested cross-validation, model comparison, and statistical inference |
| [03 — Cost-Sensitive Analysis](notebooks/03_cost_sensitive_analysis.ipynb) | Threshold optimization, economic sensitivity, and screening outcomes |

Notebook 02 is computationally intensive and supports checkpoint-based recovery. To resume an interrupted experiment, set `RESUME_FROM_CHECKPOINT = True`, save the notebook, and rerun it from the beginning. Use only trusted, locally generated checkpoints.

Notebook 03 can also be executed directly using the existing experimental records in `results/validation/`, without retraining the models.

Precomputed results are available in [results/](results/).

## Dataset

[Taiwanese Bankruptcy Prediction — UCI Machine Learning Repository](https://doi.org/10.24432/C5004D)

| Characteristic | Value |
|---|---:|
| Observations | 6,819 |
| Financial predictors | 95 |
| Bankrupt observations | 220 (3.23%) |
| Historical period | 1999–2009 |
| License | CC BY 4.0 |

Financial indicators cover profitability, liquidity, leverage, and working capital.

See [Dataset Documentation](data/README.md) for attribution and limitations.

## Methodology

```mermaid
flowchart TD
    A["Corporate Financial Data"] --> B["Exploratory Data Analysis"]
    B --> C["Predictive Modelling & Validation"]
    C --> D["Statistical Model Comparison"]
    D --> E["Cost-Sensitive Threshold Optimization"]
    E --> F["Economic & Operational Evaluation"]
```

| Component | Method |
|---|---|
| Predictive modelling | Class-weighted Logistic Regression and Random Forest |
| Hyperparameter optimization | Grid search using Average Precision |
| Validation | Repeated nested stratified cross-validation (5 outer folds × 3 repetitions, 3 inner folds) |
| Statistical inference | Paired comparisons with approximate corrected confidence intervals |
| Decision optimization | Empirical cost minimization using inner out-of-fold predictions |
| Economic evaluation | Asymmetric misclassification costs and sensitivity analysis |

Preprocessing, hyperparameter selection, and threshold optimization are restricted to the outer training partitions.

## Results

### Predictive Performance

Mean performance across 15 outer cross-validation partitions:

| Model | AP | ROC AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Majority Baseline | 0.0323 | 0.5000 | 0.0000 | 0.0000 | 0.0000 |
| Logistic Regression | 0.3411 | 0.8843 | 0.1725 | 0.7864 | 0.2827 |
| Tuned Logistic Regression | 0.3709 | 0.9167 | 0.1726 | 0.8242 | 0.2851 |
| Random Forest | 0.4166 | 0.9350 | 0.4781 | 0.3712 | 0.4140 |
| Tuned Random Forest | **0.4458** | **0.9422** | 0.4472 | 0.4652 | **0.4390** |

Threshold-dependent metrics for predictive models are evaluated at 0.5.

![Precision-Recall Curves](results/validation/precision_recall_curves.png)

Random Forest hyperparameter tuning improves mean Average Precision by approximately 7.0%. The corresponding approximate corrected confidence interval for the AP difference excludes zero.

![Paired AP Confidence Intervals](results/validation/paired_ap_confidence_intervals.png)

### Economic Decision Analysis

Screening thresholds are optimized under the following cost function:

$$
C_r=FP+rFN
$$

Here, $r$ represents the relative cost of missing a bankrupt company compared with incorrectly flagging a non-bankrupt company.

Six hypothetical cost ratios are evaluated: 1, 2, 5, 10, 20, and 50.

![Economic Cost Sensitivity](results/cost_analysis/economic_cost_sensitivity.png)

Tuned Random Forest achieves the lowest mean cost among the optimized models in five of six scenarios. At a cost ratio of 50:

| Outcome | Result |
|---|---:|
| Hypothetical cost savings vs. no screening | 80.2% |
| Bankruptcy detection rate | 92.7% |
| Companies flagged for screening | 23.2% |
| Screening precision | 13.1% |

Despite its predictive improvement, none of the six corrected confidence intervals for the incremental economic benefit of Random Forest tuning exclude zero.

![Random Forest Economic Comparison](results/cost_analysis/random_forest_economic_comparison.png)


See [Research Findings](docs/research-findings.md) for the complete analysis.

## Tech Stack

Python · Pandas · NumPy · Scikit-learn · SciPy · Matplotlib · Seaborn · Joblib · Threadpoolctl · Jupyter

Preliminary experiments were conducted using Microsoft Azure Machine Learning. The complete extended workflow runs locally without paid cloud infrastructure.

## Repository Structure

```text
corporate-credit-risk-analysis/
├── data/               # Dataset and attribution
├── docs/               # Research and methodology documentation
├── notebooks/          # Executable analytical workflow
├── results/
│   ├── eda/
│   ├── validation/
│   └── cost_analysis/
├── requirements.txt
├── LICENSE
├── README.md
└── README.zh-CN.md
```

## Documentation

- [Project Design](docs/project-design.md)
- [Experimental Protocol](docs/experimental-protocol.md)
- [Research Findings](docs/research-findings.md)
- [Mathematical Methodology](docs/mathematical-methodology.md)
- [Dataset Documentation](data/README.md)

## Limitations

- Historical corporate data may not generalize to contemporary lending portfolios.
- Bankruptcy is a proxy for severe financial distress, not a comprehensive definition of credit default.
- Economic costs are hypothetical; model scores are not validated probabilities of default.
- Corrected confidence intervals are approximate and unadjusted for multiple comparisons.
- Operational capacity constraints are not explicitly incorporated into the optimization objective.

Independent external validation is required before practical deployment.

## License

Source code and original documentation: [MIT License](LICENSE).

Dataset: CC BY 4.0. See [Dataset Documentation](data/README.md) for attribution.
