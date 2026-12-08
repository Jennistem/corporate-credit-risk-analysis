# Corporate Credit Risk Analysis

**Machine Learning · Statistical Validation · Decision Optimization**

A Python-based quantitative research project investigating corporate bankruptcy risk through predictive modelling, statistical inference, and cost-sensitive decision optimization.

## Overview

Predictive accuracy alone does not necessarily translate into better financial decisions.

This project investigates how class imbalance, model reliability, asymmetric misclassification costs, and operational constraints influence corporate risk screening strategies.

The analysis integrates three complementary areas:

- **Predictive Modelling** — Imbalanced classification using corporate financial indicators.
- **Statistical Validation** — Repeated nested cross-validation, uncertainty estimation, and paired model comparisons.
- **Decision Optimization** — Cost-sensitive threshold selection, economic sensitivity analysis, and operational trade-offs.

## Key Findings

- Tuned Random Forest achieves the highest mean Average Precision (0.4458) and ROC AUC (0.9422) among the evaluated models.
- Random Forest hyperparameter tuning improves mean Average Precision by approximately 7.0%, with supporting evidence from approximate corrected confidence intervals.
- Tuned Random Forest achieves the lowest observed mean economic cost in five of six hypothetical cost scenarios.
- Under a false-negative to false-positive cost ratio of 50:1, Tuned Random Forest achieves approximately 80.2% hypothetical cost savings relative to no screening, while detecting 92.7% of bankrupt companies.
- Despite improved predictive performance, the incremental economic benefit of Random Forest hyperparameter tuning remains statistically uncertain.

**Central finding:** Improvements in predictive performance do not necessarily translate into statistically distinguishable economic benefits.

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

![Precision-Recall Curves](results/validation/precision_recall_curves.png)

## Economic Decision Analysis

Classification thresholds are optimized under asymmetric misclassification costs rather than relying exclusively on the conventional threshold of 0.5.

The economic objective is defined as:

$$
C_r=FP+rFN
$$

where $r$ represents the relative cost of a false negative compared with a false positive.

Six hypothetical cost ratios are evaluated: 1, 2, 5, 10, 20, and 50.

![Economic Cost Sensitivity](results/cost_analysis/economic_cost_sensitivity.png)

Higher false-negative costs favor more sensitive screening strategies, increasing bankruptcy detection while also increasing operational screening requirements.

### Statistical vs. Economic Value of Model Tuning

![Random Forest Economic Comparison](results/cost_analysis/random_forest_economic_comparison.png)

Although Random Forest tuning improves predictive performance, none of the six approximate corrected confidence intervals for its incremental economic benefit exclude zero.

This distinction highlights the importance of evaluating predictive performance, statistical uncertainty, and downstream decision outcomes jointly.

## Dataset

[Taiwanese Bankruptcy Prediction — UCI Machine Learning Repository](https://doi.org/10.24432/C5004D)

| Characteristic | Value |
|---|---:|
| Observations | 6,819 |
| Financial predictors | 95 |
| Bankrupt observations | 220 |
| Non-bankrupt observations | 6,599 |
| Bankruptcy proportion | 3.23% |
| Historical period | 1999–2009 |
| License | CC BY 4.0 |

The dataset exhibits severe class imbalance. A majority-class classifier achieves 96.77% accuracy while identifying no bankrupt companies.

See [Dataset Documentation](data/README.md) for attribution and limitations.

## Methodology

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

## Technical Stack

Python · Pandas · NumPy · Scikit-learn · SciPy · Matplotlib · Seaborn · Jupyter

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
- Independent external validation is required before practical deployment.

This project is intended as a reproducible analytical research study rather than a production-grade or regulatory credit risk model.

## License

The source code and original project documentation are licensed under the [MIT License](LICENSE).

The underlying dataset is separately licensed under Creative Commons Attribution 4.0 International (CC BY 4.0). See [Dataset Documentation](data/README.md) for attribution and licensing details.