# Research Findings

## 1. Executive Summary

This study investigates corporate bankruptcy screening through predictive modelling, statistical validation, and cost-sensitive decision optimization.

Using a historical dataset of 6,819 companies with a bankruptcy proportion of 3.23%, the study compares Logistic Regression and Random Forest configurations under repeated nested cross-validation and six hypothetical economic cost scenarios.

The principal findings are:

- Random Forest configurations demonstrate stronger observed predictive performance than Logistic Regression configurations.
- Hyperparameter tuning improves the Average Precision of Random Forest, with supporting evidence from approximate corrected confidence intervals.
- Cost-sensitive classification thresholds can substantially reduce hypothetical misclassification costs compared with conventional classification strategies.
- Tuned Random Forest achieves the lowest observed mean economic cost in five of the six evaluated scenarios.
- Improvements in predictive performance do not necessarily translate into statistically distinguishable economic benefits.
- Higher bankruptcy detection rates require greater operational screening capacity.

The findings emphasize the importance of evaluating financial risk models beyond conventional predictive performance metrics.

## 2. Dataset Characteristics

### 2.1 Dataset Overview

The analysis uses the Taiwanese Bankruptcy Prediction dataset from the UCI Machine Learning Repository, containing historical corporate financial information from Taiwan between 1999 and 2009.

| Characteristic | Value |
|---|---:|
| Total observations | 6,819 |
| Original financial predictors | 95 |
| Non-bankrupt companies | 6,599 |
| Bankrupt companies | 220 |
| Bankruptcy proportion | 3.23% |
| Majority-to-minority ratio | Approximately 30:1 |
| Missing values | 0 |
| Duplicate observations | 0 |
| Constant predictors | 1 |

The severe class imbalance makes classification accuracy an insufficient standalone measure of predictive effectiveness. A classifier that predicts every company as non-bankrupt achieves approximately 96.77% accuracy while detecting no bankrupt companies.

### 2.2 Financial Indicator Analysis

Selected financial indicators exhibit meaningful descriptive differences between bankrupt and non-bankrupt companies.

| Financial Indicator | Bankrupt Median | Non-Bankrupt Median |
|---|---:|---:|
| Return on Assets | 0.4902 | 0.5612 |
| Debt Ratio | 0.1874 | 0.1094 |
| Working Capital / Assets | 0.7529 | 0.8118 |
| Current Ratio | 0.0060 | 0.0108 |

Bankrupt companies generally exhibit lower profitability, higher leverage, and weaker liquidity indicators within the historical sample.

The exploratory analysis also identifies substantial skewness, extreme observations, and correlations among financial predictors. These characteristics motivate careful preprocessing and model validation.

The observed associations are descriptive and should not be interpreted as causal relationships.

## 3. Predictive Performance

### 3.1 Model Comparison

Five model configurations are evaluated using repeated nested stratified cross-validation:

- Majority Baseline
- Logistic Regression
- Tuned Logistic Regression
- Random Forest
- Tuned Random Forest

The evaluation consists of five outer folds repeated three times, with three-fold inner cross-validation for hyperparameter tuning and threshold selection.

Average Precision (AP) is the primary predictive performance metric because of the severe class imbalance.

### 3.2 Mean Outer-Fold Performance

| Model | AP | ROC AUC | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Majority Baseline | 0.0323 | 0.5000 | 0.9677 | 0.0000 | 0.0000 | 0.0000 |
| Logistic Regression | 0.3411 | 0.8843 | 0.8710 | 0.1725 | 0.7864 | 0.2827 |
| Tuned Logistic Regression | 0.3709 | 0.9167 | 0.8664 | 0.1726 | 0.8242 | 0.2851 |
| Random Forest | 0.4166 | 0.9350 | 0.9660 | 0.4781 | 0.3712 | 0.4140 |
| Tuned Random Forest | **0.4458** | **0.9422** | 0.9618 | 0.4472 | 0.4652 | **0.4390** |

Threshold-dependent metrics are evaluated using the conventional classification threshold of 0.5 for the predictive models.

Tuned Random Forest achieves the highest mean AP, ROC AUC, and F1 score among the evaluated configurations.

Logistic Regression configurations achieve higher recall at the conventional threshold but generate substantially more false positives, as reflected in their lower precision.

The results demonstrate that model ranking depends on the evaluation metric and that threshold-dependent metrics alone do not fully characterize predictive performance.

![Precision-Recall Curves](../results/validation/precision_recall_curves.png)

### 3.3 Hyperparameter Tuning

Hyperparameter tuning produces the following observed improvements in mean AP:

| Model Family | Untuned AP | Tuned AP | Absolute Improvement |
|---|---:|---:|---:|
| Logistic Regression | 0.3411 | 0.3709 | 0.0298 |
| Random Forest | 0.4166 | 0.4458 | 0.0292 |

Although both model families demonstrate improved mean predictive performance after tuning, statistical uncertainty must be considered before interpreting these improvements as reliable advantages.

## 4. Statistical Reliability

### 4.1 Paired Predictive Performance Comparisons

Models are evaluated using identical outer cross-validation partitions to enable paired comparisons.

Approximate corrected repeated cross-validation confidence intervals are used to account for dependence arising from overlapping training datasets.

| Comparison | Mean AP Difference | Corrected 95% CI | Excludes Zero |
|---|---:|---:|:---:|
| Random Forest vs. Logistic Regression | 0.0756 | [0.0018, 0.1493] | Yes |
| Tuned LR vs. Logistic Regression | 0.0298 | [-0.0143, 0.0740] | No |
| Tuned RF vs. Random Forest | 0.0292 | [0.0031, 0.0552] | Yes |
| Tuned RF vs. Tuned LR | 0.0750 | [0.0073, 0.1426] | Yes |

![Paired AP Confidence Intervals](../results/validation/paired_ap_confidence_intervals.png)

Three of the four evaluated confidence intervals exclude zero.

The results provide nominal statistical evidence supporting the predictive advantage of Random Forest over Logistic Regression and the improvement associated with Random Forest hyperparameter tuning.

Although tuning Logistic Regression improves its observed mean AP, its confidence interval includes zero, indicating insufficient evidence to establish a reliable improvement under the evaluation design.

These intervals are approximate and are not adjusted for multiple comparisons. Their interpretation should therefore emphasize effect sizes, uncertainty, and practical relevance rather than definitive statistical superiority.

## 5. Economic Decision Analysis

### 5.1 Economic Cost Framework

Predictive models are evaluated under an asymmetric misclassification cost function:

**Total Cost = FP + r × FN**

where:

- FP represents false-positive classifications.
- FN represents false-negative classifications.
- r represents the relative cost of a false negative compared with a false positive.

Six hypothetical cost ratios are evaluated:

**r ∈ {1, 2, 5, 10, 20, 50}**

Classification thresholds are selected using inner out-of-fold predictions and subsequently evaluated on the corresponding outer test partitions.

Economic costs are normalized per 1,000 observations to support comparisons across partitions.

The analysis includes three benchmark strategies:

- No Screening
- Universal Screening
- Conventional Classification Threshold (0.5)

### 5.2 Economic Cost Comparison

The following table presents mean normalized economic costs for the cost-sensitive model configurations.

| Model | r = 1 | r = 2 | r = 5 | r = 10 | r = 20 | r = 50 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 33.19 | 56.70 | 107.93 | 173.49 | 263.48 | 428.90 |
| Tuned Logistic Regression | 32.31 | 56.90 | 110.38 | 167.91 | 244.02 | 370.97 |
| Random Forest | **30.60** | 54.06 | 104.56 | 151.10 | 221.05 | 326.19 |
| Tuned Random Forest | 30.70 | **53.18** | **98.69** | **142.44** | **212.83** | **319.40** |

Random Forest configurations achieve lower observed mean economic costs than Logistic Regression configurations across all six evaluated cost scenarios.

Untuned Random Forest achieves the lowest mean cost when false-positive and false-negative costs are equal. Tuned Random Forest achieves the lowest mean cost in the remaining five scenarios.

![Economic Cost Sensitivity](../results/cost_analysis/economic_cost_sensitivity.png)

### 5.3 Economic Value of Threshold Optimization

Cost-sensitive threshold optimization produces substantial hypothetical cost savings relative to no screening, particularly when false-negative classifications become more expensive.

| Model | r = 1 | r = 2 | r = 5 | r = 10 | r = 20 | r = 50 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | -2.88% | 12.12% | 33.09% | 46.23% | 59.17% | 73.41% |
| Tuned Logistic Regression | -0.15% | 11.82% | 31.58% | 47.95% | 62.18% | 77.00% |
| Random Forest | 5.15% | 16.21% | 35.18% | 53.17% | 65.74% | 79.78% |
| Tuned Random Forest | 4.85% | 17.58% | 38.82% | 55.85% | 67.02% | 80.20% |

When the false-negative cost is 50 times the false-positive cost, Tuned Random Forest achieves approximately 80.2% mean cost savings relative to no screening.

However, threshold optimization does not guarantee improved economic outcomes on held-out data.

For example, both Logistic Regression configurations produce slightly higher mean relative costs after threshold optimization than when using the conventional threshold at r = 20.

This illustrates the uncertainty associated with estimating and transferring economically optimized thresholds to unseen observations.

![Economic Cost Savings](../results/cost_analysis/economic_cost_savings.png)

### 5.4 Threshold Sensitivity

The median optimized classification thresholds decrease as the relative cost of false-negative classifications increases.

| Model | r = 1 | r = 2 | r = 5 | r = 10 | r = 20 | r = 50 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 1.0000 | 0.9698 | 0.8745 | 0.7273 | 0.5270 | 0.2238 |
| Tuned Logistic Regression | 0.9967 | 0.9409 | 0.8313 | 0.6534 | 0.5121 | 0.2917 |
| Random Forest | 0.7200 | 0.5800 | 0.2800 | 0.1700 | 0.1000 | 0.0600 |
| Tuned Random Forest | 0.7077 | 0.5269 | 0.3319 | 0.1764 | 0.1398 | 0.0456 |

![Threshold Sensitivity](../results/cost_analysis/threshold_sensitivity.png)

The results are consistent with the economic objective of identifying more potentially distressed companies when missed bankruptcies become increasingly costly.

The threshold distributions also demonstrate variability across outer partitions, reflecting uncertainty in the estimated decision boundaries.

Thresholds are model-specific and should not be directly interpreted as calibrated probabilities of bankruptcy.

### 5.5 Model Preference and Crossover Analysis

A change in the observed minimum-cost model occurs between the evaluated cost ratios of 1 and 2.

| Evaluated Cost Scenario | Empirically Preferred Model |
|---|---|
| r = 1 | Random Forest |
| r = 2, 5, 10, 20, 50 | Tuned Random Forest |

The interval between 1 and 2 represents an observed model preference transition region rather than a precisely estimated crossover point.

Because classification thresholds are independently optimized for each cost scenario, linear interpolation between evaluated costs is not sufficient to establish an exact crossover.

Model preference also varies across outer partitions. At r = 50, untuned Random Forest achieves the minimum cost more frequently than Tuned Random Forest, despite Tuned Random Forest having the lower overall mean cost.

This distinction demonstrates that the frequency of outperforming competing models and the magnitude of economic improvements represent different decision criteria.

![Model Preference Stability](../results/cost_analysis/model_preference_stability.png)

### 5.6 Statistical Uncertainty of Economic Benefits

Six pairwise comparisons between predictive model configurations are evaluated across six cost scenarios, producing 36 approximate corrected confidence intervals.

Seven of the 36 intervals exclude zero. All seven favor a Random Forest configuration over a Logistic Regression configuration.

However, none of the six confidence intervals comparing untuned and tuned Random Forest exclude zero.

| Cost Ratio | Mean Cost Difference: RF − Tuned RF | Corrected 95% CI |
|---|---:|---:|
| 1 | -0.10 | [-2.87, 2.68] |
| 2 | 0.88 | [-3.05, 4.81] |
| 5 | 5.87 | [-2.39, 14.12] |
| 10 | 8.65 | [-7.53, 24.84] |
| 20 | 8.21 | [-15.33, 31.76] |
| 50 | 6.79 | [-55.08, 68.67] |

Positive differences favor Tuned Random Forest.

![Economic Value of Random Forest Tuning](../results/cost_analysis/random_forest_economic_comparison.png)

Despite the observed predictive improvement associated with Random Forest hyperparameter tuning, the economic advantage remains statistically uncertain.

**Predictive improvement does not necessarily translate into a statistically distinguishable economic benefit.**

This finding highlights the importance of independently evaluating predictive performance and downstream decision outcomes.

## 6. Operational Implications

Economic optimization affects not only misclassification costs but also the operational workload associated with reviewing potentially distressed companies.

The following results illustrate this trade-off using Tuned Random Forest.

| Cost Ratio | Median Threshold | Mean Detection Rate | Mean Screening Precision | Mean Screening Rate |
|---|---:|---:|---:|---:|
| 1 | 0.7077 | 19.85% | 60.76% | 1.12% |
| 2 | 0.5269 | 38.94% | 49.17% | 2.63% |
| 5 | 0.3319 | 61.97% | 35.67% | 5.73% |
| 10 | 0.1764 | 75.15% | 28.54% | 8.65% |
| 20 | 0.1398 | 82.27% | 21.81% | 12.50% |
| 50 | 0.0456 | 92.73% | 13.12% | 23.20% |

Increasing the relative cost of missed bankruptcies produces higher detection rates but also increases the proportion of companies flagged for investigation.

At r = 50, Tuned Random Forest detects approximately 92.7% of bankrupt companies while flagging approximately 23.2% of all companies for screening.

Although this configuration achieves substantial hypothetical cost savings, its operational feasibility depends on the resources available for reviewing flagged companies.

![Operational Sensitivity](../results/cost_analysis/operational_sensitivity.png)

An economically preferable classification strategy may therefore be operationally unsuitable if screening capacity is limited.

## 7. Decision-Making Recommendations

### 7.1 Evaluate Models Beyond Accuracy

Financial risk models should be evaluated using metrics appropriate for rare-event classification, including Average Precision, recall, precision, and ROC AUC.

High classification accuracy alone does not establish effective risk identification.

### 7.2 Align Classification Thresholds with Economic Objectives

Classification thresholds should reflect the relative consequences of false-positive and false-negative decisions.

A conventional threshold of 0.5 should be treated as a reference strategy rather than an automatically optimal decision boundary.

### 7.3 Consider Statistical and Economic Evidence Separately

Model selection should incorporate both predictive performance and downstream economic outcomes.

Tuned Random Forest represents a promising candidate within the evaluated configurations. However, its statistically uncertain economic advantage over untuned Random Forest means that additional model complexity and tuning effort should not be justified solely by observed mean cost reductions.

### 7.4 Incorporate Operational Constraints

Risk screening strategies should account for investigation capacity, review costs, and the operational consequences of false-positive classifications.

Future decision frameworks could incorporate explicit screening capacity constraints alongside misclassification costs.

### 7.5 Require External Validation Before Deployment

The evaluated configurations should be treated as research candidates rather than deployment-ready credit risk models.

External validation, probability calibration where appropriate, contemporary financial data, and institution-specific economic assumptions would be necessary before practical implementation.

## 8. Limitations

### 8.1 Dataset Limitations

The dataset represents historical Taiwanese companies between 1999 and 2009. The results may not generalize to contemporary financial markets, other jurisdictions, industries, or lending portfolios.

Only 220 bankruptcy observations are available, limiting the precision of rare-event performance estimates.

Corporate bankruptcy is used as a proxy for severe financial distress and does not represent the full range of corporate credit default events.

### 8.2 Statistical Limitations

Repeated cross-validation reduces dependence on a single data partition but does not produce independent experimental observations.

The corrected confidence intervals are approximate and are not adjusted for multiple comparisons.

The dataset has also been examined during preliminary analysis, meaning that the present evaluation does not constitute independent external confirmation.

### 8.3 Threshold Estimation Limitations

Hyperparameter selection and threshold optimization use the same inner cross-validation structure, which may introduce optimism into inner validation estimates.

Outer test partitions remain excluded from these selection procedures within each evaluation.

Thresholds estimated using inner out-of-fold predictions may not transfer perfectly to models refitted on the complete outer training partition.

### 8.4 Economic Assumptions

Misclassification costs are hypothetical and expressed in normalized cost units rather than actual monetary losses.

The economic framework does not incorporate:

- Exposure at Default (EAD)
- Loss Given Default (LGD)
- Borrower-specific financial exposures
- Recovery rates
- Revenue from lending activities
- Explicit investigation capacity constraints
- Model implementation and maintenance costs

Consequently, the reported cost savings should not be interpreted as realized financial returns or actual reductions in credit losses.

### 8.5 Model Scope

The evaluated classification scores are not validated estimates of Probability of Default (PD).

The study does not establish regulatory compliance, production readiness, or universal model superiority beyond the evaluated configurations and assumptions.

The empirically preferred models are identified from observed cross-validation results and require further independent evaluation before being adopted as decision policies.

## 9. Conclusion

This study demonstrates how machine learning, statistical validation, and economic decision optimization can be integrated into a corporate bankruptcy screening framework.

Random Forest configurations demonstrate stronger observed predictive and economic performance than Logistic Regression configurations across the evaluated scenarios. Cost-sensitive threshold optimization further illustrates how classification strategies can adapt to different economic objectives.

However, statistical uncertainty remains central to model selection. In particular, the predictive improvement associated with Random Forest hyperparameter tuning does not establish a statistically distinguishable economic advantage.

The study therefore supports a multidimensional approach to financial risk assessment in which predictive effectiveness, statistical reliability, economic consequences, and operational feasibility are evaluated jointly.

## Reproducible Analysis

The complete analytical workflow and supporting experimental outputs are available in the repository:

- [Exploratory Data Analysis](../notebooks/01_exploratory_analysis.ipynb)
- [Predictive Model Validation](../notebooks/02_model_validation.ipynb)
- [Cost-Sensitive Decision Analysis](../notebooks/03_cost_sensitive_analysis.ipynb)
- [Experimental Protocol](experimental-protocol.md)
- [Validation Results](../results/validation/)
- [Economic Analysis Results](../results/cost_analysis/)
- [Dataset Documentation](../data/README.md)