# Corporate Credit Risk Analysis — Experimental Protocol

## 1. Dataset and Preprocessing

### 1.1 Research Context

This project investigates corporate bankruptcy screening within the broader context of corporate credit risk assessment.

The objective is to evaluate predictive models and cost-sensitive screening strategies rather than estimate regulatory probabilities of default or develop a production-grade credit scoring system.

### 1.2 Dataset

The analysis uses the Taiwanese Bankruptcy Prediction dataset from the UCI Machine Learning Repository.

| Attribute | Description |
|---|---|
| Original source | Taiwan Economic Journal |
| Observation period | 1999–2009 |
| Total observations | 6,819 |
| Bankruptcy observations | 220 |
| Non-bankruptcy observations | 6,599 |
| Original predictors | 95 |
| Minority-class proportion | 3.23% |
| Target variable | `Bankrupt?` |
| Dataset licence | CC BY 4.0 |
| UCI dataset ID | 572 |

The binary target variable takes the value 1 for bankruptcy and 0 for non-bankruptcy.

The observed bankruptcy proportion represents the sample distribution and should not be interpreted as a real-world corporate default rate.

**Dataset citation:**

Taiwanese Bankruptcy Prediction [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5004D

**Related research:**

Liang, D., Lu, C.-C., Tsai, C.-F., & Shih, G.-A. (2016). Financial ratios and corporate governance indicators in bankruptcy prediction: A comprehensive study. *European Journal of Operational Research, 252*(2), 561–572.

### 1.3 Preprocessing

The preprocessing workflow will include:

- Verification of dataset dimensions, missing values, duplicate observations, and target distribution.
- Removal of exact duplicate observations, if present.
- Removal of constant predictors.
- Feature standardization for Logistic Regression.
- Preservation of unscaled features for Random Forest models.

Data-dependent feature preprocessing will be implemented through scikit-learn pipelines and fitted exclusively on the corresponding training partition.

No feature selection based on full-dataset associations with the target variable will be used in the predefined experiments.

## 2. Candidate Models

### 2.1 Model Configurations

Five predictive model configurations will be evaluated under identical data partitions.

| Model | Configuration |
|---|---|
| Majority-class baseline | Always predicts non-bankruptcy |
| Logistic Regression (LR) | Balanced class weights, L2 regularization, C = 1 |
| Tuned Logistic Regression | Inner cross-validation hyperparameter optimization |
| Random Forest (RF) | 100 trees, balanced class weights |
| Tuned Random Forest | Inner cross-validation hyperparameter optimization |

Both Logistic Regression configurations will use the `lbfgs` solver with a maximum of 2,000 iterations.

Convergence warnings will be monitored and documented.

### 2.2 Logistic Regression Hyperparameter Search

| Hyperparameter | Candidate values |
|---|---|
| `C` | 0.01, 0.1, 1, 10 |

The search space contains four candidate configurations.

### 2.3 Random Forest Hyperparameter Search

| Hyperparameter | Candidate values |
|---|---|
| `n_estimators` | 100, 200 |
| `max_depth` | 10, 20, None |
| `min_samples_leaf` | 1, 5 |
| `class_weight` | balanced, balanced_subsample |

The search space contains 24 candidate configurations.

Average Precision (AP) will be used as the hyperparameter optimization objective for both model families, separating predictive ranking performance from subsequent classification threshold optimization.

Hyperparameter optimization will be conducted using `GridSearchCV`.

Unspecified model parameters will retain their documented scikit-learn defaults. Software versions will be recorded to ensure reproducibility.

The inclusion of both default and tuned configurations allows the incremental contribution of hyperparameter optimization to be evaluated separately from differences between model families.

## 3. Validation Strategy

### 3.1 Repeated Nested Stratified Cross-Validation

Model performance will be evaluated using repeated nested stratified cross-validation.

| Parameter | Configuration |
|---|---|
| Outer cross-validation | 5 folds |
| Outer repetitions | 3 |
| Inner cross-validation | 3 folds |
| Stratification | Enabled |
| Base random seed | 42 |
| Total outer evaluations | 15 |

All candidate models will use identical outer data partitions to support paired comparisons.

Inner partitions will also be shared across model configurations within each outer iteration.

Each outer test fold is expected to contain approximately 44 bankruptcy observations, while each outer training partition contains approximately 176 bankruptcy observations.

Within each outer training partition, three-fold inner cross-validation will produce validation folds containing approximately 59 bankruptcy observations.

### 3.2 Experimental Procedure

For each outer iteration:

1. Separate the outer training and test partitions.
2. Perform preprocessing within the corresponding training pipelines.
3. Conduct inner cross-validation for hyperparameter selection where applicable.
4. Generate inner out-of-fold predictions using the selected or predefined model configuration.
5. Determine classification thresholds for predefined economic cost scenarios.
6. Refit the selected model on the complete outer training partition.
7. Evaluate predictive performance and decision costs on the outer test partition.
8. Record predictions, selected hyperparameters, thresholds, evaluation metrics, convergence warnings, and computational runtime.

Outer test observations must not participate in preprocessing estimation, hyperparameter selection, or threshold optimization within the corresponding iteration.

The majority-class baseline does not require hyperparameter or threshold optimization.

### 3.3 Computational Feasibility

A preliminary local runtime test will be conducted before the complete experiment.

The estimated hyperparameter search workload is:

| Model | Candidate configurations | Inner folds | Outer evaluations | Candidate fits |
|---|---:|---:|---:|---:|
| Tuned Logistic Regression | 4 | 3 | 15 | 180 |
| Tuned Random Forest | 24 | 3 | 15 | 1,080 |
| Total | | | | 1,260 |

These estimates exclude additional refitting, baseline model training, and threshold estimation.

The runtime test will use a reduced configuration and will not be used to select models based on predictive performance.

Parallel execution will be limited to one computational level at a time to avoid CPU oversubscription and excessive memory consumption.

Any computationally motivated changes to the experimental configuration must be documented and committed before the main evaluation.

The workflow will prioritize local execution without requiring paid cloud infrastructure.

## 4. Evaluation Metrics

### 4.1 Predictive Performance

Average Precision will serve as the primary predictive performance metric because of the severe class imbalance.

ROC-AUC will serve as a complementary ranking metric.

The following outputs will be produced:

- Average Precision and ROC-AUC comparisons.
- Precision-recall curves.
- ROC curves.
- Performance distributions across outer validation folds.
- Comparison against the majority-class baseline.

For each repetition, predictions from the five outer test folds will be combined to produce a complete out-of-fold prediction set.

Average Precision and ROC-AUC will be calculated for each repetition, with results summarized across the three repetitions.

Pooled repetition-level metrics will primarily serve as descriptive performance summaries.

Fold-level metrics will be retained separately for paired statistical comparisons and corrected confidence interval estimation.

Pooled out-of-fold ranking metrics will be interpreted cautiously because predictions originate from separately fitted models whose score distributions may differ.

### 4.2 Decision Performance

Threshold-dependent metrics will primarily be evaluated in the cost-sensitive decision analysis:

- Precision.
- Recall.
- F1-score.
- False positives.
- False negatives.
- Confusion matrices.
- Normalized misclassification cost.

Classification performance at the conventional threshold of 0.5 will be retained as a reference.

Accuracy will be reported for context but will not serve as a primary model selection criterion.

## 5. Statistical Uncertainty

### 5.1 Performance Variability

Model performance will be summarized using:

- Mean performance across validation iterations.
- Standard deviation across outer folds.
- Performance estimates for each complete repetition.
- Distributions of paired model performance differences.

Standard deviation will be interpreted as descriptive variability rather than a direct estimate of the standard error.

### 5.2 Paired Predictive Performance Comparisons

Models will be compared using performance differences calculated on identical outer test folds.

The primary comparisons are:

- Random Forest versus Logistic Regression.
- Tuned Logistic Regression versus Logistic Regression.
- Tuned Random Forest versus Random Forest.
- Tuned Random Forest versus Tuned Logistic Regression.

The primary predictive effect size will be the difference in Average Precision.

Approximate 95% confidence intervals will be calculated using a corrected repeated cross-validation variance estimator based on the Nadeau–Bengio correction.

For paired fold-level differences, the corrected standard error is:

`SE_corrected = sqrt((1/N + n_test/n_train) * s_d²)`

where:

- `N` is the total number of outer evaluations.
- `n_test/n_train` is the outer test-to-training sample ratio.
- `s_d²` is the sample variance of paired performance differences.

Confidence intervals will use the corresponding Student's t critical value with `N - 1` degrees of freedom.

The correction provides an approximate adjustment for dependence between cross-validation evaluations. It does not establish exact statistical independence or guarantee nominal confidence interval coverage.

### 5.3 Paired Economic Performance Comparisons

For each predefined economic cost ratio, paired differences in normalized misclassification cost will be calculated between model configurations using identical outer test folds.

The same corrected variance estimator will be applied to these paired cost differences.

Economic comparisons will report:

- Mean paired cost difference per 1,000 companies.
- Approximate 95% confidence interval.
- Direction and magnitude of economic improvement.
- Variability across validation iterations.

A negative cost difference indicates that the first model produces a lower estimated cost than the reference model.

All pairwise comparisons among the four non-baseline predictive configurations will be reported for each predefined cost ratio.

### 5.4 Interpretation of Statistical Results

Interpretation will emphasize effect sizes, uncertainty intervals, and practical relevance rather than statistical significance alone.

No formal multiple-comparison adjustment will be applied. Individual confidence intervals will therefore be interpreted descriptively and will not support claims of simultaneous statistical significance.

## 6. Cost-Sensitive Decision Optimization

### 6.1 Economic Cost Function

Two types of classification errors are considered:

- False Positive (FP): a non-bankrupt company is incorrectly flagged as high risk.
- False Negative (FN): a bankrupt company is not identified as high risk.

The total misclassification cost is defined as:

`Cost(t) = C_FP * FP(t) + C_FN * FN(t)`

Normalizing the false positive cost to one unit gives:

`Cost(t, r) = FP(t) + r * FN(t)`

where:

- `t` is the classification threshold.
- `r = C_FN / C_FP` is the relative cost of a false negative.

The analysis will evaluate the following predefined cost ratios:

`r ∈ {1, 2, 5, 10, 20, 50}`

These ratios represent hypothetical economic scenarios rather than empirically estimated financial losses.

### 6.2 Threshold Optimization

For each non-baseline predictive model, outer iteration, and cost ratio, the optimal classification threshold will be estimated using inner out-of-fold predictions.

The optimization objective is:

`t*(r) = argmin_t [FP(t) + r * FN(t)]`

The threshold candidate set will consist of:

- All unique inner out-of-fold prediction scores.
- The conventional classification threshold of 0.5.
- Boundary decision rules corresponding to flagging all observations or flagging none.

Duplicate candidate thresholds will be removed.

A company will be classified as high risk when its prediction score is greater than or equal to the selected threshold.

The flag-none boundary will be represented by a threshold above the maximum possible prediction score.

If multiple thresholds achieve the same minimum cost, the threshold producing fewer false negatives on the inner out-of-fold predictions will be preferred. Any remaining ties will be resolved by selecting the highest threshold.

Threshold optimization will use an efficient cumulative-count procedure over sorted prediction scores.

The selected threshold will subsequently be fixed and evaluated on the corresponding outer test partition.

Threshold selection must not use outer test labels or predictions.

### 6.3 Economic Benchmarks

The optimized decision strategies will be compared against three reference strategies:

- No screening: classify all companies as non-bankrupt.
- Universal screening: flag all companies as high risk.
- Conventional classification: apply a threshold of 0.5.

Economic performance will be reported using normalized cost per 1,000 companies:

`Cost_per_1000 = 1000 * (FP + r * FN) / n`

Relative cost savings against the no-screening baseline will also be reported where the baseline cost is nonzero:

`Cost_savings = 1 - Cost_model / Cost_baseline`

Negative cost savings indicate that the evaluated strategy performs worse than the reference strategy.

### 6.4 Sensitivity Analysis

The analysis will investigate how changes in relative misclassification costs affect:

- Selected classification thresholds.
- False positive and false negative frequencies.
- Normalized decision costs.
- Relative economic savings.
- Model preference under different economic scenarios.

The distribution of selected thresholds across outer iterations will be reported to assess decision stability.

Decision costs will be aggregated across outer test folds within each repetition and summarized across repetitions.

The analysis will distinguish between the model with the strongest predictive ranking performance and the model producing the lowest estimated economic cost.

### 6.5 Economic Crossover Analysis

Economic crossover regions occur when the relative cost advantage of one model over another changes as the false negative cost ratio increases.

Model preferences will be compared across the predefined cost scenarios.

The analysis will report:

- Cost ratios at which different models achieve the lowest estimated cost.
- Intervals between evaluated cost ratios where model preferences change.
- Variability in model preference across outer evaluations.
- Approximate confidence intervals for paired cost differences.

Where a change in model preference is observed, the corresponding crossover region will be identified.

The analysis will not assume that a unique crossover point exists.

Because classification thresholds are independently optimized for each cost scenario, exact crossover locations cannot necessarily be inferred through linear interpolation between evaluated scenarios.

Model preference will be described as conditional on the assumed costs and observed statistical uncertainty.

## 7. Reproducibility and Experimental Integrity

The experimental workflow will follow these principles:

- Record software dependencies and computational environments.
- Establish random seeds, model configurations, evaluation metrics, and cost scenarios before the main experiments.
- Use consistent data partitions across candidate models.
- Preserve outer out-of-fold predictions and experimental results.
- Report all predefined model comparisons and economic scenarios, including unfavorable results.
- Document methodological amendments and their rationale through version control.
- Distinguish exploratory analyses from predefined experimental evaluations.
- Document convergence warnings and computational failures rather than silently excluding unsuccessful experiments.

Previously obtained results from the original 80/20 train-test split will be retained only as historical reference results and will not serve as independent confirmation of the extended analysis.

Any methodological changes made after inspecting the main experimental results must be explicitly identified as exploratory or post-hoc analyses.

## 8. Limitations

The interpretation of experimental results will acknowledge the following limitations:

- The dataset contains relatively few bankruptcy observations.
- Cross-validation estimates remain dependent despite statistical corrections.
- Hyperparameter and threshold selection may be sensitive to sampling variability.
- Hyperparameter selection and threshold optimization reuse the same inner cross-validation partitions. This may introduce selection-induced optimism in inner estimates, although outer test folds remain excluded from both optimization stages.
- Thresholds estimated from inner out-of-fold predictions are transferred to models refitted on larger training partitions. Differences in prediction score distributions may affect threshold transferability.
- Previously examined observations prevent the dataset from serving as a completely untouched confirmation sample.
- Random stratified validation does not establish temporal or geographic generalizability.
- Corporate bankruptcy is used as a proxy for severe financial distress rather than a comprehensive definition of credit default.
- The observed bankruptcy proportion does not necessarily represent real-world lending portfolios.
- Misclassification costs are hypothetical and do not incorporate actual exposure, recovery rates, lending revenue, or operational constraints.
- Uncalibrated model scores should not be interpreted as validated probabilities of default.
- Corrected confidence intervals are approximate and are not adjusted for multiple comparisons.
- Economic crossover regions are conditional on the evaluated cost scenarios and may not generalize to other populations.
- External validation would be required before practical deployment in a financial institution.

## 9. Expected Experimental Outputs

The experimental workflow will produce:

- Reproducible exploratory data analysis.
- Comparative predictive performance tables.
- Precision-recall and ROC curves.
- Paired model performance comparisons with uncertainty estimates.
- Out-of-fold prediction records.
- Classification threshold distributions.
- Cost sensitivity curves.
- Economic benchmark comparisons.
- Paired economic cost differences with uncertainty estimates.
- Economic crossover region analysis.
- Business-oriented findings and methodological limitations.

Optional supplementary analyses may include probability calibration, KS and Gini statistics, model interpretability, and rank-based screening strategies.

Such analyses will be clearly labelled as exploratory and are not required for completion of the predefined experimental workflow.