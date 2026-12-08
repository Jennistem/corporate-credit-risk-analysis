# Mathematical and Statistical Methodology

This document summarizes the mathematical foundations of the analytical methods used in this project, covering descriptive statistics, predictive modelling, statistical inference, and economic decision optimization.

## 1. Descriptive Statistics and Correlation

### Distribution Characteristics

For a sample of size $n$, the sample mean and variance are:

$$
\bar{x}=\frac{1}{n}\sum_{i=1}^{n}x_i
$$

$$
s^2=\frac{1}{n-1}\sum_{i=1}^{n}(x_i-\bar{x})^2
$$

Additional distribution characteristics include:

- **Median:** A measure of central tendency less sensitive to extreme observations.
- **Interquartile Range (IQR):** $Q_3-Q_1$, measuring the spread of the middle 50% of observations.
- **Skewness:** Measures distributional asymmetry.
- **Excess Kurtosis:** Measures standardized fourth-moment behavior relative to a normal distribution.

These statistics characterize financial indicators and identify distributional irregularities.

### Pearson and Spearman Correlation

Pearson correlation measures linear association:

$$
r_{XY}=
\frac{\mathrm{Cov}(X,Y)}
{\sigma_X\sigma_Y}
$$

Spearman correlation measures monotonic association through ranked observations:

$$
\rho_s=\mathrm{Corr}(\mathrm{rank}(X),\mathrm{rank}(Y))
$$

Both measures are used to examine relationships and potential redundancy among financial predictors. Correlation does not establish causation.

## 2. Predictive Modelling

### Logistic Regression

Logistic Regression models the positive-class score using the sigmoid function:

$$
p_i=\frac{1}{1+\exp(-(\beta_0+\boldsymbol{\beta}^{T}\mathbf{x}_i))}
$$

The corresponding log-odds relationship is:

$$
\log\left(\frac{p_i}{1-p_i}\right)
=\beta_0+\boldsymbol{\beta}^{T}\mathbf{x}_i
$$

A weighted, L2-regularized objective can be expressed as:

$$
\mathcal{L}(\boldsymbol{\beta})=
-\sum_{i=1}^{n}w_i
[y_i\log p_i+(1-y_i)\log(1-p_i)]
+\lambda\|\boldsymbol{\beta}\|_2^2
$$

Class weighting increases the contribution of minority-class observations, while L2 regularization controls coefficient magnitude.

The regularization parameter $C$ in Scikit-learn is inversely related to regularization strength.

### Random Forest

Random Forest combines decision trees trained using bootstrap samples and randomized feature subsets.

Node impurity is measured using Gini impurity:

$$
G=1-\sum_{k=1}^{K}p_k^2
$$

For class-weighted trees, $p_k$ represents the weighted proportion of observations belonging to class $k$ within a node.

Candidate splits are evaluated by their local weighted reduction in impurity:

$$
\Delta G=G_P-\frac{n_L}{n_P}G_L-\frac{n_R}{n_P}G_R
$$

Here, $P$, $L$, and $R$ denote the parent, left child, and right child nodes, respectively. The quantities $n_P$, $n_L$, and $n_R$ represent the total effective sample weights within the corresponding nodes.

The ensemble prediction score is obtained by averaging tree-level class probability estimates:

$$
\hat{p}(\mathbf{x})=
\frac{1}{B}\sum_{b=1}^{B}\hat{p}_b(\mathbf{x})
$$

Random Forest captures nonlinear relationships and feature interactions without requiring a predefined functional relationship between predictors and outcomes.

Neither model's scores are assumed to represent calibrated bankruptcy probabilities.

## 3. Imbalanced Classification Metrics

Classification decisions are evaluated using confusion matrix counts.

| Metric | Mathematical Definition |
|---|---|
| Accuracy | $(TP+TN)/N$ |
| Precision | $TP/(TP+FP)$ |
| Recall | $TP/(TP+FN)$ |
| F1 Score | $2TP/(2TP+FP+FN)$ |
| False Positive Rate | $FP/(FP+TN)$ |
| Screening Rate | $(TP+FP)/N$ |

### Average Precision

Average Precision summarizes the precision-recall relationship across classification thresholds:

$$
AP=\sum_k(R_k-R_{k-1})P_k
$$

where $P_k$ and $R_k$ denote precision and recall at successive operating points ordered by increasing recall.

The constant-score baseline equals the positive-class prevalence:

$$
AP_{\text{baseline}}=\frac{220}{6819}\approx0.0323
$$

AP is the primary predictive evaluation metric because bankruptcy is a rare event.

### ROC AUC

ROC AUC measures ranking discrimination:

$$
AUC=P(S^+>S^-)+\frac{1}{2}P(S^+=S^-)
$$

where $S^+$ and $S^-$ represent scores for randomly selected positive and negative observations.

Unlike threshold-dependent classification metrics, AP and ROC AUC evaluate score rankings across operating thresholds.

## 4. Repeated Nested Cross-Validation

The experimental design consists of:

- Outer cross-validation: 5 stratified folds × 3 repetitions.
- Inner cross-validation: 3 stratified folds.
- Total outer evaluations per configuration: 15.

Hyperparameter selection and classification threshold optimization are performed within the outer training partitions.

The selected configurations and thresholds are subsequently evaluated on the corresponding outer test partitions.

For an evaluation metric $M$, mean outer-fold performance is:

$$
\bar{M}=\frac{1}{15}\sum_{i=1}^{15}M_i
$$

Stratification preserves approximate class proportions, while nesting separates model selection from outer performance evaluation.

Repeated cross-validation reduces sensitivity to individual data partitions but does not produce independent performance estimates.

## 5. Paired Statistical Inference

Models are compared using identical outer partitions.

For two configurations $A$ and $B$, paired differences are:

$$
d_i=M_{A,i}-M_{B,i}
$$

Their sample mean and variance are:

$$
\bar{d}=\frac{1}{N}\sum_{i=1}^{N}d_i
$$

$$
s_d^2=\frac{1}{N-1}\sum_{i=1}^{N}(d_i-\bar{d})^2
$$

### Corrected Repeated Cross-Validation Confidence Interval

The conventional standard error assumes independent observations:

$$
SE_{\text{ordinary}}=\frac{s_d}{\sqrt{N}}
$$

Because cross-validation training partitions overlap, the project applies an approximate Nadeau–Bengio variance correction:

$$
SE_{\text{corrected}}=
\sqrt{
\left(\frac{1}{N}+
\frac{n_{\text{test}}}{n_{\text{train}}}\right)s_d^2
}
$$

The approximate 95% confidence interval is:

$$
\bar{d}\pm t_{N-1,0.975}SE_{\text{corrected}}
$$

With $N=15$ and a test-to-training ratio of approximately $0.25$, the correction increases the standard error by a factor of approximately 2.18.

This method is applied to both Average Precision differences and economic cost differences.

The resulting intervals are approximate and unadjusted for multiple comparisons. An interval containing zero does not establish model equivalence.

## 6. Cost-Sensitive Decision Optimization

### Asymmetric Loss Function

The economic cost of classification errors is defined as:

$$
C_r=FP+rFN
$$

where $r$ is the relative cost of a false negative compared with a false positive.

The evaluated scenarios are:

$$
r\in\{1,2,5,10,20,50\}
$$

### Empirical Threshold Optimization

For a prediction score $s_i$ and classification threshold $t$:

$$
\hat{y}_i(t)=\mathbf{1}\{s_i\geq t\}
$$

The optimization objective is:

$$
t_r^*\in\arg\min_{t\in\mathcal{T}}
[FP(t)+rFN(t)]
$$

Candidate thresholds include unique inner out-of-fold prediction scores, the conventional threshold of 0.5, and boundary decisions representing no screening and universal screening.

Thresholds are selected using inner-validation predictions and evaluated on outer-test predictions.

This procedure minimizes empirical validation cost rather than guaranteeing minimum future economic loss.

### Theoretical Bayes Decision Threshold

For a calibrated probability $p=P(Y=1\mid X)$, the conditional expected losses are:

$$
L(\hat{y}=1\mid X)=1-p
$$

$$
L(\hat{y}=0\mid X)=rp
$$

Predicting the positive class is economically preferable when:

$$
1-p\leq rp
$$

Therefore:

$$
t_{\text{Bayes}}^*=\frac{1}{1+r}
$$

This theoretical threshold assumes calibrated probabilities and the specified constant misclassification costs.

It is included for mathematical interpretation only. The implemented analysis uses empirical threshold optimization instead.

## 7. Economic Sensitivity Analysis

### Normalized Economic Cost

To compare partitions of different sizes:

$$
C_{1000}=\frac{1000(FP+rFN)}{n}
$$

### Relative Cost Savings

Relative savings against a reference strategy are:

$$
S=1-\frac{C_{\text{strategy}}}{C_{\text{reference}}}
$$

Positive values indicate cost reductions, while negative values indicate increased costs.

Savings are evaluated at both fold and repetition levels. The mean of individual savings ratios need not equal the savings ratio calculated from mean costs.

### Empirical Model Preference

For the set of evaluated predictive configurations $\mathcal{M}$:

$$
m^*(r)\in\arg\min_{m\in\mathcal{M}}
\overline{C}_{1000}(m,r)
$$

A crossover region is identified when the empirical preferred model changes between adjacent evaluated cost ratios.

Because thresholds are optimized separately for each scenario, an exact crossover point cannot be established through simple linear interpolation.

Observed minimum-cost preferences are descriptive findings rather than independently validated model selection decisions.

## References

- Nadeau, C., & Bengio, Y. (2003). Inference for the Generalization Error. *Machine Learning, 52*, 239–281. https://doi.org/10.1023/A:1024068626366
- Breiman, L. (2001). Random Forests. *Machine Learning, 45*, 5–32. https://doi.org/10.1023/A:1010933404324
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning*. Springer.
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)

## Related Documentation

- [Experimental Protocol](experimental-protocol.md)
- [Research Findings](research-findings.md)