# Dataset

## Source

- **Name:** Taiwanese Bankruptcy Prediction
- **Repository:** UCI Machine Learning Repository
- **Original source:** Taiwan Economic Journal
- **Observation period:** 1999–2009
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **DOI:** https://doi.org/10.24432/C5004D
- **Dataset page:** https://archive.ics.uci.edu/dataset/572/taiwanese+bankruptcy+prediction

## Dataset Description

| Attribute | Value |
|---|---:|
| Observations | 6,819 |
| Financial predictors | 95 |
| Bankrupt companies | 220 |
| Non-bankrupt companies | 6,599 |
| Bankruptcy proportion | 3.23% |

The target variable is `Bankrupt?`, where 1 indicates bankruptcy and 0 indicates non-bankruptcy.

## Files

- `data.csv`: Original corporate bankruptcy dataset, retained without preprocessing.

All preprocessing is performed programmatically within the analytical workflow.

## Limitations

The observed bankruptcy proportion represents the dataset's sample distribution rather than a real-world corporate default rate. The historical and geographical scope of the dataset limits the generalizability of experimental findings.

## References

Taiwanese Bankruptcy Prediction [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5004D

Liang, D., Lu, C.-C., Tsai, C.-F., & Shih, G.-A. (2016). Financial ratios and corporate governance indicators in bankruptcy prediction: A comprehensive study. *European Journal of Operational Research, 252*(2), 561–572.