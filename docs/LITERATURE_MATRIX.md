# Literature matrix

Structured extraction matrix for the [review protocol](LITERATURE_REVIEW_PROTOCOL.md). Entries identify the sources selected for this project review; `NR` means not reported in the current extraction or pending full-text verification. The matrix records its screening state below and does not claim an exhaustive systematic review.

| Study and theme | Dataset / setting | Metrics or evaluation | Methodological baseline / contribution | Gap or relevance to this project |
|---|---|---|---|---|
| [Chawla et al. (2002), SMOTE](https://doi.org/10.1613/jair.953) — imbalance | Multiple imbalanced classification datasets; exact datasets and prevalence: NR. | ROC-space comparison; exact reported measures: NR. | Synthetic minority oversampling, with undersampling comparisons. | Not a temporal fraud deployment study; compare SMOTE with class weighting inside training folds only. |
| [Dal Pozzolo et al. (2015), probability calibration](https://doi.org/10.1109/SSCI.2015.7376526) — imbalance | Unbalanced classification and fraud context; exact datasets: NR. | Probability calibration and classification evaluation; exact metrics: NR. | Undersampling and posterior-probability correction. | Sampling changes prevalence; calibrate on naturally distributed validation data. |
| [Dal Pozzolo et al., realistic fraud modelling](https://dalpozz.github.io/static/pdf/TNNLS_2017.pdf) — temporal leakage | Real-world credit-card transaction setting with delayed feedback. | Fraud detection under delayed supervision; exact metrics and split: NR. | Models delayed labels and feedback separately in a changing environment. | ULB has no explicit delayed-label process; chronological splitting alone does not simulate label availability. |
| [Ma et al. (2026)](https://doi.org/10.3390/app16136734) — metaheuristics | ULB, 284,807 transactions and 492 frauds; stratified test of 85,443 transactions and 148 frauds. | Authors report GA-XGBoost PR-AUC 0.798 and ROC-AUC 0.967. | RF feature selection and GA search performed within training data or folds; original-prevalence test. | Stratified evaluation is not future-period validation; assess equal budgets before attributing gains to GA. |
| [Lundberg and Lee (2017), SHAP](https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html) — XAI | General model explanation; datasets: NR. | Explanation properties and comparisons; exact metrics: NR. | Unified additive feature-attribution framework. | Attribution describes model behaviour, not causality; PCA variables limit domain interpretation. |
| [Lundberg et al. (2020), TreeSHAP](https://doi.org/10.1038/s42256-019-0138-9) — XAI | Tree-model applications including health data; exact datasets: NR. | Explanation computation and model understanding; exact measurements: NR. | Efficient tree-ensemble Shapley explanations. | Measure explanation latency and background sensitivity for this project's models. |
| [Dal Pozzolo et al. (2014), practitioner perspective](https://doi.org/10.1016/j.eswa.2014.02.026) — serving | Practitioner credit-card fraud setting; data details: NR. | Operational fraud-detection challenges; latency measurements: NR. | Real-world fraud system constraints and evaluation context. | Does not establish this prototype's end-to-end throughput; separately benchmark inference and explanations under representative load. |
| [Conservative plausibility-filtered SMOTE (2026)](https://doi.org/10.3389/frai.2026.1871972) — imbalance and validation | Deduplicated ULB and IEEE-CIS; ULB has 473 frauds in 283,726 transactions. | Stratified 60/20/20 train/calibration/test; exact metric definitions: NR. | Training-only imputation, scaling, and augmentation. | Avoids cross-partition fitting but the stratified split does not demonstrate later-period generalization. |
| [Breskuvienė and Dzemyda (2024)](https://doi.org/10.1186/s40537-024-01059-5) — temporal validation | Fraud datasets in the study; dataset-specific prevalence: NR. | Earliest 80% training and later 20% test; dataset-specific metrics: NR. | Time-ordered evaluation and feature selection for imbalance. | Chronological evaluation addresses a different question from random splitting; results remain dependent on dataset and protocol. |

## Extraction fields for new studies

Record authors/year/DOI, review theme, dataset and size, fraud prevalence, temporal coverage and split, label delay, preprocessing and resampling, models and baselines, tuning budget and seed, metric definitions and results, serving workload and latency, limitations, and relevance. Add the search source and screening decision to the review log. Do not infer an unreported value.

## Screening record

| Source group | Decision | Extraction state |
|---|---|---|
| Chawla et al. (2002); Dal Pozzolo et al. (2015); Dal Pozzolo et al. (2017) | Include | Initial extraction complete; `NR` fields require full-text verification. |
| Ma et al. (2026) | Include | Initial extraction complete; chronological comparability remains a project gap. |
| Lundberg and Lee (2017); Lundberg et al. (2020) | Include | Initial method extraction complete; application-specific datasets and measurements are `NR`. |
| Dal Pozzolo et al. (2014) | Include | Initial operational extraction complete; serving measurements are `NR`. |
| Conservative plausibility-filtered SMOTE (2026); Breskuvienė and Dzemyda (2024) | Include | Initial extraction complete; full-text verification remains pending. |
