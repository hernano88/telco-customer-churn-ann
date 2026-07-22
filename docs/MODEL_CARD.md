# Model card · Telco Customer Churn ANN

## Purpose

Rank telecom customers by estimated churn risk so a retention team can prioritize outreach. The positive class is `Churn = Yes`. This model is an educational portfolio artifact and is not approved for production decisions.

## Provenance

- Source: public [IBM Telco Customer Churn repository](https://github.com/IBM/telco-customer-churn-on-icp4d).
- Source rows: 7,043; modeled rows: 7,032.
- Source SHA-256 used for the committed report: `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`.
- The full dataset is downloaded at runtime and is not committed.
- The original portfolio version retained only a Keras prototype screenshot. This revision preserves that screenshot but reconstructs the complete, executable pipeline with scikit-learn and recalculates every published metric.

## Preparation

`customerID` is removed. Eleven blank `TotalCharges` rows are excluded. Three continuous variables are min-max scaled, three multi-class variables are one-hot encoded, and remaining binary variables are mapped to 0/1. The resulting matrix has 26 inputs.

The split is stratified and reproducible (`random_state=42`):

| Purpose | Rows | Used for |
|---|---:|---|
| Fit pool | 4,500 | preprocessing fit and model development |
| External validation | 1,125 | operating-threshold selection only |
| Untouched test | 1,407 | final reporting only |

The estimator reserves 15% of the fit pool internally for early stopping.

## Estimator

- Implementation: `sklearn.neural_network.MLPClassifier`
- Hidden layers: `(26, 15)`
- Hidden activation: ReLU
- Optimizer: Adam
- Batch size: 32
- Maximum iterations: 300
- Early stopping: enabled; the committed run stopped after 31 iterations
- Final training loss: 0.375153

The architecture retains the hidden-layer sizes visible in the original Keras prototype. The implementation is not presented as a byte-for-byte recreation of the missing notebook.

## Evaluation

Committed test metrics:

| Operating point | Accuracy | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Threshold 0.50 | 0.7868 | 0.6434 | 0.4439 | 0.5253 | 0.4732 | 0.8291 |
| Threshold 0.20 | 0.7193 | 0.4830 | 0.7995 | 0.6022 | 0.7069 | 0.8291 |

The 0.20 operating threshold maximized F2 over 0.20–0.80 on the external validation set. It increases test recall from 44.39% to 79.95%, while lowering precision and increasing the number of customers flagged. The threshold must be revisited with real contact capacity, campaign cost, customer lifetime value, and offer acceptance rates.

The 73.42% majority-class accuracy is reported as a warning: a model that never identifies churn can appear accurate because the classes are imbalanced.

## Appropriate use

- Portfolio demonstration of reproducible classification and threshold selection.
- Exploratory ranking for a human-reviewed retention workflow after validation on current company data.
- Discussion of precision/recall trade-offs with business stakeholders.

## Inappropriate use

- Direct production deployment from these artifacts.
- Denial of service, pricing penalties, or other adverse automated actions.
- Treating the score as a causal explanation of churn.
- Applying the threshold to another population without recalibration and validation.

## Risks and limitations

- Static public sample; no temporal or out-of-distribution validation.
- No causal inference, probability-calibration study, or drift monitoring.
- ANN behavior is less interpretable than simpler baselines; no SHAP or reason-code layer is included.
- No subgroup fairness assessment has been completed.
- The selected F2 objective is a documented portfolio assumption, not a confirmed business cost function.
- Reproducibility can still vary across hardware or future numerical-library versions; exact library versions are stored in `reports/metrics.json`.

## Reproducibility evidence

- [`src/train.py`](../src/train.py): complete pipeline and report generation.
- [`reports/metrics.json`](../reports/metrics.json): machine-readable source of truth.
- [`reports/threshold_tradeoff.csv`](../reports/threshold_tradeoff.csv): validation sweep.
- [`tests/test_pipeline.py`](../tests/test_pipeline.py): offline contract checks.
