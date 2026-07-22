# Data policy

The training script downloads the public IBM Telco Customer Churn dataset from the official IBM repository by default:

```text
https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
```

The full dataset is intentionally not duplicated in this repository. A local copy can be supplied with:

```bash
python -m src.train --data-source data/Telco-Customer-Churn.csv
```

`telco_sample.csv` is a small synthetic fixture used only by automated tests. Its identifiers and values are fictitious and it is not used to calculate the published model metrics.
