# Reproducible assessment modeling demo

A fictional-data companion to the original student outcomes modeling project. The original project explored predictive regression, clustering and anomaly analysis. This companion demonstrates those methods in a clean local workflow; all generated observations and outcomes are fictional.

## Architecture

```
Seeded fictional observations
        |
        +--> 80% training --> 5-fold CV --> select regression model
        |                                       |
        |                                       v
        +--> 20% holdout -----------------> RMSE, MAE, R²
        |
        +--> training-only scaler --> K-means / Isolation Forest
                                            |
                                            v
                                 holdout aggregate exploration
```

The training folds choose between linear regression, random forest and gradient boosting using mean cross-validated RMSE. The selected estimator is refit on the training set and evaluated on the untouched holdout. Scaling, clustering and anomaly detection are independently fit on training features. Exploratory outputs are aggregate counts; no individual labels are used for decisions.

## Run

Python 3.12; install the pinned dependencies and execute from this directory.

```bash
python -m venv .venv
# Activate the environment for your operating system.
python -m pip install -r requirements.txt
python -m unittest -v
python modeling.py --rows 600 --seed 42 --output report.json
```

The CLI prints JSON and optionally saves the report to a path. Use `--rows` (100–10,000) and `--seed` to explore reproducibility.

## Verified example

Local execution with Python 3.12, NumPy 2.3.5, scikit-learn 1.8.0, seed 42, and 600 fictional rows:

| Measure | Result |
| --- | ---: |
| Training / holdout | 480 / 120 |
| Selected model | Linear regression |
| Training CV mean RMSE | 4.318 |
| Holdout RMSE | 4.020 |
| Holdout MAE | 3.167 |
| Holdout R² | 0.901 |
| K-means holdout silhouette | 0.155 |
| Isolation Forest flags | 6 / 120 |
| Unit tests | 8 / 8 passing |

These values describe only the seeded synthetic generator. The low silhouette score indicates limited cluster separation in this example; anomaly flags are not a diagnosis or evidence of meaningful outliers. Different platforms or dependency versions can introduce minor numerical variation.

## Reproducibility and limitations

- No actual student records, student identifiers, demographic attributes, network access, credentials or employer systems.
- This is a deliberately transparent model-selection example, not a production forecasting or educational decision system.
- The synthetic outcome is generated mathematically, so high predictive fit is expected and says nothing about performance on real assessments.
- Real application would require authorized data, leakage and bias review, independent validation, and qualified human oversight.
- The clean companion was developed with AI assistance; it does not replace or claim to reproduce the original study.
