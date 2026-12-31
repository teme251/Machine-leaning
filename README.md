# Student Outcomes Modeling & Pattern Discovery

Applied machine learning project by Teme Wold, combining predictive modeling and unsupervised exploration. The original study investigated assessment data using feature preparation, regression models, clustering, and anomaly analysis.

[Portfolio case study](https://teme251.github.io/teme251/project-student.html) · [GitHub profile](https://github.com/teme251) · [LinkedIn](https://www.linkedin.com/in/teme251/)

## Start here: reproducible synthetic-data demo

The [student_demo](student_demo/) folder is an independently runnable, AI-assisted portfolio companion based on modeling approaches from the original study. It generates fictional assessment-like records, trains and compares regression models, and explores feature patterns. It is **not** an attempt to reproduce the original dataset or its reported results.

| Capability | Implementation |
| --- | --- |
| Reproducible dataset | Seeded synthetic generation; no student records or database |
| Model evaluation | Linear regression, random forest, gradient boosting; five-fold training-only cross-validation |
| Final assessment | Independent holdout; RMSE, MAE and R² |
| Pattern discovery | Standardized features, K-means, silhouette score |
| Anomaly analysis | Isolation Forest, aggregate flag counts |
| Verification | Eight automated unit tests, JSON output and a GitHub Actions test workflow |

### Run the companion

Clone this repository and run the following with Python 3.12:

```bash
cd student_demo
python -m venv .venv
# Activate .venv (Windows: .venv\\Scripts\\activate; macOS/Linux: source .venv/bin/activate)
python -m pip install -r requirements.txt
python -m unittest -v
python modeling.py --rows 600 --seed 42 --output report.json
```

[Detailed demo documentation](student_demo/README.md)

## Original project archive

The [Studentpattern](Studentpattern/) directory contains earlier database-oriented preprocessing, modeling, Streamlit exploration and Azure Functions deployment artifacts. It is historical source, not the supported quick-start: it may require external systems or version-specific dependencies. Do not run the original database or deployment scripts without a properly configured authorized environment, or load serialized model artifacts from an untrusted source.

## Scope

The companion is for reproducible technical demonstration, not educational assessment or individual decision-making. Synthetic results do not measure performance on real students and are not evidence of deployment. The companion requires no API key, external data or cloud connection.
