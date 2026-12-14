# ML Retraining Pipeline

An end-to-end MLOps pipeline for automated data drift detection, model retraining, experiment tracking, model versioning, and A/B testing.

The pipeline monitors changes in incoming data, automatically trains and evaluates candidate models when drift is detected, and promotes a new model to production when it meets predefined performance and statistical significance criteria.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python 3.11 | Core implementation |
| Apache Airflow 2.10.5 | Workflow orchestration |
| PyCaret 3.3.2 | Automated model selection and training |
| Scikit-learn | Baseline model and preprocessing |
| LightGBM | Candidate classification model |
| MLflow 2.17.2 | Experiment tracking and model registry |
| Flask | Prediction API and A/B traffic routing |
| SciPy | Drift detection and statistical testing |
| SQLite | Metadata and request logging |
| Docker Compose | Containerized infrastructure |
| Pytest | Automated testing |

## Pipeline Architecture

```mermaid
flowchart TD
    A[Reference and Current Data] --> B[Airflow: Drift Detection]
    B --> C{Drift Detected?}
    C -->|No| D[Keep Current Model]
    C -->|Yes| E[PyCaret AutoML]
    E --> F[Candidate Validation]
    F --> G{Validation Passed?}
    G -->|No| D
    G -->|Yes| H[MLflow Staging]
    H --> I[Flask A/B Testing]
    I --> J[Statistical Analysis]
    J --> K{Promotion Criteria Met?}
    K -->|Yes| L[Promote to Production]
    K -->|No| D
    L --> M[Archive Previous Model]
```

## Key Features

- Scheduled and on-demand pipeline execution.
- Automatic data drift detection using the Kolmogorov-Smirnov test.
- Conditional retraining based on configurable thresholds.
- Dataset fingerprinting to prevent duplicate retraining.
- Automated model comparison using PyCaret.
- Experiment tracking and model versioning with MLflow.
- Dynamic A/B traffic allocation through Flask.
- Request logging and statistical evaluation.
- Automated model promotion or rejection.
- Reproducible, containerized environment.

## Dataset

The project uses the [Adult Income Dataset](https://archive.ics.uci.edu/dataset/2/adult), containing 48,842 records with numerical and categorical features.

The classification task is to predict whether an individual's annual income exceeds $50,000.

The dataset is automatically downloaded through OpenML:

```python
from sklearn.datasets import fetch_openml

adult = fetch_openml("adult", version=2, as_frame=True)
```

The data is divided into reproducible, non-overlapping subsets using a fixed random seed.

| Dataset Split | Records | Purpose |
|---|---:|---|
| Initial training | 8,000 | Baseline model training |
| No-drift data | 4,000 | Normal monitoring scenario |
| Drifted data | 6,000 | Candidate model training |
| Validation | 4,000 | Independent model evaluation |
| A/B evaluation | 10,000 | Final HTTP-based experiment |

Data drift is simulated by selecting original records with a different age distribution while preserving their original target labels.

## Data Drift Detection

Airflow runs the `ml_retraining_pipeline` DAG daily or on demand.

The pipeline compares reference and current age distributions using the two-sample Kolmogorov-Smirnov statistic.

Retraining is triggered when:

```text
KS statistic > 0.15
```

### Experimental Results

| Scenario | KS Statistic | Retraining |
|---|---:|---|
| No drift | 0.01650 | Skipped |
| Drift detected | 0.44867 | Triggered |

Dataset fingerprinting prevents repeated training on previously processed data.

## Automated Model Training

Logistic Regression is used as the initial production baseline.

When drift is detected, PyCaret automatically compares four classification algorithms using three-fold stratified cross-validation.

Models are ranked by F1-score.

| Model | Cross-validation F1 |
|---|---:|
| LightGBM | **0.6858** |
| Random Forest | 0.6727 |
| Logistic Regression | 0.6583 |
| Decision Tree | 0.6143 |

LightGBM achieved the highest cross-validation F1-score and was selected as the candidate model.

Its F1-score on the independent validation dataset was **0.6917**.

Training experiments, parameters, metrics, and model artifacts are recorded in MLflow.

## Model Registry

MLflow manages the model lifecycle through three stages:

- **Staging:** Candidate model awaiting evaluation.
- **Production:** Active model serving predictions.
- **Archived:** Previous or rejected model versions.

A candidate must achieve a validation F1-score of at least 0.50 before entering Staging.

### Final Registry State

| Version | Model | Stage |
|---|---|---|
| v1 | Logistic Regression | Archived |
| v2 | LightGBM | Production |

The project uses MLflow 2.17.2 to maintain compatibility with the legacy model stages API.

## A/B Testing

A Flask API routes prediction requests between the production and candidate models.

Traffic allocation can be changed dynamically without restarting the service.

Supported configurations include:

- 50% / 50%
- 70% / 30%

Group assignment is based on stable hashing of request identifiers.

Each request records the input features, assigned group, model version, prediction, prediction probability, and latency.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | A/B routing interface |
| GET | `/health` | Service health status |
| POST | `/predict` | Generate a prediction |
| GET | `/traffic` | Current traffic allocation |
| POST | `/traffic` | Update traffic allocation |

## A/B Testing Results

The final experiment was conducted using 10,000 held-out dataset records sent through actual HTTP requests with a fixed 50/50 traffic configuration.

| Metric | A: Logistic Regression | B: LightGBM |
|---|---:|---:|
| Requests | 5,096 | 4,904 |
| Accuracy | 84.69% | **86.46%** |
| Precision | **72.85%** | 72.11% |
| Recall | 57.15% | **64.64%** |
| F1-score | 0.6406 | **0.6817** |
| ROC-AUC | 0.9024 | **0.9169** |
| Average latency | **7.25 ms** | 71.98 ms |

### Statistical Significance

A Pearson chi-square test was used to evaluate the difference in prediction accuracy.

- Accuracy improvement: **1.77 percentage points**
- Recall improvement: **7.49 percentage points**
- Statistical significance threshold: `0.05`
- Observed p-value: `0.01201`

The improvement in accuracy was statistically significant under the selected test assumptions.

### Promotion Decision

The candidate promotion policy requires:

- Successful independent validation.
- Higher accuracy than the current production model.
- Statistical significance with `p < 0.05`.
- No material deterioration in F1-score or Recall beyond the predefined tolerance of 0.02.

LightGBM satisfied all configured quality criteria and was automatically promoted to Production. The previous Logistic Regression model was archived.

The candidate also introduced higher prediction latency, which remains an important trade-off for future deployment decisions.

## Project Structure

```text
ML_Retraining_Pipeline/
├── dags/
├── evidence/
├── reports/
├── scripts/
├── src/
├── tests/
├── app.py
├── compose.yaml
├── Dockerfile
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

Runtime datasets, models, and logs are generated automatically during execution. Persistent Docker volumes retain service metadata and MLflow artifacts.

## Getting Started

### Prerequisites

- Docker Desktop with Linux containers enabled
- Docker Compose
- Git
- PowerShell

### Installation

Clone the repository:

```powershell
git clone https://github.com/AhmedElawady74/ML_Retraining_Pipeline.git
cd ML_Retraining_Pipeline
```

Start the services and initialize the baseline model:

```powershell
./scripts/start.ps1
```

The startup script prepares the required environment, downloads the dataset, and initializes the baseline model.

Local configuration is generated when needed using `.env.example` as a reference. Actual credentials and secret keys are kept outside version control.

### Run the Pipeline

Run the no-drift scenario:

```powershell
./scripts/trigger.ps1 no_drift demo_no_drift
```

After the first DAG execution completes, trigger the drift scenario:

```powershell
./scripts/trigger.ps1 drift demo_drift
```

Airflow automatically executes the required retraining, validation, registration, A/B testing, and promotion tasks.

On an existing stack, previously processed data may cause retraining to be skipped because of dataset fingerprinting.

## Service Dashboard

| Service | Local URL |
|---|---|
| Airflow | http://localhost:8080/dags/ml_retraining_pipeline/grid |
| MLflow Tracking | http://localhost:5000 |
| MLflow Model Registry | http://localhost:5000/#/models/adult_income_classifier |
| Flask | http://localhost:8000 |

Airflow credentials are configured in the local `.env` file.

To display model stages in MLflow, disable the `New model registry UI` option.

## Testing

Run the automated tests:

```powershell
docker compose exec flask python -m pytest -q
```

Recalculate A/B metrics from the recorded predictions:

```powershell
docker compose exec flask python -m src.evaluate recalculate
```

Check dependency compatibility:

```powershell
docker compose exec flask python -m pip check
docker compose exec airflow-scheduler python -m pip check
docker compose exec airflow-scheduler /opt/ml/bin/python -m pip check
```

All seven automated tests passed during project verification.

## Reports and Documentation

- [A/B Testing Comparison](reports/ab_comparison.html)
- [Experimental Report](REPORT_RU.md)
- [Project Presentation](DZ5_Presentation_RU.pptx)
- [Execution Evidence](evidence/)

## Managing Services

Restart the environment:

```powershell
docker compose restart
```

Restore the existing environment:

```powershell
docker compose up -d --wait
```

Stop the services:

```powershell
docker compose down
```

## Limitations and Future Improvements

This project is a local MLOps prototype focused on demonstrating automated model lifecycle management.

The A/B experiment uses offline replay of held-out dataset records rather than live customer traffic.

The current implementation uses SQLite and Airflow's SequentialExecutor for simplicity. A larger production deployment would require a more scalable infrastructure.

Potential improvements include:

- Multivariate drift detection.
- Continuous model performance monitoring.
- PostgreSQL-backed service metadata.
- Model latency optimization.
- Automated rollback mechanisms.
- Migration to MLflow model aliases.

## References

- [Apache Airflow](https://airflow.apache.org/docs/apache-airflow/2.10.5/)
- [PyCaret](https://pycaret.gitbook.io/docs/)
- [MLflow](https://mlflow.org/docs/2.17.2/)
- [Flask](https://flask.palletsprojects.com/)
- [LightGBM](https://lightgbm.readthedocs.io/)
- [UCI Adult Income Dataset](https://archive.ics.uci.edu/dataset/2/adult)

## Author

**Ahmed Elawady**

[GitHub Profile](https://github.com/AhmedElawady74)
