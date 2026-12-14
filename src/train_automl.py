"""Compare four classifiers with PyCaret and log the serving pipeline to MLflow."""

from importlib.metadata import version

import mlflow
from mlflow.models import infer_signature

from src.config import MODELS_DIR, SEED
from src.data import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET, read_split
from src.registry import AUTOML_EXPERIMENT, client, set_tracking


ALGORITHMS = ["lr", "dt", "rf", "lightgbm"]
FOLDS = 3


def train_candidate(scenario, data_fingerprint, run_folder):
    from pycaret.classification import ClassificationExperiment

    set_tracking()
    rows = read_split(scenario)
    tags = {"pipeline_run_key": run_folder.name, "data_fingerprint": data_fingerprint}
    experiment = ClassificationExperiment()
    experiment.setup(
        data=rows[[*FEATURES, TARGET]], target=TARGET, index=False,
        numeric_features=NUMERIC_FEATURES, categorical_features=CATEGORICAL_FEATURES,
        train_size=0.70, session_id=SEED, fold_strategy="stratifiedkfold", fold=FOLDS, fold_shuffle=True,
        max_encoding_ohe=50, normalize=True, n_jobs=1, html=False, verbose=False,
        system_log=str(run_folder / "pycaret.log"), memory=False,
        log_experiment=True, experiment_name=AUTOML_EXPERIMENT, experiment_custom_tags=tags,
    )
    init_run_id = mlflow.active_run().info.run_id
    best_model = experiment.compare_models(
        include=ALGORITHMS, sort="F1", round=6, errors="raise", experiment_custom_tags=tags, verbose=False
    )
    leaderboard = experiment.pull().rename_axis("algorithm").reset_index()
    if set(leaderboard["algorithm"]) != set(ALGORITHMS):
        raise RuntimeError(f"PyCaret did not complete all comparisons: {leaderboard['algorithm'].tolist()}")
    leaderboard.to_csv(run_folder / "leaderboard.csv", index=False)

    # Refit the CV winner on all shifted training rows, including PyCaret's internal holdout.
    final_pipeline = experiment.finalize_model(best_model)
    models_folder = MODELS_DIR / run_folder.name
    models_folder.mkdir(parents=True, exist_ok=True)
    pipeline, saved_path = experiment.save_model(final_pipeline, str(models_folder / "best_model"), verbose=False)
    if mlflow.active_run():
        mlflow.end_run()

    tracking = client()
    experiment_id = tracking.get_experiment_by_name(AUTOML_EXPERIMENT).experiment_id
    comparison_runs = tracking.search_runs(
        [experiment_id],
        f"tags.`mlflow.parentRunId` = '{init_run_id}' AND tags.Source = 'compare_models'",
    )
    run_summaries = [
        {"run_id": run.info.run_id, "name": run.info.run_name, "status": run.info.status}
        for run in comparison_runs if run.info.status == "FINISHED" and run.data.metrics and run.data.params
    ]
    if len(run_summaries) != len(ALGORITHMS):
        raise RuntimeError(f"Expected {len(ALGORITHMS)} logged PyCaret model runs: {run_summaries}")

    winner = leaderboard.iloc[0]
    with mlflow.start_run(experiment_id=experiment_id, run_name="Candidate serving pipeline", tags=tags) as run:
        mlflow.log_params(best_model.get_params())
        mlflow.log_params({
            "best_algorithm": winner["algorithm"], "selection_metric": "F1",
            "training_rows": len(rows), "folds": FOLDS, "seed": SEED,
        })
        mlflow.log_metrics({
            "cv_accuracy": float(winner["Accuracy"]), "cv_roc_auc": float(winner["AUC"]),
            "cv_recall": float(winner["Recall"]), "cv_precision": float(winner["Prec."]),
            "cv_f1": float(winner["F1"]),
        })
        mlflow.log_artifact(str(run_folder / "leaderboard.csv"))
        prediction_example = rows[FEATURES].head(5)
        mlflow.sklearn.log_model(
            pipeline, "model", signature=infer_signature(prediction_example, pipeline.predict(prediction_example)),
            pip_requirements=[
                f"{name}=={version(name)}" for name in (
                    "mlflow", "pycaret", "scikit-learn", "pandas", "numpy", "scipy", "joblib", "cloudpickle",
                    "category-encoders", "lightgbm",
                )
            ],
        )

    return {
        "best_algorithm": winner["algorithm"],
        "best_model": winner["Model"],
        "best_model_path": saved_path,
        "training_run_id": run.info.run_id,
        "experiment_id": experiment_id,
        "setup_run_id": init_run_id,
        "comparison_runs": run_summaries,
        "folds": FOLDS,
        "training_rows": len(rows),
        "fingerprint": data_fingerprint,
        "leaderboard": leaderboard.to_dict(orient="records"),
    }
