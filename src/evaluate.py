"""Join Flask predictions to held-out labels, then decide the registry stage."""

import argparse
import html
import json
import math
from io import BytesIO

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2_contingency, fisher_exact
from scipy.stats.contingency import expected_freq
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

from src.config import MODEL_NAME
from src.registry import client, stage_version
from src.serving import database, prediction_log, report_path, truth_log, write_report


METRICS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC"}


def load_report(filename, run_key):
    return json.loads(report_path(filename, run_key).read_text(encoding="utf-8"))


def joined_predictions(manifest):
    experiment_id = manifest["experiment_id"]
    log_path = prediction_log(experiment_id)
    if not log_path.is_file():
        raise FileNotFoundError(log_path)
    with database(log_path) as connection:
        predictions = pd.read_sql_query(
            """SELECT request_id, group_name AS 'group', model_version, prediction,
                      positive_probability, latency_ms FROM predictions WHERE experiment_id = ?""",
            connection,
            params=(experiment_id,),
        )
    labels = pd.read_csv(truth_log(experiment_id))
    joined = predictions.merge(labels, on="request_id", how="inner", validate="one_to_one")
    if len(predictions) != len(labels) or len(joined) != manifest["n"] or len(joined) != len(labels):
        raise RuntimeError("The formal replay log does not match the held-out labels one-to-one")
    return joined.sort_values("request_id")


def group_metrics(rows, model_version):
    actual = rows["ground_truth"]
    prediction = rows["prediction"]
    probability = rows["positive_probability"]
    if rows.empty or set(rows["model_version"]) != {model_version}:
        raise ValueError("Every A/B group must contain a single exact model version")
    if set(actual) != {0, 1} or not set(prediction) <= {0, 1} or not probability.between(0, 1).all():
        raise ValueError("A/B metrics require both true classes, binary predictions and valid probabilities")
    return {
        "n": len(rows),
        "model_version": model_version,
        "correct": int(actual.eq(prediction).sum()),
        "accuracy": float(accuracy_score(actual, prediction)),
        "precision": float(precision_score(actual, prediction, zero_division=0)),
        "recall": float(recall_score(actual, prediction)),
        "f1": float(f1_score(actual, prediction)),
        "roc_auc": float(roc_auc_score(actual, probability)),
        "confusion_matrix": confusion_matrix(actual, prediction, labels=[0, 1]).tolist(),
        "mean_latency_ms": float(rows["latency_ms"].mean()),
    }


def accuracy_significance(a, b, alpha):
    table = [[arm["correct"], arm["n"] - arm["correct"]] for arm in (a, b)]
    expected = expected_freq(table)
    if (expected >= 5).all():
        result = chi2_contingency(table, correction=False)
        test = "chi-square"
    else:
        result = fisher_exact(table, alternative="two-sided")
        test = "fisher_exact"
    return {
        "test": test,
        "alpha": alpha,
        "p_value": float(result.pvalue),
        "statistic": float(result.statistic) if math.isfinite(result.statistic) else None,
        "significant": bool(result.pvalue < alpha),
        "table": table,
        "columns": ["correct", "incorrect"],
        "rows": ["A", "B"],
        "expected_counts": expected.tolist(),
    }


def accuracy_difference_interval(a, b):
    a_ci = binomtest(a["correct"], a["n"]).proportion_ci(method="wilson")
    b_ci = binomtest(b["correct"], b["n"]).proportion_ci(method="wilson")
    p_a, p_b = a["accuracy"], b["accuracy"]
    difference = p_b - p_a
    return {
        "method": "Newcombe-Wilson",
        "low": difference - math.hypot(p_b - b_ci.low, a_ci.high - p_a),
        "high": difference + math.hypot(b_ci.high - p_b, p_a - a_ci.low),
    }


def promotion_rule(groups, significance, validation_passed, criteria):
    a, b = groups["A"], groups["B"]
    reasons = []
    if not validation_passed:
        reasons.append("candidate_validation_failed")
    if b["accuracy"] <= a["accuracy"]:
        reasons.append("accuracy_not_higher")
    if significance["p_value"] >= criteria["alpha"]:
        reasons.append("accuracy_difference_not_significant")
    for metric in ("f1", "recall"):
        if b[metric] + criteria[f"max_{metric}_drop"] + 1e-12 < a[metric]:
            reasons.append(f"{metric}_drop_exceeds_tolerance")
    return {"promote": not reasons, "reasons": reasons, "criteria": criteria}


def calculate_results(rows, manifest):
    if len(rows) != manifest["n"] or not rows["request_id"].is_unique or set(rows["group"]) != {"A", "B"}:
        raise ValueError("The joined replay must contain the expected unique requests and both groups")
    groups = {arm: group_metrics(rows[rows["group"] == arm], version) for arm, version in manifest["model_versions"].items()}
    a, b = groups["A"], groups["B"]
    criteria = manifest["promotion_criteria"]
    significance = accuracy_significance(a, b, criteria["alpha"])
    return {
        "experiment_id": manifest["experiment_id"],
        "n": len(rows),
        "traffic": manifest["traffic"],
        "candidate_validation_passed": manifest["candidate_validation_passed"],
        "groups": groups,
        "accuracy_difference_b_minus_a": b["accuracy"] - a["accuracy"],
        "accuracy_difference_ci95": accuracy_difference_interval(a, b),
        "significance": significance,
        "promotion": promotion_rule(groups, significance, manifest["candidate_validation_passed"], criteria),
    }


def comparison_chart(results):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 4), layout="constrained")
    axis = figure.subplots()
    x = np.arange(len(METRICS))
    for arm, offset, color in [("A", -0.18, "#285381"), ("B", 0.18, "#2F857A")]:
        group = results["groups"][arm]
        bars = axis.bar(x + offset, [group[key] for key in METRICS], width=0.36, color=color,
                        label=f"{arm} · версия {group['model_version']}")
        axis.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
    axis.set_xticks(x, list(METRICS.values()))
    axis.set_ylim(0, 1.04)
    axis.grid(axis="y", alpha=0.2)
    axis.set_axisbelow(True)
    axis.set_title("Качество на отложенных запросах Flask A/B")
    axis.legend(loc="lower center", ncols=2)
    output = BytesIO()
    figure.savefig(output, format="png", dpi=150)
    return output.getvalue()


def comparison_html(results):
    group_rows = ""
    for name, group in results["groups"].items():
        cells = "".join(f"<td>{group[key]:.4f}</td>" for key in METRICS)
        group_rows += f"<tr><th>{name}</th><td>{group['model_version']}</td><td>{group['n']}</td>{cells}</tr>"
    headers = "".join(f"<th>{label}</th>" for label in METRICS.values())
    ci = results["accuracy_difference_ci95"]
    statistic = results["significance"]
    decision = "Перевести B в Production" if results["promotion"]["promote"] else "Оставить A в Production"
    return f"""<!doctype html>
<html lang="ru"><meta charset="utf-8"><title>Adult Income · Результаты A/B</title>
<style>
body{{font:17px system-ui;color:#17233a;background:#edf2f7;max-width:1020px;margin:4vh auto;padding:0 20px}}
main{{background:white;border:1px solid #d5dfeb;border-radius:12px;padding:20px 30px}}
table{{width:100%;border-collapse:collapse;text-align:right}}th,td{{padding:8px 10px;border-bottom:1px solid #e3eaf3}}
img{{display:block;width:100%;max-width:820px;height:auto;margin:auto}}
</style>
<main><h1>Результаты A/B-теста Adult Income</h1><p>Эксперимент <code>{html.escape(results['experiment_id'])}</code></p>
<table><thead><tr><th>Группа</th><th>Версия</th><th>Запросы</th>{headers}</tr></thead><tbody>{group_rows}</tbody></table>
<p>Δ Accuracy (B − A) {results['accuracy_difference_b_minus_a']:+.4f} · 95% ДИ [{ci['low']:+.4f}; {ci['high']:+.4f}]</p>
<p>Критерий {statistic['test']} · p = {statistic['p_value']:.6g} · α = {statistic['alpha']}</p>
<p><strong>{decision}</strong></p><img src="ab_comparison.png" alt="Сравнение метрик A и B"></main></html>"""


def analyze_ab_results(run_key=None):
    manifest = load_report("ab_manifest.json", run_key)
    rows = joined_predictions(manifest)
    results = calculate_results(rows, manifest)
    summary = pd.DataFrame.from_dict(results["groups"], orient="index").rename_axis("group")
    write_report("ab_predictions.csv", rows.to_csv(index=False), run_key)
    write_report("ab_comparison.csv", summary.to_csv(), run_key)
    write_report("ab_comparison.png", comparison_chart(results), run_key)
    write_report("ab_comparison.html", comparison_html(results), run_key)
    write_report("ab_results.json", results, run_key)
    return results


def promote_or_keep_production(run_key=None):
    results = load_report("ab_results.json", run_key)
    manifest = load_report("ab_manifest.json", run_key)
    versions = {arm: metrics["model_version"] for arm, metrics in results["groups"].items()}
    if results["experiment_id"] != manifest["experiment_id"] or versions != manifest["model_versions"]:
        raise RuntimeError("The A/B results do not match the frozen replay manifest")
    existing = report_path("promotion_decision.json", run_key)
    if existing.exists():
        previous = load_report("promotion_decision.json", run_key)
        if previous["experiment_id"] == results["experiment_id"]:
            return previous

    rule = promotion_rule(results["groups"], results["significance"], manifest["candidate_validation_passed"],
                          manifest["promotion_criteria"])
    if rule != results["promotion"]:
        raise RuntimeError("The A/B decision does not match the frozen promotion criteria")
    registry = client()
    models = {arm: registry.get_model_version(MODEL_NAME, str(version)) for arm, version in versions.items()}
    if rule["promote"] and str(models["B"].tags.get("validation_passed", "")).lower() != "true":
        raise RuntimeError("The live candidate no longer has a passing validation tag")
    desired = {"A": "Archived", "B": "Production"} if rule["promote"] else {"A": "Production", "B": "Archived"}
    current = {arm: model.current_stage for arm, model in models.items()}
    if current != desired:
        if current != {"A": "Production", "B": "Staging"} or stage_version("Production") != versions["A"]:
            raise RuntimeError(f"Registry stages changed after the replay: {current}")
        registry.transition_model_version_stage(
            name=MODEL_NAME, version=str(versions["B"]), stage=desired["B"], archive_existing_versions=rule["promote"],
        )
        current = {arm: registry.get_model_version(MODEL_NAME, str(version)).current_stage for arm, version in versions.items()}
        if current != desired:
            raise RuntimeError(f"Unexpected registry stages after the decision: {current}")

    decision = {
        "experiment_id": results["experiment_id"],
        "action": "promoted_candidate" if rule["promote"] else "kept_production",
        "model_versions": versions,
        "final_stages": current,
        "training_run_ids": {arm: model.run_id for arm, model in models.items()},
        **rule,
    }
    write_report("promotion_decision.json", decision, run_key)
    return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("analyze", "decide", "recalculate"))
    parser.add_argument("--run-key")
    parser.add_argument("--predictions", help="Joined CSV input for recalculate")
    args = parser.parse_args()
    if args.action == "analyze":
        result = analyze_ab_results(args.run_key)
    elif args.action == "decide":
        result = promote_or_keep_production(args.run_key)
    else:
        path = args.predictions or report_path("ab_predictions.csv", args.run_key)
        manifest = load_report("ab_manifest.json", args.run_key)
        result = calculate_results(pd.read_csv(path), manifest)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
