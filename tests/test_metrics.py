import numpy as np

from catpred.train.evaluate import evaluate_predictions
from catpred.utils import multitask_mean
from scripts.analyze_reproduce import compute_metrics, compute_p1mag


def test_spearman_is_available_for_regression_evaluation():
    targets = [[1.0], [2.0], [3.0], [4.0]]
    preds = [[1.0], [4.0], [9.0], [16.0]]

    results = evaluate_predictions(
        preds=preds,
        targets=targets,
        num_tasks=1,
        metrics=["r2", "spearman"],
        dataset_type="regression",
    )

    assert results["spearman"] == [1.0]
    assert results["r2"][0] < 1.0
    assert multitask_mean(results["spearman"], metric="spearman") == 1.0


def test_final_analysis_reports_only_r2_and_spearman():
    targets = [1.0, 2.0, 3.0, 4.0]
    preds = [1.0, 4.0, 9.0, 16.0]

    assert set(compute_metrics(targets, preds)) == {"R2", "Spearman"}
    assert compute_p1mag(np.array(targets), np.array(preds)) == 25.0
