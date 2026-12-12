import io
import math
from contextlib import redirect_stdout

import pandas as pd
import pytest

from scripts.analyze_reproduce import calculate_stats, print_results, process_file
from scripts.plot_analysis_logs_ensembles import collect_results, plot_results


def test_ood_ensemble_member_variability_is_logged_and_plotted(tmp_path):
    train = pd.DataFrame(
        {
            f"sequence_{level}cluster": ["known"]
            for level in (99, 80, 60, 40)
        }
    )
    test = pd.DataFrame(
        {
            "sequence": ["s1", "s2", "s3", "s4"],
            "reactant_smiles": ["m1", "m2", "m3", "m4"],
            "log10kcat_max": [0.0, 1.0, 2.0, 3.0],
            **{
                f"sequence_{level}cluster": ["known", "ood-a", "ood-b", "known"]
                for level in (99, 80, 60, 40)
            },
        }
    )
    predictions = pd.DataFrame(
        {
            "sequence": test["sequence"],
            "reactant_smiles": test["reactant_smiles"],
            "log10kcat_max": [0.0, 0.8, 2.2, 3.0],
            "log10kcat_max_model_0": [0.0, 1.1, 1.9, 3.0],
            "log10kcat_max_model_1": [0.0, 0.5, 2.5, 3.0],
        }
    )
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"
    predictions_path = tmp_path / "predictions.csv"
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)
    predictions.to_csv(predictions_path, index=False)

    run_result = process_file(
        train_path,
        test_path,
        predictions_path,
        "log10kcat_max",
    )
    stats = calculate_stats([run_result])
    expected_ood_r2_std = pd.Series(
        run_result["ood_cluster_99"]["ensemble_member_metrics"]["R2"]
    ).std(ddof=0)
    assert stats["ood_cluster_99"]["R2"]["ensemble_member_std"] == pytest.approx(
        expected_ood_r2_std
    )

    run_dir = tmp_path / "sampler"
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True)
    analysis_log = logs_dir / "analysis.log"
    with analysis_log.open("w", encoding="utf-8") as log_file, redirect_stdout(log_file):
        print_results(stats)

    collected = collect_results(tmp_path)
    ood_row = collected.loc[collected["section"] == "OOD_CLUSTER_99"].iloc[0]
    assert ood_row["R2_std"] == pytest.approx(expected_ood_r2_std)
    assert math.isfinite(ood_row["Spearman_std"])

    output_path = tmp_path / "ensemble_plot.png"
    plot_results(collected, output_path)
    assert output_path.is_file()
