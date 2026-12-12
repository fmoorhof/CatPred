import math
from pathlib import Path

import pytest

from scripts.plot_analysis_logs_ensembles import collect_results, plot_results


def test_plot_uses_ensemble_member_variability_for_overall_metrics(tmp_path):
    run_dir = tmp_path / "sampler"
    logs_dir = run_dir / "logs"
    checkpoints_dir = run_dir / "checkpoints"
    logs_dir.mkdir(parents=True)
    checkpoints_dir.mkdir()
    (logs_dir / "analysis.log").write_text(
        "OVERALL:\nR2: 0.55 ± nan\nSpearman: 0.70 ± nan\n"
        "OOD_CLUSTER_99:\nR2: 0.40 ± nan\nSpearman: 0.60 ± nan\n",
        encoding="utf-8",
    )
    (checkpoints_dir / "quiet.log").write_text(
        "Fold 0\n"
        "Model 0 test r2 = 0.1\nModel 0 test spearman = 0.6\n"
        "Model 1 test r2 = 0.2\nModel 1 test spearman = 0.7\n"
        "Model 2 test r2 = 0.3\nModel 2 test spearman = 0.8\n",
        encoding="utf-8",
    )

    results = collect_results(tmp_path)
    overall = results.loc[results["section"] == "OVERALL"].iloc[0]
    ood = results.loc[results["section"] == "OOD_CLUSTER_99"].iloc[0]

    assert overall["R2_std"] == pytest.approx(math.sqrt(2 / 300))
    assert overall["Spearman_std"] == pytest.approx(math.sqrt(2 / 300))
    assert math.isnan(ood["R2_std"])

    plot_results(results, tmp_path / "plot.png")
    assert (tmp_path / "plot.png").is_file()
