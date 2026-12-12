from pathlib import Path

import pytest

from scripts.plot_seed_experiments import collect_results, summarize_results


def _write_analysis_log(path: Path, r2: float, spearman: float) -> None:
    path.parent.mkdir(parents=True)
    path.write_text(
        f"OVERALL:\nR2: {r2}\nSpearman: {spearman}\n",
        encoding="utf-8",
    )


def test_seed_results_are_summarized_with_standard_deviation(tmp_path):
    _write_analysis_log(
        tmp_path / "seed_42" / "mmseqs2" / "logs" / "analysis.log",
        r2=0.4,
        spearman=0.6,
    )
    _write_analysis_log(
        tmp_path / "seed_43" / "mmseqs2" / "logs" / "analysis.log",
        r2=0.6,
        spearman=0.8,
    )

    results = collect_results(tmp_path)
    means, standard_deviations = summarize_results(results, "R2")

    assert set(results["seed"]) == {"seed_42", "seed_43"}
    assert means.loc["mmseqs2", "OVERALL"] == pytest.approx(0.5)
    assert standard_deviations.loc["mmseqs2", "OVERALL"] == pytest.approx(0.1)
