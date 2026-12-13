from pathlib import Path

import pandas as pd
import pytest

from scripts.plot_analysis_logs import collect_results as collect_summary_results
from scripts.plot_analysis_logs import plot_results as plot_summary_results
from scripts.plot_analysis_logs_ensembles import collect_results as collect_ensemble_results
from scripts.plot_analysis_logs_ensembles import plot_results as plot_ensemble_results
from scripts.statistical_comparison import (
    _paired_wilcoxon,
    analyze_metric_section,
    plot_statistical_comparison,
)


def _seeded_results() -> pd.DataFrame:
    rows = []
    for seed in range(8):
        rows.extend(
            [
                {"seed": f"seed_{seed}", "run": "best", "section": "OVERALL", "R2": 0.9 + seed * 0.001},
                {"seed": f"seed_{seed}", "run": "middle", "section": "OVERALL", "R2": 0.5 + seed * 0.002},
                {"seed": f"seed_{seed}", "run": "low", "section": "OVERALL", "R2": 0.2 + seed * 0.003},
            ]
        )
    return pd.DataFrame(rows)


def _write_analysis_log(path: Path, r2: float, spearman: float) -> None:
    path.parent.mkdir(parents=True)
    path.write_text(
        "OVERALL:\n"
        f"R2: {r2}\n"
        f"Spearman: {spearman}\n"
        "R2 ensemble member SD: 0.1\n"
        "Spearman ensemble member SD: 0.1\n",
        encoding="utf-8",
    )


def test_comparison_uses_matched_seeds_and_holm_adjustment():
    comparison = analyze_metric_section(_seeded_results(), "R2", "OVERALL")

    assert comparison.best_method == "best"
    assert comparison.omnibus_name == "Friedman"
    assert comparison.omnibus_p is not None
    assert comparison.omnibus_p < 0.05
    tested_effects = [effect for effect in comparison.effects if effect.adjusted_p is not None]
    assert len(tested_effects) == 2
    assert all(effect.adjusted_p == pytest.approx(0.0234375) for effect in tested_effects)
    assert all(
        effect.adjusted_p is not None and effect.adjusted_p < 0.05
        for effect in tested_effects
    )
    assert all(effect.n == 8 for effect in tested_effects)


def test_comparison_declines_inference_without_seed_replicates(tmp_path):
    results = _seeded_results().drop(columns="seed")
    comparison = analyze_metric_section(results, "R2", "OVERALL")

    assert comparison.best_method is None
    assert comparison.message is not None and "seed" in comparison.message
    output_path = tmp_path / "no_seed.png"
    plot_statistical_comparison(
        results, output_path, metrics=("R2",), section_order=("OVERALL",)
    )
    assert output_path.is_file()


def test_exact_paired_wilcoxon_is_symmetric():
    left = pd.Series([1.0, 2.0, 3.0, 4.0]).to_numpy()
    right = pd.Series([0.0, 0.0, 0.0, 0.0]).to_numpy()

    assert _paired_wilcoxon(left, right) == pytest.approx(0.125)
    assert _paired_wilcoxon(right, left) == pytest.approx(0.125)


def test_friedman_returns_no_difference_when_every_seed_is_tied():
    rows = []
    for seed, score in (("seed_1", 0.4), ("seed_2", 0.6), ("seed_3", 0.5)):
        for method in ("a", "b", "c"):
            rows.append(
                {"seed": seed, "run": method, "section": "OVERALL", "R2": score}
            )

    comparison = analyze_metric_section(pd.DataFrame(rows), "R2", "OVERALL")

    assert comparison.omnibus_p == 1.0
    assert all(
        effect.adjusted_p == 1.0
        for effect in comparison.effects
        if effect.adjusted_p is not None
    )


@pytest.mark.parametrize(
    ("collector", "plotter"),
    [
        (collect_summary_results, plot_summary_results),
        (collect_ensemble_results, plot_ensemble_results),
    ],
)
def test_log_collectors_plot_repeated_seed_runs(tmp_path, collector, plotter):
    for seed, offset in (("seed_1", 0.0), ("seed_2", 0.02)):
        for sampler, base_score in (("sampler_a", 0.8), ("sampler_b", 0.5)):
            _write_analysis_log(
                tmp_path / seed / sampler / "logs" / "analysis.log",
                base_score + offset,
                base_score - 0.1 + offset,
            )

    results = collector(tmp_path)

    assert set(results["seed"]) == {"seed_1", "seed_2"}
    performance_path = tmp_path / "performance.png"
    statistics_path = tmp_path / "statistics.png"
    plotter(results, performance_path)
    plot_statistical_comparison(
        results, statistics_path, ("R2", "Spearman"), ("OVERALL",)
    )
    assert performance_path.is_file()
    assert statistics_path.is_file()


def test_statistical_plot_is_saved_for_seeded_results(tmp_path):
    output_path = tmp_path / "statistics.png"

    plot_statistical_comparison(
        _seeded_results(),
        output_path,
        metrics=("R2",),
        section_order=("OVERALL",),
    )

    assert output_path.is_file()
