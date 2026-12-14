from pathlib import Path

import pandas as pd
import pytest
from scipy import stats

from scripts.plot_analysis_logs import collect_results as collect_summary_results
from scripts.plot_analysis_logs import plot_results as plot_summary_results
from scripts.plot_analysis_logs_ensembles import collect_results as collect_ensemble_results
from scripts.plot_analysis_logs_ensembles import plot_results as plot_ensemble_results
from scripts.statistical_comparison import (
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


def test_comparison_uses_independent_seed_observations_and_holm_adjustment():
    results = _seeded_results()
    results["seed"] = results["run"] + "_" + results["seed"]

    comparison = analyze_metric_section(results, "R2", "OVERALL")

    assert comparison.best_method == "best"
    assert comparison.omnibus_name == "Kruskal-Wallis"
    assert comparison.omnibus_p is not None
    assert comparison.omnibus_p < 0.05
    assert comparison.n_observations == 24
    tested_effects = [effect for effect in comparison.effects if effect.adjusted_p is not None]
    assert len(tested_effects) == 2
    assert all(
        effect.adjusted_p is not None and effect.adjusted_p < 0.05
        for effect in tested_effects
    )
    assert all(effect.n == 8 for effect in tested_effects)
    assert all(effect.mean is not None for effect in tested_effects)
    assert all(
        effect.mean is not None
        and effect.ci_lower is not None
        and effect.ci_upper is not None
        and effect.ci_lower <= effect.mean <= effect.ci_upper
        for effect in tested_effects
    )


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


def test_effect_confidence_intervals_use_each_methods_sample_variance():
    results = pd.DataFrame(
        [
            {"seed": "a", "run": "lower", "section": "OVERALL", "R2": 1.0},
            {"seed": "b", "run": "lower", "section": "OVERALL", "R2": 2.0},
            {"seed": "c", "run": "lower", "section": "OVERALL", "R2": 3.0},
            {"seed": "x", "run": "best", "section": "OVERALL", "R2": 3.0},
            {"seed": "y", "run": "best", "section": "OVERALL", "R2": 5.0},
            {"seed": "z", "run": "best", "section": "OVERALL", "R2": 7.0},
        ]
    )

    comparison = analyze_metric_section(results, "R2", "OVERALL")
    effect = next(item for item in comparison.effects if item.method == "lower")
    expected_mean = 2.0
    margin = stats.t.ppf(0.975, 2) / 3**0.5

    assert effect.mean == pytest.approx(expected_mean)
    assert effect.ci_lower == pytest.approx(expected_mean - margin)
    assert effect.ci_upper == pytest.approx(expected_mean + margin)

    best_effect = next(item for item in comparison.effects if item.method == "best")
    best_margin = stats.t.ppf(0.975, 2) * (4 / 3) ** 0.5
    assert best_effect.mean == pytest.approx(5.0)
    assert best_effect.ci_lower == pytest.approx(5.0 - best_margin)
    assert best_effect.ci_upper == pytest.approx(5.0 + best_margin)


def test_dunn_pairwise_tests_apply_holm_across_all_method_pairs():
    rows = []
    for method, values in (
        ("low", (1.0, 2.0, 3.0)),
        ("middle", (4.0, 5.0, 6.0)),
        ("best", (7.0, 8.0, 9.0)),
    ):
        rows.extend(
            {
                "seed": f"{method}_{index}",
                "run": method,
                "section": "OVERALL",
                "R2": value,
            }
            for index, value in enumerate(values)
        )

    comparison = analyze_metric_section(pd.DataFrame(rows), "R2", "OVERALL")
    adjusted_p = {
        effect.method: effect.adjusted_p
        for effect in comparison.effects
        if effect.adjusted_p is not None
    }
    near_raw_p = 2 * stats.norm.sf(3 / 5**0.5)
    far_raw_p = 2 * stats.norm.sf(6 / 5**0.5)

    assert adjusted_p["low"] == pytest.approx(3 * far_raw_p)
    assert adjusted_p["middle"] == pytest.approx(2 * near_raw_p)


def test_kruskal_dunn_returns_no_difference_for_identical_groups():
    rows = []
    for seed, score in (("seed_1", 0.4), ("seed_2", 0.6), ("seed_3", 0.5)):
        for method in ("a", "b", "c"):
            rows.append(
                {"seed": seed, "run": method, "section": "OVERALL", "R2": score}
            )

    comparison = analyze_metric_section(pd.DataFrame(rows), "R2", "OVERALL")

    assert comparison.omnibus_name == "Kruskal-Wallis"
    assert comparison.omnibus_p == pytest.approx(1.0)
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
