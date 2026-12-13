#!/usr/bin/env python3
"""Plot seeded metric summaries and matched-seed statistical comparisons."""
# python scripts/plot_seed_experiments.py ../data/results_seed_experiment

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import pandas as pd

if __package__:
    from .statistical_comparison import plot_statistical_comparison, seed_from_path
else:
    from statistical_comparison import plot_statistical_comparison, seed_from_path


METRICS = ("R2", "Spearman")
SECTION_ORDER = ("OVERALL", "OOD_CLUSTER_99", "OOD_CLUSTER_80", "OOD_CLUSTER_60", "OOD_CLUSTER_40")
SUMMARY_PATTERN = re.compile(
    r"^(?P<metric>R2|Spearman)\s*:\s*"
    r"(?P<value>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
)


def parse_analysis_log(log_path: Path) -> Dict[str, Dict[str, float]]:
    """Read metric values from one analysis log."""
    results: Dict[str, Dict[str, float]] = {}
    section: Optional[str] = None

    for line in log_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.endswith(":") and stripped[:-1] in SECTION_ORDER:
            section = stripped[:-1]
            results[section] = {}
            continue

        match = SUMMARY_PATTERN.match(stripped)
        if match and section is not None:
            results[section][match.group("metric")] = float(match.group("value"))

    missing = [
        f"{section}/{metric}"
        for section in results
        for metric in METRICS
        if metric not in results[section]
    ]
    if missing:
        raise ValueError(f"missing values: {', '.join(missing)}")
    if not results:
        raise ValueError("no metric sections found")
    return results


def collect_results(run_dir: Path) -> pd.DataFrame:
    """Collect all analysis logs below *run_dir*, including their seed labels."""
    log_paths = sorted(run_dir.rglob("analysis.log"))
    if not log_paths:
        raise FileNotFoundError(f"No analysis.log files found below {run_dir}")

    rows: List[Dict[str, object]] = []
    for log_path in log_paths:
        try:
            parsed = parse_analysis_log(log_path)
        except (OSError, UnicodeError, ValueError) as error:
            raise ValueError(f"Could not parse {log_path}: {error}") from error

        run_name = log_path.parent.parent.name
        seed = seed_from_path(log_path)
        for section, metrics in parsed.items():
            rows.append({"seed": seed, "run": run_name, "section": section, **metrics})

    return pd.DataFrame(rows)


def summarize_results(results: pd.DataFrame, metric: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return per-experiment means and standard deviations across seed runs."""
    grouped = results.groupby(["run", "section"], sort=False)[metric]
    means = grouped.mean().unstack("section")
    standard_deviations = grouped.std(ddof=0).unstack("section")
    return means, standard_deviations


def plot_results(results: pd.DataFrame, output_path: Path) -> None:
    """Create and save grouped bars with standard-deviation error bars."""
    runs = list(results["run"].drop_duplicates())
    sections = [section for section in SECTION_ORDER if section in set(results["section"])]
    figure, axes = plt.subplots(len(METRICS), 1, figsize=(max(10, len(runs) * 1.5), 12), sharex=True)

    for axis, metric in zip(axes, METRICS):
        means, standard_deviations = summarize_results(results, metric)
        plot_data = means.reindex(index=runs, columns=sections)
        error_data = standard_deviations.reindex(index=runs, columns=sections)
        plot_data.plot.bar(
            ax=axis,
            width=0.85,
            legend=False,
            yerr=error_data,
            error_kw={"capsize": 3},
        )
        axis.set_ylabel(f"{metric} (mean +/- SD)")
        axis.grid(axis="y", alpha=0.25)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    axes[0].legend(title="OOD cluster", loc="best", frameon=False)
    axes[-1].set_xlabel("Sampler")
    axes[-1].set_xticklabels([re.compile(r"^[0-9]:").sub("", run) for run in runs], rotation=360)
    # axes[-1].tick_params(axis="x", rotation=90)
    # figure.suptitle("CatPred analysis.log comparison", fontsize=14, fontweight="bold")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    default_run_dir = Path(__file__).resolve().parents[2] / "data" / "results_seed_experiment"
    parser = argparse.ArgumentParser(
        description=(
            "Plot mean metrics with standard-deviation bars and matched-seed statistical "
            "comparisons."
        )
    )
    parser.add_argument(
        "run_dir",
        nargs="?",
        type=Path,
        default=default_run_dir,
        help=f"Directory containing seed subdirectories (default: {default_run_dir})",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help=(
            "Performance plot path; a statistical comparison plot is saved alongside it "
            "(default: <run_dir>/seed_experiment_comparison.png)"
        ),
    )
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    output_path = (args.output or run_dir / "seed_experiment_comparison.png").resolve()
    results = collect_results(run_dir)
    plot_results(results, output_path)
    statistics_path = output_path.with_name(
        f"{output_path.stem}_statistical_comparison{output_path.suffix}"
    )
    plot_statistical_comparison(results, statistics_path, METRICS, SECTION_ORDER)
    seed_count = results["seed"].nunique()
    seed_summary = f" across {seed_count} seeds" if seed_count else ""
    print(
        f"Plotted {results['run'].nunique()} experiments{seed_summary} "
        f"from {len(results)} summaries."
    )
    print(f"Saved figure to {output_path}")
    print(f"Saved statistical comparison to {statistics_path}")


if __name__ == "__main__":
    main()
