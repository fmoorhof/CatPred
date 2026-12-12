#!/usr/bin/env python3
"""Plot ensemble summaries with member standard deviations from analysis.log."""
# python scripts/plot_analysis_logs_ensembles.py ../data/results

from __future__ import annotations

import argparse
import math
import re
import statistics
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import pandas as pd


METRICS = ("R2", "Spearman")
SECTION_ORDER = ("OVERALL", "OOD_CLUSTER_99", "OOD_CLUSTER_80", "OOD_CLUSTER_60", "OOD_CLUSTER_40")
SUMMARY_PATTERN = re.compile(
    r"^(?P<metric>R2|Spearman)\s*:\s*"
    r"(?P<value>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
)
MEMBER_STD_PATTERN = re.compile(
    r"^(?P<metric>R2|Spearman)\s+ensemble member SD\s*:\s*"
    r"(?P<value>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
)
FOLD_PATTERN = re.compile(r"Fold\s+(?P<fold>\d+)", re.IGNORECASE)
MODEL_METRIC_PATTERN = re.compile(
    r"Model\s+(?P<model>\d+)\s+test\s+(?P<metric>R2|Spearman)\s*=\s*"
    r"(?P<value>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
    re.IGNORECASE,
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
            continue

        member_std_match = MEMBER_STD_PATTERN.match(stripped)
        if member_std_match and section is not None:
            metric = member_std_match.group("metric")
            results[section][f"{metric}_std"] = float(member_std_match.group("value"))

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


def parse_ensemble_model_metrics(log_path: Path) -> Dict[str, List[float]]:
    """Read each member's overall test metrics from a training quiet.log."""
    members: Dict[tuple[int, int], Dict[str, float]] = {}
    fold = 0

    for line in log_path.read_text(encoding="utf-8").splitlines():
        fold_match = FOLD_PATTERN.search(line)
        if fold_match:
            fold = int(fold_match.group("fold"))

        match = MODEL_METRIC_PATTERN.search(line)
        if match:
            metric = "R2" if match.group("metric").lower() == "r2" else "Spearman"
            members.setdefault((fold, int(match.group("model"))), {})[metric] = float(
                match.group("value")
            )

    if not members:
        raise ValueError("no per-model test metrics found")

    for member, metrics in members.items():
        missing = [metric for metric in METRICS if metric not in metrics]
        if missing:
            raise ValueError(f"model {member} is missing {', '.join(missing)}")
        if any(not math.isfinite(metrics[metric]) for metric in METRICS):
            raise ValueError(f"model {member} has a non-finite metric")

    return {
        metric: [model_metrics[metric] for model_metrics in members.values()]
        for metric in METRICS
    }


def collect_results(run_dir: Path) -> pd.DataFrame:
    """Collect ensemble summaries and member standard deviations by sampler."""
    log_paths = sorted(run_dir.rglob("analysis.log"))
    if not log_paths:
        raise FileNotFoundError(f"No analysis.log files found below {run_dir}")

    rows: List[Dict[str, object]] = []
    for log_path in log_paths:
        try:
            parsed = parse_analysis_log(log_path)
        except (OSError, UnicodeError, ValueError) as error:
            raise ValueError(f"Could not parse {log_path}: {error}") from error

        needs_quiet_fallback = any(
            f"{metric}_std" not in parsed.get("OVERALL", {}) for metric in METRICS
        )
        quiet_log = log_path.parent.parent / "checkpoints" / "quiet.log"
        model_metrics: Dict[str, List[float]] = {}
        if needs_quiet_fallback and quiet_log.is_file():
            try:
                model_metrics = parse_ensemble_model_metrics(quiet_log)
            except (OSError, UnicodeError, ValueError) as error:
                raise ValueError(f"Could not parse {quiet_log}: {error}") from error
        elif needs_quiet_fallback:
            warnings.warn(
                f"No ensemble quiet.log found for {log_path.parent.parent}; "
                "OVERALL error bars will be omitted.",
                stacklevel=2,
            )

        run_name = log_path.parent.parent.name
        for section, metrics in parsed.items():
            row: Dict[str, object] = {"run": run_name, "section": section, **metrics}
            for metric in METRICS:
                member_std = metrics.get(f"{metric}_std")
                if member_std is None and section == "OVERALL":
                    member_scores = model_metrics.get(metric, [])
                    member_std = (
                        statistics.pstdev(member_scores) if member_scores else float("nan")
                    )
                row[f"{metric}_std"] = (
                    member_std if member_std is not None else float("nan")
                )
            rows.append(row)

    return pd.DataFrame(rows)


def plot_results(results: pd.DataFrame, output_path: Path) -> None:
    """Create and save a grouped-bar comparison plot."""
    runs = list(results["run"].drop_duplicates())
    sections = [section for section in SECTION_ORDER if section in set(results["section"])]
    figure, axes = plt.subplots(len(METRICS), 1, figsize=(max(10, len(runs) * 1.5), 12), sharex=True)

    for axis, metric in zip(axes, METRICS):
        plot_data = results.pivot(index="run", columns="section", values=metric).reindex(
            index=runs, columns=sections
        )
        error_data = results.pivot(
            index="run", columns="section", values=f"{metric}_std"
        ).reindex(index=runs, columns=sections)
        plot_data.plot.bar(
            ax=axis,
            width=0.85,
            legend=False,
            yerr=error_data,
            error_kw={"capsize": 3},
        )
        axis.set_ylabel(f"{metric} (ensemble member SD)")
        # axis.set_title(f"{metric} comparison")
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
    default_run_dir = Path(__file__).resolve().parents[2] / "data" / "results"
    parser = argparse.ArgumentParser(
        description="Plot analysis.log summaries with ensemble-member error bars from quiet.log."
    )
    parser.add_argument(
        "run_dir",
        nargs="?",
        type=Path,
        default=default_run_dir,
        help=f"Directory containing run subdirectories (default: {default_run_dir})",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output image path (default: <run_dir>/custom_split_comparison.png)",
    )
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    output_path = (args.output or run_dir / "ensembles.png").resolve()
    results = collect_results(run_dir)
    plot_results(results, output_path)
    print(f"Plotted {results['run'].nunique()} runs from {len(results)} summaries.")
    print(f"Saved figure to {output_path}")


if __name__ == "__main__":
    main()
