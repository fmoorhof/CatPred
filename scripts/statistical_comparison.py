"""Paired, seed-level statistical comparisons for sampler result plots."""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats


SEED_PATTERN = re.compile(r"seed_\d+")
ALPHA = 0.05


@dataclass(frozen=True)
class MethodEffect:
    """Paired difference from the best method for one sampler."""

    method: str
    n: int
    mean_difference: Optional[float]
    ci_lower: Optional[float]
    ci_upper: Optional[float]
    adjusted_p: Optional[float]
    significant: Optional[bool]


@dataclass(frozen=True)
class StatisticalComparison:
    """Omnibus and best-method comparison results for one metric and section."""

    best_method: Optional[str]
    effects: List[MethodEffect]
    omnibus_name: Optional[str]
    omnibus_p: Optional[float]
    n_complete: int
    message: Optional[str] = None


def seed_from_path(path: Path) -> Optional[str]:
    """Return the nearest seed_N ancestor name, if present."""
    return next(
        (parent.name for parent in path.parents if SEED_PATTERN.fullmatch(parent.name)),
        None,
    )


def _paired_wilcoxon(left: np.ndarray, right: np.ndarray) -> float:
    differences = left - right
    differences = differences[differences != 0]
    if differences.size == 0:
        return 1.0
    if differences.size <= 16:
        ranks = stats.rankdata(np.abs(differences), method="average")
        possible_sums = np.zeros(1, dtype=float)
        for rank in ranks:
            possible_sums = np.concatenate((possible_sums, possible_sums + rank))
        observed_positive_sum = float(ranks[differences > 0].sum())
        total_rank_sum = float(ranks.sum())
        observed_statistic = min(
            observed_positive_sum, total_rank_sum - observed_positive_sum
        )
        tolerance = np.finfo(float).eps * max(1.0, total_rank_sum) * 4
        extreme = (possible_sums <= observed_statistic + tolerance) | (
            possible_sums >= total_rank_sum - observed_statistic - tolerance
        )
        return float(np.mean(extreme))

    result = stats.wilcoxon(left, right, alternative="two-sided")
    return float(cast(Tuple[float, float], result)[1])


def _holm_adjust(p_values: Sequence[float]) -> List[float]:
    """Apply Holm's step-down correction while preserving input order."""
    if not p_values:
        return []

    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty(len(values), dtype=float)
    running_max = 0.0
    for rank, index in enumerate(order):
        running_max = max(running_max, (len(values) - rank) * values[index])
        adjusted[index] = min(1.0, running_max)
    return adjusted.tolist()


def _pair_key(first: str, second: str) -> Tuple[str, str]:
    return (first, second) if first < second else (second, first)


def analyze_metric_section(
    results: pd.DataFrame,
    metric: str,
    section: str,
    alpha: float = ALPHA,
) -> StatisticalComparison:
    """Compare methods using matched seed replicates, never ensemble members."""
    if "seed" not in results.columns:
        return StatisticalComparison(
            None, [], None, None, 0, "No seed identifiers are available."
        )

    selected = results.loc[results["section"] == section].copy()
    if selected.empty:
        return StatisticalComparison(None, [], None, None, 0, "No data for this section.")

    selected[metric] = pd.to_numeric(selected[metric], errors="coerce")
    selected = selected.loc[
        selected["seed"].notna()
        & selected[metric].notna()
        & np.isfinite(selected[metric].to_numpy(dtype=float))
    ]
    if selected.empty:
        return StatisticalComparison(
            None,
            [],
            None,
            None,
            0,
            "No seed-level replicates; statistical tests require matched seeds.",
        )

    selected["seed"] = selected["seed"].astype(str)
    method_order = list(selected["run"].drop_duplicates())
    paired = selected.pivot_table(
        index="seed",
        columns="run",
        values=metric,
        aggfunc="mean",
    ).reindex(columns=method_order)
    methods = [
        method for method in method_order if int(paired[method].count()) >= 2
    ]
    if len(methods) < 2:
        return StatisticalComparison(
            None,
            [],
            None,
            None,
            0,
            "At least two methods with two or more seed-level observations are required.",
        )

    paired = paired[methods]
    complete = paired.dropna()
    n_complete = len(complete)
    score_basis = complete if n_complete else paired
    best_method = str(score_basis.mean().idxmax())

    omnibus_name: Optional[str] = None
    omnibus_p: Optional[float] = None
    if n_complete >= 2:
        if len(methods) == 2:
            omnibus_name = "Wilcoxon"
            omnibus_p = _paired_wilcoxon(
                complete[methods[0]].to_numpy(dtype=float),
                complete[methods[1]].to_numpy(dtype=float),
            )
        else:
            omnibus_name = "Friedman"
            values = complete.to_numpy(dtype=float)
            if np.all(values == values[:, [0]]):
                omnibus_p = 1.0
            else:
                omnibus_p = float(
                    stats.friedmanchisquare(
                        *(complete[method].to_numpy(dtype=float) for method in methods)
                    ).pvalue
                )

    testable_pairs: List[Tuple[str, str]] = []
    raw_p_values: List[float] = []
    for first, second in combinations(methods, 2):
        comparison = paired[[first, second]].dropna()
        if len(comparison) < 2:
            continue
        p_value = _paired_wilcoxon(
            comparison[first].to_numpy(dtype=float),
            comparison[second].to_numpy(dtype=float),
        )
        testable_pairs.append(_pair_key(first, second))
        raw_p_values.append(p_value)

    adjusted_p_values = _holm_adjust(raw_p_values)
    adjusted_by_pair: Dict[Tuple[str, str], float] = dict(
        zip(testable_pairs, adjusted_p_values)
    )
    effects: List[MethodEffect] = []
    for method in methods:
        if method == best_method:
            effects.append(MethodEffect(method, n_complete, 0.0, 0.0, 0.0, None, None))
            continue

        comparison = paired[[best_method, method]].dropna()
        n = len(comparison)
        if n < 2:
            effects.append(MethodEffect(method, n, None, None, None, None, None))
            continue

        differences = comparison[method].to_numpy(dtype=float) - comparison[
            best_method
        ].to_numpy(dtype=float)
        mean_difference = float(np.mean(differences))
        standard_error = float(stats.sem(differences))
        critical_value = float(stats.t.ppf(0.975, n - 1))
        margin = critical_value * standard_error
        adjusted_p = adjusted_by_pair.get(_pair_key(best_method, method))
        effects.append(
            MethodEffect(
                method,
                n,
                mean_difference,
                mean_difference - margin,
                mean_difference + margin,
                adjusted_p,
                adjusted_p < alpha if adjusted_p is not None else None,
            )
        )

    return StatisticalComparison(
        best_method, effects, omnibus_name, omnibus_p, n_complete
    )


def plot_statistical_comparison(
    results: pd.DataFrame,
    output_path: Path,
    metrics: Sequence[str],
    section_order: Sequence[str],
) -> None:
    """Save paired effect plots with omnibus and Holm-adjusted tests."""
    present_sections = [
        section for section in section_order if section in set(results["section"])
    ]
    if not present_sections:
        raise ValueError("No recognized metric sections are available to compare.")

    figure, axes = plt.subplots(
        len(metrics),
        len(present_sections),
        figsize=(4.8 * len(present_sections), max(4.2, 0.45 * len(results["run"].unique())) * len(metrics)),
        squeeze=False,
    )
    color_best = "#2878B5"
    color_significant = "#D9534F"
    color_not_significant = "#8C8C8C"

    for metric_index, metric in enumerate(metrics):
        for section_index, section in enumerate(present_sections):
            axis = axes[metric_index, section_index]
            comparison = analyze_metric_section(results, metric, section)
            axis.set_title(section.replace("_", " "))

            if comparison.best_method is None:
                axis.text(
                    0.5,
                    0.5,
                    comparison.message or "Comparison unavailable.",
                    ha="center",
                    va="center",
                    wrap=True,
                    transform=axis.transAxes,
                )
                axis.set_axis_off()
                continue

            methods = [effect.method for effect in comparison.effects]
            positions = np.arange(len(methods))
            labels: List[str] = []
            for position, effect in zip(positions, comparison.effects):
                if effect.method == comparison.best_method:
                    color = color_best
                    labels.append(f"{effect.method} (best)")
                elif effect.adjusted_p is None:
                    color = color_not_significant
                    labels.append(f"{effect.method} (n={effect.n}; not tested)")
                else:
                    color = (
                        color_significant
                        if effect.significant
                        else color_not_significant
                    )
                    labels.append(
                        f"{effect.method} (n={effect.n}; Holm p={effect.adjusted_p:.3g})"
                    )

                if (
                    effect.mean_difference is not None
                    and effect.ci_lower is not None
                    and effect.ci_upper is not None
                ):
                    lower_error = effect.mean_difference - effect.ci_lower
                    upper_error = effect.ci_upper - effect.mean_difference
                    axis.errorbar(
                        effect.mean_difference,
                        position,
                        xerr=np.array([[lower_error], [upper_error]]),
                        fmt="o",
                        color=color,
                        capsize=3,
                    )

            omnibus_p = comparison.omnibus_p
            if comparison.omnibus_name is None or omnibus_p is None:
                subtitle = f"n complete={comparison.n_complete}; omnibus unavailable"
            else:
                subtitle = (
                    f"{comparison.omnibus_name} p={omnibus_p:.3g}; "
                    f"n={comparison.n_complete}"
                )
            axis.text(
                0.5,
                1.02,
                subtitle,
                ha="center",
                va="bottom",
                transform=axis.transAxes,
                fontsize=8,
            )
            axis.axvline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.7)
            axis.set_yticks(positions)
            axis.set_yticklabels(labels)
            axis.invert_yaxis()
            axis.set_xlabel(f"{metric}: mean difference vs best (95% t CI)")
            axis.grid(axis="x", alpha=0.2)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)

    figure.suptitle(
        "Matched seed-level comparisons "
        "(Friedman/Wilcoxon omnibus; all-pairs paired Wilcoxon, Holm-adjusted)",
        y=1.06,
    )
    figure.legend(
        handles=[
            Line2D([0], [0], marker="o", color="w", markerfacecolor=color_best, label="Best mean"),
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=color_not_significant,
                label="Not significant vs best",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=color_significant,
                label="Significant vs best (adjusted p < 0.05)",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        frameon=False,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.9))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
