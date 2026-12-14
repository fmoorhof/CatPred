"""Kruskal-Wallis/Dunn tests for independent, seed-level sampler comparisons."""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats


SEED_PATTERN = re.compile(r"seed_\d+")
ALPHA = 0.05


@dataclass(frozen=True)
class MethodEffect:
    """Difference in mean performance from the best method."""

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
    n_observations: int
    message: Optional[str] = None


def seed_from_path(path: Path) -> Optional[str]:
    """Return the nearest seed_N ancestor name, if present."""
    return next(
        (parent.name for parent in path.parents if SEED_PATTERN.fullmatch(parent.name)),
        None,
    )


def kruskal_wallis_test(groups: Dict[str, Sequence[float]]) -> Tuple[float, float]:
    """Return the Kruskal-Wallis H statistic and p-value for independent groups."""
    arrays = []
    for values in groups.values():
        array = np.asarray(values, dtype=float)
        arrays.append(array[np.isfinite(array)])
    arrays = [values for values in arrays if values.size]
    if len(arrays) < 2:
        raise ValueError("Kruskal-Wallis requires at least two non-empty groups.")

    combined = np.concatenate(arrays)
    if np.all(combined == combined[0]):
        return 0.0, 1.0

    result = stats.kruskal(*arrays, nan_policy="omit")
    return float(result.statistic), float(result.pvalue)


def _dunn_p_values(groups: Dict[str, np.ndarray]) -> Dict[Tuple[str, str], float]:
    """Return two-sided Dunn-test p-values for every independent group pair."""
    methods = list(groups)
    arrays = [groups[method] for method in methods]
    sizes = [len(values) for values in arrays]
    combined = np.concatenate(arrays)
    ranks = stats.rankdata(combined)
    mean_ranks: Dict[str, float] = {}
    offset = 0
    for method, size in zip(methods, sizes):
        mean_ranks[method] = float(np.mean(ranks[offset : offset + size]))
        offset += size

    observation_count = len(combined)
    tie_counts = np.unique(combined, return_counts=True)[1]
    tie_correction = 1.0 - float(
        np.sum(tie_counts**3 - tie_counts)
        / (observation_count**3 - observation_count)
    )
    rank_variance = (
        observation_count * (observation_count + 1) / 12 * tie_correction
    )
    p_values: Dict[Tuple[str, str], float] = {}
    for first, second in combinations(methods, 2):
        variance = rank_variance * (
            1.0 / len(groups[first]) + 1.0 / len(groups[second])
        )
        if variance == 0:
            p_value = 1.0
        else:
            z_score = (mean_ranks[first] - mean_ranks[second]) / np.sqrt(variance)
            p_value = float(2.0 * stats.norm.sf(abs(z_score)))
        p_values[_pair_key(first, second)] = p_value
    return p_values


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
    """Compare independent seed-level replicates, never ensemble members."""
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
        & selected["run"].notna()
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
            "No seed-level replicates are available for statistical testing.",
        )

    selected["seed"] = selected["seed"].astype(str)
    selected["run"] = selected["run"].astype(str)
    seed_level = selected.groupby(["run", "seed"], sort=False)[metric].mean()
    groups = {
        str(method): values.to_numpy(dtype=float)
        for method, values in seed_level.groupby(level="run", sort=False)
        if len(values) >= 2
    }
    if len(groups) < 2:
        return StatisticalComparison(
            None,
            [],
            None,
            None,
            0,
            "At least two methods with two or more seed-level observations are required.",
        )

    best_method = max(groups, key=lambda method: float(np.mean(groups[method])))
    n_observations = sum(len(values) for values in groups.values())
    _, omnibus_p = kruskal_wallis_test(groups)
    raw_pair_p_values = _dunn_p_values(groups)
    adjusted_by_pair = {
        pair: adjusted_p
        for pair, adjusted_p in zip(
            raw_pair_p_values,
            _holm_adjust(list(raw_pair_p_values.values())),
        )
    }
    effects: List[MethodEffect] = []
    for method, values in groups.items():
        if method == best_method:
            effects.append(
                MethodEffect(method, len(values), 0.0, 0.0, 0.0, None, None)
            )
            continue

        best_values = groups[best_method]
        mean_difference = float(np.mean(values) - np.mean(best_values))
        best_variance_component = float(np.var(best_values, ddof=1) / len(best_values))
        variance_component = float(np.var(values, ddof=1) / len(values))
        standard_error_squared = best_variance_component + variance_component
        adjusted_p = adjusted_by_pair.get(_pair_key(best_method, method))
        if standard_error_squared == 0:
            ci_lower = ci_upper = mean_difference
        else:
            degrees_of_freedom = standard_error_squared**2 / (
                best_variance_component**2 / (len(best_values) - 1)
                + variance_component**2 / (len(values) - 1)
            )
            margin = float(
                stats.t.ppf(1 - alpha / 2, degrees_of_freedom)
                * np.sqrt(standard_error_squared)
            )
            ci_lower = mean_difference - margin
            ci_upper = mean_difference + margin
        effects.append(
            MethodEffect(
                method,
                len(values),
                mean_difference,
                ci_lower,
                ci_upper,
                adjusted_p,
                adjusted_p < alpha if adjusted_p is not None else None,
            )
        )

    return StatisticalComparison(
        best_method,
        effects,
        "Kruskal-Wallis",
        omnibus_p,
        n_observations,
    )


def plot_statistical_comparison(
    results: pd.DataFrame,
    output_path: Path,
    metrics: Sequence[str],
    section_order: Sequence[str],
) -> None:
    """Save independent-sample effect plots with Holm-adjusted tests."""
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
            axis.set_title(
                section.replace("_", " "),
                y=1.12,
                fontsize=10,
                fontweight="normal",
            )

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
                subtitle = (
                    f"n observations={comparison.n_observations}; "
                    "omnibus unavailable"
                )
            else:
                subtitle = (
                    f"{comparison.omnibus_name} p={omnibus_p:.3g}; "
                    f"n={comparison.n_observations}"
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
            axis.set_xlabel(f"{metric}: mean difference vs best (95% Welch t CI)")
            axis.grid(axis="x", alpha=0.2)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)

    figure.suptitle(
        "Independent seed-level comparisons "
        "(Kruskal-Wallis; all-pairs Dunn, Holm-adjusted)",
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
