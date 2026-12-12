import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
from scipy import stats
import argparse
import re
import sys
from typing import Any, Dict, List

# Define constants for cluster levels
CLUSTER_LEVELS = [99, 80, 60, 40]
FINAL_METRICS = ('R2', 'Spearman')

def get_ood_indices(train_clusters, test_clusters):
    """
    Get indices of test samples that are out-of-distribution (OOD) based on clusters.

    Parameters:
        train_clusters (set): Set of cluster labels in the training data.
        test_clusters (pd.Series): Cluster labels in the test data.

    Returns:
        list: Indices of OOD samples.
    """
    return [i for i, cluster in enumerate(test_clusters) if cluster not in train_clusters]

def compute_metrics(y_true, y_pred):
    """
    Compute performance metrics for predictions.

    Parameters:
        y_true (pd.Series): Ground truth values.
        y_pred (pd.Series): Predicted values.

    Returns:
        dict: Dictionary containing the final R2 and Spearman metrics.
    """
    r2 = r2_score(y_true, y_pred)
    spearman = stats.spearmanr(y_true, y_pred).statistic
    return {'R2': r2, 'Spearman': spearman}


def compute_p1mag(y_true, y_pred):
    """Compute the percentage of predictions with absolute error below one."""
    errors = np.abs(y_true - y_pred)
    return len(errors[errors < 1]) * 100 / len(errors)

def process_file(train_file, ground_truth_file, prediction_file, target_column_prefix):
    """
    Compute ensemble and ensemble-member metrics overall and for each OOD cluster.

    Parameters:
        train_file (str): Path to the training data file.
        ground_truth_file (str): Path to the ground truth data file.
        prediction_file (str): Path to the prediction file.
        target_column_prefix (str): Prefix of the target column.

    Returns:
        dict: Dictionary containing overall and OOD performance metrics.
    """
    # Load data
    train_df = pd.read_csv(train_file)
    gt_df = pd.read_csv(ground_truth_file)
    pred_df = pd.read_csv(prediction_file)

    # Merge ground truth and predictions
    smiles_column = 'reactant_smiles' if 'reactant_smiles' in gt_df.columns else 'substrate_smiles'
    merged_df = pd.merge(gt_df, pred_df, on=['sequence', smiles_column], suffixes=('_true', '_pred'))

    y_true = merged_df[f'{target_column_prefix}_true']
    y_pred = merged_df[f'{target_column_prefix}_pred']
    section_masks = {'overall': pd.Series(True, index=merged_df.index)}

    # Compute OOD performance for different cluster levels
    for N in CLUSTER_LEVELS:
        cluster_col = f'sequence_{N}cluster'

        if cluster_col not in train_df.columns or cluster_col not in gt_df.columns:
            print(f"Warning: {cluster_col} not found in the dataset.")
            continue

        merged_cluster_col = (
            f'{cluster_col}_true' if cluster_col in pred_df.columns else cluster_col
        )
        if merged_cluster_col not in merged_df.columns:
            print(f"Warning: {cluster_col} not found in the dataset.")
            continue

        train_clusters = set(train_df[cluster_col].dropna())
        test_clusters = merged_df[merged_cluster_col]
        ood_indices = get_ood_indices(train_clusters, test_clusters)

        if len(ood_indices) > 0:
            ood_mask = pd.Series(False, index=merged_df.index)
            ood_mask.iloc[ood_indices] = True
            section_masks[f'ood_cluster_{N}'] = ood_mask
        else:
            print(f"Warning: No OOD samples found for cluster level {N}")

    model_pattern = re.compile(rf'{re.escape(target_column_prefix)}_model_(\d+)')
    model_columns = sorted(
        (
            column
            for column in pred_df.columns
            if model_pattern.fullmatch(column)
        ),
        key=lambda column: int(column.rsplit('_', 1)[1]),
    )

    results: Dict[str, Any] = {}
    for section, mask in section_masks.items():
        section_true = y_true.loc[mask]
        section_results = compute_metrics(section_true, y_pred.loc[mask])

        if model_columns:
            member_metrics: Dict[str, List[float]] = {
                metric: [] for metric in FINAL_METRICS
            }
            for model_column in model_columns:
                model_predictions = pd.to_numeric(
                    merged_df.loc[mask, model_column], errors='raise'
                )
                model_results = compute_metrics(section_true, model_predictions)
                for metric in FINAL_METRICS:
                    member_metrics[metric].append(model_results[metric])
            section_results['ensemble_member_metrics'] = member_metrics

        results[section] = section_results

    return results


def calculate_stats(results_list: List[Dict[str, Any]]):
    """
    Aggregate prediction-file SEMs and ensemble-member SDs for each section.

    Parameters:
        results_list (list): List of results dictionaries from multiple runs.

    Returns:
        dict: Dictionary containing aggregated metrics.
    """
    stats_dict = {}
    for key in results_list[0].keys():
        stats_dict[key] = {}
        for metric in FINAL_METRICS:
            values = [d[key][metric] for d in results_list]
            mean = np.mean(values)
            stderr = stats.sem(values) if len(values) > 1 else np.nan
            stats_dict[key][metric] = {
                'mean': mean,
                'stderr': stderr,
                'n_runs': len(values),
            }
            member_values = [
                member_value
                for result in results_list
                for member_value in result[key]
                .get('ensemble_member_metrics', {})
                .get(metric, [])
            ]
            if member_values:
                stats_dict[key][metric]['ensemble_member_std'] = np.std(
                    member_values, ddof=0
                )
    return stats_dict

def print_results(stats_dict):
    """
    Print summary of results in a readable format.

    Parameters:
        stats_dict (dict): Dictionary containing aggregated metrics.
    """
    print("Results Summary:")
    for dataset in stats_dict.keys():
        print(f"\n{dataset.upper()}:")
        print("-----------------")
        for metric in FINAL_METRICS:
            mean = stats_dict[dataset][metric]['mean']
            stderr = stats_dict[dataset][metric]['stderr']
            n_runs = stats_dict[dataset][metric]['n_runs']
            if np.isfinite(stderr):
                print(f"{metric:<5}: {mean:.4f} ± {stderr:.4f}")
            else:
                print(
                    f"{metric:<5}: {mean:.4f} "
                    f"(run SEM unavailable across {n_runs} prediction file(s))"
                )
            member_std = stats_dict[dataset][metric].get('ensemble_member_std')
            if member_std is not None:
                print(f"{metric} ensemble member SD: {member_std:.4f}")

def output_results_csv(stats_dict, output_file):
    """
    Save results to a CSV file.

    Parameters:
        stats_dict (dict): Dictionary containing aggregated metrics.
        output_file (str): Path to the output CSV file.
    """
    # Prepare data for DataFrame
    data = {
        'Metric': [
            'R2_mean',
            'R2_stderr',
            'R2_ensemble_member_std',
            'Spearman_mean',
            'Spearman_stderr',
            'Spearman_ensemble_member_std',
        ],
        'Heldout': [
            stats_dict['overall']['R2']['mean'],
            stats_dict['overall']['R2']['stderr'],
            stats_dict['overall']['R2'].get('ensemble_member_std', np.nan),
            stats_dict['overall']['Spearman']['mean'],
            stats_dict['overall']['Spearman']['stderr'],
            stats_dict['overall']['Spearman'].get('ensemble_member_std', np.nan),
        ]
    }

    # Add OOD cluster results for each cluster level
    for N in CLUSTER_LEVELS:
        cluster_key = f'ood_cluster_{N}'
        if cluster_key in stats_dict:
            data[f'CLUSTER_{N}'] = [
                stats_dict[cluster_key]['R2']['mean'],
                stats_dict[cluster_key]['R2']['stderr'],
                stats_dict[cluster_key]['R2'].get('ensemble_member_std', np.nan),
                stats_dict[cluster_key]['Spearman']['mean'],
                stats_dict[cluster_key]['Spearman']['stderr'],
                stats_dict[cluster_key]['Spearman'].get('ensemble_member_std', np.nan),
            ]

    # Create DataFrame
    df = pd.DataFrame(data)
    df.set_index('Metric', inplace=True)
    df_transposed = df.transpose()
    df_transposed['Test'] = df_transposed.index
    
    # Save to CSV
    df_transposed.to_csv(output_file)
    print(f"Results saved to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process prediction results for ML models.")
    parser.add_argument(
        "dataset_name", 
        choices=["kcat", "km", "ki"], 
        help="Dataset name determining the target column prefix."
    )
    parser.add_argument("train_file", help="Path to the training file.")
    parser.add_argument("ground_truth_file", help="Path to the ground truth test file.")
    parser.add_argument("output_file", help="Path to the output file for results.")
    parser.add_argument(
        "prediction_files", 
        nargs="+", 
        help="Paths to one or more prediction files."
    )
    
    args = parser.parse_args()
    
    # Determine target column prefix
    target_column_prefix = {
        "kcat": "log10kcat_max",
        "km": "log10km_mean",
        "ki": "log10ki_mean"
    }[args.dataset_name]

    # Process all prediction files
    all_results = [
        process_file(
            args.train_file, 
            args.ground_truth_file, 
            pred_file, 
            target_column_prefix
        ) for pred_file in args.prediction_files
    ]

    # Calculate and output statistics
    stats_dict = calculate_stats(all_results)
    print_results(stats_dict)
    output_results_csv(stats_dict, args.output_file)
