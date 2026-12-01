#!/usr/bin/env bash
set -euo pipefail

# CatPred-only training, prediction, and analysis pipeline.
# Run this script from the CatPred directory:
# bash ./scripts/reproduce_catpred_custom.sh training
# Run this script to plot the results from all samples of a directory:
# python scripts/plot_analysis_logs.py ../data/results

if [[ "${CONDA_DEFAULT_ENV:-}" != "catpred" ]]; then
    echo "Activate the catpred conda environment first: conda activate catpred" >&2
    exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# ---------------------------------------------------------------------------
# Default CatPred DATA-SPLIT BLOCK
# ---------------------------------------------------------------------------
DATA_DIR="/raid/data/fmoorhof/PhD/Data/Repositories/Playground/catpred_pipeline/data/CatPred-DB/data/kcat"
TRAIN_FILE="$DATA_DIR/kcat-random_trainval.csv"
VAL_FILE="$DATA_DIR/kcat-random_val.csv"
TEST_FILE="$DATA_DIR/kcat-random_test.csv"
PROTEIN_RECORDS_FILE="$DATA_DIR/kcat_max_wt_singleSeqs_wpdbs_pdbrecords.json.gz"
# ---------------------------------------------------------------------------

# CatPred on our Hold Out test set
DATA_DIR2="/raid/data/fmoorhof/PhD/Data/Repositories/Playground/catpred_pipeline/data/CatPred-DB/data/kcat/HierCluVal_randomHOtestSet"
TEST_FILE="$DATA_DIR2/test.csv"

# ---------------------------------------------------------------------------
# CUSTOM DATA-SPLIT BLOCK
# Replace only this block when the custom split is provided.
# Paths are relative to the CatPred directory.
# ---------------------------------------------------------------------------
SAMPLER="${SAMPLER:-catpred}"
DATA_DIR="${CATPRED_CUSTOM_DATA_DIR:-/raid/data/fmoorhof/PhD/Data/Repositories/Playground/catpred_pipeline/data/CatPred-DB/data/kcat/HierCluVal_randomHOtestSet}"
TRAIN_FILE="$DATA_DIR/${SAMPLER}_train.csv"
VAL_FILE="$DATA_DIR/${SAMPLER}_val.csv"
TEST_FILE="$DATA_DIR/test.csv"
# ---------------------------------------------------------------------------

RUN_DIR="/raid/data/fmoorhof/PhD/Data/Repositories/Playground/catpred_pipeline/data/results_custom_catpred_randomHOtestSet/${SAMPLER}"

CHECKPOINT_DIR="$RUN_DIR/checkpoints"
PREDICTIONS_DIR="$RUN_DIR/predictions"
ANALYSIS_DIR="$RUN_DIR/analysis"
LOG_DIR="$RUN_DIR/logs"

ENSEMBLE_SIZE=3
EPOCHS=30  # 30
BATCH_SIZE=16
SEQ_EMBED_DIM=36
SEQ_SELF_ATTN_NHEADS=6

mkdir -p "$CHECKPOINT_DIR" "$PREDICTIONS_DIR" "$ANALYSIS_DIR" "$LOG_DIR"

run_training() {
    echo "Starting CatPred training..."
    python train.py \
        --protein_records_path "$PROTEIN_RECORDS_FILE" \
        --data_path "$TRAIN_FILE" \
        --dataset_type regression \
        --separate_test_path "$TEST_FILE" \
        --separate_val_path "$VAL_FILE" \
        --smiles_columns reactant_smiles \
        --target_columns log10kcat_max \
        --metric r2 \
        --extra_metrics spearman \
        --ensemble_size "$ENSEMBLE_SIZE" \
        --seq_embed_dim "$SEQ_EMBED_DIM" \
        --seq_self_attn_nheads "$SEQ_SELF_ATTN_NHEADS" \
        --loss_function mve \
        --batch_size "$BATCH_SIZE" \
        --save_dir "$CHECKPOINT_DIR" \
        --epochs "$EPOCHS" \
        --add_esm_feats \
        > "$LOG_DIR/training.log" 2>&1
    echo "Training completed. Log: $LOG_DIR/training.log"
}

run_prediction() {
    echo "Starting CatPred prediction..."
    python predict.py \
        --protein_records_path "$PROTEIN_RECORDS_FILE" \
        --test_path "$TEST_FILE" \
        --smiles_columns reactant_smiles \
        --preds_path "$PREDICTIONS_DIR/kcat_predictions.csv" \
        --checkpoint_dir "$CHECKPOINT_DIR" \
        --individual_ensemble_predictions \
        --batch_size "$BATCH_SIZE" \
        > "$LOG_DIR/prediction.log" 2>&1
    echo "Prediction completed: $PREDICTIONS_DIR/kcat_predictions.csv"
}

run_analysis() {
    echo "Starting CatPred analysis for $SAMPLER..."
    python ./scripts/analyze_reproduce.py \
        kcat \
        "$TRAIN_FILE" \
        "$TEST_FILE" \
        "$ANALYSIS_DIR/kcat_summary.csv" \
        "$PREDICTIONS_DIR/kcat_predictions.csv" \
        > "$LOG_DIR/analysis.log" 2>&1
    echo "Analysis completed: $ANALYSIS_DIR/kcat_summary.csv"
}

case "${1:-}" in
    training)
        run_training
        run_prediction
        run_analysis
        ;;
    prediction)
        run_prediction
        run_analysis
        ;;
    analysis)
        run_analysis
        ;;
    *)
        echo "Usage: $0 [training|prediction|analysis]" >&2
        exit 1
        ;;
esac

