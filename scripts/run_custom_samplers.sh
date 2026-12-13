#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CATPRED_DIR="${CATPRED_PROJECT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
REPRO_SCRIPT="${CATPRED_REPRO_SCRIPT:-$SCRIPT_DIR/reproduce_catpred_custom.sh}"
DEFAULT_DATA_DIR="$CATPRED_DIR/../data/CatPred-DB/data/kcat/Hyperparameter_experiment/seed_52"
DATA_DIR="${CATPRED_CUSTOM_DATA_DIR:-$DEFAULT_DATA_DIR}"
LOG_DIR="${CATPRED_LOCAL_LOG_DIR:-$CATPRED_DIR/../data/results_hyperparameter/seed_52}"
MAX_PARALLEL=1

if [[ $# -ne 0 ]]; then
    echo "Usage: $0" >&2
    exit 1
fi

if [[ "${CONDA_DEFAULT_ENV:-}" != "catpred" ]]; then
    echo "Activate the catpred conda environment first: conda activate catpred" >&2
    exit 1
fi
if [[ ! -d "$DATA_DIR" ]]; then
    echo "Sampler data directory not found: $DATA_DIR" >&2
    exit 1
fi
if [[ ! -f "$DATA_DIR/test.csv" ]]; then
    echo "Shared test file not found: $DATA_DIR/test.csv" >&2
    exit 1
fi
if [[ ! -f "$REPRO_SCRIPT" ]]; then
    echo "Reproduction script not found: $REPRO_SCRIPT" >&2
    exit 1
fi

CATPRED_DIR="$(cd "$CATPRED_DIR" && pwd)"
DATA_DIR="$(cd "$DATA_DIR" && pwd)"
REPRO_SCRIPT="$(cd "$(dirname "$REPRO_SCRIPT")" && pwd)/$(basename "$REPRO_SCRIPT")"

train_files=("$DATA_DIR"/*_train.csv)
if [[ ! -e "${train_files[0]}" ]]; then
    echo "No sampler files matching *_train.csv found in $DATA_DIR" >&2
    exit 1
fi

samplers=()
for train_file in "${train_files[@]}"; do
    sampler="$(basename "$train_file" _train.csv)"
    if [[ ! "$sampler" =~ ^[A-Za-z0-9._-]+$ ]]; then
        echo "Unsupported sampler filename: $train_file" >&2
        exit 1
    fi
    if [[ ! -f "$DATA_DIR/${sampler}_val.csv" ]]; then
        echo "Matching validation file not found: $DATA_DIR/${sampler}_val.csv" >&2
        exit 1
    fi
    samplers+=("$sampler")
done

mkdir -p "$LOG_DIR"
LOG_DIR="$(cd "$LOG_DIR" && pwd)"
cd "$CATPRED_DIR"
python --version

failed=0
for ((start = 0; start < ${#samplers[@]}; start += MAX_PARALLEL)); do
    batch_pids=()
    batch_samplers=()
    batch_end=$((start + MAX_PARALLEL))
    if ((batch_end > ${#samplers[@]})); then
        batch_end=${#samplers[@]}
    fi

    for ((index = start; index < batch_end; index++)); do
        sampler="${samplers[$index]}"
        job_log_dir="$LOG_DIR/$sampler"
        mkdir -p "$job_log_dir"
        log_file="$job_log_dir/job.log"

        (
            printf 'Starting sampler=%s on %s\n' "$sampler" "$(hostname)"
            SAMPLER="$sampler" \
                CATPRED_CUSTOM_DATA_DIR="$DATA_DIR" \
                CATPRED_RUN_DIR="$LOG_DIR/$sampler" \
                CATPRED_PROJECT_DIR="$CATPRED_DIR" \
                CATPRED_REPRO_SCRIPT="$REPRO_SCRIPT" \
                bash "$REPRO_SCRIPT" training
        ) >"$log_file" 2>&1 &
        pid=$!
        batch_pids+=("$pid")
        batch_samplers+=("$sampler")
        printf 'Started sampler=%s pid=%s log=%s\n' "$sampler" "$pid" "$log_file"
    done

    for index in "${!batch_pids[@]}"; do
        if wait "${batch_pids[$index]}"; then
            printf 'Completed sampler=%s\n' "${batch_samplers[$index]}"
        else
            status=$?
            printf 'Failed sampler=%s exit_status=%s log=%s/%s/job.log\n' \
                "${batch_samplers[$index]}" "$status" "$LOG_DIR" "${batch_samplers[$index]}" >&2
            failed=1
        fi
    done
done

if ((failed)); then
    echo "One or more samplers failed; inspect their job.log files under $LOG_DIR." >&2
    exit 1
fi

echo "All samplers completed. Logs: $LOG_DIR"
