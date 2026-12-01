#!/usr/bin/env bash
# Submit one GPU training/prediction/analysis job per sampler, cycling through
# ocean, ocean3, ocean4, ocean5, ocean6, and ocean7 in sorted sampler order.
# Input files: *_train.csv, matching *_val.csv, and one shared test.csv.
# delete all waiting jobs from queue with: qstat | grep $USER | cut -d. -f1 | awk '{print$1}' | xargs qdel
#
# Grid Engine job resources:
#$ -cwd
#$ -N catpred_sampler
#$ -q GPU
#$ -j y
#$ -l slotsGPU_0=1
#$ -l slotsGPU_1=0
#$ -l memGPU=20
#$ -pe parallelGPU 1

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_PATH="$SCRIPT_DIR/$(basename "${BASH_SOURCE[0]}")"
CATPRED_DIR="${CATPRED_PROJECT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
REPRO_SCRIPT="${CATPRED_REPRO_SCRIPT:-$SCRIPT_DIR/reproduce_catpred_custom.sh}"
DEFAULT_DATA_DIR="$CATPRED_DIR/../data/CatPred-DB/data/kcat/HierCluVal_randomHOtestSet"
DATA_DIR="${CATPRED_CUSTOM_DATA_DIR:-$DEFAULT_DATA_DIR}"
SUBMIT_LOG_DIR="${CATPRED_QSUB_LOG_DIR:-$CATPRED_DIR/../data/results_custom_catpred_randomHOtestSet/qsub_logs}"
HOSTS=(ocean ocean3 ocean4 ocean5 ocean6 ocean7 compchem14)

if [[ "${1:-}" == "--run" ]]; then
    if [[ -z "${SAMPLER:-}" ]]; then
        echo "SAMPLER must be set for a queued job." >&2
        exit 1
    fi
    source ~/.bashrc
    conda activate catpred
    python --version
    cd "$CATPRED_DIR"
    exec bash "$REPRO_SCRIPT" training
fi

if [[ $# -ne 0 ]]; then
    echo "Usage: $0" >&2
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
if ! command -v qsub >/dev/null 2>&1; then
    echo "qsub was not found; run this script on your Grid Engine submission host." >&2
    exit 1
fi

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

mkdir -p "$SUBMIT_LOG_DIR"

for index in "${!samplers[@]}"; do
    sampler="${samplers[$index]}"
    host="${HOSTS[$((index % ${#HOSTS[@]}))]}"
    job_log_dir="$SUBMIT_LOG_DIR/$sampler"
    mkdir -p "$job_log_dir"
    job_id="$(qsub \
        -N "catpred_$sampler" \
        -l "hostname=$host" \
        -v "SAMPLER=$sampler,CATPRED_CUSTOM_DATA_DIR=$DATA_DIR,CATPRED_PROJECT_DIR=$CATPRED_DIR,CATPRED_REPRO_SCRIPT=$REPRO_SCRIPT" \
        -o "$job_log_dir/job.log" \
        "$SCRIPT_PATH" --run)"
    printf 'Submitted sampler=%s host=%s job_id=%s log=%s\n' \
        "$sampler" "$host" "$job_id" "$job_log_dir/job.log"
done
