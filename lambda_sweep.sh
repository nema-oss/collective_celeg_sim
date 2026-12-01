#!/bin/bash

set -e
MODE="${1:-}"
case "$MODE" in
    worm|fish) ;;
    *) echo "Usage: $0 {worm|fish}"; exit 1 ;;
esac
echo "Mode: $MODE"
# === Configuration ===
IMAGE_NAME=cuda-agent-sim
DOCKERFILE_PATH=.

NUM_RUNS=30

OUTPUT_FILES=(
    "positions_b.dat"
    "n_neighbors.dat"
    "food_intake.dat"
    "simulation_parameters.json"
)

HEAVY_FILES=(
    "positions_b.dat"
    "n_neighbors.dat"
    "food_intake.dat"
)

# Get the directory of the script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "$SCRIPT_DIR"

# Define paths relative to the script's directory
STATE_ESTIMATIONS_HOST="${SCRIPT_DIR}/state_estimations"
SIMULATION_HOST="${SCRIPT_DIR}"

STATE_ESTIMATIONS_CONTAINER=/state_estimations
SIMULATION_CONTAINER=/sim

EXPERIMENTS_ROOT="${SCRIPT_DIR}/lambda_exps_${MODE}"
mkdir -p "$EXPERIMENTS_ROOT"

# === Build image once, up front ===
if [[ -z "$(docker images -q cuda-env:12.2 2> /dev/null)" ]]; then
    echo "Loading base image..."
    docker load -i cuda-env.tar
else
    echo "Base image already present."
fi

echo "Building Docker image: $IMAGE_NAME"
DOCKER_BUILDKIT=1 docker build --pull=false -t cuda-agent-sim .
docker image prune -f

# === Sweep lambda values ===
for lambda_i in $(seq 0 10); do
    lambda_fmt=$(awk -v i="$lambda_i" 'BEGIN{printf "%.2f", i/10}')

    lambda_dir="${EXPERIMENTS_ROOT}/lambda_${lambda_fmt}"
    mkdir -p "$lambda_dir"

    echo "=== Lambda = $lambda_fmt ==="

    for run in $(seq 0 $((NUM_RUNS - 1))); do
        run_dir="${lambda_dir}/run_${run}"
        mkdir -p "$run_dir"

        seed="$run"

        echo "--- lambda=$lambda_fmt run=$run seed=$seed ---"

        docker run --rm --privileged --gpus all \
            -v "$STATE_ESTIMATIONS_HOST":"$STATE_ESTIMATIONS_CONTAINER" \
            -v "$SIMULATION_HOST":"$SIMULATION_CONTAINER" \
            "$IMAGE_NAME" --seed "$seed" --lambda "$lambda_fmt"

        echo "Exit code: $?"

        # move this run's outputs out of the shared /sim dir into its own folder
        for f in "${OUTPUT_FILES[@]}"; do
            src="${SIMULATION_HOST}/${f}"
            if [[ -f "$src" ]]; then
                mv -f "$src" "${run_dir}/${f}"
            else
                echo "WARNING: expected output '$f' not found after run (lambda=$lambda_fmt, run=$run)"
            fi
        done

        # analyze immediately: extract cluster metric mean, last-frame
        # kurtosis, and last-frame positions into a small summary file
        if [[ "$MODE" == "worm" ]]; then
            python3 "${SCRIPT_DIR}/analyze_run.py" --run-dir "$run_dir"
        else
            python3 "${SCRIPT_DIR}/analyze_alignment.py" --run-dir "$run_dir" --lambda-value "$lambda_fmt"
        fi

        # discard the heavy raw files now that the summary is saved --
        # they're regenerable, no reason to burn disk keeping them
        for f in "${HEAVY_FILES[@]}"; do
            rm -f "${run_dir}/${f}"
        done
    done
done

if [[ "$MODE" == "fish" ]]; then
    python3 "${SCRIPT_DIR}/plot_alignment_boxplot.py" --root "$EXPERIMENTS_ROOT"
fi

echo "All lambda sweeps complete. Summaries in $EXPERIMENTS_ROOT"