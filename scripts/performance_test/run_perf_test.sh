#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_DIR="${SCRIPT_DIR}/results"
PERFTEST_PY="${SCRIPT_DIR}/perftest.py"
RAY_PERFTEST_PY="${SCRIPT_DIR}/ray_perftest_baseline.py"
CONFIG_YAML="${SCRIPT_DIR}/perftest_config.yaml"

mkdir -p "${RESULTS_DIR}"

# ========== User Configuration ==========
# Modify these based on your environment
HEAD_NODE_IP="${HEAD_NODE_IP:-127.0.0.1}"
WORKER_NODE_IP="${WORKER_NODE_IP:-127.0.0.1}"
CONTROLLER_BACKEND="${CONTROLLER_BACKEND:-rust}"
DEVICE="${DEVICE:-cpu}"
NUM_TEST_ITERATIONS="${NUM_TEST_ITERATIONS:-4}"
VERIFY="${VERIFY:-false}"
USE_COMPLEX_CASE="${USE_COMPLEX_CASE:-false}"
DROP_WORST="${DROP_WORST:-1}"
# Space-separated backends to test (passed via --backend to perftest.py)
BACKENDS="${BACKENDS:-SimpleStorage Yuanrong MooncakeStore}"
# ========================================

read -ra BACKEND_LIST <<< "${BACKENDS}"

# Test settings: global_batch_size, field_num, seq_len, name
declare -a SETTINGS=(
    "1024,9,8192,Small"
    "4096,15,32768,Medium"
    "8192,18,100000,Large"
)

# Complex case flag
if [[ "${USE_COMPLEX_CASE}" == "true" ]]; then
    COMPLEX_FLAG="--use_complex_case"
    WORKLOAD_TAG="complex"
else
    COMPLEX_FLAG=""
    WORKLOAD_TAG="simple"
fi

if [[ "${VERIFY}" == "true" ]]; then
    for backend in "${BACKEND_LIST[@]}"; do
        echo "=========================================="
        echo "Verifying backend: ${backend} (mixed dtypes)"
        echo "=========================================="
        python "${PERFTEST_PY}" --backend_config="${CONFIG_YAML}" --backend="${backend}" \
            --controller_backend="${CONTROLLER_BACKEND}" \
            --device="cpu" \
            --head_node_ip="${HEAD_NODE_IP}" --worker_node_ip="${WORKER_NODE_IP}" \
            --verify
    done
    exit 0
fi

# ---- TransferQueue perftest ----
for backend in "${BACKEND_LIST[@]}"; do
    echo "=========================================="
    echo "Testing backend: ${backend}"
    echo "=========================================="

    for setting in "${SETTINGS[@]}"; do
        IFS=',' read -r batch_size field_num seq_len name <<< "$setting"
        output_csv="${RESULTS_DIR}/${backend,,}_${WORKLOAD_TAG}_${name,,}.csv"

        echo "  Setting: ${name} (batch=${batch_size}, fields=${field_num}, seq=${seq_len})"

        python "${PERFTEST_PY}" --backend_config="${CONFIG_YAML}" --backend="${backend}" \
            --controller_backend="${CONTROLLER_BACKEND}" \
            --device="${DEVICE}" \
            --global_batch_size="${batch_size}" --field_num="${field_num}" --seq_len="${seq_len}" \
            --num_test_iterations="${NUM_TEST_ITERATIONS}" \
            --head_node_ip="${HEAD_NODE_IP}" --worker_node_ip="${WORKER_NODE_IP}" \
            --size_label="${name}" \
            --output_csv="${output_csv}" \
            ${COMPLEX_FLAG}

        sleep 10
    done
done

# ---- Ray baseline ----
echo "=========================================="
echo "Testing backend: Ray (baseline)"
echo "=========================================="
for setting in "${SETTINGS[@]}"; do
    IFS=',' read -r batch_size field_num seq_len name <<< "$setting"
    output_csv="${RESULTS_DIR}/ray_baseline_${WORKLOAD_TAG}_${name,,}.csv"

    echo "  Setting: ${name} (batch=${batch_size}, fields=${field_num}, seq=${seq_len})"

    python "${RAY_PERFTEST_PY}" \
        --global_batch_size="${batch_size}" --field_num="${field_num}" --seq_len="${seq_len}" \
        --num_test_iterations="${NUM_TEST_ITERATIONS}" \
        --head_node_ip="${HEAD_NODE_IP}" --worker_node_ip="${WORKER_NODE_IP}" \
        --size_label="${name}" \
        --output_csv="${output_csv}" \
        ${COMPLEX_FLAG}
done

# ---- Draw figures ----
python "${SCRIPT_DIR}/draw_figure.py" --results_dir="${RESULTS_DIR}" --drop_worst="${DROP_WORST}"

echo ""
echo "All tests completed!"
