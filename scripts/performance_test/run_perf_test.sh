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
# Optional space-separated OmegaConf dotlist overrides (e.g. "backend.MooncakeStore.protocol=tcp")
OVERRIDES="${OVERRIDES:-}"
# Optional CSV metadata / filename tag for comparing multiple transport variants of the same backend
LABEL="${LABEL:-}"
GROUP="${GROUP:-}"
RUN_TAG="${RUN_TAG:-}"
RUN_RAY_BASELINE="${RUN_RAY_BASELINE:-true}"
# ========================================

read -ra BACKEND_LIST <<< "${BACKENDS}"

OVERRIDE_ARGS=()
if [[ -n "${OVERRIDES}" ]]; then
    read -ra _override_list <<< "${OVERRIDES}"
    for ov in "${_override_list[@]}"; do
        OVERRIDE_ARGS+=("--override=${ov}")
    done
fi

EXTRA_META_ARGS=()
if [[ -n "${LABEL}" ]]; then
    EXTRA_META_ARGS+=("--label=${LABEL}")
fi
if [[ -n "${GROUP}" ]]; then
    EXTRA_META_ARGS+=("--group=${GROUP}")
fi

# Derive an optional filename suffix so multiple variants of the same backend do not overwrite each other.
FILE_TAG="${RUN_TAG}"
if [[ -z "${FILE_TAG}" && -n "${LABEL}" ]]; then
    FILE_TAG="$(printf '%s' "${LABEL}" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9]+/_/g; s/^_+|_+$//g')"
fi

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
            "${OVERRIDE_ARGS[@]}" \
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
        file_prefix="${backend,,}"
        if [[ -n "${FILE_TAG}" ]]; then
            file_prefix="${file_prefix}_${FILE_TAG}"
        fi
        output_csv="${RESULTS_DIR}/${file_prefix}_${WORKLOAD_TAG}_${name,,}.csv"

        echo "  Setting: ${name} (batch=${batch_size}, fields=${field_num}, seq=${seq_len})"

        python "${PERFTEST_PY}" --backend_config="${CONFIG_YAML}" --backend="${backend}" \
            --controller_backend="${CONTROLLER_BACKEND}" \
            --device="${DEVICE}" \
            --global_batch_size="${batch_size}" --field_num="${field_num}" --seq_len="${seq_len}" \
            --num_test_iterations="${NUM_TEST_ITERATIONS}" \
            --head_node_ip="${HEAD_NODE_IP}" --worker_node_ip="${WORKER_NODE_IP}" \
            --size_label="${name}" \
            --output_csv="${output_csv}" \
            "${OVERRIDE_ARGS[@]}" \
            "${EXTRA_META_ARGS[@]}" \
            ${COMPLEX_FLAG}

        sleep 10
    done
done

# ---- Ray baseline ----
if [[ "${RUN_RAY_BASELINE}" == "true" ]]; then
    echo "=========================================="
    echo "Testing backend: Ray (baseline)"
    echo "=========================================="
    RAY_GROUP_ARGS=()
    if [[ -n "${GROUP}" ]]; then
        RAY_GROUP_ARGS+=("--group=${GROUP}")
    fi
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
            "${RAY_GROUP_ARGS[@]}" \
            ${COMPLEX_FLAG}
    done
fi

# ---- Draw figures ----
python "${SCRIPT_DIR}/draw_figure.py" --results_dir="${RESULTS_DIR}" --drop_worst="${DROP_WORST}"

echo ""
echo "All tests completed!"
