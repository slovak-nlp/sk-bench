#!/bin/bash
set -euo pipefail
# Multi-node evaluation entry point: joins every node in SLURM_JOB_NODELIST
# into a single Ray cluster (head on the first node), then runs the usual
# container/run-eval.sh evaluation from the head only. run-eval.sh itself
# re-enters the same container image and picks up RAY_ADDRESS to attach to
# the cluster.
#
# Designed to be invoked via srun from a SLURM batch script that requested
# --nodes=N where N > 1.  Every node runs this script; only the head node
# proceeds to the eval.
#
# Usage: run-eval-multinode.sh <model-name> <ray-head-ip-address> [extra eval args...]
#
# The <ray-head-ip-address> argument is the IPv4 address of the first node in
# SLURM_JOB_NODELIST, resolved by the SLURM script (see
# your multi-node SLURM batch script).  Run from the repository root.

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <model-name> <ray-head-ip> [additional-args...]" >&2
    exit 1
fi

SCRIPT_DIR=$(dirname "$(realpath "$0")")
source "$SCRIPT_DIR/container-env.sh"

MODEL_NAME="$1"
HEAD_IP="$2"
OTHER_ARGS=("${@:3}")
CHOME="${APPHOME:-$HOME/apphome}"
RAY_PORT=6379

# Distinguish head vs workers using the SLURM-assigned hostname each srun
# task is bound to.
NODE_HOST=$(hostname -s)
HEAD_NODE=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)

echo "[$NODE_HOST] Multi-node eval for $MODEL_NAME (head=$HEAD_NODE @$HEAD_IP, port=$RAY_PORT)"

# Ray entry point inside the container.
#
# Two venvs compete here:
#   * $CHOME/venv   — the apphome venv, whose console scripts may carry
#                     absolute host-path shebangs that do not resolve
#                     inside apptainer.
#   * ./.venv       — the uv-managed repo venv that every existing entry
#                     script uses via `uv run`; its shebangs are relative to
#                     /home/sk-bench, which is exactly where --bind puts the
#                     repo inside the container, so they work.
#
# We also cannot rely on /usr/bin/python3 inside the image: it's a bare 3.12
# with no ray installed.  So use the
# repo venv's interpreter directly to drive the ray console script.
RAY_PY="/home/sk-bench/.venv/bin/python3"
RAY_CMD=("$RAY_PY" -c 'import sys; from ray.scripts.scripts import main; sys.exit(main())')

# Note: deliberately no --bind for hf-cache.  The model cache lives in
# $CHOME/.cache/huggingface, already exposed via --home; binding a separate
# cache dir would shadow the in-progress download and fail outright when the
# bind source doesn't exist.
"$CONTAINER_CMD" instance start \
    --nv \
    --home "$CHOME" \
    --bind "$(pwd):/home/sk-bench" \
    --env VIRTUAL_ENV="$CHOME/venv" \
    --env PATH="/usr/local/cuda/bin:/usr/local/cuda/lib64:$CHOME/.local/bin:$CHOME/venv/bin:$PATH" \
    --env HF_TOKEN="${HF_TOKEN:-}" \
    "$CHOME/cuda.sif" \
    "eval_node_$SLURM_JOB_ID"
# Node-local Triton cache: with apptainer --home pointing at a
# network-filesystem apphome, every Ray worker on every node would share
# ~/.triton/cache, and concurrent kernel compiles
# race: one worker reads (or removes) another's in-flight _kv_kernel.json
# and the engine dies with FileNotFoundError from triton's compile cache.
# Give each node its own job-unique cache under /tmp (host /tmp is bind-mounted
# into every apptainer instance, so the value is valid on both sides).
export TRITON_CACHE_DIR="/tmp/triton-${SLURM_JOB_ID}-${NODE_HOST}"
mkdir -p "$TRITON_CACHE_DIR"
echo "[$NODE_HOST] TRITON_CACHE_DIR=$TRITON_CACHE_DIR"


cleanup() {
    # Skip the noisy `ray stop` if the instance never came up (early failure).
    if "$CONTAINER_CMD" instance list 2>/dev/null | grep -q "eval_node_$SLURM_JOB_ID"; then
        "$CONTAINER_CMD" exec "instance://eval_node_$SLURM_JOB_ID" \
            "${RAY_CMD[@]}" stop --force 2>/dev/null || true
        "$CONTAINER_CMD" instance stop "eval_node_$SLURM_JOB_ID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

if [[ "$NODE_HOST" == "$HEAD_NODE" ]]; then
    echo "[$NODE_HOST] Starting Ray head on $HEAD_IP:$RAY_PORT"
    # Ray workers inherit the raylet env, NOT the eval container's PATH
    # (flashinfer JIT on a worker fails with "ninja" not found when
    # $CHOME/venv/bin is absent from its PATH), and flashinfer
    # defaults its JIT workspace to ~/.flashinfer on the shared network
    # home — same cross-node compile race the Triton cache had.  Give
    # workers the full tool PATH and a node-local flashinfer workspace.
    "$CONTAINER_CMD" exec \
        --env TRITON_CACHE_DIR="$TRITON_CACHE_DIR" \
        --env PATH="/usr/local/cuda/bin:/usr/local/cuda/lib64:$CHOME/.local/bin:$CHOME/venv/bin:$PATH" \
        --env FLASHINFER_WORKSPACE="$TRITON_CACHE_DIR/flashinfer" \
        "instance://eval_node_$SLURM_JOB_ID" \
        "${RAY_CMD[@]}" start \
        --head \
        --node-ip-address="$HEAD_IP" \
        --port="$RAY_PORT" \
        --num-gpus="$SLURM_GPUS_ON_NODE" \
        --disable-usage-stats

    # The eval's vLLM startup will block until the workers register, and
    # srun keeps the worker step alive (the GPU gate below additionally
    # ensures the cluster is fully formed before the engine reads it).
    # Export RAY_ADDRESS so the eval inside run-eval.sh attaches to this
    # cluster instead of starting a fresh one.
    # vLLM workers discover each other over this address; pin it to the same
    # interface Ray is using so NCCL/NCCL-socket traffic stays on the IPoIB
    # fabric instead of whatever hostname -i happened to resolve first.
    # Attach vLLM to the cluster via the GCS endpoint, not the ray:// client
    # proxy.  Ray Client ('ray://<host>:10001') is a legacy compat layer that
    # vLLM's own ray.init() hits as ConnectionAbortedError("Proxy failed to
    # Connect to backend") under Ray 2.56.  Passing
    # the GCS address lets Ray use its direct Cython GCS client instead.
    export VLLM_HOST_IP="$HEAD_IP"
    export RAY_ADDRESS="$HEAD_IP:$RAY_PORT"
    # Disable Ray's "uv run" runtime_env hook (ray_constants.RAY_ENABLE_UV_RUN_RUNTIME_ENV,
    # default True).  With it enabled, Ray sees the driver was launched via
    # `uv run` and tries to replicate that on workers by invoking `uv` on each
    # node — but `uv` isn't on the container image's PATH, so every worker
    # spawn dies with "bash: line 1: exec: uv: not found".
    # Workers already share the same cuda.sif + repo bind + .venv as the
    # driver, so no runtime_env packaging is needed in the first place.
    export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
    # Gate the eval until every node's GPUs are registered with the GCS.
    # Otherwise vLLM's engine can read cluster_resources() while only the
    # head's GPUs are visible ("Tensor parallel size exceeds available
    # GPUs"), hang before issuing its placement-group request, and deadlock
    # with all GPUs idle.  The worker's `ray start` returning does NOT guarantee its
    # resources are in cluster_resources() yet, so poll explicitly.
    EXPECTED_GPUS=$(( SLURM_JOB_NUM_NODES * SLURM_GPUS_ON_NODE ))
    echo "[$NODE_HOST] Waiting for $EXPECTED_GPUS GPUs to register with Ray..."
    for attempt in $(seq 1 60); do
        # One ray.init can deadlock against the GCS client.  Bound every
        # attempt so the gate always makes progress.
        REGISTERED_GPUS=$(timeout 60 "$CONTAINER_CMD" exec \
            "instance://eval_node_$SLURM_JOB_ID" \
            "$RAY_PY" -c "import ray; ray.init(address='$RAY_ADDRESS'); print(int(ray.cluster_resources().get('GPU', 0)))" \
            2>/dev/null | tail -n1) || REGISTERED_GPUS=0
        if [[ "$REGISTERED_GPUS" == "$EXPECTED_GPUS" ]]; then
            echo "[$NODE_HOST] Cluster ready: $REGISTERED_GPUS GPUs registered."
            break
        fi
        if [[ $attempt -eq 60 ]]; then
            echo "[$NODE_HOST] ERROR: only $REGISTERED_GPUS/$EXPECTED_GPUS GPUs registered after 5 minutes." >&2
            exit 1
        fi
        sleep 5
    done
    echo "[$NODE_HOST] Launching eval with RAY_ADDRESS=$RAY_ADDRESS VLLM_HOST_IP=$VLLM_HOST_IP"
    bash "$SCRIPT_DIR/run-eval.sh" "$MODEL_NAME" \
        --distributed-executor-backend ray \
        "${OTHER_ARGS[@]}"
else
    # Workers must wait for the head's GCS to accept connections.  Retry the
    # join until the head responds (typically <2 min, but give it slack for a
    # slow filesystem on the first container start).
    echo "[$NODE_HOST] Waiting for Ray head at $HEAD_IP:$RAY_PORT..."
    for attempt in $(seq 1 60); do
        if "$CONTAINER_CMD" exec "instance://eval_node_$SLURM_JOB_ID" \
                bash -c "</dev/tcp/$HEAD_IP/$RAY_PORT" 2>/dev/null; then
            break
        fi
        if [[ $attempt -eq 60 ]]; then
            echo "[$NODE_HOST] ERROR: Ray head did not come up after 5 minutes." >&2
            exit 1
        fi
        sleep 5
    done

    NODE_IP=$(hostname -i | awk '{print $1}')
    echo "[$NODE_HOST] Joining Ray cluster at $HEAD_IP:$RAY_PORT as $NODE_IP"
    # Same as head: workers need the tool PATH (ninja for flashinfer JIT)
    # and a node-local flashinfer JIT workspace.
    WORKER_RC=0
    "$CONTAINER_CMD" exec \
        --env VLLM_HOST_IP="$NODE_IP" \
        --env TRITON_CACHE_DIR="$TRITON_CACHE_DIR" \
        --env RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 \
        --env PATH="/usr/local/cuda/bin:/usr/local/cuda/lib64:$CHOME/.local/bin:$CHOME/venv/bin:$PATH" \
        --env FLASHINFER_WORKSPACE="$TRITON_CACHE_DIR/flashinfer" \
        "instance://eval_node_$SLURM_JOB_ID" \
        "${RAY_CMD[@]}" start \
        --address="$HEAD_IP:$RAY_PORT" \
        --node-ip-address="$NODE_IP" \
        --num-gpus="$SLURM_GPUS_ON_NODE" \
        --block \
        --disable-usage-stats || WORKER_RC=$?
    # --block returns nonzero when the head tears the cluster down
    # (`ray stop --force` in the head's cleanup trap), which is the normal
    # end-of-eval path, not a worker failure.
    # The head task's exit code carries the eval's success; the worker task
    # must not fail the srun step on expected teardown.
    echo "[$NODE_HOST] Ray worker --block finished with rc=$WORKER_RC (nonzero is expected on head teardown)"
    exit 0
fi
