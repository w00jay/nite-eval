#!/usr/bin/env bash
# Nightly evaluation runner for nite-eval
#
# Starts all servers (target + judges), runs the eval pipeline, generates
# report, and cleans up all servers on exit.
#
# Usage:
#   # Interactive (foreground):
#   ./scripts/run_nightly.sh
#
#   # Unattended (background):
#   nohup ./scripts/run_nightly.sh > results/nightly.log 2>&1 &
#
#   # With specific models:
#   NITE_MODELS="qwen3.5-9b" ./scripts/run_nightly.sh
#
#   # Continue an interrupted run from its checkpoint:
#   NITE_RESUME="run-20260830-231628" ./scripts/run_nightly.sh
#
# Prerequisites:
#   - UV environment set up (uv sync)
#   - GGUF models in expected paths
#
# Environment variables:
#   NITE_MODELS       Space-separated model list (default: all from config)
#   NITE_DIMENSION    Filter to one dimension (default: all)
#   NITE_DIFFICULTY   Filter to one difficulty (default: all); with NITE_DIMENSION
#                     it picks out a single task for a pilot, e.g. agentic + easy
#   NITE_RESUME       Resume a run by ID, e.g. run-20260830-231628
#   NITE_CONFIG       Config path (default: config/eval_config.yaml)
#   NITE_TARGET_GPU   GPU ID for target llama-swap (default: 1)
#   NITE_JUDGE_GPU    GPU ID for judge servers (default: 2)
#   NITE_SANDBOX_REBUILD  0 = only warn about a sandbox image not built from
#                     the current Dockerfile, instead of rebuilding it
#   NITE_HEARTBEAT_URL  Healthchecks.io / Better Stack heartbeat URL (optional).
#                     Pinged on success, <url>/fail on any non-zero exit.
#   NITE_HEARTBEAT_START  1 to also ping <url>/start (Healthchecks.io only)
#
# Exit codes: 0 healthy run, 3 run finished but unhealthy (see the report's
# "Run health" section), 2 API budget cap reached, 130 interrupted, 1 setup error.
#
# For the scheduled nightly run use scripts/nightly_scheduled.sh, which adds a
# clean-checkout check, a fast-forward pull and a dated log file.

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

# Load .env if present (paths, GPUs, ports)
if [ -f "$PROJECT_DIR/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    . "$PROJECT_DIR/.env"
    set +a
fi

# shellcheck source=lib/heartbeat.sh
. "$PROJECT_DIR/scripts/lib/heartbeat.sh"

# Config
TARGET_GPU="${NITE_TARGET_GPU:-${TARGET_GPU:-1}}"
JUDGE_GPU="${NITE_JUDGE_GPU:-${JUDGE_GPU:-2}}"
CONFIG="${NITE_CONFIG:-config/eval_config.yaml}"
LLAMA_SERVER="${LLAMA_SERVER_BIN:?LLAMA_SERVER_BIN not set — copy .env.example to .env}"
# The judges get their own binary so rebuilding llama.cpp for a new target
# model does not silently change the judges' numerics too. Unset = same binary
# as before this setting existed.
JUDGE_LLAMA_SERVER="${JUDGE_LLAMA_SERVER_BIN:-$LLAMA_SERVER}"
LLAMA_SWAP="${LLAMA_SWAP_BIN:?LLAMA_SWAP_BIN not set — copy .env.example to .env}"
LLAMA_SWAP_CONFIG="config/llama_swap_config.yaml"
JUDGE_MODEL_DIR="${JUDGE_MODEL_DIR:?JUDGE_MODEL_DIR not set — copy .env.example to .env}"
REWARD_MODEL="${JUDGE_MODEL_DIR%/}/${REWARD_MODEL_FILE:-RewardAnything-8B-v1.Q6_K.gguf}"
FLOW_MODEL="${JUDGE_MODEL_DIR%/}/${FLOW_MODEL_FILE:-Flow-Judge-v0.1.Q6_K.gguf}"
TARGET_PORT="${TARGET_PORT:-9070}"
REWARD_PORT="${REWARD_PORT:-9091}"
FLOW_PORT="${FLOW_PORT:-9092}"

if [ ! -f "$LLAMA_SWAP_CONFIG" ]; then
    echo "ERROR: $LLAMA_SWAP_CONFIG not found."
    echo "Copy config/llama_swap_config.example.yaml to $LLAMA_SWAP_CONFIG and edit paths."
    exit 1
fi

# Track what we started (only clean up what we own)
STARTED_TARGET=""
STARTED_REWARD=""
STARTED_FLOW=""

cleanup() {
    echo ""
    echo "=== Cleaning up ==="
    for desc_pid in \
        "llama-swap:$STARTED_TARGET" \
        "reward-anything:$STARTED_REWARD" \
        "flow-judge:$STARTED_FLOW"; do
        local desc="${desc_pid%%:*}"
        local pid="${desc_pid##*:}"
        if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
            echo "Stopping $desc (PID $pid)"
            kill "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
        fi
    done
    echo "Cleanup complete"
}

# Every exit path, including `set -e` failures and signals, reports to the
# heartbeat. INT/TERM turn into an exit so the EXIT trap runs once with a
# meaningful code (systemd stops a unit with SIGTERM).
on_exit() {
    local rc=$?
    trap - EXIT
    cleanup
    local report
    report=$(ls -t results/runs/*.md 2>/dev/null | head -1) || true
    heartbeat_finish "$rc" "exit $rc${report:+; latest report $report}"
    exit "$rc"
}
trap on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "=== nite-eval nightly runner ==="
echo "Time: $(date -u '+%Y-%m-%d %H:%M UTC')"
echo "Project: $PROJECT_DIR"
echo "Config: $CONFIG"
echo ""

heartbeat_ping start

mkdir -p results

# --- Verify GPU assignment before loading anything ---
# A stale llama-server from a previous run holding the target GPU, or judges
# pinned to the same card as the model under evaluation, silently ruins a run:
# it completes, writes scores, and the latency numbers are garbage.
echo "Checking GPU assignment..."
if [ -z "${TARGET_GPU_UUID:-}" ] || [ -z "${JUDGE_GPU_UUID:-}" ]; then
    echo "ERROR: TARGET_GPU_UUID and JUDGE_GPU_UUID must be set in .env"
    echo "       Available GPUs:"
    nvidia-smi -L | sed 's/^/         /'
    exit 1
fi
if [ "$TARGET_GPU_UUID" = "$JUDGE_GPU_UUID" ]; then
    echo "ERROR: TARGET_GPU_UUID and JUDGE_GPU_UUID are the same GPU."
    echo "       Judges would contend with the model under evaluation for VRAM."
    exit 1
fi
for uuid in "$TARGET_GPU_UUID" "$JUDGE_GPU_UUID"; do
    if ! nvidia-smi -L | grep -q "$uuid"; then
        echo "ERROR: GPU $uuid not present on this host."
        nvidia-smi -L | sed 's/^/         /'
        exit 1
    fi
done
# Warn about pre-existing llama processes — they hold VRAM we are about to need.
# -x matches the process NAME; -f would also match this script's own shell
# wrapper, whose command line contains the pattern string, so every run would
# warn about a stale process that does not exist.
# pgrep -c prints the count AND exits 1 when it is zero, hence the `|| true`.
STALE_SERVER=$(pgrep -xc llama-server 2>/dev/null) || true
STALE_SWAP=$(pgrep -xc llama-swap 2>/dev/null) || true
STALE=$(( ${STALE_SERVER:-0} + ${STALE_SWAP:-0} ))
if [ "$STALE" -gt 0 ]; then
    echo "WARNING: $STALE llama-server/llama-swap process(es) already running."
    echo "         They hold VRAM and may be pinned to the wrong GPU:"
    nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader | sed 's/^/         /'
fi
echo "GPU assignment OK (target=${TARGET_GPU_UUID}, judge=${JUDGE_GPU_UUID})"

# --- Build missing or stale coding sandbox images ---
# Each image is labelled with the sha256 of the Dockerfile it came from. An
# image without the label, or with another hash, was built from something other
# than the checkout's Dockerfile (an older build from a then-unpinned base, or
# a Dockerfile edited since) and is rebuilt. NITE_SANDBOX_REBUILD=0 only warns.
# They are local-only tags, so a pruned one does not stop the run: each coding
# task fails alone with "pull access denied" and scores 0.00. That lost the
# whole coding dimension of run-20261204-060611. Build from the repo's
# Dockerfile.sandbox-* before any model loads; with the images present this is
# one `docker image inspect` per image. The orchestrator re-checks and refuses
# to start if one is still missing.
if [ -z "${NITE_DIMENSION:-}" ] || [ "$NITE_DIMENSION" = "coding" ]; then
    if docker info > /dev/null 2>&1; then
        echo "Checking coding sandbox images..."
        for image in $(sed -n 's/^  image: *//p' tasks/coding/*.yaml | sort -u); do
            name="${image%%:*}"
            dockerfile="Dockerfile.sandbox-${name#nite-eval-}"
            want="$(sha256sum "$dockerfile" | cut -d' ' -f1)"
            if docker image inspect "$image" > /dev/null 2>&1; then
                have="$(docker image inspect --format \
                    '{{ index .Config.Labels "nite-eval.dockerfile-sha256" }}' "$image" 2>/dev/null)" || have=""
                if [ "$have" = "$want" ]; then
                    continue
                fi
                if [ "${NITE_SANDBOX_REBUILD:-1}" != "1" ]; then
                    echo "WARNING: $image was not built from the current $dockerfile (NITE_SANDBOX_REBUILD=0, using it anyway)"
                    continue
                fi
                echo "Rebuilding $image: not built from the current $dockerfile..."
                # A failed rebuild (registry down, no network) keeps the old
                # image rather than losing the night; the orchestrator warns.
                docker build -f "$dockerfile" -t "$image" \
                    --label "nite-eval.dockerfile-sha256=$want" . \
                    > "results/build-${name}.log" 2>&1 \
                    || echo "WARNING: rebuilding $image failed, using the old image — see results/build-${name}.log"
                continue
            fi
            echo "Building missing $image from $dockerfile..."
            docker build -f "$dockerfile" -t "$image" \
                --label "nite-eval.dockerfile-sha256=$want" . \
                > "results/build-${name}.log" 2>&1 || {
                echo "ERROR: building $image failed — see results/build-${name}.log"
                exit 1
            }
        done
        echo "Sandbox images OK"
    else
        echo "WARNING: no Docker daemon — every coding task will fail with sandbox_unavailable"
    fi
fi

# --- Start target llama-swap if not running ---
echo "Checking target server on :$TARGET_PORT..."
if curl -sf "http://127.0.0.1:$TARGET_PORT/health" > /dev/null 2>&1; then
    echo "Target llama-swap already running on :$TARGET_PORT"
else
    echo "Starting llama-swap on :$TARGET_PORT..."
    "$LLAMA_SWAP" \
        --config "$LLAMA_SWAP_CONFIG" --listen ":$TARGET_PORT" \
        > "results/llama-swap.log" 2>&1 &
    STARTED_TARGET=$!
    echo "llama-swap started (PID $STARTED_TARGET)"

    # Wait for ready
    deadline=$((SECONDS + 30))
    while [ $SECONDS -lt $deadline ]; do
        if curl -sf "http://127.0.0.1:$TARGET_PORT/health" > /dev/null 2>&1; then
            echo "Target llama-swap ready"
            break
        fi
        sleep 1
    done
    if ! curl -sf "http://127.0.0.1:$TARGET_PORT/health" > /dev/null 2>&1; then
        echo "ERROR: llama-swap failed to start within 30s"
        exit 1
    fi
fi

# --- Start judge servers if not running ---
if [ "$JUDGE_LLAMA_SERVER" = "$LLAMA_SERVER" ]; then
    echo "Judges use the target's llama-server; set JUDGE_LLAMA_SERVER_BIN in .env to pin them to their own build."
fi
start_judge() {
    local model_path="$1"
    local port="$2"
    local name="$3"
    local gpu_override="${4:-}"

    if curl -sf "http://127.0.0.1:$port/health" > /dev/null 2>&1; then
        echo "$name already running on :$port"
        _STARTED_PID=""
        return 0
    fi

    echo "Starting $name on :$port (GPU ${gpu_override:-$JUDGE_GPU_UUID})..."
    local gpu="${gpu_override:-${JUDGE_GPU_UUID:-${NITE_JUDGE_UUID:-$JUDGE_GPU}}}"
    # --no-cache-prompt (scoring epoch 6): a judge's reply must not depend on the
    # request before it. --reasoning off --reasoning-budget 0 (cut-over 1, change 1):
    # no hidden reasoning; the request also sends enable_thinking false
    # (eval_config.yaml judge.chat_template_kwargs). A judge found already running
    # above keeps its own flags.
    CUDA_VISIBLE_DEVICES="$gpu" "$JUDGE_LLAMA_SERVER" \
        -m "$model_path" \
        --port "$port" \
        -ngl 999 --ctx-size 4096 -np 1 --no-webui --no-cache-prompt \
        --reasoning off --reasoning-budget 0 \
        > "results/${name}.log" 2>&1 &

    _STARTED_PID=$!
    echo "$name started (PID $_STARTED_PID)"

    # Wait for ready
    local deadline=$((SECONDS + 120))
    while [ $SECONDS -lt $deadline ]; do
        if curl -sf "http://127.0.0.1:$port/health" > /dev/null 2>&1; then
            echo "$name ready"
            return 0
        fi
        sleep 1
    done

    echo "ERROR: $name failed to start within 120s"
    kill "$_STARTED_PID" 2>/dev/null || true
    _STARTED_PID=""
    exit 1
}

# Judges default to the same GPU. Both together take ~11.4GB of the 3060's 12GB,
# so a larger judge model or a judge --ctx-size above 4096 will not fit. Set
# REWARD_GPU_UUID / FLOW_GPU_UUID in .env to split them across cards; the P40
# sits idle during evals and has 24GB. Splitting affects judge latency, not
# score comparability — the P40 is excluded from evals because target timings
# must stay comparable, which does not apply to judges.
start_judge "$REWARD_MODEL" "$REWARD_PORT" "reward-anything" "${REWARD_GPU_UUID:-}"
STARTED_REWARD="$_STARTED_PID"

start_judge "$FLOW_MODEL" "$FLOW_PORT" "flow-judge" "${FLOW_GPU_UUID:-}"
STARTED_FLOW="$_STARTED_PID"

echo ""
echo "=== Starting evaluation ==="
echo ""

# Build orchestrator args
ORCH_ARGS=(--config "$CONFIG")
if [ -n "${NITE_MODELS:-}" ]; then
    # shellcheck disable=SC2086
    ORCH_ARGS+=(--models $NITE_MODELS)
fi
if [ -n "${NITE_DIMENSION:-}" ]; then
    ORCH_ARGS+=(--dimension "$NITE_DIMENSION")
fi
if [ -n "${NITE_DIFFICULTY:-}" ]; then
    ORCH_ARGS+=(--difficulty "$NITE_DIFFICULTY")
fi
# Resume a checkpointed run. The orchestrator has always supported --resume, but
# this script could not pass it, so continuing an interrupted run meant starting
# the servers by hand.
if [ -n "${NITE_RESUME:-}" ]; then
    ORCH_ARGS+=(--resume "$NITE_RESUME")
fi

# Run evaluation. Under `set -e` a non-zero exit used to end the script on this
# line, so the exit code and report listing below never printed for exactly the
# runs that needed them.
set +e
uv run python -m nite_eval.orchestrator "${ORCH_ARGS[@]}"
EXIT_CODE=$?
set -e

echo ""
echo "=== Evaluation complete ==="
echo "Exit code: $EXIT_CODE"
if [ "$EXIT_CODE" -eq 3 ]; then
    echo "Run finished but is UNHEALTHY; the report's \"Run health\" section says why."
fi
echo "Time: $(date -u '+%Y-%m-%d %H:%M UTC')"

# List generated reports
echo ""
echo "Reports:"
ls -la results/runs/*.md 2>/dev/null || echo "  (none)"

exit $EXIT_CODE
