#!/usr/bin/env bash
# start.sh — Entrypoint for the Isaac ROS navigation container.
#
# Sources the ROS 2 workspace and launches the full navigation stack
# (Visual SLAM + Object Detection + Nav2).
set -euo pipefail

# ---- Logging helper --------------------------------------------------------
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }

# ---- Source ROS 2 ----------------------------------------------------------
log "Sourcing ROS 2 Humble setup ..."
# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash

# Source the Isaac ROS workspace overlay if it exists
if [ -f /opt/ros/humble/install/setup.bash ]; then
    # shellcheck disable=SC1091
    source /opt/ros/humble/install/setup.bash
fi

# ---- Verify models exist ---------------------------------------------------
PERCEPTION_ENGINE="/opt/models/perception_fp16.engine"
NAVIGATION_ENGINE="/opt/models/navigation_fp16.engine"

for engine in "$PERCEPTION_ENGINE" "$NAVIGATION_ENGINE"; do
    if [ ! -f "$engine" ]; then
        log "WARNING: TensorRT engine not found: $engine"
    fi
done

# ---- Download latest models from S3 if requested ---------------------------
if [ "${DOWNLOAD_MODELS:-false}" = "true" ]; then
    log "Downloading latest models from S3 ..."
    MODEL_S3_PATH="${MODEL_S3_PATH:-s3://pai-workshop/models/tensorrt/}"
    aws s3 sync "$MODEL_S3_PATH" /opt/models/ --quiet || \
        log "WARNING: S3 model download failed – using existing models"
fi

# ---- Configure DDS ---------------------------------------------------------
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
log "ROS_DOMAIN_ID=${ROS_DOMAIN_ID}  RMW=${RMW_IMPLEMENTATION}"

# ---- Launch navigation stack -----------------------------------------------
log "Launching Isaac ROS navigation stack ..."
exec ros2 launch /opt/launch/navigation.launch.py \
    perception_engine:="$PERCEPTION_ENGINE" \
    navigation_engine:="$NAVIGATION_ENGINE" \
    params_file:="/opt/config/navigation_params.yaml" \
    "$@"
