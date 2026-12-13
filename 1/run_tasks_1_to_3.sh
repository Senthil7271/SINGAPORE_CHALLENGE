#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ECM_SEED="${ECM_SEED:-42}"
export ECM_SERIALIZE_SHADER_COMPILES="${ECM_SERIALIZE_SHADER_COMPILES:-0}"
export ECM_POLICY_TIMEOUT="${ECM_POLICY_TIMEOUT:-2100}"
export ECM_VISION_POLICY_DIR="$repo/ECM Setup Procedure/examples/policy_docker"
export ECM_COMBINE_STAGE_VIDEO=1
exec bash "$repo/1/run_ecm.sh" vision --extract --park-lid --pack --robust-align \
  --lid-release organizer-contact --max-steps 2800 "$@"
