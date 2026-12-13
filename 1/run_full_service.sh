#!/usr/bin/env bash
set -euo pipefail

visible=false
if [[ "${1:-}" == --vnc ]]; then
  visible=true
  shift
  if [[ -z "${DISPLAY:-}" ]]; then
    printf 'Run --vnc from a terminal on the graphical desktop so DISPLAY is set.\n' >&2
    exit 2
  fi
fi

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
sim="${ECM_RUNTIME_PROJECT:-/root/ECM-NVIDIA-ISSAC/ECM Setup Procedure}"
work="${ECM_FULL_SERVICE_WORK:-$repo/.ecm-local/full-service}"
upstream="$work/upstream"
revision=149d9a30aef92526bed51d89a0c750ad98a362fb
mkdir -p "$work"
if [[ ! -d "$upstream/.git" ]]; then
  git clone --depth 1 --branch step3-chamber-cleaning \
    https://github.com/Senthil7271/SINGAPORE_CHALLENGE.git "$upstream"
fi
upstream="$(realpath -e "$upstream")"
if ! actual_revision="$(git --git-dir="$upstream/.git" rev-parse --verify HEAD)"; then
  printf 'Could not verify the cloned upstream repository at %s.\n' "$upstream" >&2
  exit 1
fi
if [[ "$actual_revision" != "$revision" ]]; then
  printf 'The full-service integration requires upstream commit %s. This clone is at %s.\n' \
    "$revision" "$actual_revision" >&2
  exit 1
fi

run="$(mktemp -d "$work/service-XXXXXXXX")"
printf 'Full-service run directory: %s\n' "$run"
runtime_env=(
  OMNI_KIT_ACCEPT_EULA=YES OMNI_KIT_ALLOW_ROOT=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
  VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json
  "PYTHONPATH=$sim:$sim/vendor/isaaclab_arena"
)
privilege=()
if [[ ! -x "$sim/.venv/bin/python" ]]; then privilege=(sudo); fi
kit_args="--/renderer/multiGpu/enabled=false --/app/asyncRendering=false --/app/asyncRenderingLowLatency=false --/omni/replicator/asyncRendering=false --/exts/isaacsim.core.throttling/enable_async=false"
if "$visible"; then
  display_env=("DISPLAY=$DISPLAY")
  if [[ -n "${XAUTHORITY:-}" ]]; then display_env+=("XAUTHORITY=$XAUTHORITY"); fi
  if [[ -n "${XDG_RUNTIME_DIR:-}" && ${#privilege[@]} -eq 0 ]]; then
    display_env+=("XDG_RUNTIME_DIR=$XDG_RUNTIME_DIR")
  fi
  launch=(env "${runtime_env[@]}" "${display_env[@]}")
  video_args=(--viz kit --keep-open "--kit_args=$kit_args")
else
  launch=(env -u DISPLAY "${runtime_env[@]}" xvfb-run -a)
  video_args=(--viz none --experience isaaclab.python.headless.rendering.kit
    "--kit_args=--no-window $kit_args")
fi
"${privilege[@]}" "${launch[@]}" bash -c '
  sim="$1"; script="$2"; output="$3"; upstream="$4"
  shift 4
  cd "$sim" || exit
  exec "$sim/.venv/bin/python" "$script" --output "$output" --upstream "$upstream" \
    --layout "$sim/robofinals/data/assets/Scene/scene04_1.usd" --enable_cameras "$@"
' bash "$sim" "$repo/11/full-service/run_full_service.py" "$run/episode" "$repo" \
  "${video_args[@]}" "$@" \
  2>&1 | tee "$run/client.log"

"${privilege[@]}" "$sim/.venv/bin/python" "$repo/1/merge_stage_cameras.py" \
  "$run/episode" "$run/full-service.mp4" --log "$run/client.log" --full-service
printf 'Full-service video: %s\n' "$run/full-service.mp4"
