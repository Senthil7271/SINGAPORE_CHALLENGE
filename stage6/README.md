# Stage 6 movement replay

The local Isaac Sim evaluator awarded **1/1 for Stage 6** using a left-hand panel push. The lid went from 85.6° open to 0°, stayed closed through the evaluator’s one-second hold, and the replacement finished 4.7 mm from the seat reference. The recorded starting state and the first 12 score points isolate Stage 6 from Stages 1–5.

The replay uses batch 2 episode `ChamberServiceTask_1793168616115074`. I selected it because the Galbot approaches from the left flank, pushes the outer panel with the left hand, and withdraws as in [the supplied reference](../06-egocentric.mp4). The supplied clip is a separate visual reference. The replay starts at organizer action row 4220, after replacement placement and before the flank approach. It restores row 4219 once, converts the wrist rotations, and follows the recorded base path with pose feedback. The robot drives the lid through live PhysX contact. [Pinned organizer dataset](https://huggingface.co/datasets/sgeaichallenge/ecm2027_sim_data/tree/b53d7a5b1ff5e9b401d2e0cb1cd4f138e9afbb59)

| Artifact | Contents |
|---|---|
| [Movement HDF5](media/dataset-replay/movement.hdf5) | 294 organizer steps at 50 Hz with source actions, joint targets, proprioception, scene states, and the replay starting state |
| Isaac Sim video | [Robot POV](media/dataset-replay/first_person_camera_rgb.mp4), [left wrist](media/dataset-replay/left_hand_camera_rgb.mp4), and [right wrist](media/dataset-replay/right_hand_camera_rgb.mp4) |
| [Evaluator metrics](media/dataset-replay/metrics.json) | Stage 6 closure point and isolated episode termination |
| [Outcome](media/dataset-replay/outcome.json) | Dataset provenance, fixture setup, and final measurements |
| [Telemetry](media/dataset-replay/telemetry.jsonl.gz) | Live lid angle, seat error, robot contact forces, and source and simulator base/wrist positions |

Peak robot–lid contact was 307 N in the camera run. Monitored robot contact with the chamber body and table, and unintended wafer contact, were 0 N. This run validates the simulation replay. The autonomous controller’s 30 N contact guard is a separate acceptance criterion and this trajectory exceeds it.

## Reproduce the replay

Run from the repository root with the installed Isaac Sim Python environment. For a root-owned install, run the launcher from a shell with access to that environment.

```bash
repo="$PWD"
archive="$repo/.ecm-local/ChamberServiceTask_1793168616115074.tar.gz"
mkdir -p "$repo/.ecm-local"
curl -fL --retry 2 -o "$archive" \
  'https://huggingface.co/datasets/sgeaichallenge/ecm2027_sim_data/resolve/b53d7a5b1ff5e9b401d2e0cb1cd4f138e9afbb59/Roco_ChamberTask/batch2/ChamberServiceTask_1793168616115074.tar.gz'

cd "$repo/ECM Setup Procedure"
export PYTHONPATH="$repo:$PWD/vendor/isaaclab_arena:$PWD"
export OMNI_KIT_ACCEPT_EULA=YES
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
isaac_python='/root/ECM-NVIDIA-ISSAC/ECM Setup Procedure/.venv/bin/python'

xvfb-run -a "$isaac_python" -m stage6.replay "$archive" \
  --output "$repo/.ecm-local/stage6-replay" --viz none \
  --experience isaaclab.python.headless.kit \
  --kit_args='--no-window --/renderer/multiGpu/enabled=false'
```

The runner verifies the downloaded archive against its SHA-256 checksum. Use a fresh output directory for each replay. To record the three cameras, add `--record --enable_cameras` and select `isaaclab.python.headless.rendering.kit`. To regenerate `movement.hdf5`, add `--export-only` and omit the Isaac launcher options.

## Experimental autonomous closure

The [guarded autonomous controller](GUARDED_AUTONOMOUS.md) has its own evaluator results and reproduction command.
