# Stage 4 chamber cleaning

`ChamberCleaner.step(obs)` consumes a dictionary from the existing
`examples.policy_docker.example_policy.decode` and returns one `float32[19]`
Galbot action. It uses the active Stage 1 example's validated FK/root-frame
conversion, absolute root-frame raw-wrist target poses in XYZW order, and the
official negative-to-close gripper convention. The local runtime adapter uses
the released gRPC observation packing and decoder in-process.

## Stage 3 handoff

Instantiate one cleaner per environment at the Stage 3 → Stage 4 transition.
The orchestrating policy should first finish packing, park both arms outside the
cleaning path with empty grippers, and bring the head into view of the sponge
pickup area by the box. The lid should remain nearly upright. The first stage
gate by itself only requires a normalized opening of 0.4. This version's
clearance geometry assumes approximately 1.0 open.

Call `cleaner.step(decoded_obs)` once per accepted 20 ms step. The cleaner
owns both arm commands and the base until the caller sees `cleaner.done`. A
new episode needs a new instance. On `RECOVERY` report `cleaner.failure`
and allow the cleaner's checked retreat or hold. Stage 5 starts only after
the tool has been returned and retracted, with sufficient confidence that
Stage 4 actually scored. `completed_passes` records executed passes, not
official awards. The policy interface carries no official score or contact flags.

The optional `fallback` adapter owns both arms when activated following a
failed pre-carry acquisition. Its `step(obs)` returns a 19-value action,
`failed` reports a terminal failure, and `grasp_transform` is initially
`None` and becomes a measured raw-right-wrist-from-sponge pose once the
handoff is verified and the left tool is clear. The handoff sequence to
implement is left acquire, lift and present in front of the body, right
pregrasp, close, confirm both-arm overlap, release and stow left, then verify
right retention and measure the relative pose. Use HDF5 rows 1113–1272 as
seeds. The fallback is disabled by default. The preserved early handoff
transform is a reference and can be rejected by the planner if it offers
insufficient pad clearance. No unvalidated two-arm transfer is run automatically.

## Motion and calibration

- The direct approach computes a top-down tabletop localization from head RGB
  and the existing calibrated head pose, then chooses the yaw of the
  100 × 50 × 30 mm sponge. The fixed table height, color/shape mask, launch
  pose, wrist pickup angle and grasp verifier are tuning seeds. The verifier
  combines the occupied right-wrist image region and driven-joint position.
- `geometry.json` contains the authored chamber collider bounds, closed lid
  vertices and pivot, sponge convex-hull vertices and open finger envelopes.
  `planner.py` adds loaded finger bounds reconstructed at organizer row 1350
  and bounded approximations for the wrist and knuckles. The contact-centered
  pose uses the projected support of the oriented sponge hull. Paths are
  sampled against conservative axis-aligned envelopes in the chamber frame.
  The intended contact face is exempted only for the sponge on the approach,
  stroke, or initial retreat. The gripper remains checked against that face.
- `reference.json` records source row ranges, sampled wrist and sponge poses,
  and base station poses in the chamber frame. The cleaner moves to its base
  station with the tool high, pauses base motion during the wipe, and makes an
  inward retreat before lifting out. It targets 0.84 s of continuous geometric
  contact proxy while executing a 50–80 mm stroke. The scorer requires real
  PhysX contact. Sample counts in the source HDF5 are not treated as video
  frame numbers or evaluator step counts.
- Dynamic tracking, base swept path, full-arm/self collision, loaded fingertip
  clearance, camera lighting, observed grasp, real lid clearance, collision
  cooking and all contact awards require runtime verification. The environment
  geometry is fixed to the released scene and static lid angle supplied at
  construction. The Stage 3 caller must establish the matching lid condition.
  This version halts on a failed route. If a recovery retreat cannot be
  checked, it holds the current pose and maintains the commanded grip.

## Offline checks and artifacts

From the repository root:

```bash
python3 -m unittest discover -s stage4/tests -v
python3 -m stage4.preview
```

Tests use NumPy and a synthetic kinematic plant. The preview adds Pillow and
FFmpeg and records the same idealized trace, including all five passes.
It does not exercise camera inference or run an evaluator.

To regenerate the checked-in data with the project dependencies available:

```bash
python -m stage4.extract_geometry
python -m stage4.extract_reference /absolute/path/galbot_success.hdf5 stage4/reference.json
```

Verify the official tarball hash against `3/source.json` before extracting
the HDF5. The geometry extractor uses OpenUSD, not Isaac Sim.

## Future isolated runtime run

Run only once the pinned Python 3.12 runtime is accessible to `dev2` and a
GPU/display slot is available. The fixture uses an in-process environment, so
it requires no listener and cannot collide with the teammate's gRPC port.
It keeps its scene changes in memory, never writes the original USD, and
requires the unchanged scorer to earn the prerequisite four points normally.
It records RGB only with `--record`.

```bash
repo=/home/dev2/ECM-NVIDIA-ISSAC
sim_python="/absolute/path/to/isaac-python312/bin/python"
stage4_runtime_dir="$(mktemp -d /tmp/ecm-stage4-runtime.XXXXXX)"
cd "$repo/ECM Setup Procedure"
ECM27_EVAL_ENDPOINT= PYTHONPATH="$repo:$PWD" XDG_CACHE_HOME="$stage4_runtime_dir/cache" \
  xvfb-run -a "$sim_python" -m stage4.run_local \
  --output "$stage4_runtime_dir/run" --seed 1 --record \
  --enable_cameras --experience isaaclab.python.headless.rendering.kit \
  --kit_args="--no-window --/renderer/multiGpu/enabled=false"
```

The first runtime check is whether the lid remains upright at the end of
bootstrap and the four official prerequisite points are present. Inspect
`telemetry.jsonl` for sponge position, lid opening, pairwise contact, face
timers, and points. The runner requires `6/6` in `metrics.json` plus a
completed set-down trajectory. Repeat with a varied seed after validating the
first run. The optional recordings are under `episodes/`.

### Shared-runtime smoke and diagnostics

The user's shared Python can be passed as `sim_python` without activating
or writing to that environment. Include the local Arena vendor directory in
`PYTHONPATH` before editable package locations. Use
`PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1` and set Kit's portable root,
shader cache and log file under the run directory. Keep Xvfb, TMPDIR and all
XDG paths separate from the teammate's processes.

Use `--smoke-only` for fixture qualification. It writes the evaluator source,
asset root, 19-value action dimension, timestep, camera shapes, settled part
reference, packed component position, and prerequisite score to `smoke.json`.
During a cleaning run, `telemetry.jsonl` also records the sponge rotation,
right-gripper opening, retention error, wrist tracking error, the local
robot–chamber/lid/table force guard, and official contact timers. The provisional
guard stops at 30 N between the robot and a monitored fixture. Sponge–chamber
contact is tracked separately because it is the intended wiping contact.

## Phase 3 guarded approach

The controller now verifies the left stow and right carry pose before issuing
a base command. The signed raw-wrist pose seeds are taken from organizer
HDF5 rows 1350 (left) and 1320 (right). The base backs into a front corridor,
moves laterally, aligns its heading, and docks. Each candidate segment is
sampled against authored chamber, hinged lid, and table collider bounds.
The checked envelope uses the observed Galbot body and arm FK, explicit
open/loaded gripper bounds, and the predicted held sponge. These bounds are
conservative approximations of the PhysX shapes. The arm-motion check uses
a short damped FK prediction and the 30 N local physics guard remains active.

The local runner defaults to `--limit approach`. It terminates after the
measured wrist reaches and settles at the above-rim entry pose. Use
`--limit floor` only after a qualifying approach run. That mode stops after
floor retraction and requires the official floor point. `--limit all` is the
full cleaning experiment. Read `outcome.json` in addition to process status
because Kit can return shell status zero on shutdown after a guard stop.

`reconstruct_run.py` joins archived action and telemetry records when an
earlier run lacks measured base and left wrist state. Its base estimate uses
the documented command smoothing and fits the measured right-wrist XY near
collision. The reconstructed left trajectory is a target, not a historical
measurement. New diagnostic rows include measured base, FK wrist poses, raw
command targets, and per-link fixture contacts when PhysX exposes them.

## Phase 4 X-negative wall cleaning

- `planner.py` searches steeper high-wrist tilts `(1.2, 1.4, 1.7, 2.0, .70, .35, 0.)`
  and inverted roll ordering with a `4 mm` press depth for `x_neg` (`floor`
  unchanged at `1 mm`) so the right arm avoids `Collider19/22` and maintains
  positive PhysX contact on `Chamber001_Collider5` even after sponge slip
  inside the gripper during `WIPE_FLOOR`.
- `controller.py` adds:
  - a straight-back un-dock step in `VERIFY_CARRY_CLEARANCE` when `face_index > 0`
    and post-floor arm creep narrows stationary transit margin below `18 mm`
    while `>= 2 mm` clear,
  - tighter zero-velocity hysteresis (`< 14 mm`, `< 0.035 rad`) inside
    `base_command` around the `22 mm` / `0.060 rad` alignment gate so rotational
    docking to `x_neg` (`80.48°`) does not chatter at the `0.060 rad` edge, and
  - exemption of `right_gripper` from the 1-step Jacobian lookahead check during
    active `WIPE_STATES` contact phases (where `Geometry.safe_carry` already
    checks `HAND` with a `4 mm` margin against all chamber colliders).
- `run_local.py` supports `--limit x_neg`, requiring `floor` and `x_neg` passes,
  `4a_sponge_picked_up`, `4b_wipe_floor`, `4b_wipe_wall_x_neg`, and active
  sponge retention (`holding`).

Validated seed-1 camera run (`stage4/media/xneg-run-seed1/`):

- Official score: `7/13` total (`Stage 4 = 3/6`, `1a`, `1b`, `2`, `3`, `4a`, `4b_wipe_floor`, `4b_wipe_wall_x_neg`).
- Completed passes: `["floor", "x_neg"]`, stopped at `STOW_LEFT_ARM` with sponge held above the rim (`right_wrist_z = 1.470 m`).
- Continuous contact: `floor = 1.14 s`, `wall_x_neg = 0.76 s`.
- Max robot–fixture collision force: `0.0 N` (`chamber: 0.0`, `lid: 0.0`, `table: 0.0`).
- Max grasp position error: `12.93 mm`.

## Phase 5 Full 5-Surface Chamber Cleaning (`y_neg`, `y_pos`, `x_pos`)

All remaining walls (`y_neg`, `y_pos`, `x_pos`) were implemented using demonstration-guided reference trajectories from `04-egocentric.mp4` (30 fps, `0..3569`) and Hugging Face `sgeaichallenge/ecm2027_sim_data` (`Roco_ChamberTask_LeRobot_v30/batch2/ChamberServiceTask_1793077412860260`, 30 fps 1:1 with `file-000.parquet` rows `0..3956`) combined with `stage4/reference.json`:

- **Cleaning order (`planner.py` `ORDER`)**: `("x_pos", "floor", "x_neg", "y_neg", "y_pos")`. Running `x_pos` before `floor` avoids the `-9.3 mm` axial sponge compression observed during downward floor pressing (`dpos_mm = [-9.3, +0.5, -0.4]`), preserving unbroken `x_pos` contact while subsequent passes (`floor`, `x_neg`, `y_neg`, `y_pos`) remain solidly above `0.50 s`.
- **Wall-specific docking, orientation & depth (`planner.py`)**:
  - `x_pos`: env station `[-0.597, -0.890, 0.032]`, yaw `100.0°`, `roll = +pi/2`, `tilt = 0.65`, `z + 0.05`, `depth = 0.0040`, and `0.45` SLERP from `precontact` toward `RIGHT_CARRY` at `above`/`exit_pose` to keep `CROSS_RIM` rotational tracking tight while clearing `Chamber001_Collider32`.
  - `y_neg`: env station `[-0.300, -0.920, 0.032]`, yaw `170.0°`, `depth = 0.0055`.
  - `y_pos`: env station `[-0.650, -0.840, 0.032]`, yaw `92.0°`, `roll = pi`, `tilt = 0.65`, `z + 0.13`, `depth = 0.0030`.
- **Controller & return completion (`controller.py`)**:
  - `0.12 rad` transit angular leash and `0.115 rad` above-rim right-wrist gate prevent IK steady-state lag (`~0.10 rad`) from stalling `VERIFY_ABOVE_RIM_POSE` on `x_pos`.
  - Contact-stall advance in `wipe()` `phase 0/1` (`blocked` tolerance `0.045 m` when `commanded` reaches `goal` after `120` ticks; `stroke_ticks` fallback at `.048 m`).
  - `RETURN_SPONGE` descends via `raised(drop, .22, True)` -> `raised(drop, .10, True)` before opening the gripper over the pickup spot and retracting `+0.15 m` (`RETRACT -> COMPLETE`).
- **Local dev-runner options (`run_local.py`)**: `--fast-physx` (no-camera PhysX screening mode using privileged state, strictly dev-only) and `--faces` subset selector, leaving `--limit all --enable_cameras --record` 100% pure-RGB.

### Synchronized Demonstration & Authored Parameter Reference

| Surface / Phase | HF `ChamberServiceTask_...0260` Rows (Time at 30 fps) | `04-egocentric.mp4` Frames (30 fps) | Authored Base EnvXY / Yaw | Entry Above-Rim Wrist EnvXYZ | Authored Chamber Wipe Stroke `(x, y, z)` |
|---|---|---|---|---|---|
| Pickup / Handoff | `1250..1400` (`41.7..46.7 s`) | `147` (`4.9 s`) | Tabletop seed `[0.35, -0.98]`, `90°` | Direct tabletop approach | Top-down grasp & verify |
| `x_pos` wall | `2740..2810` (`91.3..93.7 s`) | `1900..2260` (`63.3..75.3 s`) | `(-0.597, -0.890)`, `100.0°` | `(-0.418, -0.497, +1.443)` | `(+0.292, -0.059, +0.059) -> (+0.292, -0.119, +0.059)` |
| `floor` | `2424..2482` (`80.8..82.7 s`) | `442..737` (`14.7..24.6 s`) | `(-0.664, -0.741)`, `92.7°` | `(-0.744, -0.387, +1.558)` | `(-0.213, -0.120, -0.130) -> (-0.213, -0.170, -0.130)` |
| `x_neg` wall | `1500..1650` (`50.0..55.0 s`) | `885..1327` (`29.5..44.2 s`) | `(-0.913, -0.863)`, `80.5°` | `(-0.596, -0.384, +1.503)` | `(-0.297, -0.126, +0.027) -> (-0.297, -0.066, +0.027)` |
| `y_neg` wall | `2960..3000` (`98.7..100.0 s`) | `1455..1770` (`48.5..59.0 s`) | `(-0.300, -0.920)`, `170.0°` | `(-0.696, -0.368, +1.515)` | `(-0.245, -0.298, -0.014) -> (-0.185, -0.298, -0.014)` |
| `y_pos` wall | `1860..1980` (`62.0..66.0 s`) | `2350..2530` (`78.3..84.3 s`) | `(-0.650, -0.840)`, `92.0°` | `(-0.473, -0.234, +1.445)` | `(+0.050, +0.304, +0.072) -> (+0.110, +0.304, +0.072)` |
| Sponge return | `3350..3956` (`111.7..131.9 s`) | `3245..3540` (`108.2..118.0 s`) | Back to `pickup_station` | Lift `1.38 m` -> `z + 0.22` -> `z + 0.10` | Release & retract `+0.15 m` -> `COMPLETE` |

### Validated Seed-1 Camera-Enabled Result (`stage4/media/all-faces-run-seed1/`)

*Fixture-seeded development validation (local fixture pre-populates Stages 1–3; not an integrated Stage 1–4 competition result):*

- Official score: `10/13` total (`Stage 4 = 6/6`; `1a_lid_lifted_1cm`, `1b_lid_stable_open`, `2_part_lifted_1cm`, `3_part_in_box_stable`, `4a_sponge_picked_up`, `4b_wipe_wall_x_pos`, `4b_wipe_floor`, `4b_wipe_wall_x_neg`, `4b_wipe_wall_y_neg`, `4b_wipe_wall_y_pos` all `true`).
- Outcome: `passed = true`, `state = COMPLETE`, `stop_reason = null`, `completed_passes = ["x_pos", "floor", "x_neg", "y_neg", "y_pos"]` (`12,032` policy ticks / `240.64 s` simulated controller run, `episode_steps = 12228`).
- Continuous PhysX contact durations (`>= 0.50 s` required): `x_pos = 0.98 s` (`49` ticks), `floor = 1.06 s` (`53` ticks), `x_neg = 3.88 s` (`194` ticks), `y_neg = 3.96 s` (`198` ticks), `y_pos = 6.70 s` (`335` ticks).
- Max robot–fixture unintended collision force: `0.0 N` (`chamber: 0.0`, `lid: 0.0`, `table: 0.0`).
- Max grasp position error while held: `19.51 mm`; final returned sponge pose `[0.3515, -0.5030, 0.8001]` (`held_policy = false`), retracted `right_wrist_z = 1.0957 m`.
- Recordings & artifacts: `stage4/media/all-faces-run-seed1/{first_person_camera_rgb.mp4,left_hand_camera_rgb.mp4,right_hand_camera_rgb.mp4,metrics.json,outcome.json}` (run telemetry in `.ecm-local/stage4-runtime/final-all-cam-seed1/out/telemetry.jsonl`).

