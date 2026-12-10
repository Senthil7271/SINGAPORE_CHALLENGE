# ECM 2027 Galbot Chamber Service — Stage 4 Progress & Failure Analysis Report

Branch: `step3-chamber-cleaning`
Target competition score (Stages 1–4): `10/13`
Current Stage 4 milestone: **`2/6`** (`6/13` fixture-seeded total on seed 1: `4a_sponge_picked_up` + `4b_wipe_floor`, `0.0 N` robot–fixture collision force)

---

## 1. Repository Folder Overview

| Folder | Purpose |
|---|---|
| `1/` | Environment setup, asset recovery, and Stage 1/2/3 run scripts (`1/run_ecm.sh`). |
| `2/` | Successful `2/2` chamber-opening replay video. |
| `3/` | Organizer demonstration source and SHA-256 checksum (`3/source.json`). |
| `4/` | Pinned checkpoint manifests and action-head updates. |
| `5/` | Earlier simulation videos organized by original numbering. |
| `6/` | Index of previous archives and recovery material. |
| `7/` | Chronological Stage 1–3 runs (`Run-01`..`Run-25`) with camera videos and scores. |
| `8/` | Two-arm development summary and camera review images. |
| `9/` | Validated Stage 1 implementations (`9/validated-seed-1/`, `9/validated-recovery/`). |
| `ECM Setup Procedure/` | Official Isaac Lab / Arena evaluator (`robofinals_tasks/chamber_service_task.py`), Galbot embodiment (`galbot.py`), and assets. |
| `ECM-2027-Work/` | Prior Stage 1–3 workspace artifacts. |
| `assets/` | Shared competition asset references. |
| `stage4/` | **Stage 4 chamber cleaning policy, geometric/kinematic planner, collision-aware transit, local fixture runner, telemetry, and tests.** |

---

## 2. Summary of What Has Been Achieved So Far

1. **Isolated Isaac Sim 6.0.1 / Isaac Lab runtime verification (`smoke-jcAk1V`)**:
   - Confirmed imports and assets resolve strictly from the `dev2` checkout (`/home/dev2/ECM-NVIDIA-ISSAC/ECM Setup Procedure/`), with `19`-value Galbot mobile action space and `dt = 0.02 s` (`50 Hz`).
   - Verified prerequisite Stages 1–3 fixture seeding (`process_score = 4/13`, `lid_open = 0.999991`) and active RGB streams (`first_person_camera_rgb`, `left_hand_camera_rgb`, `right_hand_camera_rgb`).
2. **Reliable sponge localization, pickup, and grasp verification**:
   - Top-down turquoise segmentation (`localize_sponge` with `cv2.connectedComponentsWithStats` fallback) + `tabletop_grasp` + `VERIFY_GRASP` consistently earns `4a_sponge_picked_up: true` with `~8–12 mm` grasp retention error.
3. **Left-arm stowing & guarded bimanual transit (`stage4/transit.py`, `stage4/robot_bounds.json`)**:
   - Extracted USD collision envelopes for `base_link`, `leg_link1..5`, `head_link2`, `left_arm_link1..7`, `right_arm_link1..7`, and `Table291`.
   - Enforced verified `LEFT_STOW` convergence before base motion, compact high `RIGHT_CARRY` pose (`pose([.168, -.376, 1.536], [.040, .995, .028, .088])`), and swept-envelope route planning (`RETRACT_TO_CLEAR_CORRIDOR` → `TRANSIT_TO_CHAMBER` → `DOCK_AT_WIPE_STATION`) that docks at `y ≈ -0.88` with `0.0 N` collision force.
4. **Safe above-rim prepose (`phase3-approach-Ea874a`)**:
   - `VERIFY_ABOVE_RIM_POSE` converges directly over the chamber cavity (`self.chamber @ self.plan.above`), settling with `above_rim_ready: true` and `0.0 N` robot–fixture contact across all `2,887` ticks.
5. **Verified floor wiping (`phase3-floor-jNU1a2`)**:
   - Completed `CROSS_RIM` → `WIPE_FLOOR` (`precontact` → `contact` → `-0.05 m` stroke away from center pedestal `Chamber001_Collider32` → `retract` → `exit_bridge`) in `3,302` ticks with `0.0 N` robot–fixture force, `1.10 s` continuous floor contact (threshold `0.50 s`), earning **`4b_wipe_floor: true`** (`Stage 4 = 2/6`, fixture-seeded overall `6/13`).
6. **Offline verification (`stage4/tests/test_stage4.py`)**:
   - All 8 unit tests pass (`python3 -m unittest discover -s stage4/tests -v`), and `python3 -m stage4.preview` renders the offline kinematic preview (`stage4/media/stage4-offline-preview.mp4`).

---

## 3. Chronological Log of Failed Methods, Collisions & Root Causes

Every failure encountered from baseline through the `2/6` milestone, its exact telemetry/visual diagnosis, and how it was resolved:

### Run 1: `seed1-sgdQzW` (Baseline before Phase 3 transit guard)
- **Outcome**: `process_score = 5/13` (`Stage 4 = 1/6`: `4a_sponge_picked_up = true`). Aborted at **tick 465** in `APPROACH_CHAMBER` (`phase 1`) by the `30 N` safety stop (`Robot–fixture collision guard: 140.3 N` against chamber).
- **Root Cause**: The left arm remained extended over the packing box (`left_cmd_w ≈ [-0.079, -0.548, 1.016]` in `phase3-diagnosis/reconstruction.json`) during lateral base translation (`+x → -x`).
- **Colliding Link**: `left_gripper` collided with the chamber front-right wall/corner (`Chamber001_Collider4` and `Chamber001_Collider34`), directly visible in `seed1-sgdQzW/left_hand_camera_rgb-review.png` and `phase3-diagnosis/left_hand_camera_rgb.png`.
- **Fix**: Added `STOW_LEFT_ARM` and `VERIFY_LEFT_STOW` using `LEFT_STOW` from organizer HDF5 row 1350 before any base velocity is issued, plus `robot_clouds` / `Transit.route` collision checks.

### Run 2: `phase3-approach-AmLzNq`
- **Outcome**: Crashed at environment startup before tick 0.
- **Root Cause**: `sim.create_rigid_contact_view` sensor-path pattern issue in early `Telemetry.__init__`.
- **Fix**: Updated `Telemetry.__init__` in `stage4/telemetry.py` to fall back to per-body `create_rigid_contact_view` queries when `sensor_paths` does not match `sensor_count`.

### Run 3: `phase3-approach-dAjIHs`
- **Outcome**: `4/13` (`Stage 4 = 0/6`), stopped in `RECOVERY` (`no stable tabletop sponge estimate`).
- **Root Cause**: Under RTX camera exposure, blue floor/grid fragments entered the projected ROI of `localize_sponge`, causing the whole-mask bounding box to exceed `[0.15, 0.085] m` and be rejected.
- **Fix**: Added a `cv2.connectedComponentsWithStats` blob-filtering fallback in `localize_sponge()` (`stage4/controller.py`) that selects the coherent sponge-sized component closest to `[0.05, 0.10] m`.

### Run 4: `phase3-approach-r1AeI2`
- **Outcome**: `5/13` (`Stage 4 = 1/6`), stopped at tick 801 (`VERIFY_CARRY_CLEARANCE` → `RECOVERY`: `No swept-envelope base route: ('right_arm_link5', 'Chamber001_Collider11')`).
- **Root Cause**: The earlier right carry pose (`z ≈ 1.24`) hung `right_arm_link5` at front-wall height (`Chamber001_Collider11`), and `Transit.route` lacked sufficient backward docking offsets.
- **Fix**: Raised carry Z and expanded `Transit.route` docking `offset` search down to `-0.38 m`.

### Run 5: `phase3-approach-Sozoks`
- **Outcome**: Reached tick 1404 in `RETRACT_TO_CLEAR_CORRIDOR` (`0.0 N` force), terminated early before finishing transit.
- **Root Cause**: Tight wrist convergence checks (`at_safe_pose` at `0.018 m / 0.105 rad`) during base acceleration reset `self.stable = 0` repeatedly.
- **Fix**: Used `0.025 m / 0.12 rad` hold band during base transit legs (`RETRACT_TO_CLEAR_CORRIDOR`, `TRANSIT_TO_CHAMBER`, `DOCK_AT_WIPE_STATION`).

### Run 6: `phase3-approach-DO8yDQ`
- **Outcome**: `5/13` (`Stage 4 = 1/6`). Completed `STOW_LEFT_ARM`, `ESTABLISH_RIGHT_CARRY_POSE`, `RETRACT_TO_CLEAR_CORRIDOR`, `TRANSIT_TO_CHAMBER`, and `DOCK_AT_WIPE_STATION` with `0.0 N` force, then failed at **tick 1783** in `VERIFY_ABOVE_RIM_POSE` (`held-tool swept-volume check failed`), followed by `21.2 N` chamber contact on `right_arm_link7` in `RECOVERY`.
- **Root Causes (3 compounding bugs)**:
  1. `RIGHT_CARRY = pose([.435, -.224, 1.324], ...)` extended `+0.435 m` forward in root X, forcing `Transit.route` to back off to `offset = -0.38` (`base_y = -1.14`), from which `floor.contact` was unreachable by `0.137 m` in IK.
  2. `VERIFY_ABOVE_RIM_POSE` commanded a hardcoded `entry_sponge` height of `z = 1.245` (`wrist z ≈ 1.206`), leaving only ~6 mm clearance above the front rim (`z = 1.1516`). Under ~19 mm IK tracking lag, `wrist_colliders` entered `Chamber001_Collider11/19/22/24/8`.
  3. In `RECOVERY`, `recover()` returned `right` each tick, re-commanding the sagging measured pose and ratcheting `right_arm_link7` downward onto the front rim.
- **Fixes**:
  - Replaced `RIGHT_CARRY` with a compact carry pose (allowing `offset = -0.12` docking), changed `VERIFY_ABOVE_RIM_POSE` to target `self.chamber @ self.plan.above` directly, and latched `self.recovery_hold` in `RECOVERY`.

### Run 7: `phase3-approach-3mGWQt`
- **Outcome**: `5/13` (`Stage 4 = 1/6`). Completed transit and docked at `y = -1.010` (`0.0 N`), then hit the `30 N` guard at **tick 1862** in `VERIFY_ABOVE_RIM_POSE` (`Robot–fixture collision guard: 72.2 N` on **`right_arm_link3`**).
- **Root Cause**: Testing with a mid-height compact carry (`pose([.286, -.351, 1.325], ...)`) kept the simulator's DLS IK in an elbow-down branch (`right_arm_link3/4` at `z ≈ 1.05–1.16`). During diagonal motion to `floor.above`, `right_arm_link3` (upper arm) swung into the front-right corner of the chamber (`Chamber001_Collider11/19/34`).
- **Fix**: Replayed the exact 1-step DLS IK branch from `GALBOT_CFG.init_state` and USD joint limits (`galbot_one_golf.usda`) to find a **high compact carry pose** `RIGHT_CARRY = pose([.168, -.376, 1.536], [.040, .995, .028, .088])`. This keeps `right_arm_link3..7` high above the rim, docks cleanly at `offset = -0.12` (`y ≈ -0.88`), maintains `> 35 mm` obstacle clearance along `dock → above`, and passes **`phase3-approach-Ea874a`** with `0.0 N` force.

### Run 8: `phase3-floor-wdp3Gu`
- **Outcome**: `6/13` (`Stage 4 = 2/6`: `4a_sponge_picked_up = true`, `4b_wipe_floor = true`, `0.0 N` robot–fixture force across 4,138 ticks, `17.58 s` floor contact), but `outcome.json` marked `passed: false` (`timed out in WIPE_FLOOR`).
- **Root Cause**: `WIPE_FLOOR` phase 0 required `arrived(right, goal, 0.008)` (`< 8 mm` wrist tracking error). Under PhysX floor contact + `~8–11 mm` grasp offset along `-X_wrist`, steady-state tracking error was `~23–28 mm`, preventing advancement from phase 0 (`pre → contact`) to phase 1 (`stroke`).
- **Fix**: Relaxed `wipe()` arrival tolerances in `stage4/controller.py` to `0.032 m` + `contact_proxy` held for 8 ticks (phase 0), `0.035 m` (phase 1), and `0.022 m` (retract/exit).

### Run 9: `phase3-floor-9JHN0L`
- **Outcome**: `6/13` (`Stage 4 = 2/6`: `4b_wipe_floor = true` earned in phase 1 at `0.80 s` floor contact), then failed `safe_carry` at **tick 3143** (`held-tool swept-volume check failed`), followed by `30.2 N` on `right_gripper_r_finger_link` at **tick 3228** during `RECOVERY`.
- **Root Cause**:
  1. The `+0.05 m` forward floor stroke (`y = -0.379 → -0.329`) moved into the Y-span of the center pedestal (`Chamber001_Collider32`, `y in [-0.3616, -0.1366]`); lateral floor-friction drift (`+2 cm` in `+X`) brought `wrist_colliders` into `Collider32`.
  2. When `safe_carry` rejected `right` at `tick 3143`, `recover()` held `right` pinned against the floor, loading `right_gripper_r_finger_link` up to `30.2 N`.
- **Fix**:
  - Updated `Geometry.plan()` in `stage4/planner.py` for `"floor"` to stroke backward (`-0.05 m`, `y = -0.379 → -0.429`), staying completely clear in front of `Collider32`.
  - Added a `+0.06 m` upward lift fallback in `recover()` (`stage4/controller.py`) if `safe_carry(right, goal, allowed)` fails.

### Run 10: `phase3-floor-jNU1a2` (**PASSED**)
- **Outcome**: `EXIT_CODE=0`, `passed: true`, `limit: "floor"`, `completed_passes: ["floor"]`, **`Stage 4 = 2/6`**, fixture-seeded total **`6/13`**, `0.0 N` max robot–fixture collision force across all `3,302` ticks, `1.10 s` floor contact, `lid_open = 0.999991`, `max grasp error = 11.82 mm`.

### Runtime Environment Failures Diagnosed & Resolved
1. **EULA prompt hang (`phase3-approach-GqJ3wu`)**: Headless Kit prompted on stdin for EULA acceptance; resolved by setting `OMNI_KIT_ACCEPT_EULA=YES`.
2. **X11 / GLX startup failure (`mtZFJX`, `dfJXU7`)**: `X Error of failed request: GLXBadFBConfig`; resolved by using `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json` and `xvfb-run -a -s "-screen 0 1280x720x24 +extension GLX"`.
3. **Cold `RtPso` shader compilation (`yQDlLu`)**: Compiling shaders from scratch took >15 min; resolved by copying an isolated copy of the pre-warmed `cache/`, `kit-cache/`, and `kit-user/cache/` into each run directory (~55 s startup).
4. **Startup thread-pool futex deadlock (`PhVMkB`)**: Spawning 30 threads under concurrent GPU/CPU load stalled at startup; resolved by setting `ROBOFINALS_EVAL_CPU_THREADS=8`.

---

## 4. Verified Output Video & Telemetry Locations

*(Stored under `.ecm-local/stage4-runtime/`, which is gitignored by `/.ecm-local/`.)*

- **Passing Seed-1 Floor Cleaning Run (`phase3-floor-jNU1a2`, `Stage 4 = 2/6`, `6/13`)**:
  - Head RGB: `.ecm-local/stage4-runtime/phase3-floor-jNU1a2/run/episodes/20261210T194729Z_43a5469de0/env_0000/episode_000000/first_person_camera_rgb.mp4`
  - Left wrist RGB: `.ecm-local/stage4-runtime/phase3-floor-jNU1a2/run/episodes/20261210T194729Z_43a5469de0/env_0000/episode_000000/left_hand_camera_rgb.mp4`
  - Right wrist RGB: `.ecm-local/stage4-runtime/phase3-floor-jNU1a2/run/episodes/20261210T194729Z_43a5469de0/env_0000/episode_000000/right_hand_camera_rgb.mp4`
  - Metrics & telemetry: `.ecm-local/stage4-runtime/phase3-floor-jNU1a2/run/metrics.json`, `outcome.json`, `telemetry.jsonl`
- **Passing Seed-1 Approach Run (`phase3-approach-Ea874a`)**:
  - Head RGB: `.ecm-local/stage4-runtime/phase3-approach-Ea874a/run/episodes/20261210T184126Z_0f7de97020/env_0000/episode_000000/first_person_camera_rgb.mp4`
  - Left wrist RGB: `.ecm-local/stage4-runtime/phase3-approach-Ea874a/run/episodes/20261210T184126Z_0f7de97020/env_0000/episode_000000/left_hand_camera_rgb.mp4`
  - Right wrist RGB: `.ecm-local/stage4-runtime/phase3-approach-Ea874a/run/episodes/20261210T184126Z_0f7de97020/env_0000/episode_000000/right_hand_camera_rgb.mp4`
- **Checked-in Seed-1 Floor Cleaning Recordings & Metrics (`stage4/media/floor-run-seed1/`, `Stage 4 = 2/6`, `6/13`)**:
  - Head RGB (`22M`): `stage4/media/floor-run-seed1/first_person_camera_rgb.mp4`
  - Left wrist RGB (`3.3M`): `stage4/media/floor-run-seed1/left_hand_camera_rgb.mp4`
  - Right wrist RGB (`4.0M`): `stage4/media/floor-run-seed1/right_hand_camera_rgb.mp4`
  - Official metrics & outcome: `stage4/media/floor-run-seed1/metrics.json`, `stage4/media/floor-run-seed1/outcome.json`
- **Offline Kinematic Preview (checked into git)**:
  - `stage4/media/stage4-offline-preview.mp4` and `stage4/media/stage4-offline-preview.png`

---

## 5. Next Steps

1. Validate the remaining four chamber walls (`x_neg`, `x_pos`, `y_neg`, `y_pos`) and sponge return (`--limit all`) with 1-step DLS / `robot_clouds` clearance checks before running physics.
2. Re-verify across additional seeds (`--seed 2`, `--seed 3`, etc.) to confirm robustness to sponge placement and base reset jitter.
3. Integrate the Stage 3 → Stage 4 handoff with the teammate's Stage 1–3 policy for end-to-end `10/13` competition evaluation.
