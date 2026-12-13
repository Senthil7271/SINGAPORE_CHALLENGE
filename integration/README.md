# Chamber replacement and closure

`ChamberServiceTail.step(obs)` accepts the released Galbot observation dictionary at 50 Hz and returns the standard 19-value action. Instantiate it at the Stage 3 → Stage 4 handoff, or pass `cleaning_complete=True` after the validated Stage 4 policy has returned the sponge and retracted. Each call commands both wrists and the base. The current controller owns the robot until the handoff predicate is satisfied. Instantiate a new policy for each episode.

## Demonstration reference

The supplied `05-egocentric.mp4` shows the right hand picking up the replacement from its shallow tray, lifting it by its transverse handle and carrying it into the chamber. `06-egocentric.mp4` shows the left wrist closing the lid from the chamber flank, which is the reference for the current closure controller. The table below describes the cached organizer recording for `ChamberServiceTask_1793077412860260`, including its rear-panel contact. The cached LeRobot Parquet and its RGB streams preserve the original HDF5 joint observations and action rows according to the organizer's conversion report. They were reviewed in place.

| Reference | Frames at 30 FPS | Observed technique |
|---|---:|---|
| Organizer head RGB and action data | 3320–3347 | Approach the right half of the transverse handle |
| Organizer head RGB and action data | 3347–3510 | Close, lift, and move laterally above the rim |
| Organizer head RGB and action data | 3510–3640 | Lower into the cavity, then release at row 3627 |
| Organizer head RGB and action data | 3650–3830 | Move around the negative-X side to the rear of the hinge |
| Organizer head RGB and action data | 3830–3890 | Contact the outer panel with an open right gripper and withdraw |

The sample rate describes the video, and the controller runs at the evaluator's 20 ms step. The policies calculate wrist targets from RGB features, calibrated Galbot FK, and the released scene geometry. The demonstration rows supply pose and route seeds.

## Released local evaluator

- Stage 5 starts once Stages 1–3 and all six Stage 4 points have latched. Pickup requires the part Z to rise at least 10 mm above its minimum observed Z.
- Placement requires a 3D center error of at most 50 mm and a linear speed of at most 0.05 m/s for at least 1 continuous second after the lift point. The reference is the original part's settled pose at 0.5 s. The local placement award uses center position and speed.
- Stage 6 starts once both Stage 5 points have latched. Closure requires a normalized lid opening of at most 0.005 and an angular rate of at most 0.1 rad/s for 1 continuous second. All points latch for the remainder of the episode.
- With all 13 points the simulator automatically resets. The local runner retains the last physical sample before reset and requires retraction and seated wafer evidence separately.
- These conditions describe the released repository evaluator. A separate competition-server result requires a competition evaluation submission.

## Running

From the repository root, use the existing Isaac Sim environment.

```bash
repo="$PWD"
cd "$repo/ECM Setup Procedure"
export PYTHONPATH="$repo:$PWD/vendor/isaaclab_arena:$PWD"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 ECM27_EVAL_ENDPOINT=
export OMNI_KIT_ACCEPT_EULA=YES
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json

.venv/bin/python -m unittest discover -s "$repo/integration/tests" -v

xvfb-run -a -s '-screen 0 1280x720x24 +extension GLX' \
  .venv/bin/python -m integration.run_local \
  --mode combined --output "$repo/.ecm-local/wafer-and-lid" \
  --headless --enable_cameras --record \
  --experience isaaclab.python.headless.rendering.kit \
  --kit_args="--no-window --/renderer/multiGpu/enabled=false"
```

Use a new output directory per run. Use `--mode stage5` or `--mode stage6` for isolated runs, and `--mode transition` to execute the unchanged Stage 4 controller before Stages 5 and 6. Every local mode arranges the first three prerequisites with the existing Stage 4 fixture. Isolated modes initialize the Stage 4 scoring prerequisites explicitly. Stage 6 isolation also places the replacement in the chamber through the fixture. The outcome records this provenance. `--diagnostic-state` allows headless tests with simulator pose access and is incompatible with recording.

Use `--mode stage45` in the same command to run Stages 4 and 5 in one episode. The cleaner must finish and earn all ten points through Stage 4 before the wafer installer takes over. The run ends once the installer verifies the placement and the evaluator has awarded both Stage 5 points. This mode leaves Stage 6 outside the run.

For an unrecorded `stage45` run, add `--render-on-demand` and keep `--enable_cameras`. During the controller loop, the runner renders when the current phase uses visual localization or verification. The controllers still use the released observation fields and the normal physics timestep.

Add `--render-every 2` for a 25 Hz local rendering cadence with the original 50 Hz policy and physics scoring. Isolated Stage 6 diagnostics can reuse a previously reached rear robot dock with `--rear-fixture /path/to/telemetry.jsonl`. That fixture is recorded in the outcome.

Each run writes `metrics.json`, `outcome.json`, and `telemetry.jsonl`. Camera-enabled recording runs additionally save head, left wrist and right wrist H.264 video streams under `episodes/`.

Run the evidence exporter from the repository root after a passing recorded run.

```bash
python3 -m integration.export_evidence .ecm-local/wafer-and-lid integration/media/stage4-to-stage6
```

Use the `stage5/media` and `stage6/media` destinations for the respective isolated runs. Use `integration/media/stage4-to-stage6` for the continuous transition run. The exporter checks the codec and duration of each stream before copying the metrics and outcome provenance.

## Physical checkpoints

The seed-1 Stage 5 diagnostic earned both replacement points. The four prerequisite stages were seeded and wafer localization consumed simulator pose in this run. The controller completed pickup, insertion, release, and wrist retraction under PhysX. The final placement error was 18.3 mm, the largest measured grasp position error was 14.9 mm, and the peak monitored robot contact with the chamber, lid, and table was 0 N.

See `stage5/media/diagnostic-seed1/` for the evaluator report and the physical summary.

The camera-driven seed-1 Stage 5 run also earned both points and retracted with 0 N of monitored robot–fixture contact. Its final visual handoff timed out even though the evaluator credited placement. The revised temporal handoff check subsequently completed on the saved RGB and proprioception trace. The recorded outcome preserves the original timeout.

The three camera streams, official score, and physical measurements are in `stage5/media/rgb-seed1/`.

Stage 6 remains experimental. The rear approach completed on the unchanged scene. During closure both the single-arm and bimanual configurations triggered the existing 30 N robot–fixture guard before closure. Slower contact, longer hinge moment arms, observed-wrist displacement limits, and a fixture start at 96.5% opening were screened in PhysX. The final bimanual trial reached 36.5 N peak finger–lid contact and ended at 96.46% normalized opening. The replacement remained seated throughout that run. The guard stayed active for all trials.

See `stage6/media/diagnostic-seed1` for the official score and the attempt summaries. The continuous Stage 4 → Stage 5 → Stage 6 validation remains pending. Its outcome record is under `integration/media/stage4-to-stage6`.

### Wafer clearance and handle closure

The wafer now rises beside its tray before translating over the chamber rim. The arm controller checks the rotating disk and handle at the measured wrist, the predicted wrist, and the commanded wrist, including intermediate poses. During lowering and unloading, the two authored seat supports are eligible for intended wafer contact. The rim and lid remain checked throughout the move.

The local runner reports wafer–chamber and wafer–lid contacts directly from PhysX. It logs contact at the seat separately from unintended wafer contact. These readings belong to the local validation runner. The competition policy uses the RGB and proprioception fields to drive the robot.

The seed-1 clearance run completed the RGB handoff and earned both Stage 5 points with 0 N of measured unintended wafer contact and 0 N monitored robot–fixture contact. PhysX reported intended wafer contact on the seat after release. The evidence folder is `stage5/media/wafer-clearance-seed1`.

The upper-handle diagnostics used a seeded rear dock and metered the grip using observed jaw position and the released binary commands. Centering the handle on the flat pads allowed the initial grasp contact below 30 N. Subsequent squeeze contact still exceeded the guard and closure remained uncredited. The latest run and prior handle trials are in `stage6/media/handle-diagnostics-seed1`.

### Left-side Stage 6

The default tail policy and local runner drive from the live Stage 5 endpoint around the front left corner to the negative-X chamber flank. The right arm stays in its travel pose while the left wrist tracks the outer handle. The closer coordinates limited sideways base travel with the hinge arc to keep the left arm within reach. The collision check uses the authored convex lid shapes during the approach, with an explicit contact allowance for the left finger pads against the selected rail.

In the first live handoff diagnostic, the robot reached the original `(-1.43, -0.12) m` dock with zero monitored contact. Left wrist joint 6 reached its limit before the pads could center on the rail. The run retained both Stage 5 points and finished with Stage 6 at 0/1. See `stage6/media/left-dock-diagnostic-seed1/` for the scores and measurements. The candidate dock is now `(-1.365, -0.07) m` with yaw `+3.4°`, with a waypoint that completes the turn before translating inward.

With the closer dock and corrected centering, the left finger made rail contact at 7.65 N. The sustained binary close command raised contact to 37.46 N on the next step and triggered the 30 N guard. The isolated run measured 0 N of unintended wafer contact. The subsequent RGB diagnostic tested a metered jaw command from the observed position.

The recorded RGB run used the released observations and a fixture-seated wafer. It reached the left dock, approached the rail, and attempted the initial pull. The lid angle stayed constant and the left finger reached 31.54 N, which tripped the unchanged guard. Unintended wafer contact remained at 0 N. The local evaluator returned 12/13 with Stage 6 at 0/1. The three recordings, score, outcome and physical summary are in `stage6/media/left-grasp-rgb-diagnostic-seed1/`.

These Stage 6 runs started from a nearly 90° fixture-seeded lid. The validated Stage 1 seed-1 run reached 62.69° in `9/README.md`. A continuous run with a physically opened lid remains unverified.

The earlier rail-grasp controller kept the left jaw closed during the pull. It started advancing the wrist as the jaw approached its measured contact position and ramped the lead along the observed hinge arc.

In the isolated continuous-grasp diagnostic, starting the advance earlier rotated the lid by 0.16° before the rail slipped out of the closed claw. Peak lid contact was 29.97 N. A 4 mm deeper grasp triggered the unchanged guard, so the controller retains the original grasp depth. Both attempts measured 0 N of unintended wafer contact and scored 0/1 for Stage 6. The measurements are in `stage6/media/closed-grasp-diagnostic-seed1/`.

## Left panel push

The default Stage 6 controller now keeps the left claw open and follows the outer panel with one finger. The route and dock are shared with the left-flank controller. The target follows the observed hinge angle from the initial open position to horizontal, with a bounded normal position lead near contact. The right arm stays in its travel pose.

The preceding deeper rail-grasp trial had already ended at the contact guard. It recorded a 176.32 N peak lid contact, 0.024° of lid rotation and zero unintended wafer contact. No further rail-grasp trial was run for the panel change.

The supplied clip shows the left fingers contacting the panel below the upper handle. The cached organizer episode shows a different right-arm push and provides a reference for the fixed open-claw command. The corresponding action log for the supplied clip was unavailable. See `stage6/media/panel-push-diagnostic-seed1/demo_reference.json` for the reviewed intervals and cached trajectory measurements.

For isolated headless contact trials, use `--mode stage6 --diagnostic-state --left-fixture /path/to/telemetry.jsonl` with telemetry from a previously reached left dock. Add `--fixture-lid-open 0.69655556` to initialize the lid near 62.69°. These runs seed the prerequisites and dock. The normal combined command runs the live Stage 5 handoff and approach without the dock fixture.

In the upright diagnostic, the panel remained at 90° through a 29.44 N peak, corresponding to an estimated 15.29 N·m closing moment. Moving the contact higher produced an estimated 16 N·m and the lid remained upright. In the partial-opening diagnostic, the fixture settled at 62.26°. The clearance-controlled push reached 54.88° before the 30 N guard stopped the run. All of these trials measured zero unintended wafer contact. Stage 6 remains uncredited.

In the live combined diagnostic, the robot earned both Stage 5 points, drove to the left dock and began the panel push. The fully upright lid stayed stationary and the unchanged guard stopped the run at 30.50 N. The final score was 12/13 with Stages 1–4 fixture-seeded and zero unintended wafer contact throughout. The evaluator metrics, outcome and compressed telemetry are in `integration/media/stage5-to-stage6-panel-diagnostic-seed1/`.

Use the normal combined command above, with `--enable_cameras --record` for evidence. The `--handle-lid` and `--legacy-panel` switches select historical rear-dock diagnostics. The left-flank route uses the regular locomotion commands.

## Organizer movement replay

The [Stage 6 movement replay](../stage6/README.md) earned the local closure point after restoring the organizer’s Stage 5 endpoint and seeding the prerequisite points. The existing autonomous panel controller remains subject to its 30 N contact guard.
