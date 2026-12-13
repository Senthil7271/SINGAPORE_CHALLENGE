# Experimental guarded Stage 6 closure

## Fully open test

With `--allow-lid-load`, the live installer handed off at 90.0° and the autonomous controller closed the lid to 0°. The evaluator awarded **2/2 for Stage 5 and 1/1 for Stage 6**. Peak intentional lid load was 141.1 N. Measured lid contact by other links and unintended wafer contact were both 0 N. The wafer center moved at most 0.17 mm after installation. Stages 1–4 were fixture-seeded. [Evaluator metrics](media/autonomous-upright-load-seed1/metrics.json) · [Outcome](media/autonomous-upright-load-seed1/outcome.json) · [Physics telemetry](media/autonomous-upright-load-seed1/telemetry.jsonl.gz)

In this local Isaac Sim mode, the 30 N runtime stop excludes left fingertip contact on the lid during the push phase. The position-and-force controller uses a higher loading target near upright and reduces it as the lid descends. The runtime still monitors all contact, applies the original threshold to other lid contacts and fixtures, and checks for unintended wafer contact. The geometric collision checks continue to allow only designated left-pad and lid-collider pairs.

## Partial-opening tests with the original force guard

A continuous Isaac Sim run earned **2/2 for Stage 5 and 1/1 for Stage 6**. The robot installed the replacement, navigated to the left flank, and closed the lid with its left fingertips. The measured contact peak was **20.0 N**, and the lid settled at 0° after the wrist retracted. Unintended wafer contact was 0 N and the wafer center moved at most 0.03 mm after the Stage 5 handoff. [Evaluator metrics](media/guarded-combined-seed1/metrics.json) · [Outcome](media/guarded-combined-seed1/outcome.json) · [Physics telemetry](media/guarded-combined-seed1/telemetry.jsonl.gz)

The fixture prepared Stages 1–4 and started the lid at 70.0°. The lid was at 59.2° when the live installer handed off. Gravity moved it further during the flank approach, and the first left-finger load over 1 N occurred at 40.7°. Local PhysX supplied the live pose and contact measurements. Each Stage 6 force sample represents a 5 ms physics step.

Isolated tests started with a seated wafer and a lid at 62.3° after initialization. The robot drove from its own initial pose in each test, earned **1/1** on two seeds, and peaked at 16.0 N and 10.8 N respectively. [Seed 1 outcome and telemetry](media/guarded-autonomous-seed1/) · [Seed 2 outcome](media/guarded-autonomous-seed2/outcome.json)

## Controller

`GuardedLeftPush` implements the strategy demonstrated in `06-egocentric.mp4` and the [organizer replay](README.md). It stows both arms, follows collision-checked base waypoints, and makes a final docking adjustment from the measured hinge angle. An authored lid model defines the reachable contact point, normal, and Cartesian wrist pose at each update. The right arm stays parked outside the lid path. The controller reads the live hinge angle, wrist position, and contact magnitudes to regulate normal displacement. It reduces force as the lid descends, retreats near closure, and checks pose, motion, and force during the closed hold. The experimental policy computes its commands online without loading a movement file.

The local adapter reports the maximum over each control interval of the summed per-link contact magnitudes for the chamber body, lid, and table. The runner stops at the existing 30 N threshold. The validated contact servo uses 65% of the normal left-arm stiffness and 20% of its damping during the push and retraction. The guarded combined fixture uses the measured lid shape in Stage 5 collision checks.

The organizer replay closed from 85.6° with a 307 N lid-contact peak. With the original threshold applied to the lid, the fully upright combined test earned both Stage 5 points and stalled at a 29.6 N peak. A higher-angle isolated trial tripped the guard. [Upright combined outcome](media/guarded-upright-seed1/outcome.json)

## Reproduce the fully open combined test

From the repository root, with the installed Isaac Sim Python environment accessible in the current shell:

```bash
repo="$PWD"
cd "$repo/ECM Setup Procedure"
export PYTHONPATH="$repo:$PWD/vendor/isaaclab_arena:$PWD"
export OMNI_KIT_ACCEPT_EULA=YES
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
isaac_python='/root/ECM-NVIDIA-ISSAC/ECM Setup Procedure/.venv/bin/python'

xvfb-run -a "$isaac_python" -m integration.run_local \
  --mode combined --seed 1 --guarded-push --guarded-compliance --diagnostic-state \
  --allow-lid-load --output "$repo/.ecm-local/autonomous-upright-test" \
  --viz none --experience isaaclab.python.headless.kit \
  --kit_args='--no-window --/renderer/multiGpu/enabled=false'
```

For the combined test with the original force guard, replace `--allow-lid-load` with `--fixture-lid-open 0.78`. For the isolated partial-opening test, use `--mode stage6 --fixture-lid-open 0.69655556` and omit `--allow-lid-load`. Use a fresh output directory for each run.
