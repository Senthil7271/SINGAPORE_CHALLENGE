# Autonomous chamber service through Stage 6

The [full-service runner](run_full_service.py) uses the verified local policy for opening, extraction, and packing. It then hands the same live episode to the Singapore Challenge cleaning and replacement controllers and the guarded left-fingertip closure controller. It starts at the standard simulator reset, advances only after the evaluator credits each handoff, and records the head and both wrists. [Pinned upstream source](https://github.com/Senthil7271/SINGAPORE_CHALLENGE/tree/149d9a30aef92526bed51d89a0c750ad98a362fb)

The local adapter reads the simulator hinge sensor to verify that the lid stays open after both wrists clear. It also supplies hinge and contact-force readings to the Stage 6 controller. Camera and robot observations continue to drive object localization and motion. The integrated controller has no recorded action input.

The upstream reports record **6/6 for cleaning** with camera control, **2/2 for replacement** with camera control, and **1/1 for guarded closure** from fully open using simulator hinge and force feedback. These are upstream validation runs with prerequisites prepared for the stages being tested. The fully open closure configuration keeps the upstream intended left-fingertip load exemption during the push, and the original contact limit for the other monitored contacts. [Cleaning results](https://github.com/Senthil7271/SINGAPORE_CHALLENGE/blob/149d9a30aef92526bed51d89a0c750ad98a362fb/stage4/README.md) · [Replacement and handoff results](https://github.com/Senthil7271/SINGAPORE_CHALLENGE/blob/149d9a30aef92526bed51d89a0c750ad98a362fb/integration/README.md) · [Guarded closure results](https://github.com/Senthil7271/SINGAPORE_CHALLENGE/blob/149d9a30aef92526bed51d89a0c750ad98a362fb/stage6/GUARDED_AUTONOMOUS.md)

## Six-stage evidence video

[Watch the six-stage evidence video](stages-1-to-6-evidence.mp4). It combines the scored continuous Stages 1–3 episode, separate upstream Stage 4 and 5 camera recordings, and an Isaac Sim reconstruction from the successful Stage 6 telemetry. The captions identify each source and playback speed. [Segment provenance and scores](evidence.json)

The latest local integrated validation earned **9/13** from a normal reset. Opening, extraction, and packing passed. Cleaning earned 5/6 points before the robot–fixture contact guard stopped the attempt at 88.8 N. Full continuous completion remains unverified. [Integrated checkpoint metrics](integrated-checkpoint-metrics.json) · [Stop reason](integrated-checkpoint-outcome.json)

## Run

From the workspace root with the installed Isaac Sim environment:

```bash
bash 1/run_full_service.sh
```

Run the following from a terminal on the GPU-backed VNC desktop to watch the robot in the Isaac Sim viewport as the controller runs.

```bash
bash 1/run_full_service.sh --vnc
```

The launcher verifies the pinned upstream revision and uses the integrated `stage4`, `stage5`, `stage6`, and `integration` packages in this repository. It creates a fresh run directory. It saves the camera streams, evaluator events, telemetry, and outcome. A passing run produces `full-service.mp4`, with three synchronized views and stage labels.

## Current validation

The imported Stage 4 and integration test suites passed all 29 tests. The local headless Stage 5-to-6 diagnostic passed with earlier stages fixture-seeded. This verifies that handoff independently.

The isolated 450 N Stage 6 experiment reached 104.7 N measured peak force and moved the lid from 90° to 88.98° over 4.06 simulated seconds after first contact. The hand-clearance check stopped the attempt. See [the recorded contact segment](../stage6-450N/stage6-450N-contact.mp4) and [measured results](../stage6-450N/result.json).

Use `--lid-force-target` and `--lid-force-limit` with `integration.run_local --guarded-push --allow-lid-load` to configure the experiment. The default force target remains 90 N.
