# Autonomous chamber service through Stage 3

The robot opened the chamber, withdrew both wrists from the lid, extracted the wafer, and packed it into the tray in one continuous seed-42 Isaac Sim episode. The evaluator awarded **2/2 for opening, 1/1 for extraction, and 1/1 for packing**. The lid remained at or above 88.36° from hands-clear verification through packing. [Evaluator metrics](metrics.json) · [Score events and policy transitions](evidence.json)

[Watch all three cameras](stages-1-to-3.mp4) · [Watch the clean egocentric view](stages-1-to-3-egocentric.mp4)

The 48.34-second video starts at the simulator reset and ends after the wafer settles in the tray. The stage labels mark the controller handoffs at 26.28 seconds for extraction and 37.94 seconds for packing. The policy used live camera and robot observations for opening and grasping, then robot feedback for transport and release. It ran from the standard scene reset without loading a movement file or a saved simulator state.

An earlier validation attempt stopped at the hands-clear camera check despite the lid remaining upright in the evaluator trace. The launcher now requires agreement across four of six camera estimates and rejects any low or missing view. The recorded verification run includes one autonomous grasp retry.

## Run Stages 1–3

From the workspace root, use the installed simulator and assets. The launcher stops after settled packing and checks the evaluator for all four points.

```bash
sudo env -u DISPLAY OMNI_KIT_ACCEPT_EULA=YES \
  ECM_RUNTIME_PROJECT='/root/ECM-NVIDIA-ISSAC/ECM Setup Procedure' \
  ECM_WORK_DIR="$PWD/.ecm-local/continuous-1-to-3/live" \
  ECM_SHADER_CACHE=/root/ECM-NVIDIA-ISSAC/.ecm-local/shader-cache \
  bash "$PWD/1/run_tasks_1_to_3.sh"
```

See the work directory's `runs/` for the policy log, metrics, three individual camera recordings, and `stages-1-to-3.mp4`, the synchronized view.
