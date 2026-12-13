"""Combine synchronized head and wrist streams from one chamber service run."""

import argparse
from pathlib import Path
import re
import subprocess


CAMERAS = ("first_person_camera_rgb.mp4", "left_hand_camera_rgb.mp4", "right_hand_camera_rgb.mp4")


def merge(run: Path, output: Path, end: float | None, *, log_path=None, full_service=False) -> None:
    log = (log_path or run / "client.log").read_text()
    transitions = {}
    for phase in ("dock_for_disk", "lift_for_tray", "packing_done"):
        ticks = re.findall(rf"^lid policy step (\d+): {phase}$", log, re.M)
        if len(ticks) != 1:
            raise ValueError(f"Expected one transition to {phase}, found {len(ticks)}")
        transitions[phase] = int(ticks[0]) / 50
    extraction = transitions["dock_for_disk"]
    packing = transitions["lift_for_tray"]
    done = transitions["packing_done"]
    if not (0 < extraction < packing < done) or end is not None and end < done:
        raise ValueError("The clip must include all three stages and completed packing")

    head, = sorted((run / "episodes").rglob(CAMERAS[0]))
    inputs = [head.with_name(camera) for camera in CAMERAS]
    if any(not camera.is_file() for camera in inputs):
        raise FileNotFoundError(f"Missing camera recording in {head.parent}")

    stage_starts = [(0., "Open chamber"), (extraction, "Extract wafer"), (packing, "Pack wafer")]
    if full_service:
        for stage, title in ((4, "Clean chamber"), (5, "Install replacement"), (6, "Close chamber")):
            ticks = re.findall(rf"^Handoff to Stage {stage} at step (\d+), score \d+/13$", log, re.M)
            if len(ticks) != 1:
                raise ValueError(f"Expected one handoff to Stage {stage}, found {len(ticks)}")
            stage_starts.append((int(ticks[0]) / 50, title))
        if stage_starts[3][0] < done or any(
            before[0] >= after[0] for before, after in zip(stage_starts, stage_starts[1:])
        ) or end is not None and end <= stage_starts[-1][0]:
            raise ValueError("The clip must include all six stages in order")

    layout = (
        "[0:v]scale=960:720,setsar=1[head];"
        "[1:v]scale=320:320,setsar=1,pad=320:360:0:40:0x18202b,"
        "drawtext=font='DejaVu Sans':text='Left wrist':fontcolor=white:fontsize=19:x=14:y=10[left];"
        "[2:v]scale=320:320,setsar=1,pad=320:360:0:40:0x18202b,"
        "drawtext=font='DejaVu Sans':text='Right wrist':fontcolor=white:fontsize=19:x=14:y=10[right];"
        "[left][right]vstack=inputs=2:shortest=1[wrists];"
        "[head][wrists]hstack=inputs=2:shortest=1"
    )
    for index, (start, name) in enumerate(stage_starts):
        title = f"Stage {index + 1}  {name}"
        visible = f"gte(t,{start})"
        if index + 1 < len(stage_starts):
            visible += f"*lt(t,{stage_starts[index + 1][0]})"
        layout += (
            f",drawtext=font='DejaVu Sans':text='{title}':fontcolor=white:fontsize=24:x=24:y=24:"
            f"box=1:boxcolor=0x18202b@0.85:boxborderw=12:enable='{visible}'"
        )
    command = ["ffmpeg", "-nostdin", "-v", "error", "-n", "-filter_complex_threads", "2"]
    for camera in inputs:
        command.extend(("-i", str(camera)))
    command.extend(("-filter_complex", layout + "[video]", "-map", "[video]"))
    if end is not None:
        command.extend(("-t", str(end)))
    command.extend(("-an", "-c:v", "libx264", "-threads", "4", "-preset", "fast",
                    "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)))
    subprocess.run(command, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--end-s", type=float)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--full-service", action="store_true")
    args = parser.parse_args()
    merge(args.run, args.output, args.end_s, log_path=args.log, full_service=args.full_service)
