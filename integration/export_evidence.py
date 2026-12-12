"""Export validated RGB recordings and official metrics from a local run."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess


CAMERAS = ("first_person_camera_rgb", "left_hand_camera_rgb", "right_hand_camera_rgb")


def export(run, output):
    outcome = json.loads((run / "outcome.json").read_text())
    if not outcome["passed"] or outcome["diagnostic_state"]:
        raise ValueError("Evidence export requires a passing, camera-driven run")
    episodes = sorted((run / "episodes").glob("*/env_0000/episode_000000"))
    if len(episodes) != 1:
        raise ValueError("Expected exactly one completed episode recording")
    source_dir = episodes[0]
    for name in CAMERAS:
        video = source_dir / f"{name}.mp4"
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=codec_name,duration", "-of", "json", str(video)],
            check=True, capture_output=True, text=True,
        )
        [stream] = json.loads(probe.stdout)["streams"]
        if stream["codec_name"] != "h264" or float(stream.get("duration", 0)) <= 0:
            raise ValueError(f"Unplayable H.264 recording: {video}")
    output.mkdir(parents=True, exist_ok=True)
    for name in (*[f"{camera}.mp4" for camera in CAMERAS], "metrics.json", "outcome.json"):
        if (output / name).exists():
            raise FileExistsError(output / name)
    for name in CAMERAS:
        source = source_dir / f"{name}.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-i", str(source), "-map", "0:v:0",
             "-c:v", "copy", "-movflags", "+faststart", str(output / source.name)],
            check=True,
        )
    for name in ("metrics.json", "outcome.json"):
        shutil.copyfile(run / name, output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.run, args.output)


if __name__ == "__main__":
    main()
