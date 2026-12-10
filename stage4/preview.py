"""Render a kinematic trace as PNG and MP4. Requires Pillow and ffmpeg."""
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .controller import State
from .planner import GEOMETRY, LAYOUT_ORIGIN, ORDER, SPONGE
from .math3d import points
from .tests.test_stage4 import kinematic_trace

SIZE = (1280, 800)
COLORS = dict(zip(ORDER, ("#64d9bc", "#f0bb78", "#7eafff", "#f28ca6", "#b9a2ff")))
TEXT = "#e8edf5"
MUTED = "#a4b4c8"
FONT_ROOT = Path("/usr/share/fonts/truetype/dejavu")


def font(size, bold=False):
    return ImageFont.truetype(str(FONT_ROOT / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


def draw(trace, index=None):
    img = Image.new("RGB", SIZE, "#101827")
    d = ImageDraw.Draw(img)
    fi = len(trace)-1 if index is None else index
    state, phase, wrist, sponge, root, done = trace[fi]
    d.text((42, 31), "Stage 4 chamber cleaning", font=font(37, True), fill=TEXT)
    subtitle = "Offline trajectory preview  /  Galbot right arm  /  released chamber collider geometry"
    d.text((44, 86), subtitle, font=font(17), fill=MUTED)
    d.rounded_rectangle((40, 130, 823, 722), radius=18, fill="#162237", outline="#314662")
    d.rounded_rectangle((843, 130, 1238, 722), radius=18, fill="#162237", outline="#314662")
    d.text((62, 150), "Workspace · top view", font=font(21, True), fill=TEXT)
    d.text((865, 150), "Face passes", font=font(21, True), fill=TEXT)

    def top(v):
        return (153+(v[0]+.90)*343, 210+(.20-v[1])*342)

    def rect(a, b):
        p,q = top(a), top(b)
        return (min(p[0],q[0]),min(p[1],q[1]),max(p[0],q[0]),max(p[1],q[1]))

    for x in np.arange(-.85, .81, .1):
        d.line([top((x,.15)), top((x,-1.12))], fill="#1d2d45")
    for y in np.arange(-1.10, .16, .1):
        d.line([top((-.86,y)), top((.78,y))], fill="#1d2d45")

    boxes = {int(k.removeprefix("Chamber001_Collider")): np.asarray(b)+LAYOUT_ORIGIN
             for k,b in GEOMETRY["body_boxes"].items()}
    lo,hi = boxes[2]
    d.rectangle(rect(lo,hi), fill="#26384e", outline="#a6bdd6", width=2)
    for n in (19,20,21,36):
        d.rectangle(rect(*boxes[n]), fill="#5d7592")
    d.line([top((lo[0],.101)),top((hi[0],.101))], fill="#b7c8dc", width=4)
    d.text(top((-.845,.155)), "Lid hinge (+Y)", font=font(13), fill=MUTED)
    for n in (32,23):
        d.ellipse(rect(*boxes[n]), fill="#6c798e" if n==23 else "#41516b", outline="#8796aa")
    for n in (37,38,39,40):
        d.ellipse(rect(*boxes[n]), fill="#6c798e")
    d.text(top((-.64,-.35)), "Post + ring", font=font(12), fill=MUTED)

    history = trace[:fi+1]
    eef = [top(row[2][:3,3]) for row in history[::4]]
    if len(eef) > 1:
        d.line(eef, fill="#566d8f", width=1)
    bases = [top(row[4][:3,3]) for row in history[::8]]
    if len(bases)>1:
        d.line(bases, fill="#506176", width=2)
    active_face = None
    for face in ORDER:
        display = "WIPE_" + face.upper()
        segment = [top(row[3][:3,3]) for row in history
                   if row[0]==display and row[1]==1 and row[3] is not None]
        if len(segment)>1:
            d.line(segment, fill=COLORS[face], width=5)
        if state==display:
            active_face = face

    for face, label in (("x_neg","−X"),("x_pos","+X"),("y_neg","−Y"),("y_pos","+Y")):
        loc = {"x_neg": (-.95,-.26), "x_pos": (-.147,-.26),
               "y_neg": (-.53,-.645), "y_pos": (-.53,.09)}[face]
        d.text(top(loc), label, font=font(14, True), fill=COLORS[face])

    if index is not None:
        bx,by = top(root[:3,3])
        d.ellipse((bx-10,by-10,bx+10,by+10), fill="#818faa")
        origin = top(wrist[:3,3])
        target = top(sponge[:3,3]) if sponge is not None else origin
        d.line((origin,target), fill="#f8fafc", width=2)
        d.ellipse((origin[0]-5,origin[1]-5,origin[0]+5,origin[1]+5), fill=TEXT)
        shown = points(sponge, SPONGE) if sponge is not None else None
        xyz = shown.mean(0) if shown is not None else np.array([.375,-.547,.765])
        sx,sy = top(xyz)
        d.rounded_rectangle((sx-10,sy-6,sx+10,sy+6), radius=3, fill="#78dfc1", outline="#f4fffb")
        if shown is None:
            d.text((sx+15,sy-12), "Table pickup / return", font=font(13), fill=MUTED)
    else:
        sx,sy = top((.375,-.547))
        d.rounded_rectangle((sx-15,sy-8,sx+15,sy+8), radius=4, fill="#78dfc1")
        d.text((sx+22,sy-8), "Sponge", font=font(14), fill=TEXT)

    for i,face in enumerate(ORDER):
        y = 199+i*61
        d.rounded_rectangle((867,y,1213,y+48), radius=8,
                            fill="#283e58" if active_face==face else "#1d2d44")
        d.line((884,y+12,884,y+36), fill=COLORS[face], width=5)
        label = {"floor":"Floor", "x_neg":"−X wall", "x_pos":"+X wall",
                 "y_neg":"−Y wall", "y_pos":"+Y wall"}[face]
        d.text((904,y+12), label, font=font(17, True), fill=TEXT)
        status = "Traced" if face in done else "Active" if active_face==face else "Pending"
        d.text((1120,y+13), status, font=font(14), fill=MUTED)
    d.line((866,519,1214,519), fill="#314662")
    d.text((866,538), "Controller state", font=font(15), fill=MUTED)
    d.text((866,567), state.replace("_"," "), font=font(21, True), fill=TEXT)
    d.text((866,612), f"Kinematic time   {fi*.02:.2f} s", font=font(16), fill=MUTED)
    d.text((866,650), "Contact target   0.84 s / face", font=font(16), fill=MUTED)
    d.text((43,751), "Idealized wrist and base tracking · no camera inference, Isaac Sim physics, or evaluator score",
           font=font(16), fill=MUTED)
    return img


def main():
    trace = [(c.state.name,c.phase,w,s,b,tuple(c.completed_passes))
             for c,w,s,b in kinematic_trace()]
    if trace[-1][0] not in (State.CROSS_RIM.name, State.COMPLETE.name):
        raise RuntimeError("Preview requires a verified above-rim or complete kinematic trace")
    out = Path(__file__).with_name("media")
    out.mkdir(exist_ok=True)
    draw(trace).save(out / "stage4-offline-preview.png")
    count = 480
    with subprocess.Popen([
        "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", "1280x800", "-framerate", "24", "-i", "-", "-an", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out / "stage4-offline-preview.mp4"),
    ], stdin=subprocess.PIPE) as process:
        for i in np.r_[np.linspace(0,len(trace)-1,count,dtype=int), np.full(36,len(trace)-1)]:
            process.stdin.write(draw(trace, i).tobytes())
        process.stdin.close()
        if process.wait():
            raise RuntimeError("FFmpeg failed to encode the preview")


if __name__ == "__main__":
    main()
