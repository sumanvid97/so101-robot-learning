#!/usr/bin/env python3
"""Scene-camera photos without a window (2026-12-15; photographing test setups from Claude's terminal tab).

Usage:
  .venv-0.7/bin/python eval/capture_setup.py <out.png> [--index 1]       one photo
  .venv-0.7/bin/python eval/capture_setup.py --watch <dir> [--index 1] [--live]   keep the camera open; whenever
      <dir>/request.txt appears (one line: the output path), take a photo, write the report to
      <dir>/done.txt and delete the request. Ctrl-C stops (q in the window with --live).
      --live: also show the live feed in a window, with the outlines of the setup named in <dir>/setup.txt
      (a number, eval/l3h_setups.py) drawn over it, for placing the objects. In the window: s saves
      outputs/benchmark/l3h_test_<kk>.png (no outlines) and moves to setup k+1, p goes back one, q quits.
  .venv-0.7/bin/python eval/capture_setup.py --place <k> [--index 1]   live feed blended 50/50 with the saved photo
      l3h_test_<kk>.png plus the setup's outlines, for re-placing objects before a trial; any key closes it.
Same camera settings as rig/align_camera.py (1920x1080). Each photo is taken after 15 fresh frames, so
exposure has settled and the frame is current. The report has the camera shift against the benchmark
reference (table corner, arm base), so a moved webcam shows up in every photo. Needs the terminal's
camera permission (Claude's own shell has none).
"""

import argparse
import time
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parents[1]  # repo root
REF = cv2.imread(str(HERE / "outputs/camera_check/scene_reference_bb_t1.png"))
POINTS = {"table corner": (400, 130, 160, 160), "arm base": (440, 230, 140, 140)}
half = lambda im: cv2.GaussianBlur(cv2.cvtColor(cv2.resize(im, (960, 540)), cv2.COLOR_BGR2GRAY), (5, 5), 0)


def capture(cap, out: Path) -> str:
    frame = None
    for _ in range(15):
        ok, f = cap.read()
        if ok:
            frame = f
    if frame is None:
        return "ERROR: no frame from the camera"
    if frame.shape[:2] != (1080, 1920):
        frame = cv2.resize(frame, (1920, 1080))
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), frame)
    R, N = half(REF), half(frame)
    lines = []
    for name, (x, y, w, h) in POINTS.items():
        res = cv2.matchTemplate(N, R[y // 2:(y + h) // 2, x // 2:(x + w) // 2], cv2.TM_CCOEFF_NORMED)
        _, score, _, (mx, my) = cv2.minMaxLoc(res)
        lines.append(f"{name}: dx={mx * 2 - x:+d} dy={my * 2 - y:+d} px (match {score:.2f})")
    return "\n".join(lines + [f"saved {out}"])


ap = argparse.ArgumentParser()
ap.add_argument("out", nargs="?")
ap.add_argument("--watch")
ap.add_argument("--index", type=int, default=1)
ap.add_argument("--live", action="store_true")
ap.add_argument("--place", type=int)
args = ap.parse_args()

cap = cv2.VideoCapture(args.index)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
cap.set(cv2.CAP_PROP_FPS, 30)
if not cap.isOpened():
    raise SystemExit(f"could not open camera {args.index} (camera permission for this terminal?)")

if args.place:
    from l3h_setups import draw
    k = args.place
    photo = cv2.imread(str(HERE / f"outputs/benchmark/l3h_test_{k:02d}.png"))
    win = f"place setup {k}: match the faint photo; any key = done"
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        if frame.shape[:2] != (1080, 1920):
            frame = cv2.resize(frame, (1920, 1080))
        show = draw(cv2.addWeighted(photo, 0.5, frame, 0.5, 0), k, thick=2, fill=False)
        cv2.imshow(win, cv2.resize(show, (1280, 720)))
        if cv2.waitKey(1) & 0xFF != 255:
            break
    cv2.destroyAllWindows()
    cv2.waitKey(1)
elif not args.watch:
    print(capture(cap, Path(args.out)))
else:
    d = Path(args.watch)
    d.mkdir(parents=True, exist_ok=True)
    req, done = d / "request.txt", d / "done.txt"
    print(f"watching {req}; Ctrl-C to stop", flush=True)
    if args.live:
        from l3h_setups import draw
    try:
        while True:
            if args.live:
                ok, frame = cap.read()
                if ok:
                    if frame.shape[:2] != (1080, 1920):
                        frame = cv2.resize(frame, (1920, 1080))
                    setup = d / "setup.txt"
                    k = int(setup.read_text().strip()) if setup.exists() and setup.read_text().strip() else 0
                    show = draw(frame.copy(), k, thick=3, fill=False) if k else frame.copy()
                    cv2.imshow("setup camera (s save + next, p previous, q quit)", cv2.resize(show, (1280, 720)))
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    if key == ord("s") and k:  # save this setup's photo (no outlines), then show the next setup
                        out = HERE / f"outputs/benchmark/l3h_test_{k:02d}.png"
                        print(f"setup {k}:\n" + capture(cap, out), flush=True)
                        setup.write_text(f"{min(k + 1, 20)}\n")
                    if key == ord("p") and k > 1:
                        setup.write_text(f"{k - 1}\n")
            else:
                cap.grab()  # keep the buffer fresh between requests
            if req.exists():
                out = Path(req.read_text().strip())
                report = capture(cap, out)
                done.write_text(report + "\n")
                req.unlink()
                print(report, flush=True)
            elif not args.live:
                time.sleep(0.02)  # with --live, cap.read() paces the loop and a sleep would let frames lag
    except KeyboardInterrupt:
        pass
cap.release()
