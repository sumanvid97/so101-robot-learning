#!/usr/bin/env python3
"""The 20 level 3 test setups for the Stage 5 arm test (2026-12-15), as sketches on the scene camera's view.

Usage: .venv-0.7/bin/python eval/l3h_setups.py sketch <k>   -> outputs/benchmark/l3h_test_photos/sketch_<kk>.png
       .venv-0.7/bin/python eval/l3h_setups.py check <k>    -> .../check_<kk>.jpg (sketch outlines over the photo
                                                          outputs/benchmark/l3h_test_<kk>.png)
Positions are full-frame pixels (1920x1080) of where each object stands on the table (its footprint), block
yaw in image degrees. Sketches are drawn on the empty-table photo l3h_test_photos/empty.png. Mix matches the
bb3_tele teleop data: 1-7 block on the table (3, 5, 6, 7 hard), 8-11 and 15 block on an obstacle, 12 bowl on
the cup, 13-16 note traps (both notes empty and in view), 17-20 with the unseen obstacle ("new").
"""

import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1]  # repo root
PHOTOS = HERE / "outputs/benchmark/l3h_test_photos"
CROP = (220, 0, 1520, 975)  # config.env SCENE_CROP: the policy sees only this box
R = {"bowl": 135, "cup": 100, "can": 70, "new": 90}
COL = {"block": (40, 40, 40), "bowl": (255, 120, 0), "cup": (0, 140, 255), "can": (30, 60, 140), "new": (200, 0, 200)}

# block: (x, y, yaw) or ("on", obstacle); bowl: (x, y) or ("on", "cup"); obstacles: name -> (x, y)
SETUPS = {
    1: dict(block=(700, 450, 0), bowl=(1200, 700), obst={"cup": (950, 580), "can": (1290, 330)}),
    2: dict(block=(1100, 300, 30), bowl=(700, 700), obst={"can": (900, 500)}),
    3: dict(block=(1000, 600, 0), bowl=(1190, 650), obst={"can": (650, 560)}, note="hard: block next to the bowl"),
    4: dict(block=(1400, 700, 45), bowl=(820, 560), obst={"cup": (1100, 620), "can": (700, 800)}),
    5: dict(block=(650, 650, 0), bowl=(1130, 370), obst={"can": (1350, 700)}),
    6: dict(block=(1000, 820, 90), bowl=(1230, 330), obst={"cup": (870, 600), "can": (1130, 600)},
            note="hard: tight gap between cup and can"),
    7: dict(block=(1300, 240, 0), bowl=(900, 700), obst={"cup": (1100, 450), "can": (700, 560)},
            note="hard: block at the edge of reach"),
    8: dict(block=("on", "can"), bowl=(650, 760), obst={"can": (1000, 600), "cup": (1270, 380)}),
    9: dict(block=("on", "cup"), bowl=(1250, 650), obst={"cup": (800, 560), "can": (1100, 300)}),
    10: dict(block=("on", "can"), bowl=(750, 600), obst={"can": (1300, 650)}),
    11: dict(block=("on", "cup"), bowl=(1230, 350), obst={"cup": (1100, 750), "can": (700, 600)}),
    12: dict(block=(700, 760, 0), bowl=("on", "cup"), obst={"cup": (1100, 520), "can": (1350, 780)}),
    13: dict(block=(1000, 740, 20), bowl=(1300, 800), obst={"can": (1010, 480)}, note="note trap: both notes empty"),
    14: dict(block=(1150, 650, 70), bowl=(1310, 820), obst={"cup": (1035, 770), "can": (620, 500)},
             note="note trap: both notes empty"),
    15: dict(block=("on", "can"), bowl=(1360, 740), obst={"can": (1050, 800), "cup": (1230, 270)},
             note="note trap: both notes empty"),
    16: dict(block=(600, 560, 0), bowl=(1100, 760), obst={"cup": (1080, 320)}, note="note trap: both notes empty"),
    17: dict(block=(800, 600, 0), bowl=(1265, 560), obst={"new": (1030, 590), "can": (1150, 300)}),
    18: dict(block=(1250, 760, 30), bowl=(720, 560), obst={"new": (950, 640)}),
    19: dict(block=(1100, 300, 0), bowl=(900, 780), obst={"new": (1000, 560), "cup": (1350, 600)}),
    20: dict(block=(700, 800, 60), bowl=(1230, 420), obst={"new": (1000, 600), "can": (1250, 800)}),
}


def describe(k):
    s = SETUPS[k]
    b = s["block"]
    parts = [f"block on the {b[1]}" if b[0] == "on" else "block on the table",
             "bowl on the cup" if s["bowl"][0] == "on" else "bowl on the table",
             "obstacles: " + ", ".join(s["obst"])]
    return f"Setup {k}: " + "; ".join(parts) + (f" ({s['note']})" if "note" in s else "")


def draw(img, k, thick=4, fill=True):
    s = SETUPS[k]
    for name, (x, y) in s["obst"].items():
        cv2.circle(img, (x, y), R[name], COL[name], thick)
        cv2.putText(img, name, (x - 30, y + R[name] + 35), 0, 1.1, COL[name], 3)
    bowl = s["obst"]["cup"] if s["bowl"][0] == "on" else s["bowl"]
    cv2.circle(img, tuple(bowl), R["bowl"], COL["bowl"], thick)
    cv2.putText(img, "bowl" + (" ON cup" if s["bowl"][0] == "on" else ""), (bowl[0] - 50, bowl[1] - R["bowl"] - 15),
                0, 1.1, COL["bowl"], 3)
    if s["block"][0] == "on":
        (x, y), yaw, label = s["obst"][s["block"][1]], 0, f"block ON {s['block'][1]}"
    else:
        x, y, yaw = s["block"]
        label = "block"
    box = cv2.boxPoints(((x, y), (80, 55), -yaw)).astype(np.int32)
    if fill:
        cv2.fillPoly(img, [box], COL["block"])
    cv2.polylines(img, [box], True, (0, 0, 255), 3)
    cv2.putText(img, label, (x - 40, y - 50), 0, 1.1, (0, 0, 255), 3)
    cv2.rectangle(img, CROP[:2], CROP[2:], (0, 180, 0), 3)
    cv2.putText(img, describe(k), (30, 1050), 0, 1.0, (0, 0, 255), 3)
    return img


if __name__ == "__main__":
    mode, k = sys.argv[1], int(sys.argv[2])
    if mode == "sketch":
        bg = cv2.imread(str(PHOTOS / "empty.png"))
        cv2.imwrite(str(PHOTOS / f"sketch_{k:02d}.png"), draw(bg, k))
        print(describe(k))
    elif mode == "check":
        photo = cv2.imread(str(HERE / f"outputs/benchmark/l3h_test_{k:02d}.png"))
        cv2.imwrite(str(PHOTOS / f"check_{k:02d}.jpg"), draw(photo, k, thick=3, fill=False), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"wrote check_{k:02d}.jpg")
