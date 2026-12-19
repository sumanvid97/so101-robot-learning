#!/usr/bin/env python3
"""Record bare-hand demos with the scene webcam only (arm powered off, no teleop).

Usage (normally through record/record_human.sh, which fills these from config.env):
  .venv-0.7/bin/python record/record_human.py --root outputs/datasets/hh3_pilot --repo-id <user>/hh3_pilot \
      --num-episodes 20 [--episode-time-s 20] [--reset-time-s 8] [--camera-index 1] [--resume]

Writes a LeRobot dataset with one feature, observation.images.scene (full frame, same camera,
size and fps as record/record_dataset.sh), so data/start_positions.py, data/make_cropped_dataset.py and the frame
checks work on it unchanged. There are no state or action columns: those come later from the hand
pose (retargeting), never from this recorder.

Same episode / reset loop and keys as lerobot-record: right arrow (or n) ends the episode or the
reset, left arrow (or r) redoes the episode, Esc (or q) stops and saves. Two differences:
  - a right-arrow press still pending when an episode starts is dropped (it ended level 3's
    episode 3 with 0 frames on 2026-11-27), and
  - an episode with no frames is skipped instead of crashing save_episode.
--camera fake feeds synthetic frames (for testing without a camera).
"""

import argparse
import logging
import time
from pathlib import Path

import numpy as np

from lerobot.datasets import LeRobotDataset
from lerobot.utils.keyboard_input import init_keyboard_listener
from lerobot.utils.utils import log_say

KEY = "observation.images.scene"


class FakeCamera:
    """Synthetic 30 fps frames with a moving square, for offline tests."""

    def __init__(self, width, height, fps):
        self.w, self.h, self.fps, self.t0, self.n = width, height, fps, None, -1

    def connect(self):
        self.t0 = time.perf_counter()

    def async_read(self):
        # like a real camera's latest-frame read: wait for the next tick, skip ticks missed while busy
        tick = int((time.perf_counter() - self.t0) * self.fps)
        if tick <= self.n:
            time.sleep(max(0.0, self.t0 + (self.n + 1) / self.fps - time.perf_counter()))
            tick = self.n + 1
        self.n = tick
        img = np.full((self.h, self.w, 3), 200, np.uint8)
        x = (self.n * 7) % (self.w - 100)
        img[300:400, x:x + 100] = 20
        return img

    def disconnect(self):
        pass


def make_camera(args):
    if args.camera_index == "fake":
        return FakeCamera(args.width, args.height, args.fps)
    from lerobot.cameras.opencv import OpenCVCamera
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig

    return OpenCVCamera(OpenCVCameraConfig(index_or_path=int(args.camera_index), fps=args.fps,
                                           width=args.width, height=args.height))


def phase(cam, seconds, events, dataset=None, task=None):
    """Read frames for `seconds` (or until right arrow / Esc / left arrow). Returns frames written."""
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        if events["exit_early"] or events["stop_recording"] or events["rerecord_episode"]:
            events["exit_early"] = False
            break
        img = cam.async_read()   # waits for the camera's next frame: the camera paces the loop
        if dataset is not None:
            dataset.add_frame({KEY: img, "task": task})
            n += 1
    return n, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--num-episodes", type=int, required=True)
    ap.add_argument("--episode-time-s", type=float, default=20)
    ap.add_argument("--reset-time-s", type=float, default=8)
    ap.add_argument("--task", default="Put the black block in the mini bowl")
    ap.add_argument("--camera-index", default="1", help="OpenCV index, or 'fake'")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-sounds", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    sounds = not a.no_sounds
    root = Path(a.root)
    writer = dict(streaming_encoding=True, encoder_threads=2, encoder_queue_maxsize=120,
                  image_writer_threads=4)   # record/record_dataset.sh's settings, with a deeper encoder queue

    if a.resume:
        if not root.exists():
            raise SystemExit(f"--resume but {root} does not exist")
        ds = LeRobotDataset.resume(a.repo_id, root=root, **writer)
        if KEY not in ds.features or tuple(ds.features[KEY]["shape"]) != (a.height, a.width, 3):
            raise SystemExit(f"{root} does not hold {KEY} at {a.height}x{a.width}")
    else:
        if root.exists():
            raise SystemExit(f"{root} already exists. Pick another name, or --resume to add episodes.")
        features = {KEY: {"dtype": "video", "shape": (a.height, a.width, 3),
                          "names": ["height", "width", "channels"]}}
        ds = LeRobotDataset.create(a.repo_id, a.fps, features, root=root, robot_type="human_hand",
                                   use_videos=True, **writer)

    cam = make_camera(a)
    cam.connect()
    listener, events = init_keyboard_listener()
    saved = 0
    try:
        while saved < a.num_episodes and not events["stop_recording"]:
            idx = ds.num_episodes
            events["exit_early"] = False          # drop a stale press from the reset
            log_say(f"Recording episode {idx}", sounds)
            n, dur = phase(cam, a.episode_time_s, events, ds, a.task)
            if n and n < 0.95 * a.fps * dur:
                logging.warning(f"episode {idx}: {n} frames in {dur:.1f} s ({n / dur:.1f} fps, target {a.fps})")
            last = saved == a.num_episodes - 1
            if not events["stop_recording"] and (not last or events["rerecord_episode"]):
                log_say("Reset the environment", sounds)
                phase(cam, a.reset_time_s, events)
            if events["rerecord_episode"]:
                log_say("Re-record episode", sounds)
                events["rerecord_episode"] = False
                events["exit_early"] = False
                ds.clear_episode_buffer()
                continue
            if n == 0:
                logging.warning(f"episode {idx} has no frames: not saved")
                ds.clear_episode_buffer()
                continue
            ds.save_episode()
            saved += 1
            logging.info(f"saved episode {idx}: {n} frames, {dur:.1f} s")
    finally:
        log_say("Stop recording", sounds, blocking=True)
        ds.finalize()
        cam.disconnect()
        if listener is not None:
            listener.stop()
        logging.info(f"{root}: {ds.num_episodes} episodes in the dataset ({saved} saved this run)")


if __name__ == "__main__":
    main()
