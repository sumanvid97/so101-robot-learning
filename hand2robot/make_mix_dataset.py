#!/usr/bin/env python3
"""Stage 5 training sets: hand demos + teleop demos repeated to about 1:1 frames + teleop validation episodes.

EasyMimic (ICRA 2026) samples human and robot data in balanced batches. LeRobot 0.7 trains on one dataset
(MultiLeRobotDataset is disabled) with an episode-aware shuffle, so the balance is made in the data: the
teleop training episodes are written `--repeat` times (default: the count that brings teleop frames closest
to the hand frames). The validation episodes come last, once, so `--dataset.eval_split` holds them out.

Layout of the output: [hand episodes][teleop train episodes x repeat][teleop validation episodes].
Normalization stats are LeRobot's aggregate over that layout (the repeats count as often as they are sampled).

Usage: .venv-0.7/bin/python hand2robot/make_mix_dataset.py --hand hh3_main_ret_c640 --tele bb3_tele_c640 \
           --train 0,1,5 --val 4,10 --dst mix_t10_hh86
  --train / --val are episode indices of the teleop copy (not of the full-frame recording).
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hand", required=True)
    ap.add_argument("--tele", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--repeat", type=int, default=None)
    a = ap.parse_args()
    from lerobot.datasets.aggregate import aggregate_datasets
    from lerobot.datasets.dataset_tools import delete_episodes
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    D = ROOT / "outputs/datasets"
    dst = D / a.dst
    if dst.exists():
        raise SystemExit(f"{dst} exists; not overwriting")
    stage = Path.home() / "tmp/lerobot_staging" / a.dst
    if stage.exists():
        raise SystemExit(f"{stage} exists from an earlier run; remove it first")
    stage.mkdir(parents=True)
    train = [int(x) for x in a.train.split(",")]
    val = [int(x) for x in a.val.split(",")]
    tele = LeRobotDataset(f"local/{a.tele}", root=D / a.tele)
    hand = LeRobotDataset(f"local/{a.hand}", root=D / a.hand)
    n_all = tele.meta.total_episodes
    lengths = np.asarray(tele.meta.episodes["length"])
    tr = delete_episodes(tele, [e for e in range(n_all) if e not in train], output_dir=stage / "tele_train", repo_id="local/tele_train")
    va = delete_episodes(tele, [e for e in range(n_all) if e not in val], output_dir=stage / "tele_val", repo_id="local/tele_val")
    n_tr, n_hand = int(lengths[train].sum()), hand.meta.total_frames
    k = a.repeat or max(1, int(round(n_hand / n_tr)))
    parts = [(hand.repo_id, hand.root)] + [(tr.repo_id, tr.root)] * k + [(va.repo_id, va.root)]
    aggregate_datasets(repo_ids=[p[0] for p in parts], roots=[Path(p[1]) for p in parts],
                       aggr_repo_id=f"local/{a.dst}", aggr_root=stage / "out",
                       # one video file per source: packing re-muxes the mp4s and broke the timestamps
                       # (2026-12-14: "pts has no value", a frame query at 1543 s returned 9044 s)
                       concatenate_videos=False)
    out = LeRobotDataset(f"local/{a.dst}", root=stage / "out")
    n_h, n_t = hand.meta.total_episodes, len(train) * k
    layout = dict(hand=[0, n_h - 1], teleop_train=[n_h, n_h + n_t - 1], teleop_val=[n_h + n_t, n_h + n_t + len(val) - 1],
                  repeat=k, teleop_train_source_episodes=train, teleop_val_source_episodes=val,
                  frames=dict(hand=n_hand, teleop_train=n_tr * k, teleop_val=int(lengths[val].sum())),
                  sources=dict(hand=a.hand, tele=a.tele), total_episodes=out.meta.total_episodes, total_frames=out.meta.total_frames)
    assert out.meta.total_episodes == n_h + n_t + len(val), layout
    shutil.move(str(stage / "out"), str(dst))
    shutil.rmtree(stage)
    (ROOT / f"outputs/benchmark/{a.dst}_layout.json").write_text(json.dumps(layout, indent=1))
    print(json.dumps(layout))


if __name__ == "__main__":
    main()
