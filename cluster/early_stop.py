#!/usr/bin/env python3
"""Early stopping for lerobot-train, which has none: watch the log for validation losses and stop training.

Usage: early_stop.py <train_log> <tmux_session> <out_json> <patience_evals> <min_rel_improvement>
  e.g. early_stop.py $T/logs/act-base10.log tinker-act-base10 $T/train/act-base10/early_stop.json 6 0.005

lerobot-train logs "step N: eval_loss=X" every --eval_steps (set --save_freq to the same value so the
best step has a checkpoint). An eval counts as an improvement only if it beats the best loss so far by
more than min_rel_improvement (relative). After `patience_evals` evals in a row without one, the tmux
session running the training is killed. out_json gets the best step (lowest loss seen), all evals and
why it stopped; it is also written when the training ends on its own (step cap reached or crash).
Standard library only. Run it in its own tmux session next to the training.
"""
import json
import re
import subprocess
import sys
import time

log_path, session, out_json, patience, min_rel = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5])
PAT = re.compile(r"step (\d+): eval_loss=([0-9.]+)")


def read_evals() -> dict[int, float]:
    try:
        with open(log_path, errors="replace") as f:
            return {int(s): float(v) for s, v in PAT.findall(f.read())}  # dict: a resumed run repeats steps
    except FileNotFoundError:
        return {}


def session_alive() -> bool:
    # "=" = exact name: a plain -t matches by prefix, so tinker-<run> would also match the watcher's own
    # tinker-<run>-es session and the watcher would never see the training end (bug found 2026-11-29).
    return subprocess.run(["tmux", "has-session", "-t", f"={session}"], capture_output=True).returncode == 0


def write(evals: dict[int, float], reason: str, last_improved_step: int | None) -> None:
    best_step = min(evals, key=evals.get) if evals else None
    with open(out_json, "w") as f:
        json.dump({"reason": reason, "best_step": best_step, "best_eval_loss": evals.get(best_step),
                   "last_improvement_step": last_improved_step, "patience_evals": patience,
                   "min_rel_improvement": min_rel, "evals": sorted(evals.items())}, f, indent=1)
    print(f"early_stop: {reason}; best step {best_step} loss {evals.get(best_step)}", flush=True)


bar = None          # loss an eval must beat to count as an improvement
since = 0           # evals since the last improvement
last_improved = None
seen = 0            # evals already processed, in step order
while True:
    alive = session_alive()
    evals = read_evals()
    steps = sorted(evals)
    for s in steps[seen:]:
        if bar is None or evals[s] < bar * (1 - min_rel):
            bar, since, last_improved = evals[s], 0, s
        else:
            since += 1
    seen = len(steps)
    if since >= patience:
        subprocess.run(["tmux", "kill-session", "-t", f"={session}"])
        write(evals, f"stopped: {patience} evals without a {min_rel:.1%} improvement", last_improved)
        break
    if not alive:
        write(evals, "training ended before the patience ran out", last_improved)
        break
    time.sleep(30)
