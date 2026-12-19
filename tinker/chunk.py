#!/usr/bin/env python3
"""Chunk smoothing for local ACT rollouts (2026-12-16): smooth each predicted chunk along time, crossfade switches.

Why: ACT's predicted 100-step chunks zig-zag on their own. Offline on recorded observations (act-l3-tele20-hand86 on
5 bb3_tele validation episodes, act-base50 40k on 3 pilot episodes): 7-10 velocity sign flips/s per arm joint inside
a chunk vs 0.06-0.12 in the demos' own next 100 actions, mean |2nd difference| 5-9x the demos'. The whole chunk is
known before any of it is played, so it can be smoothed with a symmetric (zero-phase) Gaussian: no lag, unlike the
causal one-euro filter in tinker/smooth.py. Sigma 2 frames removed every flip there and lowered the L1 to the demo
slightly (9.80 -> 9.77, 12.63 -> 12.60 deg).
Switches: with --policy.n_action_steps=N below the chunk size (100), the unplayed tail of the old chunk is blended
into the first `fade` steps of the new one with a linear weight, so the switch is spread out instead of one step.
ACT's own fix for both is temporal ensembling (Zhao et al., RSS 2023), but that needs a model call every frame
(31-58 ms on MPS against a 33 ms frame); this keeps one call per N frames. A deviation from LeRobot's defaults.

Live: CHUNK_SMOOTH="sigma=2,fade=10" ./eval/eval_policy.sh <ckpt> <run> <n> --policy.n_action_steps=90
(tinker/run.py installs it). Smoothing is done on normalized actions (the unnormalizer is affine per joint, so the
result is the same). Recorded actions are the smoothed ones (what was sent).
"""

import numpy as np
import torch


def gaussian_kernel(sigma: float) -> torch.Tensor:
    r = max(1, int(round(3 * sigma)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=torch.float32) / sigma) ** 2)
    return k / k.sum()


def smooth_chunk(chunk: torch.Tensor, sigma: float) -> torch.Tensor:
    """(B, T, D) -> same shape, Gaussian along T, edges padded with their end values."""
    if sigma <= 0:
        return chunk
    k = gaussian_kernel(sigma).to(chunk.device, chunk.dtype)
    r = (len(k) - 1) // 2
    b, t, d = chunk.shape
    x = chunk.transpose(1, 2).reshape(b * d, 1, t)
    x = torch.nn.functional.pad(x, (r, r), mode="replicate")
    x = torch.nn.functional.conv1d(x, k.view(1, 1, -1))
    return x.view(b, d, t).transpose(1, 2)


def crossfade(new: torch.Tensor, old_tail: torch.Tensor | None, fade: int) -> torch.Tensor:
    """Blend the old chunk's unplayed tail into the new chunk's first `fade` steps (weight on new: 1/(f+1) .. f/(f+1))."""
    if old_tail is None or fade <= 0 or old_tail.shape[1] == 0:
        return new
    f = min(fade, old_tail.shape[1], new.shape[1])
    w = torch.arange(1, f + 1, device=new.device, dtype=new.dtype).view(1, f, 1) / (f + 1)
    out = new.clone()
    out[:, :f] = w * new[:, :f] + (1 - w) * old_tail[:, :f]
    return out


def parse(spec: str) -> dict:
    p = {"sigma": 2.0, "fade": 10}
    for kv in filter(None, spec.split(",")):
        k, v = kv.split("=")
        p[k.strip()] = float(v) if k.strip() == "sigma" else int(v)
    return p


def install(spec: str) -> None:
    from lerobot.policies.act.modeling_act import ACTPolicy

    p = parse(spec)
    sigma, fade = p["sigma"], p["fade"]
    orig_reset, orig_drop = ACTPolicy.reset, getattr(ACTPolicy, "drop_queued_actions", None)

    def reset(self):
        orig_reset(self)
        self._tinker_tail = None

    def drop_queued_actions(self):
        orig_drop(self)
        self._tinker_tail = None

    def select_action(self, batch):
        self.eval()
        if self.config.temporal_ensemble_coeff is not None:
            raise SystemExit("CHUNK_SMOOTH and temporal ensembling don't mix; use one.")
        if len(self._action_queue) == 0:
            n = self.config.n_action_steps
            full = smooth_chunk(self.predict_action_chunk(batch), sigma)
            full = crossfade(full, getattr(self, "_tinker_tail", None), fade)
            self._tinker_tail = full[:, n:]
            self._action_queue.extend(full[:, :n].transpose(0, 1))
        return self._action_queue.popleft()

    ACTPolicy.reset = reset
    ACTPolicy.select_action = select_action
    if orig_drop is not None:
        ACTPolicy.drop_queued_actions = drop_queued_actions
    print(f"[tinker.chunk] ACT chunk smoothing on: sigma {sigma} frames, crossfade {fade} steps "
          "(crossfade needs --policy.n_action_steps below the chunk size)", flush=True)


# ---------------------------------------------------------------------------------------------------------------
# Queue-level version (2026-12-17, roadmap A2-A4): the same smoothing and crossfade for every LeRobot 0.7 engine that
# plays chunks from lerobot.policies.rtc.action_queue.ActionQueue: the local async engine (--inference.type=rtc,
# used for ACT with --inference.rtc.enabled=false) and the remote client (pi0.5, FLUX 3; chunk or RTC modes).
# At each new chunk, on the robot-space actions (degrees): Gaussian along the incoming chunk, then a linear crossfade
# from the old plan's unplayed steps over the first `fade` steps (fewer if the old plan has fewer left). Plain chunk
# appends (local async CHUNK mode) become an aligned replacement: the steps that elapsed during inference are dropped,
# as LeRobot already does for RTC, instead of queuing the new chunk behind the old one (which lags every action by the
# refill threshold). Model-space queues (RTC's prev_chunk_left_over) are left unsmoothed.
# Live: QUEUE_SMOOTH="sigma=2,fade=20" (tinker/run.py). Switch stats are printed at exit.
SWITCHES = []  # raw switch jump per new chunk: max over arm joints |smoothed new[0] - old[0]| (deg)


def _blend_into(new: torch.Tensor, old: torch.Tensor | None, sigma: float, fade: int) -> torch.Tensor:
    """new (T, D), old (L, D) unplayed robot-space actions -> smoothed, crossfaded new (T, D)."""
    out = smooth_chunk(new.unsqueeze(0).float(), sigma)[0].to(new.dtype)
    if old is not None and len(old):
        SWITCHES.append(float((out[0, :5] - old[0, :5]).abs().max()))
        out = crossfade(out.unsqueeze(0), old.unsqueeze(0).to(out.dtype), fade)[0]
    return out


def install_queue(spec: str) -> None:
    import atexit

    from lerobot.policies.rtc.action_queue import ActionQueue

    p = parse(spec)
    sigma, fade = p["sigma"], p["fade"]
    orig_replace, orig_future = ActionQueue._replace_actions_queue, ActionQueue.replace_future

    def _replace_actions_queue(self, original_actions, processed_actions, real_delay, task):  # caller holds the lock
        old = None if self.queue is None else self.queue[self.last_index :].clone()
        full = _blend_into(processed_actions, None, sigma, 0)  # smooth the whole chunk, then trim the elapsed steps
        d = max(0, min(real_delay, len(full)))
        future = full[d:]
        if old is not None and len(old):
            SWITCHES.append(float((future[0, :5] - old[0, :5]).abs().max()))
            future = crossfade(future.unsqueeze(0), old.unsqueeze(0).to(future.dtype), fade)[0]
        processed = torch.cat([full[:d], future])
        return orig_replace(self, original_actions, processed, real_delay, task)

    def replace_future(self, actions, provenance, *, snapshot):
        with self.lock:
            old = None if self.queue is None else self.queue[self.last_index :].clone()
        return orig_future(self, _blend_into(actions, old, sigma, fade), provenance, snapshot=snapshot)

    orig_merge = ActionQueue.merge

    def merge(self, original_actions, processed_actions, real_delay, action_index_before_inference=None, *,
              task=None, provenance=None, snapshot=None):
        if self.cfg.enabled:
            return orig_merge(self, original_actions, processed_actions, real_delay, action_index_before_inference,
                              task=task, provenance=provenance, snapshot=snapshot)
        with self.lock:  # plain chunks: aligned replacement instead of append (same delay rule as upstream)
            if snapshot is not None and snapshot.generation != self._generation:
                return False
            if snapshot is not None:
                delay = min(max(0, real_delay), max(0, self._cursor - snapshot.cursor))
            else:
                delay = self._check_and_resolve_delays(real_delay, action_index_before_inference)
            delay = min(delay, len(processed_actions) - 1)
            queue = self._replace_actions_queue(original_actions, processed_actions, delay, task)
            self._provenance_queue = [provenance] * len(queue)
            return True

    ActionQueue._replace_actions_queue = _replace_actions_queue
    ActionQueue.replace_future = replace_future
    ActionQueue.merge = merge

    def report():
        if SWITCHES:
            x = np.array(SWITCHES)
            print(f"[tinker.chunk] {len(x)} chunk switches; raw jump before the crossfade median {np.median(x):.1f}, "
                  f"p90 {np.percentile(x, 90):.1f}, max {x.max():.1f} deg", flush=True)

    atexit.register(report)
    print(f"[tinker.chunk] queue smoothing on: sigma {sigma} frames, crossfade {fade} steps, every engine "
          "(plain chunk appends become aligned replacements)", flush=True)


if __name__ == "__main__":  # self-check without a policy
    x = torch.cumsum(torch.randn(1, 100, 6), 1)
    y = smooth_chunk(x, 2.0)
    assert y.shape == x.shape and torch.allclose(smooth_chunk(torch.ones(1, 100, 6), 2.0), torch.ones(1, 100, 6))
    z = crossfade(torch.zeros(1, 100, 6), torch.ones(1, 10, 6), 10)
    print("fade weights on old:", np.round(z[0, :11, 0].numpy(), 3))
