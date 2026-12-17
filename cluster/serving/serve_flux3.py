#!/usr/bin/env python3
"""lerobot-policy-server for a FLUX 3 Action (flux3) checkpoint, lerobot 0.7.0, run on the pod.

Why a wrapper: the stock server asks Flux3Policy.chunk_inference_spec(), and the base-class
default raises for history-conditioned configs (n_obs_steps=8). Also, the remote client sends one
observation per chunk request (about every 1 s), not one per control tick, so the 8 consecutive 30 Hz
frames / states / past commands the history preprocessor expects never reach the server.

What this does (everything else is the stock server, config, warmup, session handling):
 0. Flux3Policy.validate_chunk_input_features: image sizes are free with camera_layout=grid (see the function).
 1. Flux3Policy.chunk_inference_spec() -> prediction_steps = chunk_size (42), execution_steps =
    n_action_steps (32), current_observation_only. (Monkeypatched in this process only.)
 2. PolicyRunner -> Flux3Runner, which before every request rebuilds the history from the CURRENT
    observation only: the 8-frame image/state deque is cleared (so it is filled with 8 copies of the
    current frame by the preprocessor's own cold-start branch) and the command anchor is reset to the
    current measured state (the preprocessor's own cold-start default). So a stationary history is fed
    on every request. The history preprocessor otherwise appends one entry per call, i.e. per ~1 s
    request, which would be wrong. Per-episode state: none is kept across requests, so the server's
    reset-on-session/episode (runner.reset -> preprocessor/postprocessor/policy reset) is trivially
    correct.
 Deviation from training: the model was trained with real 30 Hz motion history (frames -7..0, past
 commands -8..-1). Stationary history removes velocity cues; measure with replay_check.py.
 On the arm (2026-12-04) it froze after the first lift, so:
 3. History mode "client" (automatic when the deployment declares observation.hist.* features, i.e.
    server_flux3_hist.yaml; the Mac adds them with cluster/serving/flux3_history.py): the request carries the
    frame 7 ticks back per camera, the last 8 states and the 8 commands sent before the current tick.
    Flux3Runner._batch replays ticks t-7..t-1 through the checkpoint's own preprocessor (setting the history
    step's last_command per tick, as replay_check.py's "native" mode does), then the stock code processes tick t.
    The model reads only frames t-7 and t of the 8 (history_snapshots=2 -> snapshot indices [0, 7]), so ticks
    t-6..t-1 reuse the t-7 frame; their states and commands are the true ones.

Usage (pod, env venv-0.7-flux3): serve_flux3.py --config_path=server_flux3.yaml --model.repo_or_path=<ckpt>
"""

import logging
import os

import torch
from dataclasses import replace

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from lerobot.inference import PolicyRunner  # noqa: E402
from lerobot.policies import ChunkPolicySpec  # noqa: E402
from lerobot.policies.flux3 import modeling_flux3  # noqa: E402
from lerobot.policies.flux3.modeling_flux3 import Flux3Policy  # noqa: E402
from lerobot.policies.rtc.modeling_rtc import RTCProcessor  # noqa: E402
from lerobot.policies.flux3.processor_flux3 import ObservationHistoryNormalizerProcessorStep  # noqa: E402
from lerobot.remote_inference import deployment  # noqa: E402

logger = logging.getLogger("tinker.serve_flux3")
HIST = "observation.hist."  # client-supplied history features (server_flux3_hist.yaml, flux3_history.py)

# Shared GPU: FLUX3_MEM_GB makes this process fail with an OOM of its own before it can take memory from
# the training runs on the same GPU.
if os.environ.get("FLUX3_MEM_GB"):
    torch.cuda.set_per_process_memory_fraction(
        float(os.environ["FLUX3_MEM_GB"]) * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )


def _flux3_chunk_spec(self: Flux3Policy) -> ChunkPolicySpec:
    cfg = self.config
    if cfg.conditioning != "history":
        raise ValueError("serve_flux3 handles history-conditioned flux3 checkpoints")
    if cfg.use_relative_actions:
        raise ValueError("flux3 state-relative actions need RTC; not supported")
    from lerobot.inference.contracts import ExecutionMode

    # rtc_guided: added 2026-12-14 (serve_flux3.py RTC block); RTC keeps the full prediction horizon.
    return ChunkPolicySpec(prediction_steps=cfg.chunk_size, execution_steps=cfg.n_action_steps,
                           modes=(ExecutionMode.CHUNK, ExecutionMode.RTC_GUIDED))


def _flux3_validate_features(self: Flux3Policy, features) -> None:
    """Names must match the checkpoint; with camera_layout=grid any camera size is accepted.

    The saved config of a checkpoint finetuned from flux-3-action-so101 still lists the base's 256x256 camera
    shapes, although training fed the 480x640 / 360x640 crops (the grid layout's resize step makes the cells
    256x256). The stock exact-shape check would reject the wire features we actually send."""
    expected = self.config.input_features or {}
    supplied = {f.name: f for f in features if not f.name.startswith(HIST)}  # history features: Flux3Runner._batch
    if supplied.keys() != expected.keys():
        raise ValueError("Canonical feature names must exactly match policy input_features.")
    for name, pf in expected.items():
        f = supplied[name]
        if pf.type.name == "VISUAL":
            if f.kind != "rgb" or len(f.shape) != 3 or f.shape[2] != 3:
                raise ValueError(f"{name}: expected an HxWx3 rgb feature")
            # Other layouts (the base flux-3-action-so101 is side_by_side, 256x256 per camera): Flux3Runner._batch
            # resizes every camera to the checkpoint's shape, so any size is accepted here too.
        elif f.kind != "tensor" or f.shape != tuple(pf.shape):
            raise ValueError(f"Tensor feature shape differs from checkpoint: {name}.")


# ---------------------------------------------------------------- real-time chunking (2026-12-14)
# LeRobot 0.7's flux3 raises on RTC arguments. This adds guided RTC (Black et al. 2025) with LeRobot's own
# RTCProcessor.denoise_step, applied to the action stream's velocity inside flux3's sampler (no extra model
# pass: LeRobot's correction uses an identity Jacobian). The previous chunk's unexecuted actions arrive from
# the client as canonical (absolute degree) commands; flux3's model space is quantile-scaled consecutive deltas
# from the last sent command (gripper absolute), so the prefix is re-encoded against THIS request's anchor
# (LeRobot only re-anchors its own RelativeActionsProcessorStep). Video stream untouched.
# Guidance weight: LeRobot's default max 10 is tuned for 10 Euler steps; flux3's UniPC sampler with 2 steps
# turns the correction into x0 + t*w*err, so w=10 overshoots ~10x and w=1 replaces x0 on the frozen prefix.
_RTC_CTX = {}  # ctx: per-call sampler guidance; canonical/hist: set by Flux3Runner (the PEFT wrapper hides policy attributes)


def _canonical_to_model(hist, canonical, anchor):
    """Absolute commands (L, D) -> flux3 model-space actions (L, D), deltas from `anchor` (D,)."""
    P = canonical.float().to(anchor.device)
    prev = torch.cat([anchor[None].float(), P[:-1]], 0)
    vals = P - prev
    vals[:, hist.absolute_dims] = P[:, hist.absolute_dims]
    return hist.scale(vals[None], "action")[0]


def _rtc_solver(solver):
    def run(samples, predict_velocity, **kw):
        ctx = _RTC_CTX.get("ctx")
        if ctx is None:
            return solver(samples, predict_velocity, **kw)

        def guided(s, t):
            v = predict_velocity(s, t)
            tt = float(t) / 1000.0 if isinstance(t, torch.Tensor) and not t.is_floating_point() else float(t)
            k = ctx["key"]
            x = s[k].float()
            if x.shape != ctx["target"].shape:
                raise ValueError(f"RTC target {tuple(ctx['target'].shape)} vs action stream {tuple(x.shape)}")
            vk = v[k].float().detach()
            g = ctx["proc"].denoise_step(x_t=x, prev_chunk_left_over=ctx["target"], inference_delay=ctx["delay"],
                                         time=tt, original_denoise_step_partial=lambda _x: vk,
                                         execution_horizon=ctx["horizon"])
            if os.environ.get("TINKER_RTC_DEBUG"):
                w = ctx["proc"].get_prefix_weights(ctx["delay"], ctx["horizon"], x.shape[1])
                x0 = x - tt * vk
                logger.warning("rtc t=%.3f delay=%d horizon=%d |err| on prefix %.4f |v change| %.4f", tt, ctx["delay"],
                               ctx["horizon"], float(((ctx["target"] - x0)[0] * w[:, None].to(x0)).abs().mean()),
                               float((g - vk).abs().mean()))
            v = dict(v)
            v[k] = g.detach().to(v[k].dtype)
            return v

        return solver(samples, guided, **kw)

    return run


modeling_flux3.sampling.cosmos_unipc_order2 = _rtc_solver(modeling_flux3.sampling.cosmos_unipc_order2)
modeling_flux3.sampling.euler = _rtc_solver(modeling_flux3.sampling.euler)
_flux3_predict_action_chunk = Flux3Policy.predict_action_chunk


def _flux3_rtc_predict_action_chunk(self, batch, *, inference_delay=0, prev_chunk_left_over=None, **kwargs):
    rtc_cfg = getattr(self.config, "rtc_config", None)
    canonical = _RTC_CTX.get("canonical")
    hist = _RTC_CTX.get("hist")
    if os.environ.get("TINKER_RTC_DEBUG"):
        logger.warning("rtc call: prefix %s canonical %s cfg %s", None if prev_chunk_left_over is None else tuple(prev_chunk_left_over.shape),
                       None if canonical is None else tuple(canonical.shape), rtc_cfg)
    guide = os.environ.get("FLUX3_RTC_GUIDE", "1") != "0"  # 0: RTC protocol only (for FLUX3_RAMP), no guidance
    if not guide or prev_chunk_left_over is None or canonical is None or len(canonical) == 0 or rtc_cfg is None or not rtc_cfg.enabled:
        return _flux3_predict_action_chunk(self, batch, **kwargs)
    model = _canonical_to_model(hist, canonical, hist.output_anchor[0])  # (L, D)
    L, cfg = len(model), self.config
    target = torch.zeros(1, cfg.chunk_size, model.shape[1], device=model.device)
    target[0, :L] = self._flip(model[None])[0] * cfg.action_scale  # sampler units (pre-flip x action_scale)
    _RTC_CTX["ctx"] = dict(key=f"x_{self.modality}", target=target, delay=int(inference_delay),
                           horizon=min(rtc_cfg.execution_horizon, L), proc=RTCProcessor(rtc_cfg))
    try:
        return _flux3_predict_action_chunk(self, batch, **kwargs)
    finally:
        _RTC_CTX.pop("ctx", None)



class Flux3Runner(PolicyRunner):
    """PolicyRunner that synthesizes a stationary history from each request's observation."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        hist = [s for s in self.preprocessor.steps if isinstance(s, ObservationHistoryNormalizerProcessorStep)]
        if len(hist) != 1:
            raise ValueError("flux3 history preprocessor step not found")
        self._hist = hist[0]
        _RTC_CTX["hist"] = self._hist  # RTC: the model-space prefix needs this request's anchor and scales
        # The client sends delay = ceil(turnaround / 33 ms) and the server rejects delay > capabilities.prediction_steps
        # ("Invalid RTC delay"), a hard session fault. With 42 predicted steps that is a 1.4 s turnaround, which the
        # 7B model plus a ~0.3 s tunnel can exceed on a shared GPU. The delay is only an RTC input and is ignored in
        # chunk mode, so advertise a larger limit (default 150 = 5 s, the action deadline). The policy spec used
        # for the actual prediction stays at chunk_size; execution_steps is unchanged.
        # Chunk-only deployments: in RTC mode the client checks every chunk is exactly prediction_steps long (and the
        # delay, ~17-19 steps at 0.29 s per chunk, is well below 42), so the limit stays at chunk_size there.
        from lerobot.inference.contracts import ExecutionMode

        if ExecutionMode.RTC_GUIDED not in self.capabilities.modes:
            cap = int(os.environ.get("FLUX3_DELAY_CAP_STEPS", "150"))
            self.capabilities = replace(self.capabilities, prediction_steps=max(cap, self.capabilities.prediction_steps))
        # FLUX3_SET="guidance_scale=1.0 num_inference_steps=2": sampler overrides (2026-12-04 profile: 8 DiT passes
        # x 101 ms = 0.81 s of the 0.89 s chunk; guidance 1 or 2 steps halve it). Changes the samples: score first.
        for kv in os.environ.get("FLUX3_SET", "").split():
            k, v = kv.split("=")
            old = getattr(self.policy.config, k)
            setattr(self.policy.config, k, v if isinstance(old, str) else type(old)(v))
            logger.info("flux3 override %s = %s (checkpoint: %s)", k, getattr(self.policy.config, k), old)
        names = {f.name for f in self.capabilities.features}
        self._hist_cams = sorted(n[len(HIST):-len("_t7")] for n in names if n.startswith(HIST) and n.endswith("_t7"))
        self.history_mode = "client" if self._hist_cams else "repeat"  # repeat = stationary history
        if self.history_mode == "client":
            need = {f"{HIST}state", f"{HIST}commands"} | {f"observation.images.{c}" for c in self._hist_cams}
            if not need <= names:
                raise ValueError(f"client history needs features {sorted(need - names)}")
        logger.info("flux3 history mode: %s %s", self.history_mode, self._hist_cams)

    def _batch(self, observation):
        """Stock validation and batching; in client mode, replay ticks t-7..t-1 into the history step first."""
        batch = super()._batch(observation)
        hist = {k: batch.pop(k) for k in list(batch) if k.startswith(HIST)}
        if self.policy.config.camera_layout != "grid":  # cameras must share one size before compositing
            for k in [k for k in batch if k.startswith("observation.images.")] + [k for k in hist if k.endswith("_t7")]:
                (batch if k in batch else hist)[k] = self._resize(batch[k] if k in batch else hist[k])
        if not hist:
            return batch
        states, commands = hist[f"{HIST}state"][0], hist[f"{HIST}commands"][0]  # (8, 6) each, oldest first
        n = self._hist.n_obs_steps
        if states.shape[0] != n or commands.shape[0] != n:
            raise ValueError(f"history features must have {n} rows")
        gap = float((states[-1] - batch["observation.state"][0]).abs().max())
        if gap > 1e-3:
            logger.warning("history state row t differs from observation.state by %.3f deg", gap)
        if not getattr(self, "_hist_logged", False):
            self._hist_logged = True
            logger.info("client history: states %s commands %s; joint travel over the 8 ticks %.2f deg",
                        tuple(states.shape), tuple(commands.shape), float((states[-1] - states[0])[:5].abs().max()))
        device = self.policy.config.device
        for i in range(n - 1):  # ticks t-7 .. t-1
            tick = dict(batch)
            for cam in self._hist_cams:
                tick[f"observation.images.{cam}"] = hist[f"{HIST}{cam}_t7"].clone()  # only index 0 of 7 is read
            tick["observation.state"] = states[i][None].clone()
            self._hist.last_command = commands[i][None].to(device)  # command sent at the tick before tick i
            self.preprocessor(tick)
        self._hist.last_command = commands[n - 1][None].to(device)  # sent at t-1; the stock call appends tick t
        return batch

    def _resize(self, img):
        """(1, 3, H, W) -> the checkpoint's camera shape (256x256 for the base). Squashes the aspect ratio,
        as a 640x480 recording resized to 256x256 would be; the base's training resize is not documented."""
        import torch.nn.functional as F
        h, w = next(iter(self.policy.config.image_features.values())).shape[-2:]
        if tuple(img.shape[-2:]) == (h, w):
            return img
        out = F.interpolate(img.float(), size=(h, w), mode="bilinear", align_corners=False, antialias=True)
        return out.round_().clamp_(0, 255).to(img.dtype) if img.dtype == torch.uint8 else out

    def predict(self, observation, **kwargs):
        # Fresh cold start every request: 8 x current frame/state, past commands = measured state.
        self._hist.observations.clear()
        self._hist.commands.clear()
        # replay_check.py sets anchor_override to test the command-anchor effect; the server never does.
        override = getattr(self, "anchor_override", None)
        self._hist.last_command = None if override is None else override.clone()
        self._hist.output_anchor = None
        canonical = kwargs.get("canonical_continuation")
        _RTC_CTX["canonical"] = canonical  # RTC prefix (absolute), or None
        try:
            chunk = super().predict(observation, **kwargs)
        finally:
            _RTC_CTX["canonical"] = None
        # FLUX3_RAMP=N (2026-12-14): linear crossfade from the old plan to the new chunk over the N steps after the
        # switch, arm joints only, in absolute degrees. LeRobot's client blend holds a constant incoming weight and
        # then cuts over (a second step); this ramps. Needs the RTC protocol (the client sends the old plan + delay).
        n = int(os.environ.get("FLUX3_RAMP", "0"))
        if n and canonical is not None and len(canonical):
            d0 = int(kwargs.get("inference_delay", 0))
            a = chunk.canonical_actions.clone()  # may be an inference-mode tensor: no in-place update on it
            old = canonical.to(a).clone()
            # 2026-12-16: on the arm the old plan is only ~25-27 steps (42 minus ~15 played) and the client's delay
            # estimate (max recent turnaround) ~21, so a ramp starting at d0 ran out of old plan after 4-6 steps and
            # still ended in a jump. Start it early enough to fit; the client splices at its measured progress
            # (~15-16), before either start, so the played old-plan steps are unchanged.
            d0 = max(0, min(d0, len(old) - n))
            for j in range(min(d0 + n, len(old), len(a))):
                r = 0.0 if j < d0 else (j - d0 + 1) / (n + 1)
                a[j, :5] = (1 - r) * old[j, :5] + r * a[j, :5]
            chunk = replace(chunk, canonical_actions=a)
        return chunk


Flux3Policy.chunk_inference_spec = _flux3_chunk_spec
Flux3Policy.supports_rtc = lambda self: True
Flux3Policy.predict_action_chunk = _flux3_rtc_predict_action_chunk
Flux3Policy.validate_chunk_input_features = _flux3_validate_features
deployment.PolicyRunner = Flux3Runner

if __name__ == "__main__":
    from lerobot.scripts.lerobot_policy_server import main

    main()
