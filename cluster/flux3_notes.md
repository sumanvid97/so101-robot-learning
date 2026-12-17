# FLUX 3 Action (LoRA on `flux-3-action-so101`): preparation notes, 2026-11-29

"Verified" = run on the pod. "Read" = taken from code or docs, not run. The Hub repos were not readable (gated, no login on the pod), so nothing about the so101 checkpoint's own `config.json` / `lora.json` is verified.

## Status

| Item | State |
|---|---|
| Environment `$T/env/venv-0.7-flux3` | Built and verified (below). `venv-0.7` untouched. Freeze: `$T/env/venv-0.7-flux3.freeze.txt`, constraints: `$T/env/venv-0.7-flux3.constraints.txt` |
| Hub login on the pod | **Not logged in** (`hf auth whoami`: "Not logged in"; no `HF_TOKEN`). Nothing downloaded. |
| Gated repos | `black-forest-labs/flux-3-action-so101` and `black-forest-labs/flux-3-action-base`: gated "auto", license "other" (FLUX Kommunity License). Anonymous `config.json`: HTTP 401. Accept at https://huggingface.co/black-forest-labs/flux-3-action-so101 and https://huggingface.co/black-forest-labs/flux-3-action-base, then `hf auth login` on the pod. |
| Smoke training | Not run: no weights, and `$T/datasets/bb_all_c640` did not exist yet. |
| `lerobot-policy-server` serving | **Cannot serve flux3 as is** (verified, below). |

### Environment (verified)
Python 3.13.5 (same interpreter as venv-0.7, via `uv venv`), `torch 2.13.0+cu130`, `torchvision 0.28.0+cu130` (installed first, pinned by constraints), `natten 0.21.7+torch2130cu130` (wheel from the whl.natten.org index, which links to the NATTEN GitHub release), `lerobot 0.7.0` with extras `feetech,training,core-scripts,flux3,remote,peft`, `transformers 5.22.2`, `peft 0.22.0`, `eclipse-zenoh 1.10.2`, `numpy 2.2.6`.
Checks on GPU 1: `torch.cuda.is_available()` True (H100), `from lerobot.policies.flux3 import Flux3Policy` works, a `natten.functional.na2d` call runs (bf16, finite). `lerobot-train --config_path` parse of the v0.7.0 `examples/flux3/lora.json` (with `policy.type=flux3`) works: EMA, PEFT r=32, gradient accumulation 4 all recognised.
- torchcodec cannot load in this env (the pod lacks `libavdevice.so.58` / `libavfilter.so.7`); **venv-0.7 has the same problem** (torchcodec 0.17), so LeRobot falls back to PyAV in both. Installed `torchcodec==0.13.0+cpu` as the doc says; no effect on decoding speed versus the ACT runs.
- The cu130 wheels need driver >= 580.65; the pod has 580.196.

## What the so101 checkpoint is (read from the v0.7.0 doc `docs/source/flux3.mdx`, not from the checkpoint)
| Setting | Value |
|---|---|
| camera keys | `observation.images.scene`, `observation.images.wrist` (same as ours, no rename map) |
| layout / canvas | two cameras side by side on 256x512 (each camera resized to 256x256, aspect not kept) |
| n_obs_steps / history snapshots | 8 / 2 (independently encoded visual snapshots) |
| condition_on_past_actions | true (past commands + state history) |
| action representation | command deltas, last channel (gripper) absolute (`delta_absolute_dims=[-1]`), channel loss weights `[1,1,1,1,1,2]` |
| chunk / executed | predicts 42, executes 32, 30 Hz |
| guidance | 3 / 3, eager (no compile) |
| normalization | the checkpoint's own quantiles (q01/q99 of state and of command deltas) saved in the processor files; **our dataset stats are not used**. `make_flux3_pre_post_processors_from_pretrained` drops the `normalizer_processor` overrides for history models. They assume the so101 joint order, units and calibration (ours: `so101-degrees-gripper-percent-v1`, degrees + gripper percent, should match; not checked against the quantiles). |
| augment | false in lora.json (class default false) |
| LoRA | rank 32, alpha 32, targets `.*\.(q_proj|k_proj|v_proj|attn_out|mlp_in|mlp_out)` on the DiT, fresh heads trained in full (read in `modeling_flux3.py`; lora.json sets `target_modules` null so this default applies) |
| optimizer | AdamW lr 1e-4 (heads x5), betas 0.9/0.999, wd 0, clip 1, no warmup/decay |
| budget | batch 2, gradient accumulation 4 (effective 8), 10,000 microsteps = 2,500 updates, save/eval every 500 microsteps, EMA constant decay 0.999, bf16, `dataset.eval_split` 0.2, caption dropout 0.1, gradient checkpointing on, seed 42, 4 workers (spawn) |

Training window per sample: images from frame -7 to +42 (50 frames per camera), actions -8..+41. Episodes shorter than ~50 frames give no samples. This is much heavier on video decoding than ACT (100 decoded frames per sample, PyAV only): raise `NUM_WORKERS` (instance has 256 CPUs), expect data-bound steps. Unmeasured.

## Camera sizes: our crops are NOT accepted by `side_by_side`
`Flux3Policy._cameras` requires all cameras to share (T, C, H, W) and raises otherwise; only the `grid` layout inserts a resize step (`CameraResizeProcessorStep`). Our `*_c640` copies are scene 480x640 and wrist 360x640, so `side_by_side` fails (read from code, not run). Options:
1. **`--policy.camera_layout=grid`** (recommended, unverified on weights): for two cameras `grid_shape(2)=(1,2)`, the same 256x256 cells in the same order as `side_by_side`; the only difference is that the wrist frame is first upsampled 360x640 -> 480x640. The saved processors contain the resize step, and the loaded config's camera layout is overridden by the CLI. Docs say no checkpoint was trained on `grid`; the geometry is identical, so I expect it to be a small shift, but that is a hypothesis. Must also be used at deployment.
2. A second training copy with both cameras the same size (e.g. both 480x640): needs a new `make_cropped_dataset` variant and the same size on the live feed. Not made (no new repo files allowed).
Either way the wrist camera ends up squeezed 16:9 -> 1:1 (scene 4:3 -> 1:1); the pretrained model saw whatever the community-dataset cameras gave it.

## Recommended command
Copy of the v0.7.0 `lora.json` is at `$T/scripts/flux3_lora.json` (the Hub package bundles one; the doc says they are the same, not checked). Weights must be in `$HF_HOME` first (offline run), see the download commands below.

```bash
T="${TINKER_CLUSTER_ROOT:?set TINKER_CLUSTER_ROOT, see remote.env.example}"  # cluster project root
export VENV=$T/env/venv-0.7-flux3 CUDA_VISIBLE_DEVICES=1     # GPU 0 is reserved for pi0.5
export BATCH_SIZE=2 NUM_WORKERS=8 SAVE_FREQ=500
export POLICY_ARGS="--config_path=$T/scripts/flux3_lora.json --policy.path=black-forest-labs/flux-3-action-so101 --policy.camera_layout=grid"
# steps are MICROsteps: 10000 = 2500 optimizer updates at accumulation 4; keep steps/save_freq/eval_steps divisible by 4.
$T/scripts/train_act.sh bb_all_c640 flux3-bb-v1 10000 \
    --dataset.eval_split=0 --eval_steps=0          # no validation; see the next section for explicit validation episodes
```
Equivalent direct call: `$VENV/bin/lerobot-train --config_path=$T/scripts/flux3_lora.json --policy.path=black-forest-labs/flux-3-action-so101 --policy.camera_layout=grid --policy.device=cuda --policy.push_to_hub=false --dataset.repo_id=videsh-suman2/bb_all_c640 --dataset.root=$T/datasets/bb_all_c640 --output_dir=$T/train/flux3-bb-v1 --job_name=flux3-bb-v1 --steps=10000 --batch_size=2 --num_workers=8 --save_freq=500 --log_freq=100 --trackio.enable=false --dataset.eval_split=0 --eval_steps=0`

How `train_act.sh` interacts with `lora.json` (CLI flags override the config file; checked by parsing with `--dataset.eval_split=0` over lora.json's 0.2):
- `--batch_size` (script default 8) overrides lora.json's 2: set `BATCH_SIZE=2`. Accumulation 4 stays from lora.json (`accelerator.gradient_accumulation.steps`); raise only through that key.
- `--save_freq` (default 5000), `--num_workers` (16), `--log_freq` (100) override lora.json's 500 / 4 / 20; set `SAVE_FREQ=500` (multiple of 4).
- `--dataset.eval_split` stays 0.2 and `eval_steps` 500 from lora.json unless overridden; `eval_steps>0` with `eval_split=0` is an error, so pass both.
- `--config_path` is only given through `POLICY_ARGS`; the script's resume branch (`--config_path=<last>/train_config.json --resume=true`) is unaffected.
- No conflict with `--policy.device=cuda`, `--policy.push_to_hub=false`, `--output_dir`, `--job_name`, `--trackio.enable=false`.
- The script's `HF_HUB_OFFLINE=1` default is right once everything is cached; the checkpoint's saved config also points at the VAE and text encoder in `flux-3-action-base` at a pinned revision, so that repo's `video_vae.safetensors` and `text_encoder/` must be in the cache at that revision (read `video_vae_id` / `text_encoder_id` in the so101 `config.json` once readable).
- `launch_run.sh` / `early_stop.py` watch the log for `step N: eval_loss=X`; whether flux3's offline eval logs that line (and whether its loss is a useful stopping signal: video + action MSE, raw weights) was not checked.

### Downloads, once the licenses are accepted and the pod is logged in (about 14 GB + 11.4 GB)
```bash
export HF_HOME=$T/cache/hf
$T/env/venv-0.7-flux3/bin/hf auth login                      # you, on the pod
$T/env/venv-0.7-flux3/bin/hf download black-forest-labs/flux-3-action-so101          # 13.9 GB model.safetensors + configs + lora.json
$T/env/venv-0.7-flux3/bin/hf download black-forest-labs/flux-3-action-base --include 'video_vae.safetensors' 'text_encoder/*'   # 2.5 GB + about 8.9 GB
```
(Skips the 14 GB `flux-3-action-base.safetensors` trunk and the demo mp4.)

## Validation episodes in place of the 20% hold-out
`dataset.eval_split` holds out the **last `ceil(n * eval_split)` episodes per task**, taken in the order of `--dataset.episodes` (order is preserved; no sorting) or of the dataset if that is unset. There is no explicit "eval episodes" argument. To use your own validation set `V` (one task in the dataset): pass `--dataset.episodes='[<train ids>, <val ids>]'` with the validation ids **last**, and `--dataset.eval_split=F` with `ceil(N*F) = len(V)`, e.g. `F = (len(V) - 0.5) / N` (N = len(train)+len(V); 100 episodes with 10 validation: F=0.095). Check the log line `Train/eval split: X train, Y eval`. The same pattern as `launch_run.sh` already uses for ACT. Add `--eval_steps=500`; the eval loss is computed with raw (non-EMA) weights. With several tasks the rule applies per task.

## Serving (verified failure, read for the rest)
`lerobot-policy-server` -> `load_deployment` -> `PolicyRunner` calls `policy.chunk_inference_spec()`. `Flux3Policy` does not override it, so the base-class default runs and raises for any history-conditioned config. Reproduced on the pod with a `Flux3Config` using our feature shapes:
- `n_obs_steps=1` (class default): `Chunk inference cannot sample temporal history (observation_delta_indices)`.
- `n_obs_steps=8, history_snapshots=2, condition_on_past_actions=True` (so101 checkpoint): `Chunk inference requires n_obs_steps=1; observation history is unsupported.`
So the stock server cannot serve flux3, and `eval/eval_policy.sh INFERENCE=remote` will not work. Not tried: a custom server (or a subclass overriding `chunk_inference_spec`) around `Flux3Policy.select_action` plus its stateful processors (the preprocessor buffers history, the postprocessor integrates deltas and needs the preprocessor's anchor; both must be reset per episode and the session must be exclusive). That is a small piece of custom code, not a config change; ask before writing it.
Local inference on the Mac is not an option: the VAE needs NATTEN (CUDA wheels only) and the model is 7B. RTC/async inference is unsupported by flux3 (doc). Latency per chunk (4 sampling steps, guidance 3/3 on an H100) is unmeasured; `server_flux3.yaml` keeps the 5 s deadline of the ACT file.
`cluster/serving/server_flux3.yaml` is a draft of the config for such a server; it cannot be started by `lerobot-policy-server` today.

## Unresolved risks
1. Nothing about the so101 checkpoint is verified until the license is accepted and the pod is logged in (config, lora.json, quantiles, pinned base revision).
2. `grid` instead of `side_by_side` is a deviation from the trained layout (identical cell geometry, different wrist pre-resize). Measure by comparing offline action error against a `side_by_side` run on a same-size copy if it matters.
3. Quantiles are the so101 package's: if our calibration differs from the community data, deltas and states are mis-scaled. Check q01/q99 against `bb_all_c640` state/action ranges when the files are readable.
4. GPU memory and seconds/step with 50-frame windows, batch 2, are unmeasured (smoke run skipped). Data loading (PyAV, 100 frames per sample) is the likely bottleneck.
5. Serving: needs custom code (above); closed-loop evaluation on the arm is blocked until then.
6. The task caption comes from the dataset `task` ("Put the black block in the mini bowl"); the so101 model was trained on other captions; `caption_dropout` 0.1 is on.
