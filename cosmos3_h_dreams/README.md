<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Cosmos3-H-Dreams setup and usage

Cosmos3-H-Dreams generates surgical video from an initial frame and instrument
actions. It supports offline replay and live headset browser sessions using
the included FlashDreams framework. Start with the repository
[Quick Start](../README.md#quick-start) for a single launch command.

All commands below run from the repository root. The distribution name is
`flashdreams-cosmos3-h-dreams`, the Python import is `cosmos3_h_dreams`, and the
application name is `cosmos3-h-dreams`.

## Installation and assets

```bash
uv sync --package flashdreams-cosmos3-h-dreams --locked
```

Install system `ffmpeg` for MP4 output. See the root
[System Requirements](../README.md#system-requirements) for the GPU environment.
The commands use `--no-sync` after installation to keep the existing environment.

Supply a checkpoint and matching scene assets. For reference, example data is available in [example_data/scenes](../assets/example_data/scenes/).
The bundled image comes from `episode_004148` of the
CMR surgical (cholecystectomy) data in
[Open-H-Embodiment](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Open-H-Embodiment)
and retains its [CC-BY-4.0 license](../LICENSES/CC-BY-4.0.txt). See the
[example-data attribution](../THIRD-PARTY-NOTICES)
for contributor credit and format information.
The bundled `trajectory.npy` is an NVIDIA-generated example action trajectory
for this project, licensed under Apache-2.0. It is
separate from the dataset-derived image.

Asset paths resolve from the launch directory, including
when a session YAML lives in another directory. Supply the checkpoint through
`--checkpoint` or `runtime.checkpoint` in the session YAML; the CLI option
overrides the YAML value.

Replay actions must be a finite `float32` NumPy array shaped `[N, 28]`. Four action
rows correspond to one latent video frame. Use actions normalized for the
checkpoint, or supply `--normalizer /path/to/normalizer.npz` with 28-element
`offset` and `scale` arrays. JSON normalizers are not accepted. Do not normalize
an already-normalized replay twice. The runtime pads actions to the model's
64-dimensional input width.

The Wan VAE, tokenizer, and standard TAEHV decoder can fetch assets on first use.
The optional `taehv2super` decoder requires an accessible checkpoint specified by
`COSMOS3_H_DREAMS_TAEHV2SUPER_CHECKPOINT`.

## Inference presets

Select a model preset with `--config` (default: `realtime-4step`). Presets supply
inference settings; asset paths and output destinations are configured separately.
Explicit CLI options override preset values. Definitions live in
[config.py](cosmos3_h_dreams/config.py).

| Preset | Decoder | Latent frames/chunk | Denoising steps | Cache | Precision |
| --- | --- | --- | --- | --- | --- |
| `realtime-2step` | TAEHV | 2 | 2 | Compiled FadeMem | BF16 |
| `realtime-4step` | TAEHV | 2 | 4 | Compiled FadeMem | BF16 |
| `realtime-4step-fp8` | TAEHV | 2 | 4 | Compiled FadeMem | FP8 |
| `realtime-4step-hybrid` | TAEHV | 2 | 4 | Compiled FadeMem | Hybrid (12 FP8 + 24 NVFP4) |
| `realtime-4step-nvfp4` | TAEHV | 2 | 4 | Compiled FadeMem | NVFP4 |
| `offline-hq` | Wan | 4 | 4 | Compiled block | BF16 |
| `debug` | Wan | 4 | 4 | Eager `cat` | BF16 |

Legacy preset names (`base`, `wan-taehv-chunk2-fademem-compile`,
`wan-taehv-chunk2-2steps-fademem-compile`, etc.) remain supported as aliases.

All named presets use the Wan image encoder, a 480 × 832 canvas, domain 25,
and 10 Hz model timing. Compiled presets automatically enable CUDA graphs,
overlapping cache updates, grouped FadeMem history rotation, temporal RoPE reuse,
compiled FadeMem refresh, and split GQA refresh attention on CUDA. Pass
`--no-compile-denoise` to run eagerly without compilation. Choose settings
that match the checkpoint's training conditions; other resolutions and domain
IDs require separate validation. Height and width must be divisible by 16.

Headset serving uses an independent preset via `--headset-config` (or
`headset.preset` in session YAML). Overlapping playback, GPU frame conversion,
a dedicated inference thread, and deadline-paced JPEG encoding are always enabled.

| Headset preset | Acquisition (`--headset-input-fps`) | Playback (`--display-fps`) | Lead (`--generation-lead-ms`) |
| --- | --- | --- | --- |
| `headset-auto` *(default)* | `auto` (matches `display_fps`) | `auto` (calibrated on GPU) | `auto` (calibrated + rolling p90) |
| `headset-20fps` *(alias `headset-base`)* | 30 Hz | 20 fps | 0 ms |
| `headset-30fps` *(alias `headset-30fps-lead265`)* | 30 Hz | 30 fps | 265 ms |

The bundled session configs—[real_time_2steps.yaml](configs/real_time_2steps.yaml)
(`realtime-2step`), [real_time_4steps.yaml](configs/real_time_4steps.yaml)
(`realtime-4step`), and
[real_time_4steps_first12fp8.yaml](configs/real_time_4steps_first12fp8.yaml)
(`realtime-4step-hybrid`, first 12 MLP layers FP8 + remaining NVFP4)—all use
`headset-auto` so playback rate, acquisition rate, and generation lead adapt to
your GPU and precision automatically. Pass explicit values (e.g.
`--display-fps 30`, `--headset-input-fps 30`, `--generation-lead-ms 145`) to pin
any of them. Changing display FPS only changes playback pacing; changing model
FPS changes temporal conditioning.

We recommend using the 4-step checkpoint (`c3-h-d_4-step_model_bf16.safetensors`) with `realtime-4step` (or its quantized variants), and the 2-step checkpoint (`c3-h-d_2-step_model_bf16.safetensors`) with `realtime-2step`. Mixing them may result in suboptimal visual quality.

We recommend using the 4-step checkpoint (`c3-h-d_4-step_model_bf16.safetensors`) with the `wan-taehv-chunk2-fademem-compile` preset, and the 2-step checkpoint (`c3-h-d_2-step_model_bf16.safetensors`) with the `wan-taehv-chunk2-2steps-fademem-compile` preset. Mixing them may result in suboptimal visual quality.

## Offline replay

```bash
uv run --no-sync --package flashdreams-cosmos3-h-dreams \
  flashdreams-run cosmos3-h-dreams \
  --output mp4 --output-path replay.mp4 \
  --config offline-hq \
  --checkpoint checkpoints/model.safetensors \
  --initial-frame assets/example_data/scenes/example_frame.png \
  --actions assets/example_data/scenes/trajectory.npy
```

Block cache and FadeMem require full chunks, including the final chunk: the action row
count must be divisible by `4 × chunk_size` (8 for chunk2, 16 for chunk4). Use
eager `cat` for a partial final chunk, for example with `--config debug`.

For available options:

```bash
uv run --no-sync --package flashdreams-cosmos3-h-dreams \
  flashdreams-run cosmos3-h-dreams --help
```

## Headset browser sessions

Generate `cert.pem` and `key.pem` as shown in the root
[Quick Start](../README.md#quick-start). Keep the key private. The certificate
must cover the IP or hostname used by the headset; regenerate it if that changes.

```bash
uv run --no-sync cosmos3-h-dreams-run headset \
  --session-config cosmos3_h_dreams/configs/real_time_2steps.yaml
```

The launcher lists the available application names when a name is unknown.
Use `cosmos3-h-dreams-run --help` for launcher help, or
`cosmos3-h-dreams-run headset --help` for headset options. After updating
an existing checkout, run the installation command again to install the launcher
before using `uv run --no-sync`.

The server binds to `127.0.0.1:8443` by default, so it is only reachable from the
server itself. For direct LAN access from the headset, start it with
`--host 0.0.0.0`, then open `https://<server-LAN-IP>:8443/headset` in the headset
browser and select **Enter VR**. Remote access over an SSH tunnel is described
under [Video transport and remote access](#video-transport-and-remote-access).
The initial image is displayed during startup. Compiled configurations run
warmup and (under `headset-auto`) a brief steady-state frame-rate calibration
before accepting live input; the page reports loading, compilation, calibration,
and readiness. The first startup with a cold compiler cache can take time.

Track both controllers, release both triggers, and hold still for calibration.
A stable pose is captured after 0.3 seconds within the configured movement
thresholds. One headset controls a session. A disconnect clears calibration;
reconnecting requires calibration again.

Open `https://<server-LAN-IP>:8443/viewer` on a PC to watch without taking control.
One PC viewer is supported. Both pages provide a scene gallery when multiple
initial frames are configured. Switching scenes keeps weights loaded and resets
generation history and calibration.

### Session YAML

```yaml
runtime:
  preset: realtime-2step
  checkpoint: data_local/checkpoints/model.safetensors

headset:
  preset: headset-auto
  cert: cert.pem
  key: key.pem

scenes:
  - initial_frame: data_local/scenes/*.png
```

`runtime.preset` selects model settings and `headset.preset` selects transport/input
settings. Other options use Python field names with underscores. CLI options
override YAML; `--config` and `--headset-config` replace the corresponding preset
selection. Scene CLI overrides such as `--prompt` apply to every scene.

A single-image scene requires a unique `name` and `initial_frame`; its `label`
defaults to the name. Wildcards expand in sorted path order and use each filename
as its name and label. Empty matches and duplicate names fail validation.
Optional scene fields include `prompt`, `domain_id`, `normalizer`, and replay
`actions`; the headset server uses live controller input. Omitted scene options
inherit preset/default values. Checkpoint, timing, resolution, and cache settings
are shared across scenes. All relative paths, including certificate paths,
resolve from the launch directory.

### Controls

- Controller translation and rotation drive the corresponding instrument from
  the calibrated reference pose.
- Index triggers close the jaws when squeezed and reopen them when released.
  `jaw_open` and `jaw_closed` can be configured under `headset:` in session YAML
  (defaults `+1.0` and `-2.0`).
- Grip buttons drive the energy channel. Each controller’s primary button supplies the primary-button channel.
- Hold both controllers’ primary buttons for one second to restart and recalibrate. The page also provides
  **Reset simulation**.

Left-controller action channels are translation `0:3`, rotation `3:9`, trigger
`9`, grip `10`, primary button `11`, and stick `12:14`. Right-controller channels
are translation `14:17`, rotation `17:23`, trigger `23`, grip `24`, primary button
`25`, and stick `26:28`.

### Video transport and remote access

Video uses MJPEG over HTTPS. Controller poses arrive over a same-origin
WebSocket.

MJPEG can carry video and controls through a single TCP tunnel. From a PC that
can reach a remote server:

```bash
ssh -N -o ExitOnForwardFailure=yes \
  -L <PC-LAN-IP>:8443:127.0.0.1:8443 <user>@<server>
```

Allow inbound TCP 8443 on that PC, use a certificate covering `<PC-LAN-IP>`, and
open `https://<PC-LAN-IP>:8443/headset` on the headset. Slow viewers skip frames
rather than accumulating an unbounded queue.

## Performance and diagnostics

Append `--profile` to record model stages with CUDA events. The headset command
also adds a small JPEG frame marker and records XR draw submission. The measured
steady interval starts after compilation and cache fill. See the
[profiling baseline](../docs/realtime-profiling-plan.md) for the procedure and
profile-on versus profile-off measurements.

Append `--print-actions` to the headset command to log normalized action rows
and sampled controller poses in chunks.

On CUDA, `--profile` also reports peak and time-weighted average VRAM allocated
and reserved by PyTorch, including weights, KV cache, and decoder memory. Peaks
use allocator counters; averages sample every 10 ms and can miss shorter spikes.
The measurement runs from the first inference chunk through session close,
including time between chunks, and starts fresh after a reset or scene switch.
Loading and prewarm are excluded. CUDA context memory, allocations outside
PyTorch, and other processes are not included; reserved memory includes unused
space held by PyTorch's caching allocator.

Model time, acquisition time, and display time are separate. A chunk2 step uses
eight actions. Acquiring measured poses at 30 Hz retimes those actions into the
10 Hz model timeline; it does not establish physical motion parity. Increasing
display FPS does not increase generation throughput or interpolate frames.

The bundled browser pages request eager MJPEG headers so they can display the
current image while the next frame is being generated. When the
controller WebSocket has queued data, the browser skips that pose sample and
tries again with fresh input on its next XR frame.

Overlapping playback, CUDA RGB frame conversion, a dedicated inference worker
thread, and deadline-paced JPEG encoding are always enabled. By default
(`headset-auto`), startup runs a short steady-state benchmark right after model
warmup to calibrate `--display-fps` and `--generation-lead-ms` for the current
GPU and precision, sets `--headset-input-fps` to match `--display-fps`, and
tracks a rolling p90 of steady chunk times to keep `--generation-lead-ms` tuned
during the session. Override any of them with explicit values (`--display-fps`,
`--headset-input-fps`, `--generation-lead-ms N`, where `0` disables the lead
delay), or select a fixed preset (`headset-20fps`, `headset-30fps`). Check
cadence and action latency with `--profile`.

### Cache and attention settings

Cache and attention settings are configured through presets or under `runtime:`
in session YAML (`--window-frames` remains available on the CLI for `block` and
`cat` caches):

- `cache_mode`: `cat` (eager rolling cache; accepts partial final chunks),
  `block` (fixed ring buffer; requires full chunks), or `fademem` (bounded
  historical entries configured via `fademem_slots`, `fademem_beta`, and
  `fademem_merge_selection`).
- `attention_variant`: `default`, `cudnn`, `refresh-split`, or
  `refresh-split-gqa` (the default for `realtime-*` presets, automatically
  falling back to `refresh-split` or `default` when compiled refresh or native
  GQA is unavailable).

The FadeMem cache is an independent implementation of the method from
[FadeMem: Distance-Aware Memory Consolidation for Autoregressive Video Diffusion](https://arxiv.org/abs/2606.10671)
by Yu Lu et al. (2026) to Cosmos3-H-Dreams.

### Weight overlay requirements

Select precision with `--precision {bf16,fp8,nvfp4,hybrid}` (or a quantized
preset such as `realtime-4step-fp8`, `realtime-4step-hybrid`, or
`realtime-4step-nvfp4`). Download the original BF16 checkpoint together with the
quantized weight overlays for the same model and denoising step count.

| `--precision` | Required downloads & flags |
|---|---|
| `bf16` *(default)* | Original BF16 checkpoint (`--checkpoint`) |
| `fp8` | BF16 checkpoint + FP8 overlay (`--fp8-weights`) |
| `nvfp4` | BF16 checkpoint + NVFP4 overlay (`--nvfp4-weights`) |
| `hybrid` | BF16 checkpoint + both overlays (`--fp8-weights` and `--nvfp4-weights`) |

For quantized runs, the runtime first tries to load the BF16 checkpoint and
install the verified generator MLP overlays on CUDA. If CUDA runs out of
memory during loading, the runtime retries once in system RAM and transfers
the assembled model to the GPU. This fallback requires enough RAM for the
checkpoint and selected overlays. Attention query and output projections
are quantized to rowwise FP8 on the GPU in both cases.

In `hybrid` mode, `--fp8-mlp-layers N` defaults to `12` (FP8 for layers 0–11,
NVFP4 for layers 12–35; both `--fp8-weights` and `--nvfp4-weights` directories
are required whenever `--precision hybrid` is selected). You can pass the flags
directly or use the bundled
[real_time_4steps_first12fp8.yaml](configs/real_time_4steps_first12fp8.yaml)
session config:

```bash
--precision hybrid --fp8-weights data_local/checkpoints/fp8-v1 --nvfp4-weights data_local/checkpoints/nvfp4-v1
```

Startup asserts that the required overlay directories exist, preflights the
selected kernels (SM89+ for FP8, SM120 for NVFP4), and verifies shard checksums
before launching inference. Passing `--precision bf16` overrides any overlay
paths configured in session YAML.

## Tests

From an environment with the test dependencies installed and Node.js 14.18.0
or newer for the browser JavaScript checks (a currently supported LTS release
is recommended):

```bash
PYTHONPATH=cosmos3_h_dreams:flashdreams .venv/bin/python -m pytest \
  cosmos3_h_dreams/tests -m ci_cpu -q
node cosmos3_h_dreams/tests/test_headset_status.cjs
node cosmos3_h_dreams/tests/test_scene_selector.cjs
```

See [CONTRIBUTING.md](../CONTRIBUTING.md) for test dependency installation and
repository checks. CPU/browser checks use fake model sessions and do not run
GPU inference or validate live headset behavior.
