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

Select a model preset with `--config`. Presets supply inference settings; asset
paths and output destinations are configured separately. Explicit CLI options
override preset values. Definitions live in
[config.py](cosmos3_h_dreams/config.py).

| Preset | Decoder | Latent frames/chunk | Denoising steps | Cache |
| --- | --- | --- | --- | --- |
| `base` | Wan | 4 | 4 | Eager `cat` |
| `wan-wan-chunk4-block-compile` | Wan | 4 | 4 | Compiled block |
| `wan-taehv-chunk4-block-compile` | TAEHV | 4 | 4 | Compiled block |
| `wan-wan-chunk3-block-compile` | Wan | 3 | 4 | Compiled block |
| `wan-taehv-chunk3-block-compile` | TAEHV | 3 | 4 | Compiled block |
| `wan-wan-chunk2-block-compile` | Wan | 2 | 4 | Compiled block |
| `wan-taehv-chunk2-block-compile` | TAEHV | 2 | 4 | Compiled block |
| `wan-taehv-chunk2-fademem-compile` | TAEHV | 2 | 4 | Compiled FadeMem |
| `wan-taehv-chunk2-2steps-fademem-compile` | TAEHV | 2 | 2 | Compiled FadeMem |

All named presets use the Wan image encoder, a 480 × 832 canvas, domain 25,
and 10 Hz model timing. Compiled presets enable CUDA graphs and overlapping
cache updates. FadeMem presets select cosine merge ranking. Choose settings
that match the checkpoint's training conditions; other resolutions and domain
IDs require separate validation. Height and width must be divisible by 16.

The bundled [real_time_2steps.yaml](configs/real_time_2steps.yaml) selects the
last model preset and the independent `headset-base` transport preset. `headset-base`
uses controller acquisition at up to 30 Hz and MJPEG playback at 20 fps. Without
that headset preset, the server defaults to MJPEG at 30 display fps and acquisition
at the model rate. Changing display FPS only changes playback pacing; changing
model FPS changes temporal conditioning.

Use `--headset-config headset-30fps-lead265` for 30 Hz controller acquisition,
30 FPS MJPEG playback, and a 265 ms generation lead. This preset enables GPU
frame conversion, a dedicated inference thread, and overlapping deadline-paced playback.

We recommend using the 4-step checkpoint (`c3-h-d_4-step_model_bf16.safetensors`) with the `wan-taehv-chunk2-fademem-compile` preset, and the 2-step checkpoint (`c3-h-d_2-step_model_bf16.safetensors`) with the `wan-taehv-chunk2-2steps-fademem-compile` preset. Mixing them may result in suboptimal visual quality.

## Offline replay

```bash
uv run --no-sync --package flashdreams-cosmos3-h-dreams \
  flashdreams-run cosmos3-h-dreams \
  --output mp4 --output-path replay.mp4 \
  --config wan-taehv-chunk2-block-compile \
  --checkpoint checkpoints/model.safetensors \
  --initial-frame assets/example_data/scenes/example_frame.png \
  --actions assets/example_data/scenes/trajectory.npy
```

Block cache and FadeMem require full chunks, including the final chunk: the action row
count must be divisible by `4 × chunk_size` (8 for chunk2, 12 for chunk3,
16 for chunk4). Use eager `cat` for a partial final chunk, for example with
`--config base`.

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
warmup before accepting live input; the page reports loading, compilation, and
readiness. The first startup with a cold compiler cache can take time.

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
  preset: wan-taehv-chunk2-2steps-fademem-compile
  checkpoint: data_local/checkpoints/model.safetensors

headset:
  preset: headset-base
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
  `--headset-jaw-open` and `--headset-jaw-closed` set model-space targets (defaults
  `+1` and `-2`).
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

Playback overlap is enabled by default. `--no-overlap-playback` selects sequential
generation and playback. Four options tune the headset server.

- `--gpu-frame-conversion` converts floating-point CUDA output to 8-bit RGB before host transfer.
- `--dedicated-inference-thread` keeps model work and frame conversion on one worker.
- `--deadline-pacing` starts JPEG encoding ahead of publication and spaces frames from the last actual publication.
- `--generation-lead-ms N` delays the next inference step until `N` milliseconds before the next block is due. Controller sampling continues during the delay. This option requires deadline pacing and playback overlap. Zero disables the delay. Choose a lead that covers any wait for controller input, generation and conversion with a margin for timing variation.

For the 20 FPS, eight-frame RTX PRO 6000D setup, try `--generation-lead-ms 300`
as a first trial. Each block has a 400 ms playback budget, and the measured
median for actions ready through decoded RGB was about 240 ms. Check cadence
and action latency to calibrate the remaining allowance on your system.

To compare settings, enable one option at a time and run `--profile` on the
same browser and network path. Compare publication-to-XR-draw latency, frame
coverage and clock uncertainty alongside the newest-action-to-XR-draw latency.

### Cache options

- `cat`: eager rolling cache; accepts partial final chunks.
- `block`: fixed-buffer cache; requires full chunks. `--window-frames` controls
  the rolling attention history.
- `fademem`: bounded historical entries, configured with `--fademem-slots` and
  `--fademem-beta`. `--window-frames` does not control this mode.

The FadeMem cache is an independent implementation of the method from
[FadeMem: Distance-Aware Memory Consolidation for Autoregressive Video Diffusion](https://arxiv.org/abs/2606.10671)
by Yu Lu et al. (2026) to Cosmos3-H-Dreams.

FadeMem merges adjacent historical entries when its budget is exceeded and
protects the newest entry. Choose `--fademem-merge-selection age` or `cosine`;
cosine ranks clean latent frames and can miss small tool motion against a large
stationary background. Cache consolidation can lose scene detail. Validate long
rollouts and reversals on your checkpoint before choosing it for a workload.

Compiled presets already enable `--compile-denoise`, `--cuda-graph-denoise`, and
`--overlap-cache-update`. For comparisons, hold the checkpoint, initial frame,
actions, seed, decoder, and attention budget fixed. CPU checks cover cache logic;
they do not establish GPU speedups or visual quality.

Four-step model experiments can enable these options independently on the replay
and headset commands. The runtime also accepts their underscore names in session
YAML under `runtime`.

| Option | Effect |
|---|---|
| `--reuse-cache-rope` | Compute the temporal positional factors once per FadeMem prepare or commit and share them across layers. |
| `--fp8-weights data_local/checkpoints/fp8-v1` | Use rowwise E4M3 FP8 weights and activations in the generator MLPs. Requires CUDA with working rowwise FP8 GEMM. |
| `--nvfp4-weights data_local/checkpoints/nvfp4-v1` | Use block-scaled E2M1 weights and activations in the generator MLPs. Requires SM120 and a PyTorch build with NVFP4 GEMM. |

The `--attention-variant` setting applies independently to BF16, FP8 and NVFP4
generator MLPs. It uses the existing query, key and value tensors for attention.
The default is `default` (PyTorch SDPA dispatch).

| Value | Where it applies |
|---|---|
| `cudnn` | Select cuDNN SDPA for denoising and FadeMem clean-cache refresh on CUDA. Requires cuDNN support for the selected workload. |
| `refresh-split` | In saturated compiled FadeMem refresh, run one mask-free attention call per latent frame. Each frame sees all history and the current chunk through that frame. |
| `refresh-split-gqa` | Use the same split with native grouped-query attention and grouped K/V heads during saturated refresh. |

Pass `--compile-cache-refresh` for either split variant. Fill, seed and denoise
keep their original attention path. To measure the split, also enable compiled
refresh in the control and keep the checkpoint, overlay and denoising steps
identical. The four-step `cache_refresh_probe` accepts the same option with
`--mode compiled`.

### Weight overlay requirements

Download the original BF16 checkpoint together with the quantized weight
overlays for the same model and denoising step count.

| Inference configuration | Required downloads |
|---|---|
| BF16 | Original BF16 checkpoint |
| FP8 | Original BF16 checkpoint and matching FP8 overlay |
| NVFP4 | Original BF16 checkpoint and matching NVFP4 overlay |
| Mixed FP8/NVFP4 | Original BF16 checkpoint and both matching overlays |

Pass the BF16 checkpoint through `--checkpoint`. At startup, the runtime loads
the complete model from this file, verifies the selected overlays against its
checksum, and replaces the selected generator MLPs with quantized implementations.
The other parameters retain their original precision. With `--fp8-attention-qo`,
the runtime also quantizes generator attention query and output projections.
This preparation happens before the measured inference interval.

Use a single overlay for uniform precision, or pass both directories with
`--fp8-mlp-layers N` to use FP8 for the first N generator MLPs and NVFP4 for
the remaining layers. For example, append the following to the four-step replay
or headset command for FP8 layers 0–11 and NVFP4 layers 12–35.

```bash
--fp8-mlp-layers 12 --fp8-weights data_local/checkpoints/fp8-v1 --nvfp4-weights data_local/checkpoints/nvfp4-v1
```

The session YAML key is `runtime.fp8_mlp_layers`. Counts 1–35 require both
overlays. At 0 only the NVFP4 directory is used, and at 36 only the FP8
directory is used. Pass the original BF16 file as `--checkpoint`. Startup
preflights the selected kernels, verifies the source and each active overlay's
shard checksums, and loads the other parameters from BF16. Omitting the layer
count and both overlay paths selects BF16.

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
