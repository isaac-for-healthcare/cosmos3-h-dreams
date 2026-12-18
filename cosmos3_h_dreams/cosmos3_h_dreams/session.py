# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Action-replay and headset sessions for Cosmos3-H-Dreams generation."""

from __future__ import annotations

import math
import os
import threading
import time
from collections import deque
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
from flashdreams.demo import (
    CanonicalInputWindow,
    IFlashDreamsApplicationSession,
    SessionInfo,
)
from flashdreams.infra.results import StepResult
from flashdreams.runtime import StepRequirements
from PIL import Image, ImageDraw, ImageFont

from ._runtime._weight_overlay import mlp_precision
from .config import Cosmos3HDreamsConfig
from .inputs import MODEL_ACTION_DIM, prepare_scene
from .model import Cosmos3HDreamsModel
from .headset import GenerationRestartRequested, HeadsetActionSource
from .profiling import ChunkTiming, GpuClock, emit, manifest, summary, warmup_chunks
from .session_config import SCENE_FIELDS

ModelFactory = Callable[..., Any]
HeadsetSourceFactory = Callable[..., Any]


class Cosmos3HDreamsSession(IFlashDreamsApplicationSession):
    """Generate video from one initial frame and selected action source."""

    def __init__(
        self,
        *,
        config: Cosmos3HDreamsConfig,
        model_factory: ModelFactory = Cosmos3HDreamsModel,
        headset_source_factory: HeadsetSourceFactory = HeadsetActionSource,
    ) -> None:
        self.config = config
        self._model_factory = model_factory
        self._headset_source_factory = headset_source_factory
        self._model: Any | None = None
        self._scene: Any | None = None
        self._rollout: Any | None = None
        self._headset_source: Any | None = None
        self._rows_consumed = 0
        self._step_index = 0
        self._profile_steps: list[dict[str, float]] = []
        self._profile_pending = deque()
        self._profile_records = []
        self._profile_clock = None
        self.profile_control = os.environ.get("COSMOS3_H_DREAMS_PROFILE_CONTROL") == "1"
        self.profile_launch: dict[str, Any] = {}
        self._vram_stop = threading.Event()
        self._vram_thread: threading.Thread | None = None
        self._vram_profile: dict[str, float] = {}
        self._closed = False
        self.model_status = "Loading model…"

    @property
    def actions_per_step(self) -> int:
        """Return action rows consumed by one full model step."""
        return self.config.chunk_size * 4

    def init(self) -> None:
        """Load the checkpoint and prepare the selected rollout."""
        if self._closed:
            raise RuntimeError("Cannot initialize a closed Cosmos3-H-Dreams session.")
        if self._model is not None:
            return
        print(f"[cosmos3-h-dreams] {self.model_status}", flush=True)
        if self.config.compile_denoise:
            os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
            os.environ.setdefault(
                "TORCHINDUCTOR_CACHE_DIR",
                str(Path.home() / ".cache" / "flashdreams" / "torchinductor"),
            )
        if self.config.profile or self.profile_control:
            manifest(self.config, control=self.profile_control, **self.profile_launch)
        startup_started = time.perf_counter()
        model = self._model_factory(
            checkpoint=self.config.checkpoint,
            action_domain_id=self.config.domain_id,
            device=self.config.device,
            height=self.config.height,
            width=self.config.width,
            seed=self.config.seed,
            chunk_size=self.config.chunk_size,
            denoise_steps=self.config.denoise_steps,
            decoder=self.config.decoder,
            window_frames=self.config.window_frames,
            cache_mode=self.config.cache_mode,
            fademem_slots=self.config.fademem_slots,
            fademem_beta=self.config.fademem_beta,
            fademem_merge_selection=self.config.fademem_merge_selection,
            overlap_cache_update=self.config.overlap_cache_update,
            group_fademem_cache=self.config.group_fademem_cache,
            reuse_cache_rope=self.config.reuse_cache_rope,
            compile_cache_refresh=self.config.compile_cache_refresh,
            attention_variant=self.config.effective_attention_variant,
            fp8_attention_qo=self.config.fp8_attention_qo,
            fp8_mlp_layers=self.config.active_fp8_mlp_layers,
            fp8_weights=self.config.active_fp8_weights,
            nvfp4_weights=self.config.active_nvfp4_weights,
            compile_denoise=self.config.compile_denoise,
            compile_denoise_mode=self.config.compile_denoise_mode,
            cuda_graph_denoise=self.config.cuda_graph_denoise,
            cuda_graph_warmup_iters=self.config.cuda_graph_warmup_iters,
            profile=self.config.profile,
        )
        scene = prepare_scene(self.config, model)
        rollout = model.new_session(scene)
        if (
            self.config.actions is not None
            and scene.replay_actions.shape[0] % self.actions_per_step
            and not rollout.accepts_partial_chunks
        ):
            raise ValueError(
                "block cache requires the action trajectory to contain only full chunks"
            )
        self._model = model
        self._scene = scene
        self._rollout = rollout
        self._warmup_rollout(rollout)
        if self.config.profile or self.profile_control:
            self._profile_clock = GpuClock(self.config.device)
            emit("startup", elapsed_s=time.perf_counter() - startup_started)
        if self.config.actions is None:
            headset_source = self._headset_source_factory(
                fps=self.config.fps,
                normalizer=self.config.normalizer,
            )
            headset_source.start()
            self._headset_source = headset_source

    def _warmup_rollout(self, rollout: Any) -> None:
        """Prepare compiled graphs before exposing a new rollout to live input."""
        if self.config.compile_denoise:
            self.model_status = "Compiling model…"
            print(f"[cosmos3-h-dreams] {self.model_status}", flush=True)
            capture_steps = math.ceil(
                (self.config.cuda_graph_warmup_iters + 1) / self.config.denoise_steps
            )
            warmup_started = time.perf_counter()
            for _ in range(capture_steps):
                timings = rollout.prewarm_rollout(
                    rollout._compile_start_step + capture_steps, profile=True
                )
                if not self.config.cuda_graph_denoise:
                    break
                if timings[-1]["cuda_graph_captured"] and (
                    self.config.cache_mode != "fademem"
                    or rollout._compile_start_step == 0
                    or timings[-1]["cuda_graph_fill_captured"]
                ):
                    break
            else:
                raise RuntimeError("Model warmup did not capture the denoising graphs")
            if torch.device(self.config.device).type == "cuda":
                torch.cuda.synchronize(self.config.device)
            print(
                f"[cosmos3-h-dreams] warmup completed in "
                f"{time.perf_counter() - warmup_started:.1f}s",
                flush=True,
            )
            self.model_status = "Model compiled"
        else:
            self.model_status = "Model ready"
        print(f"[cosmos3-h-dreams] {self.model_status}", flush=True)

    def measure_steady_chunk_s(
        self,
        *,
        sample_chunks: int = 3,
        gpu_frame_conversion: bool = True,
    ) -> float:
        """Measure median steady-state chunk compute, decode, and host-transfer time."""
        model, rollout = self._require_runtime()
        scene = self._require_scene()
        previous_status = self.model_status
        self.model_status = "Calibrating frame rate…"
        print(f"[cosmos3-h-dreams] {self.model_status}", flush=True)
        device = torch.device(self.config.device)
        is_cuda = device.type == "cuda"
        if self.config.cache_mode == "fademem":
            fill_steps = max(
                1, -(-(self.config.fademem_slots - 1) // self.config.chunk_size)
            )
        else:
            fill_steps = max(1, self.config.window_frames // self.config.chunk_size)
        action_dim = int(getattr(rollout, "action_dim", MODEL_ACTION_DIM))
        zero_action = torch.zeros(
            self.actions_per_step,
            action_dim,
            device=device,
            dtype=torch.float32,
        )
        samples: list[float] = []
        try:
            for index in range(fill_steps + max(1, sample_chunks)):
                if index == fill_steps and is_cuda:
                    torch.cuda.synchronize(device)
                started = time.perf_counter()
                latents = rollout.step(zero_action)
                video = model.decode_tensor(torch.cat(latents, dim=1))
                if gpu_frame_conversion and video.is_cuda and video.is_floating_point():
                    video = ((video.float() + 1.0) / 2.0 * 255.0).clamp(0, 255).byte()
                _ = video.detach().to("cpu", non_blocking=False)
                elapsed = time.perf_counter() - started
                if index >= fill_steps:
                    samples.append(elapsed)
        finally:
            rollout.wait_for_pending_cache_update(block=True)
            model.release_session(scene, rollout)
            self._rollout = model.new_session(scene)
            self.model_status = previous_status
        samples.sort()
        return samples[len(samples) // 2]

    def session_info(self) -> SessionInfo:
        """Return the output contract for the selected action source."""
        scene = self._require_scene()
        return SessionInfo(
            output_layout="tchw",
            steady_output_frame_count=self.actions_per_step,
            frames_per_second=scene.fps,
            video_width=scene.content_width,
            video_height=scene.content_height,
            metadata={
                "model_id": "cosmos3-h-dreams",
                "action_rows": int(scene.replay_actions.shape[0]),
                "action_source": (
                    "replay" if self.config.actions is not None else "headset"
                ),
            },
        )

    def next_step_requirements(self) -> StepRequirements | None:
        """Return the next action window."""
        if self._closed:
            return None
        if self.config.actions is None:
            calibrated, _status, _fraction = self._calibration_state()
            if not calibrated:
                return StepRequirements(
                    step_index=self._step_index,
                    input_frame_count=1,
                    steady_output_frame_count=1,
                    metadata={"calibration": True},
                )
            return StepRequirements(
                step_index=self._step_index,
                input_frame_count=self.actions_per_step,
                steady_output_frame_count=self.actions_per_step,
            )
        scene = self._require_scene()
        remaining = int(scene.replay_actions.shape[0]) - self._rows_consumed
        rows = min(self.actions_per_step, remaining)
        rows -= rows % 4
        if rows <= 0:
            return None
        return StepRequirements(
            step_index=self._step_index,
            input_frame_count=rows,
            steady_output_frame_count=rows,
        )

    def step(self, inputs: CanonicalInputWindow) -> StepResult:
        """Generate the next chunk from the selected action source."""
        if inputs.values:
            raise ValueError("Cosmos3-H-Dreams consumes no host-provided inputs.")
        if self._headset_source is not None and self._headset_source.take_restart_request():
            self._restart_from_initial_frame(reset_step_index=False)
            _ready, status, fraction = self._calibration_state()
            return self._calibration_result(status, fraction, reset=True)
        requirements = self.next_step_requirements()
        if requirements is None:
            raise RuntimeError("Cosmos3-H-Dreams has no action rows remaining.")
        scene = self._require_scene()
        _calibrated, status, fraction = self._calibration_state()
        if self._headset_source is not None and bool(
            requirements.metadata.get("calibration")
        ):
            return self._calibration_result(status, fraction)
        model, rollout = self._require_runtime()
        rows = requirements.input_frame_count
        self._start_vram_profile()
        input_started = time.perf_counter()
        captured = [] if self.config.profile else None
        if self._headset_source is None:
            actions = scene.replay_actions[
                self._rows_consumed : self._rows_consumed + rows
            ]
        else:
            try:
                actions = self._headset_source.next_actions(
                    rows, **({"captured": captured} if captured is not None else {})
                )
            except GenerationRestartRequested:
                self._restart_from_initial_frame(reset_step_index=False)
                _ready, status, fraction = self._calibration_state()
                return self._calibration_result(status, fraction, reset=True)

        started = time.perf_counter()
        timing = ChunkTiming(self._profile_clock, started) if self._profile_clock else None
        detailed = timing if self.config.profile else None
        latents = rollout.step(
            actions, **({"profile": True, "timing": detailed} if detailed else {})
        )
        model_finished = time.perf_counter()
        latent_chunk = torch.cat(latents, dim=1)
        with detailed.stage("vae_decode") if detailed else nullcontext():
            video = model.decode_tensor(latent_chunk)
        if timing:
            timing.finish(self._step_index, int(video.shape[0]))
        finished = time.perf_counter()
        metrics = {
            **rollout.last_timing,
            "input_s": started - input_started,
            "model_wall_s": model_finished - started,
            "decode_s": finished - model_finished,
            "total_s": finished - started,
        }
        profile_metadata = {}
        if timing:
            steady = self._rows_consumed // self.actions_per_step >= warmup_chunks(self.config)
            self._profile_pending.append((timing, steady))
            self._collect_profile()
            self._profile_steps.append(
                {name: float(value) for name, value in metrics.items()}
            )
            profile_metadata = {
                "profile_timing": detailed,
                "profile_steady": steady,
                "profile_actions": captured,
            }
        result = StepResult.from_video_chunk(
            step_index=self._step_index,
            video_chunk=video,
            layout="tchw",
            metadata={
                **profile_metadata,
                "action_start": self._rows_consumed,
                "action_rows": rows,
                "action_capture_ns": getattr(
                    self._headset_source, "last_action_capture_ns", None
                ),
                "action_first_capture_ns": getattr(
                    self._headset_source, "last_action_first_capture_ns", None
                ),
            },
            metrics=metrics,
        )
        self._rows_consumed += rows
        self._step_index += 1
        return result

    def _calibration_state(self) -> tuple[bool, str, float]:
        source = self._headset_source
        if source is None:
            return True, "", 1.0
        return source.calibration_state()

    def _calibration_result(
        self, status: str, fraction: float, *, reset: bool = False
    ) -> StepResult:
        scene = self._require_scene()
        result = StepResult.from_video_chunk(
            step_index=self._step_index,
            video_chunk=_calibration_screen(scene.init_rgb, status, fraction),
            layout="tchw",
            metadata={
                "action_rows": 0,
                "calibration": status,
                "calibration_fraction": fraction,
                "profile_reset": reset and self.config.profile,
            },
        )
        self._step_index += 1
        return result

    def switch_scene(self, config: Cosmos3HDreamsConfig) -> None:
        """Replace conditioning and restart the rollout with the loaded model."""
        model, rollout = self._require_runtime()
        if self._closed:
            raise RuntimeError("Cannot switch a closed Cosmos3-H-Dreams session.")
        if any(
            getattr(config, field.name) != getattr(self.config, field.name)
            for field in fields(Cosmos3HDreamsConfig)
            if field.name not in SCENE_FIELDS
        ):
            raise ValueError("Scene switches require shared runtime settings")
        domains = int(model.net.config.num_embodiment_domains)
        if not 0 <= config.domain_id < domains:
            raise ValueError(f"domain_id must be in [0, {domains})")
        scene = prepare_scene(config, model)
        if (
            config.actions is not None
            and scene.replay_actions.shape[0] % self.actions_per_step
            and not rollout.accepts_partial_chunks
        ):
            raise ValueError("block cache requires only full action chunks")
        self._stop_vram_profile()
        rollout.wait_for_pending_cache_update(block=True)
        self._finish_profile_rollout()
        previous_domain = model.action_domain_id
        previous_status = self.model_status
        self.model_status = "Preparing scene…"
        model.action_domain_id = config.domain_id
        try:
            new_rollout = model.new_session(scene)
            self._warmup_rollout(new_rollout)
        except Exception:
            model.action_domain_id = previous_domain
            self._restart_from_initial_frame(reset_step_index=False)
            self.model_status = previous_status
            raise
        self.config = config
        self._scene = scene
        self._rollout = new_rollout
        self._rows_consumed = 0
        if self.config.profile:
            emit("scene", initial_frame=config.initial_frame, actions=config.actions,
                 domain_id=config.domain_id, normalizer=config.normalizer, prompt=config.prompt)
        if self._headset_source is not None:
            self._headset_source.set_normalizer(config.normalizer)

    def reset(self) -> None:
        """Restart generation from the original image without reloading weights."""
        self._restart_from_initial_frame(reset_step_index=True)

    def _restart_from_initial_frame(self, *, reset_step_index: bool) -> None:
        if self._closed:
            raise RuntimeError("Cannot reset a closed Cosmos3-H-Dreams session.")
        model, rollout = self._require_runtime()
        scene = self._require_scene()
        self._stop_vram_profile()
        rollout.wait_for_pending_cache_update(block=True)
        self._finish_profile_rollout()
        if self.config.compile_denoise:
            model.release_session(scene, rollout)
        self._rollout = model.new_session(scene)
        self._rows_consumed = 0
        if reset_step_index:
            self._step_index = 0
        if self._headset_source is not None:
            self._headset_source.reset_calibration()

    def close(self) -> None:
        """Finish pending cache work and release the loaded runtime."""
        if self._closed:
            return
        self._closed = True
        if self._rollout is not None:
            self._rollout.wait_for_pending_cache_update(block=True)
        self._stop_vram_profile()
        if self._headset_source is not None:
            self._headset_source.close()
        self._finish_profile_rollout()
        self._rollout = None
        self._headset_source = None
        self._scene = None
        self._model = None

    def _require_scene(self) -> Any:
        if self._scene is None:
            raise RuntimeError("Cosmos3-H-Dreams session must be initialized first.")
        return self._scene

    def _require_runtime(self) -> tuple[Any, Any]:
        if self._model is None or self._rollout is None:
            raise RuntimeError("Cosmos3-H-Dreams session must be initialized first.")
        return self._model, self._rollout

    def _start_vram_profile(self) -> None:
        """Sample allocator memory from the first inference chunk until close/reset."""
        device = torch.device(self.config.device)
        if not self.config.profile or device.type != "cuda" or self._vram_thread:
            return
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        self._vram_profile.clear()
        self._vram_stop.clear()
        started = time.perf_counter()
        allocated = torch.cuda.memory_allocated(device)
        reserved = torch.cuda.memory_reserved(device)

        def sample() -> None:
            previous = started
            last_allocated, last_reserved = allocated, reserved
            allocated_integral = reserved_integral = 0.0
            while True:
                stopped = self._vram_stop.wait(0.01)
                now = time.perf_counter()
                elapsed = now - previous
                allocated_integral += last_allocated * elapsed
                reserved_integral += last_reserved * elapsed
                previous = now
                last_allocated = torch.cuda.memory_allocated(device)
                last_reserved = torch.cuda.memory_reserved(device)
                if stopped:
                    duration = now - started
                    self._vram_profile.update(
                        allocated_average=allocated_integral / duration
                        if duration
                        else allocated,
                        reserved_average=reserved_integral / duration
                        if duration
                        else reserved,
                        allocated_peak=torch.cuda.max_memory_allocated(device),
                        reserved_peak=torch.cuda.max_memory_reserved(device),
                    )
                    return

        # ponytail: 10 ms polling can miss short allocations in the average;
        # use allocator history for finer attribution. Peaks use allocator counters.
        self._vram_thread = threading.Thread(target=sample, daemon=True)
        self._vram_thread.start()

    def _stop_vram_profile(self) -> None:
        """Finish sampling before releasing or replacing the rollout."""
        if self._vram_thread is not None:
            self._vram_stop.set()
            self._vram_thread.join()
            self._vram_thread = None

    def _collect_profile(self, *, block: bool = False) -> None:
        while self._profile_pending:
            timing, steady = self._profile_pending[0]
            record = timing.record(block=block)
            if record is None:
                return
            self._profile_pending.popleft()
            self._profile_records.append(record | {"steady": steady})
            emit("chunk", **record, steady=steady)

    def _finish_profile_rollout(self) -> None:
        self._collect_profile(block=True)
        self._print_profile_summary()
        self._profile_records.clear()
        self._profile_steps.clear()
        self._vram_profile.clear()

    def _print_profile_summary(self) -> None:
        """Print first-chunk and steady-state timings collected for this rollout."""
        if not self._profile_steps:
            return
        first = self._profile_steps[0]
        skip = warmup_chunks(self.config)
        steady = [record for record in self._profile_records if record["steady"]]
        precision = mlp_precision(
            self.config.active_fp8_weights,
            self.config.active_nvfp4_weights,
            self.config.active_fp8_mlp_layers,
        )
        print("\n=== Cosmos3-H-Dreams profile (model-side; excludes MP4 encoding) ===")
        print(
            f"steps: {len(self._profile_steps)} | actions: {self._rows_consumed} | "
            f"chunk size: {self.config.chunk_size} latent frames"
        )
        print(
            f"cache: {self.config.cache_mode} | "
            f"overlap: {self.config.overlap_cache_update} | "
            f"cache positional reuse: {self.config.reuse_cache_rope} | "
            f"attention: {self.config.effective_attention_variant} | "
            f"cache compile: {self.config.compile_cache_refresh} | "
            f"generator MLP precision: {precision} | "
            f"compile: {self.config.compile_denoise} "
            f"({self.config.compile_denoise_mode}) | "
            f"CUDA graph: {self.config.cuda_graph_denoise}"
        )
        print(f"first total: {_seconds(self._profile_records[0]['timings_s']['actions_to_rgb'])}")
        if self._vram_profile:
            print(
                "VRAM (PyTorch allocator; first chunk through run end; average sampled every 10 ms):"
            )
            for kind in ("allocated", "reserved"):
                print(
                    f"VRAM {kind}: peak {self._vram_profile[f'{kind}_peak'] / 2**20:.1f} MiB | "
                    f"average {self._vram_profile[f'{kind}_average'] / 2**20:.1f} MiB"
                )
        if "kv_cache_bytes" in first:
            print(
                f"KV cache: first {first['kv_cache_bytes'] / 2**20:.1f} MiB | "
                f"last {self._profile_steps[-1]['kv_cache_bytes'] / 2**20:.1f} MiB | "
                f"peak {max(step['kv_cache_bytes'] for step in self._profile_steps) / 2**20:.1f} MiB"
            )
        if self.config.cache_mode == "fademem":
            print(
                f"FadeMem: slots={self.config.fademem_slots} beta={self.config.fademem_beta} "
                f"selection={self.config.fademem_merge_selection}; "
                f"excluded {skip} fill/remapping chunks"
            )
        stages = {}
        for record in steady:
            for name, value in record["timings_s"].items():
                stages.setdefault(name, []).append(value)
        decoded = sum(record["frames"] for record in steady)
        interval = steady[-1]["rgb_ready_s"] - steady[0]["actions_ready_s"] if steady else 0
        cadence = [
            right["rgb_ready_s"] - left["rgb_ready_s"]
            for left, right in zip(steady, steady[1:])
        ]
        emit(
            "model_summary", warmup_chunks=skip, chunks=len(steady),
            decoded_frames=decoded, interval_s=interval,
            decoded_fps=decoded / interval if interval > 0 else None,
            decoded_chunk_cadence=summary(cadence),
            timings={name: summary(values) for name, values in stages.items()},
        )
        if self._profile_clock.origin is not None:
            emit("gpu_clock_check", **self._profile_clock.check())


def _seconds(value: float | None) -> str:
    """Format an optional duration for the compact terminal summary."""
    return "n/a" if value is None else f"{value * 1_000:.0f} ms"


def _calibration_screen(
    initial_rgb: np.ndarray,
    status: str,
    fraction: float,
) -> torch.Tensor:
    """Render the initial scene with concise headset calibration guidance."""
    image = Image.fromarray(np.asarray(initial_rgb, dtype=np.uint8), mode="RGB")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    width, height = image.size
    margin = max(2, min(20, min(width, height) // 16))
    panel_height = min(max(104, height // 3), height - 2 * margin)
    panel = (margin, height - panel_height - margin, width - margin, height - margin)
    draw.rounded_rectangle(panel, radius=12, fill=(8, 12, 20, 220))
    font = ImageFont.load_default()
    padding = max(2, min(18, width // 32))
    draw.text(
        (panel[0] + padding, panel[1] + padding),
        "CONTROLLER CALIBRATION",
        fill=(255, 255, 255, 255),
        font=font,
    )
    draw.text(
        (panel[0] + padding, panel[1] + padding + 24),
        status,
        fill=(220, 226, 235, 255),
        font=font,
    )
    bar_height = max(2, min(14, height // 24))
    bar = (
        panel[0] + padding,
        panel[3] - padding - bar_height,
        panel[2] - padding,
        panel[3] - padding,
    )
    draw.rounded_rectangle(bar, radius=7, fill=(50, 58, 72, 255))
    filled = bar[0] + round((bar[2] - bar[0]) * float(np.clip(fraction, 0.0, 1.0)))
    if filled > bar[0]:
        draw.rounded_rectangle(
            (bar[0], bar[1], filled, bar[3]),
            radius=7,
            fill=(74, 144, 245, 255),
        )
    composed = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    array = np.asarray(composed, dtype=np.uint8).copy()
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
