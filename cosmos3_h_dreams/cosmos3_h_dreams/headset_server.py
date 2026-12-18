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

"""Headset WebXR input and HTTPS/MJPEG video for the Cosmos3-H-Dreams session."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import contextvars
import json
import logging
import math
import os
import ssl
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from aiohttp import WSMsgType, web
from flashdreams.demo import CanonicalInputWindow
from flashdreams.infra.time import TimeWindow
from flashdreams.runtime import StepResult
from flashdreams.serving.realtime.media import (
    encode_rgb_frame_to_jpeg,
    rgb_array_to_uint8_frames,
)

from cosmos3_h_dreams._runtime.hand_client.source import Observation
from cosmos3_h_dreams._runtime.headset_controller import PROFILE_SAMPLE_KEYS, parse_xr_frame

from .app import Cosmos3HDreamsApplication
from .config import (
    COSMOS3_H_DREAMS_PRESETS,
    Cosmos3HDreamsConfig,
    resolve_model_preset,
)
from .headset import HeadsetActionSource
from .profiling import ServingProfile, emit, mark_frame, warmup_chunks
from .session import Cosmos3HDreamsSession
from .session_config import load_session_config

_WEB_DIR = Path(__file__).resolve().parent / "web"

# Empirical left grip-to-pivot offset from a Meta Quest controller X-rotation trace, in metres.
_LEFT_GRIP_PIVOT_OFFSET_M = (0.0, -0.02415, -0.04658)

DEFAULT_HEADSET_PRESET = "headset-auto"

_AUTO_DISPLAY_FPS_HEADROOM = 1.12
_AUTO_DISPLAY_FPS_OVERHEAD_S = 0.010
_AUTO_DISPLAY_FPS_MIN = 1
_AUTO_DISPLAY_FPS_MAX = 120
_AUTO_LEAD_FACTOR = 1.08
_AUTO_LEAD_MARGIN_MS = 10.0
_AUTO_LEAD_WINDOW = 16

HEADSET_PRESETS: dict[str, dict[str, object]] = {
    "headset-auto": {
        "headset_input_fps": "auto",
        "display_fps": "auto",
        "generation_lead_ms": "auto",
        "jaw_open": 1.0,
        "jaw_closed": -2.0,
    },
    "headset-20fps": {
        "headset_input_fps": 30.0,
        "display_fps": 20,
        "generation_lead_ms": 0.0,
        "jaw_open": 1.0,
        "jaw_closed": -2.0,
    },
    "headset-30fps": {
        "headset_input_fps": 30.0,
        "display_fps": 30,
        "generation_lead_ms": 265.0,
        "jaw_open": 1.0,
        "jaw_closed": -2.0,
    },
}

HEADSET_PRESET_ALIASES: dict[str, str] = {
    "headset-base": "headset-20fps",
    "headset-30fps-lead265": "headset-30fps",
}


def calibrate_serving_timing(
    chunk_s: float,
    frames_per_chunk: int,
) -> tuple[int, float]:
    """Derive steady-state ``(display_fps, generation_lead_ms)`` from chunk compute time."""
    if not math.isfinite(chunk_s) or chunk_s <= 0:
        raise ValueError("chunk_s must be finite and positive")
    if frames_per_chunk <= 0:
        raise ValueError("frames_per_chunk must be positive")
    target_block_s = chunk_s * _AUTO_DISPLAY_FPS_HEADROOM + _AUTO_DISPLAY_FPS_OVERHEAD_S
    display_fps = max(
        _AUTO_DISPLAY_FPS_MIN,
        min(_AUTO_DISPLAY_FPS_MAX, int(frames_per_chunk / target_block_s)),
    )
    lead_ms = round(chunk_s * 1_000.0 * _AUTO_LEAD_FACTOR + _AUTO_LEAD_MARGIN_MS, 1)
    return display_fps, lead_ms


def _parse_auto_int(value: str) -> int | None:
    if value == "auto":
        return None
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a positive integer or 'auto'") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _parse_auto_float(value: str, *, allow_zero: bool = False) -> float | None:
    if value == "auto":
        return None
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a number or 'auto'") from exc
    if not math.isfinite(parsed) or (parsed < 0 if allow_zero else parsed <= 0):
        raise argparse.ArgumentTypeError(
            "must be finite and nonnegative" if allow_zero else "must be finite and positive"
        )
    return parsed


def resolve_headset_preset(name: str) -> dict[str, object]:
    """Return a headset preset dictionary by canonical name or legacy alias."""
    canonical = HEADSET_PRESET_ALIASES.get(name, name)
    if canonical in HEADSET_PRESETS:
        return HEADSET_PRESETS[canonical]
    raise KeyError(name)


class LatestHeadsetFrames:
    """Sample the newest validated pose, optionally limiting acquisition rate."""

    def __init__(self, *, fps: float | None) -> None:
        self._period_ns = 0 if fps is None else round(1e9 / fps)
        self._lock = threading.Lock()
        self._latest: dict[str, Any] | None = None
        self._version = 0
        self._sampled_version = 0
        self._next_sample_ns = 0
        self._closed = False

    def start(self) -> None:
        """Keep the sampler ready for controller frames from the HTTPS server."""

    def stop(self) -> None:
        """Stop accepting controller frames."""
        with self._lock:
            self._closed = True
            self._latest = None

    def clear(self) -> None:
        """Discard poses across browser disconnects and reconnects."""
        with self._lock:
            self._latest = None
            self._sampled_version = self._version
            self._next_sample_ns = 0

    def set_fps(self, fps: float | None) -> None:
        """Update the pose acquisition rate limit."""
        if fps is not None and (not math.isfinite(fps) or fps <= 0):
            raise ValueError("fps must be finite and positive")
        with self._lock:
            self._period_ns = 0 if fps is None else round(1e9 / fps)
            self._next_sample_ns = 0

    def push(self, payload: object) -> bool:
        """Validate an ``xr_frame`` and retain its absolute controller poses."""
        frame = parse_xr_frame(payload)
        if frame is None:
            return False
        if isinstance(payload, dict):
            for key in PROFILE_SAMPLE_KEYS:
                value = payload.get(key)
                if type(value) is int and 0 <= value < 2**53:
                    frame[key] = value
        for side in ("left", "right"):
            controller = frame.get(side)
            if controller is not None and any(
                not math.isfinite(float(controller[field]))
                for field in ("trigger", "grip")
            ):
                raise ValueError(f"{side} controller buttons must be finite")
        with self._lock:
            if self._closed:
                return False
            self._latest = frame
            self._version += 1
        return True

    def poll(self) -> Observation | None:
        now_ns = time.perf_counter_ns()
        with self._lock:
            if (
                self._closed
                or self._latest is None
                or self._version == self._sampled_version
                or now_ns < self._next_sample_ns
                or now_ns - int(self._latest["client_capture_ns"]) > 500_000_000
            ):
                return None
            frame = self._latest
            self._sampled_version = self._version
            self._next_sample_ns = now_ns + self._period_ns
        return Observation(frame=frame, capture_ns=now_ns, source="headset-mjpeg")


class MjpegFrames:
    """Convert model frames for Pillow JPEG encoding."""

    def __init__(self, *, gpu_frame_conversion: bool = True) -> None:
        self.gpu_frame_conversion = gpu_frame_conversion

    def prepare_result_frames(self, result: StepResult) -> tuple[Any, ...]:
        video = result.video_chunk
        timing = result.metadata.get("profile_timing")
        started = time.perf_counter() if timing else None
        if self.gpu_frame_conversion and video.is_cuda and video.is_floating_point():
            # Match the host float32 scaling and transfer one byte per channel.
            video = ((video.float() + 1.0) / 2.0 * 255.0).clamp(0, 255).byte()
        frames = tuple(
            rgb_array_to_uint8_frames(
                video,
                layout=result.layout,
                value_range="minus_one_one" if video.is_floating_point() else "uint8",
                sync_device=True,
            )
        )
        if timing:
            timing.transfer = (started, time.perf_counter())
        return frames


class HeadsetServer:
    """Bind one headset browser to the existing model session and video track."""

    def __init__(
        self,
        *,
        session: Cosmos3HDreamsSession,
        frames: LatestHeadsetFrames,
        display_fps: int | None = 20,
        overlap_playback: bool = True,
        deadline_pacing: bool = True,
        gpu_frame_conversion: bool = True,
        dedicated_inference_thread: bool = True,
        generation_lead_ms: float | None = 0.0,
        auto_input_fps: bool = False,
        scenes: dict[str, Cosmos3HDreamsConfig] | None = None,
        scene_labels: dict[str, str] | None = None,
    ) -> None:
        if display_fps is not None and display_fps <= 0:
            raise ValueError("display_fps must be positive")
        if generation_lead_ms is not None and (
            not math.isfinite(generation_lead_ms) or generation_lead_ms < 0
        ):
            raise ValueError("generation_lead_ms must be finite and nonnegative")
        if (generation_lead_ms is None or generation_lead_ms > 0) and not (
            overlap_playback and deadline_pacing
        ):
            raise ValueError("generation_lead_ms requires overlapping deadline pacing")
        self.deadline_pacing = deadline_pacing
        self._auto_display_fps = display_fps is None
        self._auto_generation_lead = generation_lead_ms is None
        self._auto_input_fps = auto_input_fps
        self.generation_lead_ms = 0.0 if generation_lead_ms is None else generation_lead_ms
        self._auto_lead_samples: deque[float] = deque(maxlen=_AUTO_LEAD_WINDOW)
        self._next_block_due_s: float | None = None
        self._generation_wakeup = asyncio.Event()
        self._inference_executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="dreams-inference")
            if dedicated_inference_thread else None
        )
        self.scenes = scenes or {}
        self.scene_labels = scene_labels or {}
        self.active_scene = next(iter(self.scenes), None)
        self._scene_request: tuple[str, asyncio.Future[None]] | None = None
        self._scene_changed = asyncio.Event()
        self.session = session
        self.frames = frames
        self.display_fps = 20 if display_fps is None else display_fps
        self.overlap_playback = overlap_playback
        self.gpu_frame_conversion = gpu_frame_conversion
        self._profile_control = getattr(session, "profile_control", False)
        self._last_publish_s: float | None = None
        self._jpeg: bytes | None = None
        self._jpeg_version = 0
        self._jpeg_changed = asyncio.Condition()
        self.source: HeadsetActionSource | None = None
        self.track: MjpegFrames | None = None
        self.socket: web.WebSocketResponse | None = None
        self._ready = asyncio.Event()
        self._producer: asyncio.Task[None] | None = None
        self._closed = False
        self.runtime_ready = False
        self._profile: ServingProfile | None = None
        self._profile_epoch = 0
        self._next_frame_id = 1

    async def start(self) -> None:
        """Load the model, calibrate auto timing if enabled, and start generation."""
        try:
            await self._run_inference(self.session.init)
            if self._auto_display_fps or self._auto_generation_lead:
                await self._calibrate_timing()
            elif self._auto_input_fps:
                self.frames.set_fps(float(self.display_fps))
        except Exception:
            self.session.model_status = "Model startup failed — check server logs"
            logging.getLogger(__name__).exception(
                "Cosmos3-H-Dreams model startup failed"
            )
            return
        self.frames.clear()
        if self._auto_input_fps and self.source is not None:
            self.source.reset_calibration()
        self.runtime_ready = True
        self._producer = asyncio.create_task(self._generate())

    async def _calibrate_timing(self) -> None:
        """Calibrate display_fps, generation_lead_ms, and auto input rate from GPU timing."""
        measure = getattr(self.session, "measure_steady_chunk_s", None)
        if measure is None:
            if self._auto_input_fps:
                self.frames.set_fps(float(self.display_fps))
            return
        chunk_s = await self._run_inference(
            measure, gpu_frame_conversion=self.gpu_frame_conversion
        )
        frames_per_chunk = getattr(self.session, "actions_per_step", None)
        if frames_per_chunk is None:
            frames_per_chunk = self.session.config.chunk_size * 4
        cal_fps, cal_lead_ms = calibrate_serving_timing(chunk_s, frames_per_chunk)
        if self._auto_display_fps:
            self.display_fps = cal_fps
        if self._auto_generation_lead:
            self.generation_lead_ms = cal_lead_ms
            self._auto_lead_samples.clear()
            self._auto_lead_samples.extend([chunk_s] * 4)
        if self._auto_input_fps:
            self.frames.set_fps(float(self.display_fps))
        profile_launch = getattr(self.session, "profile_launch", None)
        if isinstance(profile_launch, dict):
            profile_launch["publication_fps"] = self.display_fps
            profile_launch["generation_lead_ms"] = self.generation_lead_ms
            profile_launch["calibrated_chunk_ms"] = round(chunk_s * 1_000.0, 2)
            if self._auto_input_fps:
                profile_launch["input_fps"] = float(self.display_fps)
        input_hz = (
            float(self.display_fps)
            if self._auto_input_fps
            else (1e9 / self.frames._period_ns if self.frames._period_ns else 0.0)
        )
        if getattr(self.session.config, "profile", False) or self._profile_control:
            emit(
                "auto_calibration",
                calibrated_chunk_ms=round(chunk_s * 1_000.0, 2),
                publication_fps=self.display_fps,
                input_fps=input_hz,
                generation_lead_ms=self.generation_lead_ms,
            )
        print(
            f"[headset-mjpeg] auto-calibrated: "
            f"steady_chunk={chunk_s * 1_000:.1f}ms -> "
            f"display_fps={self.display_fps}, "
            f"headset_input_fps={input_hz:g}, "
            f"generation_lead_ms={self.generation_lead_ms:.1f}",
            flush=True,
        )

    def _update_auto_lead(
        self, result: StepResult, cycle_started: float, prepared: float
    ) -> None:
        """Adapt auto generation_lead_ms using a rolling p90 of steady chunk times."""
        if not self._auto_generation_lead:
            return
        action_rows = result.metadata.get("action_rows")
        if not action_rows:
            return
        metrics = getattr(result, "metrics", None)
        if not isinstance(metrics, dict) or "input_s" not in metrics:
            return
        action_start = result.metadata.get("action_start", 0)
        config = getattr(self.session, "config", None)
        if config is not None and hasattr(config, "window_frames"):
            if action_start // action_rows < warmup_chunks(config):
                return
        compute_s = prepared - cycle_started - float(metrics["input_s"])
        if not math.isfinite(compute_s) or compute_s <= 0:
            return
        self._auto_lead_samples.append(compute_s)
        ordered = sorted(self._auto_lead_samples)
        p90 = ordered[(9 * len(ordered) - 1) // 10]
        self.generation_lead_ms = round(
            p90 * 1_000.0 * _AUTO_LEAD_FACTOR + _AUTO_LEAD_MARGIN_MS, 1
        )

    async def _run_inference(self, function, *args, **kwargs):
        """Run GPU-related work on the selected worker with its caller's context."""
        if self._inference_executor is None:
            return await asyncio.to_thread(function, *args, **kwargs)
        call = (lambda: function(*args, **kwargs)) if kwargs else None
        if call is not None:
            return await asyncio.get_running_loop().run_in_executor(
                self._inference_executor, contextvars.copy_context().run, call
            )
        return await asyncio.get_running_loop().run_in_executor(
            self._inference_executor, contextvars.copy_context().run, function, *args
        )

    async def close(self) -> None:
        """Stop controller sampling, video delivery, and the model session."""
        if self._closed:
            return
        self._closed = True
        self._clear_generation_deadline()
        self.runtime_ready = False
        self._ready.set()
        async with self._jpeg_changed:
            self._jpeg_changed.notify_all()
        if self.source is not None:
            self.source.close()
        try:
            if self._producer is not None:
                await self._producer
            await self.reset_video()
            if self.socket is not None:
                await self.socket.close()
        finally:
            try:
                await self._run_inference(self.session.close)
            finally:
                if self._inference_executor is not None:
                    self._inference_executor.shutdown(wait=True)

    async def reset_video(self) -> None:
        """Clear the current MJPEG image and invalidate in-flight playback."""
        self._ready.clear()
        self._last_publish_s = None
        self._clear_generation_deadline()
        async with self._jpeg_changed:
            self._jpeg = None
            self._jpeg_version += 1
            self._jpeg_changed.notify_all()
        self.track = None
        await self._reset_profile()

    async def _reset_profile(self, *, connected=False) -> None:
        if self._profile:
            self._profile.report()
            self._profile = None
        if connected and self.socket is not None and self.session.config.profile:
            self._profile_epoch += 1
            self._profile = ServingProfile(self._profile_epoch, self._next_frame_id)
            await self.socket.send_json({"type": "profile_start", "epoch": self._profile_epoch})

    async def select_scene(self, name: str) -> None:
        """Request a scene change at the next generation boundary."""
        if not isinstance(name, str) or name not in self.scenes:
            raise web.HTTPBadRequest(reason="Unknown scene")
        if not self.runtime_ready or self._closed:
            raise web.HTTPConflict(reason="Model is not ready")
        if self._scene_request is not None:
            raise web.HTTPConflict(reason="A scene change is already pending")
        if self._producer is None or self._producer.done():
            raise web.HTTPConflict(reason="Generation is not running")
        if name == self.active_scene:
            return
        done = asyncio.get_running_loop().create_future()
        self._scene_request = (name, done)
        self._scene_changed.set()
        self._clear_generation_deadline()
        if self.source is not None:
            self.source.request_restart()
        await asyncio.shield(done)

    def _clear_generation_deadline(self) -> None:
        self._next_block_due_s = None
        self._generation_wakeup.set()

    async def _wait_for_generation_slot(self, track: MjpegFrames) -> None:
        """Acquire the next action window near the previous block's playback end."""
        # Let the overlapping publisher set its estimate before reading it.
        await asyncio.sleep(0)
        if (self._next_block_due_s is None or self._closed or self.track is not track
                or not self._ready.is_set() or self._scene_request is not None):
            return
        delay = self._next_block_due_s - self.generation_lead_ms / 1000 - time.perf_counter()
        if delay > 0:
            self._generation_wakeup.clear()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._generation_wakeup.wait(), timeout=delay)

    async def _generate(self) -> None:
        playback: asyncio.Task[None] | None = None
        try:
            while not self._closed:
                if self._scene_request is not None:
                    name, done = self._scene_request
                    if playback is not None:
                        playback.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await playback
                        playback = None
                    try:
                        await self._run_inference(
                            self.session.switch_scene, self.scenes[name]
                        )
                    except Exception:
                        logging.getLogger(__name__).exception("Scene switch failed")
                        done.set_exception(
                            web.HTTPInternalServerError(
                                reason="Scene switch failed; check server logs"
                            )
                        )
                    else:
                        self.frames.clear()
                        self.active_scene = name
                        await self._reset_profile(connected=True)
                        async with self._jpeg_changed:
                            self._jpeg = None
                            self._jpeg_version += 1
                            self._jpeg_changed.notify_all()
                        self._last_publish_s = None
                        done.set_result(None)
                    finally:
                        if not done.done():
                            done.set_exception(
                                web.HTTPServiceUnavailable(reason="Generation stopped")
                            )
                        self._scene_request = None
                        self._scene_changed.clear()
                if not self._ready.is_set():
                    waits = [
                        asyncio.create_task(self._ready.wait()),
                        asyncio.create_task(self._scene_changed.wait()),
                    ]
                    try:
                        await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
                    finally:
                        for waiter in waits:
                            waiter.cancel()
                        await asyncio.gather(*waits, return_exceptions=True)
                    if self._scene_request is not None:
                        continue
                if self._closed:
                    return
                track = self.track
                if self.socket is None or track is None:
                    self._ready.clear()
                    continue
                if self.generation_lead_ms and playback is not None:
                    await self._wait_for_generation_slot(track)
                    if (self._closed or self.track is not track or not self._ready.is_set()
                            or self._scene_request is not None):
                        continue
                requirements = self.session.next_step_requirements()
                if requirements is None:
                    if playback is not None:
                        await playback
                    return
                window = CanonicalInputWindow(
                    window=TimeWindow(
                        start_s=0.0,
                        end_s=requirements.input_frame_count / self.session.config.fps,
                    )
                )
                cycle_started = time.perf_counter()
                profile = self._profile
                try:
                    result = await self._run_inference(self.session.step, window)
                except RuntimeError:
                    if self._closed:
                        return
                    raise
                if self._scene_request is not None or self._closed:
                    continue
                if result.metadata.get("action_rows") == 0 and playback is not None:
                    playback.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await playback
                    playback = None
                    self._last_publish_s = None
                    self._clear_generation_deadline()
                if result.metadata.get("profile_reset"):
                    self.frames.clear()
                    await self._reset_profile(connected=True)
                    profile = self._profile
                if self.track is track and self._ready.is_set():
                    timing = result.metadata.get("profile_timing")
                    frame_ids = None
                    if timing and profile is not None and profile is self._profile:
                        frame_ids = range(self._next_frame_id, self._next_frame_id + result.frame_count)
                        self._next_frame_id = frame_ids.stop
                        for frame_id in frame_ids:
                            profile.frames[frame_id] = {
                                "step": result.step_index,
                                "samples": result.metadata["profile_actions"],
                                "steady": result.metadata["profile_steady"],
                            }
                        emit("frame_ids", epoch=profile.epoch, step=result.step_index,
                             first_frame_id=frame_ids.start, count=len(frame_ids),
                             action_samples=result.metadata["profile_actions"])
                    frames = await self._run_inference(
                        track.prepare_result_frames, result
                    )
                    if self._scene_request is not None:
                        continue
                    prepared = time.perf_counter()
                    self._update_auto_lead(result, cycle_started, prepared)
                    if frame_ids is not None:
                        rgb_bounds = timing.rgb_bounds()
                        transfer_started, transfer_finished = timing.transfer
                        if result.metadata["profile_steady"]:
                            profile.measure(
                                "conversion_and_host_transfer",
                                max(0, transfer_finished - max(transfer_started, sum(rgb_bounds) / 2)),
                            )
                        for frame_id in frame_ids:
                            profile.frames[frame_id]["rgb_bounds"] = rgb_bounds
                    if playback is not None:
                        await playback
                    if self.track is track and self._ready.is_set():
                        # Keep only the playing block and one prepared block.
                        publish = self._publish_mjpeg(
                            track, result, frames, cycle_started, prepared,
                            profile=profile, frame_ids=frame_ids,
                        )
                        if self.overlap_playback:
                            playback = asyncio.create_task(publish)
                        else:
                            await publish
                if result.metadata.get("action_rows") == 0:
                    await asyncio.sleep(0.25)
        except Exception:
            self.session.model_status = "Generation failed — check server logs"
            logging.getLogger(__name__).exception("Cosmos3-H-Dreams generation failed")
        finally:
            self.runtime_ready = False
            if self._scene_request is not None:
                _, done = self._scene_request
                done.set_exception(
                    web.HTTPServiceUnavailable(reason="Generation stopped")
                )
                self._scene_request = None
            if playback is not None:
                playback.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await playback

    async def _publish_mjpeg(
        self,
        track: MjpegFrames,
        result: StepResult,
        frames: tuple[Any, ...],
        cycle_started: float,
        prepared: float,
        *,
        profile: ServingProfile | None = None,
        frame_ids: range | None = None,
    ) -> None:
        """Publish one block in order, pacing frames at the display rate."""
        playback_started = time.perf_counter()
        period = 1 / self.display_fps
        if self.generation_lead_ms > 0 and result.metadata.get("action_rows"):
            first_due = playback_started
            if self._last_publish_s is not None:
                first_due = max(first_due, self._last_publish_s + period)
            self._next_block_due_s = first_due + len(frames) * period
        publication_intervals = []
        jpeg_s = 0.0
        boundary_s = None
        pose_age = "n/a"
        capture_span = "n/a"
        if result.metadata.get("action_first_capture_ns") is not None:
            capture_span = f"{(result.metadata['action_capture_ns'] - result.metadata['action_first_capture_ns']) / 1e6:.1f}ms"
        for index, frame in enumerate(frames):
            if (
                self._closed or self.track is not track
                or not self._ready.is_set()
                or self._scene_request is not None
            ):
                return
            started = asyncio.get_running_loop().time()
            frame_id = frame_ids[index] if frame_ids is not None else 0
            if profile is not None:
                def encode():
                    marked = mark_frame(frame, frame_id)
                    before = time.perf_counter()
                    jpeg = encode_rgb_frame_to_jpeg(marked)
                    return jpeg, time.perf_counter() - before

                jpeg, encode_s = await asyncio.to_thread(encode)
            else:
                jpeg = await asyncio.to_thread(encode_rgb_frame_to_jpeg, frame)
            jpeg_s += asyncio.get_running_loop().time() - started
            if self.deadline_pacing:
                pacing_started = time.perf_counter()
                if self._last_publish_s is not None:
                    # Anchor across blocks to the last actual publish so a late
                    # encode cannot cause a burst of catch-up frames.
                    await asyncio.sleep(max(0, self._last_publish_s + period - pacing_started))
                pacing_elapsed = time.perf_counter() - pacing_started
            if (
                self._closed or self.track is not track
                or not self._ready.is_set()
                or self._scene_request is not None
            ):
                return
            # ponytail: retain one JPEG; slow viewers drop frames. Use
            # per-viewer bounded queues if complete playback is needed.
            async with self._jpeg_changed:
                self._jpeg = jpeg
                self._jpeg_version += 1
                self._jpeg_changed.notify_all()
            published = time.perf_counter()
            if frame_id:
                frame_profile = profile.frames[frame_id]
                frame_profile["published"] = published
                if frame_profile["steady"]:
                    profile.measure("jpeg_encode", encode_s)
                    if profile.last_published is not None:
                        profile.measure("publication_interval", published - profile.last_published)
                profile.last_published = published
            if index == 0 and result.metadata.get("action_capture_ns") is not None:
                pose_age = f"{(published - result.metadata['action_capture_ns'] / 1e9) * 1e3:.1f}ms"
            if index == 0 and self._last_publish_s is not None:
                boundary_s = published - self._last_publish_s
            if self._profile_control and self._last_publish_s is not None:
                publication_intervals.append(published - self._last_publish_s)
            self._last_publish_s = published
            if not self.deadline_pacing:
                await asyncio.sleep(max(0, period - (asyncio.get_running_loop().time() - started)))
                pacing_elapsed = time.perf_counter() - published
            if frame_id and frame_profile["steady"]:
                profile.measure("publication_pacing", pacing_elapsed)
        if self._profile_control and result.metadata.get("profile_steady"):
            emit("publication_control", step=result.step_index, frames=len(frames),
                 intervals_s=publication_intervals)
        if self.session.config.profile and result.metadata.get("action_rows") and profile is None:
            finished = time.perf_counter()
            metrics = result.metrics
            print(
                f"[headset-mjpeg] step={result.step_index} frames={len(frames)} "
                f"input={metrics['input_s'] * 1e3:.1f}ms "
                f"model={metrics['model_wall_s'] * 1e3:.1f}ms "
                f"decode={metrics['decode_s'] * 1e3:.1f}ms "
                f"prepare/dispatch={(prepared - cycle_started - metrics['input_s'] - metrics['total_s']) * 1e3:.1f}ms "
                f"generation={(prepared - cycle_started) * 1e3:.1f}ms "
                f"queue_wait={(playback_started - prepared) * 1e3:.1f}ms "
                f"jpeg={jpeg_s * 1e3:.1f}ms "
                f"publish/pacing={(finished - playback_started - jpeg_s) * 1e3:.1f}ms "
                f"cycle={(finished - cycle_started) * 1e3:.1f}ms "
                f"boundary_interval={boundary_s * 1e3 if boundary_s is not None else 0:.1f}ms "
                f"overlap={self.overlap_playback} pose_age_first_frame={pose_age} "
                f"input_span={capture_span}",
                flush=True,
            )


def create_app(manager: HeadsetServer) -> web.Application:
    """Serve the headset page, controller socket, and MJPEG video."""
    app = web.Application(client_max_size=64 * 1024)

    async def page(_: web.Request) -> web.Response:
        body = (_WEB_DIR / "headset.html").read_text()
        return web.Response(
            text=body,
            content_type="text/html",
            headers={"Cache-Control": "no-store"},
        )

    async def script(_: web.Request) -> web.Response:
        body = (_WEB_DIR / "headset.js").read_text()
        return web.Response(
            text=body,
            content_type="text/javascript",
            headers={"Cache-Control": "no-store"},
        )

    async def scene_script(_: web.Request) -> web.Response:
        body = (_WEB_DIR / "scenes.js").read_text()
        return web.Response(
            text=body,
            content_type="text/javascript",
            headers={"Cache-Control": "no-store"},
        )

    async def viewer_page(_: web.Request) -> web.Response:
        body = (_WEB_DIR / "viewer.html").read_text()
        return web.Response(
            text=body,
            content_type="text/html",
            headers={"Cache-Control": "no-store"},
        )

    async def viewer_script(_: web.Request) -> web.Response:
        body = (_WEB_DIR / "viewer.js").read_text()
        return web.Response(
            text=body,
            content_type="text/javascript",
            headers={"Cache-Control": "no-store"},
        )

    async def socket(request: web.Request) -> web.WebSocketResponse:
        if manager.socket is not None:
            raise web.HTTPConflict(reason="A Headset browser is already connected")
        ws = web.WebSocketResponse(max_msg_size=64 * 1024, heartbeat=5.0)
        manager.socket = ws
        try:
            await ws.prepare(request)
            manager.frames.clear()
            if manager.source is not None:
                manager.source.reset_calibration()
            manager.track = MjpegFrames(gpu_frame_conversion=manager.gpu_frame_conversion)
            await manager._reset_profile(connected=True)
            manager._ready.set()
            async for message in ws:
                received_s = time.perf_counter()
                if message.type != WSMsgType.TEXT:
                    continue
                try:
                    payload = json.loads(message.data)
                    if not isinstance(payload, dict):
                        raise TypeError("message must be an object")
                    if payload.get("type") == "reset":
                        if manager.source is not None:
                            manager.source.request_restart()
                        manager._clear_generation_deadline()
                    elif payload.get("type") == "profile_clock" and manager._profile:
                        profile = manager._profile
                        sent = payload.get("sent")
                        if (payload.get("epoch") == profile.epoch and
                            type(sent) in (float, int) and 0 <= sent < 1e9):
                            server_send = time.perf_counter()
                            profile.clock_requests.append((sent, received_s, server_send))
                            await ws.send_json({"type": "profile_clock", "epoch": profile.epoch,
                                                "sent": sent})
                    elif payload.get("type") == "profile_draws" and manager._profile:
                        manager._profile.accept(payload)
                    elif payload.get("type") == "profile_browser" and manager._profile:
                        hz = payload.get("xr_display_hz")
                        if payload.get("epoch") == manager._profile.epoch:
                            emit("browser", epoch=manager._profile.epoch,
                                 user_agent=request.headers.get("User-Agent"),
                                 xr_display_hz=hz if type(hz) in (int, float) and 0 < hz <= 1000 else None)
                    else:
                        if manager._profile is None or payload.get("epoch") != manager._profile.epoch:
                            for key in PROFILE_SAMPLE_KEYS:
                                payload.pop(key, None)
                        manager.frames.push(payload)
                except (ValueError, TypeError, KeyError):
                    await ws.send_json(
                        {"type": "error", "message": "Invalid controller frame"}
                    )
        finally:
            manager.frames.clear()
            if manager.source is not None:
                manager.source.reset_calibration()
            try:
                await manager.reset_video()
            finally:
                manager.socket = None
        return ws

    async def video(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(
            headers={
                "Content-Type": "multipart/x-mixed-replace; boundary=frame",
                "Cache-Control": "no-store",
                "X-Accel-Buffering": "no",
            }
        )
        await response.prepare(request)
        version = -1
        # Bundle the next part's headers for native browser image decoding.
        # Generic multipart readers use Content-Length to avoid read-ahead.
        eager = request.query.get("eager") == "1"
        part_header = b"--frame\r\nContent-Type: image/jpeg\r\n"
        eager_header = part_header + b"\r\n"
        prefix = eager_header
        try:
            while not manager._closed:
                async with manager._jpeg_changed:
                    # Periodically check for disconnected idle subscribers.
                    try:
                        await asyncio.wait_for(
                            manager._jpeg_changed.wait_for(
                                lambda version=version: (
                                    manager._closed or manager._jpeg_version != version
                                )
                            ),
                            timeout=1,
                        )
                    except TimeoutError:
                        if request.transport is None or request.transport.is_closing():
                            break
                        continue
                    version, jpeg = manager._jpeg_version, manager._jpeg
                if manager._closed:
                    break
                if jpeg is not None:
                    if eager:
                        part = prefix + jpeg + b"\r\n" + eager_header
                        prefix = b""
                    else:
                        length = f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                        part = part_header + length + jpeg + b"\r\n"
                    await asyncio.wait_for(response.write(part), timeout=5)
        except (ConnectionError, TimeoutError):
            pass
        return response

    async def select_scene(request: web.Request) -> web.Response:
        try:
            payload = await request.json()
            if not isinstance(payload, dict):
                raise TypeError
            name = payload["name"]
        except (ValueError, KeyError, TypeError) as error:
            raise web.HTTPBadRequest(reason="Expected a scene name") from error
        await manager.select_scene(name)
        return web.json_response({"active_scene": manager.active_scene})

    async def scene_frame(request: web.Request) -> web.FileResponse:
        scene = manager.scenes.get(request.query.get("name", ""))
        if scene is None:
            raise web.HTTPNotFound(reason="Unknown scene")
        return web.FileResponse(scene.initial_frame)

    async def health(_: web.Request) -> web.Response:
        return web.json_response(
            {
                "ready": manager.runtime_ready,
                "headset_connected": manager.socket is not None,
                "model_status": manager.session.model_status,
                "scenes": [
                    {"name": name, "label": manager.scene_labels.get(name, name)}
                    for name in manager.scenes
                ],
                "active_scene": manager.active_scene,
                "scene_switching": manager._scene_request is not None,
            },
            headers={"Cache-Control": "no-store"},
        )

    app.router.add_get("/headset", page)
    app.router.add_get("/headset.js", script)
    app.router.add_get("/scenes.js", scene_script)
    app.router.add_get("/viewer", viewer_page)
    app.router.add_get("/viewer.js", viewer_script)
    app.router.add_get("/ws", socket)
    app.router.add_get("/video", video)
    app.router.add_get("/healthz", health)
    app.router.add_post("/scene", select_scene)
    app.router.add_get("/scene/frame", scene_frame)

    async def lifecycle(_app: web.Application):
        startup = asyncio.create_task(manager.start())
        try:
            yield
        finally:
            await startup
            await manager.close()

    app.cleanup_ctx.append(lifecycle)
    return app


def main(argv: list[str] | None = None) -> None:
    """Start the independent HTTPS headset flow with the shared model options.

    Args:
        argv: Command-line arguments, defaulting to the process arguments.
    """
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--headset-config")
    selector.add_argument("--session-config", type=Path)
    selected, _ = selector.parse_known_args(argv)
    session_data = (
        load_session_config(selected.session_config)
        if selected.session_config
        else None
    )
    headset_defaults = dict((session_data or {}).get("headset", {}))
    headset_preset = (
        selected.headset_config
        or headset_defaults.pop("preset", None)
        or DEFAULT_HEADSET_PRESET
    )
    try:
        preset_values = resolve_headset_preset(headset_preset)
    except KeyError:
        selector.error(f"unknown headset preset: {headset_preset}")
    parser = argparse.ArgumentParser(
        description="Serve Cosmos3-H-Dreams to a headset browser over HTTPS/MJPEG.",
        epilog=(
            "Model options such as --checkpoint, --initial-frame, --domain-id, "
            "--precision, and --fps match flashdreams-run cosmos3-h-dreams."
        ),
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Interface to bind (use 0.0.0.0 to accept LAN connections)",
    )
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--cert", required="cert" not in headset_defaults)
    parser.add_argument("--key", required="key" not in headset_defaults)
    parser.add_argument(
        "--config",
        metavar="{" + ",".join(COSMOS3_H_DREAMS_PRESETS) + "}",
        help="Model preset forwarded to Cosmos3-H-Dreams.",
    )
    parser.add_argument(
        "--headset-config",
        metavar="{" + ",".join(HEADSET_PRESETS) + "}",
        help=f"Headset serving preset (default: {DEFAULT_HEADSET_PRESET}).",
    )
    parser.add_argument(
        "--display-fps",
        type=_parse_auto_int,
        default="auto",
        help="Target MJPEG playback rate in fps, or 'auto' to calibrate from GPU speed.",
    )
    parser.add_argument("--print-actions", action="store_true")
    parser.add_argument(
        "--generation-lead-ms",
        type=lambda value: _parse_auto_float(value, allow_zero=True),
        default="auto",
        help=(
            "Start generation this many milliseconds before the next MJPEG block is due "
            "(0 disables, 'auto' calibrates from GPU speed)."
        ),
    )
    parser.add_argument(
        "--headset-input-fps",
        type=_parse_auto_float,
        default="auto",
        help=(
            "Acquire measured action windows at this rate in Hz, or 'auto' to match "
            "--display-fps (independently of model --fps)."
        ),
    )
    headset_defaults.pop("preset", None)
    parser.set_defaults(jaw_open=1.0, jaw_closed=-2.0)
    parser.set_defaults(**preset_values)
    parser.set_defaults(**headset_defaults)
    network, model_args = parser.parse_known_args(argv)
    if network.config is not None:
        try:
            resolve_model_preset(network.config)
        except KeyError:
            parser.error(f"unknown model preset: {network.config}")
    if not 1 <= network.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if network.display_fps is not None and network.display_fps <= 0:
        parser.error("--display-fps must be positive")
    if network.headset_input_fps is not None and (
        not math.isfinite(network.headset_input_fps) or network.headset_input_fps <= 0
    ):
        parser.error("--headset-input-fps must be finite and positive")
    if network.generation_lead_ms is not None and (
        not math.isfinite(network.generation_lead_ms) or network.generation_lead_ms < 0
    ):
        parser.error("--generation-lead-ms must be finite and nonnegative")
    if not (
        math.isfinite(network.jaw_closed)
        and math.isfinite(network.jaw_open)
        and network.jaw_closed < network.jaw_open
    ):
        parser.error("headset jaw values must be finite with jaw_closed < jaw_open")
    application = Cosmos3HDreamsApplication()
    model_defaults = ["--config", network.config] if network.config is not None else []
    application.init(["--headset", *model_defaults, *model_args])
    session = application.create_session()
    config = session.config
    profile_launch = session.profile_launch
    auto_input_fps = network.headset_input_fps is None
    initial_input_fps: float | None = (
        float(network.display_fps)
        if auto_input_fps and network.display_fps is not None
        else (None if auto_input_fps else float(network.headset_input_fps))
    )
    frames = LatestHeadsetFrames(fps=initial_input_fps)
    manager: HeadsetServer

    def source_factory(**kwargs: Any) -> HeadsetActionSource:
        source = HeadsetActionSource(
            **kwargs,
            jaw_open=float(network.jaw_open),
            jaw_closed=float(network.jaw_closed),
            max_buffered_frames=config.chunk_size * 4 + 1,
            pivot_offsets={"left": _LEFT_GRIP_PIVOT_OFFSET_M},
            print_actions=network.print_actions,
            source_factory=lambda **_source_kwargs: frames,
        )
        manager.source = source
        return source

    if any(scene.actions is not None for scene in application.scenes.values()):
        parser.error("Headset server scenes must use live controller input, not actions")
    session = Cosmos3HDreamsSession(config=config, headset_source_factory=source_factory)
    session.profile_launch.update(profile_launch)
    session.profile_launch.update(
        headset=os.environ.get("COSMOS3_H_DREAMS_PROFILE_HEADSET"),
        headset_preset=headset_preset,
        input_fps="auto" if initial_input_fps is None else initial_input_fps,
        publication_fps="auto" if network.display_fps is None else network.display_fps,
        overlap_playback=True,
        gpu_frame_conversion=True,
        deadline_pacing=True,
        dedicated_inference_thread=True,
        generation_lead_ms=(
            "auto" if network.generation_lead_ms is None else network.generation_lead_ms
        ),
        jaw_open=float(network.jaw_open),
        jaw_closed=float(network.jaw_closed),
    )
    try:
        manager = HeadsetServer(
            session=session,
            frames=frames,
            display_fps=network.display_fps,
            overlap_playback=True,
            gpu_frame_conversion=True,
            deadline_pacing=True,
            dedicated_inference_thread=True,
            generation_lead_ms=network.generation_lead_ms,
            auto_input_fps=auto_input_fps,
            scenes=application.scenes,
            scene_labels=application.scene_labels,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if config.normalizer is None:
        print(
            "[headset-mjpeg] no checkpoint normalizer supplied; "
            "live action magnitudes are unverified"
        )
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(network.cert, network.key)
    input_desc = (
        f"{initial_input_fps:g} Hz"
        if initial_input_fps is not None
        else "auto (= display_fps)"
    )
    display_desc = (
        f"{network.display_fps} fps" if network.display_fps is not None else "auto"
    )
    lead_desc = (
        f"{network.generation_lead_ms:g} ms"
        if network.generation_lead_ms is not None
        else "auto"
    )
    print(
        f"[headset-mjpeg] action/model rate: {config.fps:g} Hz; "
        f"acquisition: {input_desc}; "
        f"actions: recorded window; "
        f"video presentation: {display_desc}; "
        f"generation lead: {lead_desc}; "
        f"overlap playback: True"
    )
    if network.host in {"127.0.0.1", "localhost", "::1"}:
        print(
            f"[headset-mjpeg] bound to {network.host} (local only); "
            "pass --host 0.0.0.0 to accept LAN connections"
        )
    print(f"Open https://<workstation-LAN-IP>:{network.port}/headset in the headset browser")
    print(f"Open https://<workstation-LAN-IP>:{network.port}/viewer on a PC")
    web.run_app(
        create_app(manager), host=network.host, port=network.port, ssl_context=tls
    )


if __name__ == "__main__":
    main()
