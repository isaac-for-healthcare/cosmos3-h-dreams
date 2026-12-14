# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Timing and run records for real-time inference."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import asdict
from statistics import median

import numpy as np
import torch


def emit(kind, **record):
    """Write one machine-readable profile record."""
    line = json.dumps(dict(kind=kind, **record), default=str)
    sys.stdout.write(f"[profile] {line}\n")
    sys.stdout.flush()


def _command(*args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def manifest(config, **launch):
    """Record the resolved workload and software before loading the model."""
    runtime = {
        **asdict(config),
        "overlap_cache_update": config.overlap_cache_update,
        "group_fademem_cache": config.group_fademem_cache,
        "reuse_cache_rope": config.reuse_cache_rope,
        "compile_cache_refresh": config.compile_cache_refresh,
        "attention_variant": config.effective_attention_variant,
        "compile_denoise_mode": config.compile_denoise_mode,
        "cuda_graph_denoise": config.cuda_graph_denoise,
        "cuda_graph_warmup_iters": config.cuda_graph_warmup_iters,
        "fp8_attention_qo": config.fp8_attention_qo,
        "fp8_weights": config.active_fp8_weights,
        "nvfp4_weights": config.active_nvfp4_weights,
        "fp8_mlp_layers": config.active_fp8_mlp_layers,
    }
    device = torch.device(config.device)
    emit(
        "manifest",
        argv=sys.orig_argv,
        cwd=os.getcwd(),
        commit=_command("git", "rev-parse", "HEAD"),
        dirty=bool(_command("git", "status", "--porcelain", "--untracked-files=no")),
        runtime=runtime,
        taehv2super_checkpoint=os.environ.get(
            "COSMOS3_H_DREAMS_TAEHV2SUPER_CHECKPOINT"
        ),
        environment={
            key: os.environ.get(key)
            for key in (
                "TORCHINDUCTOR_CACHE_DIR",
                "TORCHINDUCTOR_FX_GRAPH_CACHE",
                "TRITON_CACHE_DIR",
                "CUDA_VISIBLE_DEVICES",
                "HF_HUB_OFFLINE",
                "C_INCLUDE_PATH",
            )
        },
        python=platform.python_version(),
        platform=platform.platform(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        driver=_command(
            "nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"
        ) if device.type == "cuda" else None,
        **launch,
    )


def summary(values):
    """Summarize milliseconds with a nearest-rank p90."""
    values = sorted(values)
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "median_ms": median(values) * 1_000,
        "p90_ms": values[(9 * len(values) - 1) // 10] * 1_000,
    }


def warmup_chunks(config):
    """Exclude the first chunk and the cache fill for the resolved preset."""
    target = config.window_frames
    if config.cache_mode == "fademem":
        target = max(6 * config.chunk_size, config.fademem_slots)
    return max(1, -(-target // config.chunk_size))


class GpuClock:
    """CUDA event origin bracketed by the server monotonic clock."""

    def __init__(self, device):
        self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        self.before = time.perf_counter()
        self.origin = self.event()
        if self.origin is not None:
            self.origin.synchronize()
        self.after = time.perf_counter()

    def event(self):
        """Record on the device's active stream."""
        if self.device.type == "cuda":
            return torch.cuda.current_stream(self.device).record_event(
                torch.cuda.Event(enable_timing=True)
            )
        return None

    def bounds(self, event):
        """Translate a completed event to server monotonic seconds."""
        delta = self.origin.elapsed_time(event) / 1_000
        return self.before + delta, self.after + delta

    def check(self):
        """Compare the initial mapping against a second bracket after the run."""
        before = time.perf_counter()
        end = self.event()
        end.synchronize()
        after = time.perf_counter()
        lower, upper = self.bounds(end)
        return {
            "offset_change_lower_s": before - upper,
            "offset_change_upper_s": after - lower,
        }


class ChunkTiming:
    """CPU submissions and stream events for one chunk."""

    def __init__(self, clock, actions_ready):
        self.clock = clock
        self.actions_ready = actions_ready
        self.started = clock.event()
        self.spans = {}
        self.rgb = None
        self.submitted = None
        self.index = None
        self.frames = None
        self.transfer = None

    @contextmanager
    def stage(self, name):
        """Time the operations submitted to the active stream."""
        started = self.clock.event()
        before = time.perf_counter()
        yield
        cpu_s = time.perf_counter() - before
        self.spans[name] = (started, self.clock.event(), cpu_s)

    def finish(self, index, frames):
        """Record decoded RGB readiness before conversion or transfer."""
        self.submitted = time.perf_counter()
        self.rgb = self.clock.event()
        self.index = index
        self.frames = frames

    def complete(self):
        """Check completion across both inference and refresh streams."""
        return self.rgb is None or (
            self.rgb.query() and all(end.query() for _, end, _ in self.spans.values())
        )

    def rgb_bounds(self):
        """Return server monotonic bounds for RGB readiness."""
        if self.rgb is None:
            return self.submitted, self.submitted
        return self.clock.bounds(self.rgb)

    def record(self, *, block=False):
        """Resolve completed timings, optionally draining at rollout shutdown."""
        if block and self.rgb is not None:
            self.rgb.synchronize()
            for _, end, _ in self.spans.values():
                end.synchronize()
        if not self.complete():
            return None
        lower, upper = self.rgb_bounds()
        rgb_s = (lower + upper) / 2
        stages = {}
        for name, (start, end, cpu_s) in self.spans.items():
            stages[f"{name}_submit"] = cpu_s
            if end is not None:
                stages[f"{name}_gpu"] = start.elapsed_time(end) / 1_000
        stages["actions_to_rgb"] = rgb_s - self.actions_ready
        stages["chunk_submit"] = self.submitted - self.actions_ready
        if self.rgb is not None:
            stages["chunk_gpu"] = self.started.elapsed_time(self.rgb) / 1_000
        return {
            "step": self.index,
            "frames": self.frames,
            "actions_ready_s": self.actions_ready,
            "rgb_ready_s": rgb_s,
            "gpu_clock_uncertainty_s": (upper - lower) / 2,
            "timings_s": stages,
        }


def mark_frame(frame, frame_id):
    """Encode a 32-bit frame ID, magic byte and CRC-8 in 8x8 JPEG blocks."""
    if frame.shape[0] < 48 or frame.shape[1] < 64:
        return frame
    data = bytes([0xD3]) + frame_id.to_bytes(4, "big")
    crc = 0
    for value in data:
        crc ^= value
        for _ in range(8):
            crc = ((crc << 1) ^ (0x07 if crc & 0x80 else 0)) & 0xFF
    bits = np.unpackbits(np.frombuffer(data + bytes([crc]), dtype=np.uint8))
    image = frame.copy()
    image[:48, :64] = np.repeat(np.repeat(bits.reshape(6, 8), 8, 0), 8, 1)[
        :, :, None
    ] * 255
    return image


def clock_bounds(client_send, server_receive, server_send, client_receive):
    """Bound server-minus-browser offset using a four-timestamp exchange."""
    lower = server_send - client_receive
    upper = server_receive - client_send
    if client_receive < client_send or server_send < server_receive or lower > upper:
        raise ValueError("Invalid clock exchange")
    return lower, upper


class ServingProfile:
    """Correlate generated frames with native MJPEG texture draws in one epoch."""

    def __init__(self, epoch, first_id):
        self.epoch = epoch
        self.first_id = first_id
        # ponytail: keep a finite benchmark epoch in memory. For indefinite
        # profiling, stream completed records and bound the correlation window.
        self.frames = {}
        self.clock_samples = deque(maxlen=16)
        self.clock_requests = deque(maxlen=16)
        self.unreadable = 0
        self.unknown = 0
        self.stale = 0
        self.first_drawn_chunks = set()
        self.timings = {}
        self.last_published = None

    def measure(self, name, value):
        self.timings.setdefault(name, []).append(value)

    def observe(self, frame_id, client_s):
        """Record one draw submission and correlate the first draw of a frame."""
        if frame_id is None:
            self.unreadable += 1
            return
        if frame_id == 0:
            return
        if frame_id < self.first_id:
            self.stale += 1
            return
        frame = self.frames.get(frame_id)
        if frame is None or "published" not in frame:
            self.unknown += 1
            return
        frame["draws"] = frame.get("draws", 0) + 1
        if frame["draws"] > 1:
            return
        record = dict(frame_id=frame_id, step=frame["step"], browser_draw_s=client_s)
        steady = frame["steady"]
        samples = frame["samples"]
        if frame["step"] not in self.first_drawn_chunks:
            self.first_drawn_chunks.add(frame["step"])
            if samples:
                for name, capture in (
                    ("oldest_action_to_xr_draw_submission", min(stamp for _, stamp in samples)),
                    ("newest_action_to_xr_draw_submission", max(stamp for _, stamp in samples)),
                ):
                    value = client_s - capture / 1e9
                    if value >= 0:
                        record[name] = value
                        if steady:
                            self.measure(name, value)
        if self.clock_samples:
            # Prefer tight recent RTT bounds and keep the age visible for drift.
            lower, upper, sampled = min(
                self.clock_samples, key=lambda sample: sample[1] - sample[0]
            )
            draw_s = client_s + (lower + upper) / 2
            uncertainty = (upper - lower) / 2
            rgb_lower, rgb_upper = frame["rgb_bounds"]
            rgb_s = (rgb_lower + rgb_upper) / 2
            record.update(
                clock_sample_age_s=abs(client_s - sampled),
                clock_uncertainty_s=uncertainty,
                rgb_to_xr_draw_submission=draw_s - rgb_s,
                rgb_to_xr_draw_submission_uncertainty_s=uncertainty + (rgb_upper - rgb_lower) / 2,
                mjpeg_delivery_decode_to_xr_draw_submission=draw_s - frame["published"],
            )
            if steady:
                for name in record.keys() - {"frame_id", "step", "browser_draw_s"}:
                    if name not in {
                        "oldest_action_to_xr_draw_submission",
                        "newest_action_to_xr_draw_submission",
                    }:
                        self.measure(name, record[name])
        emit("XR draw submission", epoch=self.epoch, steady=steady, **record)

    def report(self):
        """Write steady-state frame coverage and latency for the current epoch."""
        frames = [frame for frame in self.frames.values() if frame["steady"]]
        observed = sum("draws" in frame for frame in frames)
        emit(
            "serving_summary", epoch=self.epoch, endpoint="XR draw submission",
            generated=len(frames), published=sum("published" in frame for frame in frames),
            observed=observed, never_observed=len(frames) - observed,
            repeated=sum(max(0, frame.get("draws", 0) - 1) for frame in frames),
            unreadable_all_draws=self.unreadable,
            unknown_all_draws=self.unknown, stale_all_draws=self.stale,
            timings={name: summary(values) for name, values in self.timings.items()},
        )

    def accept(self, payload):
        """Validate and ingest a browser draw batch and its clock reply."""
        if payload.get("epoch") != self.epoch:
            return
        clock = payload.get("clock")
        if clock is not None:
            client_send, client_receive = clock
            if not all(type(value) in (int, float) and 0 <= value < 1e9 for value in clock):
                raise ValueError("Invalid browser clock")
            for sample in self.clock_requests:
                sent, server_receive, server_send = sample
                if client_send == sent and client_receive - client_send <= 5:
                    lower, upper = clock_bounds(client_send, server_receive, server_send, client_receive)
                    self.clock_requests.remove(sample)
                    self.clock_samples.append((lower, upper, client_receive))
                    break
        draws = payload.get("draws", [])
        if not isinstance(draws, list) or len(draws) > 256:
            raise ValueError("Invalid draw batch")
        for frame_id, client_s in draws:
            if frame_id is not None and (type(frame_id) is not int or not 0 <= frame_id < 2**32):
                raise ValueError("Invalid drawn frame ID")
            if type(client_s) not in (int, float) or not 0 <= client_s < 1e9:
                raise ValueError("Invalid draw timestamp")
            self.observe(frame_id, client_s)
