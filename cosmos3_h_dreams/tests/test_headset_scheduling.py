# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worker affinity and deadline scheduling on the native MJPEG path."""

import asyncio
import contextvars
import threading
import time
from types import SimpleNamespace

import pytest

from cosmos3_h_dreams.headset_server import (
    HeadsetServer,
    LatestHeadsetFrames,
    calibrate_serving_timing,
)

pytestmark = pytest.mark.ci_cpu


@pytest.mark.parametrize("options", [
    {"generation_lead_ms": -1},
    {"generation_lead_ms": float("nan")},
    {"generation_lead_ms": float("inf")},
    {"generation_lead_ms": 180, "deadline_pacing": False},
    {"generation_lead_ms": 180, "deadline_pacing": True, "overlap_playback": False},
    {"generation_lead_ms": None, "deadline_pacing": False},
    {"generation_lead_ms": None, "overlap_playback": False},
])
def test_invalid_generation_lead(options):
    with pytest.raises(ValueError, match="generation_lead_ms"):
        HeadsetServer(session=object(), frames=LatestHeadsetFrames(fps=30), **options)


def test_generation_slot_waits_until_lead_and_wakes_on_disconnect():
    async def check():
        manager = HeadsetServer(
            session=object(), frames=LatestHeadsetFrames(fps=30),
            deadline_pacing=True, generation_lead_ms=30,
        )
        track = manager.track = object()
        manager._ready.set()
        manager._next_block_due_s = time.perf_counter() + 0.06
        await manager._wait_for_generation_slot(track)
        assert time.perf_counter() >= manager._next_block_due_s - 0.03
        manager._next_block_due_s = time.perf_counter() + 60
        waiting = asyncio.create_task(manager._wait_for_generation_slot(track))
        await asyncio.sleep(0.01)
        assert not waiting.done()
        await manager.reset_video()
        await asyncio.wait_for(waiting, 1)
        assert manager._next_block_due_s is None

    asyncio.run(check())


def test_model_lifecycle_and_conversion_share_one_worker():
    context = contextvars.ContextVar("test_context")
    seen = []

    def record(name):
        seen.append((name, threading.get_ident(), context.get()))

    def step(window):
        record("step")
        return SimpleNamespace(metadata={"action_rows": 1})

    def convert(result):
        record("convert")
        return ()

    async def check():
        context.set("gpu")
        requirements = iter([SimpleNamespace(input_frame_count=1), None])
        manager = HeadsetServer(
            session=SimpleNamespace(
                config=SimpleNamespace(fps=10, profile=False), init=lambda: record("init"),
                switch_scene=lambda scene: record("switch"), step=step,
                next_step_requirements=lambda: next(requirements), close=lambda: record("close"),
            ),
            frames=LatestHeadsetFrames(fps=30), dedicated_inference_thread=True,
            scenes={"a": object(), "b": object()},
        )
        try:
            await manager.start()
            await asyncio.wait_for(manager.select_scene("b"), 2)
            manager.socket = SimpleNamespace(close=lambda: asyncio.sleep(0))
            manager.track = SimpleNamespace(prepare_result_frames=convert)
            manager._ready.set()
            await asyncio.wait_for(manager._producer, 2)
        finally:
            await manager.close()
        await manager.close()
        assert [name for name, _, _ in seen] == ["init", "switch", "step", "convert", "close"]
        assert len({worker for _, worker, _ in seen}) == 1
        assert seen[0][1] != threading.get_ident()
        assert all(value == "gpu" for _, _, value in seen)

    asyncio.run(check())


@pytest.mark.parametrize(
    "chunk_s, frames_per_chunk, expected_fps, expected_lead_ms",
    [
        (0.130, 8, 51, 150.4),
        (0.135, 8, 49, 155.8),
        (0.230, 8, 29, 258.4),
        (0.340, 8, 20, 377.2),
        (0.001, 8, 120, 11.1),
        (20.0, 8, 1, 21610.0),
    ],
)
def test_calibrate_serving_timing(
    chunk_s, frames_per_chunk, expected_fps, expected_lead_ms
):
    display_fps, lead_ms = calibrate_serving_timing(chunk_s, frames_per_chunk)
    assert display_fps == expected_fps
    assert lead_ms == pytest.approx(expected_lead_ms)
    # Calibrated lead always stays below the calibrated block duration (when unclamped).
    if 1 < display_fps < 120:
        assert lead_ms < (frames_per_chunk / display_fps) * 1_000.0


def test_auto_calibration_sets_display_lead_and_matching_input_fps(monkeypatch):
    from cosmos3_h_dreams import headset_server as server_module

    emitted = []
    monkeypatch.setattr(
        server_module, "emit", lambda kind, **fields: emitted.append((kind, fields))
    )

    async def check():
        profile_launch = {
            "publication_fps": "auto",
            "input_fps": "auto",
            "generation_lead_ms": "auto",
        }
        resets = []
        session = SimpleNamespace(
            config=SimpleNamespace(fps=10, chunk_size=2, profile=True),
            actions_per_step=8,
            profile_launch=profile_launch,
            init=lambda: None,
            measure_steady_chunk_s=lambda *, gpu_frame_conversion: 0.130,
            next_step_requirements=lambda: None,
            close=lambda: None,
        )
        frames = LatestHeadsetFrames(fps=None)
        manager = HeadsetServer(
            session=session,
            frames=frames,
            display_fps=None,
            generation_lead_ms=None,
            auto_input_fps=True,
        )
        manager.source = SimpleNamespace(
            reset_calibration=lambda: resets.append("reset"),
            close=lambda: None,
        )
        try:
            await manager.start()
            assert manager.display_fps == 51
            assert manager.generation_lead_ms == pytest.approx(150.4)
            assert frames._period_ns == round(1e9 / 51)
            assert resets == ["reset"]
            assert profile_launch["publication_fps"] == 51
            assert profile_launch["input_fps"] == 51.0
            assert profile_launch["generation_lead_ms"] == pytest.approx(150.4)
            assert profile_launch["calibrated_chunk_ms"] == pytest.approx(130.0)
            assert emitted == [
                (
                    "auto_calibration",
                    {
                        "calibrated_chunk_ms": 130.0,
                        "publication_fps": 51,
                        "input_fps": 51.0,
                        "generation_lead_ms": 150.4,
                    },
                )
            ]
        finally:
            await manager.close()

    asyncio.run(check())


def test_explicit_headset_input_fps_does_not_cap_auto_display_fps():
    async def check():
        session = SimpleNamespace(
            config=SimpleNamespace(fps=10, chunk_size=2, profile=False),
            actions_per_step=8,
            profile_launch={},
            init=lambda: None,
            measure_steady_chunk_s=lambda *, gpu_frame_conversion: 0.130,
            next_step_requirements=lambda: None,
            close=lambda: None,
        )
        frames = LatestHeadsetFrames(fps=30.0)
        manager = HeadsetServer(
            session=session,
            frames=frames,
            display_fps=None,
            generation_lead_ms=None,
            auto_input_fps=False,
        )
        try:
            await manager.start()
            assert manager.display_fps == 51
            assert frames._period_ns == round(1e9 / 30.0)
        finally:
            await manager.close()

    asyncio.run(check())


def test_auto_lead_adapts_via_rolling_p90_on_steady_chunks():
    session = SimpleNamespace(
        config=SimpleNamespace(
            window_frames=6, chunk_size=2, cache_mode="fademem", fademem_slots=7
        ),
    )
    manager = HeadsetServer(
        session=session,
        frames=LatestHeadsetFrames(fps=30.0),
        display_fps=50,
        generation_lead_ms=None,
        dedicated_inference_thread=False,
    )
    manager._auto_lead_samples.extend([0.130] * 4)
    manager.generation_lead_ms = 150.4

    # Warmup chunk (action_start=0) is ignored.
    warmup_res = SimpleNamespace(
        metadata={"action_rows": 8, "action_start": 0},
        metrics={"input_s": 0.01},
    )
    manager._update_auto_lead(warmup_res, cycle_started=10.0, prepared=10.50)
    assert manager.generation_lead_ms == pytest.approx(150.4)

    # Steady chunks slower at 0.200s compute raise p90 lead smoothly.
    steady_res = SimpleNamespace(
        metadata={"action_rows": 8, "action_start": 64},
        metrics={"input_s": 0.02},
    )
    manager._update_auto_lead(steady_res, cycle_started=20.0, prepared=20.22)
    # Samples: [0.13, 0.13, 0.13, 0.13, 0.20] -> p90 index (9*5-1)//10 = 4 -> 0.20s
    assert manager.generation_lead_ms == pytest.approx(226.0)
