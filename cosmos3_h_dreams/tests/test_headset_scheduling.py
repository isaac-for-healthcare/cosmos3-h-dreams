# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worker affinity and deadline scheduling on the native MJPEG path."""

import asyncio
import contextvars
import threading
import time
from types import SimpleNamespace

import pytest

from cosmos3_h_dreams.headset_server import HeadsetServer, LatestHeadsetFrames

pytestmark = pytest.mark.ci_cpu


@pytest.mark.parametrize("options", [
    {"generation_lead_ms": -1},
    {"generation_lead_ms": float("nan")},
    {"generation_lead_ms": float("inf")},
    {"generation_lead_ms": 180},
    {"generation_lead_ms": 180, "deadline_pacing": True, "overlap_playback": False},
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
