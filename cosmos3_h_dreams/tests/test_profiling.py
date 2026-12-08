# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for profile event collection and headset correlation."""

import io
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from cosmos3_h_dreams.profiling import (
    ChunkTiming,
    ServingProfile,
    clock_bounds,
    mark_frame,
    summary,
    warmup_chunks,
)
from flashdreams.serving.realtime.media import encode_rgb_frame_to_jpeg

pytestmark = pytest.mark.ci_cpu


def test_collects_completed_stream_events_without_synchronizing():
    class Event:
        def __init__(self, stamp):
            self.stamp = stamp
            self.ready = True

        def query(self):
            return self.ready

        def elapsed_time(self, other):
            assert self.ready and other.ready
            return other.stamp - self.stamp

    events = [Event(stamp) for stamp in (0, 5, 30, 35, 43, 55)]
    clock = SimpleNamespace(
        event=iter(events).__next__,
        bounds=lambda event: (20 + event.stamp / 1000, 20.002 + event.stamp / 1000),
    )
    timing = ChunkTiming(clock, 20)
    with timing.stage("cache_refresh"):
        pass
    with timing.stage("vae_decode"):
        pass
    timing.finish(0, 8)
    events[2].ready = False
    assert timing.record() is None
    events[2].ready = True
    record = timing.record()
    assert record["timings_s"]["cache_refresh_gpu"] == pytest.approx(0.025)
    assert record["timings_s"]["vae_decode_gpu"] == pytest.approx(0.008)
    assert record["timings_s"]["chunk_gpu"] == pytest.approx(0.055)
    assert record["timings_s"]["actions_to_rgb"] == pytest.approx(0.056)


def test_steady_selection_and_percentiles():
    config = SimpleNamespace(cache_mode="block", window_frames=13, chunk_size=4)
    assert warmup_chunks(config) == 4
    config.cache_mode = "fademem"
    config.fademem_slots = 33
    assert warmup_chunks(config) == 9
    assert summary([]) == {"count": 0}
    assert summary([i / 1000 for i in reversed(range(1, 11))]) == pytest.approx(
        {"count": 10, "median_ms": 5.5, "p90_ms": 9}
    )


def test_serving_correlates_first_draw_and_resets(capsys):
    profile = ServingProfile(epoch=2, first_id=100)
    profile.clock_requests.append((10, 110.002, 110.003))
    assert clock_bounds(10, 110.002, 110.003, 10.005) == pytest.approx((99.998, 100.002))
    with pytest.raises(ValueError):
        clock_bounds(10, 110.002, 110.009, 10.005)
    for frame_id in (100, 101, 102):
        profile.frames[frame_id] = {
            "step": 12, "samples": [(23, 10_000_000_000), (28, 10_050_000_000)],
            "steady": True, "published": 110.09, "rgb_bounds": (110.068, 110.072),
        }
    profile.accept(
        {"epoch": 2, "clock": [10, 10.005],
         "draws": [[99, 10.1], [101, 10.1], [101, 10.11], [102, 10.15], [None, 10.16]]},
    )
    profile.report()
    lines = [
        json.loads(line.removeprefix("[profile] "))
        for line in capsys.readouterr().out.splitlines()
    ]
    first, second, report = lines
    assert first["oldest_action_to_xr_draw_submission"] == pytest.approx(0.1)
    assert first["newest_action_to_xr_draw_submission"] == pytest.approx(0.05)
    assert first["rgb_to_xr_draw_submission"] == pytest.approx(0.03)
    assert first["rgb_to_xr_draw_submission_uncertainty_s"] == pytest.approx(0.004)
    assert first["mjpeg_delivery_decode_to_xr_draw_submission"] == pytest.approx(0.01)
    assert "oldest_action_to_xr_draw_submission" not in second
    assert report["endpoint"] == "XR draw submission"
    assert (report["observed"], report["never_observed"], report["repeated"]) == (2, 1, 1)
    assert (report["unreadable_all_draws"], report["stale_all_draws"]) == (1, 1)
    reset = ServingProfile(epoch=3, first_id=103)
    reset.accept({"epoch": 2, "draws": [[None, 10.2]]})
    assert reset.unreadable == 0 and not reset.clock_samples


def test_browser_decoder_recovers_marker_after_serving_jpeg():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required for the browser marker decoder")
    frame = np.random.default_rng(0).integers(0, 256, (480, 832, 3), dtype=np.uint8)
    script = Path(__file__).parents[1] / "cosmos3_h_dreams/web/headset.js"
    frame_ids = [0, 1, 0xABCD9876, 2**32 - 1]
    decoded = []
    for frame_id in frame_ids:
        jpeg = encode_rgb_frame_to_jpeg(mark_frame(frame, frame_id))
        with Image.open(io.BytesIO(jpeg)) as image:
            pixels = np.asarray(image.crop((0, 0, 64, 48)).convert("RGBA"))
        decoded.append(pixels.tobytes())
    corrupted = bytearray(decoded[-1])
    corrupted[4 * (4 * 64 + 4)] ^= 255
    result = subprocess.run(
        [node, "-e", """
const fs = require("node:fs"), vm = require("node:vm");
const source = fs.readFileSync(process.argv[1], "utf8");
const context = vm.createContext({});
vm.runInContext(source.slice(source.indexOf("function decodeFrameMarker"),
  source.indexOf("function profileDraw")), context);
const raw = fs.readFileSync(0), frames = [];
for (let i = 0; i < raw.length; i += 64 * 48 * 4)
  frames.push(context.decodeFrameMarker(raw.subarray(i, i + 64 * 48 * 4)));
console.log(JSON.stringify(frames));
""", str(script)],
        input=b"".join([*decoded, corrupted]),
        stdout=subprocess.PIPE,
        check=True,
    )
    assert json.loads(result.stdout) == [*frame_ids, None]
