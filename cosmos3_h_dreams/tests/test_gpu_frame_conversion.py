# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare CUDA and host quantization on the same pixels."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from cosmos3_h_dreams.headset_server import MjpegFrames

pytestmark = pytest.mark.ci_gpu


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("layout", ["tchw", "thwc"])
def test_gpu_frame_conversion_matches_host(dtype, layout):
    values = torch.cat((torch.linspace(-1.1, 1.1, 8192), torch.arange(256) / 127.5 - 1))
    video = values.repeat(3).reshape(1, 3, 64, 132).to(device="cuda", dtype=dtype)
    if layout == "thwc":
        video = video.permute(0, 2, 3, 1).contiguous()
    result = SimpleNamespace(video_chunk=video, layout=layout, metadata={})
    baseline = MjpegFrames(gpu_frame_conversion=False).prepare_result_frames(result)
    candidate = MjpegFrames(gpu_frame_conversion=True).prepare_result_frames(result)
    np.testing.assert_array_equal(candidate, baseline)
