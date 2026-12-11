# SPDX-License-Identifier: Apache-2.0
"""Compare the fused rotation against eager arithmetic on strided cache views."""

import pytest
import torch

from cosmos3_h_dreams._runtime._cache_rope_kernel import rotate

pytestmark = pytest.mark.manual


@pytest.mark.parametrize("tokens", [394, 788, 4728])
@pytest.mark.parametrize("inverse", [False, True])
def test_strided_rotation_matches_eager(tokens, inverse):
    generator = torch.Generator(device="cuda").manual_seed(41)
    storage = torch.randn(
        (1, 8, tokens + 394, 128), device="cuda", dtype=torch.bfloat16,
        generator=generator,
    )
    key = storage[:, :, :tokens]
    destination = torch.empty_like(storage)[:, :, :tokens]
    angles = torch.randn(tokens, 128, device="cuda", generator=generator)
    cos, sin = angles.cos(), angles.sin()
    left, right = key.float().chunk(2, dim=-1)
    partner = torch.cat((-right, left), dim=-1)
    if inverse:
        partner = -partner
    expected = (key.float() * cos + partner * sin).to(key.dtype)
    actual = rotate(key, cos, sin, inverse, destination)
    assert actual is destination
    assert torch.equal(actual, expected)
