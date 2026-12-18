# SPDX-License-Identifier: Apache-2.0
"""Temporal cache rotation with explicit input and destination strides."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate(X, C, S, Y, tokens, xs: tl.constexpr, ys: tl.constexpr,
            D: tl.constexpr, INVERSE: tl.constexpr, ROWS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    head = tl.program_id(1)
    batch = tl.program_id(2)
    dim = tl.arange(0, D)
    base = batch * xs[0] + head * xs[1] + row[:, None] * xs[2]
    mask = row[:, None] < tokens
    x = tl.load(X + base + dim[None, :] * xs[3], mask, 0).to(tl.float32)
    partner = (dim + D // 2) % D
    other = tl.load(X + base + partner[None, :] * xs[3], mask, 0).to(tl.float32)
    phase = row[:, None] * D + dim[None, :]
    cos = tl.load(C + phase, mask, 0)
    sin = tl.load(S + phase, mask, 0)
    rotated = tl.where(dim[None, :] < D // 2, -other, other)
    if INVERSE:
        rotated = -rotated
    dest = batch * ys[0] + head * ys[1] + row[:, None] * ys[2] + dim[None, :] * ys[3]
    # Match eager FP32 rounding at each operation, including cancellation
    # near a BF16 rounding boundary.
    result = tl.inline_asm_elementwise(
        "{ .reg .f32 a, b; mul.rn.f32 a, $1, $2; mul.rn.f32 b, $3, $4; add.rn.f32 $0, a, b; }",
        constraints="=f,f,f,f,f", args=[x, cos, rotated, sin],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    tl.store(Y + dest, result, mask)


def rotate(key, cos, sin, inverse, out):
    if out is None:
        out = torch.empty_like(key)
    batch, heads, tokens, width = key.shape
    with torch.cuda.device(key.device):
        _rotate[(triton.cdiv(tokens, 16), heads, batch)](
            key, cos, sin, out, tokens, key.stride(), out.stride(), width, inverse, 16,
            enable_fp_fusion=False,
        )
    return out
