# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 MLPs using the existing FlashDreams quantizer and GEMM."""

from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from cosmos3_h_dreams._runtime._weight_overlay import PROJECTIONS
from flashdreams.accelerated.common.non_persistent_linear import NonPersistentLinear
from flashdreams.accelerated.quantization.linear import (
    QuantizedNonPersistentLinear,
    WeightGranularity,
)
from flashdreams.accelerated.quantization.quantizer import Granularity, quantize

RECIPE = "generator-mlp-fp8-e4m3-rowwise-v1"
FP8 = torch.float8_e4m3fn


class _LoadedFP8Linear(QuantizedNonPersistentLinear):
    """Use already quantized buffers without converting the original again."""

    def __init__(self, weight: torch.Tensor, scale: torch.Tensor) -> None:
        NonPersistentLinear.__init__(self, weight, None)
        self.dtype = FP8
        self.register_buffer("weight_scale", scale, persistent=False)


class _FP8AttentionLinear(QuantizedNonPersistentLinear):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x, Granularity.SLICE, out_dtype=x.dtype)


@torch.no_grad()
def quantize_attention_qo(net: nn.Module) -> None:
    """Keep keys, values, cache storage, and attention arithmetic in BF16."""
    for layer in net.layers:
        attn = layer.gen.self_attn
        for name in ("q_proj", "o_proj"):
            linear = getattr(attn, name)
            replacement = _FP8AttentionLinear(
                linear.weight, linear.bias, WeightGranularity.PER_OUT_CHANNEL, FP8
            )
            setattr(attn, name, replacement)


class FP8SwiGLU(nn.Module):
    """Share dynamic activation quantization between gate and up projections."""

    def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
        super().__init__()
        # Rowwise scales belong to output channels, so concatenating rows
        # preserves the existing weight quantization for both projections.
        self.gate_up = _LoadedFP8Linear(
            torch.cat((tensors["gate_proj.weight"], tensors["up_proj.weight"])),
            torch.cat((tensors["gate_proj.scale"], tensors["up_proj.scale"])),
        )
        self.down_proj = _LoadedFP8Linear(
            tensors["down_proj.weight"], tensors["down_proj.scale"]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.numel() == 0:
            return x.clone()
        with torch.cuda.device(x.device if x.is_cuda else -1):
            quantized, scale = quantize(x, FP8, Granularity.SLICE, axis=-1)
            gate, up = self.gate_up(quantized, scale, out_dtype=x.dtype).chunk(
                2, dim=-1
            )
            # Make rounding explicit: Inductor otherwise removes the intermediate
            # BF16 SiLU rounding, moving values across the downstream FP8 bins.
            # Round once after the FP32 product in both modes.
            hidden = (F.silu(gate.float()) * up.float()).to(x.dtype)
            return self.down_proj(hidden, Granularity.SLICE, out_dtype=x.dtype)


@torch.no_grad()
def preflight(device: str) -> None:
    """Fail before checkpoint loading if this build cannot execute rowwise FP8."""
    if not device.startswith("cuda") or not torch.cuda.is_available():
        raise ValueError("FP8 requires CUDA")
    if torch.cuda.get_device_capability(device) < (8, 9):
        raise ValueError("FP8 requires compute capability 8.9 or newer")
    try:
        # Both projection orientations; these are kernel checks, not a benchmark.
        for k, n in ((4096, 12288), (12288, 4096)):
            x = torch.ones(16, k, device=device, dtype=FP8)
            w = torch.ones(n, k, device=device, dtype=FP8)
            y = torch._scaled_mm(
                x,
                w.T,
                torch.ones(16, 1, device=device),
                torch.ones(1, n, device=device),
                out_dtype=torch.bfloat16,
            )
            if y.dtype != torch.bfloat16 or not torch.all(y == k).item():
                raise RuntimeError("FP8 preflight returned incorrect values")
        torch.cuda.synchronize(device)
    except RuntimeError as error:
        raise RuntimeError(
            "Rowwise FP8 is unavailable in this GPU/PyTorch/CUDA build."
        ) from error


@torch.no_grad()
def load_mlp(mlp: nn.Module, overlay: Path, shard: dict) -> nn.Module:
    """Validate one generator MLP shard and construct its replacement."""
    device = mlp.gate_proj.weight.device
    tensors = load_file(str(overlay / shard["file"]), device=str(device))
    expected = {p + suffix for p in PROJECTIONS for suffix in (".weight", ".scale")}
    if set(tensors) != expected:
        raise ValueError("Unexpected FP8 shard tensor names")
    for name in PROJECTIONS:
        source = getattr(mlp, name)
        weight, scale = tensors[name + ".weight"], tensors[name + ".scale"]
        if (
            source.bias is not None
            or source.weight.dtype != torch.bfloat16
            or tuple(weight.shape) != tuple(source.weight.shape)
            or list(weight.shape) != shard["shapes"][name]
            or weight.dtype != FP8
            or scale.dtype != torch.float32
            or tuple(scale.shape) != (source.out_features, 1)
        ):
            raise ValueError(
                f"FP8 projection contract mismatch: {shard['layer']}.{name}"
            )
        if (
            not torch.isfinite(weight.float()).all().item()
            or not torch.isfinite(scale).all().item()
            or not (scale > 0).all().item()
        ):
            raise ValueError("Invalid FP8 weight or scale")
    return FP8SwiGLU(tensors).eval()
