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

"""Resolved Cosmos3-H-Dreams replay and headset configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from cosmos3_h_dreams._runtime._attention import sdpa_supports_native_gqa
from cosmos3_h_dreams._runtime._hand_kv_session import (
    ATTENTION_VARIANTS,
    DENOISE_STEPS,
    validate_cache_options,
)
from cosmos3_h_dreams._runtime._spec import SPEC
from cosmos3_h_dreams._runtime._weight_overlay import mlp_precision

DEFAULT_DOMAIN_ID = 25
COSMOS_H_DOMAIN_ID = 32

PRECISIONS = ("bf16", "fp8", "nvfp4", "hybrid")
DEFAULT_HYBRID_FP8_MLP_LAYERS = 12
DEFAULT_PRESET = "realtime-4step"

"""Default text condition for CMR replay and headset sessions."""
DEFAULT_PROMPT = (
    "Endoscopic view of a dual-arm dVRK robot manipulating "
    "surgical sutures on a tabletop."
)

"""Eager reference settings with Wan VAE and growing cat cache."""
BASE: dict[str, object] = {
    "domain_id": DEFAULT_DOMAIN_ID,
    "prompt": DEFAULT_PROMPT,
    "device": "cuda:0",
    "fps": 10.0,
    "height": 480,
    "width": 832,
    "seed": 0,
    "chunk_size": 4,
    "denoise_steps": 4,
    "decoder": "wan",
    "window_frames": 12,
    "cache_mode": "cat",
    "fademem_slots": 12,
    "fademem_beta": 0.3,
    "fademem_merge_selection": "cosine",
    "attention_variant": "default",
    "precision": "bf16",
    "compile_denoise": False,
    "profile": False,
}

"""Compiled high-quality offline replay settings with Wan VAE and block cache."""
OFFLINE_HQ: dict[str, object] = {
    **BASE,
    "cache_mode": "block",
    "compile_denoise": True,
}

"""Real-time four-step settings with TAEHV, compiled FadeMem, and split GQA refresh."""
REALTIME_4STEP: dict[str, object] = {
    **OFFLINE_HQ,
    "decoder": "taehv",
    "chunk_size": 2,
    "cache_mode": "fademem",
    "attention_variant": "refresh-split-gqa",
}

"""Real-time two-step settings with TAEHV, compiled FadeMem, and split GQA refresh."""
REALTIME_2STEP: dict[str, object] = {
    **REALTIME_4STEP,
    "denoise_steps": 2,
}

REALTIME_4STEP_FP8: dict[str, object] = {
    **REALTIME_4STEP,
    "precision": "fp8",
}

REALTIME_4STEP_HYBRID: dict[str, object] = {
    **REALTIME_4STEP,
    "precision": "hybrid",
}

REALTIME_4STEP_NVFP4: dict[str, object] = {
    **REALTIME_4STEP,
    "precision": "nvfp4",
}


"""Named CLI presets; asset paths and output options stay on the CLI or YAML."""
COSMOS3_H_DREAMS_PRESETS: dict[str, dict[str, object]] = {
    "realtime-2step": REALTIME_2STEP,
    "realtime-4step": REALTIME_4STEP,
    "realtime-4step-fp8": REALTIME_4STEP_FP8,
    "realtime-4step-hybrid": REALTIME_4STEP_HYBRID,
    "realtime-4step-nvfp4": REALTIME_4STEP_NVFP4,
    "offline-hq": OFFLINE_HQ,
    "debug": BASE,
}

"""Backwards-compatible aliases for legacy preset names."""
COSMOS3_H_DREAMS_PRESET_ALIASES: dict[str, dict[str, object]] = {
    "base": BASE,
    "wan-wan-chunk4-block-compile": OFFLINE_HQ,
    "wan-wan-chunk4-fademem-compile": {
        **REALTIME_4STEP,
        "decoder": "wan",
        "chunk_size": 4,
    },
    "wan-taehv-chunk4-block-compile": {**OFFLINE_HQ, "decoder": "taehv"},
    "wan-wan-chunk3-block-compile": {**OFFLINE_HQ, "chunk_size": 3},
    "wan-taehv-chunk3-block-compile": {
        **OFFLINE_HQ,
        "decoder": "taehv",
        "chunk_size": 3,
    },
    "wan-wan-chunk2-block-compile": {**OFFLINE_HQ, "chunk_size": 2},
    "wan-taehv-chunk2-block-compile": {
        **OFFLINE_HQ,
        "decoder": "taehv",
        "chunk_size": 2,
    },
    "wan-taehv-chunk2-fademem-compile": REALTIME_4STEP,
    "wan-taehv-chunk2-2steps-fademem-compile": REALTIME_2STEP,
}


def resolve_model_preset(name: str) -> dict[str, object]:
    """Return a model preset dictionary by canonical name or legacy alias."""
    if name in COSMOS3_H_DREAMS_PRESETS:
        return COSMOS3_H_DREAMS_PRESETS[name]
    if name in COSMOS3_H_DREAMS_PRESET_ALIASES:
        return COSMOS3_H_DREAMS_PRESET_ALIASES[name]
    raise KeyError(name)


@dataclass(frozen=True, kw_only=True, slots=True)
class Cosmos3HDreamsConfig:
    """Inputs and model options for one Cosmos3-H-Dreams rollout."""

    checkpoint: str
    """Checkpoint directory, index, registry name, or remote URI."""

    initial_frame: Path
    """Image establishing latent frame zero."""

    prompt: str = DEFAULT_PROMPT
    """Text description conditioning the generated rollout."""

    actions: Path | None = None
    """NumPy replay containing ``[N, 28]`` actions, if replay is selected."""

    domain_id: int = DEFAULT_DOMAIN_ID
    """Checkpoint embodiment row selected by the domain-aware action projection."""

    normalizer: Path | None = None
    """Optional ``.npz`` containing 28D ``offset`` and ``scale`` arrays."""

    device: str = "cuda:0"
    """Torch device hosting the model and decoder."""

    fps: float = 10.0
    """Action and generated-video frame rate used for temporal mRoPE."""

    height: int = 480
    """Generated content height and VAE input height in pixels."""

    width: int = 832
    """Generated content width and VAE input width in pixels."""

    seed: int = 0
    """Base seed for deterministic rollout noise."""

    chunk_size: int = 2
    """Maximum latent frames generated by one model step."""

    denoise_steps: int = 4
    """Number of checkpoint-distilled denoising steps (2 or 4)."""

    decoder: str = "taehv"
    """Decoder implementation: ``wan``, ``taehv``, or ``taehv2super``."""

    window_frames: int = 12
    """Generated latent frames retained in the rolling attention history."""

    cache_mode: str = "fademem"
    """Cache mechanism: ``cat``, ``block``, or bounded ``fademem`` memory."""

    fademem_slots: int = 12
    """Historical latent-frame entries, including frame zero, for FadeMem."""

    fademem_beta: float = 0.3
    """FadeMem power-law distance exponent in (0, 1]."""

    fademem_merge_selection: str = "cosine"
    """Adjacent-pair ranking: ``age`` or whole clean-latent ``cosine``."""

    attention_variant: str = "refresh-split-gqa"
    """SDPA selection for denoising and refresh, or a saturated refresh specialization."""

    precision: str = "bf16"
    """Generator MLP precision mode: ``bf16``, ``fp8``, ``nvfp4``, or ``hybrid``."""

    fp8_mlp_layers: int | None = None
    """Leading FP8 generator MLPs for ``hybrid`` precision (default 12 of 36)."""

    fp8_weights: Path | None = None
    """Generator-MLP FP8 overlay directory for ``fp8`` or ``hybrid`` precision."""

    nvfp4_weights: Path | None = None
    """SM120 NVFP4 generator-MLP overlay directory for ``nvfp4`` or ``hybrid`` precision."""

    compile_denoise: bool = True
    """Compile denoising (and FadeMem refresh on CUDA) with ``torch.compile``."""

    profile: bool = False
    """Record synchronized per-stage rollout measurements."""

    @property
    def _is_cuda(self) -> bool:
        return torch.device(self.device).type == "cuda"

    @property
    def overlap_cache_update(self) -> bool:
        """Update fixed-buffer caches on a side CUDA stream when on CUDA."""
        return self.cache_mode in {"block", "fademem"} and self._is_cuda

    @property
    def group_fademem_cache(self) -> bool:
        """Batch FadeMem cache operations in groups of six layers."""
        return self.cache_mode == "fademem"

    @property
    def reuse_cache_rope(self) -> bool:
        """Share temporal positional factors across FadeMem layers."""
        return self.cache_mode == "fademem"

    @property
    def compile_cache_refresh(self) -> bool:
        """Compile saturated FadeMem refresh layers whenever compiled denoising runs on CUDA."""
        return self.cache_mode == "fademem" and self.compile_denoise and self._is_cuda

    @property
    def effective_attention_variant(self) -> str:
        """Resolve attention variant with graceful fallbacks when compiled refresh is inactive."""
        if self.attention_variant.startswith("refresh-split"):
            if not self.compile_cache_refresh:
                return "default"
            if (
                self.attention_variant == "refresh-split-gqa"
                and not sdpa_supports_native_gqa()
            ):
                return "refresh-split"
        return self.attention_variant

    @property
    def compile_denoise_mode(self) -> str:
        """Fixed torch.compile mode paired with explicit CUDA graph capture."""
        return "default"

    @property
    def cuda_graph_denoise(self) -> bool:
        """Capture compiled denoising calls into CUDA graphs on CUDA devices."""
        return self.compile_denoise and self._is_cuda

    @property
    def cuda_graph_warmup_iters(self) -> int:
        """Warmup calls before CUDA graph capture."""
        return 2

    @property
    def fp8_attention_qo(self) -> bool:
        """Quantize generator attention Q/O projections whenever quantized precision is active."""
        return self.precision != "bf16"

    @property
    def active_fp8_weights(self) -> Path | None:
        """Active FP8 overlay directory for the selected precision."""
        return self.fp8_weights if self.precision in {"fp8", "hybrid"} else None

    @property
    def active_nvfp4_weights(self) -> Path | None:
        """Active NVFP4 overlay directory for the selected precision."""
        return self.nvfp4_weights if self.precision in {"nvfp4", "hybrid"} else None

    @property
    def active_fp8_mlp_layers(self) -> int | None:
        """Active leading FP8 MLP layer count for hybrid precision."""
        if self.precision != "hybrid":
            return None
        return (
            DEFAULT_HYBRID_FP8_MLP_LAYERS
            if self.fp8_mlp_layers is None
            else self.fp8_mlp_layers
        )

    def __post_init__(self) -> None:
        if not self.initial_frame.is_file():
            raise FileNotFoundError(
                f"Cosmos3-H-Dreams input does not exist: {self.initial_frame}"
            )
        if self.actions is not None and not self.actions.is_file():
            raise FileNotFoundError(
                f"Cosmos3-H-Dreams input does not exist: {self.actions}"
            )
        if self.normalizer is not None and not self.normalizer.is_file():
            raise FileNotFoundError(
                f"Cosmos3-H-Dreams normalizer does not exist: {self.normalizer}"
            )
        if self.domain_id < 0:
            raise ValueError("domain_id must be non-negative")
        if not self.prompt.strip():
            raise ValueError("prompt must not be empty")
        if self.fps <= 0:
            raise ValueError("fps must be positive")
        if self.height <= 0 or self.width <= 0:
            raise ValueError("height and width must be positive")
        if self.height % 16 or self.width % 16:
            raise ValueError("height and width must be divisible by 16")
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if self.denoise_steps not in DENOISE_STEPS:
            choices = ", ".join(str(step) for step in DENOISE_STEPS)
            raise ValueError(f"denoise_steps must be one of: {choices}")
        if self.window_frames <= 0:
            raise ValueError("window_frames must be positive")
        if self.decoder not in {"wan", "taehv", "taehv2super"}:
            raise ValueError(f"unknown decoder {self.decoder!r}")
        if self.cache_mode not in {"cat", "block", "fademem"}:
            raise ValueError(f"unknown cache mode {self.cache_mode!r}")
        if self.attention_variant not in ATTENTION_VARIANTS:
            raise ValueError(
                f"attention_variant must be one of {ATTENTION_VARIANTS}, "
                f"got {self.attention_variant!r}"
            )
        validate_cache_options(
            cache_mode=self.cache_mode,
            fademem_slots=self.fademem_slots,
            fademem_beta=self.fademem_beta,
            fademem_merge_selection=self.fademem_merge_selection,
            window_frames=self.window_frames,
            overlap_cache_update=self.overlap_cache_update,
            group_fademem_cache=self.group_fademem_cache,
            reuse_cache_rope=self.reuse_cache_rope,
            compile_cache_refresh=self.compile_cache_refresh,
            attention_variant=self.effective_attention_variant,
            compile_denoise=self.compile_denoise,
            device=self.device,
        )
        if self.precision not in PRECISIONS:
            raise ValueError(
                f"precision must be one of {PRECISIONS}, got {self.precision!r}"
            )
        if self.fp8_mlp_layers is not None:
            layer_count = SPEC.llm.num_layers
            if (
                type(self.fp8_mlp_layers) is not int
                or not 0 <= self.fp8_mlp_layers <= layer_count
            ):
                raise ValueError(
                    f"fp8_mlp_layers must be an integer between 0 and {layer_count}"
                )
        if self.precision != "bf16" and not self._is_cuda:
            raise ValueError(
                f"precision={self.precision!r} requires a CUDA device"
            )
        if self.precision in {"fp8", "hybrid"}:
            if self.fp8_weights is None:
                raise ValueError(
                    f"precision={self.precision!r} requires --fp8-weights"
                )
            if not self.fp8_weights.is_dir():
                raise FileNotFoundError(
                    f"Cosmos3-H-Dreams fp8_weights directory does not exist: {self.fp8_weights}"
                )
        if self.precision in {"nvfp4", "hybrid"}:
            if self.nvfp4_weights is None:
                raise ValueError(
                    f"precision={self.precision!r} requires --nvfp4-weights"
                )
            if not self.nvfp4_weights.is_dir():
                raise FileNotFoundError(
                    f"Cosmos3-H-Dreams nvfp4_weights directory does not exist: {self.nvfp4_weights}"
                )
        mlp_precision(
            self.active_fp8_weights,
            self.active_nvfp4_weights,
            self.active_fp8_mlp_layers,
        )
