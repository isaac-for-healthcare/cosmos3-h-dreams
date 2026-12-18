# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for the cache-refresh boundary and option guards."""

from types import SimpleNamespace

import pytest
import torch

from cosmos3_h_dreams._runtime._attention import (
    reference_masked_attention,
    temporal_split_attention,
)

from cosmos3_h_dreams.config import Cosmos3HDreamsConfig, COSMOS3_H_DREAMS_PRESETS
from cosmos3_h_dreams._runtime._hand_kv_session import (
    HandKVSession,
    validate_cache_options,
)

pytestmark = pytest.mark.ci_cpu


def test_realtime_presets_enable_compiled_split_refresh(tmp_path):
    frame = tmp_path / "frame.png"
    frame.touch()
    fp8_dir = tmp_path / "fp8"
    nvfp4_dir = tmp_path / "nvfp4"
    fp8_dir.mkdir()
    nvfp4_dir.mkdir()
    for name, preset in COSMOS3_H_DREAMS_PRESETS.items():
        extras = {}
        if preset.get("precision") in {"fp8", "hybrid"}:
            extras["fp8_weights"] = fp8_dir
        if preset.get("precision") in {"nvfp4", "hybrid"}:
            extras["nvfp4_weights"] = nvfp4_dir
        config = Cosmos3HDreamsConfig(
            **{
                **preset,
                "checkpoint": "unused",
                "initial_frame": frame,
                **extras,
            }
        )
        if name.startswith("realtime-"):
            assert config.compile_cache_refresh
            assert config.group_fademem_cache and config.reuse_cache_rope
            assert config.effective_attention_variant in {
                "refresh-split-gqa",
                "refresh-split",
            }
        else:
            assert not config.compile_cache_refresh
            assert config.effective_attention_variant == "default"


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"attention_variant": "typo"}, "attention_variant must be one of"),
        (
            {"attention_variant": "refresh-split", "compile_cache_refresh": False},
            "requires compile_cache_refresh",
        ),
        ({"attention_variant": "cudnn", "device": "cpu"}, "cuDNN attention requires"),
        ({"cache_mode": "block"}, "requires cache_mode='fademem'"),
        ({"compile_denoise": False}, "requires compile_denoise=True"),
        ({"device": "cpu"}, "requires a CUDA device"),
    ],
)
def test_unsupported_cache_compile_fails_early(overrides, message):
    options = dict(
        cache_mode="fademem",
        compile_denoise=True,
        compile_cache_refresh=True,
        device="cuda:0",
    )
    with pytest.raises(ValueError, match=message):
        validate_cache_options(**{**options, **overrides})


@pytest.mark.parametrize(
    ("enabled", "variant"),
    [
        (False, "default"),
        (True, "default"),
        (True, "refresh-split"),
        (True, "refresh-split-gqa"),
    ],
)
def test_refresh_compiles_only_full_memory_and_returns_to_eager_after_reset(
    enabled, variant
):
    calls = []

    class Layer:
        def gen_compute_with_kv(self, *args, **kwargs):
            calls.append(("eager", self, args, kwargs))
            return "hidden", "key", "value"

    layer = Layer()

    def compiled(self, *args, **kwargs):
        calls.append(("compiled", self, args, kwargs))
        return "hidden", "key", "value"

    memory = SimpleNamespace(
        count=1,
        capacity=3,
        merge_selection="age",
        attention_positions=lambda *_: (None, 5),
    )

    def commit(start, positions, entries, *, descriptors):
        assert entries == [("key", "value")] and descriptors is None
        calls.append(("commit", start, positions))
        memory.count = min(memory.capacity, memory.count + 2)

    rollout = object.__new__(HandKVSession)
    rollout.fademem = SimpleNamespace(
        memory=memory,
        text=[("tk", "tv")],
        history=lambda: [("hk", "hv")],
        commit=commit,
        reset=lambda: setattr(memory, "count", 1),
    )
    rollout.net = SimpleNamespace(_mrope=lambda _: ("cos", "sin"))
    rollout.chunk_size = 2
    rollout.attention_variant = variant
    rollout._per_frame_tokens = 7
    rollout._positions = lambda *args: args
    rollout._clean_tokens = lambda *_: "input"
    rollout._causal_within = lambda _: "mask"
    rollout._layer_list = lambda: [layer]
    rollout._compiled_final_kv = None
    rollout._compiled_refresh_layer = compiled if enabled else None
    rollout.sdpa_backend = "default"
    rollout.native_gqa_attention = False
    rollout._pending_cache = []
    rollout.wait_for_pending_cache_update = lambda **_: calls.append(("wait",))

    rollout._refresh_chunk(1, None, None, 2)  # The filling chunk stays eager.
    rollout._refresh_chunk(3, None, None, 2)  # Only now is history saturated.
    rollout.reset_rollout()
    assert rollout._compiled_refresh_layer is (compiled if enabled else None)
    rollout._refresh_chunk(1, None, None, 2)
    assert [c[0] for c in calls] == [
        "eager",
        "commit",
        "compiled" if enabled else "eager",
        "commit",
        "wait",
        "eager",
        "commit",
    ]
    compute_calls = [c for c in calls if c[0] in {"eager", "compiled"}]
    for source, _layer, args, kwargs in compute_calls:
        split = source == "compiled" and variant != "default"
        assert args[-1] == (None if split else "mask")
        assert kwargs["causal_block_tokens"] == (7 if split else None)
        assert kwargs["native_gqa_attention"] == (
            split and variant == "refresh-split-gqa"
        )
    assert compute_calls[0][1:] == compute_calls[-1][1:]


def test_final_cache_projection_matches_generator_layer():
    from cosmos3_h_dreams._runtime._network import _MoTLayer

    torch.manual_seed(13)
    linear = lambda n: torch.nn.Linear(16, n, bias=False)
    attn = SimpleNamespace(
        q_proj=linear(16),
        k_proj=linear(8),
        v_proj=linear(8),
        o_proj=linear(16),
        q_norm=torch.nn.LayerNorm(4),
        k_norm=torch.nn.LayerNorm(4),
        num_heads=4,
        num_kv_heads=2,
        num_kv_groups=2,
        head_dim=4,
    )
    layer = SimpleNamespace(
        gen=SimpleNamespace(
            self_attn=attn,
            input_layernorm=torch.nn.LayerNorm(16),
            mlp=linear(16),
            post_attention_layernorm=torch.nn.LayerNorm(16),
        )
    )
    h = torch.randn(1, 12, 16)
    cos, sin = torch.randn(2, 1, 12, 4)
    _, key, value = _MoTLayer.gen_compute_with_kv(
        layer,
        h,
        cos,
        sin,
        None,
        None,
        None,
        None,
        None,
    )
    actual = _MoTLayer.gen_cache_kv(layer, h, cos, sin)
    assert torch.equal(actual[0], key) and torch.equal(actual[1], value)


@pytest.mark.parametrize(
    ("frames", "block", "history"), [(1, 5, 0), (2, 394, 43), (4, 7, 17)]
)
@pytest.mark.parametrize("gqa", [False, True])
def test_temporal_split_matches_frame_causal_attention(frames, block, history, gqa):
    rng = torch.Generator().manual_seed(11)
    tokens = frames * block
    q = torch.randn(1, 4, tokens, 8, generator=rng)
    k, v = torch.randn(2, 1, 2, history + tokens, 8, generator=rng)
    expanded_k = k.repeat_interleave(2, dim=1)
    expanded_v = v.repeat_interleave(2, dim=1)
    rollout = object.__new__(HandKVSession)
    rollout.device, rollout._per_frame_tokens = "cpu", block
    mask = torch.cat(
        [torch.ones(tokens, history, dtype=torch.bool), rollout._causal_within(frames)],
        dim=1,
    )
    expected = reference_masked_attention(q, expanded_k, expanded_v, mask)
    actual = temporal_split_attention(
        q,
        k if gqa else expanded_k,
        v if gqa else expanded_v,
        history,
        block,
        enable_gqa=gqa,
    )
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


def test_compiled_sdpa_backend_is_bound_inside_graph():
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import scaled_dot_product_attention

    from cosmos3_h_dreams._runtime._sdpa_backends import bind_compiled_sdpa_backend

    rng = torch.Generator().manual_seed(11)
    q, k, v = torch.randn(3, 1, 4, 23, 16, generator=rng)
    with sdpa_kernel(SDPBackend.MATH):
        expected = scaled_dot_product_attention(q, k, v)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        compiled = torch.compile(
            bind_compiled_sdpa_backend(scaled_dot_product_attention, "math"),
            backend="aot_eager",
            fullgraph=True,
        )
        assert torch.equal(compiled(q, k, v), expected)
