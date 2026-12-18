# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the local overlay contract before installing any replacements."""

import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from cosmos3_h_dreams._runtime import _fp8, _hand_model, _nvfp4, checkpoint_load
from cosmos3_h_dreams._runtime._weight_overlay import (
    PROJECTIONS,
    install_overlays,
    verify_overlay,
)

pytestmark = pytest.mark.ci_cpu


def _shard_tensors(backend):
    tensors = {}
    for name in PROJECTIONS:
        if backend is _nvfp4:
            tensors[name + ".weight"] = torch.zeros(128, 64, dtype=torch.uint8)
            tensors[name + ".scale"] = torch.zeros(1024, dtype=torch.uint8)
            tensors[name + ".global"] = torch.ones(1)
        else:
            tensors[name + ".weight"] = torch.zeros(128, 128, dtype=torch.float8_e4m3fn)
            tensors[name + ".scale"] = torch.ones(128, 1)
    return tensors


def _layer():
    mlp = nn.Module()
    for name in PROJECTIONS:
        mlp.add_module(name, nn.Linear(128, 128, bias=False, dtype=torch.bfloat16))
    return SimpleNamespace(gen=SimpleNamespace(mlp=mlp))


@pytest.mark.parametrize("failure", [None, "checkpoint", "overlay", "invalid"])
def test_cuda_first_overlay_loading(tmp_path, monkeypatch, failure):
    gpu, cpu = Mock(), Mock()
    gpu.eval.return_value = gpu
    cpu.eval.return_value = cpu
    oom = torch.cuda.OutOfMemoryError
    load = Mock(side_effect=[oom() if failure == "checkpoint" else gpu, cpu])
    verify = Mock(return_value={"source_sha256": "test"})
    install = Mock(side_effect=[oom(), {}] if failure == "overlay" else [{}])
    attention = Mock()
    monkeypatch.setattr(checkpoint_load, "load_exported_checkpoint", load)
    monkeypatch.setattr(_fp8, "preflight", lambda device: None)
    monkeypatch.setattr(_fp8, "quantize_attention_qo", attention)
    monkeypatch.setattr(_hand_model, "verify_overlay", verify)
    monkeypatch.setattr(_hand_model, "install_overlays", install)
    monkeypatch.setattr(_hand_model, "make_wan22_encode_fn", lambda device: None)
    monkeypatch.setattr(_hand_model.HandModel, "_new_chunk_decoder", lambda self: None)

    args = dict(
        checkpoint="model.pt",
        device="cuda:1",
        fp8_weights=tmp_path,
        fp8_attention_qo=True,
    )
    if failure == "invalid":
        install.side_effect = ValueError("invalid scale")
        with pytest.raises(ValueError, match="invalid scale"):
            _hand_model.HandModel(**args)
        load.assert_called_once()
        return

    model = _hand_model.HandModel(**args)
    verify.assert_called_once()
    devices = [call.kwargs["device"] for call in load.call_args_list]
    assert devices == (["cuda:1", "cpu"] if failure else ["cuda:1"])
    assert model.net is (cpu if failure else gpu)
    assert install.call_args.args[0] is model.net
    attention.assert_called_with(model.net)
    if failure:
        cpu.to.assert_called_once_with("cuda:1")


@pytest.mark.parametrize("backend", [_fp8, _nvfp4])
def test_overlay_verification_and_atomic_install(tmp_path, backend):
    checkpoint = tmp_path / "model.safetensors"
    checkpoint.write_bytes(b"base")
    shapes = {name: [128, 128] for name in PROJECTIONS}
    tensors = _shard_tensors(backend)

    layers, shards = [], []
    for index in range(2):
        path = tmp_path / f"layer-{index:03d}.safetensors"
        save_file(tensors, path)
        layers.append(_layer())
        shards.append(
            dict(
                file=path.name,
                layer=index,
                shapes=shapes,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
    manifest = dict(
        recipe=backend.RECIPE,
        shards=shards,
        source_bytes=4,
        source_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    )
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    net = SimpleNamespace(layers=layers)
    originals = [layer.gen.mlp for layer in layers]
    assert verify_overlay(checkpoint, tmp_path, backend.RECIPE) == manifest

    checkpoint.write_bytes(b"fake")
    with pytest.raises(ValueError, match="source checkpoint checksum"):
        verify_overlay(checkpoint, tmp_path, backend.RECIPE)
    checkpoint.write_bytes(b"base")
    scale_key = "down_proj.global" if backend is _nvfp4 else "down_proj.scale"
    bad = {**tensors, scale_key: torch.full_like(tensors[scale_key], float("nan"))}
    save_file(bad, path)
    with pytest.raises(ValueError, match="shard checksum"):
        verify_overlay(checkpoint, tmp_path, backend.RECIPE)
    with pytest.raises(ValueError, match="Invalid .*scale"):
        install_overlays(net, [(backend, tmp_path, manifest)])
    assert [layer.gen.mlp for layer in layers] == originals
    save_file(tensors, path)
    assert install_overlays(net, [(backend, tmp_path, manifest)])["linears"] == 6
    assert all(layer.gen.mlp is not old for layer, old in zip(layers, originals))


@pytest.mark.parametrize("count", [1, 12, 24, 35])
def test_fp8_prefix_uses_matching_shards_and_installs_atomically(tmp_path, count):
    net = SimpleNamespace(layers=[_layer() for _ in range(36)])
    originals = [layer.gen.mlp for layer in net.layers]
    overlays = []
    shapes = {name: [128, 128] for name in PROJECTIONS}
    for backend, directory, indices in (
        (_fp8, "fp8", range(count)),
        (_nvfp4, "nvfp4", range(count, 36)),
    ):
        overlay = tmp_path / directory
        overlay.mkdir()
        shards = [
            dict(file=f"layer-{i:03d}.safetensors", layer=i, shapes=shapes)
            for i in range(36)
        ]
        manifest = dict(
            recipe=backend.RECIPE, shards=shards, source_sha256="test-digest"
        )
        overlays.append((backend, overlay, manifest))
        for i in indices:
            tensors = _shard_tensors(backend)
            # Record the source layer in a scale so a permuted shard fails.
            scale_key = "gate_proj.scale" if backend is _fp8 else "gate_proj.global"
            tensors[scale_key].fill_(i + 1)
            if i != 35:
                save_file(tensors, overlay / shards[i]["file"])
    with pytest.raises(FileNotFoundError):
        install_overlays(net, overlays, count)
    assert [layer.gen.mlp for layer in net.layers] == originals
    save_file(tensors, overlay / shards[35]["file"])
    report = install_overlays(net, overlays, count)
    assert report["mlps"] == 36 and report["linears"] == 108
    assert [part["mlps"] for part in report["overlays"]] == [count, 36 - count]
    for i, layer in enumerate(net.layers):
        new = layer.gen.mlp
        if i < count:
            assert isinstance(new, _fp8.FP8SwiGLU)
            assert new.gate_up.weight_scale.flatten()[0].item() == i + 1
        else:
            assert isinstance(new, _nvfp4.NVFP4SwiGLU)
            assert new.gate_proj.global_scale.item() == i + 1
