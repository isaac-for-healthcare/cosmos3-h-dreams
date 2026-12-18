# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify sharded generator MLP overlays against their original BF16 checkpoint."""

from concurrent.futures import ThreadPoolExecutor

import hashlib
import json
from pathlib import Path

from cosmos3_h_dreams._runtime._spec import SPEC

PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_overlay(
    checkpoint: Path, overlay: Path, recipe: str, *, verified_source_sha256: str | None = None
) -> dict:
    """Check source identity, shard order and contents before model mutation."""
    manifest = json.loads((overlay / "manifest.json").read_text())
    if manifest.get("recipe") != recipe:
        raise ValueError(f"Expected weight overlay recipe {recipe}")
    if (
        not checkpoint.is_file()
        or checkpoint.stat().st_size != manifest["source_bytes"]
    ):
        raise ValueError(
            "Weight overlay requires its original single-file BF16 checkpoint"
        )
    if (verified_source_sha256 or _sha256(checkpoint)) != manifest["source_sha256"]:
        raise ValueError("Weight overlay source checkpoint checksum mismatch")
    shards = manifest["shards"]
    if not shards or [s["layer"] for s in shards] != list(range(len(shards))):
        raise ValueError("Invalid weight overlay layer list")
    for index, shard in enumerate(shards):
        if shard["file"] != f"layer-{index:03d}.safetensors":
            raise ValueError("Invalid weight overlay shard filename")
    # Hash independent files concurrently while retaining each digest check.
    with ThreadPoolExecutor(max_workers=4) as workers:
        hashes = workers.map(_sha256, (overlay / s["file"] for s in shards))
        for shard, digest in zip(shards, hashes, strict=True):
            if digest != shard["sha256"]:
                raise ValueError(f"Weight overlay shard checksum mismatch: {shard['file']}")
    return manifest


def mlp_precision(
    fp8_weights: str | Path | None, nvfp4_weights: str | Path | None, fp8_mlp_layers: int | None
) -> str:
    """Validate overlay selection and return the active generator MLP precision."""
    if fp8_mlp_layers is not None:
        layer_count = SPEC.llm.num_layers
        if type(fp8_mlp_layers) is not int or not 0 <= fp8_mlp_layers <= layer_count:
            raise ValueError(f"fp8_mlp_layers must be an integer between 0 and {layer_count}")
        if fp8_mlp_layers > 0 and fp8_weights is None:
            raise ValueError("This fp8_mlp_layers count requires fp8_weights")
        if fp8_mlp_layers < layer_count and nvfp4_weights is None:
            raise ValueError("This fp8_mlp_layers count requires nvfp4_weights")
        if fp8_mlp_layers == 0:
            return "NVFP4"
        if fp8_mlp_layers == layer_count:
            return "FP8"
        return f"First{fp8_mlp_layers}FP8"
    if fp8_weights is not None and nvfp4_weights is not None:
        raise ValueError("Choose only one precision overlay or set fp8_mlp_layers")
    if fp8_weights is not None:
        return "FP8"
    return "NVFP4" if nvfp4_weights is not None else "BF16"


def install_overlays(net, overlays, fp8_mlp_layers: int | None = None) -> dict:
    """Stage all selected shards before replacing the original generator MLPs."""
    mixed = len(overlays) == 2
    layer_count = len(net.layers)
    if fp8_mlp_layers is not None and layer_count != SPEC.llm.num_layers:
        raise ValueError(f"fp8_mlp_layers requires exactly {SPEC.llm.num_layers} generator layers")
    replacements = []
    reports = []
    for index, (backend, path, manifest) in enumerate(overlays):
        shards = manifest["shards"]
        if len(shards) != layer_count:
            raise ValueError("Weight overlay layer count does not match the model")
        start = fp8_mlp_layers if mixed and index == 1 else 0
        stop = fp8_mlp_layers if mixed and index == 0 else layer_count
        for i in range(start, stop):
            replacements.append(backend.load_mlp(net.layers[i].gen.mlp, path, shards[i]))
        reports.append({
            "recipe": manifest["recipe"],
            "mlps": stop - start,
            "linears": len(PROJECTIONS) * (stop - start),
            "source_sha256": manifest["source_sha256"],
            "manifest": str((path / "manifest.json").resolve()),
            "first_layer": start,
            "last_layer": stop - 1,
        })
    for layer, replacement in zip(net.layers, replacements, strict=True):
        layer.gen.mlp = replacement
    if mixed:
        return {
            "recipe": f"First{fp8_mlp_layers}FP8",
            "mlps": layer_count,
            "linears": len(PROJECTIONS) * layer_count,
            "overlays": reports,
        }
    return reports[0]
