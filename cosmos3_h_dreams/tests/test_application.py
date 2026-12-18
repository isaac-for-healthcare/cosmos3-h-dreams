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

"""CPU checks for Cosmos3-H-Dreams application configuration."""

import numpy as np
import pytest
from PIL import Image

from cosmos3_h_dreams import Cosmos3HDreamsApplication, Cosmos3HDreamsSession
from cosmos3_h_dreams.config import (
    COSMOS3_H_DREAMS_PRESETS,
    COSMOS3_H_DREAMS_PRESET_ALIASES,
    DEFAULT_HYBRID_FP8_MLP_LAYERS,
    Cosmos3HDreamsConfig,
)
from cosmos3_h_dreams.model import _resolution_geometry

pytestmark = pytest.mark.ci_cpu


def test_application_defaults_to_realtime_4step_and_degrades_on_cpu(tmp_path) -> None:
    frame = tmp_path / "frame.png"
    actions = tmp_path / "actions.npy"
    Image.new("RGB", (32, 32)).save(frame)
    np.save(actions, np.zeros((16, 28), dtype=np.float32))
    application = Cosmos3HDreamsApplication()

    application.init(
        [
            "--checkpoint",
            "/checkpoint",
            "--initial-frame",
            str(frame),
            "--actions",
            str(actions),
            "--prompt",
            "A robot folds a towel.",
            "--device",
            "cpu",
            "--height",
            "288",
            "--width",
            "512",
        ]
    )
    session = application.create_session()
    config = session.config

    assert isinstance(session, Cosmos3HDreamsSession)
    assert config.domain_id == 25
    assert config.fps == 10.0
    assert config.device == "cpu"
    assert (config.height, config.width) == (288, 512)
    assert (config.chunk_size, config.denoise_steps, config.decoder) == (2, 4, "taehv")
    assert config.cache_mode == "fademem"
    assert config.compile_denoise
    assert not config.cuda_graph_denoise
    assert not config.compile_cache_refresh
    assert not config.overlap_cache_update
    assert config.effective_attention_variant == "default"
    assert config.reuse_cache_rope and config.group_fademem_cache
    assert application.input_schema.modalities == ()


def test_resolution_geometry_matches_vae_and_patch_compression() -> None:
    assert _resolution_geometry(288, 512, patch=2) == ((18, 32), (9, 16))


def test_cuda_realtime_preset_enables_all_runtime_optimizations(tmp_path) -> None:
    frame = tmp_path / "frame.png"
    Image.new("RGB", (32, 32)).save(frame)
    application = Cosmos3HDreamsApplication()

    application.init(
        [
            "--checkpoint",
            "/checkpoint",
            "--initial-frame",
            str(frame),
            "--headset",
            "--device",
            "cuda:0",
        ]
    )

    config = application.create_session().config
    assert config.cache_mode == "fademem"
    assert config.fademem_merge_selection == "cosine"
    assert config.overlap_cache_update
    assert config.group_fademem_cache
    assert config.reuse_cache_rope
    assert config.compile_denoise
    assert config.compile_denoise_mode == "default"
    assert config.cuda_graph_denoise
    assert config.cuda_graph_warmup_iters == 2
    assert config.compile_cache_refresh
    assert config.effective_attention_variant in {"refresh-split-gqa", "refresh-split"}
    assert config.precision == "bf16"
    assert not config.fp8_attention_qo


def test_no_compile_denoise_disables_graphs_and_split_refresh_cleanly(tmp_path) -> None:
    frame = tmp_path / "frame.png"
    Image.new("RGB", (32, 32)).save(frame)
    application = Cosmos3HDreamsApplication()

    application.init(
        [
            "--config",
            "realtime-4step",
            "--checkpoint",
            "/checkpoint",
            "--initial-frame",
            str(frame),
            "--headset",
            "--no-compile-denoise",
        ]
    )

    config = application.create_session().config
    assert config.cache_mode == "fademem"
    assert not config.compile_denoise
    assert not config.cuda_graph_denoise
    assert not config.compile_cache_refresh
    assert config.effective_attention_variant == "default"
    assert config.overlap_cache_update


def test_named_config_and_legacy_alias_resolve_before_explicit_overrides(tmp_path) -> None:
    frame = tmp_path / "frame.png"
    actions = tmp_path / "actions.npy"
    Image.new("RGB", (32, 32)).save(frame)
    np.save(actions, np.zeros((16, 28), dtype=np.float32))

    for preset_name in ("offline-hq", "wan-wan-chunk4-block-compile"):
        application = Cosmos3HDreamsApplication()
        application.init(
            [
                "--chunk-size",
                "2",
                "--config",
                preset_name,
                "--checkpoint",
                "/checkpoint",
                "--initial-frame",
                str(frame),
                "--actions",
                str(actions),
                "--denoise-steps",
                "2",
                "--decoder",
                "taehv",
                "--window-frames",
                "8",
                "--no-profile",
            ]
        )
        config = application.create_session().config
        assert (config.domain_id, config.fps, config.height, config.width) == (
            25,
            10.0,
            480,
            832,
        )
        assert (config.chunk_size, config.denoise_steps) == (2, 2)
        assert config.decoder == "taehv"
        assert config.cache_mode == "block"
        assert config.window_frames == 8
        assert config.compile_denoise and config.cuda_graph_denoise
        assert config.overlap_cache_update
        assert not config.profile


def test_debug_preset_uses_eager_cat_cache(tmp_path) -> None:
    frame = tmp_path / "frame.png"
    Image.new("RGB", (32, 32)).save(frame)
    for preset_name in ("debug", "base"):
        application = Cosmos3HDreamsApplication()
        application.init(
            [
                "--config",
                preset_name,
                "--checkpoint",
                "/checkpoint",
                "--initial-frame",
                str(frame),
                "--headset",
            ]
        )
        config = application.create_session().config
        assert config.cache_mode == "cat"
        assert config.decoder == "wan"
        assert config.chunk_size == 4
        assert not config.compile_denoise
        assert not config.cuda_graph_denoise
        assert not config.overlap_cache_update
        assert not config.group_fademem_cache
        assert not config.reuse_cache_rope


def test_precision_flag_and_quantized_presets_assert_required_overlays(tmp_path) -> None:
    frame = tmp_path / "frame.png"
    Image.new("RGB", (32, 32)).save(frame)
    fp8_dir = tmp_path / "fp8"
    nvfp4_dir = tmp_path / "nvfp4"
    fp8_dir.mkdir()
    nvfp4_dir.mkdir()

    base_args = [
        "--checkpoint",
        "/checkpoint",
        "--initial-frame",
        str(frame),
        "--headset",
    ]

    # FP8 preset + overlay
    app = Cosmos3HDreamsApplication()
    app.init([*base_args, "--config", "realtime-4step-fp8", "--fp8-weights", str(fp8_dir)])
    cfg = app.create_session().config
    assert cfg.precision == "fp8"
    assert cfg.active_fp8_weights == fp8_dir
    assert cfg.active_nvfp4_weights is None
    assert cfg.active_fp8_mlp_layers is None
    assert cfg.fp8_attention_qo

    # NVFP4 preset + overlay
    app = Cosmos3HDreamsApplication()
    app.init([*base_args, "--config", "realtime-4step-nvfp4", "--nvfp4-weights", str(nvfp4_dir)])
    cfg = app.create_session().config
    assert cfg.precision == "nvfp4"
    assert cfg.active_fp8_weights is None
    assert cfg.active_nvfp4_weights == nvfp4_dir
    assert cfg.fp8_attention_qo

    # Hybrid preset defaults fp8_mlp_layers to 12 and allows override
    app = Cosmos3HDreamsApplication()
    app.init([
        *base_args,
        "--config",
        "realtime-4step-hybrid",
        "--fp8-weights",
        str(fp8_dir),
        "--nvfp4-weights",
        str(nvfp4_dir),
    ])
    cfg = app.create_session().config
    assert cfg.precision == "hybrid"
    assert cfg.active_fp8_mlp_layers == DEFAULT_HYBRID_FP8_MLP_LAYERS
    assert cfg.fp8_attention_qo

    app = Cosmos3HDreamsApplication()
    app.init([
        *base_args,
        "--precision",
        "hybrid",
        "--fp8-weights",
        str(fp8_dir),
        "--nvfp4-weights",
        str(nvfp4_dir),
        "--fp8-mlp-layers",
        "8",
    ])
    assert app.create_session().config.active_fp8_mlp_layers == 8

    # Missing required overlay paths fail fast
    with pytest.raises(ValueError, match="requires --fp8-weights"):
        Cosmos3HDreamsApplication().init([*base_args, "--precision", "fp8"])
    with pytest.raises(ValueError, match="requires --nvfp4-weights"):
        Cosmos3HDreamsApplication().init([*base_args, "--precision", "nvfp4"])
    with pytest.raises(ValueError, match="requires --nvfp4-weights"):
        Cosmos3HDreamsApplication().init([
            *base_args,
            "--precision",
            "hybrid",
            "--fp8-weights",
            str(fp8_dir),
        ])
    with pytest.raises(FileNotFoundError, match="fp8_weights directory does not exist"):
        Cosmos3HDreamsApplication().init([
            *base_args,
            "--precision",
            "fp8",
            "--fp8-weights",
            str(tmp_path / "missing-fp8"),
        ])
    with pytest.raises(ValueError, match="requires a CUDA device"):
        Cosmos3HDreamsApplication().init([
            *base_args,
            "--device",
            "cpu",
            "--precision",
            "fp8",
            "--fp8-weights",
            str(fp8_dir),
        ])
    # Passing overlay path on CLI without selecting a quantized precision errors clearly
    with pytest.raises(SystemExit) as error:
        Cosmos3HDreamsApplication().init([*base_args, "--fp8-weights", str(fp8_dir)])
    assert error.value.code == 2


def test_without_config_keeps_required_inputs_explicit(tmp_path) -> None:
    frame = tmp_path / "frame.png"
    Image.new("RGB", (32, 32)).save(frame)

    with pytest.raises(SystemExit):
        Cosmos3HDreamsApplication().init(["--initial-frame", str(frame), "--headset"])


def test_named_config_supplies_checkpoint_and_initial_frame(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = tmp_path / "frame.png"
    Image.new("RGB", (32, 32)).save(frame)
    monkeypatch.setitem(COSMOS3_H_DREAMS_PRESETS["debug"], "checkpoint", "/checkpoint")
    monkeypatch.setitem(COSMOS3_H_DREAMS_PRESETS["debug"], "initial_frame", frame)
    application = Cosmos3HDreamsApplication()

    application.init(["--config", "debug", "--headset"])

    config = application.create_session().config
    assert config.checkpoint == "/checkpoint"
    assert config.initial_frame == frame


def test_named_config_rejects_misspelled_option(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(COSMOS3_H_DREAMS_PRESETS["debug"], "chonk_size", 4)

    with pytest.raises(SystemExit) as error:
        Cosmos3HDreamsApplication().init(["--config", "debug", "--headset"])
    assert error.value.code == 2


def test_invalid_attention_variant_is_rejected_even_on_cpu(tmp_path) -> None:
    frame = tmp_path / "frame.png"
    Image.new("RGB", (32, 32)).save(frame)
    with pytest.raises(ValueError, match="attention_variant"):
        Cosmos3HDreamsConfig(
            checkpoint="/checkpoint",
            initial_frame=frame,
            device="cpu",
            cache_mode="fademem",
            compile_denoise=False,
            attention_variant="refresh-split-typo",
        )


def test_builtin_presets_and_aliases_require_explicit_assets() -> None:
    assert COSMOS3_H_DREAMS_PRESETS
    assert COSMOS3_H_DREAMS_PRESET_ALIASES
    for preset in (
        *COSMOS3_H_DREAMS_PRESETS.values(),
        *COSMOS3_H_DREAMS_PRESET_ALIASES.values(),
    ):
        assert "checkpoint" not in preset and "initial_frame" not in preset


@pytest.mark.parametrize(
    "removed_flag",
    [
        ["--keyboard"],
        ["--encoder", "wan"],
        ["--headset-transport", "webxr"],
        ["--headset-manual-xr"],
        ["--headset-port", "8444"],
        ["--headset-jaw-open", "1.0"],
        ["--cache-mode", "block"],
        ["--fademem-slots", "12"],
        ["--fademem-beta", "0.3"],
        ["--fademem-merge-selection", "cosine"],
        ["--attention-variant", "cudnn"],
        ["--compile-cache-refresh"],
        ["--compile-denoise-mode", "default"],
        ["--cuda-graph-denoise"],
        ["--cuda-graph-warmup-iters", "2"],
        ["--overlap-cache-update"],
        ["--group-fademem-cache"],
        ["--reuse-cache-rope"],
        ["--fp8-attention-qo"],
        ["--no-fp8-weights"],
        ["--no-nvfp4-weights"],
    ],
)
def test_application_rejects_removed_cli_options(tmp_path, capsys, removed_flag) -> None:
    frame = tmp_path / "frame.png"
    Image.new("RGB", (32, 32)).save(frame)
    with pytest.raises(SystemExit) as error:
        Cosmos3HDreamsApplication().init(
            [
                "--checkpoint",
                "/checkpoint",
                "--initial-frame",
                str(frame),
                "--headset",
                *removed_flag,
            ]
        )
    assert error.value.code == 2
    assert "unrecognized arguments:" in capsys.readouterr().err
