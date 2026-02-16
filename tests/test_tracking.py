"""
Tests for src/tracking/ module — experiment context, artifact saving, checksums.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.tracking.context import (
    RunContext,
    _get_git_hash,
    _is_git_dirty,
    _make_serializable,
)
from src.tracking.artifacts import (
    ArtifactSaver,
    _tensor_to_uint8,
    _compute_magnitude_spectrum,
    _compute_phase_map,
    _compute_audio_stft_magnitude,
)
from src.tracking.checksums import compute_file_hash, log_model_info, log_dataset_info


# ---------------------------------------------------------------------------
# RunContext tests
# ---------------------------------------------------------------------------


class TestRunContext:
    def test_capture_returns_self(self, tmp_path):
        ctx = RunContext(tmp_path / "out")
        result = ctx.capture()
        assert result is ctx

    def test_metadata_has_required_keys(self, tmp_path):
        ctx = RunContext(tmp_path / "out").capture()
        for key in [
            "timestamp",
            "git_hash",
            "python_version",
            "torch_version",
            "numpy_version",
            "platform",
            "hostname",
            "cwd",
            "seeds",
        ]:
            assert key in ctx.metadata, f"Missing key: {key}"

    def test_save_creates_json(self, tmp_path):
        ctx = RunContext(tmp_path / "out").capture()
        path = ctx.save()
        assert path.exists()
        assert path.name == "run_metadata.json"

        data = json.loads(path.read_text())
        assert "timestamp" in data
        assert "git_hash" in data

    def test_cli_args_dict(self, tmp_path):
        args = {"model": "dinov2", "dataset": "wit", "k": 10}
        ctx = RunContext(tmp_path / "out", cli_args=args).capture()
        assert ctx.metadata["cli_args"]["model"] == "dinov2"
        assert ctx.metadata["cli_args"]["k"] == 10

    def test_cli_args_namespace(self, tmp_path):
        import argparse

        args = argparse.Namespace(model="beats", dataset="audiocaps")
        ctx = RunContext(tmp_path / "out", cli_args=args).capture()
        assert ctx.metadata["cli_args"]["model"] == "beats"

    def test_add_extra_metadata(self, tmp_path):
        ctx = RunContext(tmp_path / "out").capture()
        ctx.add("n_processed", 100)
        ctx.add("custom_key", [1, 2, 3])
        ctx.save()

        data = json.loads((tmp_path / "out" / "run_metadata.json").read_text())
        assert data["n_processed"] == 100
        assert data["custom_key"] == [1, 2, 3]

    def test_seeds_recorded(self, tmp_path):
        ctx = RunContext(tmp_path / "out", seeds={"torch": 99, "numpy": 99}).capture()
        assert ctx.metadata["seeds"]["torch"] == 99

    def test_config_loading(self, tmp_path):
        config_path = tmp_path / "config.yaml"
        config_path.write_text("key: value\nlist:\n  - a\n  - b\n")
        ctx = RunContext(tmp_path / "out", config_path=config_path).capture()
        assert ctx.metadata["config"]["key"] == "value"
        assert ctx.metadata["config"]["list"] == ["a", "b"]

    def test_to_dict(self, tmp_path):
        ctx = RunContext(tmp_path / "out").capture()
        d = ctx.to_dict()
        assert isinstance(d, dict)
        assert "timestamp" in d


class TestMakeSerializable:
    def test_path_to_string(self):
        assert _make_serializable(Path("/foo/bar")) == "/foo/bar"

    def test_nested_paths(self):
        result = _make_serializable({"a": Path("/x"), "b": [Path("/y")]})
        assert result["a"] == "/x"
        assert result["b"] == ["/y"]

    def test_primitives_unchanged(self):
        assert _make_serializable(42) == 42
        assert _make_serializable("hello") == "hello"
        assert _make_serializable(3.14) == 3.14


class TestGitHelpers:
    def test_git_hash_returns_string(self):
        result = _get_git_hash()
        assert isinstance(result, str)
        # In a git repo, should be a hex string
        if result != "unknown":
            assert len(result) == 40

    def test_git_dirty_returns_bool_or_none(self):
        result = _is_git_dirty()
        assert result is None or isinstance(result, bool)


# ---------------------------------------------------------------------------
# ArtifactSaver tests
# ---------------------------------------------------------------------------


class TestArtifactSaver:
    def test_setup_creates_dirs(self, tmp_path):
        saver = ArtifactSaver(tmp_path / "run", save_inputs=True, save_freq_viz=True)
        saver.setup()
        assert (tmp_path / "run" / "inputs" / "original").is_dir()
        assert (tmp_path / "run" / "inputs" / "filtered").is_dir()
        assert (tmp_path / "run" / "freq_viz" / "magnitude").is_dir()
        assert (tmp_path / "run" / "freq_viz" / "phase").is_dir()
        assert (tmp_path / "run" / "freq_viz" / "comparison").is_dir()

    def test_save_image_rgb(self, tmp_path):
        saver = ArtifactSaver(tmp_path / "run").setup()
        tensor = torch.rand(3, 64, 64)
        path = saver.save_image(tensor, "test_img", subdir="inputs/filtered")
        assert path is not None
        assert path.exists()
        assert path.suffix == ".png"

    def test_save_image_grayscale(self, tmp_path):
        saver = ArtifactSaver(tmp_path / "run").setup()
        tensor = torch.rand(1, 64, 64)
        path = saver.save_image(tensor, "test_gray", subdir="inputs/filtered")
        assert path is not None
        assert path.exists()

    def test_save_image_2d(self, tmp_path):
        saver = ArtifactSaver(tmp_path / "run").setup()
        tensor = torch.rand(64, 64)
        path = saver.save_image(tensor, "test_2d", subdir="inputs/filtered")
        assert path is not None
        assert path.exists()

    def test_save_image_disabled(self, tmp_path):
        saver = ArtifactSaver(tmp_path / "run", save_inputs=False).setup()
        tensor = torch.rand(3, 64, 64)
        path = saver.save_image(tensor, "test", subdir="inputs/filtered")
        assert path is None

    def test_save_audio(self, tmp_path):
        saver = ArtifactSaver(tmp_path / "run").setup()
        waveform = torch.randn(16000)
        path = saver.save_audio(waveform, sr=16000, filename="test_audio")
        assert path is not None
        assert path.exists()
        assert path.suffix == ".wav"

    def test_save_freq_magnitude(self, tmp_path):
        saver = ArtifactSaver(tmp_path / "run", max_viz_samples=-1).setup()
        tensor = torch.rand(3, 64, 64)
        path = saver.save_freq_magnitude(tensor, "test_mag")
        assert path is not None
        assert path.exists()

    def test_save_freq_phase(self, tmp_path):
        saver = ArtifactSaver(tmp_path / "run", max_viz_samples=-1).setup()
        tensor = torch.rand(3, 64, 64)
        path = saver.save_freq_phase(tensor, "test_phase")
        assert path is not None
        assert path.exists()

    def test_save_comparison(self, tmp_path):
        saver = ArtifactSaver(tmp_path / "run", max_viz_samples=-1).setup()
        orig = torch.rand(3, 64, 64)
        filt = torch.rand(3, 64, 64)
        path = saver.save_comparison(orig, filt, "test_comp")
        assert path is not None
        assert path.exists()

    def test_save_audio_stft(self, tmp_path):
        saver = ArtifactSaver(tmp_path / "run", max_viz_samples=-1).setup()
        waveform = torch.randn(16000)
        path = saver.save_audio_stft_magnitude(waveform, sr=16000, filename="test_stft")
        assert path is not None
        assert path.exists()

    def test_max_viz_samples_limit(self, tmp_path):
        saver = ArtifactSaver(tmp_path / "run", max_viz_samples=2).setup()
        tensor = torch.rand(3, 32, 32)
        # Save 3 comparisons — only first 2 should succeed
        p1 = saver.save_comparison(tensor, tensor, "c1")
        p2 = saver.save_comparison(tensor, tensor, "c2")
        p3 = saver.save_comparison(tensor, tensor, "c3")
        assert p1 is not None
        assert p2 is not None
        assert p3 is None  # over limit


class TestManifest:
    def test_record_and_save(self, tmp_path):
        saver = ArtifactSaver(tmp_path / "run").setup()
        saver.record_sample("sample_0", status="ok")
        saver.record_sample("sample_1", status="error", error_msg="OOM")
        saver.record_sample("sample_2", status="skipped")

        path = saver.save_manifest()
        assert path is not None
        assert path.exists()

        with open(path) as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(rows) == 3
        assert rows[0]["status"] == "ok"
        assert rows[1]["status"] == "error"
        assert rows[1]["error"] == "OOM"

    def test_run_summary(self, tmp_path):
        saver = ArtifactSaver(tmp_path / "run").setup()
        saver.record_sample("s0", "ok")
        saver.record_sample("s1", "ok")
        saver.record_sample("s2", "error", "failed")

        path = saver.save_run_summary(n_total=3, elapsed=10.0)
        assert path.exists()

        data = json.loads(path.read_text())
        assert data["n_total"] == 3
        assert data["n_processed"] == 2
        assert data["n_errors"] == 1
        assert data["elapsed_seconds"] == 10.0
        assert len(data["errors"]) == 1

    def test_error_log(self, tmp_path):
        saver = ArtifactSaver(tmp_path / "run").setup()
        saver.record_sample("s0", "error", "FileNotFoundError: ...")
        saver.record_sample("s1", "error", "RuntimeError: CUDA OOM")

        path = saver.save_error_log()
        assert path is not None
        assert path.exists()
        content = path.read_text()
        assert "FileNotFoundError" in content
        assert "CUDA OOM" in content

    def test_no_errors_no_log(self, tmp_path):
        saver = ArtifactSaver(tmp_path / "run").setup()
        saver.record_sample("s0", "ok")
        path = saver.save_error_log()
        assert path is None

    def test_empty_manifest_returns_none(self, tmp_path):
        saver = ArtifactSaver(tmp_path / "run").setup()
        path = saver.save_manifest()
        assert path is None


# ---------------------------------------------------------------------------
# Internal helpers tests
# ---------------------------------------------------------------------------


class TestTensorToUint8:
    def test_rgb_tensor(self):
        t = torch.rand(3, 32, 32)
        arr = _tensor_to_uint8(t)
        assert arr.dtype == np.uint8
        assert arr.shape == (32, 32, 3)

    def test_grayscale_tensor(self):
        t = torch.rand(1, 32, 32)
        arr = _tensor_to_uint8(t)
        assert arr.dtype == np.uint8
        assert arr.shape == (32, 32)

    def test_2d_tensor(self):
        t = torch.rand(32, 32)
        arr = _tensor_to_uint8(t)
        assert arr.shape == (32, 32)

    def test_range_0_255(self):
        t = torch.rand(3, 16, 16)
        arr = _tensor_to_uint8(t)
        assert arr.min() >= 0
        assert arr.max() <= 255

    def test_constant_tensor(self):
        t = torch.ones(3, 16, 16) * 0.5
        arr = _tensor_to_uint8(t)
        assert arr.dtype == np.uint8


class TestFreqHelpers:
    def test_magnitude_spectrum_shape(self):
        t = torch.rand(3, 64, 64)
        mag = _compute_magnitude_spectrum(t)
        assert mag.shape == (1, 64, 64)
        assert mag.min() >= 0

    def test_magnitude_spectrum_grayscale(self):
        t = torch.rand(1, 32, 32)
        mag = _compute_magnitude_spectrum(t)
        assert mag.shape == (1, 32, 32)

    def test_phase_map_shape(self):
        t = torch.rand(3, 64, 64)
        phase = _compute_phase_map(t)
        assert phase.shape == (1, 64, 64)

    def test_phase_map_range(self):
        t = torch.rand(3, 64, 64)
        phase = _compute_phase_map(t)
        assert phase.min() >= -0.01  # approximately [0, 1]
        assert phase.max() <= 1.01

    def test_audio_stft_shape(self):
        wav = torch.randn(16000)
        spec = _compute_audio_stft_magnitude(wav, n_fft=512)
        assert spec.ndim == 3
        assert spec.shape[0] == 1
        # freq bins = n_fft/2 + 1 = 257
        assert spec.shape[1] == 257


# ---------------------------------------------------------------------------
# Checksums tests
# ---------------------------------------------------------------------------


class TestChecksums:
    def test_file_hash(self, tmp_path):
        f = tmp_path / "test.bin"
        f.write_bytes(b"hello world")
        h = compute_file_hash(f)
        assert h is not None
        assert h.startswith("sha256:")
        assert len(h.split(":")[1]) == 64

    def test_file_hash_deterministic(self, tmp_path):
        f = tmp_path / "test.bin"
        f.write_bytes(b"deterministic content")
        h1 = compute_file_hash(f)
        h2 = compute_file_hash(f)
        assert h1 == h2

    def test_file_hash_nonexistent(self, tmp_path):
        h = compute_file_hash(tmp_path / "nonexistent.bin")
        assert h is None

    def test_file_hash_md5(self, tmp_path):
        f = tmp_path / "test.bin"
        f.write_bytes(b"hello")
        h = compute_file_hash(f, algorithm="md5")
        assert h.startswith("md5:")

    def test_log_model_info(self, tmp_path):
        # Use a simple nn.Module
        model = torch.nn.Linear(10, 5)
        path = log_model_info(model, "test_model", tmp_path / "out")
        assert path.exists()

        data = json.loads(path.read_text())
        assert data["model_name"] == "test_model"
        assert data["model_class"] == "Linear"
        assert data["total_parameters"] == 55  # 10*5 + 5

    def test_log_model_with_checkpoint(self, tmp_path):
        model = torch.nn.Linear(10, 5)
        ckpt = tmp_path / "model.pt"
        torch.save(model.state_dict(), ckpt)
        path = log_model_info(model, "test", tmp_path / "out", checkpoint_path=ckpt)

        data = json.loads(path.read_text())
        assert data["checkpoint_hash"] is not None
        assert data["checkpoint_hash"].startswith("sha256:")

    def test_log_dataset_info_directory(self, tmp_path):
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "a.wav").write_bytes(b"x" * 100)
        (data_dir / "b.wav").write_bytes(b"y" * 200)

        path = log_dataset_info(data_dir, tmp_path / "out", dataset_name="test")
        assert path.exists()

        data = json.loads(path.read_text())
        assert data["dataset_name"] == "test"
        assert data["n_files"] == 2
        assert data["total_size_bytes"] == 300

    def test_log_dataset_info_file(self, tmp_path):
        f = tmp_path / "test.csv"
        f.write_text("a,b\n1,2\n")
        path = log_dataset_info(f, tmp_path / "out", dataset_name="csv_data")

        data = json.loads(path.read_text())
        assert data["n_files"] == 1
        assert data["file_hash"] is not None
