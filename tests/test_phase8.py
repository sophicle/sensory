"""
Tests added in Phase 8: pre-experiment audit fixes.

T1: Config defaults fallback
T2: Round-trip naming consistency
T3: remove_outliers basic coverage
+ Additional regression tests for Phase 8 fixes.
"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _has_transformers():
    """Check if transformers is importable (not available in CPU test venv)."""
    try:
        import transformers  # noqa: F401

        return True
    except ImportError:
        return False


# =========================================================================
# T1: Config defaults fallback
# =========================================================================


class TestConfigDefaultsFallback:
    """Test that CLI scripts use YAML defaults when CLI args are omitted."""

    def test_load_config_defaults_valid(self, tmp_path):
        """load_config_defaults returns correct defaults section."""
        from src.utils.alignment_helpers import load_config_defaults

        config = tmp_path / "config.yaml"
        config.write_text(
            "defaults:\n"
            "  primary_k: 20\n"
            "  bootstrap_n: 500\n"
            "  bootstrap_ci: 0.90\n"
            "  outlier_q: 0.99\n"
        )
        result = load_config_defaults(str(config))
        assert result["primary_k"] == 20
        assert result["bootstrap_n"] == 500
        assert result["bootstrap_ci"] == 0.90
        assert result["outlier_q"] == 0.99

    def test_load_config_defaults_missing_file(self):
        """Returns empty dict for non-existent file."""
        from src.utils.alignment_helpers import load_config_defaults

        result = load_config_defaults("/nonexistent/path.yaml")
        assert result == {}

    def test_load_config_defaults_empty_yaml(self, tmp_path):
        """Returns empty dict for empty YAML file."""
        from src.utils.alignment_helpers import load_config_defaults

        config = tmp_path / "empty.yaml"
        config.write_text("")
        result = load_config_defaults(str(config))
        assert result == {}

    def test_load_config_defaults_no_defaults_section(self, tmp_path):
        """Returns empty dict if YAML has no 'defaults' key."""
        from src.utils.alignment_helpers import load_config_defaults

        config = tmp_path / "no_defaults.yaml"
        config.write_text("models:\n  - name: foo\n")
        result = load_config_defaults(str(config))
        assert result == {}

    def test_align_filtered_uses_yaml_defaults(self, tmp_path):
        """main() in run_align_filtered reads defaults from config when CLI args omitted."""
        import sys as _sys
        import pandas as pd
        from run_align_filtered import main

        # Create a custom config with non-default values
        config = tmp_path / "custom.yaml"
        config.write_text(
            "defaults:\n"
            "  primary_k: 3\n"
            "  bootstrap_n: 5\n"
            "  bootstrap_ci: 0.80\n"
            "  outlier_q: 0.99\n"
        )

        # Create minimal synthetic data
        torch.manual_seed(42)
        llm_dir = tmp_path / "llm" / "Qwen3_4B_tokens128_see_prompt"
        llm_dir.mkdir(parents=True)
        for i in range(15):
            torch.save(torch.randn(1, 2, 1, 32), llm_dir / f"s_{i}.pt")

        filt_dir = tmp_path / "filt" / "dinov2-base_original"
        filt_dir.mkdir(parents=True)
        for i in range(15):
            torch.save(torch.randn(1, 32), filt_dir / f"s_{i}.pt")

        output = tmp_path / "out" / "result.csv"

        args = [
            "run_align_filtered.py",
            "--config",
            str(config),
            "--llm_run_dir",
            str(tmp_path / "llm"),
            "--filtered_dir",
            str(tmp_path / "filt"),
            "--output",
            str(output),
            "--device",
            "cpu",
            # k, bootstrap_n, bootstrap_ci, outlier_q intentionally omitted
        ]

        original = _sys.argv
        try:
            _sys.argv = args
            main()
        finally:
            _sys.argv = original

        assert output.exists()
        df = pd.read_csv(output)
        # Verify the config defaults were used
        assert (df["k"] == 3).all()
        assert (df["bootstrap_n"] == 5).all()
        assert (df["bootstrap_ci"] == 0.80).all()
        assert (df["outlier_q"] == 0.99).all()


# =========================================================================
# T2: Round-trip naming consistency
# =========================================================================


class TestRoundTripNaming:
    """
    Test that get_output_dir() -> dirname -> parse_filtered_dirname() recovers
    the correct encoder and intervention.
    """

    CASES = [
        ("facebook/dinov2-base", "wit", "lowpass_0.10"),
        ("facebook/dinov2-base", "wit", "highpass_0.35"),
        ("facebook/dinov2-base", "wit", "magnitude_only"),
        ("facebook/dinov2-base", "wit", "phase_only"),
        ("facebook/dinov2-base", "wit", "phase_scrambled"),
        ("facebook/dinov2-base", "wit", "original"),
        ("facebook/dinov2-base", "wit", "blur_0.20"),
        ("facebook/dinov2-base", "wit", "shuffle"),
        ("beats/BEATs_iter3", "audiocaps", "lowpass_2000hz"),
        ("beats/BEATs_iter3", "audiocaps", "highpass_500hz"),
        ("beats/BEATs_iter3", "audiocaps", "magnitude_only"),
        ("beats/BEATs_iter3", "audiocaps", "phase_only"),
        ("beats/BEATs_iter3", "audiocaps", "time_reversed"),
        ("beats/BEATs_iter3", "audiocaps", "original"),
        ("facebook/dinov2-base", "audiocaps", "spectrogram"),
        ("facebook/dinov2-base", "audiocaps", "spectrogram_lowpass_2000hz"),
    ]

    @pytest.mark.parametrize("model,dataset,intervention", CASES)
    def test_round_trip(self, model, dataset, intervention):
        from run_embed_filtered import get_output_dir
        from src.utils.alignment_helpers import parse_filtered_dirname

        out_dir = get_output_dir(dataset, model, intervention)
        dirname = out_dir.name  # e.g. "dinov2-base_lowpass_0.10"

        enc, itype, iparam = parse_filtered_dirname(dirname)

        # The encoder should match the model short name
        model_short = model.split("/")[-1]
        assert enc == model_short, f"Encoder mismatch: {enc} != {model_short}"

        # Reconstruct the intervention string from parsed parts
        if iparam:
            reconstructed = f"{itype}_{iparam}"
        else:
            reconstructed = itype
        assert reconstructed == intervention, (
            f"Intervention mismatch: {reconstructed} != {intervention}"
        )


# =========================================================================
# T3: remove_outliers basic coverage
# =========================================================================


class TestRemoveOutliers:
    """Test remove_outliers() from src/utils/metrics.py."""

    def test_identity_at_q1(self):
        """q=1.0 should return the tensor unchanged."""
        from src.utils.metrics import remove_outliers

        x = torch.randn(20, 32)
        result = remove_outliers(x, q=1)
        assert torch.allclose(result, x)

    def test_clamping_reduces_range(self):
        """q < 1 should clamp extreme values."""
        from src.utils.metrics import remove_outliers

        torch.manual_seed(0)
        x = torch.randn(100, 64)
        original_max = x.abs().max().item()

        result = remove_outliers(x, q=0.90)
        clamped_max = result.abs().max().item()
        assert clamped_max <= original_max

    def test_output_shape_unchanged(self):
        """Output shape should match input shape."""
        from src.utils.metrics import remove_outliers

        x = torch.randn(50, 16)
        result = remove_outliers(x, q=0.95)
        assert result.shape == x.shape

    def test_exact_mode(self):
        """exact=True should also work without error."""
        from src.utils.metrics import remove_outliers

        x = torch.randn(30, 8)
        result = remove_outliers(x, q=0.95, exact=True)
        assert result.shape == x.shape

    def test_near_zero_q_clamps_heavily(self):
        """Very small q should clamp everything near zero."""
        from src.utils.metrics import remove_outliers

        torch.manual_seed(42)
        x = torch.randn(50, 32) * 10
        result = remove_outliers(x, q=0.01)
        # With q=0.01, we take a very low quantile as threshold
        # Result should have a much smaller range than original
        assert result.abs().max().item() < x.abs().max().item()


# =========================================================================
# Regression tests for Phase 8 fixes
# =========================================================================


class TestAlignmentHelpersImport:
    """Verify that alignment_helpers module exports all expected symbols."""

    def test_all_exports(self):
        from src.utils.alignment_helpers import (
            load_config_defaults,
            KNOWN_ENCODERS,
            parse_llm_dirname,
            parse_filtered_dirname,
            infer_dataset,
            infer_modality,
            process_sensory_embeddings,
            process_llm_embeddings,
        )

        # Just verify they're all callable / accessible
        assert callable(load_config_defaults)
        assert isinstance(KNOWN_ENCODERS, list)
        assert callable(parse_llm_dirname)
        assert callable(parse_filtered_dirname)
        assert callable(infer_dataset)
        assert callable(infer_modality)
        assert callable(process_sensory_embeddings)
        assert callable(process_llm_embeddings)

    def test_backward_compat_from_run_align_filtered(self):
        """Tests can still import from run_align_filtered."""
        from run_align_filtered import (
            parse_llm_dirname,
            parse_filtered_dirname,
            infer_dataset,
            infer_modality,
            process_sensory_embeddings,
            process_llm_embeddings,
        )

        assert callable(parse_llm_dirname)


class TestTriangleRestrictKeys:
    """Test that align_pair supports restrict_keys parameter."""

    def test_restrict_keys_limits_samples(self):
        import run_align_triangle as rat

        # Create 30 sample dicts
        dict_a = {f"s_{i}": torch.randn(32) for i in range(30)}
        dict_b = {f"s_{i}": torch.randn(32) for i in range(30)}

        # Without restrict: uses all 30
        rows_full = rat.align_pair(dict_a, dict_b, "test", k=3, bootstrap_n=10)
        assert rows_full[0]["n_samples"] == 30

        # With restrict: uses only 20
        restrict = {f"s_{i}" for i in range(20)}
        rows_restricted = rat.align_pair(
            dict_a, dict_b, "test", k=3, bootstrap_n=10, restrict_keys=restrict
        )
        assert rows_restricted[0]["n_samples"] == 20


class TestLoadersDeviceParam:
    """Test that load_model accepts device parameter (no actual loading)."""

    @pytest.mark.skipif(
        not _has_transformers(),
        reason="transformers not installed in test venv",
    )
    def test_signature_accepts_device(self):
        import inspect
        from src.models.loaders import load_model

        sig = inspect.signature(load_model)
        assert "device" in sig.parameters

    @pytest.mark.skipif(
        not _has_transformers(),
        reason="transformers not installed in test venv",
    )
    def test_device_default_is_none(self):
        import inspect
        from src.models.loaders import load_model

        sig = inspect.signature(load_model)
        assert sig.parameters["device"].default is None


class TestAlignDeviceParam:
    """Test that prepare_features accepts device parameter."""

    def test_prepare_features_cpu(self):
        from src.utils.align import prepare_features

        x = torch.randn(10, 16)
        result = prepare_features(x, device="cpu")
        assert result.device.type == "cpu"

    def test_prepare_features_default(self):
        from src.utils.align import prepare_features

        x = torch.randn(10, 16)
        result = prepare_features(x)
        # Should work without specifying device
        assert result.shape == x.shape


class TestExperimentsPipelineCommands:
    """Test run_experiments.py build_commands changes."""

    def _make_args(self, **kwargs):
        defaults = {
            "dry_run": False,
            "skip_embed": False,
            "skip_align": False,
            "skip_baseline": False,
            "skip_figures": False,
            "skip_prereq_check": False,
        }
        defaults.update(kwargs)
        return type("Args", (), defaults)()

    def test_baseline_verification_present(self):
        import run_experiments

        args = self._make_args()
        commands = run_experiments.build_commands(args)
        names = [name for name, _ in commands]
        assert any("Baseline Alignment Verification" in n for n in names)

    def test_baseline_present_when_skip_align(self):
        """F1 fix: --skip_align no longer skips baseline verification."""
        import run_experiments

        args = self._make_args(skip_align=True)
        commands = run_experiments.build_commands(args)
        names = [name for name, _ in commands]
        # F1: Baseline should STILL be present when only skip_align is set
        assert any("Baseline Alignment Verification" in n for n in names)

    def test_baseline_skipped_when_skip_baseline(self):
        """F1 fix: --skip_baseline independently controls baseline verification."""
        import run_experiments

        args = self._make_args(skip_baseline=True)
        commands = run_experiments.build_commands(args)
        names = [name for name, _ in commands]
        assert not any("Baseline Alignment Verification" in n for n in names)

    def test_triangle_commands_have_unique_outputs(self):
        import run_experiments

        args = self._make_args()
        commands = run_experiments.build_commands(args)
        triangle_outputs = []
        for name, cmd in commands:
            if "Triangle" in name:
                # Extract --output value
                parts = cmd.split("--output ")
                if len(parts) > 1:
                    output = parts[1].split()[0]
                    triangle_outputs.append(output)
        # All triangle outputs should be unique (B6 fix)
        assert len(triangle_outputs) == len(set(triangle_outputs))

    def test_triangle_commands_include_filtered(self):
        import run_experiments

        args = self._make_args()
        commands = run_experiments.build_commands(args)
        for name, cmd in commands:
            if "Triangle" in name:
                assert "--include_filtered" in cmd
