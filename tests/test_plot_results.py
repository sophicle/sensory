"""
Tests for scripts/plot_results.py — visualization and analysis pipeline.

Uses synthetic DataFrames matching the CSV schema from run_align_filtered.py.
Verifies that plot functions produce output files without errors and that
summary statistics have correct structure.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure project root is on path so we can import the script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import plot_results


# ---------------------------------------------------------------------------
# Fixtures: synthetic alignment data
# ---------------------------------------------------------------------------


def _make_sweep_rows(
    modality,
    encoder,
    llm_model,
    prompt_type,
    direction,
    cutoffs,
    base_score=0.5,
    dataset="wit",
):
    """Generate synthetic alignment rows for a frequency sweep."""
    rows = []
    max_cutoff = max(cutoffs) if cutoffs else 1.0
    for cutoff in cutoffs:
        # Normalize so scores stay in [0, 1] even for Hz-scale cutoffs
        score = base_score + 0.1 * (cutoff / max_cutoff)  # monotonically increasing
        rows.append(
            {
                "llm_model": llm_model,
                "prompt_type": prompt_type,
                "dataset": dataset,
                "encoder": encoder,
                "modality": modality,
                "intervention_type": direction,
                "intervention_param": str(cutoff),
                "layer": "mean",
                "metric": "mutual_knn",
                "score": score,
                "ci_low": score - 0.02,
                "ci_high": score + 0.02,
                "bootstrap_std": 0.01,
                "n_samples": 100,
            }
        )
    return rows


def _make_condition_row(
    modality,
    encoder,
    llm_model,
    prompt_type,
    intervention_type,
    score,
    dataset="wit",
    param="",
):
    return {
        "llm_model": llm_model,
        "prompt_type": prompt_type,
        "dataset": dataset,
        "encoder": encoder,
        "modality": modality,
        "intervention_type": intervention_type,
        "intervention_param": param,
        "layer": "mean",
        "metric": "mutual_knn",
        "score": score,
        "ci_low": score - 0.02,
        "ci_high": score + 0.02,
        "bootstrap_std": 0.01,
        "n_samples": 100,
    }


@pytest.fixture
def synthetic_df():
    """A comprehensive synthetic DataFrame covering all plot functions."""
    rows = []

    # Vision lowpass sweep (normalized cutoffs)
    rows.extend(
        _make_sweep_rows(
            "vision",
            "dinov2-base",
            "qwen3_4b",
            "see_prompt",
            "lowpass",
            [0.05, 0.10, 0.20, 0.35, 0.50, 0.70],
            base_score=0.3,
            dataset="wit",
        )
    )

    # Vision highpass sweep
    rows.extend(
        _make_sweep_rows(
            "vision",
            "dinov2-base",
            "qwen3_4b",
            "see_prompt",
            "highpass",
            [0.05, 0.10, 0.20, 0.35, 0.50, 0.70],
            base_score=0.6,
            dataset="wit",
        )
    )

    # Audio lowpass sweep (Hz cutoffs)
    rows.extend(
        _make_sweep_rows(
            "audio",
            "BEATs_iter3",
            "qwen3_4b",
            "hear_prompt",
            "lowpass",
            [500, 1000, 2000, 4000, 8000],
            base_score=0.2,
            dataset="audiocaps",
        )
    )

    # Audio highpass sweep
    rows.extend(
        _make_sweep_rows(
            "audio",
            "BEATs_iter3",
            "qwen3_4b",
            "hear_prompt",
            "highpass",
            [500, 1000, 2000, 4000, 8000],
            base_score=0.4,
            dataset="audiocaps",
        )
    )

    # Original conditions
    rows.append(
        _make_condition_row(
            "vision",
            "dinov2-base",
            "qwen3_4b",
            "see_prompt",
            "original",
            0.55,
            dataset="wit",
        )
    )
    rows.append(
        _make_condition_row(
            "audio",
            "BEATs_iter3",
            "qwen3_4b",
            "hear_prompt",
            "original",
            0.40,
            dataset="audiocaps",
        )
    )

    # Phase / magnitude conditions
    for cond, score in [
        ("magnitude_only", 0.45),
        ("phase_only", 0.35),
        ("phase_scrambled", 0.20),
    ]:
        rows.append(
            _make_condition_row(
                "vision",
                "dinov2-base",
                "qwen3_4b",
                "see_prompt",
                cond,
                score,
                dataset="wit",
            )
        )

    for cond, score in [("magnitude_only", 0.38), ("phase_only", 0.30)]:
        rows.append(
            _make_condition_row(
                "audio",
                "BEATs_iter3",
                "qwen3_4b",
                "hear_prompt",
                cond,
                score,
                dataset="audiocaps",
            )
        )

    # Control conditions (blur, shuffle)
    rows.extend(
        _make_sweep_rows(
            "vision",
            "dinov2-base",
            "qwen3_4b",
            "see_prompt",
            "blur",
            [0.05, 0.10, 0.20, 0.35, 0.50, 0.70],
            base_score=0.32,
            dataset="wit",
        )
    )
    rows.append(
        _make_condition_row(
            "vision",
            "dinov2-base",
            "qwen3_4b",
            "see_prompt",
            "shuffle",
            0.18,
            dataset="wit",
        )
    )

    # Audio control: time-reversed
    rows.append(
        _make_condition_row(
            "audio",
            "BEATs_iter3",
            "qwen3_4b",
            "hear_prompt",
            "time_reversed",
            0.35,
            dataset="audiocaps",
        )
    )

    # Spectrogram conditions
    rows.append(
        _make_condition_row(
            "audio",
            "dinov2-base",
            "qwen3_4b",
            "hear_prompt",
            "spectrogram",
            0.33,
            dataset="audiocaps",
        )
    )

    return pd.DataFrame(rows)


@pytest.fixture
def triangle_df():
    """Synthetic triangle alignment data."""
    rows = []
    for pair, score in [
        ("beats_llm", 0.40),
        ("spectrogram_llm", 0.33),
        ("beats_spectrogram", 0.28),
    ]:
        rows.append(
            {
                "pair": pair,
                "metric": "mutual_knn",
                "score": score,
                "ci_low": score - 0.03,
                "ci_high": score + 0.03,
                "bootstrap_std": 0.015,
                "n_samples": 100,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Tests: parse_cutoff
# ---------------------------------------------------------------------------


class TestParseCutoff:
    def test_normalized(self):
        assert plot_results.parse_cutoff("0.10") == pytest.approx(0.10)

    def test_hz(self):
        assert plot_results.parse_cutoff("2000hz") == pytest.approx(2000.0)

    def test_plain_number(self):
        assert plot_results.parse_cutoff("4000") == pytest.approx(4000.0)

    def test_empty(self):
        assert math.isnan(plot_results.parse_cutoff(""))

    def test_nan(self):
        assert math.isnan(plot_results.parse_cutoff(float("nan")))

    def test_none(self):
        assert math.isnan(plot_results.parse_cutoff(None))

    def test_invalid(self):
        assert math.isnan(plot_results.parse_cutoff("abc"))


class TestIsHzScale:
    def test_hz_values(self):
        assert plot_results.is_hz_scale([500.0, 1000.0, 2000.0]) is True

    def test_normalized_values(self):
        assert plot_results.is_hz_scale([0.05, 0.10, 0.20]) is False

    def test_empty(self):
        assert plot_results.is_hz_scale([]) is False

    def test_nan_only(self):
        assert plot_results.is_hz_scale([float("nan")]) is False


# ---------------------------------------------------------------------------
# Tests: load_results
# ---------------------------------------------------------------------------


class TestLoadResults:
    def test_load_single_csv(self, synthetic_df, tmp_path):
        csv_path = tmp_path / "alignment_filtered.csv"
        synthetic_df.to_csv(csv_path, index=False)

        loaded = plot_results.load_results(csv_path)
        assert len(loaded) == len(synthetic_df)

    def test_load_directory(self, synthetic_df, tmp_path):
        # Write two CSV files
        df1 = synthetic_df.iloc[: len(synthetic_df) // 2]
        df2 = synthetic_df.iloc[len(synthetic_df) // 2 :]
        (tmp_path / "alignment_vision.csv").write_text(df1.to_csv(index=False))
        (tmp_path / "alignment_audio.csv").write_text(df2.to_csv(index=False))

        loaded = plot_results.load_results(tmp_path)
        assert len(loaded) == len(synthetic_df)

    def test_missing_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            plot_results.load_results(tmp_path / "nonexistent.csv")

    def test_empty_dir_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            plot_results.load_results(tmp_path)


# ---------------------------------------------------------------------------
# Tests: Plot functions (smoke tests — verify files are created)
# ---------------------------------------------------------------------------


class TestPlotFrequencyCurves:
    def test_lowpass_creates_files(self, synthetic_df, tmp_path):
        result = plot_results.plot_frequency_curves(synthetic_df, tmp_path, "lowpass")
        assert result is not None
        assert result.exists()
        assert (tmp_path / "frequency_curves_lowpass.png").exists()

    def test_highpass_creates_files(self, synthetic_df, tmp_path):
        result = plot_results.plot_frequency_curves(synthetic_df, tmp_path, "highpass")
        assert result is not None
        assert result.exists()

    def test_empty_df_returns_none(self, tmp_path):
        empty = pd.DataFrame(
            columns=[
                "metric",
                "layer",
                "intervention_type",
                "intervention_param",
                "modality",
                "llm_model",
                "score",
                "ci_low",
                "ci_high",
            ]
        )
        result = plot_results.plot_frequency_curves(empty, tmp_path, "lowpass")
        assert result is None

    def test_pdf_nonzero_size(self, synthetic_df, tmp_path):
        plot_results.plot_frequency_curves(synthetic_df, tmp_path, "lowpass")
        pdf = tmp_path / "frequency_curves_lowpass.pdf"
        assert pdf.stat().st_size > 100  # Non-trivial file


class TestPlotGapDecomposition:
    def test_creates_files(self, synthetic_df, tmp_path):
        result = plot_results.plot_gap_decomposition(synthetic_df, tmp_path)
        assert result is not None
        assert result.exists()
        assert (tmp_path / "gap_decomposition.png").exists()

    def test_single_modality_returns_none(self, tmp_path):
        """Gap decomposition needs both vision and audio."""
        rows = _make_sweep_rows(
            "vision",
            "dinov2-base",
            "qwen3_4b",
            "see_prompt",
            "lowpass",
            [0.05, 0.10, 0.20],
        )
        df = pd.DataFrame(rows)
        result = plot_results.plot_gap_decomposition(df, tmp_path)
        # With only vision data, no gap can be computed — function should
        # handle it gracefully: return None or create a fallback figure.
        assert result is None or result.exists()


class TestPlotPhaseMagnitude:
    def test_creates_files(self, synthetic_df, tmp_path):
        result = plot_results.plot_phase_magnitude(synthetic_df, tmp_path)
        assert result is not None
        assert result.exists()

    def test_empty_returns_none(self, tmp_path):
        empty = pd.DataFrame(
            columns=[
                "metric",
                "layer",
                "intervention_type",
                "modality",
                "llm_model",
                "score",
                "ci_low",
                "ci_high",
            ]
        )
        result = plot_results.plot_phase_magnitude(empty, tmp_path)
        assert result is None


class TestPlotSpectrogramTriangle:
    def test_with_triangle_data(self, synthetic_df, triangle_df, tmp_path):
        result = plot_results.plot_spectrogram_triangle(
            synthetic_df, tmp_path, triangle_df
        )
        assert result is not None
        assert result.exists()

    def test_fallback_without_triangle(self, synthetic_df, tmp_path):
        result = plot_results.plot_spectrogram_triangle(
            synthetic_df, tmp_path, triangle_df=None
        )
        # Should still produce output (fallback bar chart) or None
        assert result is None or result.exists()

    def test_empty_triangle_uses_fallback(self, synthetic_df, tmp_path):
        """With empty triangle DF, falls back to main df spectrogram data."""
        empty_tri = pd.DataFrame(
            columns=["pair", "metric", "score", "ci_low", "ci_high"]
        )
        result = plot_results.plot_spectrogram_triangle(
            synthetic_df, tmp_path, empty_tri
        )
        # Fallback should still produce a figure since synthetic_df has spectrogram rows
        assert result is not None
        assert result.exists()


class TestPlotControls:
    def test_creates_files(self, synthetic_df, tmp_path):
        result = plot_results.plot_controls(synthetic_df, tmp_path)
        assert result is not None
        assert result.exists()
        assert (tmp_path / "controls.png").exists()

    def test_audio_only_produces_output(self, tmp_path):
        """With only audio data, should still produce a figure."""
        rows = [
            _make_condition_row(
                "audio",
                "BEATs_iter3",
                "qwen3_4b",
                "hear_prompt",
                "original",
                0.40,
                dataset="audiocaps",
            ),
            _make_condition_row(
                "audio",
                "BEATs_iter3",
                "qwen3_4b",
                "hear_prompt",
                "time_reversed",
                0.35,
                dataset="audiocaps",
            ),
        ]
        rows.extend(
            _make_sweep_rows(
                "audio",
                "BEATs_iter3",
                "qwen3_4b",
                "hear_prompt",
                "lowpass",
                [500, 1000, 2000, 4000, 8000],
                base_score=0.2,
                dataset="audiocaps",
            )
        )
        df = pd.DataFrame(rows)
        result = plot_results.plot_controls(df, tmp_path)
        assert result is not None

    def test_no_data_returns_none(self, tmp_path):
        """With no relevant data, should return None."""
        rows = [
            _make_condition_row(
                "audio",
                "BEATs_iter3",
                "qwen3_4b",
                "hear_prompt",
                "magnitude_only",
                0.4,
                dataset="audiocaps",
            )
        ]
        df = pd.DataFrame(rows)
        result = plot_results.plot_controls(df, tmp_path)
        assert result is None


# ---------------------------------------------------------------------------
# Tests: Summary statistics
# ---------------------------------------------------------------------------


class TestComputeSummaryStatistics:
    def test_output_structure(self, synthetic_df, tmp_path):
        out_path = tmp_path / "summary.csv"
        result = plot_results.compute_summary_statistics(synthetic_df, out_path)
        assert result is not None
        assert out_path.exists()

        expected_cols = [
            "modality",
            "llm_model",
            "prompt_type",
            "encoder",
            "original_score",
            "band_auc",
            "decay_slope",
        ]
        for col in expected_cols:
            assert col in result.columns, f"Missing column: {col}"

    def test_band_auc_positive(self, synthetic_df, tmp_path):
        out_path = tmp_path / "summary.csv"
        result = plot_results.compute_summary_statistics(synthetic_df, out_path)
        # Vision lowpass has monotonically increasing scores, AUC should be > 0
        vis_rows = result[result["modality"] == "vision"]
        if not vis_rows.empty:
            for _, row in vis_rows.iterrows():
                if not math.isnan(row["band_auc"]):
                    assert row["band_auc"] > 0

    def test_decay_slope_present(self, synthetic_df, tmp_path):
        out_path = tmp_path / "summary.csv"
        result = plot_results.compute_summary_statistics(synthetic_df, out_path)
        # Should have slope values for groups with sweep data
        has_slope = result[~result["decay_slope"].isna()]
        assert len(has_slope) > 0

    def test_r2_between_0_and_1(self, synthetic_df, tmp_path):
        out_path = tmp_path / "summary.csv"
        result = plot_results.compute_summary_statistics(synthetic_df, out_path)
        valid = result[~result["decay_r2"].isna()]
        for _, row in valid.iterrows():
            assert 0 <= row["decay_r2"] <= 1.0 + 1e-6

    def test_empty_returns_none(self, tmp_path):
        empty = pd.DataFrame(
            columns=[
                "metric",
                "layer",
                "intervention_type",
                "intervention_param",
                "modality",
                "llm_model",
                "prompt_type",
                "encoder",
                "score",
                "ci_low",
                "ci_high",
            ]
        )
        out_path = tmp_path / "summary.csv"
        result = plot_results.compute_summary_statistics(empty, out_path)
        assert result is None

    def test_original_score_populated(self, synthetic_df, tmp_path):
        out_path = tmp_path / "summary.csv"
        result = plot_results.compute_summary_statistics(synthetic_df, out_path)
        vis = result[result["modality"] == "vision"]
        if not vis.empty:
            assert vis.iloc[0]["original_score"] == pytest.approx(0.55, abs=0.01)

    def test_decay_slope_uses_log_cutoff(self, tmp_path):
        """F3: Verify regression is against log(cutoff), not linear cutoff."""
        # Create data with a known log-linear relationship:
        # score = 0.1 * log(cutoff) + 0.3
        cutoffs = [0.05, 0.10, 0.20, 0.35, 0.50, 0.70]
        known_slope = 0.1
        known_intercept = 0.3
        rows = []
        for cutoff in cutoffs:
            score = known_slope * np.log(cutoff) + known_intercept
            rows.append(
                {
                    "llm_model": "test_llm",
                    "prompt_type": "see_prompt",
                    "dataset": "wit",
                    "encoder": "dinov2-base",
                    "modality": "vision",
                    "intervention_type": "lowpass",
                    "intervention_param": str(cutoff),
                    "layer": "mean",
                    "metric": "mutual_knn",
                    "score": score,
                    "ci_low": score - 0.01,
                    "ci_high": score + 0.01,
                    "bootstrap_std": 0.005,
                    "n_samples": 100,
                }
            )
        # Add an original condition
        rows.append(
            {
                "llm_model": "test_llm",
                "prompt_type": "see_prompt",
                "dataset": "wit",
                "encoder": "dinov2-base",
                "modality": "vision",
                "intervention_type": "original",
                "intervention_param": "",
                "layer": "mean",
                "metric": "mutual_knn",
                "score": 0.5,
                "ci_low": 0.49,
                "ci_high": 0.51,
                "bootstrap_std": 0.005,
                "n_samples": 100,
            }
        )
        df = pd.DataFrame(rows)
        out_path = tmp_path / "summary_log_test.csv"
        result = plot_results.compute_summary_statistics(df, out_path)
        assert result is not None

        vis = result[result["modality"] == "vision"]
        assert not vis.empty
        computed_slope = vis.iloc[0]["decay_slope"]
        computed_r2 = vis.iloc[0]["decay_r2"]

        # If regression uses log(cutoff), slope should match known_slope exactly
        assert computed_slope == pytest.approx(known_slope, abs=0.001)
        assert computed_r2 == pytest.approx(1.0, abs=0.001)

    def test_band_auc_analytical(self, tmp_path):
        """GAP-3: Verify band-AUC against a known analytical integral.

        For a constant function f(x) = C over [a, b], the integral is C * (b - a).
        We use cutoffs [0.1, 0.2, 0.5, 1.0] with constant score = 0.4.
        Expected AUC = 0.4 * (1.0 - 0.1) = 0.36.
        """
        cutoffs = [0.1, 0.2, 0.5, 1.0]
        constant_score = 0.4
        rows = []
        for cutoff in cutoffs:
            rows.append(
                {
                    "llm_model": "test_llm",
                    "prompt_type": "see_prompt",
                    "dataset": "wit",
                    "encoder": "dinov2-base",
                    "modality": "vision",
                    "intervention_type": "lowpass",
                    "intervention_param": str(cutoff),
                    "layer": "mean",
                    "metric": "mutual_knn",
                    "score": constant_score,
                    "ci_low": constant_score - 0.01,
                    "ci_high": constant_score + 0.01,
                    "bootstrap_std": 0.005,
                    "n_samples": 100,
                }
            )
        # Add original condition
        rows.append(
            {
                "llm_model": "test_llm",
                "prompt_type": "see_prompt",
                "dataset": "wit",
                "encoder": "dinov2-base",
                "modality": "vision",
                "intervention_type": "original",
                "intervention_param": "",
                "layer": "mean",
                "metric": "mutual_knn",
                "score": 0.5,
                "ci_low": 0.49,
                "ci_high": 0.51,
                "bootstrap_std": 0.005,
                "n_samples": 100,
            }
        )
        df = pd.DataFrame(rows)
        out_path = tmp_path / "summary_auc_analytical.csv"
        result = plot_results.compute_summary_statistics(df, out_path)
        assert result is not None

        vis = result[result["modality"] == "vision"]
        assert not vis.empty
        computed_auc = vis.iloc[0]["band_auc"]
        expected_auc = constant_score * (1.0 - 0.1)  # 0.36
        assert computed_auc == pytest.approx(expected_auc, abs=0.001), (
            f"AUC {computed_auc:.4f} != expected {expected_auc:.4f}"
        )

    def test_effect_size_present(self, synthetic_df, tmp_path):
        """Effect size columns should be present in summary statistics."""
        out_path = tmp_path / "summary_effect.csv"
        result = plot_results.compute_summary_statistics(synthetic_df, out_path)
        assert result is not None
        assert "effect_size" in result.columns
        assert "min_lowpass_score" in result.columns

    def test_effect_size_bounded(self, synthetic_df, tmp_path):
        """Effect size should be in [0, 1] for valid data."""
        out_path = tmp_path / "summary_effect_bound.csv"
        result = plot_results.compute_summary_statistics(synthetic_df, out_path)
        assert result is not None
        valid = result[~result["effect_size"].isna()]
        for _, row in valid.iterrows():
            assert 0 <= row["effect_size"] <= 1.0 + 1e-6
            assert row["min_lowpass_score"] <= row["original_score"] + 1e-6

    def test_bootstrap_std_present(self, synthetic_df, tmp_path):
        """Bootstrap std column should be present in summary statistics."""
        out_path = tmp_path / "summary_bstd.csv"
        result = plot_results.compute_summary_statistics(synthetic_df, out_path)
        assert result is not None
        assert "original_bootstrap_std" in result.columns

    def test_gap_row_present(self, synthetic_df, tmp_path):
        """F4: Verify gap Δ row is present in summary statistics."""
        out_path = tmp_path / "summary_gap.csv"
        result = plot_results.compute_summary_statistics(synthetic_df, out_path)
        assert result is not None

        gap_rows = result[result["modality"] == "gap"]
        assert len(gap_rows) > 0, "No gap Δ rows in summary statistics"
        # Δ = vision original (0.55) - audio original (0.40) = 0.15
        assert gap_rows.iloc[0]["original_score"] == pytest.approx(0.15, abs=0.01)
