"""
Unit tests for run_align_filtered.py.

Uses synthetic .pt embedding files in temporary directories to test the
full alignment pipeline without requiring real models or datasets.
"""

import math
import pytest
import torch
import pandas as pd
from pathlib import Path


# =========================================================================
# Fixtures: create synthetic embedding directories
# =========================================================================

N_SAMPLES = 25
SENSORY_DIM = 64
SENSORY_TOKENS = 16
LLM_DIM = 64
LLM_LAYERS = 4
LLM_TOKENS = 1


@pytest.fixture
def synthetic_dirs(tmp_path):
    """
    Create a temporary directory structure with synthetic .pt embeddings
    mimicking the real layout.

    Layout:
        tmp_path/
        ├── llm_run/
        │   └── Qwen3_4B_tokens128_see_prompt/
        │       ├── sample_0.pt  (1, 4, 1, 64)
        │       └── ...
        ├── filtered/
        │   ├── dinov2-base_lowpass_0.10/
        │   │   ├── sample_0.pt  (1, 16, 64)
        │   │   └── ...
        │   └── dinov2-base_original/
        │       ├── sample_0.pt
        │       └── ...
    """
    torch.manual_seed(42)

    # LLM run directory
    llm_dir = tmp_path / "llm_run" / "Qwen3_4B_tokens128_see_prompt"
    llm_dir.mkdir(parents=True)
    for i in range(N_SAMPLES):
        emb = torch.randn(1, LLM_LAYERS, LLM_TOKENS, LLM_DIM)
        torch.save(emb, llm_dir / f"sample_{i}.pt")

    # Filtered sensory encoder directories
    filtered_root = tmp_path / "filtered"

    for intervention in ["lowpass_0.10", "original", "magnitude_only"]:
        d = filtered_root / f"dinov2-base_{intervention}"
        d.mkdir(parents=True)
        for i in range(N_SAMPLES):
            emb = torch.randn(1, SENSORY_TOKENS, SENSORY_DIM)
            torch.save(emb, d / f"sample_{i}.pt")

    return {
        "llm_root": tmp_path / "llm_run",
        "filtered_root": filtered_root,
        "tmp_path": tmp_path,
    }


@pytest.fixture
def synthetic_dirs_multi_llm(tmp_path):
    """
    Multiple LLM subdirs and multiple filtered subdirs for broader testing.
    """
    torch.manual_seed(99)

    llm_root = tmp_path / "llm_run"
    for llm_name in ["Qwen3_4B_tokens128_see_prompt", "Qwen3_4B_tokens128_hear_prompt"]:
        d = llm_root / llm_name
        d.mkdir(parents=True)
        for i in range(N_SAMPLES):
            emb = torch.randn(1, LLM_LAYERS, LLM_TOKENS, LLM_DIM)
            torch.save(emb, d / f"sample_{i}.pt")

    filtered_root = tmp_path / "wit_filtered"
    for intervention in ["lowpass_0.10", "highpass_0.35", "original"]:
        d = filtered_root / f"dinov2-base_{intervention}"
        d.mkdir(parents=True)
        for i in range(N_SAMPLES):
            emb = torch.randn(1, SENSORY_TOKENS, SENSORY_DIM)
            torch.save(emb, d / f"sample_{i}.pt")

    return {
        "llm_root": llm_root,
        "filtered_root": filtered_root,
        "tmp_path": tmp_path,
    }


# =========================================================================
# Test parse_llm_dirname
# =========================================================================


class TestParseLlmDirname:
    def _parse(self, name):
        from run_align_filtered import parse_llm_dirname

        return parse_llm_dirname(name)

    def test_standard_see_prompt(self):
        model, prompt = self._parse("Qwen3_4B_tokens128_see_prompt")
        assert model == "qwen3_4b"
        assert prompt == "see_prompt"

    def test_hear_prompt(self):
        model, prompt = self._parse("Qwen3_14B_tokens128_hear_prompt")
        assert model == "qwen3_14b"
        assert prompt == "hear_prompt"

    def test_plain_prompt(self):
        model, prompt = self._parse("Qwen3_32B_tokens128_plain_prompt")
        assert model == "qwen3_32b"
        assert prompt == "plain_prompt"

    def test_caption_zero_tokens(self):
        model, prompt = self._parse("Qwen3_4B_tokens0_caption")
        assert model == "qwen3_4b"
        assert prompt == "caption"

    def test_fallback(self):
        model, prompt = self._parse("unknown_dir_name")
        assert model == "unknown_dir_name"
        assert prompt == "unknown"


# =========================================================================
# Test parse_filtered_dirname
# =========================================================================


class TestParseFilteredDirname:
    def _parse(self, name):
        from run_align_filtered import parse_filtered_dirname

        return parse_filtered_dirname(name)

    def test_dinov2_lowpass(self):
        enc, itype, iparam = self._parse("dinov2-base_lowpass_0.10")
        assert enc == "dinov2-base"
        assert itype == "lowpass"
        assert iparam == "0.10"

    def test_dinov2_highpass(self):
        enc, itype, iparam = self._parse("dinov2-base_highpass_0.35")
        assert enc == "dinov2-base"
        assert itype == "highpass"
        assert iparam == "0.35"

    def test_dinov2_magnitude_only(self):
        enc, itype, iparam = self._parse("dinov2-base_magnitude_only")
        assert enc == "dinov2-base"
        assert itype == "magnitude_only"
        assert iparam == ""

    def test_dinov2_original(self):
        enc, itype, iparam = self._parse("dinov2-base_original")
        assert enc == "dinov2-base"
        assert itype == "original"
        assert iparam == ""

    def test_beats_lowpass_hz(self):
        enc, itype, iparam = self._parse("BEATs_iter3_lowpass_2000hz")
        assert enc == "BEATs_iter3"
        assert itype == "lowpass"
        assert iparam == "2000hz"

    def test_beats_phase_only(self):
        enc, itype, iparam = self._parse("BEATs_iter3_phase_only")
        assert enc == "BEATs_iter3"
        assert itype == "phase_only"
        assert iparam == ""

    def test_dinov2_blur(self):
        enc, itype, iparam = self._parse("dinov2-base_blur_0.20")
        assert enc == "dinov2-base"
        assert itype == "blur"
        assert iparam == "0.20"

    def test_dinov2_shuffle(self):
        enc, itype, iparam = self._parse("dinov2-base_shuffle")
        assert enc == "dinov2-base"
        assert itype == "shuffle"
        assert iparam == ""

    def test_spectrogram(self):
        enc, itype, iparam = self._parse("dinov2-base_spectrogram")
        assert enc == "dinov2-base"
        assert itype == "spectrogram"
        assert iparam == ""

    def test_spectrogram_lowpass(self):
        enc, itype, iparam = self._parse("dinov2-base_spectrogram_lowpass_2000hz")
        assert enc == "dinov2-base"
        assert itype == "spectrogram_lowpass"
        assert iparam == "2000hz"

    def test_beats_time_reversed(self):
        enc, itype, iparam = self._parse("BEATs_iter3_time_reversed")
        assert enc == "BEATs_iter3"
        assert itype == "time_reversed"
        assert iparam == ""


# =========================================================================
# Test infer_dataset and infer_modality
# =========================================================================


class TestInferHelpers:
    def test_infer_dataset_wit(self):
        from run_align_filtered import infer_dataset

        assert infer_dataset("runs/wit_filtered") == "wit"

    def test_infer_dataset_audiocaps(self):
        from run_align_filtered import infer_dataset

        assert infer_dataset("runs/audiocaps_filtered") == "audiocaps"

    def test_infer_dataset_unknown(self):
        from run_align_filtered import infer_dataset

        assert infer_dataset("runs/something_else") == "unknown"

    def test_infer_modality_dinov2(self):
        from run_align_filtered import infer_modality

        assert infer_modality("dinov2-base") == "vision"

    def test_infer_modality_beats(self):
        from run_align_filtered import infer_modality

        assert infer_modality("BEATs_iter3") == "audio"


# =========================================================================
# Test embedding processing
# =========================================================================


class TestEmbeddingProcessing:
    def test_process_sensory_3d(self):
        from run_align_filtered import process_sensory_embeddings

        d = {"a": torch.randn(1, 16, 64)}
        result = process_sensory_embeddings(d)
        assert result["a"].shape == (64,)

    def test_process_sensory_2d(self):
        from run_align_filtered import process_sensory_embeddings

        d = {"a": torch.randn(1, 64)}
        result = process_sensory_embeddings(d)
        assert result["a"].shape == (64,)

    def test_process_sensory_1d(self):
        from run_align_filtered import process_sensory_embeddings

        d = {"a": torch.randn(64)}
        result = process_sensory_embeddings(d)
        assert result["a"].shape == (64,)

    def test_process_llm_4d(self):
        from run_align_filtered import process_llm_embeddings

        d = {"a": torch.randn(1, 4, 10, 64)}
        result = process_llm_embeddings(d)
        assert result["a"].shape == (4, 64)  # L=4, D=64

    def test_process_llm_3d(self):
        from run_align_filtered import process_llm_embeddings

        d = {"a": torch.randn(1, 4, 64)}
        result = process_llm_embeddings(d)
        assert result["a"].shape == (4, 64)

    def test_process_llm_2d(self):
        from run_align_filtered import process_llm_embeddings

        d = {"a": torch.randn(4, 64)}
        result = process_llm_embeddings(d)
        assert result["a"].shape == (4, 64)


# =========================================================================
# Test end-to-end alignment computation
# =========================================================================


class TestAlignmentComputation:
    def test_basic_alignment(self, synthetic_dirs):
        from run_align_filtered import compute_filtered_alignment

        rows = compute_filtered_alignment(
            sensory_dir=synthetic_dirs["filtered_root"] / "dinov2-base_lowpass_0.10",
            llm_dir=synthetic_dirs["llm_root"] / "Qwen3_4B_tokens128_see_prompt",
            k=5,
            bootstrap_n=20,  # Small for speed
            bootstrap_ci=0.95,
            outlier_q=0.95,
            all_layers=False,
            device="cpu",
        )

        # Should have mean-layer mutual_knn + mean-layer cka = 2 rows
        assert len(rows) == 2
        metrics_found = {r["metric"] for r in rows}
        assert "mutual_knn" in metrics_found
        assert "cka" in metrics_found

    def test_all_layers(self, synthetic_dirs):
        from run_align_filtered import compute_filtered_alignment

        rows = compute_filtered_alignment(
            sensory_dir=synthetic_dirs["filtered_root"] / "dinov2-base_original",
            llm_dir=synthetic_dirs["llm_root"] / "Qwen3_4B_tokens128_see_prompt",
            k=5,
            bootstrap_n=20,
            all_layers=True,
            device="cpu",
        )

        # Per-layer: LLM_LAYERS * 2 metrics + mean-layer: 2 metrics
        expected = (LLM_LAYERS + 1) * 2
        assert len(rows) == expected

        # Check we have per-layer and mean
        layers = {r["layer"] for r in rows}
        assert "mean" in layers
        for i in range(LLM_LAYERS):
            assert i in layers

    def test_mutual_knn_score_range(self, synthetic_dirs):
        from run_align_filtered import compute_filtered_alignment

        rows = compute_filtered_alignment(
            sensory_dir=synthetic_dirs["filtered_root"] / "dinov2-base_lowpass_0.10",
            llm_dir=synthetic_dirs["llm_root"] / "Qwen3_4B_tokens128_see_prompt",
            k=5,
            bootstrap_n=20,
            device="cpu",
        )

        mknn_rows = [r for r in rows if r["metric"] == "mutual_knn"]
        for r in mknn_rows:
            assert 0.0 <= r["score"] <= 1.0, f"Score out of range: {r['score']}"
            assert r["ci_low"] <= r["ci_high"]
            assert r["n_samples"] == N_SAMPLES

    def test_bootstrap_ci_present(self, synthetic_dirs):
        from run_align_filtered import compute_filtered_alignment

        rows = compute_filtered_alignment(
            sensory_dir=synthetic_dirs["filtered_root"] / "dinov2-base_original",
            llm_dir=synthetic_dirs["llm_root"] / "Qwen3_4B_tokens128_see_prompt",
            k=5,
            bootstrap_n=50,
            device="cpu",
        )

        mknn_rows = [r for r in rows if r["metric"] == "mutual_knn"]
        for r in mknn_rows:
            assert not math.isnan(r["ci_low"])
            assert not math.isnan(r["ci_high"])
            assert not math.isnan(r["bootstrap_std"])

        # CKA should have NaN CIs (no bootstrap)
        cka_rows = [r for r in rows if r["metric"] == "cka"]
        for r in cka_rows:
            assert math.isnan(r["ci_low"])
            assert math.isnan(r["ci_high"])

    def test_insufficient_overlap_returns_empty(self, tmp_path):
        """If fewer than 10 common samples, return empty."""
        from run_align_filtered import compute_filtered_alignment

        torch.manual_seed(42)

        # Create dirs with non-overlapping filenames
        d1 = tmp_path / "sensory"
        d1.mkdir()
        for i in range(5):
            torch.save(torch.randn(1, 16, 64), d1 / f"a_{i}.pt")

        d2 = tmp_path / "llm"
        d2.mkdir()
        for i in range(5):
            torch.save(torch.randn(1, 4, 64), d2 / f"b_{i}.pt")

        rows = compute_filtered_alignment(d1, d2, k=5, bootstrap_n=10, device="cpu")
        assert rows == []


# =========================================================================
# Test full pipeline with CSV output
# =========================================================================


class TestFullPipeline:
    def test_csv_output(self, synthetic_dirs_multi_llm):
        """Run the full main() pipeline and verify CSV output."""
        from run_align_filtered import main
        import sys

        dirs = synthetic_dirs_multi_llm
        output_csv = dirs["tmp_path"] / "results" / "test_alignment.csv"

        # Simulate CLI args
        test_args = [
            "run_align_filtered.py",
            "--llm_run_dir",
            str(dirs["llm_root"]),
            "--filtered_dir",
            str(dirs["filtered_root"]),
            "--output",
            str(output_csv),
            "--k",
            "5",
            "--bootstrap_n",
            "10",
            "--device",
            "cpu",
        ]

        original_argv = sys.argv
        try:
            sys.argv = test_args
            main()
        finally:
            sys.argv = original_argv

        # Verify CSV was created
        assert output_csv.exists()
        df = pd.read_csv(output_csv)

        # Check expected columns (including hyperparameters)
        expected_cols = {
            "llm_model",
            "prompt_type",
            "dataset",
            "encoder",
            "modality",
            "intervention_type",
            "intervention_param",
            "layer",
            "metric",
            "score",
            "ci_low",
            "ci_high",
            "bootstrap_std",
            "n_samples",
            "k",
            "bootstrap_n",
            "bootstrap_ci",
            "outlier_q",
        }
        assert expected_cols.issubset(set(df.columns)), (
            f"Missing columns: {expected_cols - set(df.columns)}"
        )

        # 2 LLMs * 3 filtered * 2 metrics (mean-layer only) = 12 rows
        assert len(df) == 12, f"Expected 12 rows, got {len(df)}"

        # All scores should be finite numbers
        assert df["score"].notna().all()

        # Verify hyperparameters are correct in every row
        assert (df["k"] == 5).all()
        assert (df["bootstrap_n"] == 10).all()
        assert (df["bootstrap_ci"] == 0.95).all()
        assert (df["outlier_q"] == 0.95).all()

    def test_metadata_saved(self, synthetic_dirs_multi_llm):
        """Verify run_metadata.json is created alongside CSV output."""
        from run_align_filtered import main
        import sys
        import json

        dirs = synthetic_dirs_multi_llm
        output_csv = dirs["tmp_path"] / "results_meta" / "test_alignment.csv"

        test_args = [
            "run_align_filtered.py",
            "--llm_run_dir",
            str(dirs["llm_root"]),
            "--filtered_dir",
            str(dirs["filtered_root"]),
            "--output",
            str(output_csv),
            "--k",
            "5",
            "--bootstrap_n",
            "10",
            "--device",
            "cpu",
        ]

        original_argv = sys.argv
        try:
            sys.argv = test_args
            main()
        finally:
            sys.argv = original_argv

        # Verify metadata file exists
        metadata_path = output_csv.parent / "run_metadata.json"
        assert metadata_path.exists()

        with open(metadata_path) as f:
            meta = json.load(f)

        # Check key metadata fields
        assert "timestamp" in meta
        assert "git_hash" in meta
        assert "cli_args" in meta
        assert meta["device"] == "cpu"
        assert "elapsed_seconds" in meta
        assert meta["n_result_rows"] == 12
        assert meta["n_errors"] == 0

    def test_csv_output_all_layers(self, synthetic_dirs):
        """Run with --all_layers and verify per-layer rows."""
        from run_align_filtered import main
        import sys

        dirs = synthetic_dirs
        output_csv = dirs["tmp_path"] / "results" / "test_layers.csv"

        test_args = [
            "run_align_filtered.py",
            "--llm_run_dir",
            str(dirs["llm_root"]),
            "--filtered_dir",
            str(dirs["filtered_root"]),
            "--output",
            str(output_csv),
            "--k",
            "5",
            "--bootstrap_n",
            "10",
            "--all_layers",
            "--device",
            "cpu",
        ]

        original_argv = sys.argv
        try:
            sys.argv = test_args
            main()
        finally:
            sys.argv = original_argv

        assert output_csv.exists()
        df = pd.read_csv(output_csv)

        # 1 LLM * 3 filtered * (LLM_LAYERS + 1 mean) layers * 2 metrics = 30 rows
        expected_rows = 1 * 3 * (LLM_LAYERS + 1) * 2
        assert len(df) == expected_rows, f"Expected {expected_rows} rows, got {len(df)}"

        # Verify we have per-layer rows
        layers = df["layer"].unique()
        assert "mean" in layers

    def test_k_values_flag(self, synthetic_dirs_multi_llm):
        """Multiple k values should produce multiple result rows per condition."""
        from run_align_filtered import main
        import sys

        dirs = synthetic_dirs_multi_llm
        output_csv = dirs["tmp_path"] / "results" / "test_k_values.csv"

        test_args = [
            "run_align_filtered.py",
            "--llm_run_dir",
            str(dirs["llm_root"]),
            "--filtered_dir",
            str(dirs["filtered_root"]),
            "--output",
            str(output_csv),
            "--k_values",
            "5,10",
            "--bootstrap_n",
            "10",
            "--device",
            "cpu",
        ]

        original_argv = sys.argv
        try:
            sys.argv = test_args
            main()
        finally:
            sys.argv = original_argv

        assert output_csv.exists()
        df = pd.read_csv(output_csv)

        # 2 LLMs * 3 filtered * 2 k_values * 2 metrics = 24 rows
        assert len(df) == 24, f"Expected 24 rows, got {len(df)}"
        assert set(df["k"].unique()) == {5, 10}


# =========================================================================
# Test device fallback
# =========================================================================


class TestDevice:
    def test_cpu_works(self, synthetic_dirs):
        """Alignment computation works on CPU."""
        from run_align_filtered import compute_filtered_alignment

        rows = compute_filtered_alignment(
            sensory_dir=synthetic_dirs["filtered_root"] / "dinov2-base_original",
            llm_dir=synthetic_dirs["llm_root"] / "Qwen3_4B_tokens128_see_prompt",
            k=5,
            bootstrap_n=10,
            device="cpu",
        )
        assert len(rows) > 0
        assert all(isinstance(r["score"], float) for r in rows)


# =========================================================================
# Test original intervention vs baseline consistency (H5)
# =========================================================================


class TestOriginalVsBaseline:
    """H5: Verify that filtered pipeline with 'original' intervention produces
    scores consistent with the baseline alignment pipeline on identical data."""

    def test_original_scores_match_direct_computation(self, synthetic_dirs):
        """
        Compute alignment two ways:
        1. Via compute_filtered_alignment (filtered pipeline path)
        2. Via direct metric computation on the same data

        Scores must match exactly — both paths use the same embeddings.
        """
        from run_align_filtered import compute_filtered_alignment
        from src.utils.align import load_pt_embeddings
        from src.utils.alignment_helpers import (
            process_sensory_embeddings,
            process_llm_embeddings,
            safe_normalize,
        )
        from src.utils.metrics import (
            AlignmentMetrics,
            bootstrap_alignment,
            remove_outliers,
        )

        sensory_dir = synthetic_dirs["filtered_root"] / "dinov2-base_original"
        llm_dir = synthetic_dirs["llm_root"] / "Qwen3_4B_tokens128_see_prompt"

        # Path 1: filtered pipeline
        filtered_rows = compute_filtered_alignment(
            sensory_dir=sensory_dir,
            llm_dir=llm_dir,
            k=5,
            bootstrap_n=50,
            bootstrap_ci=0.95,
            outlier_q=0.95,
            device="cpu",
        )
        filtered_mknn = [r for r in filtered_rows if r["metric"] == "mutual_knn"]
        assert len(filtered_mknn) > 0
        filtered_score = filtered_mknn[0]["score"]

        # Path 2: direct computation (mimicking baseline path)
        sensory_emb = load_pt_embeddings(sensory_dir)
        llm_emb = load_pt_embeddings(llm_dir)
        sensory_processed = process_sensory_embeddings(sensory_emb)
        llm_processed = process_llm_embeddings(llm_emb)

        common_keys = sorted(set(sensory_processed) & set(llm_processed))
        x = torch.stack([sensory_processed[k] for k in common_keys])
        y_all = torch.stack([llm_processed[k] for k in common_keys])

        x = remove_outliers(x.unsqueeze(1), 0.95).squeeze(1)
        y_all = remove_outliers(y_all, 0.95)

        x = safe_normalize(x)
        y_mean = safe_normalize(y_all.mean(dim=1))

        result = bootstrap_alignment(
            x,
            y_mean,
            metric_fn=AlignmentMetrics.mutual_knn,
            n_bootstrap=50,
            ci=0.95,
            seed=42,
            topk=5,
        )
        direct_score = result["score"]

        assert abs(filtered_score - direct_score) < 1e-6, (
            f"Filtered pipeline score ({filtered_score:.6f}) differs from "
            f"direct computation ({direct_score:.6f})"
        )

    def test_safe_normalize_matches_f_normalize_for_nonzero(self):
        """safe_normalize should produce identical results to F.normalize for non-zero vectors."""
        import torch.nn.functional as F
        from src.utils.alignment_helpers import safe_normalize

        x = torch.randn(20, 64)
        result_safe = safe_normalize(x)
        result_f = F.normalize(x, p=2, dim=-1)
        assert torch.allclose(result_safe, result_f, atol=1e-6), (
            "safe_normalize diverges from F.normalize on non-zero input"
        )
