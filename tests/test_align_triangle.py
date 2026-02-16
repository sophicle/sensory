"""
Tests for run_align_triangle.py — three-way spectrogram bridge alignment.

Uses synthetic .pt files in tmp_path to test alignment computation
for all three pairs: BEATs↔LLM, Spectrogram-DINOv2↔LLM, BEATs↔Spectrogram-DINOv2.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import run_align_triangle as rat


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

N_SAMPLES = 30
D_SENSORY = 64
D_LLM = 128
N_LAYERS = 4


def _create_embedding_dir(tmp_path, dirname, n_samples, shape_fn):
    """Create a directory with synthetic .pt embedding files."""
    d = tmp_path / dirname
    d.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    for i in range(n_samples):
        emb = torch.randn(*shape_fn(i))
        # Use .wav.pt naming for audiocaps consistency
        torch.save(emb, d / f"audio_{i}.wav.pt")
    return d


@pytest.fixture
def embedding_dirs(tmp_path):
    """Create BEATs, spectrogram-DINOv2, and LLM embedding directories."""
    beats_dir = _create_embedding_dir(
        tmp_path,
        "BEATs_iter3",
        N_SAMPLES,
        lambda i: (1, D_SENSORY),
    )
    spec_dir = _create_embedding_dir(
        tmp_path,
        "dinov2-base_spectrogram",
        N_SAMPLES,
        lambda i: (1, D_SENSORY),
    )
    llm_dir = _create_embedding_dir(
        tmp_path,
        "Qwen3_4B_tokens128_hear_prompt",
        N_SAMPLES,
        lambda i: (1, N_LAYERS, D_LLM),
    )
    return beats_dir, spec_dir, llm_dir


@pytest.fixture
def processed_dicts(embedding_dirs):
    """Load and process all three embedding sets."""
    beats_dir, spec_dir, llm_dir = embedding_dirs
    beats = rat.load_and_process_sensory(beats_dir)
    spec = rat.load_and_process_sensory(spec_dir)
    llm = rat.load_and_process_llm(llm_dir, layer="mean")
    return beats, spec, llm


# ---------------------------------------------------------------------------
# Tests: load_and_process helpers
# ---------------------------------------------------------------------------


class TestLoadAndProcess:
    def test_load_sensory_returns_dict(self, embedding_dirs):
        beats_dir, _, _ = embedding_dirs
        result = rat.load_and_process_sensory(beats_dir)
        assert isinstance(result, dict)
        assert len(result) == N_SAMPLES

    def test_sensory_values_are_1d(self, embedding_dirs):
        beats_dir, _, _ = embedding_dirs
        result = rat.load_and_process_sensory(beats_dir)
        for v in result.values():
            assert v.ndim == 1
            assert v.shape[0] == D_SENSORY

    def test_load_llm_mean_returns_1d(self, embedding_dirs):
        _, _, llm_dir = embedding_dirs
        result = rat.load_and_process_llm(llm_dir, layer="mean")
        assert len(result) == N_SAMPLES
        for v in result.values():
            assert v.ndim == 1
            assert v.shape[0] == D_LLM

    def test_load_llm_all_returns_2d(self, embedding_dirs):
        _, _, llm_dir = embedding_dirs
        result = rat.load_and_process_llm(llm_dir, layer="all")
        for v in result.values():
            assert v.ndim == 2
            assert v.shape == (N_LAYERS, D_LLM)


# ---------------------------------------------------------------------------
# Tests: compute_pairwise_alignment
# ---------------------------------------------------------------------------


class TestComputePairwiseAlignment:
    def test_returns_two_metrics(self, processed_dicts):
        beats, spec, _ = processed_dicts
        common = sorted(set(beats) & set(spec))
        a = torch.stack([beats[k] for k in common])
        b = torch.stack([spec[k] for k in common])
        rows = rat.compute_pairwise_alignment(a, b, k=5, bootstrap_n=50)
        assert len(rows) == 2
        metrics = {r["metric"] for r in rows}
        assert metrics == {"mutual_knn", "cka"}

    def test_scores_are_finite(self, processed_dicts):
        beats, spec, _ = processed_dicts
        common = sorted(set(beats) & set(spec))
        a = torch.stack([beats[k] for k in common])
        b = torch.stack([spec[k] for k in common])
        rows = rat.compute_pairwise_alignment(a, b, k=5, bootstrap_n=50)
        for r in rows:
            assert np.isfinite(r["score"])

    def test_mutual_knn_in_range(self, processed_dicts):
        beats, _, llm = processed_dicts
        common = sorted(set(beats) & set(llm))
        a = torch.stack([beats[k] for k in common])
        b = torch.stack([llm[k] for k in common])
        rows = rat.compute_pairwise_alignment(a, b, k=5, bootstrap_n=50)
        mknn = [r for r in rows if r["metric"] == "mutual_knn"][0]
        assert 0 <= mknn["score"] <= 1.0

    def test_bootstrap_ci_present(self, processed_dicts):
        beats, spec, _ = processed_dicts
        common = sorted(set(beats) & set(spec))
        a = torch.stack([beats[k] for k in common])
        b = torch.stack([spec[k] for k in common])
        rows = rat.compute_pairwise_alignment(a, b, k=5, bootstrap_n=50)
        mknn = [r for r in rows if r["metric"] == "mutual_knn"][0]
        assert mknn["ci_low"] <= mknn["score"]
        assert mknn["ci_high"] >= mknn["score"]


# ---------------------------------------------------------------------------
# Tests: align_pair
# ---------------------------------------------------------------------------


class TestAlignPair:
    def test_all_three_pairs(self, processed_dicts):
        beats, spec, llm = processed_dicts

        for pair_name, dict_a, dict_b in [
            ("beats_llm", beats, llm),
            ("spectrogram_llm", spec, llm),
            ("beats_spectrogram", beats, spec),
        ]:
            rows = rat.align_pair(
                dict_a,
                dict_b,
                pair_name,
                layer="mean",
                k=5,
                bootstrap_n=50,
                device="cpu",
            )
            assert len(rows) == 2, f"Expected 2 rows for {pair_name}"
            assert all(r["pair"] == pair_name for r in rows)
            assert all(r["layer"] == "mean" for r in rows)

    def test_insufficient_overlap_returns_empty(self, tmp_path):
        """With < 10 common keys, should return empty."""
        dict_a = {f"a_{i}": torch.randn(64) for i in range(5)}
        dict_b = {f"a_{i}": torch.randn(64) for i in range(5)}
        rows = rat.align_pair(dict_a, dict_b, "test", k=5, bootstrap_n=50)
        assert rows == []

    def test_no_overlap_returns_empty(self):
        dict_a = {f"a_{i}": torch.randn(64) for i in range(20)}
        dict_b = {f"b_{i}": torch.randn(64) for i in range(20)}
        rows = rat.align_pair(dict_a, dict_b, "test", k=5, bootstrap_n=50)
        assert rows == []


# ---------------------------------------------------------------------------
# Tests: Full pipeline CSV output
# ---------------------------------------------------------------------------


class TestFullPipeline:
    def test_csv_output(self, embedding_dirs, tmp_path):
        """End-to-end test: create embeddings, run triangle, check CSV."""
        beats_dir, spec_dir, llm_dir = embedding_dirs
        output = tmp_path / "results" / "triangle.csv"

        # We can't easily call main() with argparse, so test the core logic
        beats_emb = rat.load_and_process_sensory(beats_dir)
        spec_emb = rat.load_and_process_sensory(spec_dir)
        llm_emb = rat.load_and_process_llm(llm_dir, layer="mean")

        results = []
        for pair_name, d_a, d_b in [
            ("beats_llm", beats_emb, llm_emb),
            ("spectrogram_llm", spec_emb, llm_emb),
            ("beats_spectrogram", beats_emb, spec_emb),
        ]:
            rows = rat.align_pair(
                d_a,
                d_b,
                pair_name,
                layer="mean",
                k=5,
                bootstrap_n=50,
                device="cpu",
            )
            results.extend(rows)

        assert len(results) == 6  # 3 pairs * 2 metrics

        output.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(results)
        df.to_csv(output, index=False)

        assert output.exists()
        loaded = pd.read_csv(output)
        assert len(loaded) == 6
        assert set(loaded["pair"].unique()) == {
            "beats_llm",
            "spectrogram_llm",
            "beats_spectrogram",
        }
        assert set(loaded["metric"].unique()) == {"mutual_knn", "cka"}

    def test_n_samples_correct(self, processed_dicts):
        beats, spec, llm = processed_dicts
        rows = rat.align_pair(
            beats,
            llm,
            "beats_llm",
            layer="mean",
            k=5,
            bootstrap_n=50,
            device="cpu",
        )
        for r in rows:
            assert r["n_samples"] == N_SAMPLES


# ---------------------------------------------------------------------------
# Tests: Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_mismatched_dimensions_different_pairs(self, embedding_dirs):
        """BEATs and spectrogram both have D_SENSORY; LLM has D_LLM.
        After mean-layer, all should be paired correctly."""
        beats_dir, spec_dir, llm_dir = embedding_dirs
        beats_emb = rat.load_and_process_sensory(beats_dir)
        llm_emb = rat.load_and_process_llm(llm_dir, layer="mean")

        # BEATs (D=64) vs LLM (D=128) — different dimensions
        # align_pair should still work since alignment metrics handle different dims
        rows = rat.align_pair(
            beats_emb,
            llm_emb,
            "beats_llm",
            layer="mean",
            k=5,
            bootstrap_n=50,
            device="cpu",
        )
        assert len(rows) == 2

    def test_empty_dir_returns_empty_dict(self, tmp_path):
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        result = rat.load_and_process_sensory(empty_dir)
        assert result == {}
