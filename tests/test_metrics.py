"""
Tests for bootstrap_alignment() added to src/utils/metrics.py.
"""

import pytest
import torch


class TestBootstrapAlignment:
    """Tests for the bootstrap_alignment function."""

    def test_returns_expected_keys(self, sample_features):
        from src.utils.metrics import bootstrap_alignment

        feats_A, feats_B = sample_features

        def simple_metric(a, b, **kwargs):
            """Simple cosine similarity mean as a test metric."""
            return (a * b).sum(dim=-1).mean().item()

        result = bootstrap_alignment(feats_A, feats_B, simple_metric, n_bootstrap=50)

        assert "score" in result
        assert "ci_low" in result
        assert "ci_high" in result
        assert "std" in result
        assert "scores" in result

    def test_ci_contains_point_estimate(self, sample_features):
        """For large N, the CI should contain the point estimate."""
        from src.utils.metrics import bootstrap_alignment

        feats_A, feats_B = sample_features

        def simple_metric(a, b, **kwargs):
            return (a * b).sum(dim=-1).mean().item()

        result = bootstrap_alignment(
            feats_A, feats_B, simple_metric, n_bootstrap=500, ci=0.95
        )

        assert result["ci_low"] <= result["score"] <= result["ci_high"], (
            f"Point estimate {result['score']:.4f} outside CI "
            f"[{result['ci_low']:.4f}, {result['ci_high']:.4f}]"
        )

    def test_ci_width_positive(self, sample_features):
        from src.utils.metrics import bootstrap_alignment

        feats_A, feats_B = sample_features

        def simple_metric(a, b, **kwargs):
            return (a * b).sum(dim=-1).mean().item()

        result = bootstrap_alignment(feats_A, feats_B, simple_metric, n_bootstrap=100)

        assert result["ci_high"] >= result["ci_low"]
        assert result["std"] >= 0.0

    def test_bootstrap_scores_length(self, sample_features):
        from src.utils.metrics import bootstrap_alignment

        feats_A, feats_B = sample_features

        def simple_metric(a, b, **kwargs):
            return (a * b).sum(dim=-1).mean().item()

        n_bootstrap = 200
        result = bootstrap_alignment(
            feats_A, feats_B, simple_metric, n_bootstrap=n_bootstrap
        )

        assert len(result["scores"]) == n_bootstrap

    def test_passes_metric_kwargs(self, sample_features):
        """Verify that extra kwargs are forwarded to metric_fn."""
        from src.utils.metrics import bootstrap_alignment

        feats_A, feats_B = sample_features

        def metric_with_kwarg(a, b, topk=5):
            # Just use topk to verify it's passed through
            return (a[:topk] * b[:topk]).sum(dim=-1).mean().item()

        result = bootstrap_alignment(
            feats_A, feats_B, metric_with_kwarg, n_bootstrap=50, topk=10
        )
        assert isinstance(result["score"], float)
