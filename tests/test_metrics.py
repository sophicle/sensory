"""
Tests for src/utils/metrics.py: bootstrap_alignment, mutual_knn, and cka.
"""

import pytest
import torch
import torch.nn.functional as F


class TestMutualKnn:
    """Tests for AlignmentMetrics.mutual_knn with known inputs."""

    def test_identical_features_perfect_score(self):
        """mutual_knn(X, X) should give score = 1.0."""
        from src.utils.metrics import AlignmentMetrics

        torch.manual_seed(0)
        X = F.normalize(torch.randn(50, 64), dim=-1)
        score = AlignmentMetrics.mutual_knn(X, X, topk=10)
        assert score == pytest.approx(1.0, abs=1e-6), (
            f"mutual_knn(X, X) should be 1.0, got {score}"
        )

    def test_random_features_near_chance(self):
        """mutual_knn(random_A, random_B) should be near topk/N (chance level)."""
        from src.utils.metrics import AlignmentMetrics

        torch.manual_seed(0)
        N, D, topk = 200, 128, 10
        A = F.normalize(torch.randn(N, D), dim=-1)
        B = F.normalize(torch.randn(N, D), dim=-1)
        score = AlignmentMetrics.mutual_knn(A, B, topk=topk)
        chance = topk / N  # Expected: 0.05
        # Should be close to chance, allow generous margin
        assert score < 0.25, (
            f"mutual_knn(random, random) should be near chance ({chance:.3f}), "
            f"got {score:.3f}"
        )

    def test_correlated_features_higher_score(self):
        """Correlated features should score higher than random."""
        from src.utils.metrics import AlignmentMetrics

        torch.manual_seed(0)
        N, D, topk = 100, 64, 10
        A = F.normalize(torch.randn(N, D), dim=-1)
        # B is a noisy version of A (high correlation)
        B = F.normalize(A + 0.1 * torch.randn(N, D), dim=-1)
        C = F.normalize(torch.randn(N, D), dim=-1)

        score_corr = AlignmentMetrics.mutual_knn(A, B, topk=topk)
        score_rand = AlignmentMetrics.mutual_knn(A, C, topk=topk)
        assert score_corr > score_rand, (
            f"Correlated score ({score_corr:.3f}) should exceed random ({score_rand:.3f})"
        )


class TestCka:
    """Tests for AlignmentMetrics.cka with known inputs."""

    def test_identical_features_score_one(self):
        """CKA(X, X) should be 1.0."""
        from src.utils.metrics import AlignmentMetrics

        torch.manual_seed(0)
        X = F.normalize(torch.randn(50, 64), dim=-1)
        score = AlignmentMetrics.cka(X, X)
        assert score == pytest.approx(1.0, abs=1e-4), (
            f"CKA(X, X) should be ~1.0, got {score}"
        )

    def test_random_features_low_score(self):
        """CKA(random_A, random_B) should be lower than CKA(X, X)."""
        from src.utils.metrics import AlignmentMetrics

        torch.manual_seed(0)
        # Use large N relative to D for CKA to converge toward 0
        N, D = 500, 64
        A = F.normalize(torch.randn(N, D), dim=-1)
        B = F.normalize(torch.randn(N, D), dim=-1)
        score_rand = AlignmentMetrics.cka(A, B)
        score_self = AlignmentMetrics.cka(A, A)
        assert score_rand < score_self, (
            f"CKA(random) ({score_rand:.3f}) should be < CKA(self) ({score_self:.3f})"
        )
        # For N=500, D=64, expected CKA(random) ~ D/N = 0.128
        assert score_rand < 0.5, (
            f"CKA(random, random) should be < 0.5, got {score_rand:.3f}"
        )

    def test_cka_range(self):
        """CKA should return a value in [0, 1]."""
        from src.utils.metrics import AlignmentMetrics

        torch.manual_seed(42)
        A = F.normalize(torch.randn(50, 32), dim=-1)
        B = F.normalize(torch.randn(50, 32), dim=-1)
        score = AlignmentMetrics.cka(A, B)
        assert 0.0 <= score <= 1.0 + 1e-6, f"CKA out of range: {score}"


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

    def test_bootstrap_determinism(self, sample_features):
        """H2: Same seed must produce identical results across two calls."""
        from src.utils.metrics import bootstrap_alignment, AlignmentMetrics

        feats_A, feats_B = sample_features

        result1 = bootstrap_alignment(
            feats_A,
            feats_B,
            AlignmentMetrics.mutual_knn,
            n_bootstrap=100,
            seed=42,
            topk=5,
        )
        result2 = bootstrap_alignment(
            feats_A,
            feats_B,
            AlignmentMetrics.mutual_knn,
            n_bootstrap=100,
            seed=42,
            topk=5,
        )

        assert result1["score"] == result2["score"]
        assert result1["ci_low"] == result2["ci_low"]
        assert result1["ci_high"] == result2["ci_high"]
        assert result1["scores"] == result2["scores"]


class TestMutualKnnEdgeCases:
    """Edge-case tests for mutual_knn and compute_nearest_neighbors."""

    def test_single_sample_returns_zero(self):
        """C1: N=1 should return 0.0, not crash with division by zero."""
        from src.utils.metrics import AlignmentMetrics

        x = F.normalize(torch.randn(1, 32), dim=-1)
        score = AlignmentMetrics.mutual_knn(x, x, topk=10)
        assert score == 0.0

    def test_two_samples(self):
        """N=2 with topk=10 should clamp topk to 1 and return a finite score."""
        from src.utils.metrics import AlignmentMetrics

        torch.manual_seed(0)
        x = F.normalize(torch.randn(2, 32), dim=-1)
        score = AlignmentMetrics.mutual_knn(x, x, topk=10)
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0

    def test_nan_input_raises(self):
        """H3: NaN in features should raise an AssertionError."""
        from src.utils.metrics import compute_nearest_neighbors

        feats = torch.randn(10, 8)
        feats[3, 5] = float("nan")
        with pytest.raises(AssertionError, match="Non-finite"):
            compute_nearest_neighbors(feats, topk=5)

    def test_inf_input_raises(self):
        """H3: Inf in features should raise an AssertionError."""
        from src.utils.metrics import compute_nearest_neighbors

        feats = torch.randn(10, 8)
        feats[0, 0] = float("inf")
        with pytest.raises(AssertionError, match="Non-finite"):
            compute_nearest_neighbors(feats, topk=5)


class TestHsicUnbiasedEdgeCases:
    """Edge cases for hsic_unbiased."""

    def test_m_equals_3_returns_zero(self):
        """C2: m=3 would cause division by zero; should return 0."""
        from src.utils.metrics import hsic_unbiased

        K = torch.eye(3)
        L = torch.eye(3)
        result = hsic_unbiased(K, L)
        assert result.item() == pytest.approx(0.0)

    def test_m_equals_2_returns_zero(self):
        from src.utils.metrics import hsic_unbiased

        K = torch.eye(2)
        L = torch.eye(2)
        result = hsic_unbiased(K, L)
        assert result.item() == pytest.approx(0.0)

    def test_m_equals_4_returns_finite(self):
        """m=4 is the smallest valid size — should return a finite value."""
        from src.utils.metrics import hsic_unbiased

        torch.manual_seed(0)
        K = torch.randn(4, 4)
        K = K @ K.T  # make symmetric PSD
        L = torch.randn(4, 4)
        L = L @ L.T
        result = hsic_unbiased(K, L)
        assert torch.isfinite(result)


class TestSafeNormalize:
    """C3: Tests for _safe_normalize in alignment scripts."""

    def test_zero_vector_produces_finite(self):
        """Zero-vector input should NOT produce NaN."""
        from run_align_filtered import _safe_normalize

        x = torch.zeros(5, 32)
        result = _safe_normalize(x)
        assert torch.isfinite(result).all(), (
            "NaN/inf found after _safe_normalize on zero input"
        )

    def test_zero_vector_is_unit_normalized(self):
        """After safe normalization, even zero-input rows should have unit norm."""
        from run_align_filtered import _safe_normalize

        x = torch.zeros(3, 16)
        result = _safe_normalize(x)
        norms = result.norm(p=2, dim=-1)
        assert torch.allclose(norms, torch.ones(3), atol=1e-5)

    def test_normal_vectors_unchanged(self):
        """Non-zero vectors should be normalized identically to F.normalize."""
        from run_align_filtered import _safe_normalize

        torch.manual_seed(42)
        x = torch.randn(10, 32)
        result = _safe_normalize(x)
        expected = F.normalize(x, p=2, dim=-1)
        assert torch.allclose(result, expected, atol=1e-6)

    def test_mixed_zero_and_nonzero(self):
        """Mix of zero and non-zero rows: non-zero rows unaffected, zero rows finite."""
        from run_align_filtered import _safe_normalize

        torch.manual_seed(42)
        x = torch.randn(5, 16)
        x[2] = 0.0  # make one row zero
        x[4] = 0.0  # make another zero
        result = _safe_normalize(x)
        assert torch.isfinite(result).all()
        # Non-zero rows should match F.normalize
        expected = F.normalize(x[:2], p=2, dim=-1)
        assert torch.allclose(result[:2], expected, atol=1e-6)

    def test_emits_warning_on_zero_vector(self):
        """Should emit a warning when zero vectors are detected."""
        import warnings
        from run_align_filtered import _safe_normalize

        x = torch.zeros(2, 8)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _safe_normalize(x)
            zero_warnings = [x for x in w if "zero-vector" in str(x.message)]
            assert len(zero_warnings) >= 1
