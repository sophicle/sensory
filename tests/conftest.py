"""
Shared test fixtures for the sensory test suite.

Generates synthetic data (random image tensors, sine-wave audio) so tests
don't depend on downloaded datasets.
"""

import math
import pytest
import torch


@pytest.fixture
def sample_image_tensor():
    """Random (3, 224, 224) float32 image tensor with values in [0, 1]."""
    torch.manual_seed(42)
    return torch.rand(3, 224, 224, dtype=torch.float32)


@pytest.fixture
def sample_waveform():
    """
    10-second mono waveform at 16kHz: a 440Hz sine wave with some harmonics.
    Shape: (1, 160000).
    """
    torch.manual_seed(42)
    sr = 16000
    duration = 10.0
    t = torch.linspace(0, duration, int(sr * duration), dtype=torch.float32)
    # Fundamental + harmonics for richer frequency content
    wave = (
        0.5 * torch.sin(2 * math.pi * 440 * t)
        + 0.3 * torch.sin(2 * math.pi * 1000 * t)
        + 0.2 * torch.sin(2 * math.pi * 3000 * t)
    )
    return wave.unsqueeze(0)


@pytest.fixture
def sample_features():
    """
    Pair of random L2-normalized feature matrices for alignment tests.
    Returns (feats_A, feats_B), each (100, 128).
    """
    torch.manual_seed(42)
    a = torch.randn(100, 128, dtype=torch.float32)
    b = torch.randn(100, 128, dtype=torch.float32)
    a = torch.nn.functional.normalize(a, p=2, dim=-1)
    b = torch.nn.functional.normalize(b, p=2, dim=-1)
    return a, b
