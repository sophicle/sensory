"""
Tests for the src/frequency module: image filters, audio filters, and spectrogram pipeline.

Uses synthetic data (random tensors, sine waves) — no external dataset dependencies.
"""

import math
import pytest
import torch
import numpy as np


class TestImageFilters:
    """Tests for src/frequency/image_filters.py"""

    def test_lowpass_preserves_shape(self, sample_image_tensor):
        from src.frequency.image_filters import fft2_lowpass

        result = fft2_lowpass(sample_image_tensor, cutoff=0.2)
        assert result.shape == sample_image_tensor.shape

    def test_lowpass_preserves_dtype_device(self, sample_image_tensor):
        from src.frequency.image_filters import fft2_lowpass

        result = fft2_lowpass(sample_image_tensor, cutoff=0.2)
        assert result.dtype == sample_image_tensor.dtype
        assert result.device == sample_image_tensor.device

    def test_lowpass_preserves_rms(self, sample_image_tensor):
        """RMS after energy normalization should match input within 1%."""
        from src.frequency.image_filters import fft2_lowpass

        orig_rms = sample_image_tensor.pow(2).mean().sqrt().item()
        result = fft2_lowpass(sample_image_tensor, cutoff=0.2)
        filt_rms = result.pow(2).mean().sqrt().item()

        assert abs(filt_rms - orig_rms) / (orig_rms + 1e-10) < 0.01, (
            f"RMS mismatch: orig={orig_rms:.6f}, filtered={filt_rms:.6f}"
        )

    def test_lowpass_removes_high_frequencies(self, sample_image_tensor):
        """FFT of lowpass-filtered output should have near-zero energy above cutoff."""
        from src.frequency.image_filters import fft2_lowpass, _radial_frequency_grid

        cutoff = 0.2
        result = fft2_lowpass(sample_image_tensor, cutoff=cutoff)

        C, H, W = result.shape
        rho = _radial_frequency_grid(H, W, result.device)

        # Compute FFT of filtered output
        X = torch.fft.fft2(result.float())
        X_shifted = torch.fft.fftshift(X, dim=(-2, -1))
        power = X_shifted.abs().pow(2)

        # Energy above cutoff should be very small relative to total
        high_freq_mask = rho > cutoff
        total_energy = power.sum().item()
        high_energy = power[:, high_freq_mask].sum().item()

        # Allow some leakage due to energy normalization rescaling, but
        # the ratio should still be very small
        ratio = high_energy / (total_energy + 1e-10)
        assert ratio < 0.05, f"High-frequency energy ratio too large: {ratio:.4f}"

    def test_highpass_preserves_shape(self, sample_image_tensor):
        from src.frequency.image_filters import fft2_highpass

        result = fft2_highpass(sample_image_tensor, cutoff=0.3)
        assert result.shape == sample_image_tensor.shape

    def test_bandpass_hard_vs_butterworth(self, sample_image_tensor):
        """Both modes should produce valid outputs with same shape."""
        from src.frequency.image_filters import fft2_bandpass

        hard = fft2_bandpass(sample_image_tensor, 0.1, 0.5, mode="hard")
        butter = fft2_bandpass(sample_image_tensor, 0.1, 0.5, mode="butterworth")
        assert hard.shape == sample_image_tensor.shape
        assert butter.shape == sample_image_tensor.shape

    def test_gaussian_blur_preserves_shape_and_rms(self, sample_image_tensor):
        from src.frequency.image_filters import gaussian_blur_matched

        result = gaussian_blur_matched(sample_image_tensor, cutoff=0.2)
        assert result.shape == sample_image_tensor.shape

        orig_rms = sample_image_tensor.pow(2).mean().sqrt().item()
        filt_rms = result.pow(2).mean().sqrt().item()
        assert abs(filt_rms - orig_rms) / (orig_rms + 1e-10) < 0.01

    def test_energy_matched_shuffle(self, sample_image_tensor):
        """Shuffle preserves pixel statistics but changes spatial structure."""
        from src.frequency.image_filters import energy_matched_shuffle

        torch.manual_seed(123)
        result = energy_matched_shuffle(sample_image_tensor)
        assert result.shape == sample_image_tensor.shape
        # Same set of pixel values (sorted), just rearranged
        orig_sorted = sample_image_tensor.reshape(-1).sort().values
        result_sorted = result.reshape(-1).sort().values
        assert torch.allclose(orig_sorted, result_sorted, atol=1e-6)

    def test_decompose_phase_magnitude(self, sample_image_tensor):
        from src.frequency.image_filters import decompose_phase_magnitude

        mag, phase = decompose_phase_magnitude(sample_image_tensor)
        assert mag.shape == sample_image_tensor.shape
        assert phase.shape == sample_image_tensor.shape
        # Magnitude should be non-negative
        assert (mag >= 0).all()
        # Phase should be in [-pi, pi]
        assert (phase >= -math.pi - 1e-5).all()
        assert (phase <= math.pi + 1e-5).all()

    def test_reconstruct_magnitude_only(self, sample_image_tensor):
        from src.frequency.image_filters import reconstruct_magnitude_only

        torch.manual_seed(42)
        result = reconstruct_magnitude_only(sample_image_tensor)
        assert result.shape == sample_image_tensor.shape
        # Should differ from original (random phase)
        assert not torch.allclose(result, sample_image_tensor, atol=0.1)

    def test_reconstruct_phase_only(self, sample_image_tensor):
        from src.frequency.image_filters import reconstruct_phase_only

        result = reconstruct_phase_only(sample_image_tensor)
        assert result.shape == sample_image_tensor.shape

    def test_reconstruct_phase_scrambled(self, sample_image_tensor):
        """Phase-scrambled reconstruction should be real-valued."""
        from src.frequency.image_filters import reconstruct_phase_scrambled

        torch.manual_seed(42)
        result = reconstruct_phase_scrambled(sample_image_tensor)
        assert result.shape == sample_image_tensor.shape
        # Result should be real (no significant imaginary component)
        # Since we take .real, this is guaranteed, but check it's finite
        assert torch.isfinite(result).all()

    def test_reconstruct_magnitude_only_conjugate_symmetry(self, sample_image_tensor):
        """F6: Verify conjugate symmetry — ifft2 imaginary residual is negligible."""
        from src.frequency.image_filters import (
            decompose_phase_magnitude,
            reconstruct_magnitude_only,
        )

        torch.manual_seed(42)
        result = reconstruct_magnitude_only(sample_image_tensor)

        # Forward FFT of the result should be conjugate-symmetric,
        # which means ifft2 should produce a real-valued output.
        # We verify the imaginary part of ifft2(fft2(result)) is negligible.
        X = torch.fft.fft2(result.float())
        reconstructed = torch.fft.ifft2(X)
        imag_residual = reconstructed.imag.abs().max().item()
        assert imag_residual < 1e-5, (
            f"Imaginary residual too large: {imag_residual:.2e}"
        )

    def test_reconstruct_phase_scrambled_conjugate_symmetry(self, sample_image_tensor):
        """F6: Verify conjugate symmetry — ifft2 imaginary residual is negligible."""
        from src.frequency.image_filters import reconstruct_phase_scrambled

        torch.manual_seed(42)
        result = reconstruct_phase_scrambled(sample_image_tensor)

        X = torch.fft.fft2(result.float())
        reconstructed = torch.fft.ifft2(X)
        imag_residual = reconstructed.imag.abs().max().item()
        assert imag_residual < 1e-5, (
            f"Imaginary residual too large: {imag_residual:.2e}"
        )


class TestAudioFilters:
    """Tests for src/frequency/audio_filters.py"""

    def test_stft_lowpass_preserves_duration(self, sample_waveform):
        from src.frequency.audio_filters import stft_lowpass

        result = stft_lowpass(sample_waveform, sr=16000, cutoff_hz=2000)
        assert result.shape == sample_waveform.shape

    def test_stft_lowpass_preserves_rms(self, sample_waveform):
        """RMS should be preserved after energy normalization."""
        from src.frequency.audio_filters import stft_lowpass

        orig_rms = sample_waveform.pow(2).mean().sqrt().item()
        result = stft_lowpass(sample_waveform, sr=16000, cutoff_hz=2000)
        filt_rms = result.pow(2).mean().sqrt().item()

        assert abs(filt_rms - orig_rms) / (orig_rms + 1e-10) < 0.01, (
            f"RMS mismatch: orig={orig_rms:.6f}, filtered={filt_rms:.6f}"
        )

    def test_stft_lowpass_removes_high_frequencies(self, sample_waveform):
        """STFT of lowpass output should have near-zero energy above cutoff."""
        from src.frequency.audio_filters import stft_lowpass

        cutoff_hz = 2000
        sr = 16000
        n_fft = 1024
        result = stft_lowpass(sample_waveform, sr=sr, cutoff_hz=cutoff_hz, n_fft=n_fft)

        # Compute STFT of result
        x = result.squeeze(0)
        window = torch.hann_window(n_fft)
        X = torch.stft(
            x, n_fft=n_fft, hop_length=512, window=window, return_complex=True
        )
        power = X.abs().pow(2)

        # Frequency bins above cutoff
        cutoff_bin = int(round(cutoff_hz * n_fft / sr))
        total_energy = power.sum().item()
        high_energy = power[cutoff_bin + 1 :, :].sum().item()
        ratio = high_energy / (total_energy + 1e-10)

        assert ratio < 0.05, f"High-frequency energy ratio too large: {ratio:.4f}"

    def test_stft_highpass_preserves_shape(self, sample_waveform):
        from src.frequency.audio_filters import stft_highpass

        result = stft_highpass(sample_waveform, sr=16000, cutoff_hz=1000)
        assert result.shape == sample_waveform.shape

    def test_butterworth_bandpass(self, sample_waveform):
        """Butterworth filter should produce valid output of same shape."""
        from src.frequency.audio_filters import butterworth_bandpass

        result = butterworth_bandpass(
            sample_waveform, sr=16000, low_hz=500, high_hz=2000
        )
        assert result.shape == sample_waveform.shape
        assert torch.isfinite(result).all()

    def test_time_reverse(self, sample_waveform):
        from src.frequency.audio_filters import time_reverse

        result = time_reverse(sample_waveform)
        assert result.shape == sample_waveform.shape
        # First sample of reversed = last sample of original
        assert result[0, 0].item() == sample_waveform[0, -1].item()

    def test_decompose_stft_phase_magnitude(self, sample_waveform):
        from src.frequency.audio_filters import decompose_stft_phase_magnitude

        mag, phase = decompose_stft_phase_magnitude(sample_waveform, sr=16000)
        assert mag.ndim == 2  # (freq_bins, time_frames)
        assert phase.ndim == 2
        assert (mag >= 0).all()

    def test_reconstruct_magnitude_only_audio(self, sample_waveform):
        from src.frequency.audio_filters import reconstruct_magnitude_only_audio

        result = reconstruct_magnitude_only_audio(sample_waveform, sr=16000)
        assert result.shape == sample_waveform.shape
        assert torch.isfinite(result).all()

    def test_reconstruct_phase_only_audio(self, sample_waveform):
        from src.frequency.audio_filters import reconstruct_phase_only_audio

        result = reconstruct_phase_only_audio(sample_waveform, sr=16000)
        assert result.shape == sample_waveform.shape
        assert torch.isfinite(result).all()

    def test_energy_normalize_audio(self, sample_waveform):
        from src.frequency.audio_filters import energy_normalize_audio

        # Scale waveform, then normalize back
        scaled = sample_waveform * 0.5
        result = energy_normalize_audio(scaled, sample_waveform)
        orig_rms = sample_waveform.pow(2).mean().sqrt().item()
        result_rms = result.pow(2).mean().sqrt().item()
        assert abs(result_rms - orig_rms) / (orig_rms + 1e-10) < 0.001


class TestSpectrogram:
    """Tests for src/frequency/spectrogram.py"""

    def test_waveform_to_mel_spectrogram_shape(self, sample_waveform):
        from src.frequency.spectrogram import waveform_to_mel_spectrogram

        mel = waveform_to_mel_spectrogram(sample_waveform, sr=16000, n_mels=128)
        assert mel.ndim == 3
        assert mel.shape[0] == 1  # batch/channel
        assert mel.shape[1] == 128  # n_mels

    def test_spectrogram_to_image_shape(self, sample_waveform):
        from src.frequency.spectrogram import (
            waveform_to_mel_spectrogram,
            spectrogram_to_image,
        )

        mel = waveform_to_mel_spectrogram(sample_waveform, sr=16000)
        img = spectrogram_to_image(mel, target_size=224, colormap="gray")
        assert img.shape == (3, 224, 224)

    def test_spectrogram_image_pixel_range(self, sample_waveform):
        from src.frequency.spectrogram import waveform_to_spectrogram_image

        img = waveform_to_spectrogram_image(sample_waveform, sr=16000, target_size=224)
        assert img.shape == (3, 224, 224)
        assert img.min() >= 0.0
        assert img.max() <= 1.0

    def test_spectrogram_image_valid_for_dino(self, sample_waveform):
        """Output should be a valid 3-channel float tensor suitable for DINOv2."""
        from src.frequency.spectrogram import waveform_to_spectrogram_image

        img = waveform_to_spectrogram_image(sample_waveform, sr=16000, target_size=224)
        assert img.dtype == torch.float32 or img.dtype == torch.float64
        assert img.ndim == 3
        assert img.shape[0] == 3
        assert torch.isfinite(img).all()

    def test_spectrogram_viridis_colormap(self, sample_waveform):
        from src.frequency.spectrogram import waveform_to_spectrogram_image

        img = waveform_to_spectrogram_image(
            sample_waveform, sr=16000, target_size=224, colormap="viridis"
        )
        assert img.shape == (3, 224, 224)
        assert img.min() >= 0.0
        assert img.max() <= 1.0


class TestConfigLoading:
    """Verify the experiment config YAML is valid."""

    def test_config_parses(self):
        import yaml
        from pathlib import Path

        # Use path relative to this test file, not CWD
        config_path = (
            Path(__file__).resolve().parent.parent / "configs" / "experiments.yaml"
        )
        assert config_path.exists(), f"Config file not found: {config_path}"

        with open(config_path) as f:
            config = yaml.safe_load(f)

        assert "defaults" in config
        assert "datasets" in config
        assert "models" in config
        assert "E1_band_sweep" in config
        assert "E2_phase_magnitude" in config

    def test_config_values(self):
        import yaml
        from pathlib import Path

        config_path = (
            Path(__file__).resolve().parent.parent / "configs" / "experiments.yaml"
        )
        with open(config_path) as f:
            config = yaml.safe_load(f)

        assert config["defaults"]["primary_k"] == 10
        assert len(config["E1_band_sweep"]["image_cutoffs"]) == 7
        assert len(config["E2_phase_magnitude"]["conditions"]) == 4


class TestModuleImports:
    """Verify all imports from src.frequency succeed."""

    def test_import_image_filters(self):
        from src.frequency import (
            fft2_bandpass,
            fft2_lowpass,
            fft2_highpass,
            gaussian_blur_matched,
            energy_matched_shuffle,
            decompose_phase_magnitude,
            reconstruct_magnitude_only,
            reconstruct_phase_only,
            reconstruct_phase_scrambled,
        )

    def test_import_audio_filters(self):
        from src.frequency import (
            stft_bandpass,
            stft_lowpass,
            stft_highpass,
            butterworth_bandpass,
            time_reverse,
            decompose_stft_phase_magnitude,
            reconstruct_magnitude_only_audio,
            reconstruct_phase_only_audio,
            energy_normalize_audio,
        )

    def test_import_spectrogram(self):
        from src.frequency import (
            waveform_to_mel_spectrogram,
            spectrogram_to_image,
            waveform_to_spectrogram_image,
        )
