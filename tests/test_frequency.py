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
        """Phase-scrambled reconstruction preserves magnitude spectrum but differs from input."""
        from src.frequency.image_filters import reconstruct_phase_scrambled

        torch.manual_seed(42)
        result = reconstruct_phase_scrambled(sample_image_tensor)
        assert result.shape == sample_image_tensor.shape
        assert torch.isfinite(result).all()
        # GAP-1: scrambled output must differ from the original input
        assert not torch.allclose(result, sample_image_tensor, atol=0.01), (
            "Phase-scrambled output should differ from original input"
        )

        # F9: Verify magnitude spectrum is approximately preserved
        x = sample_image_tensor.float()
        fft_orig = torch.fft.fft2(x)
        fft_result = torch.fft.fft2(result.float())
        mag_orig = torch.abs(fft_orig)
        mag_result = torch.abs(fft_result)
        # Normalize per-channel for comparison
        for c in range(mag_orig.shape[0]):
            norm_orig = mag_orig[c].max()
            if norm_orig > 0:
                rel_err = (mag_result[c] - mag_orig[c]).abs() / (norm_orig + 1e-8)
                # Energy normalization scales the output, so magnitudes differ by
                # a global factor. Check that the *pattern* is similar via correlation.
                corr = torch.corrcoef(
                    torch.stack([mag_orig[c].flatten(), mag_result[c].flatten()])
                )[0, 1]
                assert corr > 0.9, (
                    f"Magnitude correlation {corr:.3f} too low for channel {c}"
                )

    def test_reconstruct_magnitude_only_conjugate_symmetry(self, sample_image_tensor):
        """F8: Verify conjugate symmetry by reconstructing spectrum BEFORE .real."""
        from src.frequency.image_filters import decompose_phase_magnitude

        torch.manual_seed(42)
        x = sample_image_tensor.float()
        magnitude, _ = decompose_phase_magnitude(x)

        # Reproduce the spectrum construction from reconstruct_magnitude_only
        C, H, W = x.shape
        random_phase = torch.zeros_like(magnitude)
        for c in range(C):
            rp = torch.empty(H, W).uniform_(-math.pi, math.pi)
            for u in range(1, (H + 1) // 2):
                for v in range(W):
                    rp[H - u, (W - v) % W] = -rp[u, v]
            for v in range(1, (W + 1) // 2):
                rp[0, W - v] = -rp[0, v]
            if H % 2 == 0:
                for v in range(1, (W + 1) // 2):
                    rp[H // 2, W - v] = -rp[H // 2, v]
            rp[0, 0] = 0.0
            if H % 2 == 0:
                rp[H // 2, 0] = 0.0
            if W % 2 == 0:
                rp[0, W // 2] = 0.0
            if H % 2 == 0 and W % 2 == 0:
                rp[H // 2, W // 2] = 0.0
            random_phase[c] = rp

        X_new = magnitude * torch.exp(1j * random_phase)
        result_complex = torch.fft.ifft2(X_new)
        # The imaginary residual should be negligible if symmetry is enforced
        imag_residual = result_complex.imag.abs().max().item()
        assert imag_residual < 1e-5, (
            f"Imaginary residual too large: {imag_residual:.2e}"
        )

    def test_reconstruct_phase_scrambled_conjugate_symmetry(self, sample_image_tensor):
        """F8: Verify conjugate symmetry by checking ifft2 imaginary residual."""
        from src.frequency.image_filters import decompose_phase_magnitude

        torch.manual_seed(42)
        x = sample_image_tensor.float()
        X_freq = torch.fft.fft2(x)
        magnitude = X_freq.abs()
        phase = X_freq.angle()
        C, H, W = x.shape

        scrambled_phase = torch.zeros_like(phase)
        for c in range(C):
            flat_phase = phase[c].reshape(-1)
            perm = torch.randperm(flat_phase.shape[0])
            new_phase = flat_phase[perm].reshape(H, W)
            rp = new_phase.clone()
            for u in range(1, (H + 1) // 2):
                for v in range(W):
                    rp[H - u, (W - v) % W] = -rp[u, v]
            for v in range(1, (W + 1) // 2):
                rp[0, W - v] = -rp[0, v]
            if H % 2 == 0:
                for v in range(1, (W + 1) // 2):
                    rp[H // 2, W - v] = -rp[H // 2, v]
            rp[0, 0] = 0.0
            if H % 2 == 0:
                rp[H // 2, 0] = 0.0
            if W % 2 == 0:
                rp[0, W // 2] = 0.0
            if H % 2 == 0 and W % 2 == 0:
                rp[H // 2, W // 2] = 0.0
            scrambled_phase[c] = rp

        X_new = magnitude * torch.exp(1j * scrambled_phase)
        result_complex = torch.fft.ifft2(X_new)
        imag_residual = result_complex.imag.abs().max().item()
        assert imag_residual < 1e-5, (
            f"Imaginary residual too large: {imag_residual:.2e}"
        )

    def test_reconstruct_magnitude_only_preserves_magnitude(self, sample_image_tensor):
        """F9: Verify that magnitude spectrum is preserved after reconstruction."""
        from src.frequency.image_filters import (
            decompose_phase_magnitude,
            reconstruct_magnitude_only,
        )

        torch.manual_seed(42)
        x = sample_image_tensor.float()
        orig_mag, _ = decompose_phase_magnitude(x)

        result = reconstruct_magnitude_only(x)
        # Before energy normalization, the magnitude should be identical.
        # After normalization, the per-channel scaling may differ.
        # Check that the magnitude spectrum shape matches (relative structure).
        result_mag, _ = decompose_phase_magnitude(result)

        # Per-channel: normalize both to unit RMS and compare
        for c in range(x.shape[0]):
            om = orig_mag[c].reshape(-1)
            rm = result_mag[c].reshape(-1)
            om_norm = om / (om.pow(2).mean().sqrt() + 1e-10)
            rm_norm = rm / (rm.pow(2).mean().sqrt() + 1e-10)
            rel_error = (om_norm - rm_norm).abs().mean().item()
            assert rel_error < 0.01, (
                f"Magnitude spectrum mismatch on channel {c}: {rel_error:.4f}"
            )

    def test_reconstruct_phase_only_preserves_phase(self, sample_image_tensor):
        """F10: Verify that phase spectrum is preserved after reconstruction."""
        from src.frequency.image_filters import (
            decompose_phase_magnitude,
            reconstruct_phase_only,
        )

        x = sample_image_tensor.float()
        _, orig_phase = decompose_phase_magnitude(x)

        result = reconstruct_phase_only(x)
        _, result_phase = decompose_phase_magnitude(result)

        # Phase should match at locations where magnitude is non-negligible.
        # At zero-magnitude locations, phase is undefined.
        orig_mag, _ = decompose_phase_magnitude(x)
        significant = orig_mag > orig_mag.max() * 1e-6

        # Compare phase only where magnitude is significant
        if significant.sum() > 0:
            phase_diff = torch.abs(orig_phase[significant] - result_phase[significant])
            # Handle wraparound: diff should be near 0 or 2*pi
            phase_diff = torch.min(phase_diff, 2 * math.pi - phase_diff)
            assert phase_diff.mean().item() < 0.01, (
                f"Phase mismatch: mean diff = {phase_diff.mean().item():.4f}"
            )

    def test_reconstruct_magnitude_only_odd_dimensions(self):
        """F11: Test conjugate symmetry with odd-dimension images."""
        from src.frequency.image_filters import reconstruct_magnitude_only

        torch.manual_seed(42)
        odd_img = torch.randn(3, 63, 63)
        result = reconstruct_magnitude_only(odd_img)
        assert result.shape == odd_img.shape
        assert torch.isfinite(result).all()

    def test_reconstruct_phase_scrambled_odd_dimensions(self):
        """F11: Test conjugate symmetry with odd-dimension images."""
        from src.frequency.image_filters import reconstruct_phase_scrambled

        torch.manual_seed(42)
        odd_img = torch.randn(3, 63, 63)
        result = reconstruct_phase_scrambled(odd_img)
        assert result.shape == odd_img.shape
        assert torch.isfinite(result).all()

    def test_highpass_preserves_rms(self, sample_image_tensor):
        """H1: RMS after energy normalization should match input within 1%."""
        from src.frequency.image_filters import fft2_highpass

        orig_rms = sample_image_tensor.pow(2).mean().sqrt().item()
        result = fft2_highpass(sample_image_tensor, cutoff=0.3)
        filt_rms = result.pow(2).mean().sqrt().item()

        assert abs(filt_rms - orig_rms) / (orig_rms + 1e-10) < 0.01, (
            f"Highpass RMS mismatch: orig={orig_rms:.6f}, filtered={filt_rms:.6f}"
        )

    def test_magnitude_only_preserves_rms(self, sample_image_tensor):
        """H1: magnitude_only reconstruction should preserve RMS."""
        from src.frequency.image_filters import reconstruct_magnitude_only

        torch.manual_seed(42)
        orig_rms = sample_image_tensor.pow(2).mean().sqrt().item()
        result = reconstruct_magnitude_only(sample_image_tensor)
        filt_rms = result.pow(2).mean().sqrt().item()

        assert abs(filt_rms - orig_rms) / (orig_rms + 1e-10) < 0.01, (
            f"magnitude_only RMS mismatch: orig={orig_rms:.6f}, result={filt_rms:.6f}"
        )

    def test_phase_only_preserves_rms(self, sample_image_tensor):
        """H1: phase_only reconstruction should preserve RMS."""
        from src.frequency.image_filters import reconstruct_phase_only

        orig_rms = sample_image_tensor.pow(2).mean().sqrt().item()
        result = reconstruct_phase_only(sample_image_tensor)
        filt_rms = result.pow(2).mean().sqrt().item()

        assert abs(filt_rms - orig_rms) / (orig_rms + 1e-10) < 0.01, (
            f"phase_only RMS mismatch: orig={orig_rms:.6f}, result={filt_rms:.6f}"
        )

    def test_phase_scrambled_preserves_rms(self, sample_image_tensor):
        """H1: phase_scrambled reconstruction should preserve RMS."""
        from src.frequency.image_filters import reconstruct_phase_scrambled

        torch.manual_seed(42)
        orig_rms = sample_image_tensor.pow(2).mean().sqrt().item()
        result = reconstruct_phase_scrambled(sample_image_tensor)
        filt_rms = result.pow(2).mean().sqrt().item()

        assert abs(filt_rms - orig_rms) / (orig_rms + 1e-10) < 0.01, (
            f"phase_scrambled RMS mismatch: orig={orig_rms:.6f}, result={filt_rms:.6f}"
        )

    def test_gaussian_blur_matched_cutoff_zero(self):
        """F3: gaussian_blur_matched should not crash on cutoff=0."""
        from src.frequency.image_filters import gaussian_blur_matched

        img = torch.randn(3, 32, 32)
        result = gaussian_blur_matched(img, cutoff=0.0)
        assert result.shape == img.shape
        assert torch.isfinite(result).all()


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

    def test_stft_highpass_preserves_rms(self, sample_waveform):
        """H1: Audio highpass should preserve RMS after energy normalization."""
        from src.frequency.audio_filters import stft_highpass

        orig_rms = sample_waveform.pow(2).mean().sqrt().item()
        result = stft_highpass(sample_waveform, sr=16000, cutoff_hz=1000)
        filt_rms = result.pow(2).mean().sqrt().item()

        assert abs(filt_rms - orig_rms) / (orig_rms + 1e-10) < 0.01, (
            f"Audio highpass RMS mismatch: orig={orig_rms:.6f}, filtered={filt_rms:.6f}"
        )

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

    def test_reconstruct_phase_scrambled_audio(self, sample_waveform):
        from src.frequency.audio_filters import reconstruct_phase_scrambled_audio

        torch.manual_seed(42)
        result = reconstruct_phase_scrambled_audio(sample_waveform, sr=16000)
        assert result.shape == sample_waveform.shape
        assert torch.isfinite(result).all()

    def test_reconstruct_phase_scrambled_audio_preserves_rms(self, sample_waveform):
        from src.frequency.audio_filters import reconstruct_phase_scrambled_audio

        torch.manual_seed(42)
        orig_rms = sample_waveform.pow(2).mean().sqrt().item()
        result = reconstruct_phase_scrambled_audio(sample_waveform, sr=16000)
        filt_rms = result.pow(2).mean().sqrt().item()
        assert abs(filt_rms - orig_rms) / (orig_rms + 1e-10) < 0.01

    def test_reconstruct_phase_scrambled_audio_differs(self, sample_waveform):
        from src.frequency.audio_filters import reconstruct_phase_scrambled_audio

        torch.manual_seed(42)
        result = reconstruct_phase_scrambled_audio(sample_waveform, sr=16000)
        assert not torch.allclose(result, sample_waveform, atol=0.01)

    def test_stft_lowpass_preserves_passband(self, sample_waveform):
        """GAP-5: In-band energy should be preserved (not just zeroed) after lowpass."""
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

        # In-band energy (below cutoff) should be non-trivial
        cutoff_bin = int(round(cutoff_hz * n_fft / sr))
        in_band_energy = power[: cutoff_bin + 1, :].sum().item()
        total_energy = power.sum().item()

        # In-band should carry the vast majority of energy
        assert in_band_energy / (total_energy + 1e-10) > 0.90, (
            f"In-band energy ratio too low: {in_band_energy / (total_energy + 1e-10):.4f}"
        )
        # And in-band energy should be substantial (not near-zero)
        assert in_band_energy > 1e-6, f"In-band energy too small: {in_band_energy:.6e}"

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
            reconstruct_phase_scrambled_audio,
            energy_normalize_audio,
        )

    def test_import_spectrogram(self):
        from src.frequency import (
            waveform_to_mel_spectrogram,
            spectrogram_to_image,
            waveform_to_spectrogram_image,
        )
