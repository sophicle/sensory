"""
STFT-based and waveform-level audio frequency filtering.

All functions take a waveform tensor of shape (1, T) at a given sample rate
and return a filtered waveform of the same shape.
"""

import logging
import math

import torch

logger = logging.getLogger(__name__)


def _hz_to_bin(hz: float, sr: int, n_fft: int) -> int:
    """Convert a frequency in Hz to the nearest FFT bin index."""
    bin_idx = int(round(hz * n_fft / sr))
    return min(bin_idx, n_fft // 2)


def energy_normalize_audio(
    filtered_waveform: torch.Tensor, original_waveform: torch.Tensor
) -> torch.Tensor:
    """
    Scale filtered waveform so its RMS matches the original.

    Args:
        filtered_waveform: (1, T) or (T,) tensor.
        original_waveform: (1, T) or (T,) tensor.

    Returns:
        Scaled filtered waveform of same shape.
    """
    orig_rms = original_waveform.float().pow(2).mean().sqrt()
    filt_rms = filtered_waveform.float().pow(2).mean().sqrt()
    if filt_rms > 1e-10:
        scale = orig_rms / filt_rms
    else:
        logger.warning(
            "Audio energy normalization: filtered signal has zero energy. "
            "Output will be zero."
        )
        scale = 1.0
    return filtered_waveform * scale


def stft_bandpass(
    waveform: torch.Tensor,
    sr: int,
    low_hz: float,
    high_hz: float,
    n_fft: int = 1024,
    hop_length: int = 512,
) -> torch.Tensor:
    """
    Apply STFT-based bandpass filter to a waveform.

    Computes the complex STFT, zeros out frequency bins outside [low_hz, high_hz],
    and reconstructs with ISTFT.

    Args:
        waveform: (1, T) float tensor.
        sr: Sample rate in Hz.
        low_hz: Lower frequency bound in Hz.
        high_hz: Upper frequency bound in Hz.
        n_fft: FFT window size.
        hop_length: STFT hop length.

    Returns:
        Filtered waveform (1, T), energy-normalized to match input RMS.
    """
    original_dtype = waveform.dtype
    device = waveform.device
    x = waveform.float()

    # Squeeze to 1D for STFT
    was_2d = x.ndim == 2
    if was_2d:
        orig_len = x.shape[-1]
        x_1d = x.squeeze(0)
    else:
        orig_len = x.shape[-1]
        x_1d = x

    window = torch.hann_window(n_fft, device=device)
    X = torch.stft(
        x_1d, n_fft=n_fft, hop_length=hop_length, window=window, return_complex=True
    )
    # X shape: (n_fft//2 + 1, T_frames)

    n_freq_bins = X.shape[0]
    low_bin = _hz_to_bin(low_hz, sr, n_fft)
    high_bin = _hz_to_bin(high_hz, sr, n_fft)

    # Create frequency mask
    mask = torch.zeros(n_freq_bins, device=device)
    mask[low_bin : high_bin + 1] = 1.0
    X_filtered = X * mask.unsqueeze(-1)

    # ISTFT
    result = torch.istft(
        X_filtered, n_fft=n_fft, hop_length=hop_length, window=window, length=orig_len
    )

    if was_2d:
        result = result.unsqueeze(0)

    result = energy_normalize_audio(result, waveform.float())
    return result.to(original_dtype)


def stft_lowpass(
    waveform: torch.Tensor, sr: int, cutoff_hz: float, **kwargs
) -> torch.Tensor:
    """Low-pass filter: retain frequencies from 0 Hz up to cutoff_hz."""
    return stft_bandpass(waveform, sr, low_hz=0.0, high_hz=cutoff_hz, **kwargs)


def stft_highpass(
    waveform: torch.Tensor, sr: int, cutoff_hz: float, **kwargs
) -> torch.Tensor:
    """High-pass filter: retain frequencies from cutoff_hz up to Nyquist."""
    nyquist = sr / 2.0
    return stft_bandpass(waveform, sr, low_hz=cutoff_hz, high_hz=nyquist, **kwargs)


def butterworth_bandpass(
    waveform: torch.Tensor, sr: int, low_hz: float, high_hz: float, order: int = 4
) -> torch.Tensor:
    """
    Apply a Butterworth IIR bandpass filter.

    Uses scipy.signal.butter + sosfiltfilt for zero-phase filtering.
    This serves as a cross-check against the STFT method.

    Args:
        waveform: (1, T) float tensor.
        sr: Sample rate in Hz.
        low_hz: Lower frequency bound in Hz.
        high_hz: Upper frequency bound in Hz.
        order: Butterworth filter order.

    Returns:
        Filtered waveform (1, T), energy-normalized.
    """
    from scipy.signal import butter, sosfiltfilt

    original_dtype = waveform.dtype
    device = waveform.device
    nyquist = sr / 2.0

    # Clamp to valid range for butter
    low_norm = max(low_hz / nyquist, 1e-6)
    high_norm = min(high_hz / nyquist, 1.0 - 1e-6)

    if low_norm <= 1e-6:
        # Lowpass only
        sos = butter(order, high_norm, btype="low", output="sos")
    elif high_norm >= 1.0 - 1e-6:
        # Highpass only
        sos = butter(order, low_norm, btype="high", output="sos")
    else:
        sos = butter(order, [low_norm, high_norm], btype="band", output="sos")

    x_np = waveform.float().cpu().numpy()
    filtered_np = sosfiltfilt(sos, x_np).copy()
    result = torch.from_numpy(filtered_np).to(device=device, dtype=torch.float32)

    result = energy_normalize_audio(result, waveform.float().to(device))
    return result.to(original_dtype)


def time_reverse(waveform: torch.Tensor) -> torch.Tensor:
    """
    Reverse the waveform along the time axis.

    Control condition: preserves spectrum but destroys temporal structure.

    Args:
        waveform: (1, T) or (T,) float tensor.

    Returns:
        Time-reversed waveform of same shape.
    """
    return waveform.flip(-1)


def decompose_stft_phase_magnitude(
    waveform: torch.Tensor, sr: int, n_fft: int = 1024, hop_length: int = 512
):
    """
    Decompose a waveform into STFT magnitude and phase.

    Args:
        waveform: (1, T) float tensor.
        sr: Sample rate (unused but kept for API consistency).
        n_fft: FFT window size.
        hop_length: Hop length.

    Returns:
        Tuple of (magnitude, phase), each tensors of shape (n_fft//2+1, T_frames).
    """
    device = waveform.device
    x = waveform.float()
    if x.ndim == 2:
        x = x.squeeze(0)

    window = torch.hann_window(n_fft, device=device)
    X = torch.stft(
        x, n_fft=n_fft, hop_length=hop_length, window=window, return_complex=True
    )
    magnitude = X.abs()
    phase = X.angle()
    return magnitude, phase


def reconstruct_magnitude_only_audio(
    waveform: torch.Tensor,
    sr: int,
    n_fft: int = 1024,
    hop_length: int = 512,
    n_iter: int = 32,
) -> torch.Tensor:
    """
    Reconstruct waveform from STFT magnitude only using Griffin-Lim.

    Args:
        waveform: (1, T) float tensor.
        sr: Sample rate.
        n_fft: FFT window size.
        hop_length: Hop length.
        n_iter: Number of Griffin-Lim iterations.

    Returns:
        Reconstructed waveform (1, T), energy-normalized.
    """
    import torchaudio

    original_dtype = waveform.dtype
    device = waveform.device
    x = waveform.float()
    orig_len = x.shape[-1]

    if x.ndim == 2:
        x_1d = x.squeeze(0)
    else:
        x_1d = x

    window = torch.hann_window(n_fft, device=device)
    X = torch.stft(
        x_1d, n_fft=n_fft, hop_length=hop_length, window=window, return_complex=True
    )
    magnitude = X.abs()

    # Griffin-Lim expects (freq_bins, time_frames) spectrogram.
    # power=1 tells GriffinLim the input is a magnitude spectrogram (not power).
    # The default power=2 would assume magnitude^2, producing incorrect output.
    griffin_lim = torchaudio.transforms.GriffinLim(
        n_fft=n_fft,
        hop_length=hop_length,
        n_iter=n_iter,
        power=1,
        window_fn=torch.hann_window,
    ).to(device)
    result = griffin_lim(magnitude.unsqueeze(0)).squeeze(0)

    # Trim or pad to original length
    if result.shape[-1] > orig_len:
        result = result[..., :orig_len]
    elif result.shape[-1] < orig_len:
        result = torch.nn.functional.pad(result, (0, orig_len - result.shape[-1]))

    result = result.unsqueeze(0)
    result = energy_normalize_audio(result, waveform.float().to(device))
    return result.to(original_dtype)


def reconstruct_phase_scrambled_audio(
    waveform: torch.Tensor, sr: int, n_fft: int = 1024, hop_length: int = 512
) -> torch.Tensor:
    """
    Reconstruct waveform keeping original STFT magnitude but randomly permuting
    phase values across all frequency-time bins.

    Tests whether the specific pattern of spectro-temporal phase relationships
    matters for audio encoder representations, complementing magnitude_only
    (which uses Griffin-Lim iterative phase estimation).

    Args:
        waveform: (1, T) float tensor.
        sr: Sample rate.
        n_fft: FFT window size.
        hop_length: Hop length.

    Returns:
        Reconstructed waveform (1, T), energy-normalized.
    """
    original_dtype = waveform.dtype
    device = waveform.device
    x = waveform.float()
    orig_len = x.shape[-1]

    if x.ndim == 2:
        x_1d = x.squeeze(0)
    else:
        x_1d = x

    window = torch.hann_window(n_fft, device=device)
    X = torch.stft(
        x_1d, n_fft=n_fft, hop_length=hop_length, window=window, return_complex=True
    )
    # X shape: (n_fft//2 + 1, T_frames) — onesided, so ISTFT produces real output

    magnitude = X.abs()
    phase = X.angle()

    # Scramble phase: flatten, permute, reshape
    orig_shape = phase.shape
    flat_phase = phase.reshape(-1)
    perm = torch.randperm(flat_phase.numel(), device=device)
    scrambled_phase = flat_phase[perm].reshape(orig_shape)

    X_new = magnitude * torch.exp(1j * scrambled_phase)

    result = torch.istft(
        X_new, n_fft=n_fft, hop_length=hop_length, window=window, length=orig_len
    )

    result = result.unsqueeze(0)
    result = energy_normalize_audio(result, waveform.float().to(device))
    return result.to(original_dtype)


def reconstruct_phase_only_audio(
    waveform: torch.Tensor, sr: int, n_fft: int = 1024, hop_length: int = 512
) -> torch.Tensor:
    """
    Reconstruct waveform keeping original STFT phase but replacing magnitude
    with a flat constant (mean magnitude).

    Args:
        waveform: (1, T) float tensor.
        sr: Sample rate.
        n_fft: FFT window size.
        hop_length: Hop length.

    Returns:
        Reconstructed waveform (1, T), energy-normalized.
    """
    original_dtype = waveform.dtype
    device = waveform.device
    x = waveform.float()
    orig_len = x.shape[-1]

    if x.ndim == 2:
        x_1d = x.squeeze(0)
    else:
        x_1d = x

    window = torch.hann_window(n_fft, device=device)
    X = torch.stft(
        x_1d, n_fft=n_fft, hop_length=hop_length, window=window, return_complex=True
    )

    magnitude = X.abs()
    phase = X.angle()

    # Replace magnitude with flat constant (mean magnitude)
    flat_mag = magnitude.mean()
    X_new = flat_mag * torch.exp(1j * phase)

    result = torch.istft(
        X_new, n_fft=n_fft, hop_length=hop_length, window=window, length=orig_len
    )

    result = result.unsqueeze(0)
    result = energy_normalize_audio(result, waveform.float().to(device))
    return result.to(original_dtype)
