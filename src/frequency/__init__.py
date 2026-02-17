"""
Frequency intervention modules for cross-modal sensory grounding experiments.

Provides image (2D FFT), audio (STFT), and spectrogram filtering functions.
"""

from .image_filters import (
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
from .audio_filters import (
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
from .spectrogram import (
    waveform_to_mel_spectrogram,
    spectrogram_to_image,
    waveform_to_spectrogram_image,
)
