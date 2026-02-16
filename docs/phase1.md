# Phase 1: Infrastructure & Frequency Intervention Modules

## Scope

Create the `src/frequency/` module with image filters, audio filters, and spectrogram pipeline. Add bootstrap CI support to metrics. Set up experiment config. Create test suite. Update dependencies.

## Pre-requisites

None — this phase has no dependencies on existing embeddings or datasets.

## Task List (execution order)

| # | Task | File(s) | Est. Lines | Dependencies |
|---|------|---------|-----------|-------------|
| 1 | Update environment.yml | `environment.yml` | +3 lines | None |
| 2 | Create .venv and install deps | (shell) | — | Task 1 |
| 3 | Create image frequency filters | `src/frequency/image_filters.py` | ~220 | Task 2 |
| 4 | Create audio frequency filters | `src/frequency/audio_filters.py` | ~170 | Task 2 |
| 5 | Create spectrogram pipeline | `src/frequency/spectrogram.py` | ~70 | Task 2 |
| 6 | Create module init | `src/frequency/__init__.py` | ~20 | Tasks 3-5 |
| 7 | Add bootstrap CI to metrics | `src/utils/metrics.py` (append) | ~30 | None |
| 8 | Create experiment config | `configs/experiments.yaml` | ~60 | None |
| 9 | Create test infrastructure | `tests/__init__.py`, `tests/conftest.py` | ~40 | Tasks 3-6 |
| 10 | Create frequency filter tests | `tests/test_frequency.py` | ~180 | Tasks 3-6, 9 |
| 11 | Create bootstrap metrics tests | `tests/test_metrics.py` | ~40 | Task 7, 9 |
| 12 | Run all tests, fix issues | (shell) | — | Tasks 10-11 |

## Implementation Details

### Task 1 — environment.yml
Add `scipy>=1.11.0`, `matplotlib>=3.7.0`, `seaborn>=0.13.0` under pip deps. `pyyaml` is already present (6.0.2).

### Task 2 — .venv setup
Create a Python venv, install from environment.yml pip deps (or equivalent pip install). Verify `torch`, `torchaudio`, `scipy`, `matplotlib` are importable.

### Task 3 — image_filters.py (9 functions)
- `fft2_bandpass(image_tensor, low_cutoff, high_cutoff, mode='hard')` — 2D FFT with radial frequency mask
- `fft2_lowpass(image_tensor, cutoff, mode='hard')` — wrapper
- `fft2_highpass(image_tensor, cutoff, mode='hard')` — wrapper
- `gaussian_blur_matched(image_tensor, cutoff)` — Gaussian blur matching Fourier cutoff bandwidth
- `energy_matched_shuffle(image_tensor)` — pixel-position permutation
- `decompose_phase_magnitude(image_tensor)` — returns (magnitude, phase) from 2D FFT
- `reconstruct_magnitude_only(image_tensor)` — magnitude + random phase, IFFT
- `reconstruct_phase_only(image_tensor)` — phase + flat magnitude (mean), IFFT
- `reconstruct_phase_scrambled(image_tensor)` — magnitude + shuffled phase (conjugate-symmetric), IFFT

Key constraints: per-channel operation, energy normalization after every filter, conjugate symmetry for phase scrambling, same dtype/device output.

### Task 4 — audio_filters.py (9 functions)
- `stft_bandpass(waveform, sr, low_hz, high_hz, n_fft=1024, hop_length=512)`
- `stft_lowpass(waveform, sr, cutoff_hz, **kwargs)` — wrapper
- `stft_highpass(waveform, sr, cutoff_hz, **kwargs)` — wrapper
- `butterworth_bandpass(waveform, sr, low_hz, high_hz, order=4)` — scipy IIR filter
- `time_reverse(waveform)` — flip time axis
- `decompose_stft_phase_magnitude(waveform, sr, n_fft, hop_length)` — returns (magnitude, phase)
- `reconstruct_magnitude_only_audio(waveform, sr, n_fft, hop_length, n_iter=32)` — Griffin-Lim
- `reconstruct_phase_only_audio(waveform, sr, n_fft, hop_length)` — phase + flat magnitude, ISTFT
- `energy_normalize_audio(filtered_waveform, original_waveform)` — RMS matching

### Task 5 — spectrogram.py (3 functions)
- `waveform_to_mel_spectrogram(waveform, sr, n_mels, n_fft, hop_length)` — returns `(1, n_mels, T_frames)`
- `spectrogram_to_image(spectrogram_tensor, target_size, colormap)` — returns `(3, target_size, target_size)`
- `waveform_to_spectrogram_image(waveform, sr, target_size, **kwargs)` — convenience compose

### Task 7 — bootstrap_alignment()
Appended to existing `metrics.py`. Takes feature tensors + metric function, returns dict with point estimate, CI bounds, std, and all bootstrap scores.

### Tasks 9-11 — Test suite
- `tests/conftest.py`: Shared fixtures generating synthetic data:
  - `sample_image_tensor`: random `(3, 224, 224)` float tensor
  - `sample_waveform`: 10s sine wave at 440Hz, shape `(1, 160000)`, sr=16000
  - `sample_features`: random `(100, 128)` normalized feature tensors for bootstrap tests
- `tests/test_frequency.py`: Test each filter module's acceptance criteria
- `tests/test_metrics.py`: Test bootstrap CI contains point estimate

## Acceptance Criteria (Phase 1 complete when all pass)

1. `pytest tests/test_frequency.py::TestImageFilters` — lowpass at cutoff=0.2 preserves shape, RMS within 1%, FFT energy above cutoff near-zero
2. `pytest tests/test_frequency.py::TestAudioFilters` — lowpass at 2000Hz preserves duration, RMS after normalization, STFT energy above 2kHz near-zero
3. `pytest tests/test_frequency.py::TestSpectrogram` — 10s audio → 224x224x3 image, pixels in [0,1], valid shape
4. `pytest tests/test_metrics.py` — bootstrap CI contains point estimate for large N
5. `configs/experiments.yaml` parses without error
6. All imports from `src.frequency` succeed
