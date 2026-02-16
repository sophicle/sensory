# Phase 11: Final Readiness Audit & Fixes

## Overview

Phase 11 is a second comprehensive audit conducted by 4 parallel specialized agents,
each targeting a different domain: (1) signal processing correctness, (2) embedding
and alignment pipeline, (3) orchestration and visualization, (4) runtime readiness
and edge cases. The audit compared the full codebase against `IMPLEMENTATION_PLAN.md`
and verified runtime safety for GPU experiment launch.

**No critical scientific bugs** were found in the core signal processing or alignment
computation. The most significant finding was an incomplete visualization function
(gap decomposition plot missing the per-cutoff curve). Several runtime robustness
issues were fixed.

Test suite after Phase 11: **291+ collected, all passing**.

---

## Code Fixes (F1-F12)

### F1 [HIGH]: Gap decomposition plot is incomplete

- **File:** `scripts/plot_results.py:220-307`
- **Problem:** The plan (lines 680-690) specifies "X-axis: frequency cutoff, Y-axis:
  Delta = Align_vis - Align_aud. Shows how the audio gap varies across frequency."
  The implementation only plotted a single horizontal line for Delta(original). The
  actual per-cutoff gap curve was missing.
- **Fix:** Added per-modality lowpass curve computation. For each cutoff, the function
  now computes Delta = vision_score - audio_score and plots it as a curve with CI
  shading. The original Delta horizontal line is retained as reference.

### F2 [MEDIUM]: Decay slope regression uses linear cutoff instead of log(cutoff)

- **File:** `scripts/plot_results.py:703`
- **Problem:** The plan (line 740) specifies "linear regression of alignment vs
  log(cutoff)". The implementation used `linregress(cutoffs, scores)` with raw cutoffs.
- **Fix:** Changed to `linregress(np.log(cutoffs), scores)` for cutoffs > 0.

### F3 [HIGH]: `gaussian_blur_matched` crashes on cutoff=0

- **File:** `src/frequency/image_filters.py:173-176`
- **Problem:** `cutoff=0` produces `sigma=inf`, and `int(6 * inf + 0.5)` raises
  `OverflowError`. While degenerate, this should be handled gracefully.
- **Fix:** Added early return for `cutoff <= 0`: return a zero tensor (energy-
  normalized, which preserves scale=1.0 from the existing normalization logic).

### F4 [HIGH]: `--skip_existing` does not validate file integrity

- **File:** `run_embed_filtered.py:620-623`
- **Problem:** If a previous run was killed mid-write, a truncated/zero-byte `.pt`
  file would be silently skipped, leading to corrupted data in alignment computations.
- **Fix:** Added file-size check: skip only if the file exists AND has size > 0. If
  the file exists but is zero bytes, delete it and re-process.

### F5 [CRITICAL]: `embed_dino()` missing `torch.no_grad()`

- **File:** `src/models/embedders.py:91-108`
- **Problem:** The baseline `embed_dino()` function does not wrap the forward pass
  in `torch.no_grad()`, unlike `embed_beats()` and `encode_dino_from_tensor()`. This
  wastes GPU memory by computing and storing gradients unnecessarily.
- **Fix:** Wrapped the forward pass in `with torch.no_grad():`.

### F6 [HIGH]: Default device "cuda" without availability check

- **File:** `run_embed_filtered.py:475`
- **Problem:** `--device` defaults to `"cuda"`. If CUDA is unavailable and the user
  doesn't pass `--device cpu`, the script crashes immediately.
- **Fix:** Changed default to `None` with auto-detection in main():
  `device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")`.

### F7 [HIGH]: Corrupted `.pt` files crash `load_pt_embeddings`

- **File:** `src/utils/align.py:25-32`
- **Problem:** `torch.load()` on a corrupted file raises an unhandled exception,
  crashing the entire alignment computation for that directory.
- **Fix:** Added per-file try/except around `torch.load()`. Corrupted files are
  skipped with a warning logged.

### F8 [MEDIUM]: Conjugate symmetry tests are tautological

- **File:** `tests/test_frequency.py`
- **Problem:** The Phase 10 conjugate symmetry tests computed `fft2(result)` then
  `ifft2` and checked imaginary residual. Since `result` is already real (`.real` was
  taken), `fft2` of a real tensor is always conjugate symmetric. The tests verified
  floating-point round-trip, not actual enforcement.
- **Fix:** Replaced with tests that verify the **pre-.real** spectrum has negligible
  imaginary component in ifft2. This is done by recomputing the spectrum construction
  (magnitude * exp(j*phase)) and checking ifft2 imaginary residual directly.

### F9 [MEDIUM]: No magnitude preservation test

- **File:** `tests/test_frequency.py`
- **Problem:** `reconstruct_magnitude_only` should preserve the original Fourier
  magnitude spectrum. No test verified this core scientific property.
- **Fix:** Added test that computes FFT of input and output, and verifies their
  magnitude spectra match within 1% relative error.

### F10 [MEDIUM]: No phase preservation test

- **File:** `tests/test_frequency.py`
- **Problem:** `reconstruct_phase_only` should preserve the original Fourier phase.
  No test verified this.
- **Fix:** Added test that verifies the phase spectrum of the output matches the
  input's phase spectrum (modulo numerical precision).

### F11 [MEDIUM]: No odd-dimension image test for conjugate symmetry

- **File:** `tests/test_frequency.py`
- **Problem:** All image tests use 224x224 (even x even). The conjugate symmetry code
  has special cases for even H/W that were never tested with odd dimensions.
- **Fix:** Added tests for `reconstruct_magnitude_only` and `reconstruct_phase_scrambled`
  with a 63x63 (odd x odd) image tensor.

### F12 [MEDIUM]: Output CSVs silently overwritten

- **Files:** `run_align_filtered.py:408`, `run_align_triangle.py:449`
- **Problem:** Re-running alignment overwrites previous CSV results without warning.
- **Fix:** Added a warning log when the output CSV already exists before overwriting.

---

## Documented Design Decisions / Known Limitations

### D1: `--all_layers` flag in triangle script is a placeholder
The flag is accepted but not implemented. Triangle alignment always uses mean-layer
LLM embeddings. Per-layer triangle analysis is future work.

### D2: Audio bandpass with normalized cutoffs
Using `bandpass_0.10_0.50` (normalized cutoffs) with audio would interpret values as
Hz (0.1-0.5 Hz), which is almost certainly wrong. The shell script never uses this
pattern for audio; it always uses the `bandpass_<lo>hz_<hi>hz` format.

### D3: Butterworth effective order with sosfiltfilt
`scipy.signal.sosfiltfilt` applies the filter forward and backward, effectively
doubling the order. A butter(order=4) with sosfiltfilt gives effective 8th-order
zero-phase response. This is standard practice.

### D4: Vision and audio on same plot axes
The frequency curves plot has vision (normalized cutoffs 0-1) and audio (Hz 500-8000)
on the same axes. This is potentially confusing but matches the plan's Figure 1
specification.

### D5: `encode_dino_from_tensor` does not move result to CPU
The function returns the embedding on the model's device. The caller in
`run_embed_filtered.py` explicitly calls `.cpu()`. This is functionally correct
but the API is slightly fragile.

### D6: Outlier clamping on 3D LLM tensors uses single threshold
`remove_outliers` on `(N, L, D)` tensors computes a single threshold across all
layers. This is consistent with the original `run_align.py` approach.
