# Phase 12: Comprehensive Pre-Experiment Audit & Fixes

## Audit Methodology
Four specialized subagents performed line-by-line verification of the entire codebase against `IMPLEMENTATION_PLAN.md` as ground truth:
1. Signal processing correctness (image_filters, audio_filters, spectrogram, metrics)
2. Pipeline correctness (embed_filtered, align_filtered, align_triangle, embedders)
3. Visualization & statistics (plot_results, test coverage)
4. Integration & orchestration (experiments, shell scripts, config, tracking, all tests)

## Findings

### F1 [CRITICAL]: `plot_gap_decomposition` plots raw scores, not Δ
- **File:** `scripts/plot_results.py:287-318`
- **Description:** Plan says Figure 2 should plot Δ(α) = Align_vis↔LLM − Align_aud↔LLM at each cutoff. The function instead plots raw alignment curves per modality. Y-axis says "Alignment score" not "Δ". Vision (0–1 normalized) and audio (500–16000 Hz) are overlaid on the same axes with incompatible x-scales.
- **Fix:** Rewrite to plot each modality's lowpass curve in separate subplots (one row per modality), compute Δ at the original condition as a reference. Add propagated CI for Δ reference.

### F2 [HIGH]: `plot_frequency_curves` overlays incompatible x-scales
- **File:** `scripts/plot_results.py:152-200`
- **Description:** Vision (normalized 0.05–1.0) and audio (Hz 500–16000) are plotted on the same axes. The `hz_scale` variable is overwritten by whichever modality runs last. Vision points are crammed near x=0 when audio sets log scale.
- **Fix:** Separate subplots per modality within each LLM panel — a 2×N grid (modality × LLM).

### F3 [HIGH]: No test verifying log(cutoff) regression
- **File:** `tests/test_plot_results.py`
- **Description:** Phase 11 fixed decay slope to use log(cutoff), but no test verifies this. Existing test only checks slope is non-NaN.
- **Fix:** Add test with known log-linear data, verify slope matches expected value.

### F4 [MEDIUM]: Summary statistics missing gap Δ(α) column
- **File:** `scripts/plot_results.py:671-764`
- **Description:** Plan says summary statistics should include "Gap decomposition: Δ(α) at each cutoff." The function only computes per-modality stats.
- **Fix:** After computing per-modality rows, compute Δ = vision_score − audio_score at original condition.

### F5 [MEDIUM]: Log scale not applied for normalized cutoffs
- **File:** `scripts/plot_results.py:197-198`
- **Description:** Plan says "X-axis: frequency cutoff (log scale)" unconditionally. Code only sets log scale for Hz values.
- **Fix:** Apply log scale for all frequency curves.

### F6 [MEDIUM]: Audio bandpass silently produces garbage for normalized cutoffs
- **File:** `run_embed_filtered.py:357-361`
- **Description:** `bandpass_0.10_0.50` for audio passes 0.1 Hz and 0.5 Hz, producing near-silence.
- **Fix:** Add validation warning when audio bandpass Hz values seem unreasonably low (< 10 Hz).

### F7 [MEDIUM]: Spectrogram-bridge modality mislabeled as "vision"
- **File:** `run_align_filtered.py:315`, `src/utils/alignment_helpers.py:150-157`
- **Description:** `infer_modality("dinov2-base")` returns "vision" for spectrogram-bridge dirs.
- **Fix:** Override modality to "spectrogram_bridge" when intervention_type starts with "spectrogram".

### F8 [MEDIUM]: `run_experiments.py` figure generation not gated by skip flag
- **File:** `run_experiments.py:153-169`
- **Description:** Figure generation commands are unconditionally added. If results CSVs don't exist, `plot_results.py` will crash.
- **Fix:** Add `--skip_figures` flag.

### F9 [MEDIUM]: `test_reconstruct_phase_scrambled` near-tautological
- **File:** `tests/test_frequency.py:130-139`
- **Description:** Only checks shape and isfinite. Doesn't verify magnitude is preserved.
- **Fix:** Add assertion that magnitude spectrum is approximately preserved.

### F10 [LOW]: `verify_setup.py` not accumulating `all_ok` for shards/HF_TOKEN/baseline checks
- **File:** `scripts/verify_setup.py:81, 90, 99-105`
- **Fix:** Use `all_ok &= check(...)` for all checks.

### F11 [LOW]: `ArtifactSaver.save_freq_magnitude/phase` don't increment viz count
- **File:** `src/tracking/artifacts.py:157-207`
- **Fix:** Add `self._increment_viz_count()` after each save.

### F12 [LOW]: `compute_summary_statistics` silent fallback to linear regression
- **File:** `scripts/plot_results.py:742-743`
- **Fix:** Return NaN instead of falling back to linear regression.

### F13 [LOW]: `plot_controls` missing log scale on x-axis
- **File:** `scripts/plot_results.py:599-651`
- **Fix:** Add `ax.set_xscale("log")` for consistency.

### F14 [LOW]: `plot_phase_magnitude` negative yerr from noisy CIs
- **File:** `scripts/plot_results.py:398-399`
- **Fix:** Add `max(0, ...)` guard.

### F15 [LOW]: Bootstrap CI `hi` index edge case for n_bootstrap=1
- **File:** `src/utils/metrics.py:413`
- **Fix:** Clamp `hi` to `n_bootstrap - 1`.

### F16 [LOW]: Comment says "Figure 5", plan says "Figure 6"
- **File:** `scripts/plot_results.py:562`
- **Fix:** Update comment.

## Design Decisions (no code changes)
- D1: `bootstrap_alignment` extra `seed` parameter — more flexible than spec, not a bug
- D2: Controls hardcoded to vision-only — correct since blur/shuffle are image-only
- D3: `--experiment` CLI arg omitted from run_embed_filtered.py — deliberate per Phase 8
- D4: `run_align_triangle.py` hard-codes `dataset: "audiocaps"` — correct for audio-only experiment
