# Phase 10: Pre-Experiment Readiness Audit

## Overview

Phase 10 is a comprehensive readiness audit conducted by 4 parallel agents that
exhaustively compared the full codebase against `IMPLEMENTATION_PLAN.md`. The audit
found **no critical scientific bugs** -- the pipeline is fundamentally sound. However,
several robustness and operational issues were identified and fixed before the
experiment launch.

Test suite after Phase 10: **282+ collected, all passing**.

---

## Code Fixes (F1-F8)

### F1 [HIGH]: Baseline verification skipped when `--skip_align` is set

- **File:** `run_experiments.py:68-99`
- **Problem:** The implementation plan treats baseline verification as a prerequisite
  check (Phase 0), not part of the alignment phase. However, `--skip_align` disabled
  both the verification AND the filtered alignment computation, because baseline
  verification commands were inside the `if not args.skip_align` guard.
- **Fix:** Added a new `--skip_baseline` CLI flag. Baseline verification commands are
  now emitted in a separate block controlled by `--skip_baseline`, independent of
  `--skip_align`. Users who have already validated baselines can skip them with
  `--skip_baseline`, while `--skip_align` only skips the filtered alignment and
  triangle computations.

### F2 [HIGH]: Triangle script has no error handling around alignment calls

- **File:** `run_align_triangle.py:383-435`
- **Problem:** The `n_errors` counter at line 323 was initialized but never
  incremented. If an alignment computation failed (e.g., dimension mismatch), the
  entire script would crash.
- **Fix:** Wrapped the three `align_pair` calls in try/except blocks. On failure,
  `n_errors` is incremented, a warning is printed, and the loop continues to the
  next spectrogram directory.

### F3 [HIGH]: `--save_inputs` defaults to True -- disk flooding risk

- **File:** `run_embed_filtered.py:469`
- **Problem:** With ~40 conditions x ~1000 samples, this would generate ~40K artifact
  files (images/audio/freq viz), producing ~50+ GB of artifacts beyond the ~31 GB of
  embeddings.
- **Fix:** Changed `--save_inputs` default to `False`. Changed `--save_freq_viz`
  default to `False`. Users must opt in with `--save_inputs` / `--save_freq_viz`.
  Updated `scripts/run_all_filtered_embeddings.sh` accordingly (F8).

### F4 [MEDIUM]: Energy normalization silently produces all-zero result

- **File:** `src/frequency/image_filters.py:72-85`, `src/frequency/audio_filters.py:19-38`
- **Problem:** When a highpass filter removes all energy (e.g., highpass on a DC-only
  image), `filt_rms <= 1e-10`, so `scale = 1.0`, and the result remains zero. The
  function silently returned a zero tensor with no indication.
- **Fix:** Added `logging.warning()` in both `_energy_normalize` (image) and
  `energy_normalize_audio` when the filtered signal is effectively zero-energy.

### F5 [MEDIUM]: Config load failure silently returns empty dict

- **File:** `run_embed_filtered.py:415-421`
- **Problem:** `_load_config()` catches ALL exceptions and returns `{}`. A YAML syntax
  error would silently use wrong defaults.
- **Fix:** Added `logging.warning()` when config parsing fails, including the
  exception message.

### F6 [MEDIUM]: No test verifies conjugate symmetry produces real-valued output

- **File:** `tests/test_frequency.py`
- **Problem:** `reconstruct_phase_scrambled` and `reconstruct_magnitude_only` enforce
  conjugate symmetry, but no test verified the imaginary residual is negligible.
- **Fix:** Added `test_reconstruct_magnitude_only_conjugate_symmetry` and
  `test_reconstruct_phase_scrambled_conjugate_symmetry` tests that verify the ifft2
  imaginary residual is < 1e-5.

### F7 [MEDIUM]: `spectrogram_highpass` implemented but never exercised

- **File:** `scripts/run_all_filtered_embeddings.sh`
- **Problem:** The code supports `spectrogram_highpass_<hz>hz` but the shell script
  only runs `spectrogram_lowpass`.
- **Decision:** This is intentional. For the spectrogram bridge experiment (E4),
  lowpass is the scientifically meaningful condition -- it tests whether low-frequency
  audio content (which produces visible spectrogram structure) drives DINOv2 alignment.
  Highpass spectrogram conditions would produce near-blank spectrograms at low cutoffs,
  which is not informative. Documented here as a design decision, not a bug.

### F8 [MEDIUM]: Shell script should be explicit about `--no_save_inputs`

- **File:** `scripts/run_all_filtered_embeddings.sh`
- **Fix:** After the F3 fix (defaults changed to False), the shell script no longer
  needs explicit `--no_save_inputs`. However, a comment was added at the top of the
  script noting that input artifact saving is off by default and can be enabled with
  `--save_inputs` if needed for debugging.

---

## Documented Design Decisions (D1-D8)

These items were flagged by auditors but are confirmed correct by design.

### D1: E5 (frequency-native encoders) has zero implementation

E5 (gfnet-h-b) is defined only as a config placeholder (IMPLEMENTATION_PLAN.md lines
253-258). No tasks or code exist for it. This is intentional future work and is not
required for the current experiment set (E1-E4).

### D2: Butterworth filter mode is never exercised in experiments

The YAML config lists `filter_modes: ["hard", "butterworth"]`, and the image filter
code supports both. But experiments only use the default `hard` mode
(`primary_filter_mode: "hard"` in config). The Butterworth mode exists as a
cross-validation option for future sensitivity analysis.

### D3: Shell script cutoffs are hardcoded, not read from YAML

By design. The YAML is the source of truth for documentation; the shell script is the
source of truth for execution. The plan's own shell snippet also hardcodes cutoffs.

### D4: `reconstruct_phase_scrambled` does randomization, not true permutation

The function draws random phases with conjugate symmetry rather than strictly permuting
original phase values. This is a common and valid approach -- the scientific goal of
destroying phase coherence is achieved regardless of whether phases are randomized or
permuted.

### D5: `prepare_for_dino` does not clamp inputs to [0,1]

By design. Clamping would discard information and introduce a confound. DINOv2 can
process out-of-range inputs (they become out-of-distribution, which is the
experimental condition being measured).

### D6: `energy_matched_shuffle` and `time_reverse` skip energy normalization

Both are unitary transforms that exactly preserve signal energy. Normalization is
unnecessary and would be a no-op.

### D7: Bootstrap uses same seed=42 for all pairs

All `bootstrap_alignment` calls use the default `seed=42`. This means the same
bootstrap indices are used for every (sensory, LLM) pair. This is acceptable for
reproducibility and does not introduce bias since the bootstrap is over sample indices,
not model parameters.

### D8: `--all_layers` flag accepted but unused in triangle script

`run_align_triangle.py` always loads mean-layer LLM embeddings. The `--all_layers`
flag is parsed but has no effect. This is a placeholder for future per-layer analysis.

---

## Verified Correct (not bugs)

The following items were inspected and confirmed correct:

- All 9 image filters, 9 audio filters, 3 spectrogram functions match plan specs
- Radial frequency grid formula: `rho = sqrt(u^2 + v^2) / sqrt((H//2)^2 + (W//2)^2)`
- `gaussian_blur_matched` sigma formula: `sigma = 1 / (2*pi*cutoff*max(H,W))`
- GriffinLim `power=1` (Phase 9 fix) confirmed correct
- Spectrogram `log(1+S)` scaling confirmed correct
- BEATs receives raw waveform + padding mask as specified
- DINOv2 ImageNet normalization constants correct
- Conjugate symmetry enforcement in `reconstruct_magnitude_only` and
  `reconstruct_phase_scrambled` both correct
- Filename-based pairing works correctly for both WiT and AudioCaps
- L2 normalization, outlier clamping, and feature processing consistent between
  `align.py` and `alignment_helpers.py`
- Config YAML is a 100% match with the plan
- Shell script covers all conditions from the plan
- Plot script produces all 5 figure types + summary statistics CSV
