# Phase 15: Final Critical Audit (5-Agent)

Five independent audit agents deployed:
1. **Plan acceptance criteria** — task-by-task verification against IMPLEMENTATION_PLAN.md
2. **Function signature & call-site** — API contract correctness across all files
3. **Config & CLI wiring** — argument/config field tracing end-to-end
4. **Data pipeline correctness** — tensor shape/dtype/value tracing through 5 flows
5. **Test suite gap analysis** — coverage vs plan, suspicious tests, dangerous untested paths

## Plan Compliance Summary

All 13 plan tasks PASS at the function/acceptance-criteria level. No dropped requirements.
Documented deviations (Fig 2 gap decomposition, refactored helpers, additional CLI flags) are all improvements.

## Findings Requiring Code Fixes

### CRITICAL

**C1. `--all_layers` flag parsed but IGNORED in `run_align_triangle.py`**
- File: `run_align_triangle.py:301-303`
- The `--all_layers` flag is added to argparse but the main loop unconditionally calls `load_and_process_llm(llm_path, layer="mean")` — the flag is never checked.
- Fix: Either implement per-layer triangle alignment or remove the dead flag.

**C2. 6 of 8 YAML config sections are decorative — never read by any script**
- Files: `configs/experiments.yaml`, `run_experiments.py`, `scripts/run_all_filtered_embeddings.sh`
- Only `defaults` and `E4_spectrogram_bridge` are read. `datasets`, `models`, `prompts`, `E1_band_sweep`, `E2_phase_magnitude`, `E5_freq_native` are never loaded.
- The shell script hardcodes all cutoffs. `run_experiments.py` hardcodes LLM subdirectory names.
- Impact: User editing the YAML expects behavior changes but nothing happens.
- Fix: Add clear comments in YAML marking sections as reference-only / not wired.

**C3. `E4_spectrogram_bridge.scaling` config field is dead**
- File: `configs/experiments.yaml:68`, `src/frequency/spectrogram.py:44`
- Config defines `scaling: "log"` but code always applies `torch.log1p()` unconditionally.
- Fix: Document as hardcoded in YAML comments.

### HIGH

**H1. `_safe_normalize` duplicated across two scripts**
- Files: `run_align_filtered.py:55-75`, `run_align_triangle.py:55-74`
- Identical function copy-pasted. Bug fix in one won't propagate to the other.
- Fix: Move to `src/utils/alignment_helpers.py` and import from both scripts.

**H2. Unused imports**
- `import numpy as np` in `src/frequency/audio_filters.py:11` — `np.` never used
- `import re` in `scripts/plot_results.py:21` — `re.` never used
- `energy_normalize_audio` imported but never called in `run_embed_filtered.py:49`
- Fix: Remove all three.

**H3. `remove_outliers` `max_threshold` parameter is computed but unused**
- File: `src/utils/metrics.py:345-358`
- The parameter updates a local variable that is never used for clamping.
- Fix: Remove the dead parameter and its logic.

**H4. No test for `load_raw_input()` — the first function in the data pipeline**
- File: `run_embed_filtered.py:206-236`
- This function does PIL→tensor, stereo→mono, resampling. Zero test coverage.
- A bug here silently corrupts all downstream embeddings.
- Fix: Add tests for both vision and audio paths.

**H5. No integration test comparing `original` filtered alignment to baseline**
- The plan explicitly requires cosine sim > 0.999 between `original` intervention embeddings and baseline.
- `run_align_filtered.py` uses `_safe_normalize` while `run_align.py` uses `F.normalize` — could produce systematic score differences.
- Fix: Add synthetic integration test confirming filtered-original matches baseline alignment.

### MEDIUM

**M1. `defaults.k_values` config field is never used**
- File: `configs/experiments.yaml:6`
- Only `primary_k` is read. `k_values` list is decorative.
- Fix: Comment as reference-only.

**M2. `load_results()` glob pattern `alignment_*.csv` could ingest triangle CSVs if misnamed**
- File: `scripts/plot_results.py:71`
- Triangle CSVs named `triangle_alignment_*.csv` won't match. But a user naming their triangle output `alignment_triangle.csv` would cause silent data mixing.
- Fix: Document the naming convention; low priority.

**M3. Dead code: `log_dataset_info()` defined but never called in production**
- File: `src/tracking/checksums.py:91`
- Tested but never wired into any pipeline script.
- Fix: Document as available utility; no code change needed.

**M4. Boolean CLI flag pattern in `run_embed_filtered.py` is fragile**
- File: `run_embed_filtered.py:478-531`
- `--skip_existing` + `--no_skip_existing` manual toggle pattern. Works but confusing.
- Fix: No code change — documenting as known UX limitation.

### LOW / INFO

- `align.py:pair()` iterates over unordered set (old code path, not used by filtered pipeline)
- `processor` variable unused in `run_embed_filtered.py:571` (correct behavior, processor bypassed)
- `scipy.stats.linregress` imported inside loop in `plot_results.py:785` (Python caches, no perf issue)
- Dead methods in `BaseEmbeddingExtractor` (extensibility hooks, not bugs)
- `butterworth_bandpass` and `decompose_stft_phase_magnitude` only called in tests (utility functions)

## Data Flow Audit Result

5 complete flows traced (image lowpass, audio highpass, phase scrambled, spectrogram bridge, CSV→plot).
**0 data-corrupting issues found.** All tensor shapes, dtypes, filename pairing, energy normalization,
L2 normalization, and CSV schemas are correct and compatible.

## Test Suite Status

311 passed, 2 skipped, 0 failures.

Top 5 most dangerous untested paths:
1. No integration test for `original` intervention vs baseline alignment equivalence
2. `load_raw_input()` completely untested
3. `run_embed_filtered.py::main()` end-to-end untested  
4. `run_align_triangle.py::main()` untested (only helper functions tested)
5. `plot_results.py::main()` CLI entry point untested
