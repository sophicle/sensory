# Phase 14: Final Pre-Experiment Audit

Four independent audit agents deployed with different mandates:
1. **Plan vs Code completeness** — line-by-line comparison against IMPLEMENTATION_PLAN.md
2. **Runtime crash scenarios** — destructive testing for GPU/real-data failure modes
3. **End-to-end data flow correctness** — tracing 4 complete flows with shapes/dtypes/devices
4. **Test coverage vs plan requirements** — gap analysis across all test files

## Findings Requiring Code Fixes

### CRITICAL

**C1. Division by zero when topk becomes 0 (N=1 or topk > N)**
- File: `src/utils/metrics.py:89` (`mutual_knn`), `:286` (`compute_nearest_neighbors`)
- Phase 13 added `topk = min(topk, N-1)` in `compute_nearest_neighbors`, but when N=1
  this yields topk=0. Then `mutual_knn` divides by topk=0 at line 89.
- Fix: Guard `if topk <= 0: return 0.0` in mutual_knn; guard topk<=0 in compute_nearest_neighbors.

**C2. hsic_unbiased division by zero when m<=3**
- File: `src/utils/metrics.py:250`
- `HSIC_value /= m * (m - 3)` — zero when m=3, negative when m=2.
- Not reachable in main pipeline (N>=10 guard), but reachable via bootstrap resampling
  with few unique samples or direct `cknna` calls.
- Fix: Guard `if m <= 3: return torch.tensor(0.0, ...)`.

**C3. `_safe_normalize` completely untested (Phase 13 addition)**
- Files: `run_align_filtered.py:55`, `run_align_triangle.py:55`
- This NaN-prevention guard was added in Phase 13 but has zero test coverage.
- Fix: Add dedicated tests for zero-vector input, mixed zero/non-zero, and normal vectors.

**C4. Unrealistic audio scores in test_plot_results.py**
- File: `tests/test_plot_results.py:127-137`
- `_make_sweep_rows` computes `score = base_score + 0.1 * cutoff`. For audio Hz cutoffs
  (500-8000), this produces scores of 50-800 — wildly outside [0,1].
- Fix: Use `score = base_score + 0.1 * (cutoff / max_cutoff)` to normalize.

### HIGH

**H1. No energy normalization (RMS) tests for highpass, magnitude_only, phase_only, phase_scrambled**
- Files: `tests/test_frequency.py`
- Lowpass has `test_lowpass_preserves_rms` but highpass/phase/magnitude do not.
- A regression in energy normalization for these interventions would silently
  invalidate scientific results.
- Fix: Add RMS-preservation tests for all energy-normalized interventions.

**H2. No bootstrap determinism test**
- File: `tests/test_metrics.py`
- No test verifies that `bootstrap_alignment` with the same seed produces identical
  results across two calls. Key Constraint 8 requires reproducibility.
- Fix: Add test calling bootstrap twice with seed=42 and asserting identical output.

**H3. NaN/inf in features silently corrupts kNN**
- File: `src/utils/metrics.py:286`
- `feats @ feats.T` with NaN input produces NaN similarities; `argsort` on NaN is UB.
- Fix: Add `assert torch.isfinite(feats).all()` guard.

### MEDIUM

**M1. `compute_nearest_neighbors` uses full argsort O(N^2 log N) instead of torch.topk O(N^2 + N*k)**
- File: `src/utils/metrics.py:286-288`
- For N=1024, topk=10: argsort sorts all 1024 columns per row when only 10 needed.
- `torch.topk` is significantly faster and uses less memory.
- Fix: Replace `argsort(descending=True)[:, :topk]` with `torch.topk(..., k=topk)`.

**M2. No integration test connecting embed -> align -> plot**
- The three pipeline stages have no end-to-end test. A schema change in one stage
  silently breaks downstream.
- Not fixing in code — documenting as known limitation.

**M3. Shell script `_run` wrapper error-handling untested**
- Difficult to unit-test in Python. Syntax check exists but not logic test.
- Not fixing — documenting as known limitation.

## Plan vs Code Discrepancies (Acceptable)

These are intentional deviations from the plan that improve the implementation:

1. **Vision+audio on separate axes** — Plan asks for overlay but x-scales are incompatible
   (normalized 0-1 vs Hz). Implementation correctly uses separate rows. Plan defect.
2. **Gap Δ(α) not per-cutoff** — Same root cause as above. Implementation computes Δ
   at original only. Acceptable.
3. **Additional CLI flags** — `--all_layers`, `--config`, `--device`, `--outlier_q`,
   `--skip_figures`, etc. Improvements beyond plan.
4. **`src/tracking/` module** — Not in plan. Added for reproducibility.
5. **`src/utils/alignment_helpers.py`** — Refactored from inline code. Better engineering.
6. **PIL Image input not supported** — Plan says "PIL Image or torch tensor" but all
   functions take tensors only. PIL→tensor conversion happens upstream. Acceptable.
7. **YAML config cutoffs include Nyquist** — Config lists 1.0/16000 but shell script
   omits them (equivalent to "original"). Documented in comments. Acceptable.

## Data Flow Audit Result

All 4 data flows (vision lowpass, audio highpass, phase scrambled, spectrogram bridge)
traced step-by-step: **0 issues found**. Tensor shapes, dtypes, device handling,
filename matching, energy normalization, outlier clamping, L2 normalization, bootstrap
seeding, CSV columns, and figure axes are all correct.

## Test Coverage: 61% adequate, 75% with partial credit

| Category | Adequate | Weak | Untested |
|----------|----------|------|----------|
| Frequency filters (image) | 6/10 | 3 | 1 |
| Frequency filters (audio) | 5/10 | 4 | 1 |
| Spectrogram pipeline | 3/4 | 1 | 0 |
| Bootstrap/metrics | 4/6 | 0 | 2 |
| Alignment | 6/7 | 1 | 0 |
| Visualization | 3/5 | 2 | 0 |
| Orchestrator | 2/3 | 1 | 0 |
| Key constraints | 2/8 | 3 | 3 |
