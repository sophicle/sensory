# Phase 8: Pre-Experiment Audit Fixes

## Overview

Phase 8 addresses all issues identified by a comprehensive 4-agent audit of the
codebase against `docs/IMPLEMENTATION_PLAN.md`. The audit covered:

1. **Phase-by-phase implementation fidelity** — every deliverable in the plan
2. **Test coverage and correctness** — untested functions, edge cases, flaky tests
3. **End-to-end pipeline integration** — every producer/consumer handoff
4. **Deployment readiness** — dependencies, device handling, file paths

## Blockers Fixed

### B1: BEATs top-level import crashes all model loading
- **File:** `src/models/loaders.py:4`
- **Problem:** `from BEATs import BEATs, BEATsConfig` at module level means even
  DINOv2/Qwen loading crashes if BEATs.py is not on `sys.path`.
- **Fix:** Defer BEATs import inside the `if model_name == "beats/BEATs_iter3"` branch.

### B2: Missing `__init__.py` in three subpackages
- **Directories:** `src/models/`, `src/utils/`, `src/datasets/`
- **Problem:** Python cannot resolve `from src.models.loaders import ...` without them.
- **Fix:** Create empty `__init__.py` files.

### B3: Hardcoded `.to("cuda")` in `load_model()`
- **File:** `src/models/loaders.py:12,16`
- **Problem:** No device parameter — crashes on CPU-only machines.
- **Fix:** Add `device` parameter (default auto-detect), propagate through all branches.

### B4: `torch.load()` without `weights_only` / `map_location`
- **Files:** `src/models/loaders.py:9`, `src/utils/align.py:27`
- **Problem:** PyTorch >= 2.0 warns; PyTorch 2.7 defaults `weights_only=True`
  which breaks BEATs checkpoint loading. Missing `map_location` breaks cross-device.
- **Fix:** Add `weights_only=False` for BEATs ckpt, `map_location="cpu"` for
  embeddings in `load_pt_embeddings()`.

### B5: `setup_data.sh` never generates AudioCaps shard CSV
- **File:** `scripts/setup_data.sh`
- **Problem:** `load_dataset_by_name("audiocaps")` reads
  `downloads/audiocaps_data/shards/audiocaps_shard_1.csv` but setup_data.sh
  never calls `shard_audiocaps.py`.
- **Fix:** Add shard generation step to setup_data.sh.

### B6: Triangle CSV overwritten by second LLM subdir
- **File:** `run_experiments.py:113-124`
- **Problem:** Both LLM subdirs write to `results/triangle_alignment.csv`;
  second overwrites first.
- **Fix:** Use per-LLM output files, then merge for plotting.

### B7: `prepare_features()` hardcodes `.cuda()`
- **File:** `src/utils/align.py:18-19`
- **Problem:** Legacy function always calls `.cuda()`, crashes on CPU.
- **Fix:** Add `device` parameter with auto-detect default.

## Critical Gaps Fixed

### G2: Baseline alignment verification missing from orchestrator
- **File:** `run_experiments.py`
- **Problem:** Plan Phase 1 runs `run_align.py` to verify baseline reproduction.
- **Fix:** Add baseline verification step to `build_commands()`.

### G3: Triangle alignment uses pairwise instead of three-way key intersection
- **File:** `run_align_triangle.py`
- **Problem:** Each pair uses its own key intersection, so different pairs may
  use different sample subsets.
- **Fix:** Compute three-way intersection before any pair alignment.

### G4: Spectrogram band-filtered conditions generated but never aligned
- **File:** `run_experiments.py`
- **Problem:** Shell script generates `spectrogram_lowpass_*` embeddings but
  orchestrator doesn't pass `--include_filtered` to triangle commands.
- **Fix:** Add `--include_filtered` flag and point `--spectrogram_dir` at parent.

## Moderate Issues Fixed

### M1: Shell script cutoffs don't match config YAML
- Add comment explaining 1.0 / 16000 omission (equivalent to `original`).

### M4: `run_align_triangle.py` doesn't validate input directories
- Add existence checks matching `run_align_filtered.py`.

### M5: Script-level import from `run_align_filtered` in triangle script
- Move shared helpers (`process_sensory_embeddings`, `process_llm_embeddings`,
  `parse_filtered_dirname`, `parse_llm_dirname`) to `src/utils/alignment_helpers.py`.
- Update imports in both scripts.

### M6: `shard_audiocaps.py` has no `__main__` guard
- Wrap top-level code in `if __name__ == "__main__":` block.

### M8: `pymp` import prints spam on every metrics import
- Suppress the print; use `warnings.warn()` once instead.

### M9: Dead code in `run_embed_filtered.py`
- Remove redundant `if/else` that assigns `row = sample` in both branches.

## Tests Added

### T1: Config defaults fallback
- Test that `run_align_filtered.py:main()` uses YAML defaults when CLI args omitted.

### T2: Round-trip naming consistency
- Test that `get_output_dir()` -> dirname -> `parse_filtered_dirname()` recovers
  the correct encoder and intervention.

### T3: `remove_outliers()` basic coverage
- Test identity at q=1.0, clamping behavior, edge cases.

## Out of Scope (Documented, Not Fixed)

- **G1 (`--experiment` CLI flag):** The per-intervention design is more flexible;
  the shell script already handles experiment grouping.
- **E5 (frequency-native encoders):** Config placeholder only; `timm` not installed.
- **Qwen3-14B OOM on 24GB GPU:** Requires quantization infrastructure beyond scope.
