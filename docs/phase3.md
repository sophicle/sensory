# Phase 3: Alignment Computation Pipeline

## Scope

Create `run_align_filtered.py` — a script that computes alignment (mutual-kNN with bootstrap CIs, and linear CKA) between filtered sensory encoder embeddings and LLM generative representations across all intervention conditions. Produces a comprehensive CSV with one row per (LLM, prompt, encoder, intervention, layer, metric) combination. Also create unit tests with synthetic `.pt` files.

## Pre-requisites

- Phase 1 complete (`bootstrap_alignment()` in `src/utils/metrics.py`)
- Phase 2 complete (filtered embeddings saved in structured directory hierarchy)
- Existing: `src/utils/align.py` (`load_pt_embeddings`, `prepare_features`), `src/utils/metrics.py` (`AlignmentMetrics`, `remove_outliers`, `bootstrap_alignment`)

## Files to Create (2 new)

| # | File | Purpose |
|---|------|---------|
| 1 | `run_align_filtered.py` | CLI script: load paired embeddings, compute alignment with bootstrap CIs, output CSV |
| 2 | `tests/test_align_filtered.py` | Unit tests with synthetic .pt files in tmpdir |

## Files to Modify (0)

No existing files need modification.

---

## Detailed Task Breakdown

### Task 3.1 — `run_align_filtered.py` (~250-300 lines)

**CLI Args:**
```
--llm_run_dir     (required) e.g. "runs/wit_imagine"
--filtered_dir    (required) e.g. "runs/wit_filtered"
--output          (default "results/alignment_filtered.csv")
--k               (default 10)
--bootstrap_n     (default 1000)
--bootstrap_ci    (default 0.95)
--all_layers      (flag) include per-layer scores
--device          (default "cuda", auto-fallback to "cpu")
--outlier_q       (default 0.95)
```

**Helper functions:**

- `parse_llm_dirname(name)` — e.g. `"Qwen3_4B_tokens128_see_prompt"` → `("qwen3_4b", "see_prompt")`
- `parse_filtered_dirname(name)` — e.g. `"dinov2-base_lowpass_0.10"` → `("dinov2-base", "lowpass", "0.10")`
- `infer_dataset(path_str)` — infers `"wit"` or `"audiocaps"` from path
- `infer_modality(encoder_name)` — `"vision"` or `"audio"` from encoder name
- `process_sensory_embeddings(emb_dict)` — squeeze, mean-pool tokens → (D,)
- `process_llm_embeddings(emb_dict)` — squeeze, mean over tokens → (L, D)

**Output CSV columns:**
```
llm_model, prompt_type, dataset, encoder, modality,
intervention_type, intervention_param,
layer, metric, score, ci_low, ci_high, bootstrap_std, n_samples
```

**Key design decisions:**
- Reuse `load_pt_embeddings` from `src/utils/align.py`
- Device configurable, auto-fallback to CPU if CUDA unavailable
- Bootstrap for mutual-kNN only; CKA without bootstrap (for speed)
- Handles both `_filtered/` and `_spectrogram_bridge/` directories

### Task 3.2 — `tests/test_align_filtered.py` (~200 lines)

Tests with synthetic `.pt` files in pytest `tmp_path`:

- **TestParseLlmDirname** (~5 tests): Qwen naming patterns
- **TestParseFilteredDirname** (~6 tests): DINOv2/BEATs with various interventions
- **TestAlignmentComputation** (~5 tests): end-to-end with synthetic embeddings, CSV structure, score ranges, per-layer + mean-layer
- **TestDeviceFallback** (~2 tests): CPU mode, auto-fallback

---

## Execution Order

```
1. Create run_align_filtered.py with all helpers and main()
2. Create tests/test_align_filtered.py with synthetic .pt fixtures
3. Run tests, fix any issues
```

## Acceptance Criteria

1. `parse_llm_dirname()` correctly parses all Qwen naming patterns
2. `parse_filtered_dirname()` correctly parses all filtered dir naming patterns
3. End-to-end test: loads synthetic `.pt` files, computes alignment, writes CSV with correct columns
4. CSV scores for mutual-kNN are in [0, 1]
5. Per-layer and mean-layer rows present when `--all_layers` is set
6. CPU-only execution works
7. All existing tests (88) continue to pass
8. (Integration, deferred): `original` intervention scores match baseline `run_align.py`
