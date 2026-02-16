# Phase 5: Spectrogram Bridge Three-Way Alignment

## Overview
Create `run_align_triangle.py` — computes three-way pairwise alignment for the
spectrogram bridge experiment (E4), measuring how audio content represented through
different encoders (BEATs native vs spectrogram-DINOv2) aligns with LLM generative
representations.

## Three Pairs
1. **BEATs ↔ LLM**: Native audio encoder vs LLM (baseline)
2. **Spectrogram-DINOv2 ↔ LLM**: Audio-as-image via spectrogram through vision encoder vs LLM
3. **BEATs ↔ Spectrogram-DINOv2**: Encoder-to-encoder alignment (no LLM)

## Design
- Reuses `load_pt_embeddings` from `src/utils/align.py`
- Reuses `process_sensory_embeddings`, `process_llm_embeddings` from `run_align_filtered.py`
- Reuses `bootstrap_alignment`, `AlignmentMetrics`, `remove_outliers` from `src/utils/metrics.py`
- Supports `--all_layers` for per-layer LLM analysis
- Optional band-filtered spectrogram conditions via `--include_filtered`
- Output: `results/triangle_alignment.csv`

## CSV Schema
```
pair, llm_model, prompt_type, dataset, intervention_type, intervention_param,
layer, metric, score, ci_low, ci_high, bootstrap_std, n_samples
```

Where `pair` is one of: `beats_llm`, `spectrogram_llm`, `beats_spectrogram`.

## Testing Strategy
- Synthetic `.pt` files in `tmp_path` mimicking three embedding directories
- Test all three pair computations produce valid alignment scores
- Test CSV output schema
- Test `--all_layers` produces per-layer rows
- Test with missing directories gracefully skipped

## Files
- `docs/phase5.md` (this file)
- `run_align_triangle.py`
- `tests/test_align_triangle.py`
