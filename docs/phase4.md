# Phase 4: Visualization and Analysis Pipeline

## Overview
Create `scripts/plot_results.py` — a comprehensive plotting and analysis script that reads
`results/alignment_filtered.csv` (produced by Phase 3) and generates publication-quality
figures plus summary statistics.

## Figures

| # | Name | Description |
|---|------|-------------|
| 1 | `frequency_curves_{direction}.pdf` | Alignment vs frequency cutoff (lowpass/highpass) with 95% CI shading |
| 2 | `gap_decomposition.pdf` | Δ(α) = Align_vis↔LLM − Align_aud↔LLM vs cutoff |
| 3 | `phase_magnitude.pdf` | Grouped bar chart for original/magnitude/phase/scrambled |
| 4 | `spectrogram_triangle.pdf` | Three-way alignment triangle for spectrogram bridge |
| 5 | `controls.pdf` | Lowpass vs blur vs shuffle — frequency-specificity control |

## Summary Statistics
- `results/summary_statistics.csv`: Band-AUC (trapezoidal), alignment decay slope, gap decomposition per cutoff
- Computed for each (modality, prompt_type, llm_model) grouping

## Design Decisions
- All plot functions accept a DataFrame + output path, making them individually testable
- Use matplotlib with seaborn styling; no interactive backends (Agg only)
- Save both PDF (publication) and PNG (preview) for each figure
- Cutoff axis uses log scale for normalized cutoffs; linear for Hz-based
- Bootstrap CIs rendered as `fill_between` shading
- Colors: consistent palette via seaborn — blue for vision, orange for audio
- Summary stats use `numpy.trapz` for AUC, `scipy.stats.linregress` for slopes

## Testing Strategy
- Tests use synthetic DataFrames mimicking the CSV schema
- Verify each plot function produces files at expected paths without errors
- Verify summary statistics CSV has correct columns and reasonable values
- No pixel-level assertions — just that files are created and non-empty

## Files
- `docs/phase4.md` (this file)
- `scripts/plot_results.py`
- `tests/test_plot_results.py`
