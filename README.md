<h1 align="center">Words That Make Language Models Perceive</h1>

<h3 align="center"><a href="https://arxiv.org/abs/2510.02425" style="color: #E34F26;">Paper</a>&nbsp&nbsp&nbsp&nbsp&nbsp&nbsp&nbsp&nbsp&nbsp&nbsp&nbsp
<a href="https://www.sophielwang.com/sensory" style="color: #2088FF;">Project Page</a><br></h3>
<h5 align="center">
<a href="https://www.sophielwang.com/" style="color: #3178C6;">Sophie L. Wang</a> &nbsp&nbsp&nbsp&nbsp&nbsp
<a href="https://web.mit.edu/phillipi/" style="color: #4EAA25;">Phillip Isola</a> &nbsp&nbsp&nbsp&nbsp&nbsp
<a href="https://briancheung.github.io/" style="color: #E34F26;">Brian Cheung</a>
</h5>

## Overview

This codebase implements the **frequency-resolved alignment experiments** from
the paper. It measures how LLM generative ("imagine") representations align
with sensory encoder embeddings (DINOv2 for vision, BEATs for audio) under
controlled frequency interventions.

**Pipeline:** filter raw inputs &rarr; encode through sensory models &rarr; compute alignment (mutual k-NN + linear CKA) &rarr; visualize results.

Four experiments probe different aspects of this alignment:

| Experiment | Research question | Modality | Key interventions |
|---|---|---|---|
| **E1** Band sweep | Which frequency bands drive alignment? | Vision + Audio | `lowpass_*`, `highpass_*` |
| **E2** Phase vs magnitude | Is alignment carried by phase or magnitude? | Vision + Audio | `magnitude_only`, `phase_only`, `phase_scrambled` |
| **E3** Controls | Is the effect frequency-specific (not generic degradation)? | Vision + Audio | `blur_*`, `shuffle`, `time_reversed` |
| **E4** Spectrogram bridge | Can audio be grounded through the visual pathway? | Audio-as-image | `spectrogram`, `spectrogram_lowpass_*` |

---

## Quick Start

```bash
# 1. Generate filtered embeddings (e.g., lowpass at 0.10 normalized cutoff)
python run_embed_filtered.py --model facebook/dinov2-base --dataset wit \
    --intervention lowpass_0.10

# 2. Compute alignment against LLM representations
python run_align_filtered.py \
    --llm_run_dir runs/wit_imagine \
    --filtered_dir runs/wit_filtered \
    --output results/alignment_vision.csv

# 3. Generate figures and summary statistics
python scripts/plot_results.py --input results/ --output figures/
```

To run the full experiment suite across all conditions, use `python run_experiments.py` or `bash scripts/run_all_filtered_embeddings.sh`.

---

## Installation

```bash
git clone https://github.com/sophicle/sensory.git
cd sensory
conda env create -f environment.yml
conda activate sensory
```

## Setup

### AudioCaps 2.0

Place `audiocaps_raw_audio/`, `test.csv`, `train.csv`, `val.csv` in `downloads/audiocaps_data/`. Shard the test set:

```bash
python src/datasets/shard_audiocaps.py
```

### BEATs Pre-trained Model

Download `BEATs_iter3` from the [BEATs GitHub repository](https://github.com/microsoft/unilm/blob/master/beats/README.md) and place it in `downloads/beats_models/`. Then clone the BEATs source and add it to your path:

```bash
git clone https://github.com/microsoft/unilm.git
export PYTHONPATH=$PYTHONPATH:/path/to/unilm/beats
```

### Hugging Face Authentication

Some models require HF Hub authentication:

```bash
export HF_TOKEN="your_token_here"
```

---

## Baseline Embeddings (Prerequisites)

Before running frequency experiments, generate baseline LLM and sensory encoder embeddings:

```bash
# LLM embeddings
python run_embed.py --model Qwen/Qwen3-4B --dataset wit --tokensize 128 --prompt imagine
python run_embed.py --model Qwen/Qwen3-14B --dataset audiocaps

# Sensory encoder embeddings
python run_embed.py --model facebook/dinov2-base --dataset wit
python run_embed.py --model beats/BEATs_iter3 --dataset audiocaps
```

Outputs are saved under `runs/<dataset>_imagine/` (LLMs) and `runs/<dataset>_sensory_encoders/` (encoders).

---

## Pipeline Reference

### Stage 1: Filtered Embedding Extraction

`run_embed_filtered.py` applies frequency interventions to raw inputs (images or audio waveforms) before encoding through sensory models, then saves embeddings as `.pt` files.

#### Intervention strings

| String | Description |
|---|---|
| `original` | No filtering (control baseline) |
| `lowpass_0.10` | Image lowpass at normalized cutoff 0.10 |
| `highpass_0.50` | Image highpass at normalized cutoff 0.50 |
| `bandpass_0.10_0.50` | Image bandpass (normalized cutoffs) |
| `lowpass_2000hz` | Audio lowpass at 2000 Hz |
| `highpass_8000hz` | Audio highpass at 8000 Hz |
| `lowpass_butterworth_0.35` | Butterworth lowpass spot-check (images) |
| `magnitude_only` | Reconstruct from magnitude spectrum only |
| `phase_only` | Reconstruct from phase spectrum only |
| `phase_scrambled` | Keep magnitude, randomly permute phase |
| `blur_0.20` | Gaussian blur matched to cutoff (images) |
| `shuffle` | Energy-matched pixel shuffle (images) |
| `time_reversed` | Reverse waveform in time (audio) |
| `spectrogram` | Mel spectrogram encoded through DINOv2 (audio-as-image) |
| `spectrogram_lowpass_2000hz` | Lowpass audio, then spectrogram bridge |

#### Usage

```bash
python run_embed_filtered.py \
    --model facebook/dinov2-base \
    --dataset wit \
    --intervention lowpass_0.10 \
    [--config configs/experiments.yaml] \
    [--device cuda] \
    [--save_inputs] \
    [--save_freq_viz]
```

**Output:** `.pt` files in `runs/<dataset>_filtered/<model>_<intervention>/` (or `runs/<dataset>_spectrogram_bridge/` for spectrogram conditions).

---

### Stage 2: Alignment Computation

`run_align_filtered.py` computes mutual k-NN (with bootstrap CIs) and linear CKA between filtered sensory embeddings and LLM representations.

```bash
python run_align_filtered.py \
    --llm_run_dir runs/wit_imagine \
    --filtered_dir runs/wit_filtered \
    --output results/alignment_vision.csv \
    [--k 10] \
    [--k_values "5,10,20,50"] \
    [--bootstrap_n 1000] \
    [--all_layers] \
    [--device cuda]
```

Use `--k_values "5,10,20"` to run k-sensitivity ablation (produces rows at each k value). Config defaults (`k=10`, `bootstrap_n=1000`, `bootstrap_ci=0.95`, `outlier_q=0.95`) are loaded from `configs/experiments.yaml`.

**Output CSV columns:** `llm_model`, `prompt_type`, `dataset`, `encoder`, `modality`, `intervention_type`, `intervention_param`, `layer`, `metric`, `score`, `ci_low`, `ci_high`, `bootstrap_std`, `n_samples`, `k`, `bootstrap_n`, `bootstrap_ci`, `outlier_q`.

#### Spectrogram Triangle Alignment (E4)

For the three-way spectrogram bridge experiment:

```bash
python run_align_triangle.py \
    --beats_dir runs/audiocaps_sensory_encoders/BEATs_iter3 \
    --spectrogram_dir runs/audiocaps_spectrogram_bridge \
    --llm_dir runs/audiocaps_imagine \
    --output results/triangle_alignment.csv \
    --include_filtered
```

---

### Stage 3: Visualization

`scripts/plot_results.py` reads alignment CSVs and produces publication-quality figures plus summary statistics.

```bash
python scripts/plot_results.py \
    --input results/ \
    --output figures/ \
    [--triangle results/triangle_alignment.csv] \
    [--summary_output results/summary_statistics.csv]
```

**Generated figures:**

| File | Description |
|---|---|
| `frequency_curves_lowpass.pdf` | Alignment vs lowpass cutoff (vision + audio rows) |
| `frequency_curves_highpass.pdf` | Alignment vs highpass cutoff |
| `gap_decomposition.pdf` | Vision vs audio lowpass curves with cross-modal gap subplot |
| `phase_magnitude.pdf` | Grouped bar chart for E2 conditions |
| `controls.pdf` | Frequency filtering vs generic degradation (vision + audio) |
| `spectrogram_triangle.pdf` | Three-way triangle diagram for E4 |
| `summary_statistics.csv` | Band-AUC, effect size, decay slope per condition |

---

### Full Pipeline Orchestration

**Master runner** (all stages in sequence with prerequisite checks):

```bash
python run_experiments.py          # full pipeline
python run_experiments.py --dry_run  # print commands only
```

**Batch embedding extraction** (all E1/E2/E4 conditions):

```bash
bash scripts/run_all_filtered_embeddings.sh
```

This runs ~50 embedding extraction conditions. Failures are logged but do not abort the remaining conditions.

---

## Supported Models and Datasets

**Language Models (LLMs):** `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B`, `Qwen/Qwen3-14B`, `Qwen/Qwen3-32B`

**Vision encoders:** `facebook/dinov2-base`

**Audio encoders:** `beats/BEATs_iter3`, `beats/BEATs_iter3_plus_AS2M`

**Datasets:** `wit` (image-text), `audiocaps` (audio-text)

To add a new model, implement an embed function in `src/models/embedders.py` and register it in `run_embed.py`. To add a dataset, add a loader in `src/datasets/loaders.py`.

---

## Configuration

`configs/experiments.yaml` contains shared settings:

- **`defaults:`** — read by alignment scripts. Sets `primary_k`, `bootstrap_n`, `bootstrap_ci`, `outlier_q`.
- **`E4_spectrogram_bridge:`** — read by `run_embed_filtered.py`. Sets `n_mels`, `hop_length`, `n_fft`, `target_size`.
- **Other sections** (`datasets`, `models`, `prompts`, `E1_band_sweep`, `E2_phase_magnitude`) — reference-only documentation, not read by any script.

---

## Project Structure

```
sensory/
├── configs/
│   └── experiments.yaml              # experiment config
├── run_embed.py                      # baseline LLM + encoder embedding extraction
├── run_embed_filtered.py             # frequency-filtered embedding extraction
├── run_align.py                      # baseline alignment
├── run_align_filtered.py             # frequency-resolved alignment computation
├── run_align_triangle.py             # three-way spectrogram bridge alignment (E4)
├── run_experiments.py                # master pipeline orchestrator
├── scripts/
│   ├── run_all_filtered_embeddings.sh  # batch runner for all E1/E2/E4 conditions
│   ├── plot_results.py               # visualization and summary statistics
│   ├── setup_data.sh                 # data setup helper
│   └── verify_setup.py              # setup verification
├── src/
│   ├── frequency/                    # frequency intervention modules
│   │   ├── image_filters.py          # 2D FFT filtering (lowpass, highpass, phase/mag)
│   │   ├── audio_filters.py          # STFT + Butterworth audio filtering
│   │   └── spectrogram.py            # mel spectrogram bridge (audio -> image)
│   ├── datasets/                     # dataset loaders
│   ├── models/                       # model loaders + embedding functions
│   ├── tracking/                     # run context, artifact saving, checksums
│   └── utils/                        # alignment helpers, metrics (mutual k-NN, CKA)
├── tests/                            # test suite
├── docs/                             # implementation plan and phase notes
├── downloads/                        # AudioCaps data + BEATs models (not tracked)
└── environment.yml                   # conda environment
```

---

## Testing

```bash
conda activate sensory
pytest tests/ -v
```

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

## Citation

If you use this codebase in your research, please cite:

```
@article{wang2025words,
            title={Words That Make Language Models Perceive},
            author={Wang, Sophie L. and Isola, Phillip and Cheung, Brian},
            journal={arXiv preprint arXiv:2510.02425},
            year={2025},
            url={https://arxiv.org/abs/2510.02425}
          }
```
