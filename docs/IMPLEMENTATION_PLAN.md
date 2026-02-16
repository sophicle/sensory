# Implementation Plan: Frequency-Resolved Kernel Alignment for Cross-Modal Sensory Grounding

> **Purpose**: This document is an end-to-end implementation plan for Claude Code. Follow each task sequentially. Each task includes the exact files to create/modify, the logic to implement, and acceptance criteria. The existing codebase is the `sensory` repo (structure documented below).

---

## Existing Codebase Map

```
sensory/
├── downloads/
│   ├── audiocaps_data/          # AudioCaps audio + CSVs
│   │   ├── audiocaps_raw_audio/ # .wav files
│   │   ├── shards/              # sharded CSVs
│   │   ├── test.csv, train.csv, val.csv
│   └── beats_models/            # BEATs_iter3.pt
├── environment.yml              # conda env "sensory"
├── run_embed.py                 # Entry point for embedding extraction
├── run_align.py                 # Entry point for alignment computation
├── runs/                        # All embeddings are saved here
│   ├── <dataset>_<prompt>/      # LLM embeddings
│   └── <dataset>_sensory_encoders/ # Sensory encoder embeddings
└── src/
    ├── datasets/
    │   ├── loaders.py           # load_dataset_by_name()
    │   └── shard_audiocaps.py
    ├── models/
    │   ├── base.py              # BaseEmbeddingExtractor (generation + hidden states)
    │   ├── embedders.py         # embed_qwen(), embed_beats(), embed_dino()
    │   ├── loaders.py           # load_model()
    │   └── qwen.py              # QwenEmbeddingExtractor
    └── utils/
        ├── align.py             # compute_alignment(), prepare_features(), pair()
        ├── embed.py             # main() orchestrator for run_embed.py
        └── metrics.py           # AlignmentMetrics class (mutual_knn, cka, etc.)
```

**Key conventions already established in the codebase:**
- Embeddings are saved as `.pt` files (one per sample) under `runs/<run_id>/<subdir>/`.
- `run_align.py` loads two directories of `.pt` files, pairs them by filename stem, and computes alignment.
- Sensory encoder embeddings: shape `(1, T_tokens, D)` → mean-pooled to `(1, D)` or `(D,)`.
- LLM generative representations: shape `(1, L_layers, T_gen_tokens, D)` → alignment code averages over tokens to get `(1, L, D)`, then computes per-layer and mean-layer alignment.
- All embeddings are L2-normalized before alignment computation.
- Outlier clamping at 95th percentile of absolute values.
- Mutual k-NN with k=10 is the primary metric.

---

## Phase 1: Infrastructure & Frequency Intervention Modules

### Task 1.1: Create the frequency filtering module for images

**File to create:** `src/frequency/image_filters.py`

```python
"""
2D FFT-based image frequency filtering.

All functions take a PIL Image or torch tensor and return a filtered torch tensor.
Filters operate per-channel on the 2D spatial dimensions.
"""
```

**Functions to implement:**

1. `fft2_bandpass(image_tensor, low_cutoff, high_cutoff, mode='hard')` — Apply 2D FFT, create a radial frequency mask in [low_cutoff, high_cutoff] (normalized 0–1 where 1 = Nyquist corner), apply mask, inverse FFT, return real part. Support `mode='hard'` (binary mask) and `mode='butterworth'` (order-4 Butterworth rolloff).

2. `fft2_lowpass(image_tensor, cutoff, mode='hard')` — Wrapper: bandpass with `low_cutoff=0`.

3. `fft2_highpass(image_tensor, cutoff, mode='hard')` — Wrapper: bandpass with `low_cutoff=cutoff, high_cutoff=1.0`.

4. `gaussian_blur_matched(image_tensor, cutoff)` — Apply Gaussian blur whose effective bandwidth matches the given Fourier low-pass cutoff. Use `sigma ≈ 1 / (2π * cutoff * max(H,W))`.

5. `energy_matched_shuffle(image_tensor)` — Randomly permute pixel positions (destroying spatial structure but preserving pixel statistics and total energy).

6. `decompose_phase_magnitude(image_tensor)` — Return `(magnitude, phase)` from 2D FFT.

7. `reconstruct_magnitude_only(image_tensor)` — FFT, keep magnitude, replace phase with `Uniform(-π, π)`, IFFT.

8. `reconstruct_phase_only(image_tensor)` — FFT, keep phase, replace magnitude with flat constant (set to mean magnitude for energy matching), IFFT.

9. `reconstruct_phase_scrambled(image_tensor)` — FFT, keep magnitude, randomly permute phase values (maintaining conjugate symmetry for real output), IFFT.

**Implementation details:**
- Use `torch.fft.fft2`, `torch.fft.fftshift`, `torch.fft.ifft2`, `torch.fft.ifftshift`.
- Operate per-channel (loop over C dimension or batch it).
- Radial frequency: for an H×W image, after `fftshift`, compute `rho[u,v] = sqrt((u - H//2)^2 + (v - W//2)^2) / rho_max` where `rho_max = sqrt((H//2)^2 + (W//2)^2)`.
- After filtering, apply energy normalization: scale output so per-channel RMS matches input RMS.
- Return tensors in the same dtype/device as input.

**Acceptance criteria:** Unit test that loads a sample image, applies lowpass at cutoff=0.2, verifies output shape matches input, verifies RMS is preserved within 1%, and verifies that the FFT of the filtered output has near-zero energy above the cutoff.

---

### Task 1.2: Create the frequency filtering module for audio

**File to create:** `src/frequency/audio_filters.py`

```python
"""
STFT-based and waveform-level audio frequency filtering.

All functions take a waveform tensor (1, T) at 16kHz and return a filtered waveform.
"""
```

**Functions to implement:**

1. `stft_bandpass(waveform, sr, low_hz, high_hz, n_fft=1024, hop_length=512)` — Compute complex STFT, create binary frequency mask on the frequency axis (convert Hz to bin indices), multiply, ISTFT with original phase preserved. Return filtered waveform.

2. `stft_lowpass(waveform, sr, cutoff_hz, **kwargs)` — Wrapper.

3. `stft_highpass(waveform, sr, cutoff_hz, **kwargs)` — Wrapper.

4. `butterworth_bandpass(waveform, sr, low_hz, high_hz, order=4)` — Apply a Butterworth IIR bandpass filter using `scipy.signal.butter` + `scipy.signal.sosfiltfilt`. This is a cross-check against the STFT method.

5. `time_reverse(waveform)` — Reverse the waveform along the time axis (control: preserves spectrum, destroys temporal structure).

6. `decompose_stft_phase_magnitude(waveform, sr, n_fft=1024, hop_length=512)` — Return `(magnitude, phase)` of the complex STFT.

7. `reconstruct_magnitude_only_audio(waveform, sr, n_fft=1024, hop_length=512, n_iter=32)` — Compute STFT, keep magnitude, reconstruct waveform using Griffin-Lim (via `torchaudio.transforms.GriffinLim`).

8. `reconstruct_phase_only_audio(waveform, sr, n_fft=1024, hop_length=512)` — Compute STFT, keep phase, replace magnitude with flat (mean magnitude), ISTFT.

9. `energy_normalize_audio(filtered_waveform, original_waveform)` — Scale filtered waveform to match original RMS.

**Acceptance criteria:** Unit test that loads a sample audio clip, applies lowpass at 2000 Hz, verifies output duration matches input, verifies RMS is preserved after energy normalization, and verifies that a subsequent STFT of the output has near-zero energy above 2000 Hz.

---

### Task 1.3: Create the spectrogram rendering pipeline

**File to create:** `src/frequency/spectrogram.py`

```python
"""
Mel-spectrogram generation and rendering as images for the spectrogram-as-bridge experiment.
"""
```

**Functions to implement:**

1. `waveform_to_mel_spectrogram(waveform, sr=16000, n_mels=128, n_fft=1024, hop_length=512)` — Use `torchaudio.transforms.MelSpectrogram`. Apply log scaling: `log(1 + S)`. Return tensor of shape `(1, n_mels, T_frames)`.

2. `spectrogram_to_image(spectrogram_tensor, target_size=224, colormap='gray')` — Normalize per-spectrogram to [0, 1] (min-max). Resize to `(target_size, target_size)` using bilinear interpolation. If `colormap='gray'`, replicate to 3 channels. If `colormap='viridis'`, apply matplotlib viridis colormap. Return tensor of shape `(3, target_size, target_size)`.

3. `waveform_to_spectrogram_image(waveform, sr=16000, target_size=224, **kwargs)` — Convenience: composes steps 1 and 2.

**Acceptance criteria:** Unit test that takes a 10s audio clip at 16kHz, generates a 224×224×3 spectrogram image, verifies shape, verifies pixel range is [0, 1], and verifies the output is a valid tensor that can be fed to a DINOv2 preprocessor.

---

### Task 1.4: Create the `__init__.py` and module structure

**File to create:** `src/frequency/__init__.py`

```python
from .image_filters import (
    fft2_bandpass, fft2_lowpass, fft2_highpass,
    gaussian_blur_matched, energy_matched_shuffle,
    decompose_phase_magnitude,
    reconstruct_magnitude_only, reconstruct_phase_only, reconstruct_phase_scrambled,
)
from .audio_filters import (
    stft_bandpass, stft_lowpass, stft_highpass,
    butterworth_bandpass, time_reverse,
    decompose_stft_phase_magnitude,
    reconstruct_magnitude_only_audio, reconstruct_phase_only_audio,
    energy_normalize_audio,
)
from .spectrogram import (
    waveform_to_mel_spectrogram,
    spectrogram_to_image,
    waveform_to_spectrogram_image,
)
```

---

### Task 1.5: Create the experiment configuration system

**File to create:** `configs/experiments.yaml`

This YAML file defines all experiment conditions. The experiment runner will read this config.

```yaml
# Shared settings
defaults:
  k_values: [5, 10, 20, 50]
  primary_k: 10
  bootstrap_n: 1000
  bootstrap_ci: 0.95
  generation_length: 128
  outlier_q: 0.95

# Datasets
datasets:
  vision:
    wit:
      split: "train"  # HF "minhuh/prh" revision "wit_1024"
      n_samples: 1024
  audio:
    audiocaps:
      shard: "audiocaps_shard_1.csv"
      audio_dir: "downloads/audiocaps_data/audiocaps_raw_audio"
      n_samples: 975

# Models
models:
  llm:
    - name: "Qwen/Qwen3-4B"
      short: "qwen3_4b"
    - name: "Qwen/Qwen3-14B"
      short: "qwen3_14b"
  vision_encoders:
    - name: "facebook/dinov2-base"
      short: "dinov2-base"
  audio_encoders:
    - name: "beats/BEATs_iter3"
      short: "BEATs_iter3"

# Prompt templates
prompts:
  see_prompt: "Imagine what it would look like to see: {caption}"
  hear_prompt: "Imagine what it would sound like to hear: {caption}"
  plain_prompt: "Imagine: {caption}"

# Experiment E1: Frequency-band sweep
E1_band_sweep:
  image_cutoffs: [0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 1.0]
  audio_cutoffs_hz: [500, 1000, 2000, 4000, 8000, 16000]
  filter_modes: ["hard", "butterworth"]
  primary_filter_mode: "hard"
  directions: ["lowpass", "highpass"]

# Experiment E2: Phase vs magnitude
E2_phase_magnitude:
  conditions:
    - "original"
    - "magnitude_only"
    - "phase_only"
    - "phase_scrambled"

# Experiment E4: Spectrogram bridge
E4_spectrogram_bridge:
  n_mels: 128
  hop_length: 512
  n_fft: 1024
  target_size: 224
  colormap: "gray"
  scaling: "log"  # log(1 + S)

# Experiment E5: Frequency-native encoders
E5_freq_native:
  encoders:
    - name: "gfnet-h-b"
      source: "timm"
```

---

### Task 1.6: Add bootstrap confidence interval computation to metrics

**File to modify:** `src/utils/metrics.py`

**Add the following function** (append to the file, do not modify existing code):

```python
def bootstrap_alignment(feats_A, feats_B, metric_fn, n_bootstrap=1000, ci=0.95, **metric_kwargs):
    """
    Compute alignment with bootstrap confidence intervals.
    
    Args:
        feats_A: (N, D) tensor
        feats_B: (N, D) tensor
        metric_fn: callable that takes (feats_A, feats_B, **kwargs) -> float
        n_bootstrap: number of bootstrap resamples
        ci: confidence interval width (e.g. 0.95)
        **metric_kwargs: passed to metric_fn (e.g. topk=10)
    
    Returns:
        dict with keys: 'score', 'ci_low', 'ci_high', 'std', 'scores'
    """
    n = feats_A.shape[0]
    scores = []
    for _ in range(n_bootstrap):
        idx = torch.randint(0, n, (n,), device=feats_A.device)
        s = metric_fn(feats_A[idx], feats_B[idx], **metric_kwargs)
        scores.append(s)
    scores = sorted(scores)
    alpha = (1 - ci) / 2
    lo = int(alpha * n_bootstrap)
    hi = int((1 - alpha) * n_bootstrap) - 1
    point_estimate = metric_fn(feats_A, feats_B, **metric_kwargs)
    return {
        'score': point_estimate,
        'ci_low': scores[lo],
        'ci_high': scores[hi],
        'std': torch.tensor(scores).std().item(),
        'scores': scores,
    }
```

**Acceptance criteria:** Running `bootstrap_alignment` on random features returns a dict with score, CI, and std. CI contains the point estimate for large N.

---

## Phase 2: Filtered Embedding Extraction Pipeline

### Task 2.1: Create the filtered embedding extraction script

**File to create:** `run_embed_filtered.py`

This is the core new script. It applies frequency interventions to inputs *before* encoding, then saves the resulting embeddings in a structured directory hierarchy.

**Logic:**

```
For each (dataset, model, intervention_type, intervention_param):
    For each sample in dataset:
        1. Load raw input (image or audio)
        2. Apply frequency intervention to raw input
        3. Encode filtered input through the sensory encoder
        4. Save embedding as .pt file
```

**Directory structure for outputs:**

```
runs/
├── wit_filtered/
│   ├── dinov2-base_lowpass_0.05/    # DINOv2 on low-passed images (cutoff=0.05)
│   │   ├── sample_0.pt
│   │   └── ...
│   ├── dinov2-base_lowpass_0.10/
│   ├── dinov2-base_highpass_0.05/
│   ├── dinov2-base_magnitude_only/
│   ├── dinov2-base_phase_only/
│   ├── dinov2-base_phase_scrambled/
│   ├── dinov2-base_blur_0.05/       # Gaussian blur control
│   ├── dinov2-base_shuffle/          # Energy-matched shuffle control
│   └── dinov2-base_original/         # No intervention (should match existing embeddings)
├── audiocaps_filtered/
│   ├── BEATs_iter3_lowpass_500hz/
│   ├── BEATs_iter3_lowpass_1000hz/
│   ├── BEATs_iter3_highpass_500hz/
│   ├── BEATs_iter3_magnitude_only/
│   ├── BEATs_iter3_phase_only/
│   ├── BEATs_iter3_time_reversed/   # Control
│   └── BEATs_iter3_original/
└── audiocaps_spectrogram_bridge/
    ├── dinov2-base_spectrogram/       # DINOv2 on mel-spectrogram images
    ├── dinov2-base_spectrogram_lowpass_500hz/
    └── ...
```

**Implementation approach:**

```python
# Pseudocode for run_embed_filtered.py

import argparse
import yaml
from pathlib import Path
from src.frequency import *
from src.models.loaders import load_model
from src.datasets.loaders import load_dataset_by_name

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--experiment", choices=["E1", "E2", "E4", "E5", "all"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--intervention", required=True,
        help="e.g. 'lowpass_0.10', 'magnitude_only', 'spectrogram', 'original'")
    parser.add_argument("--skip_existing", action="store_true", default=True)
    args = parser.parse_args()

    # Parse intervention string into (type, params)
    intervention_type, intervention_params = parse_intervention(args.intervention)

    # Load model and dataset
    model, processor = load_model(args.model)
    dataset_info = load_dataset_by_name(args.dataset)

    # Set up output directory
    model_short = args.model.split("/")[-1]
    out_dir = Path("runs") / f"{args.dataset}_filtered" / f"{model_short}_{args.intervention}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Iterate over samples
    for idx, sample in enumerate(dataset_info["data"]):
        filename_base = get_filename_base(args.dataset, idx, sample)
        out_path = out_dir / f"{filename_base}.pt"
        if args.skip_existing and out_path.exists():
            continue

        # Load raw input
        raw_input = load_raw_input(args.dataset, sample, dataset_info)

        # Apply intervention
        filtered_input = apply_intervention(raw_input, intervention_type, intervention_params, args.dataset)

        # Encode
        embedding = encode(model, processor, filtered_input, args.model, args.dataset)

        # Save
        torch.save(embedding.cpu(), out_path)
```

**The `apply_intervention` function** should dispatch to the appropriate filter function based on `intervention_type`:

| `intervention_type` | For images | For audio |
|---|---|---|
| `lowpass` | `fft2_lowpass(img, cutoff)` | `stft_lowpass(wav, sr, cutoff_hz)` |
| `highpass` | `fft2_highpass(img, cutoff)` | `stft_highpass(wav, sr, cutoff_hz)` |
| `bandpass` | `fft2_bandpass(img, lo, hi)` | `stft_bandpass(wav, sr, lo_hz, hi_hz)` |
| `magnitude_only` | `reconstruct_magnitude_only(img)` | `reconstruct_magnitude_only_audio(wav, sr)` |
| `phase_only` | `reconstruct_phase_only(img)` | `reconstruct_phase_only_audio(wav, sr)` |
| `phase_scrambled` | `reconstruct_phase_scrambled(img)` | N/A (skip for audio) |
| `blur` | `gaussian_blur_matched(img, cutoff)` | N/A |
| `shuffle` | `energy_matched_shuffle(img)` | N/A |
| `time_reversed` | N/A | `time_reverse(wav)` |
| `spectrogram` | N/A | `waveform_to_spectrogram_image(wav, sr)` → encode through vision model |
| `original` | no-op | no-op |

**Critical detail for image encoding after filtering:** The filtered image tensor must be converted back to a format the DINOv2 processor expects. Since DINOv2's `AutoImageProcessor` expects a PIL Image or pixel values, either:
- Convert filtered tensor → PIL → processor, or
- Bypass the processor and manually normalize (ImageNet mean/std) and resize, then pass `pixel_values` directly to the model.

The second approach is cleaner for filtered inputs since PIL round-trips lose precision. Implement a helper `prepare_for_dino(filtered_tensor)` that applies ImageNet normalization and ensures 224×224 resolution.

**Critical detail for audio encoding after filtering:** BEATs computes its own mel-filterbank features internally from the raw waveform. The filtered waveform should be passed directly to `beats_model.extract_features()` just like the original.

**Acceptance criteria:**
- Running with `--intervention original` produces embeddings that are numerically close (cosine sim > 0.999) to the existing unfiltered embeddings.
- Running with `--intervention lowpass_0.05` produces embeddings with different values than the original.
- Output `.pt` files have the same shape as original encoder outputs.

---

### Task 2.2: Create a batch runner script

**File to create:** `scripts/run_all_filtered_embeddings.sh`

This shell script enumerates all intervention conditions and calls `run_embed_filtered.py` for each. This is the script that actually executes the full sweep.

```bash
#!/bin/bash
set -e

# E1: Image frequency-band sweep (DINOv2 on WiT)
for CUTOFF in 0.05 0.10 0.20 0.35 0.50 0.70; do
    python run_embed_filtered.py --model facebook/dinov2-base --dataset wit \
        --intervention "lowpass_${CUTOFF}"
    python run_embed_filtered.py --model facebook/dinov2-base --dataset wit \
        --intervention "highpass_${CUTOFF}"
done

# E1: Audio frequency-band sweep (BEATs on AudioCaps)
for CUTOFF_HZ in 500 1000 2000 4000 8000; do
    python run_embed_filtered.py --model beats/BEATs_iter3 --dataset audiocaps \
        --intervention "lowpass_${CUTOFF_HZ}hz"
    python run_embed_filtered.py --model beats/BEATs_iter3 --dataset audiocaps \
        --intervention "highpass_${CUTOFF_HZ}hz"
done

# E1: Controls
python run_embed_filtered.py --model facebook/dinov2-base --dataset wit --intervention original
python run_embed_filtered.py --model beats/BEATs_iter3 --dataset audiocaps --intervention original
for CUTOFF in 0.05 0.10 0.20 0.35 0.50 0.70; do
    python run_embed_filtered.py --model facebook/dinov2-base --dataset wit \
        --intervention "blur_${CUTOFF}"
done
python run_embed_filtered.py --model facebook/dinov2-base --dataset wit --intervention shuffle

# E2: Phase vs magnitude (images)
for COND in magnitude_only phase_only phase_scrambled; do
    python run_embed_filtered.py --model facebook/dinov2-base --dataset wit \
        --intervention "${COND}"
done

# E2: Phase vs magnitude (audio)
for COND in magnitude_only phase_only; do
    python run_embed_filtered.py --model beats/BEATs_iter3 --dataset audiocaps \
        --intervention "${COND}"
done

# E4: Spectrogram bridge
python run_embed_filtered.py --model facebook/dinov2-base --dataset audiocaps \
    --intervention spectrogram
for CUTOFF_HZ in 500 1000 2000 4000 8000; do
    python run_embed_filtered.py --model facebook/dinov2-base --dataset audiocaps \
        --intervention "spectrogram_lowpass_${CUTOFF_HZ}hz"
done

echo "All filtered embeddings complete."
```

---

## Phase 3: Alignment Computation Pipeline

### Task 3.1: Create the frequency-resolved alignment computation script

**File to create:** `run_align_filtered.py`

This script computes alignment between filtered sensory encoder embeddings and LLM generative representations across all intervention conditions, producing a single comprehensive CSV.

**Logic:**

```
For each LLM run directory (e.g., runs/wit_imagine/qwen3_4b_tokens128_see_prompt/):
    For each filtered sensory encoder directory (e.g., runs/wit_filtered/dinov2-base_lowpass_0.10/):
        1. Load paired embeddings (match by filename stem)
        2. Compute mutual-kNN alignment (k=10) with bootstrap CIs
        3. Compute linear CKA as secondary metric
        4. Record: (llm_model, prompt_type, encoder, intervention, param, metric, score, ci_low, ci_high, std)
```

**Output:** `results/alignment_filtered.csv` with columns:

```
llm_model, prompt_type, dataset, encoder, modality, intervention_type, intervention_param,
metric, score, ci_low, ci_high, bootstrap_std, n_samples
```

**Implementation:**

```python
import argparse
from pathlib import Path
import pandas as pd
import torch
import torch.nn.functional as F
from src.utils.metrics import AlignmentMetrics, bootstrap_alignment, remove_outliers

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm_run_dir", required=True, help="e.g., runs/wit_imagine")
    parser.add_argument("--filtered_dir", required=True, help="e.g., runs/wit_filtered")
    parser.add_argument("--output", default="results/alignment_filtered.csv")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--bootstrap_n", type=int, default=1000)
    args = parser.parse_args()

    # Discover all LLM subdirectories
    llm_root = Path(args.llm_run_dir)
    filtered_root = Path(args.filtered_dir)
    results = []

    for llm_subdir in sorted(llm_root.iterdir()):
        if not llm_subdir.is_dir() or llm_subdir.name == "alignment":
            continue

        # Parse LLM subdir name for model and prompt info
        llm_model, prompt_type = parse_llm_dirname(llm_subdir.name)

        for filtered_subdir in sorted(filtered_root.iterdir()):
            if not filtered_subdir.is_dir():
                continue

            # Parse intervention info from dirname
            encoder, intervention_type, intervention_param = parse_filtered_dirname(filtered_subdir.name)

            # Load and pair embeddings
            try:
                m1_dict = load_pt_embeddings(filtered_subdir)
                m2_dict = load_pt_embeddings(llm_subdir)
            except Exception as e:
                print(f"Skipping {filtered_subdir.name} vs {llm_subdir.name}: {e}")
                continue

            # Process sensory encoder embeddings (squeeze, mean-pool)
            for k, v in m1_dict.items():
                v = v.squeeze(1) if v.ndim >= 3 else v
                if v.ndim == 3:
                    v = v.mean(dim=1)
                m1_dict[k] = v

            # Process LLM embeddings (squeeze, mean over layers)
            for k, v in m2_dict.items():
                v = v.squeeze(1) if v.ndim >= 3 else v
                if v.ndim == 4:
                    v = v.mean(dim=2)  # average over tokens
                if v.ndim == 3:
                    v = v.mean(dim=1)  # average over layers (mean-layer)
                m2_dict[k] = v

            # Pair by key
            common_keys = set(m1_dict) & set(m2_dict)
            if len(common_keys) < 10:
                continue

            x = torch.stack([m1_dict[k] for k in sorted(common_keys)]).squeeze(1)
            y = torch.stack([m2_dict[k] for k in sorted(common_keys)]).squeeze(1)

            # Prepare features
            x = remove_outliers(x.float(), q=0.95).cuda()
            y = remove_outliers(y.float(), q=0.95).cuda()
            x = F.normalize(x, p=2, dim=-1)
            y = F.normalize(y, p=2, dim=-1)

            # Compute mutual-kNN with bootstrap
            mknn_result = bootstrap_alignment(
                x, y, AlignmentMetrics.mutual_knn,
                n_bootstrap=args.bootstrap_n, topk=args.k
            )

            # Compute CKA (no bootstrap for speed; add if needed)
            cka_score = AlignmentMetrics.cka(x, y)

            results.append({
                'llm_model': llm_model,
                'prompt_type': prompt_type,
                'dataset': ...,  # infer from path
                'encoder': encoder,
                'modality': 'vision' if 'dinov2' in encoder else 'audio',
                'intervention_type': intervention_type,
                'intervention_param': intervention_param,
                'metric': 'mutual_knn',
                'score': mknn_result['score'],
                'ci_low': mknn_result['ci_low'],
                'ci_high': mknn_result['ci_high'],
                'bootstrap_std': mknn_result['std'],
                'n_samples': len(common_keys),
            })
            results.append({
                ...  # same but for CKA
                'metric': 'cka',
                'score': cka_score,
            })

    # Save
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(args.output, index=False)
```

**Helper functions needed:**

- `parse_llm_dirname(name)` — e.g., `"Qwen3_4B_tokens128_see_prompt"` → `("qwen3_4b", "see_prompt")`
- `parse_filtered_dirname(name)` — e.g., `"dinov2-base_lowpass_0.10"` → `("dinov2-base", "lowpass", "0.10")`
- `load_pt_embeddings(folder)` — already exists in `src/utils/align.py`, reuse it

**Acceptance criteria:** Produces a CSV with one row per (llm, prompt, encoder, intervention, metric) combination. Scores for `original` intervention should closely match baseline alignment scores from the original `run_align.py`.

---

## Phase 4: Visualization and Analysis Pipeline

### Task 4.1: Create the plotting and analysis script

**File to create:** `scripts/plot_results.py`

This script reads `results/alignment_filtered.csv` and produces all paper figures.

**Figures to generate:**

**Figure 1: Frequency-resolved alignment curves (core result)**
- X-axis: frequency cutoff (log scale)
- Y-axis: mutual-kNN alignment
- Lines: vision↔LLM (SEE prompt), audio↔LLM (HEAR prompt)
- Shading: 95% bootstrap CI
- Panels: one per LLM size (Qwen3-4B, Qwen3-14B)
- Two sub-figures: lowpass sweep (alignment vs. how much low-frequency content is retained) and highpass sweep

```python
def plot_frequency_curves(df, output_path):
    """
    Filter df to metric=='mutual_knn', intervention_type in ['lowpass','original'].
    Group by (modality, prompt_type, intervention_param, llm_model).
    Plot alignment vs cutoff.
    """
    # Use matplotlib with seaborn styling
    # Add CI shading with fill_between
    # Save as PDF and PNG
```

**Figure 2: Gap decomposition**
- X-axis: frequency cutoff
- Y-axis: Δ = Align_vis↔LLM − Align_aud↔LLM
- Shows how the audio gap varies across frequency

```python
def plot_gap_decomposition(df, output_path):
    """
    Compute Δ at each cutoff from the lowpass data.
    Plot Δ vs cutoff with CI from error propagation.
    """
```

**Figure 3: Phase vs magnitude bar plot**
- X-axis: condition (original, magnitude_only, phase_only, phase_scrambled)
- Y-axis: alignment
- Grouped bars or panels: vision side vs audio side
- Error bars: bootstrap CI

```python
def plot_phase_magnitude(df, output_path):
    """
    Filter df to intervention_type in ['original', 'magnitude_only', 'phase_only', 'phase_scrambled'].
    Grouped bar chart.
    """
```

**Figure 4: Spectrogram bridge triangle**
- Three nodes: BEATs↔LLM, spectrogram-DINOv2↔LLM, BEATs↔spectrogram-DINOv2
- Show alignment values on edges
- Optionally use MDS to embed the three kernel matrices in 2D

```python
def plot_spectrogram_triangle(df, output_path):
    """
    Requires three-way pairwise alignment.
    Plot as annotated triangle or MDS scatter.
    """
```

**Figure 6: Control suite**
- X-axis: frequency cutoff
- Y-axis: alignment
- Lines: Fourier lowpass, Gaussian blur, energy-matched shuffle (flat baseline)
- Demonstrates that frequency-specific filtering ≠ generic degradation

```python
def plot_controls(df, output_path):
    """
    Compare lowpass, blur, and shuffle interventions.
    """
```

**Additional derived statistics to compute and save:**

```python
def compute_summary_statistics(df, output_path):
    """
    For each (modality, prompt_type, llm_model):
    - Band-AUC: trapezoidal area under alignment-vs-cutoff curve
    - Alignment decay slope: linear regression of alignment vs log(cutoff)
    - Gap decomposition: Δ(α) at each cutoff
    
    Save to results/summary_statistics.csv
    """
```

**Acceptance criteria:** Each figure is saved as both PDF and PNG under `figures/`. Summary statistics CSV is produced. Figures have proper labels, legends, CI shading, and are publication-quality.

---

## Phase 5: Spectrogram Bridge Three-Way Alignment

### Task 5.1: Compute three-way pairwise alignment for the spectrogram bridge

The spectrogram bridge experiment (E4) requires computing alignment not just between sensory encoder and LLM, but also between:
- BEATs embeddings ↔ LLM generative representations (already exists)
- Spectrogram-DINOv2 embeddings ↔ LLM generative representations (new)
- BEATs embeddings ↔ Spectrogram-DINOv2 embeddings (new, encoder-to-encoder)

**File to create:** `run_align_triangle.py`

This script specifically handles the three-way alignment for the spectrogram bridge.

**Logic:**
1. Load BEATs embeddings from `runs/audiocaps_sensory_encoders/BEATs_iter3/`
2. Load spectrogram-DINOv2 embeddings from `runs/audiocaps_spectrogram_bridge/dinov2-base_spectrogram/`
3. Load LLM generative representations from `runs/audiocaps_imagine/qwen3_14b_tokens128_hear_prompt/`
4. Pair all three by filename stem (use intersection of all three key sets)
5. Compute mutual-kNN alignment for all three pairs: (BEATs, LLM), (Spec-DINOv2, LLM), (BEATs, Spec-DINOv2)
6. Repeat under band-filtered conditions
7. Save to `results/triangle_alignment.csv`

**Acceptance criteria:** CSV has rows for each of the three pairs, under each intervention condition. The BEATs↔LLM scores should match previously computed values.

---

## Phase 6: End-to-End Orchestration

### Task 6.1: Create the master experiment runner

**File to create:** `run_experiments.py`

This is the top-level orchestrator that runs everything in sequence.

```python
"""
Master experiment runner. Executes all phases in order:
1. Verify baseline reproduction
2. Generate all filtered embeddings
3. Compute all alignment scores
4. Generate all figures and tables
"""

import subprocess
import sys
from pathlib import Path

def run(cmd):
    print(f"\n{'='*80}\nRUNNING: {cmd}\n{'='*80}")
    result = subprocess.run(cmd, shell=True, check=True)
    return result

def main():
    # Phase 0: Verify baseline embeddings exist
    required_dirs = [
        "runs/wit_sensory_encoders/dinov2-base",
        "runs/audiocaps_sensory_encoders/BEATs_iter3",
        "runs/wit_imagine",
        "runs/audiocaps_imagine",  # or audiocaps_caption
    ]
    for d in required_dirs:
        if not Path(d).exists():
            print(f"ERROR: Required directory {d} not found.")
            print("Please run the baseline embedding extraction first:")
            print("  python run_embed.py --model facebook/dinov2-base --dataset wit")
            print("  python run_embed.py --model beats/BEATs_iter3 --dataset audiocaps")
            print("  python run_embed.py --model Qwen/Qwen3-4B --dataset wit --tokensize 128 --prompt imagine")
            print("  python run_embed.py --model Qwen/Qwen3-4B --dataset audiocaps --tokensize 128 --prompt imagine")
            sys.exit(1)

    # Phase 1: Verify baseline alignment reproduction
    print("\n=== PHASE 1: Baseline alignment verification ===")
    run("python run_align.py --run_id wit_imagine --datasets wit --metric mutual_knn")
    run("python run_align.py --run_id audiocaps_imagine --datasets audiocaps --metric mutual_knn")

    # Phase 2: Generate all filtered embeddings
    print("\n=== PHASE 2: Filtered embedding extraction ===")
    run("bash scripts/run_all_filtered_embeddings.sh")

    # Phase 3: Compute all alignment scores
    print("\n=== PHASE 3: Alignment computation ===")
    run("python run_align_filtered.py --llm_run_dir runs/wit_imagine "
        "--filtered_dir runs/wit_filtered --output results/alignment_vision.csv")
    run("python run_align_filtered.py --llm_run_dir runs/audiocaps_imagine "
        "--filtered_dir runs/audiocaps_filtered --output results/alignment_audio.csv")
    run("python run_align_triangle.py --output results/triangle_alignment.csv")

    # Phase 4: Merge results and generate figures
    print("\n=== PHASE 4: Analysis and visualization ===")
    run("python scripts/plot_results.py --input results/ --output figures/")

    print("\n=== ALL EXPERIMENTS COMPLETE ===")
    print("Results: results/")
    print("Figures: figures/")

if __name__ == "__main__":
    main()
```

---

## Dependency Additions

### Task 7.1: Update environment

**File to modify:** `environment.yml`

Add the following pip dependencies (these are needed for the new modules):

```yaml
# Add under pip:
- scipy>=1.11.0       # For Butterworth IIR filters
- librosa>=0.10.0     # For mel-spectrogram (optional; torchaudio can handle this)
- matplotlib>=3.7.0   # For plotting
- seaborn>=0.13.0     # For styled plots
- pyyaml>=6.0         # For config loading
```

Note: `torch`, `torchaudio`, `numpy`, `pandas`, `scikit-learn` are already in the environment.

---

## Complete File Inventory

New files to create (in implementation order):

| # | File | Purpose |
|---|------|---------|
| 1 | `src/frequency/__init__.py` | Module init |
| 2 | `src/frequency/image_filters.py` | 2D FFT image filtering |
| 3 | `src/frequency/audio_filters.py` | STFT audio filtering |
| 4 | `src/frequency/spectrogram.py` | Mel-spectrogram rendering |
| 5 | `configs/experiments.yaml` | Experiment configuration |
| 6 | `run_embed_filtered.py` | Filtered embedding extraction |
| 7 | `scripts/run_all_filtered_embeddings.sh` | Batch runner for all conditions |
| 8 | `run_align_filtered.py` | Frequency-resolved alignment computation |
| 9 | `run_align_triangle.py` | Three-way spectrogram bridge alignment |
| 10 | `scripts/plot_results.py` | Figure and table generation |
| 11 | `run_experiments.py` | Master orchestrator |

Files to modify:

| # | File | Modification |
|---|------|-------------|
| 1 | `src/utils/metrics.py` | Add `bootstrap_alignment()` function |
| 2 | `environment.yml` | Add scipy, matplotlib, seaborn, pyyaml |

---

## Execution Order Summary

```
Step 1:  Install additional dependencies (scipy, matplotlib, seaborn, pyyaml)
Step 2:  Create src/frequency/ module (Tasks 1.1–1.4)
Step 3:  Run unit tests on frequency filters
Step 4:  Add bootstrap to metrics.py (Task 1.6)
Step 5:  Create configs/experiments.yaml (Task 1.5)
Step 6:  Create run_embed_filtered.py (Task 2.1)
Step 7:  Test: run_embed_filtered.py with --intervention original, verify matches baseline
Step 8:  Test: run_embed_filtered.py with --intervention lowpass_0.20, verify different embeddings
Step 9:  Create scripts/run_all_filtered_embeddings.sh (Task 2.2)
Step 10: Create run_align_filtered.py (Task 3.1)
Step 11: Test: run on a small subset, verify output CSV structure
Step 12: Create run_align_triangle.py (Task 5.1)
Step 13: Create scripts/plot_results.py (Task 4.1)
Step 14: Create run_experiments.py (Task 6.1)
Step 15: Run the full pipeline end-to-end
```

---

## Key Implementation Constraints

1. **All models stay frozen.** Never fine-tune or modify model weights. All interventions happen at the input level before encoding.

2. **Filename-based pairing.** Embeddings from different runs are paired by matching `.pt` filename stems. The filtered embedding pipeline must produce files with the *same filenames* as the original pipeline (e.g., `sample_0.pt` for WiT, `{youtube_id}_{start_time}.wav.pt` for AudioCaps).

3. **Energy normalization after every frequency intervention.** This is critical for scientific validity. Without it, a reviewer could argue that alignment changes are due to signal energy differences, not frequency content.

4. **Phase-scrambling must preserve conjugate symmetry** for the inverse FFT to produce a real-valued output. For 2D images: `X[-u, -v] = conj(X[u, v])`. Implement by randomizing only half the frequency plane and mirroring.

5. **BEATs input format.** BEATs expects raw waveform tensor of shape `(batch, time)` and a padding mask. It internally computes mel-filterbank features. Do not pre-compute mel features; pass the filtered waveform directly.

6. **DINOv2 input format.** DINOv2 ViT-B/14 expects 224×224 images normalized with ImageNet statistics (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]). When bypassing the processor for filtered images, apply this normalization manually.

7. **GPU memory.** DINOv2 and BEATs are small and fit easily on a single GPU. The bottleneck will be LLM embedding extraction (already done in the baseline). Filtered sensory encoder embedding is fast (< 1 hour for full sweep on one GPU).

8. **Reproducibility.** Set `torch.manual_seed(42)` and `numpy.random.seed(42)` before any stochastic operations (phase randomization, bootstrap). Save the random state for each run.
