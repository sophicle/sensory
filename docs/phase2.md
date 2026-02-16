# Phase 2: Filtered Embedding Extraction Pipeline

## Scope

Create `run_embed_filtered.py` — the core script that applies frequency interventions to raw inputs before encoding through sensory encoders (DINOv2, BEATs), saving the resulting embeddings. Also create the batch runner shell script and unit tests for the non-model-dependent logic.

## Pre-requisites

- Phase 1 complete (`src/frequency/` module with all filter functions)
- Existing codebase: `src/models/loaders.py`, `src/models/embedders.py`, `src/datasets/loaders.py`

## Files to Create (3 new)

| # | File | Purpose |
|---|------|---------|
| 1 | `run_embed_filtered.py` | Main CLI script — load data, apply intervention, encode, save |
| 2 | `scripts/run_all_filtered_embeddings.sh` | Batch runner enumerating all experiment conditions |
| 3 | `tests/test_embed_filtered.py` | Unit tests for parsing, dispatch, and helpers |

## Files to Modify (1)

| # | File | Change |
|---|------|--------|
| 1 | `src/models/embedders.py` | Add `prepare_for_dino()` and `encode_dino_from_tensor()` helpers |

---

## Detailed Task Breakdown

### Task 2.1 — `src/models/embedders.py` modifications (~40 lines added)

Add two new functions alongside the existing `embed_dino()`:

**`prepare_for_dino(image_tensor, target_size=224)`**
- Input: `(C, H, W)` float tensor (already filtered, values may be outside [0,1])
- Resize to `(3, 224, 224)` via `F.interpolate` if not already that size
- Apply ImageNet normalization: `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`
- Return `(1, 3, 224, 224)` tensor ready for `model(pixel_values=...)`

**`encode_dino_from_tensor(dino_model, image_tensor, device="cuda")`**
- Takes the output of `prepare_for_dino()` (or any `(1, 3, 224, 224)` normalized tensor)
- Runs `dino_model(pixel_values=tensor).last_hidden_state`
- Returns embedding tensor (same shape as existing `embed_dino` output: `(1, T_tokens, D)`)

### Task 2.2 — `run_embed_filtered.py` (~250-300 lines)

Core new script with the following key functions:

**`parse_intervention(intervention_str)`** — Parses CLI strings into `(type, params)` tuples:

| Input string | Parsed result |
|---|---|
| `"lowpass_0.10"` | `("lowpass", {"cutoff": 0.10})` |
| `"highpass_0.35"` | `("highpass", {"cutoff": 0.35})` |
| `"lowpass_2000hz"` | `("lowpass", {"cutoff_hz": 2000})` |
| `"highpass_500hz"` | `("highpass", {"cutoff_hz": 500})` |
| `"bandpass_0.10_0.50"` | `("bandpass", {"low": 0.10, "high": 0.50})` |
| `"magnitude_only"` | `("magnitude_only", {})` |
| `"phase_only"` | `("phase_only", {})` |
| `"phase_scrambled"` | `("phase_scrambled", {})` |
| `"blur_0.20"` | `("blur", {"cutoff": 0.20})` |
| `"shuffle"` | `("shuffle", {})` |
| `"time_reversed"` | `("time_reversed", {})` |
| `"spectrogram"` | `("spectrogram", {})` |
| `"spectrogram_lowpass_2000hz"` | `("spectrogram_lowpass", {"cutoff_hz": 2000})` |
| `"original"` | `("original", {})` |

**`get_filename_base(dataset_name, idx, sample)`** — Must produce the same filenames as the existing pipeline:
- WiT: `f"sample_{idx}"`
- AudioCaps: `sample["file_name"]` (e.g. `{youtube_id}_{start_time}.wav`)

**`load_raw_input(dataset_name, sample, dataset_info)`**
- WiT: extract `sample["image"]` as PIL Image, convert to `(3, H, W)` float tensor
- AudioCaps: load `.wav` from audio_dir, resample to 16kHz mono, return `(1, T)` tensor

**`apply_intervention(raw_input, intervention_type, params, modality)`** — Dispatch table:

| `intervention_type` | Vision | Audio |
|---|---|---|
| `lowpass` | `fft2_lowpass(img, cutoff)` | `stft_lowpass(wav, 16000, cutoff_hz)` |
| `highpass` | `fft2_highpass(img, cutoff)` | `stft_highpass(wav, 16000, cutoff_hz)` |
| `bandpass` | `fft2_bandpass(img, lo, hi)` | `stft_bandpass(wav, 16000, lo_hz, hi_hz)` |
| `magnitude_only` | `reconstruct_magnitude_only(img)` | `reconstruct_magnitude_only_audio(wav, 16000)` |
| `phase_only` | `reconstruct_phase_only(img)` | `reconstruct_phase_only_audio(wav, 16000)` |
| `phase_scrambled` | `reconstruct_phase_scrambled(img)` | error |
| `blur` | `gaussian_blur_matched(img, cutoff)` | error |
| `shuffle` | `energy_matched_shuffle(img)` | error |
| `time_reversed` | error | `time_reverse(wav)` |
| `spectrogram` | error | `waveform_to_spectrogram_image(wav, 16000)` |
| `spectrogram_lowpass` | error | lowpass then spectrogram |
| `original` | no-op | no-op |

**`encode(model, filtered_input, model_name, intervention_type, device)`** — Routing:
- DINOv2: call `encode_dino_from_tensor(model, prepare_for_dino(filtered_input))`
- BEATs: pass filtered waveform directly to `model.extract_features(waveform, padding_mask)`
- Spectrogram interventions on audio: route through DINOv2 encode path

**`get_output_dir(dataset_name, model_name, intervention_str)`**
- Standard: `runs/{dataset}_filtered/{model_short}_{intervention_str}/`
- Spectrogram bridge: `runs/{dataset}_spectrogram_bridge/{model_short}_{intervention_str}/`

**`main()` CLI args:** `--config`, `--model`, `--dataset`, `--intervention`, `--skip_existing`, `--device`

### Task 2.3 — `scripts/run_all_filtered_embeddings.sh` (~50 lines)

Batch runner enumerating all experiment conditions (~40 invocations):
- E1: image lowpass/highpass at 6 cutoffs, audio lowpass/highpass at 5 cutoffs
- E1 controls: original, blur at 6 cutoffs, shuffle
- E2: magnitude_only, phase_only, phase_scrambled (images); magnitude_only, phase_only (audio)
- E4: spectrogram, spectrogram_lowpass at 5 cutoffs

### Task 2.4 — `tests/test_embed_filtered.py` (~150-180 lines)

Unit tests with mocks (no real models or datasets needed):
- **TestParseIntervention** (~10 tests): all string formats, invalid strings
- **TestApplyIntervention** (~6 tests): mock filters, verify dispatch, invalid combos
- **TestPrepareForDino** (~3 tests): shape, normalization, resize
- **TestGetFilenameBase** (~2 tests): WiT and AudioCaps naming
- **TestGetOutputDir** (~3 tests): standard and spectrogram bridge paths

---

## Execution Order

```
1. Add prepare_for_dino() and encode_dino_from_tensor() to src/models/embedders.py
2. Create run_embed_filtered.py with all helper functions and main()
3. Create scripts/run_all_filtered_embeddings.sh
4. Create tests/test_embed_filtered.py
5. Run tests, fix any issues
```

## Acceptance Criteria

1. `parse_intervention()` correctly handles all 13+ intervention string formats
2. `apply_intervention()` dispatches to the correct filter for each (type, modality) pair
3. `prepare_for_dino()` produces correctly normalized `(1, 3, 224, 224)` tensors
4. `get_filename_base()` produces filenames matching the existing pipeline
5. `scripts/run_all_filtered_embeddings.sh` is syntactically valid (`bash -n` passes)
6. All new tests pass
7. (Integration, deferred): `--intervention original` cos-sim > 0.999 vs baseline

## Key Design Decisions

- **Spectrogram bridge**: `--model facebook/dinov2-base --dataset audiocaps --intervention spectrogram` is the explicit invocation. The script detects the spectrogram intervention and loads audio data but encodes through the vision model passed via `--model`.
- **DINOv2 tensor path**: New `prepare_for_dino()` + `encode_dino_from_tensor()` bypass the HF processor to avoid PIL round-trip precision loss on filtered tensors.
- **Reproducibility**: `torch.manual_seed(42)` set before stochastic operations (phase scramble, magnitude_only, shuffle).
- **Models stay frozen**: All interventions happen at the input level only.
