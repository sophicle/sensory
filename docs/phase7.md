# Phase 7: Comprehensive Experiment Tracking Overhaul

## Motivation
The current pipeline saves final embeddings and alignment CSVs but discards all
intermediate artifacts. If an alignment score looks suspicious, there is no way to
inspect what the encoder actually saw. No experiment metadata (git hash, CLI args,
seeds, environment) is recorded. This makes debugging hard and replication impossible.

This phase adds comprehensive tracking so that every experiment run is fully
self-contained and reproducible.

---

## 7.1 Tracking Module: `src/tracking/`

### `src/tracking/__init__.py`
Re-exports all public functions.

### `src/tracking/context.py` — Run Context Manager
Captures and persists experiment metadata at the start of each run.

```python
class RunContext:
    """Captures experiment context and writes run_metadata.json."""
    
    def __init__(self, output_dir, cli_args=None, config_path=None):
        self.output_dir = Path(output_dir)
        self.metadata = {}
    
    def capture(self):
        """Capture all metadata."""
        self.metadata = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "git_hash": _get_git_hash(),
            "git_dirty": _is_git_dirty(),
            "cli_args": vars(cli_args) if cli_args else {},
            "config": _load_config(config_path) if config_path else {},
            "python_version": sys.version,
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "platform": platform.platform(),
            "hostname": platform.node(),
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "random_seeds": {"torch": 42, "numpy": 42},
        }
        return self
    
    def save(self):
        """Write run_metadata.json to output_dir."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / "run_metadata.json"
        with open(path, "w") as f:
            json.dump(self.metadata, f, indent=2, default=str)
        return path
```

### `src/tracking/artifacts.py` — Artifact Saver
Saves intermediate artifacts (images, audio, frequency visualizations).

```python
class ArtifactSaver:
    """Saves intermediate artifacts alongside embeddings."""
    
    def __init__(self, output_dir, save_inputs=True, save_freq_viz=True):
        self.output_dir = Path(output_dir)
        self.save_inputs = save_inputs
        self.save_freq_viz = save_freq_viz
        self.inputs_dir = self.output_dir / "inputs"
        self.freq_viz_dir = self.output_dir / "freq_viz"
        self.manifest_rows = []
    
    def save_image(self, tensor, filename, subdir="inputs"):
        """Save a [C,H,W] tensor as PNG."""
    
    def save_audio(self, waveform, sr, filename, subdir="inputs"):
        """Save a waveform tensor as WAV."""
    
    def save_freq_magnitude(self, tensor, filename):
        """Save magnitude spectrum visualization as PNG."""
    
    def save_freq_phase(self, tensor, filename):
        """Save phase map visualization as PNG."""
    
    def save_spectrogram_image(self, tensor, filename):
        """Save mel-spectrogram visualization as PNG."""
    
    def save_manifest(self):
        """Write sample manifest CSV tracking all processed samples."""
```

### `src/tracking/checksums.py` — Model & Data Integrity
```python
def compute_file_hash(filepath, algorithm="sha256"):
    """Compute hash of a file (for model checkpoints, datasets)."""

def log_model_info(model, model_name, output_dir):
    """Save model config, parameter count, and checkpoint hash."""

def log_dataset_info(dataset_path, output_dir):
    """Save dataset sample count, file listing hash, and metadata."""
```

---

## 7.2 Artifact Saving in Embedding Pipeline

### Modify `run_embed_filtered.py`

Add CLI flags:
- `--save_inputs` (default: True) — save filtered inputs as images/WAVs
- `--save_freq_viz` (default: True) — save frequency domain visualizations
- `--no_save_inputs` / `--no_save_freq_viz` — disable for speed

For each sample, in addition to the existing `torch.save(embedding, ...)`:

**Vision inputs:**
1. Save original image as `inputs/original/{sample}.png`
2. Save filtered image as `inputs/filtered/{sample}.png`
3. Save magnitude spectrum as `freq_viz/magnitude/{sample}.png`
4. Save phase map as `freq_viz/phase/{sample}.png`
5. Save frequency mask overlay as `freq_viz/mask/{sample}.png` (for band filters)

**Audio inputs:**
1. Save original waveform as `inputs/original/{sample}.wav`
2. Save filtered waveform as `inputs/filtered/{sample}.wav`
3. Save original STFT magnitude as `freq_viz/magnitude/{sample}.png`
4. Save filtered STFT magnitude as `freq_viz/magnitude_filtered/{sample}.png`
5. Save phase difference map as `freq_viz/phase/{sample}.png`

**Spectrogram bridge:**
1. Save the mel-spectrogram image as `inputs/spectrogram/{sample}.png`
2. Save the raw mel tensor as `inputs/spectrogram/{sample}.pt`

### Output directory structure after this change:
```
runs/wit_filtered/dinov2-base_lowpass_0.10/
├── run_metadata.json           # NEW: experiment context
├── sample_0.pt                 # existing: embedding
├── sample_1.pt
├── inputs/                     # NEW: filtered inputs
│   ├── original/
│   │   ├── sample_0.png
│   │   └── ...
│   └── filtered/
│       ├── sample_0.png
│       └── ...
├── freq_viz/                   # NEW: frequency visualizations
│   ├── magnitude/
│   │   ├── sample_0.png
│   │   └── ...
│   ├── phase/
│   │   ├── sample_0.png
│   │   └── ...
│   └── mask/
│       ├── sample_0.png        # (for bandpass/lowpass/highpass)
│       └── ...
├── manifest.csv                # NEW: sample tracking
└── errors.log                  # NEW: error log
```

---

## 7.3 Frequency Domain Visualization Functions

### Add to `src/frequency/visualization.py` (new file)

```python
def plot_magnitude_spectrum(tensor, title=None):
    """
    Render log-magnitude spectrum of a [C,H,W] image tensor.
    Returns: PIL Image (or saves to path).
    """

def plot_phase_map(tensor, title=None):
    """
    Render phase angle map of a [C,H,W] image tensor.
    Uses HSV colormap for [-pi, pi] range.
    """

def plot_frequency_mask(mask_2d, title=None):
    """
    Render the frequency-domain mask (bandpass/lowpass/highpass).
    Shows which frequencies are retained/attenuated.
    """

def plot_audio_stft(waveform, sr, title=None):
    """
    Render STFT magnitude spectrogram of a 1D waveform.
    Log-scaled, with time on x-axis and frequency on y-axis.
    """

def plot_comparison_grid(original, filtered, mag_orig, mag_filt, phase_orig, phase_filt):
    """
    6-panel grid: [orig image, filtered image]
                  [orig magnitude, filtered magnitude]
                  [orig phase, filtered phase]
    """
```

---

## 7.4 Experiment Metadata in Alignment Scripts

### Modify `run_align_filtered.py`
- Write `run_metadata.json` at start of run
- Add columns to output CSV: `k`, `bootstrap_n`, `bootstrap_ci`, `outlier_q`, `git_hash`, `timestamp`
- Write `manifests/` directory with per-pair sample key lists

### Modify `run_align_triangle.py`
- Same metadata treatment

### Modify `scripts/plot_results.py`
- Write `figures/plot_metadata.json` with input file hashes, plot parameters

---

## 7.5 Data Manifests

Each alignment run saves:
```
results/manifests/
├── {encoder}_{intervention}_vs_{llm_model}_{prompt}.json
│   {
│       "common_keys": ["sample_0", "sample_1", ...],
│       "n_sensory": 1024,
│       "n_llm": 1024,
│       "n_common": 1020,
│       "n_excluded": 4,
│       "excluded_keys": ["sample_55", ...],
│       "sensory_dir": "runs/wit_filtered/dinov2-base_lowpass_0.10",
│       "llm_dir": "runs/wit_imagine/Qwen3_4B_tokens128_see_prompt"
│   }
```

---

## 7.6 Model Integrity

### Modify `run_embed_filtered.py`
At model load time, save:
```json
{
    "model_name": "facebook/dinov2-base",
    "model_class": "Dinov2Model",
    "num_parameters": 85800000,
    "checkpoint_hash": "sha256:abc123...",  // for BEATs local checkpoint
    "hf_revision": "main",                 // for HF models
    "config": { ... }                      // model.config.__dict__
}
```

---

## 7.7 Download/Setup Scripts

### `scripts/setup_data.sh`
```bash
#!/bin/bash
# Download and prepare all required data and models

# 1. BEATs checkpoint
mkdir -p downloads/beats_models
wget -O downloads/beats_models/BEATs_iter3.pt \
    "https://valle.blob.core.windows.net/share/BEATs/BEATs_iter3.pt"

# 2. AudioCaps (instructions + directory setup)
mkdir -p downloads/audiocaps_data/audiocaps_raw_audio

# 3. WiT dataset (auto-downloaded by HF datasets)
python -c "from datasets import load_dataset; load_dataset('minhuh/prh', revision='wit_1024', split='train')"

# 4. Verify
python scripts/verify_setup.py
```

### `scripts/verify_setup.py`
Checks all required files/directories exist, prints status.

---

## 7.8 Wire Up configs/experiments.yaml

The `--config` argument in `run_embed_filtered.py` is dead code. Fix:
- Parse the YAML config and use values as defaults for CLI arguments
- CLI arguments override config values (standard pattern)
- Log which config file was used in `run_metadata.json`

---

## 7.9 Error Logging

Each script writes to `{output_dir}/errors.log`:
```
[2026-02-16T12:34:56Z] ERROR processing sample_55: FileNotFoundError: ...
[2026-02-16T12:35:01Z] ERROR processing sample_102: RuntimeError: CUDA OOM
```

Processing summary saved as `{output_dir}/run_summary.json`:
```json
{
    "n_total": 1024,
    "n_processed": 1020,
    "n_skipped": 3,
    "n_errors": 1,
    "errors": [{"sample": "sample_55", "error": "FileNotFoundError: ..."}],
    "elapsed_seconds": 342.5,
    "samples_per_second": 2.98
}
```

---

## 7.10 Bootstrap Reproducibility

Fix: set a fixed seed before bootstrap resampling in `src/utils/metrics.py`:
```python
def bootstrap_alignment(..., seed=42):
    rng = torch.Generator()
    rng.manual_seed(seed)
    # Use rng in torch.randint calls
```

Record the seed in output metadata.

---

## Files to Create
| File | Purpose |
|------|---------|
| `src/tracking/__init__.py` | Module init |
| `src/tracking/context.py` | Run context & metadata capture |
| `src/tracking/artifacts.py` | Intermediate artifact saving |
| `src/tracking/checksums.py` | File hashing & model/data integrity |
| `src/frequency/visualization.py` | Frequency domain rendering functions |
| `scripts/setup_data.sh` | Dataset & model download script |
| `scripts/verify_setup.py` | Environment verification |
| `tests/test_tracking.py` | Tests for tracking module |
| `tests/test_freq_viz.py` | Tests for frequency visualizations |

## Files to Modify
| File | Change |
|------|--------|
| `run_embed_filtered.py` | Add artifact saving, metadata, error logging |
| `run_align_filtered.py` | Add metadata, manifests, hyperparams in CSV |
| `run_align_triangle.py` | Add metadata, manifests |
| `scripts/plot_results.py` | Add plot metadata |
| `src/utils/metrics.py` | Add seed parameter to bootstrap |
| `configs/experiments.yaml` | Wire up as actual config source |

## Storage Estimate (per full run)
| Artifact | Count | Size each | Total |
|----------|-------|-----------|-------|
| Embeddings (.pt) | ~40 conditions x 1024 samples | ~10KB | ~400MB |
| Filtered images (PNG) | ~20 vision conditions x 1024 | ~50KB | ~1GB |
| Filtered audio (WAV) | ~10 audio conditions x 975 | ~500KB | ~4.9GB |
| Freq viz (PNG) | ~30 conditions x 1024 x 3 types | ~30KB | ~2.8GB |
| Spectrograms (PNG) | ~6 conditions x 975 | ~50KB | ~300MB |
| CSVs + metadata | ~100 files | ~10KB | ~1MB |
| **Total estimate** | | | **~9.5GB** |

Can be reduced by saving only a representative subset (e.g., first 50 samples) 
for visualization artifacts while saving all embeddings.
