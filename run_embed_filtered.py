"""
Filtered embedding extraction pipeline.

Applies frequency interventions to raw inputs (images or audio) before encoding
through sensory encoders (DINOv2, BEATs), then saves the resulting embeddings
as .pt files in a structured directory hierarchy.

Usage:
    python run_embed_filtered.py --model facebook/dinov2-base --dataset wit \
        --intervention lowpass_0.10

    python run_embed_filtered.py --model beats/BEATs_iter3 --dataset audiocaps \
        --intervention lowpass_2000hz

    # Spectrogram bridge: audio data encoded through vision model
    python run_embed_filtered.py --model facebook/dinov2-base --dataset audiocaps \
        --intervention spectrogram
"""

import argparse
import logging
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
import torchaudio
import yaml

logger = logging.getLogger(__name__)

from src.frequency import (
    fft2_bandpass,
    fft2_lowpass,
    fft2_highpass,
    gaussian_blur_matched,
    energy_matched_shuffle,
    reconstruct_magnitude_only,
    reconstruct_phase_only,
    reconstruct_phase_scrambled,
    stft_bandpass,
    stft_lowpass,
    stft_highpass,
    time_reverse,
    reconstruct_magnitude_only_audio,
    reconstruct_phase_only_audio,
    reconstruct_phase_scrambled_audio,
    waveform_to_spectrogram_image,
)
from src.models.embedders import prepare_for_dino, encode_dino_from_tensor

# Heavy imports (transformers, BEATs, datasets) are deferred to main() to
# allow unit-testing helper functions without those dependencies installed.
# from src.models.loaders import load_model
# from src.datasets.loaders import load_dataset_by_name


# ---------------------------------------------------------------------------
# Intervention string parsing
# ---------------------------------------------------------------------------


def parse_intervention(intervention_str):
    """
    Parse a CLI intervention string into (type, params) tuple.

    Examples:
        "lowpass_0.10"               -> ("lowpass", {"cutoff": 0.10})
        "highpass_0.35"              -> ("highpass", {"cutoff": 0.35})
        "lowpass_2000hz"             -> ("lowpass", {"cutoff_hz": 2000.0})
        "highpass_500hz"             -> ("highpass", {"cutoff_hz": 500.0})
        "bandpass_0.10_0.50"         -> ("bandpass", {"low": 0.10, "high": 0.50})
        "magnitude_only"             -> ("magnitude_only", {})
        "phase_only"                 -> ("phase_only", {})
        "phase_scrambled"            -> ("phase_scrambled", {})
        "blur_0.20"                  -> ("blur", {"cutoff": 0.20})
        "shuffle"                    -> ("shuffle", {})
        "time_reversed"              -> ("time_reversed", {})
        "spectrogram"                -> ("spectrogram", {})
        "spectrogram_lowpass_2000hz" -> ("spectrogram_lowpass", {"cutoff_hz": 2000.0})
        "original"                   -> ("original", {})

    Returns:
        Tuple of (intervention_type: str, params: dict).

    Raises:
        ValueError: if the intervention string is not recognized.
    """
    s = intervention_str.strip()

    # Parameterless interventions
    parameterless = {
        "original",
        "magnitude_only",
        "phase_only",
        "phase_scrambled",
        "shuffle",
        "time_reversed",
        "spectrogram",
    }
    if s in parameterless:
        return (s, {})

    # spectrogram_lowpass_<value>hz
    m = re.match(r"^spectrogram_(lowpass|highpass)_(\d+(?:\.\d+)?)hz$", s)
    if m:
        direction = m.group(1)
        hz_val = float(m.group(2))
        return (f"spectrogram_{direction}", {"cutoff_hz": hz_val})

    # bandpass_<lo>hz_<hi>hz  (Hz values for audio)
    m = re.match(r"^bandpass_(\d+(?:\.\d+)?)hz_(\d+(?:\.\d+)?)hz$", s)
    if m:
        return ("bandpass", {"low_hz": float(m.group(1)), "high_hz": float(m.group(2))})

    # bandpass_<lo>_<hi>  (normalized cutoffs for images, NOT Hz)
    # WARNING: For audio, use bandpass_<lo>hz_<hi>hz instead.
    m = re.match(r"^bandpass_([\d.]+)_([\d.]+)$", s)
    if m:
        return ("bandpass", {"low": float(m.group(1)), "high": float(m.group(2))})

    # lowpass_butterworth_<val> / highpass_butterworth_<val> (image, Butterworth mode)
    m = re.match(r"^(lowpass|highpass)_butterworth_([\d.]+)$", s)
    if m:
        direction = m.group(1)
        cutoff = float(m.group(2))
        return (direction, {"cutoff": cutoff, "mode": "butterworth"})

    # lowpass/highpass with hz suffix (audio)
    m = re.match(r"^(lowpass|highpass)_(\d+(?:\.\d+)?)hz$", s)
    if m:
        direction = m.group(1)
        hz_val = float(m.group(2))
        return (direction, {"cutoff_hz": hz_val})

    # lowpass/highpass with normalized cutoff (image)
    m = re.match(r"^(lowpass|highpass)_([\d.]+)$", s)
    if m:
        direction = m.group(1)
        cutoff = float(m.group(2))
        return (direction, {"cutoff": cutoff})

    # blur_<cutoff>
    m = re.match(r"^blur_([\d.]+)$", s)
    if m:
        return ("blur", {"cutoff": float(m.group(1))})

    raise ValueError(
        f"Unrecognized intervention string: '{intervention_str}'. "
        f"Expected one of: lowpass_<val>, highpass_<val>, lowpass_<val>hz, "
        f"highpass_<val>hz, bandpass_<lo>_<hi>, magnitude_only, phase_only, "
        f"phase_scrambled, blur_<val>, shuffle, time_reversed, spectrogram, "
        f"spectrogram_lowpass_<val>hz, original"
    )


# ---------------------------------------------------------------------------
# Modality and filename helpers
# ---------------------------------------------------------------------------


def get_modality(dataset_name):
    """Return 'vision' or 'audio' based on dataset name."""
    if dataset_name in ("wit",):
        return "vision"
    elif dataset_name in ("audiocaps",):
        return "audio"
    else:
        raise ValueError(f"Unknown dataset modality for: {dataset_name}")


def get_filename_base(dataset_name, idx, sample):
    """
    Produce the filename stem for a sample, matching the existing pipeline's
    naming convention so alignment pairing by filename works.

    WiT:      "sample_0", "sample_1", ...
    AudioCaps: "{youtube_id}_{start_time}.wav"  (from sample["file_name"])
    """
    if dataset_name == "wit":
        return f"sample_{idx}"
    elif dataset_name == "audiocaps":
        return sample["file_name"]
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


def get_output_dir(dataset_name, model_name, intervention_str):
    """
    Compute the output directory for filtered embeddings.

    Standard:   runs/{dataset}_filtered/{model_short}_{intervention}/
    Spectrogram: runs/{dataset}_spectrogram_bridge/{model_short}_{intervention}/
    """
    model_short = model_name.split("/")[-1]

    if intervention_str.startswith("spectrogram"):
        root = f"{dataset_name}_spectrogram_bridge"
    else:
        root = f"{dataset_name}_filtered"

    out_dir = Path("runs") / root / f"{model_short}_{intervention_str}"
    return out_dir


# ---------------------------------------------------------------------------
# Raw input loading
# ---------------------------------------------------------------------------


def load_raw_input(dataset_name, sample, dataset_info):
    """
    Load the raw input for a sample.

    Returns:
        For vision (WiT): (3, H, W) float tensor in [0, 1]
        For audio (AudioCaps): (1, T) float tensor at 16kHz
    """
    if dataset_name == "wit":
        pil_image = sample["image"]
        # Convert PIL -> (C, H, W) float tensor in [0, 1]
        # Manual conversion avoids torchvision dependency
        pil_rgb = pil_image.convert("RGB")
        arr = np.array(pil_rgb, dtype=np.float32) / 255.0  # (H, W, 3)
        image_tensor = torch.from_numpy(arr).permute(2, 0, 1)  # (3, H, W)
        return image_tensor

    elif dataset_name == "audiocaps":
        audio_dir = dataset_info["audio_dir"]
        wav_path = audio_dir / sample["file_name"]
        waveform, sr = torchaudio.load(str(wav_path))
        # Mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        # Resample to 16kHz
        if sr != 16000:
            waveform = torchaudio.transforms.Resample(sr, 16000)(waveform)
        return waveform

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


# ---------------------------------------------------------------------------
# Intervention application
# ---------------------------------------------------------------------------

# Valid interventions per modality
VISION_INTERVENTIONS = {
    "lowpass",
    "highpass",
    "bandpass",
    "magnitude_only",
    "phase_only",
    "phase_scrambled",
    "blur",
    "shuffle",
    "original",
}
AUDIO_INTERVENTIONS = {
    "lowpass",
    "highpass",
    "bandpass",
    "magnitude_only",
    "phase_only",
    "phase_scrambled",
    "time_reversed",
    "original",
}
# Spectrogram interventions apply to audio data but produce vision-like outputs
SPECTROGRAM_INTERVENTIONS = {
    "spectrogram",
    "spectrogram_lowpass",
    "spectrogram_highpass",
}


def apply_intervention(
    raw_input, intervention_type, params, modality, spectrogram_kwargs=None
):
    """
    Apply a frequency intervention to a raw input tensor.

    Args:
        raw_input: (C, H, W) image tensor or (1, T) waveform tensor.
        intervention_type: string from parse_intervention().
        params: dict from parse_intervention().
        modality: 'vision' or 'audio'.
        spectrogram_kwargs: optional dict of kwargs for waveform_to_spectrogram_image
            (n_mels, n_fft, hop_length, colormap, target_size).

    Returns:
        Filtered tensor. For spectrogram interventions on audio, returns a
        (3, 224, 224) image tensor.
    """
    if intervention_type == "original":
        return raw_input

    spec_kw = spectrogram_kwargs or {}

    # --- Spectrogram interventions (audio -> image) ---
    if intervention_type in SPECTROGRAM_INTERVENTIONS:
        if modality != "audio":
            raise ValueError(
                f"Spectrogram interventions only apply to audio data, "
                f"got modality='{modality}'"
            )
        waveform = raw_input
        if intervention_type == "spectrogram":
            return waveform_to_spectrogram_image(waveform, sr=16000, **spec_kw)
        elif intervention_type == "spectrogram_lowpass":
            filtered_wav = stft_lowpass(
                waveform, sr=16000, cutoff_hz=params["cutoff_hz"]
            )
            return waveform_to_spectrogram_image(filtered_wav, sr=16000, **spec_kw)
        elif intervention_type == "spectrogram_highpass":
            filtered_wav = stft_highpass(
                waveform, sr=16000, cutoff_hz=params["cutoff_hz"]
            )
            return waveform_to_spectrogram_image(filtered_wav, sr=16000, **spec_kw)

    # --- Vision interventions ---
    if modality == "vision":
        if intervention_type not in VISION_INTERVENTIONS:
            raise ValueError(
                f"Intervention '{intervention_type}' not supported for vision. "
                f"Valid: {VISION_INTERVENTIONS}"
            )
        img = raw_input
        if intervention_type == "lowpass":
            return fft2_lowpass(img, cutoff=params["cutoff"], mode=params.get("mode", "hard"))
        elif intervention_type == "highpass":
            return fft2_highpass(img, cutoff=params["cutoff"], mode=params.get("mode", "hard"))
        elif intervention_type == "bandpass":
            return fft2_bandpass(
                img, low_cutoff=params["low"], high_cutoff=params["high"]
            )
        elif intervention_type == "magnitude_only":
            return reconstruct_magnitude_only(img)
        elif intervention_type == "phase_only":
            return reconstruct_phase_only(img)
        elif intervention_type == "phase_scrambled":
            return reconstruct_phase_scrambled(img)
        elif intervention_type == "blur":
            return gaussian_blur_matched(img, cutoff=params["cutoff"])
        elif intervention_type == "shuffle":
            return energy_matched_shuffle(img)

    # --- Audio interventions ---
    elif modality == "audio":
        if intervention_type not in AUDIO_INTERVENTIONS:
            raise ValueError(
                f"Intervention '{intervention_type}' not supported for audio. "
                f"Valid: {AUDIO_INTERVENTIONS}"
            )
        wav = raw_input
        sr = 16000
        if intervention_type == "lowpass":
            return stft_lowpass(wav, sr=sr, cutoff_hz=params["cutoff_hz"])
        elif intervention_type == "highpass":
            return stft_highpass(wav, sr=sr, cutoff_hz=params["cutoff_hz"])
        elif intervention_type == "bandpass":
            # Support both Hz keys (from bandpass_<lo>hz_<hi>hz) and
            # normalized keys (from bandpass_<lo>_<hi>).
            low = params.get("low_hz", params.get("low", 0.0))
            high = params.get("high_hz", params.get("high", sr / 2.0))
            # F6: warn if audio bandpass values look like normalized cutoffs
            if low < 10.0 and high < 10.0:
                import warnings

                warnings.warn(
                    f"Audio bandpass cutoffs (low={low}, high={high}) are very small. "
                    f"Did you pass normalized cutoffs instead of Hz? "
                    f"For audio, use Hz values (e.g., 500, 2000).",
                    stacklevel=2,
                )
            return stft_bandpass(wav, sr=sr, low_hz=low, high_hz=high)
        elif intervention_type == "magnitude_only":
            return reconstruct_magnitude_only_audio(wav, sr=sr)
        elif intervention_type == "phase_only":
            return reconstruct_phase_only_audio(wav, sr=sr)
        elif intervention_type == "phase_scrambled":
            return reconstruct_phase_scrambled_audio(wav, sr=sr)
        elif intervention_type == "time_reversed":
            return time_reverse(wav)

    raise ValueError(f"Unhandled intervention: {intervention_type} for {modality}")


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------


def encode(model, filtered_input, model_name, intervention_type, device="cuda"):
    """
    Encode a (possibly filtered) input through the appropriate sensory encoder.

    Args:
        model: loaded model (DINOv2 or BEATs).
        filtered_input: output of apply_intervention().
        model_name: e.g. "facebook/dinov2-base", "beats/BEATs_iter3".
        intervention_type: needed to route spectrogram interventions to DINOv2.
        device: target device string.

    Returns:
        Embedding tensor (on CPU).
    """
    is_spectrogram = intervention_type in SPECTROGRAM_INTERVENTIONS
    is_dino = "dinov2" in model_name.lower()

    if is_dino or is_spectrogram:
        # Vision encoder path (DINOv2)
        pixel_values = prepare_for_dino(filtered_input, target_size=224)
        embedding = encode_dino_from_tensor(model, pixel_values, device=device)
        return embedding.cpu()

    elif "beats" in model_name.lower():
        # Audio encoder path (BEATs)
        waveform = filtered_input.to(device)
        padding_mask = torch.zeros_like(waveform).bool().to(device)
        with torch.no_grad():
            audio_features = model.extract_features(
                waveform, padding_mask=padding_mask
            )[0]
        return audio_features.cpu()

    else:
        raise ValueError(f"Unknown model for encoding: {model_name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _load_config(config_path):
    """Load full YAML config, or empty dict on failure."""
    try:
        with open(config_path) as f:
            return yaml.safe_load(f) or {}
    except Exception as e:
        # F5 fix: warn on config parse failure instead of silently using empty defaults
        logger.warning(
            "Failed to load config from %s: %s. Using empty defaults.",
            config_path,
            e,
        )
        return {}


def main():
    parser = argparse.ArgumentParser(
        description="Generate filtered embeddings for frequency intervention experiments."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiments.yaml",
        help="Path to experiment config YAML.",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model name, e.g. 'facebook/dinov2-base', 'beats/BEATs_iter3'",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Dataset name, e.g. 'wit', 'audiocaps'",
    )
    parser.add_argument(
        "--intervention",
        type=str,
        required=True,
        help="Intervention string, e.g. 'lowpass_0.10', 'original'",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        default=True,
        help="Skip samples whose .pt file already exists.",
    )
    parser.add_argument(
        "--no_skip_existing",
        action="store_true",
        default=False,
        help="Force re-generation of all embeddings.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device for model inference (default: auto-detect).",
    )
    # Tracking options
    # F3 fix: defaults changed to False to prevent disk flooding (~50+ GB artifacts)
    # when running full experiments. Users must opt in with --save_inputs.
    parser.add_argument(
        "--save_inputs",
        action="store_true",
        default=False,
        help="Save filtered inputs as images/audio alongside embeddings (off by default).",
    )
    parser.add_argument(
        "--no_save_inputs",
        action="store_true",
        default=False,
        help="Disable saving filtered inputs (default behavior).",
    )
    parser.add_argument(
        "--save_freq_viz",
        action="store_true",
        default=False,
        help="Save frequency domain visualizations (magnitude, phase; off by default).",
    )
    parser.add_argument(
        "--no_save_freq_viz",
        action="store_true",
        default=False,
        help="Disable frequency visualizations (default behavior).",
    )
    parser.add_argument(
        "--max_viz_samples",
        type=int,
        default=50,
        help="Max samples to save freq visualizations for (-1 for all).",
    )
    args = parser.parse_args()

    # F6 fix: auto-detect device if not specified
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    skip_existing = args.skip_existing and not args.no_skip_existing
    do_save_inputs = args.save_inputs and not args.no_save_inputs
    do_save_freq_viz = args.save_freq_viz and not args.no_save_freq_viz

    # Load config for spectrogram parameters and metadata
    config = _load_config(args.config)
    e4_cfg = config.get("E4_spectrogram_bridge", {})
    spectrogram_kwargs = {}
    for key in ("n_mels", "n_fft", "hop_length", "target_size", "colormap"):
        if key in e4_cfg:
            spectrogram_kwargs[key] = e4_cfg[key]

    # Set seeds for reproducibility of stochastic interventions
    seeds = {"torch": 42, "numpy": 42}
    torch.manual_seed(seeds["torch"])
    np.random.seed(seeds["numpy"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seeds["torch"])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Parse the intervention
    intervention_type, intervention_params = parse_intervention(args.intervention)
    modality = get_modality(args.dataset)

    # Determine if this is a spectrogram bridge case
    is_spectrogram = intervention_type in SPECTROGRAM_INTERVENTIONS

    # Validate model/modality/intervention compatibility
    if is_spectrogram and "dinov2" not in args.model.lower():
        raise ValueError(
            f"Spectrogram interventions require a vision model (DINOv2), "
            f"but got model='{args.model}'"
        )

    # Lazy imports for heavy dependencies (transformers, BEATs, HF datasets)
    from src.models.loaders import load_model
    from src.datasets.loaders import load_dataset_by_name

    # Load model
    hf_token = os.getenv("HF_TOKEN")
    print(f"Loading model: {args.model}")
    model, processor = load_model(args.model, hf_token=hf_token, device=args.device)
    print(f"Model loaded on {args.device}")

    # Load dataset
    print(f"Loading dataset: {args.dataset}")
    dataset_info = load_dataset_by_name(args.dataset, hf_token=hf_token)
    dataset = dataset_info["data"]

    # Output directory
    out_dir = get_output_dir(args.dataset, args.model, args.intervention)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {out_dir}")
    print(f"Intervention: {intervention_type} | Params: {intervention_params}")

    # --- Tracking setup ---
    from src.tracking import RunContext, ArtifactSaver, log_model_info

    # Write experiment metadata
    config_path = args.config if Path(args.config).exists() else None
    ctx = RunContext(
        output_dir=out_dir, cli_args=args, config_path=config_path, seeds=seeds
    )
    ctx.capture()
    ctx.add("intervention_type", intervention_type)
    ctx.add("intervention_params", intervention_params)
    ctx.add("modality", modality)
    ctx.add("is_spectrogram", is_spectrogram)
    if spectrogram_kwargs:
        ctx.add("spectrogram_kwargs", spectrogram_kwargs)
    ctx.save()
    print(f"  Saved run_metadata.json")

    # Log model info
    beats_ckpt = None
    if "beats" in args.model.lower():
        beats_ckpt = Path("downloads/beats_models/BEATs_iter3.pt")
        if not beats_ckpt.exists():
            beats_ckpt = None
    log_model_info(model, args.model, out_dir, checkpoint_path=beats_ckpt)
    print(f"  Saved model_info.json")

    # Set up artifact saver
    saver = ArtifactSaver(
        output_dir=out_dir,
        save_inputs=do_save_inputs,
        save_freq_viz=do_save_freq_viz,
        max_viz_samples=args.max_viz_samples,
    )
    saver.setup()

    # Iterate over samples
    if args.dataset == "wit":
        iterator = enumerate(dataset)
    else:
        iterator = dataset.iterrows()

    n_processed = 0
    n_skipped = 0
    t_start = time.time()

    for idx, sample in iterator:
        row = sample

        filename_base = get_filename_base(args.dataset, idx, row)
        out_path = out_dir / f"{filename_base}.pt"

        if skip_existing and out_path.exists():
            # F4 fix: validate file integrity — zero-byte files from crashed runs
            # should be re-processed, not silently skipped.
            if out_path.stat().st_size == 0:
                logger.warning(
                    "Removing zero-byte file from previous crashed run: %s",
                    out_path,
                )
                out_path.unlink()
            else:
                n_skipped += 1
                saver.record_sample(filename_base, status="skipped")
                continue

        try:
            # Load raw input
            raw_input = load_raw_input(args.dataset, row, dataset_info)

            # --- Save original input ---
            if modality == "vision":
                saver.save_image(raw_input, filename_base, subdir="inputs/original")
            else:
                saver.save_audio(
                    raw_input,
                    sr=16000,
                    filename=filename_base,
                    subdir="inputs/original",
                )

            # Per-sample seeding for stochastic interventions ensures
            # reproducibility even when --skip_existing skips some samples.
            STOCHASTIC_INTERVENTIONS = {"magnitude_only", "phase_scrambled", "shuffle"}
            if intervention_type in STOCHASTIC_INTERVENTIONS:
                torch.manual_seed(42 + idx)
                np.random.seed(42 + idx)

            # Apply frequency intervention
            filtered_input = apply_intervention(
                raw_input,
                intervention_type,
                intervention_params,
                modality,
                spectrogram_kwargs=spectrogram_kwargs,
            )

            # --- Save filtered input ---
            if is_spectrogram:
                # Spectrogram bridge: filtered_input is a (3,224,224) image
                saver.save_image(
                    filtered_input, filename_base, subdir="inputs/filtered"
                )
            elif modality == "vision":
                saver.save_image(
                    filtered_input, filename_base, subdir="inputs/filtered"
                )
                # Save frequency domain visualizations (original)
                saver.save_freq_magnitude(raw_input, f"{filename_base}_original")
                saver.save_freq_phase(raw_input, f"{filename_base}_original")
                # Save frequency domain visualizations (filtered)
                saver.save_freq_magnitude(filtered_input, f"{filename_base}_filtered")
                saver.save_freq_phase(filtered_input, f"{filename_base}_filtered")
                # Save side-by-side comparison
                saver.save_comparison(raw_input, filtered_input, filename_base)
            else:
                saver.save_audio(
                    filtered_input,
                    sr=16000,
                    filename=filename_base,
                    subdir="inputs/filtered",
                )
                # Save audio STFT visualizations
                saver.save_audio_stft_magnitude(
                    raw_input, sr=16000, filename=f"{filename_base}_original"
                )
                saver.save_audio_stft_magnitude(
                    filtered_input, sr=16000, filename=f"{filename_base}_filtered"
                )

            # Encode through model
            embedding = encode(
                model, filtered_input, args.model, intervention_type, device=args.device
            )

            # Save embedding
            torch.save(embedding, out_path)
            n_processed += 1
            saver.record_sample(filename_base, status="ok")

            if n_processed % 50 == 0:
                print(
                    f"  Processed {n_processed} samples "
                    f"(skipped {n_skipped}, latest: {filename_base})"
                )

        except Exception as e:
            print(f"  ERROR processing {filename_base}: {e}")
            saver.record_sample(filename_base, status="error", error_msg=str(e))
            continue

    elapsed = time.time() - t_start

    # --- Save tracking artifacts ---
    saver.save_manifest()
    saver.save_run_summary(
        n_total=n_processed + n_skipped + len(saver._errors),
        elapsed=elapsed,
        extra={"intervention": args.intervention, "model": args.model},
    )
    saver.save_error_log()

    # Update metadata with final counts
    ctx.add("n_processed", n_processed)
    ctx.add("n_skipped", n_skipped)
    ctx.add("n_errors", len(saver._errors))
    ctx.add("elapsed_seconds", round(elapsed, 2))
    ctx.save()

    print(f"\nDone. Processed {n_processed}, skipped {n_skipped}. Output: {out_dir}")
    print(f"  Elapsed: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
