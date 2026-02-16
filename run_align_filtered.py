"""
Frequency-resolved alignment computation pipeline.

Computes alignment (mutual-kNN with bootstrap CIs and linear CKA) between
filtered sensory encoder embeddings and LLM generative representations across
all intervention conditions.

Produces a comprehensive CSV with one row per
(llm, prompt, encoder, intervention, layer, metric) combination.

Usage:
    python run_align_filtered.py \
        --llm_run_dir runs/wit_imagine \
        --filtered_dir runs/wit_filtered \
        --output results/alignment_vision.csv

    python run_align_filtered.py \
        --llm_run_dir runs/audiocaps_imagine \
        --filtered_dir runs/audiocaps_filtered \
        --output results/alignment_audio.csv \
        --all_layers
"""

import argparse
import re
import math
import time
from pathlib import Path

import yaml
import torch
import torch.nn.functional as F
import pandas as pd

from src.utils.align import load_pt_embeddings
from src.utils.metrics import AlignmentMetrics, bootstrap_alignment, remove_outliers
from src.tracking import RunContext


def _load_config_defaults(config_path):
    """Load YAML config and return the 'defaults' section, or empty dict."""
    try:
        with open(config_path) as f:
            cfg = yaml.safe_load(f) or {}
        return cfg.get("defaults", {})
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Directory name parsers
# ---------------------------------------------------------------------------

# Known encoder prefixes — used to split filtered dirnames
KNOWN_ENCODERS = [
    "dinov2-base",
    "dinov2-large",
    "dinov2-giant",
    "BEATs_iter3_plus_AS2M",
    "BEATs_iter3",
]


def parse_llm_dirname(name):
    """
    Parse an LLM subdirectory name into (model, prompt_type).

    Examples:
        "Qwen3_4B_tokens128_see_prompt"  -> ("qwen3_4b", "see_prompt")
        "Qwen3_14B_tokens128_hear_prompt" -> ("qwen3_14b", "hear_prompt")
        "Qwen3_4B_tokens0_caption"       -> ("qwen3_4b", "caption")
        "Qwen3_32B_tokens128_plain_prompt" -> ("qwen3_32b", "plain_prompt")

    Returns:
        Tuple of (llm_model: str, prompt_type: str).
    """
    # Pattern: {Model}_tokens{N}_{prompt_key}
    m = re.match(r"^(.+?)_tokens(\d+)_(.+)$", name)
    if m:
        model_part = m.group(1).lower()
        prompt_type = m.group(3)
        return (model_part, prompt_type)

    # Fallback: return entire name as model, empty prompt
    return (name.lower(), "unknown")


def parse_filtered_dirname(name):
    """
    Parse a filtered sensory encoder directory name into
    (encoder, intervention_type, intervention_param).

    Examples:
        "dinov2-base_lowpass_0.10"       -> ("dinov2-base", "lowpass", "0.10")
        "dinov2-base_magnitude_only"     -> ("dinov2-base", "magnitude_only", "")
        "dinov2-base_original"           -> ("dinov2-base", "original", "")
        "BEATs_iter3_lowpass_2000hz"     -> ("BEATs_iter3", "lowpass", "2000hz")
        "BEATs_iter3_phase_only"         -> ("BEATs_iter3", "phase_only", "")
        "dinov2-base_blur_0.20"          -> ("dinov2-base", "blur", "0.20")
        "dinov2-base_spectrogram"        -> ("dinov2-base", "spectrogram", "")
        "dinov2-base_spectrogram_lowpass_2000hz" -> ("dinov2-base", "spectrogram_lowpass", "2000hz")

    Returns:
        Tuple of (encoder: str, intervention_type: str, intervention_param: str).
    """
    # Try each known encoder prefix (longest first to handle BEATs_iter3_plus_AS2M)
    for enc in KNOWN_ENCODERS:
        prefix = enc + "_"
        if name.startswith(prefix):
            remainder = name[len(prefix) :]
            return _parse_intervention_remainder(enc, remainder)

    # Fallback: split on first underscore
    parts = name.split("_", 1)
    if len(parts) == 2:
        return _parse_intervention_remainder(parts[0], parts[1])
    return (name, "unknown", "")


def _parse_intervention_remainder(encoder, remainder):
    """
    Parse the intervention portion after the encoder prefix.

    Examples:
        "lowpass_0.10"             -> ("lowpass", "0.10")
        "lowpass_2000hz"           -> ("lowpass", "2000hz")
        "magnitude_only"           -> ("magnitude_only", "")
        "original"                 -> ("original", "")
        "spectrogram"              -> ("spectrogram", "")
        "spectrogram_lowpass_2000hz" -> ("spectrogram_lowpass", "2000hz")
        "blur_0.20"                -> ("blur", "0.20")
        "phase_scrambled"          -> ("phase_scrambled", "")
    """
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
    if remainder in parameterless:
        return (encoder, remainder, "")

    # spectrogram_lowpass_<param> or spectrogram_highpass_<param>
    m = re.match(r"^spectrogram_(lowpass|highpass)_(.+)$", remainder)
    if m:
        return (encoder, f"spectrogram_{m.group(1)}", m.group(2))

    # <direction>_<param> (e.g. lowpass_0.10, highpass_2000hz, blur_0.20)
    m = re.match(r"^(lowpass|highpass|bandpass|blur)_(.+)$", remainder)
    if m:
        return (encoder, m.group(1), m.group(2))

    # Unknown pattern
    return (encoder, remainder, "")


def infer_dataset(path_str):
    """Infer dataset name from a directory path string."""
    s = str(path_str).lower()
    if "wit" in s:
        return "wit"
    elif "audiocaps" in s:
        return "audiocaps"
    return "unknown"


def infer_modality(encoder_name):
    """Infer modality from encoder name."""
    enc_lower = encoder_name.lower()
    if "dinov2" in enc_lower:
        return "vision"
    elif "beats" in enc_lower:
        return "audio"
    return "unknown"


# ---------------------------------------------------------------------------
# Embedding processing
# ---------------------------------------------------------------------------


def process_sensory_embeddings(emb_dict):
    """
    Process sensory encoder embeddings to (D,) per sample.

    Handles shapes:
        (1, T_tokens, D) -> mean over tokens -> (D,)
        (1, D) -> (D,)
        (D,) -> (D,)
    """
    processed = {}
    for k, v in emb_dict.items():
        # Squeeze leading batch dims of size 1
        while v.ndim > 1 and v.shape[0] == 1:
            v = v.squeeze(0)
        # If still 2D (T_tokens, D), mean-pool over tokens
        if v.ndim == 2:
            v = v.mean(dim=0)
        processed[k] = v
    return processed


def process_llm_embeddings(emb_dict):
    """
    Process LLM embeddings to (L, D) per sample.

    Handles shapes:
        (1, L, T_gen_tokens, D) -> mean over tokens -> squeeze -> (L, D)
        (1, L, D) -> squeeze -> (L, D)
        (L, D) -> (L, D)
    """
    processed = {}
    for k, v in emb_dict.items():
        # Squeeze leading batch dim
        while v.ndim > 2 and v.shape[0] == 1:
            v = v.squeeze(0)
        # If 3D (L, T, D), mean over tokens
        if v.ndim == 3:
            v = v.mean(dim=1)  # (L, D)
        processed[k] = v
    return processed


# ---------------------------------------------------------------------------
# Core alignment computation
# ---------------------------------------------------------------------------


def compute_filtered_alignment(
    sensory_dir,
    llm_dir,
    k=10,
    bootstrap_n=1000,
    bootstrap_ci=0.95,
    outlier_q=0.95,
    all_layers=False,
    device="cpu",
):
    """
    Compute alignment between sensory encoder and LLM embeddings.

    Args:
        sensory_dir: Path to filtered sensory encoder embeddings.
        llm_dir: Path to LLM generative embeddings.
        k: k for mutual-kNN.
        bootstrap_n: Number of bootstrap resamples.
        bootstrap_ci: Confidence interval width.
        outlier_q: Quantile for outlier clamping.
        all_layers: If True, compute per-layer alignment in addition to mean.
        device: Torch device string.

    Returns:
        List of row dicts with alignment results.
    """
    # Load embeddings
    m1_dict = load_pt_embeddings(sensory_dir)
    m2_dict = load_pt_embeddings(llm_dir)

    if not m1_dict or not m2_dict:
        return []

    # Process embeddings
    m1_dict = process_sensory_embeddings(m1_dict)
    m2_dict = process_llm_embeddings(m2_dict)

    # Pair by common keys
    common_keys = sorted(set(m1_dict) & set(m2_dict))
    if len(common_keys) < 10:
        return []

    x = torch.stack([m1_dict[k_] for k_ in common_keys])  # (N, D)
    y_all = torch.stack([m2_dict[k_] for k_ in common_keys])  # (N, L, D) or (N, D)

    n_samples = len(common_keys)

    # Handle case where LLM embeddings are already (N, D) — single layer / mean
    if y_all.ndim == 2:
        y_all = y_all.unsqueeze(1)  # (N, 1, D)

    # Outlier clamping and device
    x = remove_outliers(x.float(), q=outlier_q).to(device)
    y_all = remove_outliers(y_all.float(), q=outlier_q).to(device)

    # L2 normalize sensory features
    x = F.normalize(x, p=2, dim=-1)

    n_layers = y_all.shape[1]
    rows = []

    # Per-layer alignment
    if all_layers:
        for layer_idx in range(n_layers):
            y_layer = F.normalize(y_all[:, layer_idx, :], p=2, dim=-1)
            layer_rows = _compute_metrics(
                x, y_layer, k, bootstrap_n, bootstrap_ci, layer_idx, n_samples
            )
            rows.extend(layer_rows)

    # Mean-layer alignment
    y_mean = F.normalize(y_all.mean(dim=1), p=2, dim=-1)
    mean_rows = _compute_metrics(
        x, y_mean, k, bootstrap_n, bootstrap_ci, "mean", n_samples
    )
    rows.extend(mean_rows)

    return rows


def _compute_metrics(x, y, k, bootstrap_n, bootstrap_ci, layer, n_samples):
    """Compute mutual-kNN (with bootstrap) and CKA for a given layer."""
    rows = []

    # Mutual-kNN with bootstrap
    mknn_result = bootstrap_alignment(
        x,
        y,
        AlignmentMetrics.mutual_knn,
        n_bootstrap=bootstrap_n,
        ci=bootstrap_ci,
        topk=k,
    )
    rows.append(
        {
            "layer": layer,
            "metric": "mutual_knn",
            "score": mknn_result["score"],
            "ci_low": mknn_result["ci_low"],
            "ci_high": mknn_result["ci_high"],
            "bootstrap_std": mknn_result["std"],
            "n_samples": n_samples,
        }
    )

    # CKA (no bootstrap for speed)
    cka_score = AlignmentMetrics.cka(x, y)
    if not isinstance(cka_score, (int, float)):
        cka_score = cka_score.item()
    rows.append(
        {
            "layer": layer,
            "metric": "cka",
            "score": cka_score,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "bootstrap_std": float("nan"),
            "n_samples": n_samples,
        }
    )

    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Compute frequency-resolved alignment between filtered "
        "sensory encoder embeddings and LLM representations."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiments.yaml",
        help="Path to experiment config YAML (provides defaults for hyperparams).",
    )
    parser.add_argument(
        "--llm_run_dir",
        type=str,
        required=True,
        help="Root dir of LLM runs, e.g. 'runs/wit_imagine'",
    )
    parser.add_argument(
        "--filtered_dir",
        type=str,
        required=True,
        help="Root dir of filtered embeddings, e.g. 'runs/wit_filtered'",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/alignment_filtered.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="k for mutual-kNN (default: from config or 10).",
    )
    parser.add_argument(
        "--bootstrap_n",
        type=int,
        default=None,
        help="Number of bootstrap resamples (default: from config or 1000).",
    )
    parser.add_argument(
        "--bootstrap_ci",
        type=float,
        default=None,
        help="Bootstrap CI width (default: from config or 0.95).",
    )
    parser.add_argument(
        "--all_layers",
        action="store_true",
        help="Include per-layer alignment (not just mean-layer).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device for computation (default: cuda if available, else cpu).",
    )
    parser.add_argument(
        "--outlier_q",
        type=float,
        default=None,
        help="Outlier clamping quantile (default: from config or 0.95).",
    )
    args = parser.parse_args()

    # Load config defaults and apply where CLI args were not provided
    cfg = _load_config_defaults(args.config)
    if args.k is None:
        args.k = cfg.get("primary_k", 10)
    if args.bootstrap_n is None:
        args.bootstrap_n = cfg.get("bootstrap_n", 1000)
    if args.bootstrap_ci is None:
        args.bootstrap_ci = cfg.get("bootstrap_ci", 0.95)
    if args.outlier_q is None:
        args.outlier_q = cfg.get("outlier_q", 0.95)

    # Resolve device
    if args.device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"Using device: {device}")

    llm_root = Path(args.llm_run_dir)
    filtered_root = Path(args.filtered_dir)

    if not llm_root.is_dir():
        raise FileNotFoundError(f"LLM run directory not found: {llm_root}")
    if not filtered_root.is_dir():
        raise FileNotFoundError(f"Filtered directory not found: {filtered_root}")

    dataset = infer_dataset(str(filtered_root))
    results = []

    # --- Tracking setup ---
    out_path = Path(args.output)
    config_path = args.config if Path(args.config).exists() else None
    ctx = RunContext(output_dir=out_path.parent, cli_args=args, config_path=config_path)
    ctx.capture()
    ctx.add("device", device)
    ctx.add("dataset", dataset)
    ctx.save()
    print(f"  Saved run_metadata.json to {out_path.parent}")

    t_start = time.time()
    n_errors = 0

    # Discover LLM subdirectories
    llm_subdirs = sorted(
        [d for d in llm_root.iterdir() if d.is_dir() and d.name != "alignment"]
    )
    if not llm_subdirs:
        print(f"WARNING: No LLM subdirectories found in {llm_root}")

    # Discover filtered subdirectories
    filtered_subdirs = sorted([d for d in filtered_root.iterdir() if d.is_dir()])
    if not filtered_subdirs:
        print(f"WARNING: No filtered subdirectories found in {filtered_root}")

    total_pairs = len(llm_subdirs) * len(filtered_subdirs)
    pair_idx = 0

    for llm_subdir in llm_subdirs:
        llm_model, prompt_type = parse_llm_dirname(llm_subdir.name)

        for filtered_subdir in filtered_subdirs:
            pair_idx += 1
            encoder, intervention_type, intervention_param = parse_filtered_dirname(
                filtered_subdir.name
            )
            modality = infer_modality(encoder)

            print(
                f"[{pair_idx}/{total_pairs}] "
                f"{encoder}/{intervention_type} vs {llm_model}/{prompt_type}"
            )

            try:
                rows = compute_filtered_alignment(
                    sensory_dir=filtered_subdir,
                    llm_dir=llm_subdir,
                    k=args.k,
                    bootstrap_n=args.bootstrap_n,
                    bootstrap_ci=args.bootstrap_ci,
                    outlier_q=args.outlier_q,
                    all_layers=args.all_layers,
                    device=device,
                )
            except Exception as e:
                print(f"  ERROR: {e}")
                n_errors += 1
                continue

            if not rows:
                print(f"  SKIPPED (insufficient overlap)")
                continue

            # Annotate rows with metadata
            for row in rows:
                row.update(
                    {
                        "llm_model": llm_model,
                        "prompt_type": prompt_type,
                        "dataset": dataset,
                        "encoder": encoder,
                        "modality": modality,
                        "intervention_type": intervention_type,
                        "intervention_param": intervention_param,
                    }
                )

            results.extend(rows)
            # Print summary for mean-layer mutual-kNN
            mean_mknn = [
                r for r in rows if r["layer"] == "mean" and r["metric"] == "mutual_knn"
            ]
            if mean_mknn:
                s = mean_mknn[0]
                print(
                    f"  mutual_knn={s['score']:.4f} "
                    f"[{s['ci_low']:.4f}, {s['ci_high']:.4f}]"
                )

    elapsed = time.time() - t_start

    # Save results
    if results:
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Add hyperparameters to each row for full reproducibility
        for row in results:
            row["k"] = args.k
            row["bootstrap_n"] = args.bootstrap_n
            row["bootstrap_ci"] = args.bootstrap_ci
            row["outlier_q"] = args.outlier_q

        # Order columns
        col_order = [
            "llm_model",
            "prompt_type",
            "dataset",
            "encoder",
            "modality",
            "intervention_type",
            "intervention_param",
            "layer",
            "metric",
            "score",
            "ci_low",
            "ci_high",
            "bootstrap_std",
            "n_samples",
            "k",
            "bootstrap_n",
            "bootstrap_ci",
            "outlier_q",
        ]
        df = pd.DataFrame(results)
        # Reorder, keeping any extra columns at the end
        existing_cols = [c for c in col_order if c in df.columns]
        extra_cols = [c for c in df.columns if c not in col_order]
        df = df[existing_cols + extra_cols]

        df.to_csv(out_path, index=False)
        print(f"\nSaved {len(df)} rows to {out_path}")
    else:
        print("\nNo results to save.")

    # --- Save final tracking metadata ---
    ctx.add("n_result_rows", len(results))
    ctx.add("n_errors", n_errors)
    ctx.add("n_llm_subdirs", len(llm_subdirs))
    ctx.add("n_filtered_subdirs", len(filtered_subdirs))
    ctx.add("total_pairs", total_pairs)
    ctx.add("elapsed_seconds", round(elapsed, 2))
    ctx.save()

    print(f"Done. Elapsed: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
