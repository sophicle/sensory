"""
Three-way pairwise alignment for the spectrogram bridge experiment (E4).

Computes alignment between three representation spaces:
    1. BEATs embeddings (native audio encoder)
    2. Spectrogram-DINOv2 embeddings (audio-as-image via vision encoder)
    3. LLM generative representations

Produces a CSV with rows for each of the three pairs, optionally under
band-filtered spectrogram conditions.

Usage:
    python run_align_triangle.py \
        --beats_dir runs/audiocaps_sensory_encoders/BEATs_iter3 \
        --spectrogram_dir runs/audiocaps_spectrogram_bridge/dinov2-base_spectrogram \
        --llm_dir runs/audiocaps_imagine/Qwen3_4B_tokens128_hear_prompt \
        --output results/triangle_alignment.csv

    # Include band-filtered spectrogram conditions:
    python run_align_triangle.py \
        --beats_dir runs/audiocaps_sensory_encoders/BEATs_iter3 \
        --spectrogram_dir runs/audiocaps_spectrogram_bridge \
        --llm_dir runs/audiocaps_imagine/Qwen3_4B_tokens128_hear_prompt \
        --output results/triangle_alignment.csv \
        --include_filtered
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import pandas as pd

from src.utils.align import load_pt_embeddings
from src.utils.metrics import AlignmentMetrics, bootstrap_alignment, remove_outliers
from src.tracking import RunContext

# Import shared helpers from canonical location
from src.utils.alignment_helpers import (
    load_config_defaults as _load_config_defaults,
    parse_filtered_dirname,
    parse_llm_dirname,
    process_sensory_embeddings,
    process_llm_embeddings,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _safe_normalize(x, p=2, dim=-1, eps=1e-8):
    """L2-normalize, replacing zero-vectors with a small constant first.

    ``F.normalize`` on an all-zero vector produces NaN (0/0).  This guard
    replaces any sample whose norm is below *eps* with a uniform vector of
    magnitude *eps* so downstream kNN / CKA computations stay finite.
    """
    norms = x.norm(p=p, dim=dim, keepdim=True)
    zero_mask = norms < eps
    if zero_mask.any():
        import warnings

        n_zero = zero_mask.sum().item()
        warnings.warn(
            f"_safe_normalize: {n_zero} zero-vector(s) detected; "
            "replacing with eps-uniform to avoid NaN."
        )
        fill = torch.full_like(x, eps / (x.shape[dim] ** 0.5))
        x = torch.where(zero_mask, fill, x)
    return F.normalize(x, p=p, dim=dim)


# ---------------------------------------------------------------------------
# Core alignment computation for a pair
# ---------------------------------------------------------------------------


def compute_pairwise_alignment(
    emb_a,
    emb_b,
    k=10,
    bootstrap_n=1000,
    bootstrap_ci=0.95,
    outlier_q=0.95,
    device="cpu",
):
    """
    Compute mutual-kNN and CKA alignment between two embedding matrices.

    Args:
        emb_a: Tensor of shape (N, D).
        emb_b: Tensor of shape (N, D).
        k: k for mutual-kNN.
        bootstrap_n: Number of bootstrap resamples.
        bootstrap_ci: CI width.
        outlier_q: Outlier clamping quantile.
        device: Torch device.

    Returns:
        List of dicts with metric results.
    """
    x = remove_outliers(emb_a.float(), q=outlier_q).to(device)
    y = remove_outliers(emb_b.float(), q=outlier_q).to(device)
    x = _safe_normalize(x)
    y = _safe_normalize(y)

    rows = []
    n_samples = x.shape[0]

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
            "metric": "mutual_knn",
            "score": mknn_result["score"],
            "ci_low": mknn_result["ci_low"],
            "ci_high": mknn_result["ci_high"],
            "bootstrap_std": mknn_result["std"],
            "n_samples": n_samples,
        }
    )

    # CKA
    cka_score = AlignmentMetrics.cka(x, y)
    if not isinstance(cka_score, (int, float)):
        cka_score = cka_score.item()
    rows.append(
        {
            "metric": "cka",
            "score": cka_score,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "bootstrap_std": float("nan"),
            "n_samples": n_samples,
        }
    )

    return rows


def load_and_process_sensory(directory):
    """Load and process sensory embeddings to (N, D) dict."""
    raw = load_pt_embeddings(directory)
    return process_sensory_embeddings(raw)


def load_and_process_llm(directory, layer="mean"):
    """
    Load LLM embeddings and return dict of {key: (D,)} for mean-layer,
    or {key: (L, D)} for all-layers.
    """
    raw = load_pt_embeddings(directory)
    processed = process_llm_embeddings(raw)
    if layer == "mean":
        # Mean over layers -> (D,) per sample
        return {k: v.mean(dim=0) if v.ndim == 2 else v for k, v in processed.items()}
    return processed


def align_pair(
    dict_a,
    dict_b,
    pair_name,
    layer="mean",
    k=10,
    bootstrap_n=1000,
    bootstrap_ci=0.95,
    outlier_q=0.95,
    device="cpu",
    restrict_keys=None,
):
    """
    Align two embedding dicts, pairing by common keys.

    Args:
        dict_a: Dict mapping sample keys to tensors.
        dict_b: Dict mapping sample keys to tensors.
        pair_name: Label for the pair (e.g. "beats_llm").
        layer: Layer label for the output rows.
        k: k for mutual-kNN.
        bootstrap_n: Bootstrap resamples.
        bootstrap_ci: CI width.
        outlier_q: Outlier clamping quantile.
        device: Torch device.
        restrict_keys: If provided, restrict to these keys (for three-way intersection).

    Returns list of row dicts annotated with pair name and layer.
    """
    if restrict_keys is not None:
        common_keys = sorted(set(dict_a) & set(dict_b) & set(restrict_keys))
    else:
        common_keys = sorted(set(dict_a) & set(dict_b))

    if len(common_keys) < 10:
        return []

    a_stack = torch.stack([dict_a[k_] for k_ in common_keys])
    b_stack = torch.stack([dict_b[k_] for k_ in common_keys])

    # Handle multi-dim (e.g. LLM per-layer)
    # If both are 2D (N, D), compute directly
    if a_stack.ndim == 2 and b_stack.ndim == 2:
        rows = compute_pairwise_alignment(
            a_stack,
            b_stack,
            k,
            bootstrap_n,
            bootstrap_ci,
            outlier_q,
            device,
        )
        for r in rows:
            r["pair"] = pair_name
            r["layer"] = layer
        return rows

    return []


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Compute three-way alignment for the spectrogram bridge experiment."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiments.yaml",
        help="Path to experiment config YAML (provides defaults for hyperparams).",
    )
    parser.add_argument(
        "--beats_dir",
        type=str,
        required=True,
        help="Directory with BEATs embeddings (e.g. runs/audiocaps_sensory_encoders/BEATs_iter3).",
    )
    parser.add_argument(
        "--spectrogram_dir",
        type=str,
        required=True,
        help="Directory with spectrogram-DINOv2 embeddings. If --include_filtered, "
        "this is the parent dir containing subdirectories.",
    )
    parser.add_argument(
        "--llm_dir",
        type=str,
        required=True,
        help="Directory with LLM embeddings (e.g. runs/audiocaps_imagine/Qwen3_4B_tokens128_hear_prompt).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/triangle_alignment.csv",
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
        help="Bootstrap resamples (default: from config or 1000).",
    )
    parser.add_argument(
        "--bootstrap_ci",
        type=float,
        default=None,
        help="CI width (default: from config or 0.95).",
    )
    parser.add_argument(
        "--outlier_q",
        type=float,
        default=None,
        help="Outlier clamping quantile (default: from config or 0.95).",
    )
    parser.add_argument(
        "--include_filtered",
        action="store_true",
        help="Include band-filtered spectrogram conditions from subdirs of spectrogram_dir.",
    )
    parser.add_argument(
        "--all_layers",
        action="store_true",
        help="Compute per-layer alignment for LLM pairs.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device (default: cuda if available, else cpu).",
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

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    beats_path = Path(args.beats_dir)
    spec_path = Path(args.spectrogram_dir)
    llm_path = Path(args.llm_dir)

    # --- Input directory validation (M4) ---
    for label, p in [("beats_dir", beats_path), ("llm_dir", llm_path)]:
        if not p.is_dir():
            raise FileNotFoundError(f"{label} not found: {p}")
    if not spec_path.is_dir():
        raise FileNotFoundError(f"spectrogram_dir not found: {spec_path}")

    results = []

    # --- Tracking setup ---
    out_path = Path(args.output)
    config_path = args.config if Path(args.config).exists() else None
    ctx = RunContext(output_dir=out_path.parent, cli_args=args, config_path=config_path)
    ctx.capture()
    ctx.add("device", device)
    ctx.save()
    print(f"  Saved run_metadata.json to {out_path.parent}")

    t_start = time.time()
    n_errors = 0

    # Parse LLM dirname for metadata
    llm_model, prompt_type = parse_llm_dirname(llm_path.name)

    # Load BEATs embeddings
    print(f"Loading BEATs embeddings from {beats_path}...")
    beats_emb = load_and_process_sensory(beats_path)
    print(f"  Loaded {len(beats_emb)} samples.")

    # Load LLM embeddings
    print(f"Loading LLM embeddings from {llm_path}...")
    llm_emb_mean = load_and_process_llm(llm_path, layer="mean")
    print(f"  Loaded {len(llm_emb_mean)} samples.")

    # Determine spectrogram directories to process
    spec_dirs = []
    if args.include_filtered and spec_path.is_dir():
        # Look for subdirectories
        subdirs = sorted([d for d in spec_path.iterdir() if d.is_dir()])
        if subdirs:
            spec_dirs = subdirs
        else:
            spec_dirs = [spec_path]
    else:
        spec_dirs = [spec_path]

    for spec_dir in spec_dirs:
        # Parse intervention info
        _, intervention_type, intervention_param = parse_filtered_dirname(spec_dir.name)

        print(f"\nProcessing spectrogram dir: {spec_dir.name}")
        print(f"  intervention: {intervention_type} {intervention_param}")

        # Load spectrogram-DINOv2 embeddings
        spec_emb = load_and_process_sensory(spec_dir)
        if not spec_emb:
            print(f"  SKIPPED (no embeddings)")
            continue
        print(f"  Loaded {len(spec_emb)} spectrogram embeddings.")

        # --- G3: Three-way key intersection ---
        # Compute the intersection of all three embedding dicts so every pair
        # uses exactly the same samples for comparability.
        three_way_keys = sorted(set(beats_emb) & set(spec_emb) & set(llm_emb_mean))
        if len(three_way_keys) < 10:
            print(
                f"  SKIPPED (only {len(three_way_keys)} common keys across all three)"
            )
            continue
        print(f"  Three-way key intersection: {len(three_way_keys)} samples.")

        base_meta = {
            "llm_model": llm_model,
            "prompt_type": prompt_type,
            "dataset": "audiocaps",
            "intervention_type": intervention_type,
            "intervention_param": intervention_param,
        }

        # F2 fix: wrap each pair's alignment in try/except so a failure in one
        # pair (e.g. dimension mismatch) doesn't crash the entire script.
        pair_configs = [
            ("beats_llm", beats_emb, llm_emb_mean, "BEATs <-> LLM"),
            ("spectrogram_llm", spec_emb, llm_emb_mean, "Spectrogram-DINOv2 <-> LLM"),
            ("beats_spectrogram", beats_emb, spec_emb, "BEATs <-> Spectrogram-DINOv2"),
        ]
        for pair_name, dict_a, dict_b, label in pair_configs:
            print(f"  Computing {label} alignment...")
            try:
                rows = align_pair(
                    dict_a,
                    dict_b,
                    pair_name,
                    layer="mean",
                    k=args.k,
                    bootstrap_n=args.bootstrap_n,
                    bootstrap_ci=args.bootstrap_ci,
                    outlier_q=args.outlier_q,
                    device=device,
                    restrict_keys=three_way_keys,
                )
                for r in rows:
                    r.update(base_meta)
                results.extend(rows)
            except Exception as e:
                n_errors += 1
                print(f"  WARNING: {label} alignment failed: {e}")

    elapsed = time.time() - t_start

    # Save
    if results:
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Add hyperparameters to each row for full reproducibility
        for row in results:
            row["k"] = args.k
            row["bootstrap_n"] = args.bootstrap_n
            row["bootstrap_ci"] = args.bootstrap_ci
            row["outlier_q"] = args.outlier_q

        col_order = [
            "pair",
            "llm_model",
            "prompt_type",
            "dataset",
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
        existing_cols = [c for c in col_order if c in df.columns]
        extra_cols = [c for c in df.columns if c not in col_order]
        df = df[existing_cols + extra_cols]

        # F12 fix: warn when overwriting existing results
        if out_path.exists():
            print(f"\nWARNING: Overwriting existing results at {out_path}")
        df.to_csv(out_path, index=False)
        print(f"\nSaved {len(df)} rows to {out_path}")
    else:
        print("\nNo results to save.")

    # --- Save final tracking metadata ---
    ctx.add("n_result_rows", len(results))
    ctx.add("n_errors", n_errors)
    ctx.add("n_spectrogram_dirs", len(spec_dirs))
    ctx.add("elapsed_seconds", round(elapsed, 2))
    ctx.save()

    print(f"Done. Elapsed: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
