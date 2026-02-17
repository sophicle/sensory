"""
Visualization and analysis pipeline for frequency-resolved alignment results.

Reads alignment CSV(s) from results/ and produces publication-quality figures
plus summary statistics.

Usage:
    python scripts/plot_results.py --input results/ --output figures/

    # Single CSV:
    python scripts/plot_results.py \
        --input results/alignment_filtered.csv --output figures/

    # With triangle data:
    python scripts/plot_results.py \
        --input results/ --output figures/ \
        --triangle results/triangle_alignment.csv
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Style configuration
# ---------------------------------------------------------------------------

PALETTE = {
    "vision": "#4C72B0",  # blue
    "audio": "#DD8452",  # orange
}

PROMPT_MARKERS = {
    "see_prompt": "o",
    "hear_prompt": "s",
    "plain_prompt": "^",
    "caption": "D",
}

# seaborn context for publication
sns.set_context("paper", font_scale=1.2)
sns.set_style("whitegrid")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_results(input_path):
    """
    Load alignment results from a CSV file or directory of CSVs.

    Returns a single DataFrame with all results concatenated.
    """
    p = Path(input_path)
    if p.is_file() and p.suffix == ".csv":
        return pd.read_csv(p)

    if p.is_dir():
        csv_files = sorted(p.glob("alignment_*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No alignment_*.csv files found in {p}")
        dfs = [pd.read_csv(f) for f in csv_files]
        return pd.concat(dfs, ignore_index=True)

    raise FileNotFoundError(f"Input path not found or not supported: {p}")


# ---------------------------------------------------------------------------
# Cutoff parsing
# ---------------------------------------------------------------------------


def parse_cutoff(param_str):
    """
    Parse an intervention parameter string into a numeric cutoff value.

    Examples:
        "0.10"    -> 0.10   (normalized)
        "2000hz"  -> 2000.0 (Hz)
        "4000"    -> 4000.0
        ""        -> NaN
    """
    if not param_str or pd.isna(param_str):
        return float("nan")
    s = str(param_str).strip().lower()
    s = s.replace("hz", "")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def is_hz_scale(param_values):
    """Check if cutoff values are in Hz (>1) or normalized (0-1)."""
    numeric = [v for v in param_values if not np.isnan(v)]
    if not numeric:
        return False
    return max(numeric) > 1.0


# ---------------------------------------------------------------------------
# Figure 1: Frequency-resolved alignment curves
# ---------------------------------------------------------------------------


def plot_frequency_curves(df, output_dir, direction="lowpass"):
    """
    Plot alignment vs frequency cutoff for lowpass or highpass sweeps.

    F2 fix: vision and audio use different cutoff scales (normalized 0–1 vs Hz),
    so they are plotted in separate rows. Layout is modality (rows) × LLM (cols).
    F5 fix: log scale applied unconditionally per plan spec.

    Args:
        df: Full results DataFrame.
        output_dir: Directory to save figures.
        direction: 'lowpass' or 'highpass'.

    Returns:
        Path to the saved PDF, or None if no data.
    """
    mask = (
        (df["metric"] == "mutual_knn")
        & (df["layer"].astype(str) == "mean")
        & (df["intervention_type"].isin([direction, "original"]))
    )
    sub = df[mask].copy()

    if sub.empty:
        return None

    sub["cutoff"] = sub["intervention_param"].apply(parse_cutoff)

    llm_models = sorted(sub["llm_model"].unique())
    modalities = sorted(sub["modality"].unique())
    n_models = max(len(llm_models), 1)
    n_modalities = max(len(modalities), 1)

    fig, axes = plt.subplots(
        n_modalities,
        n_models,
        figsize=(5 * n_models, 4 * n_modalities),
        squeeze=False,
    )

    for mod_idx, modality in enumerate(modalities):
        for ax_idx, llm_model in enumerate(llm_models):
            ax = axes[mod_idx][ax_idx]
            mod_data = sub[
                (sub["llm_model"] == llm_model) & (sub["modality"] == modality)
            ].copy()

            if mod_data.empty:
                ax.text(
                    0.5,
                    0.5,
                    "No data",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
                ax.set_title(f"{llm_model.upper()} — {modality.capitalize()}")
                continue

            sweep = mod_data[mod_data["intervention_type"] == direction].copy()
            original = mod_data[mod_data["intervention_type"] == "original"]

            if sweep.empty:
                ax.text(
                    0.5,
                    0.5,
                    "No sweep data",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
                ax.set_title(f"{llm_model.upper()} — {modality.capitalize()}")
                continue

            hz_scale = is_hz_scale(sweep["cutoff"].values)

            # Add original as the rightmost point
            if not original.empty:
                orig_row = original.iloc[0].copy()
                orig_row["cutoff"] = 16000.0 if hz_scale else 1.0
                sweep = pd.concat([sweep, pd.DataFrame([orig_row])], ignore_index=True)

            sweep = sweep.sort_values("cutoff")
            cutoffs = sweep["cutoff"].values
            scores = sweep["score"].values
            ci_lo = sweep["ci_low"].values
            ci_hi = sweep["ci_high"].values

            color = PALETTE.get(modality, "gray")
            label = modality.capitalize()

            ax.plot(cutoffs, scores, "o-", color=color, label=label, markersize=4)
            # NOTE: ci_low/ci_high are absolute 95% bootstrap CI bounds,
            # NOT ±1 SE. Paper text should say "95% bootstrap CI".
            ax.fill_between(cutoffs, ci_lo, ci_hi, alpha=0.2, color=color)

            ax.set_title(f"{llm_model.upper()} — {modality.capitalize()}")
            xlabel = (
                "Frequency cutoff (Hz)" if hz_scale else "Frequency cutoff (normalized)"
            )
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Mutual k-NN alignment")
            # F5: log scale unconditionally per plan
            ax.set_xscale("log")
            ax.legend(loc="best")
            ax.set_ylim(bottom=0)

    fig.suptitle(f"Frequency-Resolved Alignment ({direction.capitalize()})", y=1.02)
    fig.tight_layout()

    out_stem = f"frequency_curves_{direction}"
    pdf_path = Path(output_dir) / f"{out_stem}.pdf"
    png_path = Path(output_dir) / f"{out_stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", dpi=300)
    fig.savefig(png_path, bbox_inches="tight", dpi=150)
    plt.close(fig)

    return pdf_path


# ---------------------------------------------------------------------------
# Figure 2: Gap decomposition
# ---------------------------------------------------------------------------


def plot_gap_decomposition(df, output_dir):
    """
    Plot gap decomposition: per-modality lowpass alignment curves + Δ(α).

    Three rows: vision lowpass, audio lowpass, Δ(α) on normalized frequency.
    Vision and audio use different cutoff scales (normalized vs Hz), so the
    third row maps both to a common [0, 1] normalized scale via interpolation.

    Returns:
        Path to the saved PDF, or None if insufficient data.
    """
    mask = (
        (df["metric"] == "mutual_knn")
        & (df["layer"].astype(str) == "mean")
        & (df["intervention_type"].isin(["lowpass", "original"]))
    )
    sub = df[mask].copy()
    sub["cutoff"] = sub["intervention_param"].apply(parse_cutoff)

    llm_models = sorted(sub["llm_model"].unique())
    if not llm_models:
        return None

    # Three rows: vision, audio, Δ(α). Columns: per LLM.
    n_models = max(len(llm_models), 1)
    fig, axes = plt.subplots(
        3,
        n_models,
        figsize=(5 * n_models, 12),
        squeeze=False,
    )

    has_data = False

    for ax_idx, llm_model in enumerate(llm_models):
        model_data = sub[sub["llm_model"] == llm_model]

        vis_data = model_data[model_data["modality"] == "vision"]
        aud_data = model_data[model_data["modality"] == "audio"]

        # Compute Δ(original) for annotation
        vis_orig = vis_data[vis_data["intervention_type"] == "original"]
        aud_orig = aud_data[aud_data["intervention_type"] == "original"]
        delta_orig = None
        delta_ci_width = None
        if not vis_orig.empty and not aud_orig.empty:
            v_score = vis_orig.iloc[0]["score"]
            a_score = aud_orig.iloc[0]["score"]
            delta_orig = v_score - a_score
            # Propagate CI via quadrature: σ_Δ ≈ sqrt(σ_v² + σ_a²)
            v_half = (vis_orig.iloc[0]["ci_high"] - vis_orig.iloc[0]["ci_low"]) / 2
            a_half = (aud_orig.iloc[0]["ci_high"] - aud_orig.iloc[0]["ci_low"]) / 2
            delta_ci_width = np.sqrt(v_half**2 + a_half**2)

        # --- Rows 0-1: per-modality lowpass curves ---
        vis_cutoffs_norm = None
        vis_scores_arr = None
        aud_cutoffs_norm = None
        aud_scores_arr = None

        for mod_idx, (modality, color) in enumerate(
            [("vision", PALETTE["vision"]), ("audio", PALETTE["audio"])]
        ):
            ax = axes[mod_idx][ax_idx]
            mod_data = model_data[model_data["modality"] == modality].copy()

            lp = mod_data[mod_data["intervention_type"] == "lowpass"].copy()
            orig = mod_data[mod_data["intervention_type"] == "original"]

            if lp.empty:
                ax.text(
                    0.5,
                    0.5,
                    f"No {modality} data",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
                ax.set_title(f"{llm_model.upper()} — {modality.capitalize()}")
                continue

            hz_scale = is_hz_scale(lp["cutoff"].values)

            # Add original as rightmost point
            if not orig.empty:
                orig_row = orig.iloc[0].copy()
                orig_row["cutoff"] = 16000.0 if hz_scale else 1.0
                lp = pd.concat([lp, pd.DataFrame([orig_row])], ignore_index=True)

            lp = lp.sort_values("cutoff")
            cutoffs = lp["cutoff"].values
            scores = lp["score"].values

            ax.plot(
                cutoffs,
                scores,
                "o-",
                color=color,
                label=f"{modality} lowpass",
                markersize=4,
            )
            if "ci_low" in lp.columns and "ci_high" in lp.columns:
                ax.fill_between(
                    cutoffs,
                    lp["ci_low"].values,
                    lp["ci_high"].values,
                    alpha=0.2,
                    color=color,
                )
            has_data = True

            # Annotate Δ(original) on each subplot
            if delta_orig is not None:
                delta_text = f"Δ(orig)={delta_orig:.3f}"
                if delta_ci_width is not None:
                    delta_text += f" ± {delta_ci_width:.3f}"
                ax.annotate(
                    delta_text,
                    xy=(0.98, 0.02),
                    xycoords="axes fraction",
                    ha="right",
                    va="bottom",
                    fontsize=8,
                    bbox=dict(
                        boxstyle="round,pad=0.3", fc="lightyellow", ec="gray", alpha=0.8
                    ),
                )

            ax.set_title(f"{llm_model.upper()} — {modality.capitalize()}")
            xlabel = (
                "Frequency cutoff (Hz)" if hz_scale else "Frequency cutoff (normalized)"
            )
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Mutual k-NN alignment")
            ax.set_xscale("log")
            ax.legend(loc="best", fontsize=8)
            ax.set_ylim(bottom=0)

            # Stash normalized cutoffs for Δ(α) subplot
            if modality == "vision":
                vis_cutoffs_norm = cutoffs  # already [0, 1]
                vis_scores_arr = scores
            elif modality == "audio":
                aud_max = cutoffs.max()
                aud_cutoffs_norm = (
                    cutoffs / aud_max if aud_max > 1.0 else cutoffs
                )
                aud_scores_arr = scores

        # --- Row 2: Δ(α) on normalized frequency scale ---
        ax_delta = axes[2][ax_idx]
        if (
            vis_cutoffs_norm is not None
            and aud_cutoffs_norm is not None
            and len(vis_cutoffs_norm) >= 2
            and len(aud_cutoffs_norm) >= 2
        ):
            # Compute common interpolation grid in overlap range
            lo = max(vis_cutoffs_norm.min(), aud_cutoffs_norm.min())
            hi = min(vis_cutoffs_norm.max(), aud_cutoffs_norm.max())
            if hi > lo:
                alpha_grid = np.linspace(lo, hi, 50)
                vis_interp = np.interp(alpha_grid, vis_cutoffs_norm, vis_scores_arr)
                aud_interp = np.interp(alpha_grid, aud_cutoffs_norm, aud_scores_arr)
                delta_alpha = vis_interp - aud_interp

                ax_delta.plot(
                    alpha_grid, delta_alpha, "k-", linewidth=1.5, label="Δ(α)"
                )
                ax_delta.axhline(0, color="gray", linestyle="--", linewidth=0.5)
                ax_delta.fill_between(
                    alpha_grid,
                    delta_alpha,
                    0,
                    where=delta_alpha > 0,
                    alpha=0.15,
                    color=PALETTE["vision"],
                    label="Vision > Audio",
                )
                ax_delta.fill_between(
                    alpha_grid,
                    delta_alpha,
                    0,
                    where=delta_alpha <= 0,
                    alpha=0.15,
                    color=PALETTE["audio"],
                    label="Audio > Vision",
                )
                if delta_orig is not None:
                    ax_delta.axhline(
                        delta_orig,
                        color="red",
                        linestyle=":",
                        linewidth=1,
                        label=f"Δ(orig)={delta_orig:.3f}",
                    )
            else:
                ax_delta.text(
                    0.5,
                    0.5,
                    "No overlapping frequency range",
                    ha="center",
                    va="center",
                    transform=ax_delta.transAxes,
                )
        else:
            ax_delta.text(
                0.5,
                0.5,
                "Insufficient data for Δ(α)",
                ha="center",
                va="center",
                transform=ax_delta.transAxes,
            )

        ax_delta.set_title(f"{llm_model.upper()} — Gap Δ(α)")
        ax_delta.set_xlabel("Normalized frequency (α)")
        ax_delta.set_ylabel("Δ = Vision − Audio alignment")
        ax_delta.legend(loc="best", fontsize=8)

    if not has_data:
        plt.close(fig)
        return None

    fig.suptitle("Gap Decomposition: Vision vs Audio Alignment", y=1.02)
    fig.tight_layout()

    out_path = Path(output_dir) / "gap_decomposition"
    pdf_path = out_path.with_suffix(".pdf")
    png_path = out_path.with_suffix(".png")
    fig.savefig(pdf_path, bbox_inches="tight", dpi=300)
    fig.savefig(png_path, bbox_inches="tight", dpi=150)
    plt.close(fig)

    return pdf_path


# ---------------------------------------------------------------------------
# Figure 3: Phase vs magnitude bar chart
# ---------------------------------------------------------------------------


def plot_phase_magnitude(df, output_dir):
    """
    Grouped bar chart comparing alignment for original, magnitude_only,
    phase_only, and phase_scrambled conditions.

    Panels: one per modality. Grouped by LLM model.

    Returns:
        Path to the saved PDF, or None if no data.
    """
    conditions = ["original", "magnitude_only", "phase_only", "phase_scrambled"]
    mask = (
        (df["metric"] == "mutual_knn")
        & (df["layer"].astype(str) == "mean")
        & (df["intervention_type"].isin(conditions))
    )
    sub = df[mask].copy()

    if sub.empty:
        return None

    modalities = sorted(sub["modality"].unique())
    n_mod = max(len(modalities), 1)
    fig, axes = plt.subplots(1, n_mod, figsize=(5 * n_mod, 4), squeeze=False)
    axes = axes.flatten()

    for ax_idx, modality in enumerate(modalities):
        ax = axes[ax_idx]
        mod_data = sub[sub["modality"] == modality]

        # Order conditions
        cond_order = [
            c for c in conditions if c in mod_data["intervention_type"].values
        ]
        llm_models = sorted(mod_data["llm_model"].unique())

        x = np.arange(len(cond_order))
        width = 0.8 / max(len(llm_models), 1)

        for i, llm_model in enumerate(llm_models):
            llm_data = mod_data[mod_data["llm_model"] == llm_model]
            scores = []
            ci_lo = []
            ci_hi = []

            for cond in cond_order:
                cond_data = llm_data[llm_data["intervention_type"] == cond]
                if not cond_data.empty:
                    row = cond_data.iloc[0]
                    scores.append(row["score"])
                    # NOTE: ci_low/ci_high are absolute 95% bootstrap CI
                    # bounds. Subtracting score gives asymmetric error bars.
                    ci_lo.append(max(0, row["score"] - row["ci_low"]))
                    ci_hi.append(max(0, row["ci_high"] - row["score"]))
                else:
                    scores.append(0)
                    ci_lo.append(0)
                    ci_hi.append(0)

            offset = (i - len(llm_models) / 2 + 0.5) * width
            yerr = np.array([ci_lo, ci_hi])
            ax.bar(
                x + offset,
                scores,
                width,
                yerr=yerr,
                label=llm_model,
                capsize=3,
                alpha=0.85,
            )

        ax.set_xticks(x)
        ax.set_xticklabels([c.replace("_", "\n") for c in cond_order], fontsize=9)
        ax.set_ylabel("Mutual k-NN alignment")
        ax.set_title(f"{modality.capitalize()}")
        ax.legend(loc="best", fontsize=8)
        ax.set_ylim(bottom=0)

    fig.suptitle("Phase vs Magnitude Decomposition", y=1.02)
    fig.tight_layout()

    out_path = Path(output_dir) / "phase_magnitude"
    pdf_path = out_path.with_suffix(".pdf")
    png_path = out_path.with_suffix(".png")
    fig.savefig(pdf_path, bbox_inches="tight", dpi=300)
    fig.savefig(png_path, bbox_inches="tight", dpi=150)
    plt.close(fig)

    return pdf_path


# ---------------------------------------------------------------------------
# Figure 4: Spectrogram bridge triangle
# ---------------------------------------------------------------------------


def plot_spectrogram_triangle(df, output_dir, triangle_df=None):
    """
    Visualize the three-way alignment for the spectrogram bridge experiment.

    If triangle_df is provided, it should have columns:
        pair, metric, score, ci_low, ci_high
    where pair is e.g. 'beats_llm', 'spectrogram_llm', 'beats_spectrogram'.

    If triangle_df is None, attempts to extract spectrogram vs original BEATs
    from the main df.

    Returns:
        Path to the saved PDF, or None if no data.
    """
    fig, ax = plt.subplots(figsize=(6, 5))

    if triangle_df is not None and len(triangle_df) > 0:
        tri = triangle_df[triangle_df["metric"] == "mutual_knn"].copy()
        if tri.empty:
            plt.close(fig)
            return None

        # Plot as annotated triangle
        # Vertices: BEATs (left), Spectrogram-DINOv2 (right), LLM (top)
        coords = {
            "BEATs": np.array([0.0, 0.0]),
            "Spec-DINOv2": np.array([2.0, 0.0]),
            "LLM": np.array([1.0, 1.73]),
        }

        # Draw triangle
        triangle_pts = np.array(
            [coords["BEATs"], coords["Spec-DINOv2"], coords["LLM"], coords["BEATs"]]
        )
        ax.plot(triangle_pts[:, 0], triangle_pts[:, 1], "k-", linewidth=2)

        # Label vertices
        for name, coord in coords.items():
            offset = [0, -0.12] if coord[1] == 0 else [0, 0.08]
            ax.annotate(
                name,
                coord,
                textcoords="offset points",
                xytext=(0, -15 if coord[1] == 0 else 10),
                ha="center",
                fontsize=11,
                fontweight="bold",
            )

        # Label edges with alignment scores
        pair_map = {
            "beats_llm": ("BEATs", "LLM"),
            "spectrogram_llm": ("Spec-DINOv2", "LLM"),
            "beats_spectrogram": ("BEATs", "Spec-DINOv2"),
        }

        for _, row in tri.iterrows():
            pair_key = row.get("pair", "")
            if pair_key in pair_map:
                v1, v2 = pair_map[pair_key]
                mid = (coords[v1] + coords[v2]) / 2
                score_text = f"{row['score']:.3f}"
                if not np.isnan(row.get("ci_low", float("nan"))):
                    score_text += f"\n[{row['ci_low']:.3f}, {row['ci_high']:.3f}]"
                # Offset label to avoid overlapping the line
                perp = np.array(
                    [-(coords[v2] - coords[v1])[1], (coords[v2] - coords[v1])[0]]
                )
                perp = perp / (np.linalg.norm(perp) + 1e-8) * 0.15
                ax.annotate(
                    score_text,
                    mid + perp,
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="#333333",
                    bbox=dict(
                        boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8
                    ),
                )

        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(-0.5, 2.3)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title("Spectrogram Bridge: Three-Way Alignment", fontsize=12)

    else:
        # Fallback: extract spectrogram conditions from main df
        mask = (
            (df["metric"] == "mutual_knn")
            & (df["layer"].astype(str) == "mean")
            & (df["intervention_type"].isin(["original", "spectrogram"]))
        )
        sub = df[mask].copy()

        if sub.empty:
            plt.close(fig)
            return None

        # Simple bar chart of spectrogram vs original
        conditions = sub.groupby(["encoder", "intervention_type"])["score"].mean()
        conditions.plot(kind="bar", ax=ax, color=[PALETTE.get("audio", "gray")])
        ax.set_ylabel("Mutual k-NN alignment")
        ax.set_title("Spectrogram Bridge vs Original")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")

    fig.tight_layout()

    out_path = Path(output_dir) / "spectrogram_triangle"
    pdf_path = out_path.with_suffix(".pdf")
    png_path = out_path.with_suffix(".png")
    fig.savefig(pdf_path, bbox_inches="tight", dpi=300)
    fig.savefig(png_path, bbox_inches="tight", dpi=150)
    plt.close(fig)

    return pdf_path


# ---------------------------------------------------------------------------
# Figure 6: Control suite
# ---------------------------------------------------------------------------


def plot_controls(df, output_dir):
    """
    Compare alignment for control interventions vs frequency-specific filtering.

    Two rows:
    - Vision (top): lowpass, Gaussian blur, energy-matched shuffle, original
    - Audio (bottom): lowpass, time-reversed, original

    Demonstrates frequency-specific filtering != generic degradation.

    Returns:
        Path to the saved PDF, or None if no data.
    """
    # Vision controls
    vis_mask = (
        (df["metric"] == "mutual_knn")
        & (df["layer"].astype(str) == "mean")
        & (df["modality"] == "vision")
        & (df["intervention_type"].isin(["lowpass", "blur", "shuffle", "original"]))
    )
    vis_sub = df[vis_mask].copy()

    # Audio controls
    aud_mask = (
        (df["metric"] == "mutual_knn")
        & (df["layer"].astype(str) == "mean")
        & (df["modality"] == "audio")
        & (df["intervention_type"].isin(["lowpass", "time_reversed", "original"]))
    )
    aud_sub = df[aud_mask].copy()

    if vis_sub.empty and aud_sub.empty:
        return None

    all_data = pd.concat([vis_sub, aud_sub], ignore_index=True)
    all_data["cutoff"] = all_data["intervention_param"].apply(parse_cutoff)

    all_llms = sorted(all_data["llm_model"].unique())
    n_models = max(len(all_llms), 1)

    # Two rows (vision, audio) × N columns (LLMs)
    fig, axes = plt.subplots(2, n_models, figsize=(5 * n_models, 8), squeeze=False)

    vis_colors = {
        "lowpass": "#4C72B0",
        "blur": "#55A868",
        "shuffle": "#C44E52",
        "original": "#8172B3",
    }
    aud_colors = {
        "lowpass": "#DD8452",
        "time_reversed": "#C44E52",
        "original": "#8172B3",
    }

    for ax_idx, llm_model in enumerate(all_llms):
        # --- Vision row (top) ---
        ax_vis = axes[0][ax_idx]
        vis_model = vis_sub[vis_sub["llm_model"] == llm_model].copy()
        vis_model["cutoff"] = vis_model["intervention_param"].apply(parse_cutoff)

        if not vis_model.empty:
            for interv in ["lowpass", "blur"]:
                idata = vis_model[vis_model["intervention_type"] == interv].copy()
                if idata.empty:
                    continue
                idata = idata.sort_values("cutoff")
                color = vis_colors.get(interv, "gray")
                ax_vis.plot(
                    idata["cutoff"].values,
                    idata["score"].values,
                    "o-",
                    color=color,
                    label=interv.capitalize(),
                    markersize=4,
                )
                ax_vis.fill_between(
                    idata["cutoff"].values,
                    idata["ci_low"].values,
                    idata["ci_high"].values,
                    alpha=0.2,
                    color=color,
                )

            shuffle_data = vis_model[vis_model["intervention_type"] == "shuffle"]
            if not shuffle_data.empty:
                s = shuffle_data.iloc[0]["score"]
                ax_vis.axhline(
                    s,
                    color=vis_colors["shuffle"],
                    linestyle="--",
                    label=f"Shuffle ({s:.3f})",
                )

            orig_data = vis_model[vis_model["intervention_type"] == "original"]
            if not orig_data.empty:
                s = orig_data.iloc[0]["score"]
                ax_vis.axhline(
                    s,
                    color=vis_colors["original"],
                    linestyle=":",
                    label=f"Original ({s:.3f})",
                )
        else:
            ax_vis.text(
                0.5, 0.5, "No vision data",
                ha="center", va="center", transform=ax_vis.transAxes,
            )

        ax_vis.set_title(f"{llm_model.upper()} — Vision")
        ax_vis.set_xlabel("Frequency cutoff (normalized)")
        ax_vis.set_ylabel("Mutual k-NN alignment")
        ax_vis.set_xscale("log")
        ax_vis.legend(loc="best", fontsize=8)
        ax_vis.set_ylim(bottom=0)

        # --- Audio row (bottom) ---
        ax_aud = axes[1][ax_idx]
        aud_model = aud_sub[aud_sub["llm_model"] == llm_model].copy()
        aud_model["cutoff"] = aud_model["intervention_param"].apply(parse_cutoff)

        if not aud_model.empty:
            lp_data = aud_model[aud_model["intervention_type"] == "lowpass"].copy()
            if not lp_data.empty:
                lp_data = lp_data.sort_values("cutoff")
                ax_aud.plot(
                    lp_data["cutoff"].values,
                    lp_data["score"].values,
                    "o-",
                    color=aud_colors["lowpass"],
                    label="Lowpass",
                    markersize=4,
                )
                ax_aud.fill_between(
                    lp_data["cutoff"].values,
                    lp_data["ci_low"].values,
                    lp_data["ci_high"].values,
                    alpha=0.2,
                    color=aud_colors["lowpass"],
                )

            tr_data = aud_model[aud_model["intervention_type"] == "time_reversed"]
            if not tr_data.empty:
                s = tr_data.iloc[0]["score"]
                ax_aud.axhline(
                    s,
                    color=aud_colors["time_reversed"],
                    linestyle="--",
                    label=f"Time-reversed ({s:.3f})",
                )

            orig_data = aud_model[aud_model["intervention_type"] == "original"]
            if not orig_data.empty:
                s = orig_data.iloc[0]["score"]
                ax_aud.axhline(
                    s,
                    color=aud_colors["original"],
                    linestyle=":",
                    label=f"Original ({s:.3f})",
                )
        else:
            ax_aud.text(
                0.5, 0.5, "No audio data",
                ha="center", va="center", transform=ax_aud.transAxes,
            )

        ax_aud.set_title(f"{llm_model.upper()} — Audio")
        ax_aud.set_xlabel("Frequency cutoff (Hz)")
        ax_aud.set_ylabel("Mutual k-NN alignment")
        ax_aud.set_xscale("log")
        ax_aud.legend(loc="best", fontsize=8)
        ax_aud.set_ylim(bottom=0)

    fig.suptitle("Control Suite: Frequency Filtering vs Generic Degradation", y=1.02)
    fig.tight_layout()

    out_path = Path(output_dir) / "controls"
    pdf_path = out_path.with_suffix(".pdf")
    png_path = out_path.with_suffix(".png")
    fig.savefig(pdf_path, bbox_inches="tight", dpi=300)
    fig.savefig(png_path, bbox_inches="tight", dpi=150)
    plt.close(fig)

    return pdf_path


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------


def compute_summary_statistics(df, output_path):
    """
    Compute derived summary statistics from alignment results.

    For each (modality, prompt_type, llm_model):
        - Band-AUC: trapezoidal area under alignment-vs-cutoff curve (lowpass)
        - Alignment decay slope: linear regression of alignment vs cutoff
        - Original alignment score (baseline)

    Saves to output_path as CSV.

    Returns:
        DataFrame with summary statistics, or None if insufficient data.
    """
    mask = (
        (df["metric"] == "mutual_knn")
        & (df["layer"].astype(str) == "mean")
        & (df["intervention_type"].isin(["lowpass", "original"]))
    )
    sub = df[mask].copy()
    sub["cutoff"] = sub["intervention_param"].apply(parse_cutoff)

    if sub.empty:
        return None

    group_cols = ["modality", "llm_model", "prompt_type", "encoder"]
    rows = []

    for group_vals, group_df in sub.groupby(group_cols, dropna=False):
        modality, llm_model, prompt_type, encoder = group_vals
        row = {
            "modality": modality,
            "llm_model": llm_model,
            "prompt_type": prompt_type,
            "encoder": encoder,
        }

        # Original score
        orig = group_df[group_df["intervention_type"] == "original"]
        if not orig.empty:
            row["original_score"] = orig.iloc[0]["score"]
            row["original_ci_low"] = orig.iloc[0]["ci_low"]
            row["original_ci_high"] = orig.iloc[0]["ci_high"]
            row["original_bootstrap_std"] = orig.iloc[0].get(
                "bootstrap_std", float("nan")
            )
        else:
            row["original_score"] = float("nan")
            row["original_ci_low"] = float("nan")
            row["original_ci_high"] = float("nan")
            row["original_bootstrap_std"] = float("nan")

        # Lowpass sweep data
        sweep = group_df[
            (group_df["intervention_type"] == "lowpass") & (~group_df["cutoff"].isna())
        ].sort_values("cutoff")

        if len(sweep) >= 2:
            cutoffs = sweep["cutoff"].values
            scores = sweep["score"].values

            # Band-AUC via trapezoidal rule
            # np.trapezoid is the NumPy 2.0+ replacement for np.trapz
            _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
            row["band_auc"] = float(_trapz(scores, cutoffs))

            # Effect size: maximum relative alignment drop from lowpass filtering
            row["min_lowpass_score"] = float(scores.min())
            if (
                not np.isnan(row["original_score"])
                and row["original_score"] > 0
            ):
                row["effect_size"] = (
                    row["original_score"] - float(scores.min())
                ) / row["original_score"]
            else:
                row["effect_size"] = float("nan")

            # Alignment decay slope (linear regression)
            from scipy.stats import linregress

            # F2 fix: plan specifies regression of alignment vs log(cutoff)
            # F12 fix: if insufficient positive cutoffs, return NaN (no fallback)
            positive_mask = cutoffs > 0
            if positive_mask.sum() >= 2:
                result = linregress(
                    np.log(cutoffs[positive_mask]), scores[positive_mask]
                )
                row["decay_slope"] = result.slope
                row["decay_intercept"] = result.intercept
                row["decay_r2"] = result.rvalue**2
            else:
                row["decay_slope"] = float("nan")
                row["decay_intercept"] = float("nan")
                row["decay_r2"] = float("nan")
        else:
            row["band_auc"] = float("nan")
            row["min_lowpass_score"] = float("nan")
            row["effect_size"] = float("nan")
            row["decay_slope"] = float("nan")
            row["decay_intercept"] = float("nan")
            row["decay_r2"] = float("nan")

        rows.append(row)

    if not rows:
        return None

    summary_df = pd.DataFrame(rows)

    # F4: compute gap Δ = vision_original − audio_original per (llm_model)
    gap_rows = []
    for llm_model in summary_df["llm_model"].unique():
        llm_data = summary_df[summary_df["llm_model"] == llm_model]
        vis = llm_data[llm_data["modality"] == "vision"]
        aud = llm_data[llm_data["modality"] == "audio"]
        if not vis.empty and not aud.empty:
            v_score = vis["original_score"].mean()
            a_score = aud["original_score"].mean()
            if not (np.isnan(v_score) or np.isnan(a_score)):
                v_half = (
                    vis["original_ci_high"].mean() - vis["original_ci_low"].mean()
                ) / 2
                a_half = (
                    aud["original_ci_high"].mean() - aud["original_ci_low"].mean()
                ) / 2
                gap_rows.append(
                    {
                        "modality": "gap",
                        "llm_model": llm_model,
                        "prompt_type": "vision-audio",
                        "encoder": "gap",
                        "original_score": v_score - a_score,
                        "original_ci_low": (v_score - a_score)
                        - np.sqrt(v_half**2 + a_half**2),
                        "original_ci_high": (v_score - a_score)
                        + np.sqrt(v_half**2 + a_half**2),
                        "original_bootstrap_std": float("nan"),
                        "band_auc": float("nan"),
                        "min_lowpass_score": float("nan"),
                        "effect_size": float("nan"),
                        "decay_slope": float("nan"),
                        "decay_intercept": float("nan"),
                        "decay_r2": float("nan"),
                    }
                )
    if gap_rows:
        summary_df = pd.concat([summary_df, pd.DataFrame(gap_rows)], ignore_index=True)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_path, index=False)

    return summary_df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Generate figures and summary statistics from alignment results."
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to alignment CSV or directory of CSVs.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="figures/",
        help="Output directory for figures (default: figures/).",
    )
    parser.add_argument(
        "--triangle",
        type=str,
        default=None,
        help="Path to triangle alignment CSV (optional).",
    )
    parser.add_argument(
        "--summary_output",
        type=str,
        default="results/summary_statistics.csv",
        help="Output path for summary statistics CSV.",
    )
    args = parser.parse_args()

    # Load data
    print(f"Loading results from {args.input}...")
    df = load_results(args.input)
    print(f"Loaded {len(df)} rows.")

    # Load triangle data if provided
    triangle_df = None
    if args.triangle and Path(args.triangle).exists():
        triangle_df = pd.read_csv(args.triangle)
        print(f"Loaded {len(triangle_df)} triangle alignment rows.")

    # Create output directory
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Generate figures
    print("\nGenerating figures...")

    result = plot_frequency_curves(df, out_dir, direction="lowpass")
    if result:
        print(f"  [OK] {result}")
    else:
        print("  [SKIP] frequency_curves_lowpass (no data)")

    result = plot_frequency_curves(df, out_dir, direction="highpass")
    if result:
        print(f"  [OK] {result}")
    else:
        print("  [SKIP] frequency_curves_highpass (no data)")

    result = plot_gap_decomposition(df, out_dir)
    if result:
        print(f"  [OK] {result}")
    else:
        print("  [SKIP] gap_decomposition (no data)")

    result = plot_phase_magnitude(df, out_dir)
    if result:
        print(f"  [OK] {result}")
    else:
        print("  [SKIP] phase_magnitude (no data)")

    result = plot_spectrogram_triangle(df, out_dir, triangle_df)
    if result:
        print(f"  [OK] {result}")
    else:
        print("  [SKIP] spectrogram_triangle (no data)")

    result = plot_controls(df, out_dir)
    if result:
        print(f"  [OK] {result}")
    else:
        print("  [SKIP] controls (no data)")

    # Compute summary statistics
    print(f"\nComputing summary statistics...")
    summary = compute_summary_statistics(df, args.summary_output)
    if summary is not None:
        print(f"  [OK] Saved {len(summary)} rows to {args.summary_output}")
    else:
        print("  [SKIP] summary_statistics (no data)")

    print("\nDone.")


if __name__ == "__main__":
    main()
