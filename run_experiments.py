"""
Master experiment runner for frequency-resolved alignment experiments.

Executes the full pipeline in sequence:
    1. Verify baseline embeddings exist
    2. Generate all filtered embeddings
    3. Compute alignment scores
    4. Compute spectrogram bridge three-way alignment
    5. Generate figures and summary statistics

Usage:
    # Full pipeline:
    python run_experiments.py

    # Dry run (print commands without executing):
    python run_experiments.py --dry_run

    # Skip embedding extraction (if already done):
    python run_experiments.py --skip_embed

    # Skip alignment computation (if already done):
    python run_experiments.py --skip_align
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Required baseline directories that must exist before the pipeline starts
REQUIRED_BASELINE_DIRS = [
    "runs/wit_sensory_encoders/dinov2-base",
    "runs/audiocaps_sensory_encoders/BEATs_iter3",
    "runs/wit_imagine",
    "runs/audiocaps_imagine",
]

# LLM subdirectories to look for (used for triangle alignment)
DEFAULT_LLM_SUBDIRS = [
    "Qwen3_4B_tokens128_hear_prompt",
    "Qwen3_14B_tokens128_hear_prompt",
]


def check_prerequisites(required_dirs):
    """
    Check that all required baseline directories exist.

    Args:
        required_dirs: List of directory path strings to check.

    Returns:
        List of missing directory paths (empty if all present).
    """
    missing = []
    for d in required_dirs:
        if not Path(d).exists():
            missing.append(d)
    return missing


def build_commands(args):
    """
    Build the list of (phase_name, command_string) tuples for the pipeline.

    Args:
        args: Parsed CLI arguments.

    Returns:
        List of (str, str) tuples: (phase_name, command).
    """
    commands = []

    # Baseline verification (G2): run original alignment to confirm reproduction
    # F1 fix: baseline verification is independent of --skip_align — it's a
    # prerequisite check (Phase 0), not part of the filtered alignment phase.
    if not args.skip_baseline:
        commands.append(
            (
                "Baseline Alignment Verification (WiT)",
                "python run_align.py "
                "--run_id wit_imagine "
                "--datasets wit "
                "--metric mutual_knn",
            )
        )
        commands.append(
            (
                "Baseline Alignment Verification (AudioCaps)",
                "python run_align.py "
                "--run_id audiocaps_imagine "
                "--datasets audiocaps "
                "--metric mutual_knn",
            )
        )

    # Phase 2: Filtered embedding extraction
    if not args.skip_embed:
        commands.append(
            (
                "Filtered Embedding Extraction",
                "bash scripts/run_all_filtered_embeddings.sh",
            )
        )

    # Phase 3: Alignment computation
    if not args.skip_align:
        commands.append(
            (
                "Vision Alignment Computation",
                "python run_align_filtered.py "
                "--llm_run_dir runs/wit_imagine "
                "--filtered_dir runs/wit_filtered "
                "--output results/alignment_vision.csv",
            )
        )
        commands.append(
            (
                "Audio Alignment Computation",
                "python run_align_filtered.py "
                "--llm_run_dir runs/audiocaps_imagine "
                "--filtered_dir runs/audiocaps_filtered "
                "--output results/alignment_audio.csv",
            )
        )

    # Phase 5: Three-way spectrogram bridge alignment
    if not args.skip_align:
        # B6 fix: per-LLM output files to avoid overwriting
        # G4 fix: use parent dir with --include_filtered for band-filtered spectrograms
        for llm_sub in DEFAULT_LLM_SUBDIRS:
            llm_path = Path("runs/audiocaps_imagine") / llm_sub
            # Derive a safe filename suffix from the LLM subdir name
            safe_suffix = llm_sub.lower().replace("/", "_")
            commands.append(
                (
                    f"Triangle Alignment ({llm_sub})",
                    f"python run_align_triangle.py "
                    f"--beats_dir runs/audiocaps_sensory_encoders/BEATs_iter3 "
                    f"--spectrogram_dir runs/audiocaps_spectrogram_bridge "
                    f"--llm_dir {llm_path} "
                    f"--output results/triangle_alignment_{safe_suffix}.csv "
                    f"--include_filtered",
                )
            )

    # Phase 4: Visualization — generate figures for each LLM's triangle CSV
    # F8: gated by --skip_figures
    if not args.skip_figures:
        triangle_csvs = [
            "results/triangle_alignment_{}.csv".format(sub.lower().replace("/", "_"))
            for sub in DEFAULT_LLM_SUBDIRS
        ]
        for i, triangle_csv in enumerate(triangle_csvs):
            suffix = DEFAULT_LLM_SUBDIRS[i].lower().replace("/", "_")
            commands.append(
                (
                    f"Figure Generation ({DEFAULT_LLM_SUBDIRS[i]})",
                    "python scripts/plot_results.py "
                    "--input results/ "
                    f"--output figures/{suffix}/ "
                    f"--triangle {triangle_csv} "
                    f"--summary_output results/summary_statistics_{suffix}.csv",
                )
            )

    return commands


def run_command(name, cmd, dry_run=False):
    """
    Execute a single pipeline command.

    Args:
        name: Human-readable phase name.
        cmd: Shell command string to execute.
        dry_run: If True, print but don't execute.

    Returns:
        True if successful (or dry_run), False on failure.
    """
    separator = "=" * 72
    print(f"\n{separator}")
    print(f"PHASE: {name}")
    print(f"CMD:   {cmd}")
    print(separator)

    if dry_run:
        print("  [DRY RUN] Skipping execution.")
        return True

    start = time.time()
    try:
        result = subprocess.run(
            cmd,
            shell=True,
            check=True,
            stdout=sys.stdout,
            stderr=sys.stderr,
        )
        elapsed = time.time() - start
        print(f"\n  [OK] {name} completed in {elapsed:.1f}s")
        return True
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start
        print(
            f"\n  [FAILED] {name} failed after {elapsed:.1f}s (exit code {e.returncode})"
        )
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Master experiment runner for frequency-resolved alignment."
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print commands without executing them.",
    )
    parser.add_argument(
        "--skip_embed",
        action="store_true",
        help="Skip filtered embedding extraction (assumes already done).",
    )
    parser.add_argument(
        "--skip_align",
        action="store_true",
        help="Skip alignment computation (assumes already done).",
    )
    parser.add_argument(
        "--skip_baseline",
        action="store_true",
        help="Skip baseline alignment verification (assumes already validated).",
    )
    parser.add_argument(
        "--skip_figures",
        action="store_true",
        help="Skip figure generation (assumes results CSVs may not exist).",
    )
    parser.add_argument(
        "--skip_prereq_check",
        action="store_true",
        help="Skip prerequisite directory check.",
    )
    args = parser.parse_args()

    print("Frequency-Resolved Alignment Experiment Pipeline")
    print("=" * 72)

    # Check prerequisites
    if not args.skip_prereq_check:
        missing = check_prerequisites(REQUIRED_BASELINE_DIRS)
        if missing:
            print("\nERROR: Required baseline directories not found:")
            for d in missing:
                print(f"  - {d}")
            print("\nPlease run the baseline embedding extraction first.")
            print("See docs/IMPLEMENTATION_PLAN.md for instructions.")
            if not args.dry_run:
                sys.exit(1)
            else:
                print("\n[DRY RUN] Continuing despite missing directories...")

    # Build command list
    commands = build_commands(args)

    print(f"\nPipeline has {len(commands)} steps:")
    for i, (name, cmd) in enumerate(commands, 1):
        print(f"  {i}. {name}")

    # Execute
    total_start = time.time()
    failed = []

    for name, cmd in commands:
        success = run_command(name, cmd, dry_run=args.dry_run)
        if not success:
            failed.append(name)
            print(f"\nStopping pipeline due to failure in: {name}")
            break

    total_elapsed = time.time() - total_start

    # Summary
    print(f"\n{'=' * 72}")
    print(f"PIPELINE {'COMPLETE' if not failed else 'FAILED'}")
    print(f"Total time: {total_elapsed:.1f}s")

    if failed:
        print(f"Failed steps: {', '.join(failed)}")
        sys.exit(1)
    else:
        print("Results: results/")
        print("Figures: figures/")

    print("=" * 72)


if __name__ == "__main__":
    main()
