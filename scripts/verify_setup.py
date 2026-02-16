"""
Verify that all required data, models, and dependencies are available.

Usage:
    python scripts/verify_setup.py

Prints a checklist of what's present and what's missing.
"""

import importlib
import os
import sys
from pathlib import Path


def check(name, condition, hint=""):
    """Print a check result."""
    status = "OK" if condition else "MISSING"
    icon = "  [+]" if condition else "  [-]"
    msg = f"{icon} {name}"
    if not condition and hint:
        msg += f"  ({hint})"
    print(msg)
    return condition


def main():
    print("=" * 60)
    print("Sensory Experiment Setup Verification")
    print("=" * 60)

    all_ok = True

    # Python packages
    print("\nPython packages:")
    for pkg in [
        "torch",
        "torchaudio",
        "numpy",
        "scipy",
        "pandas",
        "matplotlib",
        "seaborn",
        "yaml",
        "PIL",
        "sklearn",
        "transformers",
        "datasets",
        "accelerate",
    ]:
        try:
            importlib.import_module(pkg)
            ok = True
        except ImportError:
            ok = False
        all_ok &= check(pkg, ok, f"pip install {pkg}")

    # BEATs checkpoint
    print("\nModel checkpoints:")
    beats_path = Path("downloads/beats_models/BEATs_iter3.pt")
    all_ok &= check(
        "BEATs checkpoint",
        beats_path.exists(),
        "Run: bash scripts/setup_data.sh",
    )

    # AudioCaps
    print("\nAudioCaps dataset:")
    ac_csv = Path("downloads/audiocaps_data/test.csv")
    ac_audio = Path("downloads/audiocaps_data/audiocaps_raw_audio")
    all_ok &= check("AudioCaps test.csv", ac_csv.exists())

    n_wav = 0
    if ac_audio.exists():
        n_wav = len(list(ac_audio.glob("*.wav")))
    all_ok &= check(f"AudioCaps audio files ({n_wav} .wav)", n_wav > 0)

    # Shards
    shards_dir = Path("downloads/audiocaps_data/shards")
    n_shards = len(list(shards_dir.glob("*.csv"))) if shards_dir.exists() else 0
    all_ok &= check(
        f"AudioCaps shards ({n_shards} files)",
        n_shards > 0,
        "Run: python src/datasets/shard_audiocaps.py",
    )

    # WiT dataset
    print("\nWiT dataset:")
    hf_token = os.environ.get("HF_TOKEN", "")
    all_ok &= check("HF_TOKEN env var", bool(hf_token), "export HF_TOKEN=your_token")

    # Output directories
    print("\nOutput directories:")
    for d in ["runs", "results", "figures"]:
        check(d + "/", Path(d).exists(), f"mkdir -p {d}")

    # Baseline embeddings (optional — only needed for alignment)
    print("\nBaseline embeddings (optional for first run):")
    for d in [
        "runs/wit_sensory_encoders/dinov2-base",
        "runs/audiocaps_sensory_encoders/BEATs_iter3",
        "runs/wit_imagine",
        "runs/audiocaps_imagine",
    ]:
        all_ok &= check(d, Path(d).exists())

    # Summary
    print("\n" + "=" * 60)
    if all_ok:
        print("All critical checks passed.")
    else:
        print("Some checks failed. See items marked [-] above.")
    print("=" * 60)

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
