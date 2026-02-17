#!/bin/bash
# Run all filtered embedding extraction conditions for the frequency
# intervention experiments (E1, E2, E4).
#
# Prerequisites:
#   - Baseline embeddings already generated (runs/*_sensory_encoders/, runs/*_imagine/)
#   - Datasets available (WiT via HF, AudioCaps in downloads/)
#   - Models available (DINOv2 via HF, BEATs in downloads/beats_models/)
#
# Usage:
#   bash scripts/run_all_filtered_embeddings.sh
#
# NOTE: Input artifact saving (--save_inputs, --save_freq_viz) is off by default
# to prevent disk flooding (~50+ GB). To save artifacts for debugging, add
# --save_inputs and/or --save_freq_viz to individual commands below.
#
# NOTE: spectrogram_highpass conditions are intentionally omitted. For E4,
# lowpass is the scientifically meaningful condition. Highpass spectrogram
# conditions would produce near-blank spectrograms at low cutoffs.
# NOTE: We intentionally do NOT use `set -e` here. Each embedding extraction
# is independent; a failure in one condition (e.g., OOM on one cutoff) should
# not abort the remaining 40+ conditions. Failures are logged and counted.
FAIL_COUNT=0

_run() {
    # Run a command, log failures, and continue.
    echo "  >> $*"
    if ! "$@"; then
        echo "  !! FAILED: $*" >&2
        FAIL_COUNT=$((FAIL_COUNT + 1))
    fi
}

echo "=== Starting filtered embedding extraction ==="

# ---------------------------------------------------------------------------
# E1: Image frequency-band sweep (DINOv2 on WiT)
# ---------------------------------------------------------------------------
# NOTE: Cutoff 1.0 (image) is omitted because it is equivalent to "original"
# (no frequencies removed). The "original" condition is generated separately below.
echo "--- E1: Image lowpass/highpass sweep ---"
for CUTOFF in 0.05 0.10 0.20 0.35 0.50 0.70; do
    _run python run_embed_filtered.py --model facebook/dinov2-base --dataset wit \
        --intervention "lowpass_${CUTOFF}"
    _run python run_embed_filtered.py --model facebook/dinov2-base --dataset wit \
        --intervention "highpass_${CUTOFF}"
done

# ---------------------------------------------------------------------------
# E1: Audio frequency-band sweep (BEATs on AudioCaps)
# ---------------------------------------------------------------------------
# NOTE: Cutoff 16000hz (audio Nyquist at 16kHz SR) is omitted because it is
# equivalent to "original" (no frequencies removed).
echo "--- E1: Audio lowpass/highpass sweep ---"
for CUTOFF_HZ in 500 1000 2000 4000 8000; do
    _run python run_embed_filtered.py --model beats/BEATs_iter3 --dataset audiocaps \
        --intervention "lowpass_${CUTOFF_HZ}hz"
    _run python run_embed_filtered.py --model beats/BEATs_iter3 --dataset audiocaps \
        --intervention "highpass_${CUTOFF_HZ}hz"
done

# ---------------------------------------------------------------------------
# E1: Controls — original (no intervention)
# ---------------------------------------------------------------------------
echo "--- E1: Original (no intervention) controls ---"
_run python run_embed_filtered.py --model facebook/dinov2-base --dataset wit \
    --intervention original
_run python run_embed_filtered.py --model beats/BEATs_iter3 --dataset audiocaps \
    --intervention original

# ---------------------------------------------------------------------------
# E1: Controls — Gaussian blur at each cutoff (images only)
# ---------------------------------------------------------------------------
echo "--- E1: Gaussian blur controls ---"
for CUTOFF in 0.05 0.10 0.20 0.35 0.50 0.70; do
    _run python run_embed_filtered.py --model facebook/dinov2-base --dataset wit \
        --intervention "blur_${CUTOFF}"
done

# ---------------------------------------------------------------------------
# E1: Controls — energy-matched shuffle (images only)
# ---------------------------------------------------------------------------
echo "--- E1: Shuffle control ---"
_run python run_embed_filtered.py --model facebook/dinov2-base --dataset wit \
    --intervention shuffle

# ---------------------------------------------------------------------------
# E1: Butterworth filter spot-check (images only — cross-validates hard filters)
# ---------------------------------------------------------------------------
echo "--- E1: Butterworth spot-check ---"
for CUTOFF in 0.10 0.35 0.70; do
    _run python run_embed_filtered.py --model facebook/dinov2-base --dataset wit \
        --intervention "lowpass_butterworth_${CUTOFF}"
done

# ---------------------------------------------------------------------------
# E2: Phase vs magnitude (images)
# ---------------------------------------------------------------------------
echo "--- E2: Phase vs magnitude (images) ---"
for COND in magnitude_only phase_only phase_scrambled; do
    _run python run_embed_filtered.py --model facebook/dinov2-base --dataset wit \
        --intervention "${COND}"
done

# ---------------------------------------------------------------------------
# E2: Phase vs magnitude (audio)
# ---------------------------------------------------------------------------
echo "--- E2: Phase vs magnitude (audio) ---"
for COND in magnitude_only phase_only phase_scrambled; do
    _run python run_embed_filtered.py --model beats/BEATs_iter3 --dataset audiocaps \
        --intervention "${COND}"
done

# ---------------------------------------------------------------------------
# E2: Controls — time reversal (audio only)
# ---------------------------------------------------------------------------
echo "--- E2: Time reversal control (audio) ---"
_run python run_embed_filtered.py --model beats/BEATs_iter3 --dataset audiocaps \
    --intervention time_reversed

# ---------------------------------------------------------------------------
# E4: Spectrogram bridge — DINOv2 on mel-spectrogram images of AudioCaps
# ---------------------------------------------------------------------------
echo "--- E4: Spectrogram bridge ---"
_run python run_embed_filtered.py --model facebook/dinov2-base --dataset audiocaps \
    --intervention spectrogram

echo "--- E4: Spectrogram bridge with lowpass-filtered audio ---"
for CUTOFF_HZ in 500 1000 2000 4000 8000; do
    _run python run_embed_filtered.py --model facebook/dinov2-base --dataset audiocaps \
        --intervention "spectrogram_lowpass_${CUTOFF_HZ}hz"
done

echo "=== All filtered embeddings complete. ==="
if [ "$FAIL_COUNT" -gt 0 ]; then
    echo "WARNING: $FAIL_COUNT command(s) failed. Check logs above." >&2
    exit 1
fi
