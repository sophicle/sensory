#!/bin/bash
# Download and prepare all required data and model checkpoints.
#
# Usage:
#     bash scripts/setup_data.sh
#
# This script:
#   1. Downloads the BEATs checkpoint
#   2. Creates directory structure for AudioCaps data
#   3. Pre-downloads the WiT dataset via HuggingFace
#   4. Runs verification
#
# NOTE: AudioCaps audio files must be downloaded separately using
# youtube-dl or yt-dlp. This script only creates the directory structure.

set -e

echo "====================================="
echo "Sensory Experiment Data Setup"
echo "====================================="

# 1. BEATs checkpoint
echo ""
echo "[1/4] BEATs checkpoint..."
mkdir -p downloads/beats_models

if [ -f "downloads/beats_models/BEATs_iter3.pt" ]; then
    echo "  Already exists: downloads/beats_models/BEATs_iter3.pt"
else
    echo "  Downloading BEATs_iter3.pt..."
    wget -q --show-progress -O downloads/beats_models/BEATs_iter3.pt \
        "https://valle.blob.core.windows.net/share/BEATs/BEATs_iter3.pt" || {
        echo "  WARNING: wget failed. Trying curl..."
        curl -L -o downloads/beats_models/BEATs_iter3.pt \
            "https://valle.blob.core.windows.net/share/BEATs/BEATs_iter3.pt"
    }
    echo "  Downloaded: downloads/beats_models/BEATs_iter3.pt"
fi

# 2. AudioCaps directory structure
echo ""
echo "[2/4] AudioCaps directory structure..."
mkdir -p downloads/audiocaps_data/audiocaps_raw_audio
mkdir -p downloads/audiocaps_data/shards

if [ -f "downloads/audiocaps_data/test.csv" ]; then
    echo "  AudioCaps test.csv exists."
else
    echo "  WARNING: downloads/audiocaps_data/test.csv not found."
    echo "  You need to download AudioCaps metadata from:"
    echo "  https://github.com/cdjkim/audiocaps"
    echo "  Place test.csv in downloads/audiocaps_data/"
fi

# Check for audio files
N_WAV=$(find downloads/audiocaps_data/audiocaps_raw_audio -name "*.wav" 2>/dev/null | wc -l | tr -d ' ')
echo "  Found ${N_WAV} .wav files in audiocaps_raw_audio/"
if [ "$N_WAV" -eq 0 ]; then
    echo "  WARNING: No audio files found."
    echo "  You need to download AudioCaps audio using yt-dlp or youtube-dl."
    echo "  Files should be named: {youtube_id}_{start_time}.wav"
fi

# Generate shard CSVs (required by src/datasets/loaders.py)
if [ -f "downloads/audiocaps_data/test.csv" ]; then
    echo "  Generating AudioCaps shard CSVs..."
    python src/datasets/shard_audiocaps.py || {
        echo "  WARNING: Shard generation failed. You may need to run it manually:"
        echo "    python src/datasets/shard_audiocaps.py"
    }
else
    echo "  Skipping shard generation (test.csv not found)."
fi

# 3. WiT dataset (HuggingFace)
echo ""
echo "[3/4] WiT dataset (via HuggingFace)..."
echo "  Checking if HF_TOKEN is set..."
if [ -z "$HF_TOKEN" ]; then
    echo "  WARNING: HF_TOKEN not set. Set it with: export HF_TOKEN=your_token"
    echo "  Skipping WiT pre-download."
else
    echo "  Pre-downloading WiT dataset..."
    python -c "
from datasets import load_dataset
ds = load_dataset('minhuh/prh', revision='wit_1024', split='train', token='$HF_TOKEN')
print(f'  WiT dataset loaded: {len(ds)} samples')
" 2>/dev/null || echo "  WARNING: WiT download failed. Will retry at experiment time."
fi

# 4. Create required output directories
echo ""
echo "[4/4] Creating output directories..."
mkdir -p runs results figures

# 5. Verify
echo ""
echo "====================================="
echo "Verification"
echo "====================================="
python scripts/verify_setup.py 2>/dev/null || echo "Run 'python scripts/verify_setup.py' for detailed verification."

echo ""
echo "Setup complete."
