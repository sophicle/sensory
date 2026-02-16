from pathlib import Path
import pandas as pd
from datasets import load_dataset


def load_dataset_by_name(name, hf_token=None):
    if name == "wit":
        dataset = load_dataset(
            "minhuh/prh", revision="wit_1024", split="train", token=hf_token
        )
        return {"data": dataset, "audio_dir": None}

    elif name == "audiocaps":
        base_dir = Path("downloads/audiocaps_data")
        audio_dir = base_dir / "audiocaps_raw_audio"
        shard_path = base_dir / "shards" / f"{name}_shard_1.csv"

        if not audio_dir.exists():
            raise FileNotFoundError(
                f"AudioCaps audio directory not found: {audio_dir}\n"
                f"Run: bash scripts/setup_data.sh"
            )
        if not shard_path.exists():
            raise FileNotFoundError(
                f"AudioCaps shard CSV not found: {shard_path}\n"
                f"Run: python src/datasets/shard_audiocaps.py"
            )

        df = pd.read_csv(shard_path)
        return {"data": df, "audio_dir": audio_dir}

    else:
        raise ValueError(f"Unsupported dataset {name}")
