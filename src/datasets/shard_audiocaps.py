"""
Shards AudioCaps test set captions and file names into smaller CSV files for easier processing.
"""

import pandas as pd
from pathlib import Path


def shard_audiocaps(
    audiocaps_dir="downloads/audiocaps_data",
    shard_size=1000,
    seed=0,
):
    """
    Read AudioCaps test.csv, generate file_name column, shuffle, and write shards.

    Args:
        audiocaps_dir: Path to the AudioCaps data directory.
        shard_size: Number of rows per shard CSV.
        seed: Random seed for shuffling.
    """
    audiocaps_dir = Path(audiocaps_dir)
    output_dir = audiocaps_dir / "shards"
    output_dir.mkdir(parents=True, exist_ok=True)

    all_csvs = ["test.csv"]  # "train.csv", "val.csv"
    dfs = []

    for csv_file in all_csvs:
        path = audiocaps_dir / csv_file
        df = pd.read_csv(path)
        dfs.append(df)

    combined_df = pd.concat(dfs, ignore_index=True)
    combined_df["file_name"] = (
        combined_df["youtube_id"] + "_" + combined_df["start_time"].astype(str) + ".wav"
    )
    combined_df = combined_df.rename(columns={"caption": "caption_1"})
    combined_df = combined_df[["file_name", "caption_1"]]
    combined_df = combined_df.drop_duplicates(subset="file_name", keep="first")

    combined_df = combined_df.sample(frac=1, random_state=seed).reset_index(drop=True)

    n_shards = (len(combined_df) + shard_size - 1) // shard_size

    for i in range(n_shards):
        shard_df = combined_df.iloc[i * shard_size : (i + 1) * shard_size]
        shard_path = output_dir / f"audiocaps_shard_{i + 1}.csv"
        shard_df.to_csv(shard_path, index=False)
        print(f"Saved {shard_path} with {len(shard_df)} rows")


if __name__ == "__main__":
    shard_audiocaps()
