"""
Model and data integrity — file hashing, model info logging, dataset info logging.
"""

import hashlib
import json
from pathlib import Path


def compute_file_hash(filepath, algorithm="sha256", chunk_size=8192):
    """
    Compute hash digest of a file.

    Args:
        filepath: Path to file.
        algorithm: Hash algorithm ('sha256', 'md5', etc.).
        chunk_size: Read chunk size in bytes.

    Returns:
        String of format "{algorithm}:{hex_digest}", or None if file doesn't exist.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        return None

    h = hashlib.new(algorithm)
    with open(filepath, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return f"{algorithm}:{h.hexdigest()}"


def log_model_info(model, model_name, output_dir, checkpoint_path=None):
    """
    Save model metadata to model_info.json in output_dir.

    Args:
        model: The loaded model (torch.nn.Module).
        model_name: String identifier (e.g., "facebook/dinov2-base").
        output_dir: Directory to write model_info.json.
        checkpoint_path: Optional path to local checkpoint file (for hashing).

    Returns:
        Path to saved file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    info = {
        "model_name": model_name,
        "model_class": type(model).__name__,
    }

    # Parameter count
    try:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        info["total_parameters"] = total_params
        info["trainable_parameters"] = trainable_params
    except Exception:
        info["total_parameters"] = None
        info["trainable_parameters"] = None

    # Model config (HuggingFace models)
    try:
        config = model.config
        info["model_config"] = {
            k: v for k, v in config.to_dict().items() if not k.startswith("_")
        }
    except (AttributeError, Exception):
        info["model_config"] = None

    # Checkpoint hash
    if checkpoint_path:
        info["checkpoint_path"] = str(checkpoint_path)
        info["checkpoint_hash"] = compute_file_hash(checkpoint_path)
    else:
        info["checkpoint_path"] = None
        info["checkpoint_hash"] = None

    out_path = output_dir / "model_info.json"
    with open(out_path, "w") as f:
        json.dump(info, f, indent=2, default=str)

    return out_path


def log_dataset_info(dataset_path, output_dir, dataset_name=None, extra=None):
    """
    Save dataset metadata to dataset_info.json.

    Args:
        dataset_path: Path to dataset directory or file.
        output_dir: Directory to write dataset_info.json.
        dataset_name: String identifier (e.g., "wit", "audiocaps").
        extra: Additional dict to include.

    Returns:
        Path to saved file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = Path(dataset_path)

    info = {
        "dataset_name": dataset_name,
        "dataset_path": str(dataset_path),
    }

    if dataset_path.is_dir():
        files = sorted(dataset_path.rglob("*"))
        data_files = [f for f in files if f.is_file()]
        info["n_files"] = len(data_files)
        info["total_size_bytes"] = sum(f.stat().st_size for f in data_files)
        # Sample of filenames (first 10)
        info["sample_files"] = [str(f.name) for f in data_files[:10]]
    elif dataset_path.is_file():
        info["n_files"] = 1
        info["total_size_bytes"] = dataset_path.stat().st_size
        info["file_hash"] = compute_file_hash(dataset_path)
    else:
        info["n_files"] = 0
        info["exists"] = False

    if extra:
        info.update(extra)

    out_path = output_dir / "dataset_info.json"
    with open(out_path, "w") as f:
        json.dump(info, f, indent=2, default=str)

    return out_path
