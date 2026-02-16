"""
Experiment tracking module for comprehensive artifact and metadata logging.

Provides:
    - RunContext: captures and persists experiment metadata (git hash, CLI args, env)
    - ArtifactSaver: saves intermediate artifacts (images, audio, freq visualizations)
    - compute_file_hash: SHA-256 hash of files (model checkpoints, datasets)
    - log_model_info: saves model config and parameter count
"""

from src.tracking.context import RunContext
from src.tracking.artifacts import ArtifactSaver
from src.tracking.checksums import compute_file_hash, log_model_info

__all__ = [
    "RunContext",
    "ArtifactSaver",
    "compute_file_hash",
    "log_model_info",
]
