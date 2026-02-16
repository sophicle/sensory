"""
Run context manager — captures and persists experiment metadata.

Creates a `run_metadata.json` file in the output directory with:
- Timestamp, git hash, git dirty status
- CLI arguments, config file contents
- Python/torch/numpy versions, platform info
- CUDA device info, random seeds
"""

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def _get_git_hash():
    """Get current git commit hash, or 'unknown' if not in a git repo."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return "unknown"


def _is_git_dirty():
    """Check if working tree has uncommitted changes."""
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return len(result.stdout.strip()) > 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return None


def _get_package_version(package_name):
    """Safely get a package version string."""
    try:
        mod = __import__(package_name)
        return getattr(mod, "__version__", "unknown")
    except ImportError:
        return "not_installed"


class RunContext:
    """
    Captures experiment context and writes run_metadata.json.

    Usage:
        ctx = RunContext(output_dir="runs/my_experiment", cli_args=args)
        ctx.capture()
        ctx.save()
        # ... later, to add post-run info:
        ctx.add("n_processed", 1024)
        ctx.save()  # overwrites with updated metadata
    """

    def __init__(self, output_dir, cli_args=None, config_path=None, seeds=None):
        """
        Args:
            output_dir: Directory to write run_metadata.json.
            cli_args: argparse.Namespace or dict of CLI arguments.
            config_path: Path to YAML config file (optional).
            seeds: Dict of {name: value} for random seeds used.
        """
        self.output_dir = Path(output_dir)
        self.cli_args = cli_args
        self.config_path = config_path
        self.seeds = seeds or {"torch": 42, "numpy": 42}
        self.metadata = {}

    def capture(self):
        """Capture all metadata. Returns self for chaining."""
        self.metadata = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "git_hash": _get_git_hash(),
            "git_dirty": _is_git_dirty(),
            "cli_args": self._serialize_args(),
            "seeds": self.seeds,
            "python_version": sys.version,
            "torch_version": _get_package_version("torch"),
            "numpy_version": _get_package_version("numpy"),
            "scipy_version": _get_package_version("scipy"),
            "pandas_version": _get_package_version("pandas"),
            "platform": platform.platform(),
            "hostname": platform.node(),
            "cwd": str(Path.cwd()),
        }

        # CUDA info
        try:
            import torch

            self.metadata["cuda_available"] = torch.cuda.is_available()
            if torch.cuda.is_available():
                self.metadata["cuda_device"] = torch.cuda.get_device_name(0)
                self.metadata["cuda_device_count"] = torch.cuda.device_count()
            else:
                self.metadata["cuda_device"] = None
                self.metadata["cuda_device_count"] = 0
        except ImportError:
            self.metadata["cuda_available"] = False
            self.metadata["cuda_device"] = None

        # Config file
        if self.config_path and Path(self.config_path).exists():
            try:
                import yaml

                with open(self.config_path) as f:
                    self.metadata["config"] = yaml.safe_load(f)
                self.metadata["config_path"] = str(self.config_path)
            except Exception:
                self.metadata["config"] = None
                self.metadata["config_path"] = str(self.config_path)
        else:
            self.metadata["config"] = None

        return self

    def _serialize_args(self):
        """Convert CLI args to a JSON-safe dict."""
        if self.cli_args is None:
            return {}
        if isinstance(self.cli_args, dict):
            return {k: _make_serializable(v) for k, v in self.cli_args.items()}
        # argparse Namespace
        return {k: _make_serializable(v) for k, v in vars(self.cli_args).items()}

    def add(self, key, value):
        """Add or update a metadata key. Returns self for chaining."""
        self.metadata[key] = _make_serializable(value)
        return self

    def save(self):
        """Write run_metadata.json to output_dir. Returns path."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / "run_metadata.json"
        with open(path, "w") as f:
            json.dump(self.metadata, f, indent=2, default=str)
        return path

    def to_dict(self):
        """Return metadata as a dict."""
        return dict(self.metadata)


def _make_serializable(obj):
    """Convert an object to a JSON-serializable form."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (list, tuple)):
        return [_make_serializable(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _make_serializable(v) for k, v in obj.items()}
    try:
        json.dumps(obj)
        return obj
    except (TypeError, ValueError):
        return str(obj)
