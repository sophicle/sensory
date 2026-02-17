"""
Shared helpers for alignment pipeline scripts (run_align_filtered, run_align_triangle).

Centralises directory-name parsing and embedding processing so both scripts
use the same logic without script-level cross-imports.
"""

import re
import warnings

import yaml
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------


def safe_normalize(x, p=2, dim=-1, eps=1e-8):
    """L2-normalize, replacing zero-vectors with a small constant first.

    ``F.normalize`` on an all-zero vector produces NaN (0/0).  This guard
    replaces any sample whose norm is below *eps* with a uniform vector of
    magnitude *eps* so downstream kNN / CKA computations stay finite.
    """
    norms = x.norm(p=p, dim=dim, keepdim=True)
    zero_mask = norms < eps
    if zero_mask.any():
        n_zero = zero_mask.sum().item()
        warnings.warn(
            f"safe_normalize: {n_zero} zero-vector(s) detected; "
            "replacing with eps-uniform to avoid NaN."
        )
        # Fill zero rows with small uniform value so they normalize to a unit vector
        fill = torch.full_like(x, eps / (x.shape[dim] ** 0.5))
        x = torch.where(zero_mask, fill, x)
    return F.normalize(x, p=p, dim=dim)


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


def load_config_defaults(config_path):
    """Load YAML config and return the 'defaults' section, or empty dict."""
    try:
        with open(config_path) as f:
            cfg = yaml.safe_load(f) or {}
        return cfg.get("defaults", {})
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Directory name parsers
# ---------------------------------------------------------------------------

# Known encoder prefixes — used to split filtered dirnames
KNOWN_ENCODERS = [
    "dinov2-base",
    "dinov2-large",
    "dinov2-giant",
    "BEATs_iter3_plus_AS2M",
    "BEATs_iter3",
]


def parse_llm_dirname(name):
    """
    Parse an LLM subdirectory name into (model, prompt_type).

    Examples:
        "Qwen3_4B_tokens128_see_prompt"  -> ("qwen3_4b", "see_prompt")
        "Qwen3_14B_tokens128_hear_prompt" -> ("qwen3_14b", "hear_prompt")
        "Qwen3_4B_tokens0_caption"       -> ("qwen3_4b", "caption")
        "Qwen3_32B_tokens128_plain_prompt" -> ("qwen3_32b", "plain_prompt")

    Returns:
        Tuple of (llm_model: str, prompt_type: str).
    """
    # Pattern: {Model}_tokens{N}_{prompt_key}
    m = re.match(r"^(.+?)_tokens(\d+)_(.+)$", name)
    if m:
        model_part = m.group(1).lower()
        prompt_type = m.group(3)
        return (model_part, prompt_type)

    # Fallback: return entire name as model, empty prompt
    return (name.lower(), "unknown")


def parse_filtered_dirname(name):
    """
    Parse a filtered sensory encoder directory name into
    (encoder, intervention_type, intervention_param).

    Examples:
        "dinov2-base_lowpass_0.10"       -> ("dinov2-base", "lowpass", "0.10")
        "dinov2-base_magnitude_only"     -> ("dinov2-base", "magnitude_only", "")
        "dinov2-base_original"           -> ("dinov2-base", "original", "")
        "BEATs_iter3_lowpass_2000hz"     -> ("BEATs_iter3", "lowpass", "2000hz")
        "BEATs_iter3_phase_only"         -> ("BEATs_iter3", "phase_only", "")
        "dinov2-base_blur_0.20"          -> ("dinov2-base", "blur", "0.20")
        "dinov2-base_spectrogram"        -> ("dinov2-base", "spectrogram", "")
        "dinov2-base_spectrogram_lowpass_2000hz" -> ("dinov2-base", "spectrogram_lowpass", "2000hz")

    Returns:
        Tuple of (encoder: str, intervention_type: str, intervention_param: str).
    """
    # Try each known encoder prefix (longest first to handle BEATs_iter3_plus_AS2M)
    for enc in KNOWN_ENCODERS:
        prefix = enc + "_"
        if name.startswith(prefix):
            remainder = name[len(prefix) :]
            return _parse_intervention_remainder(enc, remainder)

    # Fallback: split on first underscore
    parts = name.split("_", 1)
    if len(parts) == 2:
        return _parse_intervention_remainder(parts[0], parts[1])
    return (name, "unknown", "")


def _parse_intervention_remainder(encoder, remainder):
    """
    Parse the intervention portion after the encoder prefix.

    Examples:
        "lowpass_0.10"             -> ("lowpass", "0.10")
        "lowpass_2000hz"           -> ("lowpass", "2000hz")
        "magnitude_only"           -> ("magnitude_only", "")
        "original"                 -> ("original", "")
        "spectrogram"              -> ("spectrogram", "")
        "spectrogram_lowpass_2000hz" -> ("spectrogram_lowpass", "2000hz")
        "blur_0.20"                -> ("blur", "0.20")
        "phase_scrambled"          -> ("phase_scrambled", "")
    """
    # Parameterless interventions
    parameterless = {
        "original",
        "magnitude_only",
        "phase_only",
        "phase_scrambled",
        "shuffle",
        "time_reversed",
        "spectrogram",
    }
    if remainder in parameterless:
        return (encoder, remainder, "")

    # spectrogram_lowpass_<param> or spectrogram_highpass_<param>
    m = re.match(r"^spectrogram_(lowpass|highpass)_(.+)$", remainder)
    if m:
        return (encoder, f"spectrogram_{m.group(1)}", m.group(2))

    # <direction>_<param> (e.g. lowpass_0.10, highpass_2000hz, blur_0.20)
    m = re.match(r"^(lowpass|highpass|bandpass|blur)_(.+)$", remainder)
    if m:
        return (encoder, m.group(1), m.group(2))

    # Unknown pattern
    return (encoder, remainder, "")


def infer_dataset(path_str):
    """Infer dataset name from a directory path string."""
    s = str(path_str).lower()
    if "wit" in s:
        return "wit"
    elif "audiocaps" in s:
        return "audiocaps"
    return "unknown"


def infer_modality(encoder_name):
    """Infer modality from encoder name."""
    enc_lower = encoder_name.lower()
    if "dinov2" in enc_lower:
        return "vision"
    elif "beats" in enc_lower:
        return "audio"
    return "unknown"


# ---------------------------------------------------------------------------
# Embedding processing
# ---------------------------------------------------------------------------


def process_sensory_embeddings(emb_dict):
    """
    Process sensory encoder embeddings to (D,) per sample.

    Handles shapes:
        (1, T_tokens, D) -> mean over tokens -> (D,)
        (1, D) -> (D,)
        (D,) -> (D,)
    """
    processed = {}
    for k, v in emb_dict.items():
        # Squeeze leading batch dims of size 1
        while v.ndim > 1 and v.shape[0] == 1:
            v = v.squeeze(0)
        # If still 2D (T_tokens, D), mean-pool over tokens
        if v.ndim == 2:
            v = v.mean(dim=0)
        processed[k] = v
    return processed


def process_llm_embeddings(emb_dict):
    """
    Process LLM embeddings to (L, D) per sample.

    Handles shapes:
        (1, L, T_gen_tokens, D) -> mean over tokens -> squeeze -> (L, D)
        (1, L, D) -> squeeze -> (L, D)
        (L, D) -> (L, D)
    """
    processed = {}
    for k, v in emb_dict.items():
        # Squeeze leading batch dim
        while v.ndim > 2 and v.shape[0] == 1:
            v = v.squeeze(0)
        # If 3D (L, T, D), mean over tokens
        if v.ndim == 3:
            v = v.mean(dim=1)  # (L, D)
        processed[k] = v
    return processed
