"""
Artifact saver — saves intermediate inputs, filtered outputs, and frequency
domain visualizations alongside embeddings.

Handles both vision (PNG) and audio (WAV) artifacts, with configurable
limits to control disk usage (e.g., save only first N samples' visualizations).
"""

import csv
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger(__name__)


class ArtifactSaver:
    """
    Saves intermediate artifacts alongside embeddings.

    Usage:
        saver = ArtifactSaver("runs/wit_filtered/dinov2-base_lowpass_0.10",
                              save_inputs=True, save_freq_viz=True, max_viz_samples=50)
        saver.setup()

        for sample in dataset:
            saver.save_image(original_tensor, f"{name}_original", subdir="inputs/original")
            saver.save_image(filtered_tensor, f"{name}_filtered", subdir="inputs/filtered")
            saver.save_freq_magnitude(original_tensor, f"{name}")
            saver.save_freq_phase(original_tensor, f"{name}")
            saver.record_sample(name, status="ok")

        saver.save_manifest()
        saver.save_run_summary(n_total=1024, elapsed=342.5)
    """

    def __init__(
        self,
        output_dir,
        save_inputs=True,
        save_freq_viz=True,
        max_viz_samples=50,
    ):
        """
        Args:
            output_dir: Base output directory for this experiment run.
            save_inputs: Whether to save filtered input images/audio.
            save_freq_viz: Whether to save frequency domain visualizations.
            max_viz_samples: Max number of samples to save visualizations for
                            (to control disk usage). Set to -1 for unlimited.
        """
        self.output_dir = Path(output_dir)
        self.save_inputs = save_inputs
        self.save_freq_viz = save_freq_viz
        self.max_viz_samples = max_viz_samples
        self._viz_count = 0
        self._manifest_rows = []
        self._errors = []

    def setup(self):
        """Create output subdirectories."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if self.save_inputs:
            (self.output_dir / "inputs" / "original").mkdir(parents=True, exist_ok=True)
            (self.output_dir / "inputs" / "filtered").mkdir(parents=True, exist_ok=True)
        if self.save_freq_viz:
            (self.output_dir / "freq_viz" / "magnitude").mkdir(
                parents=True, exist_ok=True
            )
            (self.output_dir / "freq_viz" / "phase").mkdir(parents=True, exist_ok=True)
            (self.output_dir / "freq_viz" / "comparison").mkdir(
                parents=True, exist_ok=True
            )
        return self

    def _should_save_viz(self):
        """Check if we're under the viz sample limit."""
        if self.max_viz_samples < 0:
            return True
        return self._viz_count < self.max_viz_samples

    def _increment_viz_count(self):
        """Track viz samples saved."""
        self._viz_count += 1

    # ----- Image saving -----

    def save_image(self, tensor, filename, subdir="inputs/filtered"):
        """
        Save a [C,H,W] or [H,W] float tensor as a PNG image.

        Args:
            tensor: Image tensor, values in [0,1] or arbitrary range (will be normalized).
            filename: Filename stem (no extension).
            subdir: Subdirectory under output_dir.

        Returns:
            Path to saved file, or None if saving is disabled.
        """
        if not self.save_inputs and "inputs" in subdir:
            return None
        if not self.save_freq_viz and "freq_viz" in subdir:
            return None

        out_path = self.output_dir / subdir / f"{filename}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            img_array = _tensor_to_uint8(tensor)
            _save_png(img_array, out_path)
            return out_path
        except Exception as e:
            logger.warning(f"Failed to save image {out_path}: {e}")
            return None

    def save_audio(self, waveform, sr, filename, subdir="inputs/filtered"):
        """
        Save a 1D waveform tensor as a WAV file.

        Args:
            waveform: 1D or 2D tensor.
            sr: Sample rate.
            filename: Filename stem (no extension).
            subdir: Subdirectory under output_dir.

        Returns:
            Path to saved file, or None if saving is disabled.
        """
        if not self.save_inputs and "inputs" in subdir:
            return None

        out_path = self.output_dir / subdir / f"{filename}.wav"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            import scipy.io.wavfile as wavfile

            wav_np = waveform.detach().cpu().numpy()
            if wav_np.ndim > 1:
                wav_np = wav_np.squeeze()
            # Normalize to [-1, 1]
            peak = np.abs(wav_np).max()
            if peak > 0:
                wav_np = wav_np / peak
            # Convert to 16-bit PCM
            wav_int16 = (wav_np * 32767).astype(np.int16)
            wavfile.write(str(out_path), sr, wav_int16)
            return out_path
        except Exception as e:
            logger.warning(f"Failed to save audio {out_path}: {e}")
            return None

    def save_freq_magnitude(self, tensor, filename):
        """
        Compute and save magnitude spectrum visualization for an image tensor.

        Args:
            tensor: [C,H,W] image tensor.
            filename: Filename stem.

        Returns:
            Path to saved file, or None.
        """
        if not self.save_freq_viz or not self._should_save_viz():
            return None

        out_path = self.output_dir / "freq_viz" / "magnitude" / f"{filename}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            mag = _compute_magnitude_spectrum(tensor)
            img_array = _tensor_to_uint8(mag)
            _save_png(img_array, out_path)
            self._increment_viz_count()  # F11: count towards max_viz_samples
            return out_path
        except Exception as e:
            logger.warning(f"Failed to save magnitude spectrum {out_path}: {e}")
            return None

    def save_freq_phase(self, tensor, filename):
        """
        Compute and save phase map visualization for an image tensor.

        Args:
            tensor: [C,H,W] image tensor.
            filename: Filename stem.

        Returns:
            Path to saved file, or None.
        """
        if not self.save_freq_viz or not self._should_save_viz():
            return None

        out_path = self.output_dir / "freq_viz" / "phase" / f"{filename}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            phase = _compute_phase_map(tensor)
            img_array = _tensor_to_uint8(phase)
            _save_png(img_array, out_path)
            self._increment_viz_count()  # F11: count towards max_viz_samples
            return out_path
        except Exception as e:
            logger.warning(f"Failed to save phase map {out_path}: {e}")
            return None

    def save_comparison(self, original, filtered, filename):
        """
        Save a side-by-side comparison of original and filtered images.

        Args:
            original: [C,H,W] original image tensor.
            filtered: [C,H,W] filtered image tensor.
            filename: Filename stem.

        Returns:
            Path to saved file, or None.
        """
        if not self.save_freq_viz or not self._should_save_viz():
            return None

        out_path = self.output_dir / "freq_viz" / "comparison" / f"{filename}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            orig_arr = _tensor_to_uint8(original)
            filt_arr = _tensor_to_uint8(filtered)
            # Stack side by side
            if orig_arr.shape != filt_arr.shape:
                # Resize to match
                h = min(orig_arr.shape[0], filt_arr.shape[0])
                w = min(orig_arr.shape[1], filt_arr.shape[1])
                orig_arr = orig_arr[:h, :w]
                filt_arr = filt_arr[:h, :w]
            combined = np.concatenate([orig_arr, filt_arr], axis=1)
            _save_png(combined, out_path)
            self._increment_viz_count()
            return out_path
        except Exception as e:
            logger.warning(f"Failed to save comparison {out_path}: {e}")
            return None

    def save_audio_stft_magnitude(self, waveform, sr, filename, n_fft=1024):
        """
        Compute and save STFT magnitude spectrogram for an audio waveform.

        Args:
            waveform: 1D tensor.
            sr: Sample rate.
            filename: Filename stem.
            n_fft: FFT size.

        Returns:
            Path to saved file, or None.
        """
        if not self.save_freq_viz or not self._should_save_viz():
            return None

        out_path = self.output_dir / "freq_viz" / "magnitude" / f"{filename}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            spec = _compute_audio_stft_magnitude(waveform, n_fft)
            img_array = _tensor_to_uint8(spec)
            _save_png(img_array, out_path)
            return out_path
        except Exception as e:
            logger.warning(f"Failed to save audio STFT {out_path}: {e}")
            return None

    # ----- Manifest / summary -----

    def record_sample(self, sample_name, status="ok", error_msg=None):
        """Record processing status for a sample."""
        self._manifest_rows.append(
            {
                "sample": sample_name,
                "status": status,
                "error": error_msg or "",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )
        if status == "error" and error_msg:
            self._errors.append(
                {
                    "sample": sample_name,
                    "error": error_msg,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
            )

    def save_manifest(self):
        """Write sample manifest CSV to output directory. Returns path."""
        if not self._manifest_rows:
            return None

        out_path = self.output_dir / "manifest.csv"
        fieldnames = ["sample", "status", "error", "timestamp"]
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self._manifest_rows)
        return out_path

    def save_run_summary(self, n_total=0, elapsed=0.0, extra=None):
        """
        Write run_summary.json with processing statistics.

        Args:
            n_total: Total samples attempted.
            elapsed: Total elapsed time in seconds.
            extra: Additional dict to merge into summary.

        Returns:
            Path to saved file.
        """
        n_ok = sum(1 for r in self._manifest_rows if r["status"] == "ok")
        n_errors = sum(1 for r in self._manifest_rows if r["status"] == "error")
        n_skipped = sum(1 for r in self._manifest_rows if r["status"] == "skipped")

        summary = {
            "n_total": n_total,
            "n_processed": n_ok,
            "n_skipped": n_skipped,
            "n_errors": n_errors,
            "elapsed_seconds": round(elapsed, 2),
            "samples_per_second": round(n_ok / elapsed, 2) if elapsed > 0 else 0,
            "errors": self._errors,
            "viz_samples_saved": self._viz_count,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if extra:
            summary.update(extra)

        out_path = self.output_dir / "run_summary.json"
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        return out_path

    def save_error_log(self):
        """Write errors.log with detailed error messages. Returns path or None."""
        if not self._errors:
            return None

        out_path = self.output_dir / "errors.log"
        with open(out_path, "w") as f:
            for err in self._errors:
                f.write(f"[{err['timestamp']}] ERROR {err['sample']}: {err['error']}\n")
        return out_path


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _tensor_to_uint8(tensor):
    """
    Convert a torch tensor to a uint8 numpy array suitable for PNG saving.

    Handles:
        [C,H,W] -> [H,W,C] if C in {1,3}
        [H,W] -> [H,W]
        Normalizes to [0,255] range.
    """
    arr = tensor.detach().cpu().float().numpy()

    if arr.ndim == 3:
        c, h, w = arr.shape
        if c in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))  # -> [H,W,C]
            if arr.shape[2] == 1:
                arr = arr[:, :, 0]  # -> [H,W]

    # Normalize to [0, 255]
    vmin, vmax = arr.min(), arr.max()
    if vmax - vmin > 1e-8:
        arr = (arr - vmin) / (vmax - vmin)
    else:
        arr = np.zeros_like(arr)
    arr = (arr * 255).clip(0, 255).astype(np.uint8)

    return arr


def _save_png(array, path):
    """Save a uint8 numpy array as PNG using PIL."""
    from PIL import Image

    if array.ndim == 2:
        img = Image.fromarray(array, mode="L")
    elif array.ndim == 3 and array.shape[2] == 3:
        img = Image.fromarray(array, mode="RGB")
    elif array.ndim == 3 and array.shape[2] == 4:
        img = Image.fromarray(array, mode="RGBA")
    else:
        raise ValueError(f"Unsupported array shape for PNG: {array.shape}")
    img.save(str(path))


def _compute_magnitude_spectrum(tensor):
    """
    Compute log-magnitude spectrum of a [C,H,W] image tensor.

    Returns a [1,H,W] tensor of log(1 + |FFT|), shifted so DC is centered.
    """
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)

    # Convert to grayscale if RGB
    if tensor.shape[0] == 3:
        gray = 0.299 * tensor[0] + 0.587 * tensor[1] + 0.114 * tensor[2]
    else:
        gray = tensor[0]

    # FFT
    F = torch.fft.fft2(gray)
    F_shifted = torch.fft.fftshift(F)
    magnitude = torch.log1p(F_shifted.abs())

    return magnitude.unsqueeze(0)


def _compute_phase_map(tensor):
    """
    Compute phase angle map of a [C,H,W] image tensor.

    Returns a [1,H,W] tensor of phase angles in [0, 1] range (mapped from [-pi, pi]).
    """
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)

    if tensor.shape[0] == 3:
        gray = 0.299 * tensor[0] + 0.587 * tensor[1] + 0.114 * tensor[2]
    else:
        gray = tensor[0]

    F = torch.fft.fft2(gray)
    F_shifted = torch.fft.fftshift(F)
    phase = F_shifted.angle()

    # Map from [-pi, pi] to [0, 1]
    phase_normalized = (phase + np.pi) / (2 * np.pi)

    return phase_normalized.unsqueeze(0)


def _compute_audio_stft_magnitude(waveform, n_fft=1024):
    """
    Compute STFT magnitude spectrogram of a 1D waveform tensor.

    Returns a [1,H,W] tensor (log-magnitude, time on x-axis).
    """
    if waveform.ndim > 1:
        waveform = waveform.squeeze()

    hop_length = n_fft // 4
    window = torch.hann_window(n_fft, device=waveform.device)
    stft = torch.stft(
        waveform,
        n_fft=n_fft,
        hop_length=hop_length,
        window=window,
        return_complex=True,
    )
    magnitude = torch.log1p(stft.abs())

    # Flip so low frequencies are at bottom
    magnitude = magnitude.flip(0)

    return magnitude.unsqueeze(0)
