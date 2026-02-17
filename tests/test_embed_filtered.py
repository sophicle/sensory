"""
Unit tests for run_embed_filtered.py.

Tests parsing, dispatch, helpers, and the DINOv2 tensor path using synthetic
data and mocks — no real models or datasets required.
"""

import math
from unittest.mock import MagicMock, patch
import pytest
import torch


# =========================================================================
# Test parse_intervention
# =========================================================================


class TestParseIntervention:
    """Tests for the intervention string parser."""

    def _parse(self, s):
        from run_embed_filtered import parse_intervention

        return parse_intervention(s)

    def test_original(self):
        assert self._parse("original") == ("original", {})

    def test_lowpass_normalized(self):
        t, p = self._parse("lowpass_0.10")
        assert t == "lowpass"
        assert abs(p["cutoff"] - 0.10) < 1e-9

    def test_highpass_normalized(self):
        t, p = self._parse("highpass_0.35")
        assert t == "highpass"
        assert abs(p["cutoff"] - 0.35) < 1e-9

    def test_lowpass_hz(self):
        t, p = self._parse("lowpass_2000hz")
        assert t == "lowpass"
        assert abs(p["cutoff_hz"] - 2000.0) < 1e-9

    def test_highpass_hz(self):
        t, p = self._parse("highpass_500hz")
        assert t == "highpass"
        assert abs(p["cutoff_hz"] - 500.0) < 1e-9

    def test_bandpass(self):
        t, p = self._parse("bandpass_0.10_0.50")
        assert t == "bandpass"
        assert abs(p["low"] - 0.10) < 1e-9
        assert abs(p["high"] - 0.50) < 1e-9

    def test_magnitude_only(self):
        assert self._parse("magnitude_only") == ("magnitude_only", {})

    def test_phase_only(self):
        assert self._parse("phase_only") == ("phase_only", {})

    def test_phase_scrambled(self):
        assert self._parse("phase_scrambled") == ("phase_scrambled", {})

    def test_blur(self):
        t, p = self._parse("blur_0.20")
        assert t == "blur"
        assert abs(p["cutoff"] - 0.20) < 1e-9

    def test_shuffle(self):
        assert self._parse("shuffle") == ("shuffle", {})

    def test_time_reversed(self):
        assert self._parse("time_reversed") == ("time_reversed", {})

    def test_spectrogram(self):
        assert self._parse("spectrogram") == ("spectrogram", {})

    def test_spectrogram_lowpass_hz(self):
        t, p = self._parse("spectrogram_lowpass_2000hz")
        assert t == "spectrogram_lowpass"
        assert abs(p["cutoff_hz"] - 2000.0) < 1e-9

    def test_spectrogram_highpass_hz(self):
        t, p = self._parse("spectrogram_highpass_4000hz")
        assert t == "spectrogram_highpass"
        assert abs(p["cutoff_hz"] - 4000.0) < 1e-9

    def test_lowpass_butterworth(self):
        t, p = self._parse("lowpass_butterworth_0.35")
        assert t == "lowpass"
        assert abs(p["cutoff"] - 0.35) < 1e-9
        assert p["mode"] == "butterworth"

    def test_highpass_butterworth(self):
        t, p = self._parse("highpass_butterworth_0.20")
        assert t == "highpass"
        assert abs(p["cutoff"] - 0.20) < 1e-9
        assert p["mode"] == "butterworth"

    def test_invalid_raises(self):
        from run_embed_filtered import parse_intervention

        with pytest.raises(ValueError, match="Unrecognized"):
            parse_intervention("not_a_valid_intervention")

    def test_empty_raises(self):
        from run_embed_filtered import parse_intervention

        with pytest.raises(ValueError):
            parse_intervention("")

    def test_lowpass_no_value_raises(self):
        from run_embed_filtered import parse_intervention

        with pytest.raises(ValueError):
            parse_intervention("lowpass")


# =========================================================================
# Test apply_intervention dispatch
# =========================================================================


class TestApplyIntervention:
    """Tests that apply_intervention dispatches to the correct filter."""

    def test_original_is_noop_vision(self, sample_image_tensor):
        from run_embed_filtered import apply_intervention

        result = apply_intervention(sample_image_tensor, "original", {}, "vision")
        assert torch.equal(result, sample_image_tensor)

    def test_original_is_noop_audio(self, sample_waveform):
        from run_embed_filtered import apply_intervention

        result = apply_intervention(sample_waveform, "original", {}, "audio")
        assert torch.equal(result, sample_waveform)

    def test_vision_lowpass_changes_input(self, sample_image_tensor):
        from run_embed_filtered import apply_intervention

        result = apply_intervention(
            sample_image_tensor, "lowpass", {"cutoff": 0.2}, "vision"
        )
        assert result.shape == sample_image_tensor.shape
        assert not torch.equal(result, sample_image_tensor)

    def test_audio_lowpass_changes_input(self, sample_waveform):
        from run_embed_filtered import apply_intervention

        result = apply_intervention(
            sample_waveform, "lowpass", {"cutoff_hz": 2000}, "audio"
        )
        assert result.shape == sample_waveform.shape
        assert not torch.equal(result, sample_waveform)

    def test_vision_shuffle(self, sample_image_tensor):
        from run_embed_filtered import apply_intervention

        torch.manual_seed(99)
        result = apply_intervention(sample_image_tensor, "shuffle", {}, "vision")
        assert result.shape == sample_image_tensor.shape

    def test_audio_time_reversed(self, sample_waveform):
        from run_embed_filtered import apply_intervention

        result = apply_intervention(sample_waveform, "time_reversed", {}, "audio")
        assert result.shape == sample_waveform.shape
        assert result[0, 0].item() == sample_waveform[0, -1].item()

    def test_spectrogram_returns_image(self, sample_waveform):
        from run_embed_filtered import apply_intervention

        result = apply_intervention(sample_waveform, "spectrogram", {}, "audio")
        assert result.shape == (3, 224, 224)
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_spectrogram_lowpass_returns_image(self, sample_waveform):
        from run_embed_filtered import apply_intervention

        result = apply_intervention(
            sample_waveform, "spectrogram_lowpass", {"cutoff_hz": 2000}, "audio"
        )
        assert result.shape == (3, 224, 224)

    def test_invalid_vision_intervention_raises(self, sample_image_tensor):
        from run_embed_filtered import apply_intervention

        with pytest.raises(ValueError, match="not supported for vision"):
            apply_intervention(sample_image_tensor, "time_reversed", {}, "vision")

    def test_invalid_audio_intervention_raises(self, sample_waveform):
        from run_embed_filtered import apply_intervention

        with pytest.raises(ValueError, match="not supported for audio"):
            apply_intervention(sample_waveform, "shuffle", {}, "audio")

    def test_audio_phase_scrambled(self, sample_waveform):
        from run_embed_filtered import apply_intervention

        torch.manual_seed(42)
        result = apply_intervention(sample_waveform, "phase_scrambled", {}, "audio")
        assert result.shape == sample_waveform.shape
        assert torch.isfinite(result).all()

    def test_vision_lowpass_butterworth(self, sample_image_tensor):
        from run_embed_filtered import apply_intervention

        result = apply_intervention(
            sample_image_tensor, "lowpass", {"cutoff": 0.2, "mode": "butterworth"}, "vision"
        )
        assert result.shape == sample_image_tensor.shape
        assert not torch.equal(result, sample_image_tensor)

    def test_spectrogram_on_vision_raises(self, sample_image_tensor):
        from run_embed_filtered import apply_intervention

        with pytest.raises(ValueError, match="audio data"):
            apply_intervention(sample_image_tensor, "spectrogram", {}, "vision")


# =========================================================================
# Test prepare_for_dino
# =========================================================================


class TestPrepareForDino:
    """Tests for the DINOv2 tensor preparation helper."""

    def test_output_shape_224(self):
        from src.models.embedders import prepare_for_dino

        img = torch.rand(3, 224, 224)
        result = prepare_for_dino(img, target_size=224)
        assert result.shape == (1, 3, 224, 224)

    def test_output_shape_non_224(self):
        from src.models.embedders import prepare_for_dino

        img = torch.rand(3, 512, 384)
        result = prepare_for_dino(img, target_size=224)
        assert result.shape == (1, 3, 224, 224)

    def test_imagenet_normalization(self):
        """A known constant-value image should have predictable normalized values."""
        from src.models.embedders import prepare_for_dino, IMAGENET_MEAN, IMAGENET_STD

        # Image where all pixels in channel c have value IMAGENET_MEAN[c]
        # After normalization, all values should be ~0
        img = torch.zeros(3, 224, 224)
        for c in range(3):
            img[c] = IMAGENET_MEAN[c]

        result = prepare_for_dino(img, target_size=224)
        assert result.abs().max().item() < 1e-5, (
            f"Expected ~0 after normalizing mean, got max={result.abs().max().item()}"
        )

    def test_grayscale_expansion(self):
        from src.models.embedders import prepare_for_dino

        img = torch.rand(1, 224, 224)
        result = prepare_for_dino(img, target_size=224)
        assert result.shape == (1, 3, 224, 224)

    def test_2d_input(self):
        from src.models.embedders import prepare_for_dino

        img = torch.rand(224, 224)
        result = prepare_for_dino(img, target_size=224)
        assert result.shape == (1, 3, 224, 224)

    def test_preserves_device(self):
        from src.models.embedders import prepare_for_dino

        img = torch.rand(3, 224, 224)
        result = prepare_for_dino(img)
        assert result.device == img.device


# =========================================================================
# Test get_filename_base
# =========================================================================


class TestGetFilenameBase:
    """Tests for filename generation matching existing pipeline convention."""

    def test_wit_naming(self):
        from run_embed_filtered import get_filename_base

        assert get_filename_base("wit", 0, {}) == "sample_0"
        assert get_filename_base("wit", 42, {}) == "sample_42"
        assert get_filename_base("wit", 1023, {}) == "sample_1023"

    def test_audiocaps_naming(self):
        from run_embed_filtered import get_filename_base

        sample = {"file_name": "abc123_10.wav"}
        assert get_filename_base("audiocaps", 0, sample) == "abc123_10.wav"

    def test_unknown_dataset_raises(self):
        from run_embed_filtered import get_filename_base

        with pytest.raises(ValueError):
            get_filename_base("unknown", 0, {})


# =========================================================================
# Test get_output_dir
# =========================================================================


class TestGetOutputDir:
    """Tests for output directory path construction."""

    def test_standard_filtered_path(self):
        from run_embed_filtered import get_output_dir
        from pathlib import Path

        result = get_output_dir("wit", "facebook/dinov2-base", "lowpass_0.10")
        assert result == Path("runs/wit_filtered/dinov2-base_lowpass_0.10")

    def test_audio_filtered_path(self):
        from run_embed_filtered import get_output_dir
        from pathlib import Path

        result = get_output_dir("audiocaps", "beats/BEATs_iter3", "lowpass_2000hz")
        assert result == Path("runs/audiocaps_filtered/BEATs_iter3_lowpass_2000hz")

    def test_spectrogram_bridge_path(self):
        from run_embed_filtered import get_output_dir
        from pathlib import Path

        result = get_output_dir("audiocaps", "facebook/dinov2-base", "spectrogram")
        assert result == Path(
            "runs/audiocaps_spectrogram_bridge/dinov2-base_spectrogram"
        )

    def test_spectrogram_lowpass_bridge_path(self):
        from run_embed_filtered import get_output_dir
        from pathlib import Path

        result = get_output_dir(
            "audiocaps", "facebook/dinov2-base", "spectrogram_lowpass_2000hz"
        )
        assert result == Path(
            "runs/audiocaps_spectrogram_bridge/dinov2-base_spectrogram_lowpass_2000hz"
        )

    def test_original_path(self):
        from run_embed_filtered import get_output_dir
        from pathlib import Path

        result = get_output_dir("wit", "facebook/dinov2-base", "original")
        assert result == Path("runs/wit_filtered/dinov2-base_original")


# =========================================================================
# Test get_modality
# =========================================================================


class TestGetModality:
    def test_wit_is_vision(self):
        from run_embed_filtered import get_modality

        assert get_modality("wit") == "vision"

    def test_audiocaps_is_audio(self):
        from run_embed_filtered import get_modality

        assert get_modality("audiocaps") == "audio"

    def test_unknown_raises(self):
        from run_embed_filtered import get_modality

        with pytest.raises(ValueError):
            get_modality("imagenet")


# =========================================================================
# Test encode routing (with mocks)
# =========================================================================


class TestEncode:
    """Test that encode() routes to the correct model path."""

    def test_dino_encode_calls_prepare_and_forward(self):
        from run_embed_filtered import encode

        # Mock DINOv2 model
        mock_model = MagicMock()
        mock_output = MagicMock()
        mock_output.last_hidden_state = torch.randn(1, 257, 768)
        mock_model.return_value = mock_output

        img = torch.rand(3, 224, 224)
        result = encode(
            mock_model, img, "facebook/dinov2-base", "lowpass", device="cpu"
        )

        assert result.shape == (1, 257, 768)
        mock_model.assert_called_once()

    def test_beats_encode_calls_extract_features(self):
        from run_embed_filtered import encode

        # Mock BEATs model
        mock_model = MagicMock()
        fake_features = torch.randn(1, 50, 768)
        mock_model.extract_features.return_value = (fake_features,)

        wav = torch.randn(1, 16000)
        result = encode(mock_model, wav, "beats/BEATs_iter3", "lowpass", device="cpu")

        assert result.shape == (1, 50, 768)
        mock_model.extract_features.assert_called_once()

    def test_spectrogram_routes_to_dino(self):
        """Spectrogram intervention on audio should route to DINOv2 path."""
        from run_embed_filtered import encode

        mock_model = MagicMock()
        mock_output = MagicMock()
        mock_output.last_hidden_state = torch.randn(1, 257, 768)
        mock_model.return_value = mock_output

        # spectrogram output is a (3, 224, 224) image tensor
        spec_img = torch.rand(3, 224, 224)
        result = encode(
            mock_model, spec_img, "facebook/dinov2-base", "spectrogram", device="cpu"
        )

        assert result.shape == (1, 257, 768)
        mock_model.assert_called_once()

    def test_unknown_model_raises(self):
        from run_embed_filtered import encode

        with pytest.raises(ValueError, match="Unknown model"):
            encode(
                MagicMock(),
                torch.rand(3, 224, 224),
                "some/unknown_model",
                "lowpass",
                device="cpu",
            )


# =========================================================================
# Test load_raw_input
# =========================================================================


class TestLoadRawInput:
    """H4: Tests for the raw input loading function."""

    def test_vision_pil_to_tensor(self):
        """WiT path: PIL image -> (3, H, W) float tensor in [0, 1]."""
        from run_embed_filtered import load_raw_input
        from PIL import Image
        import numpy as np

        # Create a synthetic 100x80 RGB image
        arr = np.random.randint(0, 256, (80, 100, 3), dtype=np.uint8)
        pil_img = Image.fromarray(arr)
        sample = {"image": pil_img}

        result = load_raw_input("wit", sample, {})

        assert result.shape == (3, 80, 100)
        assert result.dtype == torch.float32
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_vision_rgba_converted_to_rgb(self):
        """RGBA images should be converted to RGB without error."""
        from run_embed_filtered import load_raw_input
        from PIL import Image
        import numpy as np

        arr = np.random.randint(0, 256, (50, 50, 4), dtype=np.uint8)
        pil_img = Image.fromarray(arr, mode="RGBA")
        sample = {"image": pil_img}

        result = load_raw_input("wit", sample, {})
        assert result.shape[0] == 3  # should be RGB

    def test_vision_grayscale_converted_to_rgb(self):
        """Grayscale images should be converted to 3-channel RGB."""
        from run_embed_filtered import load_raw_input
        from PIL import Image
        import numpy as np

        arr = np.random.randint(0, 256, (40, 60), dtype=np.uint8)
        pil_img = Image.fromarray(arr, mode="L")
        sample = {"image": pil_img}

        result = load_raw_input("wit", sample, {})
        assert result.shape[0] == 3

    def test_vision_pixel_values_correct(self):
        """Pixel value 255 should map to 1.0, pixel value 0 to 0.0."""
        from run_embed_filtered import load_raw_input
        from PIL import Image
        import numpy as np

        # All-white image
        arr = np.full((10, 10, 3), 255, dtype=np.uint8)
        pil_img = Image.fromarray(arr)
        sample = {"image": pil_img}

        result = load_raw_input("wit", sample, {})
        assert torch.allclose(result, torch.ones_like(result), atol=1e-6)

    @staticmethod
    def _save_wav(path, waveform_np, sr):
        """Save a wav file using scipy (torchcodec not available in test venv)."""
        import numpy as np
        from scipy.io import wavfile

        # wavfile expects (n_samples,) for mono or (n_samples, n_channels) for stereo
        if waveform_np.ndim == 2:
            # (channels, samples) -> (samples, channels) for scipy
            waveform_np = waveform_np.T
        # Clamp to [-1, 1] and convert to int16
        waveform_np = np.clip(waveform_np, -1.0, 1.0)
        waveform_int16 = (waveform_np * 32767).astype(np.int16)
        wavfile.write(str(path), sr, waveform_int16)

    @staticmethod
    def _can_torchaudio_load():
        """Check if torchaudio.load works (requires torchcodec in newer versions)."""
        try:
            import torchaudio
            import tempfile, numpy as np
            from scipy.io import wavfile

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                wavfile.write(f.name, 16000, np.zeros(100, dtype=np.int16))
                torchaudio.load(f.name)
            return True
        except (ImportError, Exception):
            return False

    def test_audio_returns_correct_shape(self, tmp_path):
        """AudioCaps path: returns (1, T) mono tensor."""
        if not self._can_torchaudio_load():
            pytest.skip("torchaudio.load requires torchcodec (not in test venv)")
        from run_embed_filtered import load_raw_input

        sr = 16000
        waveform = torch.randn(1, sr)
        wav_path = tmp_path / "test_clip.wav"
        self._save_wav(wav_path, waveform.numpy(), sr)

        sample = {"file_name": "test_clip.wav"}
        dataset_info = {"audio_dir": tmp_path}

        result = load_raw_input("audiocaps", sample, dataset_info)
        assert result.shape[0] == 1  # mono
        assert result.ndim == 2
        assert result.dtype == torch.float32

    def test_audio_stereo_to_mono(self, tmp_path):
        """Stereo audio should be averaged to mono."""
        if not self._can_torchaudio_load():
            pytest.skip("torchaudio.load requires torchcodec (not in test venv)")
        from run_embed_filtered import load_raw_input

        sr = 16000
        waveform = torch.randn(2, sr)  # stereo
        wav_path = tmp_path / "stereo.wav"
        self._save_wav(wav_path, waveform.numpy(), sr)

        sample = {"file_name": "stereo.wav"}
        dataset_info = {"audio_dir": tmp_path}

        result = load_raw_input("audiocaps", sample, dataset_info)
        assert result.shape[0] == 1  # should be mono

    def test_audio_resamples_to_16k(self, tmp_path):
        """Audio at non-16kHz should be resampled."""
        if not self._can_torchaudio_load():
            pytest.skip("torchaudio.load requires torchcodec (not in test venv)")
        from run_embed_filtered import load_raw_input

        sr_orig = 44100
        duration = 1.0
        waveform = torch.randn(1, int(sr_orig * duration))
        wav_path = tmp_path / "high_sr.wav"
        self._save_wav(wav_path, waveform.numpy(), sr_orig)

        sample = {"file_name": "high_sr.wav"}
        dataset_info = {"audio_dir": tmp_path}

        result = load_raw_input("audiocaps", sample, dataset_info)
        # Expected ~16000 samples for 1 second at 16kHz
        expected_len = int(16000 * duration)
        assert abs(result.shape[1] - expected_len) < 100  # allow small rounding

    def test_unknown_dataset_raises(self):
        """Unknown dataset name should raise ValueError."""
        from run_embed_filtered import load_raw_input

        with pytest.raises(ValueError, match="Unknown dataset"):
            load_raw_input("imagenet", {}, {})


# =========================================================================
# Test shell script syntax
# =========================================================================


class TestShellScript:
    """Verify the batch runner shell script is syntactically valid."""

    def test_bash_syntax(self):
        import subprocess

        result = subprocess.run(
            ["bash", "-n", "scripts/run_all_filtered_embeddings.sh"],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, (
            f"Shell script has syntax errors:\n{result.stderr}"
        )
