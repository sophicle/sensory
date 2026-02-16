"""
Mel-spectrogram generation and rendering as images for the spectrogram-as-bridge experiment.
"""

import torch
import torch.nn.functional as F


def waveform_to_mel_spectrogram(
    waveform: torch.Tensor,
    sr: int = 16000,
    n_mels: int = 128,
    n_fft: int = 1024,
    hop_length: int = 512,
) -> torch.Tensor:
    """
    Convert a waveform to a log-scaled mel-spectrogram.

    Args:
        waveform: (1, T) float tensor.
        sr: Sample rate in Hz.
        n_mels: Number of mel-frequency bands.
        n_fft: FFT window size.
        hop_length: Hop length.

    Returns:
        Log-mel spectrogram of shape (1, n_mels, T_frames) where values are log(1 + S).
    """
    import torchaudio

    device = waveform.device
    x = waveform.float()
    if x.ndim == 2:
        x = x.squeeze(0)

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
    ).to(device)

    mel_spec = mel_transform(x)  # (n_mels, T_frames)
    log_mel = torch.log1p(mel_spec)  # log(1 + S)

    return log_mel.unsqueeze(0)  # (1, n_mels, T_frames)


def spectrogram_to_image(
    spectrogram_tensor: torch.Tensor, target_size: int = 224, colormap: str = "gray"
) -> torch.Tensor:
    """
    Convert a spectrogram tensor to a 3-channel image tensor.

    Args:
        spectrogram_tensor: (1, n_mels, T_frames) tensor.
        target_size: Output spatial resolution (square).
        colormap: 'gray' (replicate to 3 channels) or 'viridis' (matplotlib colormap).

    Returns:
        Image tensor of shape (3, target_size, target_size), values in [0, 1].
    """
    device = spectrogram_tensor.device
    x = spectrogram_tensor.float()

    # Min-max normalization per spectrogram
    x_min = x.min()
    x_max = x.max()
    if x_max - x_min > 1e-10:
        x = (x - x_min) / (x_max - x_min)
    else:
        x = torch.zeros_like(x)

    # Resize to (target_size, target_size) using bilinear interpolation
    # interpolate expects (N, C, H, W)
    x = x.unsqueeze(0)  # (1, 1, n_mels, T_frames)
    x = F.interpolate(
        x, size=(target_size, target_size), mode="bilinear", align_corners=False
    )
    x = x.squeeze(0)  # (1, target_size, target_size)

    if colormap == "gray":
        # Replicate single channel to 3 channels
        image = x.expand(3, target_size, target_size).contiguous()
    elif colormap == "viridis":
        import matplotlib.cm as cm

        # Apply viridis colormap
        x_np = x.squeeze(0).cpu().numpy()  # (target_size, target_size)
        colored = cm.viridis(x_np)  # (target_size, target_size, 4) RGBA
        colored = colored[:, :, :3]  # Drop alpha → (target_size, target_size, 3)
        image = torch.from_numpy(colored).permute(2, 0, 1).float().to(device)
    else:
        raise ValueError(f"Unsupported colormap: {colormap}. Use 'gray' or 'viridis'.")

    return image


def waveform_to_spectrogram_image(
    waveform: torch.Tensor, sr: int = 16000, target_size: int = 224, **kwargs
) -> torch.Tensor:
    """
    Convenience function: convert waveform directly to a spectrogram image.

    Args:
        waveform: (1, T) float tensor.
        sr: Sample rate in Hz.
        target_size: Output spatial resolution (square).
        **kwargs: Additional kwargs passed to waveform_to_mel_spectrogram
                  (n_mels, n_fft, hop_length) and spectrogram_to_image (colormap).

    Returns:
        Image tensor of shape (3, target_size, target_size), values in [0, 1].
    """
    mel_kwargs = {}
    img_kwargs = {}
    for k, v in kwargs.items():
        if k in ("n_mels", "n_fft", "hop_length"):
            mel_kwargs[k] = v
        elif k in ("colormap",):
            img_kwargs[k] = v

    mel_spec = waveform_to_mel_spectrogram(waveform, sr=sr, **mel_kwargs)
    image = spectrogram_to_image(mel_spec, target_size=target_size, **img_kwargs)
    return image
