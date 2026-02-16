"""
2D FFT-based image frequency filtering.

All functions take a torch tensor of shape (C, H, W) and return a filtered torch tensor.
Filters operate per-channel on the 2D spatial dimensions.
After filtering, energy normalization is applied so per-channel RMS matches the input.
"""

import logging
import math

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def _radial_frequency_grid(H: int, W: int, device: torch.device) -> torch.Tensor:
    """
    Compute a normalized radial frequency grid for an H x W image after fftshift.

    Returns a (H, W) tensor where each value is in [0, 1], with 0 at DC and
    1 at the Nyquist corner (max radius).
    """
    u = torch.arange(H, device=device, dtype=torch.float32) - H // 2
    v = torch.arange(W, device=device, dtype=torch.float32) - W // 2
    uu, vv = torch.meshgrid(u, v, indexing="ij")
    rho = torch.sqrt(uu**2 + vv**2)
    rho_max = math.sqrt((H // 2) ** 2 + (W // 2) ** 2)
    if rho_max > 0:
        rho = rho / rho_max
    return rho


def _bandpass_mask(
    rho: torch.Tensor,
    low_cutoff: float,
    high_cutoff: float,
    mode: str = "hard",
    order: int = 4,
) -> torch.Tensor:
    """
    Create a bandpass mask from a radial frequency grid.

    Args:
        rho: Normalized radial frequency grid (H, W), values in [0, 1].
        low_cutoff: Lower normalized cutoff (0 = DC).
        high_cutoff: Upper normalized cutoff (1 = Nyquist corner).
        mode: 'hard' for binary mask, 'butterworth' for smooth rolloff.
        order: Butterworth filter order (only used when mode='butterworth').

    Returns:
        Mask tensor (H, W) with values in [0, 1].
    """
    if mode == "hard":
        mask = ((rho >= low_cutoff) & (rho <= high_cutoff)).float()
    elif mode == "butterworth":
        # Butterworth bandpass = lowpass(high) * highpass(low)
        eps = 1e-10
        if high_cutoff < 1.0:
            lp = 1.0 / (1.0 + (rho / (high_cutoff + eps)) ** (2 * order))
        else:
            lp = torch.ones_like(rho)
        if low_cutoff > 0.0:
            hp = 1.0 / (1.0 + ((low_cutoff + eps) / (rho + eps)) ** (2 * order))
        else:
            hp = torch.ones_like(rho)
        mask = lp * hp
    else:
        raise ValueError(
            f"Unsupported filter mode: {mode}. Use 'hard' or 'butterworth'."
        )
    return mask


def _energy_normalize(filtered: torch.Tensor, original: torch.Tensor) -> torch.Tensor:
    """
    Scale filtered tensor so per-channel RMS matches the original.

    Both tensors should have shape (C, H, W).
    """
    # Compute per-channel RMS
    orig_rms = original.reshape(original.shape[0], -1).pow(2).mean(dim=-1).sqrt()
    filt_rms = filtered.reshape(filtered.shape[0], -1).pow(2).mean(dim=-1).sqrt()
    # Avoid division by zero
    zero_energy = filt_rms <= 1e-10
    if zero_energy.any():
        n_zero = zero_energy.sum().item()
        logger.warning(
            "Energy normalization: %d/%d channels have zero energy after filtering. "
            "Output will be zero for those channels.",
            n_zero,
            filtered.shape[0],
        )
    scale = torch.where(
        filt_rms > 1e-10, orig_rms / filt_rms, torch.ones_like(orig_rms)
    )
    return filtered * scale.view(-1, 1, 1)


def fft2_bandpass(
    image_tensor: torch.Tensor,
    low_cutoff: float,
    high_cutoff: float,
    mode: str = "hard",
) -> torch.Tensor:
    """
    Apply 2D FFT bandpass filter to an image tensor.

    Args:
        image_tensor: (C, H, W) float tensor.
        low_cutoff: Lower normalized frequency cutoff [0, 1] (0 = DC).
        high_cutoff: Upper normalized frequency cutoff [0, 1] (1 = Nyquist corner).
        mode: 'hard' (binary mask) or 'butterworth' (order-4 smooth rolloff).

    Returns:
        Filtered tensor of same shape, dtype, and device. Energy-normalized to match
        input per-channel RMS.
    """
    original_dtype = image_tensor.dtype
    device = image_tensor.device
    x = image_tensor.float()
    C, H, W = x.shape

    rho = _radial_frequency_grid(H, W, device)
    mask = _bandpass_mask(rho, low_cutoff, high_cutoff, mode=mode)

    # Apply FFT per channel (batched)
    X_freq = torch.fft.fft2(x)
    X_shifted = torch.fft.fftshift(X_freq, dim=(-2, -1))
    X_filtered = X_shifted * mask.unsqueeze(0)  # (C, H, W)
    X_unshifted = torch.fft.ifftshift(X_filtered, dim=(-2, -1))
    result = torch.fft.ifft2(X_unshifted).real

    result = _energy_normalize(result, x)
    return result.to(original_dtype)


def fft2_lowpass(
    image_tensor: torch.Tensor, cutoff: float, mode: str = "hard"
) -> torch.Tensor:
    """Low-pass filter: retain frequencies from DC up to cutoff."""
    return fft2_bandpass(image_tensor, low_cutoff=0.0, high_cutoff=cutoff, mode=mode)


def fft2_highpass(
    image_tensor: torch.Tensor, cutoff: float, mode: str = "hard"
) -> torch.Tensor:
    """High-pass filter: retain frequencies from cutoff up to Nyquist."""
    return fft2_bandpass(image_tensor, low_cutoff=cutoff, high_cutoff=1.0, mode=mode)


def gaussian_blur_matched(image_tensor: torch.Tensor, cutoff: float) -> torch.Tensor:
    """
    Apply Gaussian blur whose effective bandwidth matches a Fourier low-pass cutoff.

    The Gaussian sigma is set so that the blur's frequency response falls to ~0.5 at
    the given cutoff: sigma = 1 / (2 * pi * cutoff * max(H, W)).

    Args:
        image_tensor: (C, H, W) float tensor.
        cutoff: Normalized frequency cutoff [0, 1].

    Returns:
        Blurred tensor of same shape, energy-normalized.
    """
    original_dtype = image_tensor.dtype
    device = image_tensor.device
    x = image_tensor.float()
    C, H, W = x.shape

    # F3 fix: cutoff <= 0 means "pass no frequencies" (infinite blur).
    # Return a zero tensor (energy-normalized, so scale=1.0 from _energy_normalize).
    if cutoff <= 0:
        result = torch.zeros_like(x)
        result = _energy_normalize(result, x)
        return result.to(original_dtype)

    max_dim = max(H, W)
    sigma = 1.0 / (2.0 * math.pi * cutoff * max_dim)

    # Kernel size: at least 6*sigma, odd
    ksize = max(int(6 * sigma + 0.5), 3)
    if ksize % 2 == 0:
        ksize += 1

    # 1D Gaussian kernel
    coords = torch.arange(ksize, device=device, dtype=torch.float32) - ksize // 2
    kernel_1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    kernel_1d = kernel_1d / kernel_1d.sum()

    # 2D separable Gaussian kernel
    kernel_2d = kernel_1d.unsqueeze(1) * kernel_1d.unsqueeze(0)  # (ksize, ksize)
    kernel_2d = kernel_2d.unsqueeze(0).unsqueeze(0)  # (1, 1, ksize, ksize)
    kernel_2d = kernel_2d.expand(C, 1, ksize, ksize)

    # Apply convolution per channel (groups=C for depthwise)
    pad = ksize // 2
    x_padded = F.pad(x.unsqueeze(0), [pad, pad, pad, pad], mode="reflect")
    result = F.conv2d(x_padded, kernel_2d, groups=C).squeeze(0)

    result = _energy_normalize(result, x)
    return result.to(original_dtype)


def energy_matched_shuffle(image_tensor: torch.Tensor) -> torch.Tensor:
    """
    Randomly permute pixel positions, destroying spatial structure but preserving
    pixel statistics and total energy.

    Args:
        image_tensor: (C, H, W) float tensor.

    Returns:
        Shuffled tensor of same shape.
    """
    C, H, W = image_tensor.shape
    n_pixels = H * W
    perm = torch.randperm(n_pixels, device=image_tensor.device)
    flat = image_tensor.reshape(C, n_pixels)
    shuffled = flat[:, perm]
    return shuffled.reshape(C, H, W)


def decompose_phase_magnitude(image_tensor: torch.Tensor):
    """
    Decompose an image into its Fourier magnitude and phase.

    Args:
        image_tensor: (C, H, W) float tensor.

    Returns:
        Tuple of (magnitude, phase), each (C, H, W) tensors.
        magnitude = |F(x)|, phase = angle(F(x)).
    """
    x = image_tensor.float()
    X_freq = torch.fft.fft2(x)
    magnitude = X_freq.abs()
    phase = X_freq.angle()
    return magnitude, phase


def reconstruct_magnitude_only(image_tensor: torch.Tensor) -> torch.Tensor:
    """
    Reconstruct image keeping original magnitude but replacing phase with
    random values, enforcing conjugate symmetry so the output is real-valued
    (no imaginary energy is discarded via .real).

    Uses the same conjugate symmetry strategy as reconstruct_phase_scrambled.

    Args:
        image_tensor: (C, H, W) float tensor.

    Returns:
        Reconstructed tensor, energy-normalized to match input RMS.
    """
    original_dtype = image_tensor.dtype
    x = image_tensor.float()
    C, H, W = x.shape
    magnitude, _ = decompose_phase_magnitude(x)

    # Generate random phase with conjugate symmetry enforcement
    random_phase = torch.zeros_like(magnitude)

    for c in range(C):
        # Draw random phase in [-pi, pi]
        rp = torch.empty(H, W, device=x.device).uniform_(-math.pi, math.pi)

        # Enforce conjugate symmetry: phase[u, v] = -phase[H-u, W-v]
        # Keep the top-half and derive the bottom-half
        for u in range(1, (H + 1) // 2):
            for v in range(W):
                rp[H - u, (W - v) % W] = -rp[u, v]

        # Row 0: enforce symmetry within the row
        for v in range(1, (W + 1) // 2):
            rp[0, W - v] = -rp[0, v]

        # If H is even, row H//2 also needs internal symmetry
        if H % 2 == 0:
            half_row = H // 2
            for v in range(1, (W + 1) // 2):
                rp[half_row, W - v] = -rp[half_row, v]

        # DC and Nyquist components must have zero phase
        rp[0, 0] = 0.0
        if H % 2 == 0:
            rp[H // 2, 0] = 0.0
        if W % 2 == 0:
            rp[0, W // 2] = 0.0
        if H % 2 == 0 and W % 2 == 0:
            rp[H // 2, W // 2] = 0.0

        random_phase[c] = rp

    X_new = magnitude * torch.exp(1j * random_phase)
    result = torch.fft.ifft2(X_new).real

    result = _energy_normalize(result, x)
    return result.to(original_dtype)


def reconstruct_phase_only(image_tensor: torch.Tensor) -> torch.Tensor:
    """
    Reconstruct image keeping original phase but replacing magnitude with a flat
    constant (set to per-channel mean magnitude for energy matching).

    Args:
        image_tensor: (C, H, W) float tensor.

    Returns:
        Reconstructed tensor, energy-normalized to match input RMS.
    """
    original_dtype = image_tensor.dtype
    x = image_tensor.float()
    magnitude, phase = decompose_phase_magnitude(x)

    # Flat magnitude = per-channel mean magnitude
    mean_mag = magnitude.reshape(magnitude.shape[0], -1).mean(dim=-1)
    flat_magnitude = mean_mag.view(-1, 1, 1).expand_as(magnitude)

    X_new = flat_magnitude * torch.exp(1j * phase)
    result = torch.fft.ifft2(X_new).real

    result = _energy_normalize(result, x)
    return result.to(original_dtype)


def reconstruct_phase_scrambled(image_tensor: torch.Tensor) -> torch.Tensor:
    """
    Reconstruct image keeping original magnitude but randomly permuting phase values,
    maintaining conjugate symmetry so the output is real-valued.

    Conjugate symmetry: X[-u, -v] = conj(X[u, v]).
    Strategy: randomize phase on the top half of the frequency plane, then mirror
    to the bottom half. Handle the DC and Nyquist rows/cols specially.

    NOTE (M3): The nested Python loops are O(H*W) per channel. For typical experiment
    images (224x224) this is fast enough (~ms). For very large images, a vectorized
    approach using torch.flip + index tensors could replace the loops.

    Args:
        image_tensor: (C, H, W) float tensor.

    Returns:
        Reconstructed tensor, energy-normalized to match input RMS.
    """
    original_dtype = image_tensor.dtype
    x = image_tensor.float()
    C, H, W = x.shape

    X_freq = torch.fft.fft2(x)
    magnitude = X_freq.abs()
    phase = X_freq.angle()

    # Create scrambled phase preserving conjugate symmetry
    scrambled_phase = torch.zeros_like(phase)

    for c in range(C):
        p = phase[c]  # (H, W)
        flat_phase = p.reshape(-1)
        perm = torch.randperm(flat_phase.shape[0], device=x.device)
        new_phase = flat_phase[perm].reshape(H, W)

        # Enforce conjugate symmetry: X[u, v] = conj(X[H-u, W-v])
        # which means phase[u, v] = -phase[H-u, W-v]
        # We keep the top-half and derive the bottom-half
        result_phase = new_phase.clone()

        # For rows 1..H//2-1 (excluding row 0 and row H//2 if H is even),
        # set the conjugate symmetric counterpart
        for u in range(1, (H + 1) // 2):
            for v in range(W):
                result_phase[H - u, (W - v) % W] = -result_phase[u, v]

        # Row 0: enforce symmetry within the row
        for v in range(1, (W + 1) // 2):
            result_phase[0, W - v] = -result_phase[0, v]

        # If H is even, row H//2 also needs internal symmetry
        if H % 2 == 0:
            half_row = H // 2
            for v in range(1, (W + 1) // 2):
                result_phase[half_row, W - v] = -result_phase[half_row, v]

        # DC component (0,0) must have zero phase for real output
        result_phase[0, 0] = 0.0
        # Nyquist corners must also have zero phase if they exist
        if H % 2 == 0:
            result_phase[H // 2, 0] = 0.0
        if W % 2 == 0:
            result_phase[0, W // 2] = 0.0
        if H % 2 == 0 and W % 2 == 0:
            result_phase[H // 2, W // 2] = 0.0

        scrambled_phase[c] = result_phase

    X_new = magnitude * torch.exp(1j * scrambled_phase)
    result = torch.fft.ifft2(X_new).real

    result = _energy_normalize(result, x)
    return result.to(original_dtype)
