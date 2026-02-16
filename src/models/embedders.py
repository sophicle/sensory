import torch
import torch.nn.functional as F
import torchaudio
from pathlib import Path

# ImageNet normalization constants for DINOv2
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def embed_qwen(
    qwen_model,
    model_name,
    caption,
    prompt_templates,
    tokensize,
    out_dir,
    prompt_filename_base,
):
    """
    Embed text with Qwen3 LLMs.
    """
    for key, template in prompt_templates.items():
        prompt_text = template.format(caption=caption)
        model_short = qwen_model.model.config._name_or_path.split("/")[-1].replace(
            "Qwen3-", "Qwen3_"
        )
        tok_label = f"tokens{tokensize or 0}"
        subdir = f"{model_short}_{tok_label}_{key}"
        sub_dir_path = out_dir / subdir
        sub_dir_path.mkdir(parents=True, exist_ok=True)

        out_path = sub_dir_path / f"{prompt_filename_base}.pt"
        if out_path.exists():
            continue

        messages = [{"role": "user", "content": prompt_text}]
        if tokensize and tokensize > 0:
            emb, generated_text = qwen_model.generate_text_with_hidden_states(
                messages,
                max_new_tokens=tokensize,
                last_tokens_window=0,
                enable_thinking=True,
                return_text=True,
            )

            # save generated text
            output_dir = sub_dir_path / "output"
            output_dir.mkdir(parents=True, exist_ok=True)
            text_outfile = output_dir / out_path.name.replace(".pt", ".txt")
            with open(text_outfile, "w") as f:
                f.write(generated_text)

        else:
            emb = qwen_model.embed_chat(messages)

        print(f"[Qwen] {prompt_filename_base}: embedding shape {tuple(emb.shape)}")
        torch.save(emb.cpu(), out_path)


def embed_beats(beats_model, model_name, row, audio_dir, out_dir, prompt_filename_base):
    """
    Embed audio with BEATs
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{prompt_filename_base}.pt"

    wav_path = audio_dir / row["file_name"]
    waveform, sr = torchaudio.load(str(wav_path))
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != 16000:
        waveform = torchaudio.transforms.Resample(sr, 16000)(waveform)

    device = next(beats_model.parameters()).device
    waveform = waveform.to(device)
    padding_mask = torch.zeros_like(waveform).bool().to(device)

    with torch.no_grad():
        audio_features = beats_model.extract_features(
            waveform, padding_mask=padding_mask
        )[0]
        embedding = audio_features

    print(
        f"[BEATs:{out_dir}] {prompt_filename_base}: embedding shape {tuple(embedding.shape)}"
    )
    torch.save(embedding.cpu(), out_path)


def embed_dino(
    dino_model, model_name, dino_processor, row, out_dir, prompt_filename_base
):
    """
    Embed images with DINOv2.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / f"{prompt_filename_base}.pt"

    device = next(dino_model.parameters()).device
    inputs = dino_processor(images=row["image"], return_tensors="pt").to(device)
    # F5 fix: wrap in no_grad to avoid unnecessary gradient computation/storage
    with torch.no_grad():
        embedding = dino_model(**inputs).last_hidden_state

    print(
        f"[DINOv2:{out_dir}] {prompt_filename_base}: embedding shape {tuple(embedding.shape)}"
    )
    torch.save(embedding.cpu(), out_path)


def prepare_for_dino(image_tensor, target_size=224):
    """
    Prepare a filtered image tensor for DINOv2 inference, bypassing the HF
    processor to avoid PIL round-trip precision loss.

    Applies:
      1. Resize to (target_size, target_size) if needed (bilinear interpolation)
      2. ImageNet normalization (mean/std)

    Args:
        image_tensor: (C, H, W) or (3, H, W) float tensor. Values should be
                      roughly in [0, 1] range (or at least the range of a
                      natural image after energy normalization).
        target_size: Spatial resolution expected by DINOv2 (default 224).

    Returns:
        (1, 3, 224, 224) float tensor, normalized and ready for
        model(pixel_values=...).
    """
    x = image_tensor.float()

    # Ensure 3 channels
    if x.ndim == 2:
        x = x.unsqueeze(0).expand(3, -1, -1)
    elif x.shape[0] == 1:
        x = x.expand(3, -1, -1)

    # Resize if needed
    if x.shape[1] != target_size or x.shape[2] != target_size:
        x = x.unsqueeze(0)  # (1, 3, H, W)
        x = F.interpolate(
            x, size=(target_size, target_size), mode="bilinear", align_corners=False
        )
        x = x.squeeze(0)  # (3, target_size, target_size)

    # ImageNet normalization
    mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(3, 1, 1)
    x = (x - mean) / std

    return x.unsqueeze(0)  # (1, 3, 224, 224)


def encode_dino_from_tensor(dino_model, pixel_values, device="cuda"):
    """
    Encode a pre-processed image tensor through DINOv2.

    This is the tensor-path equivalent of embed_dino(), used for filtered
    inputs where we bypass the HF AutoImageProcessor.

    Args:
        dino_model: DINOv2 model (already on device, eval mode).
        pixel_values: (1, 3, 224, 224) tensor from prepare_for_dino().
        device: Target device.

    Returns:
        Embedding tensor of shape (1, T_tokens, D), matching the output
        format of the original embed_dino().
    """
    pixel_values = pixel_values.to(device)
    with torch.no_grad():
        embedding = dino_model(pixel_values=pixel_values).last_hidden_state
    return embedding
