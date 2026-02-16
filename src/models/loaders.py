import torch
from transformers import AutoImageProcessor, AutoModel
from src.models.qwen import QwenEmbeddingExtractor


def load_model(model_name, hf_token=None, device=None):
    """
    Load a sensory encoder or LLM model by name.

    Args:
        model_name: One of "beats/BEATs_iter3", "facebook/dinov2-base",
                    or a Qwen model name.
        hf_token: Optional HuggingFace token.
        device: Target device string. If None, auto-detects (cuda if available).

    Returns:
        (model, processor) tuple. processor is None for BEATs and Qwen.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if model_name == "beats/BEATs_iter3":
        # Defer BEATs import so other models can load without BEATs on sys.path
        from BEATs import BEATs, BEATsConfig

        ckpt = torch.load(
            "downloads/beats_models/BEATs_iter3.pt",
            map_location="cpu",
            weights_only=False,
        )
        model = BEATs(BEATsConfig(ckpt["cfg"]))
        model.load_state_dict(ckpt["model"])
        model.eval().to(device)
        return model, None

    elif model_name == "facebook/dinov2-base":
        model = AutoModel.from_pretrained(model_name, token=hf_token).eval().to(device)
        processor = AutoImageProcessor.from_pretrained(model_name, token=hf_token)
        return model, processor

    elif model_name.startswith("Qwen"):
        model = QwenEmbeddingExtractor(model_name=model_name, device=device)
        return model, None

    else:
        raise ValueError(f"Unsupported model {model_name}")
