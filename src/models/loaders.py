import torch
from transformers import AutoImageProcessor, AutoModel
from src.models.qwen import QwenEmbeddingExtractor
from BEATs import BEATs, BEATsConfig


def load_model(model_name, hf_token=None):
    if model_name == "beats/BEATs_iter3":
        ckpt = torch.load("downloads/beats_models/BEATs_iter3.pt", map_location="cpu")
        model = BEATs(BEATsConfig(ckpt["cfg"]))
        model.load_state_dict(ckpt["model"])
        model.eval().to("cuda")
        return model, None

    elif model_name == "facebook/dinov2-base":
        model = AutoModel.from_pretrained(model_name, token=hf_token).eval().to("cuda")
        processor = AutoImageProcessor.from_pretrained(model_name, token=hf_token)
        return model, processor

    elif model_name.startswith("Qwen"):
        model = QwenEmbeddingExtractor(model_name=model_name, device="cuda")
        return model, None

    else:
        raise ValueError(f"Unsupported model {model_name}")
