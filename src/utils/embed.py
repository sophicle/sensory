import os, argparse
from pathlib import Path
from src.models.loaders import load_model
from src.models.embedders import embed_qwen, embed_beats, embed_dino
from src.datasets.loaders import load_dataset_by_name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--tokensize", type=int, default=None)
    parser.add_argument("--prompt", type=str, default=None)
    args = parser.parse_args()

    hf_token = os.getenv("HF_TOKEN")

    LANGUAGE_MODELS = {
        "Qwen/Qwen3-0.6B": embed_qwen,
        "Qwen/Qwen3-1.7B": embed_qwen,
        "Qwen/Qwen3-4B": embed_qwen,
        "Qwen/Qwen3-14B": embed_qwen,
        "Qwen/Qwen3-32B": embed_qwen,
    }
    VISION_ENCODERS = {
        "facebook/dinov2-base": embed_dino,
    }
    AUDIO_ENCODERS = {
        "beats/BEATs_iter3": embed_beats,
    }

    IMAGE_TEXT_DATASETS = {"wit"}
    AUDIO_TEXT_DATASETS = {"audiocaps"}
    
    model_name = args.model
    dataset_name = args.dataset

    if model_name in LANGUAGE_MODELS:
        family = "lm"
        embed_fn = LANGUAGE_MODELS[model_name]
    elif model_name in VISION_ENCODERS:
        family = "vision"
        embed_fn = VISION_ENCODERS[model_name]
    elif model_name in AUDIO_ENCODERS:
        family = "audio"
        embed_fn = AUDIO_ENCODERS[model_name]
    else:
        raise ValueError(f"Unknown model {model_name}")

    if family == "vision" and dataset_name not in IMAGE_TEXT_DATASETS:
        raise ValueError(f"{model_name} requires an image-text dataset: {IMAGE_TEXT_DATASETS}")
    if family == "audio" and dataset_name not in AUDIO_TEXT_DATASETS:
        raise ValueError(f"{model_name} requires an audio-text dataset: {AUDIO_TEXT_DATASETS}")

    if family == "lm":
        run_root = f"{dataset_name}_{args.prompt or 'caption'}"
    else:
        run_root = f"{dataset_name}_sensory_encoders"

    run_dir = Path("runs") / run_root

    PROMPT_TEMPLATES = {
        "imagine": {
            "hear_prompt": "Imagine what it would sound like to hear: {caption}",
            "see_prompt": "Imagine what it would look like to see: {caption}",
            "plain_prompt": "Imagine: {caption}"
        }
    }
    if args.prompt is not None and args.prompt in PROMPT_TEMPLATES:
        prompt_templates = PROMPT_TEMPLATES[args.prompt]
    else:
        prompt_templates = {"caption": "{caption}"}

    dataset_info = load_dataset_by_name(dataset_name, hf_token=hf_token)
    dataset, audio_dir = dataset_info["data"], dataset_info["audio_dir"]
    model, processor = load_model(model_name, hf_token=hf_token)

    iterator = enumerate(dataset) if dataset_name == "wit" else dataset.iterrows()

    for idx, sample in iterator:
        if dataset_name == "wit":
            row = sample[1] if isinstance(sample, tuple) else sample
            caption = row["text"]
            if isinstance(caption, list):
                caption = caption[0]
            prompt_filename_base = f"sample_{idx}"
        else:
            row = sample
            caption = row["caption_1"]
            prompt_filename_base = row["file_name"]

        if family == "lm":
            embed_fn(model, model_name, caption, prompt_templates, args.tokensize, run_dir, prompt_filename_base)
        elif family == "audio":
            subdir = model_name.split("/")[-1]  # e.g. BEATs/BEATs_iter3 -> BEATs_iter3
            embed_fn(model, model_name, row, audio_dir, run_dir / subdir, prompt_filename_base)
        elif family == "vision":
            subdir = model_name.split("/")[-1]  # e.g. facebook/dinov2-base -> dinov2-base
            embed_fn(model, model_name, processor, row, run_dir / subdir, prompt_filename_base)


if __name__ == "__main__":
    main()
