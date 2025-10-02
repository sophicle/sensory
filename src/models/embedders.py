import torch
import torchaudio
from pathlib import Path


def embed_qwen(qwen_model, model_name, caption, prompt_templates, tokensize, out_dir, prompt_filename_base):
    """
    Embed text with Qwen3 LLMs.
    """
    for key, template in prompt_templates.items():
        prompt_text = template.format(caption=caption)
        model_short = qwen_model.model.config._name_or_path.split("/")[-1].replace("Qwen3-", "Qwen3_")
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
        audio_features = beats_model.extract_features(waveform, padding_mask=padding_mask)[0]
        embedding = audio_features

    print(f"[BEATs:{out_dir}] {prompt_filename_base}: embedding shape {tuple(embedding.shape)}")
    torch.save(embedding.cpu(), out_path)

def embed_dino(dino_model, model_name, dino_processor, row, out_dir, prompt_filename_base):
    """
    Embed images with DINOv2.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / f"{prompt_filename_base}.pt"

    inputs = dino_processor(images=row["image"], return_tensors="pt").to("cuda")
    embedding = dino_model(**inputs).last_hidden_state

    print(f"[DINOv2:{out_dir}] {prompt_filename_base}: embedding shape {tuple(embedding.shape)}")
    torch.save(embedding.cpu(), out_path)
