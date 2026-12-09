from __future__ import annotations

from pathlib import Path

import torch

from .config import ModelConfig
from .model import MiniGPT
from .tokenizer import CharTokenizer


def choose_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[MiniGPT, CharTokenizer, dict[str, object]]:
    checkpoint = torch.load(
        Path(checkpoint_path),
        map_location=device,
        weights_only=True,
    )
    tokenizer = CharTokenizer.from_dict(checkpoint["tokenizer"])
    config = ModelConfig(**checkpoint["model_config"])
    model = MiniGPT(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, tokenizer, checkpoint


@torch.no_grad()
def generate_response(
    model: MiniGPT,
    tokenizer: CharTokenizer,
    prompt: str,
    max_new_tokens: int = 24,
    temperature: float = 0.0,
    top_k: int | None = None,
) -> str:
    # Keep the structural tokens and the tail of very long user text. This is
    # preferable to truncating the encoded sequence, which could remove the
    # BOS/user/assistant markers the model was trained with.
    response_reserve = 16
    max_prompt_tokens = max(3, model.config.block_size - response_reserve)
    max_prompt_chars = max_prompt_tokens - 3
    if len(prompt) > max_prompt_chars:
        prompt = prompt[-max_prompt_chars:]
    prompt_ids = tokenizer.encode_prompt(prompt)
    device = next(model.parameters()).device
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    output = model.generate(
        idx,
        max_new_tokens=max_new_tokens,
        eos_id=tokenizer.eos_id,
        temperature=temperature,
        top_k=top_k,
    )
    generated_ids = output[0, len(prompt_ids) :].tolist()
    return tokenizer.decode(generated_ids, skip_special_tokens=True)
