from __future__ import annotations

import copy
import json
import math
import random
from dataclasses import asdict, replace
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from .config import ModelConfig, TrainConfig
from .data import (
    Example,
    InstructionDataset,
    build_tokenizer,
    collate_batch,
    load_examples,
)
from .inference import generate_response
from .model import MiniGPT
from .tokenizer import CharTokenizer


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def learning_rate_at_step(config: TrainConfig, step: int) -> float:
    if config.warmup_steps > 0 and step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    decay_steps = max(1, config.max_steps - config.warmup_steps)
    progress = min(1.0, max(0.0, (step - config.warmup_steps) / decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.min_learning_rate + (
        config.learning_rate - config.min_learning_rate
    ) * cosine


@torch.no_grad()
def evaluate_loss(
    model: MiniGPT,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    batches = 0
    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        _, loss = model(x_batch, y_batch)
        if loss is None:
            raise RuntimeError("model did not return a loss")
        total_loss += float(loss.item())
        batches += 1
    model.train()
    return total_loss / max(1, batches)


@torch.no_grad()
def evaluate_answers(
    model: MiniGPT,
    tokenizer: CharTokenizer,
    examples: Iterable[Example],
    max_new_tokens: int = 24,
) -> tuple[int, list[tuple[str, str]]]:
    model.eval()
    rows: list[tuple[str, str]] = []
    correct = 0
    for example in examples:
        answer = generate_response(
            model,
            tokenizer,
            example.prompt,
            max_new_tokens=max_new_tokens,
        )
        rows.append((example.prompt, answer))
        if answer == example.response:
            correct += 1
    return correct, rows


def save_checkpoint(
    path: Path,
    model: MiniGPT,
    model_config: ModelConfig,
    train_config: TrainConfig,
    tokenizer: CharTokenizer,
    step: int,
    val_loss: float,
) -> None:
    payload = {
        "model_config": asdict(model_config),
        "train_config": asdict(train_config),
        "tokenizer": tokenizer.to_dict(),
        "model_state": model.state_dict(),
        "step": step,
        "val_loss": val_loss,
    }
    torch.save(payload, path)


def plot_loss_curve(history: list[dict[str, float | int | None]], path: Path) -> None:
    train_points = [
        (record["step"], record["train_loss"])
        for record in history
        if record["train_loss"] is not None
    ]
    val_points = [
        (record["step"], record["val_loss"])
        for record in history
        if record["val_loss"] is not None
    ]

    plt.figure(figsize=(8, 4.8))
    if train_points:
        plt.plot(
            [point[0] for point in train_points],
            [point[1] for point in train_points],
            label="train loss",
            linewidth=2,
        )
    if val_points:
        plt.plot(
            [point[0] for point in val_points],
            [point[1] for point in val_points],
            label="validation loss",
            linewidth=2,
        )
    plt.xlabel("training step")
    plt.ylabel("cross-entropy loss")
    plt.title("Mini-GPT: learning to answer 'hello world'")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def train(
    train_path: str | Path = "data/train.jsonl",
    val_path: str | Path = "data/val.jsonl",
    output_dir: str | Path = "artifacts",
    train_config: TrainConfig | None = None,
    model_config: ModelConfig | None = None,
    device_name: str = "auto",
) -> dict[str, object]:
    config = train_config or TrainConfig()
    seed_everything(config.seed)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device_name == "auto"
        else torch.device(device_name)
    )

    train_examples = load_examples(train_path)
    val_examples = load_examples(val_path)
    tokenizer = build_tokenizer([*train_examples, *val_examples])
    resolved_model_config = model_config or ModelConfig(vocab_size=len(tokenizer))
    if model_config is not None and model_config.vocab_size != len(tokenizer):
        raise ValueError(
            "model_config.vocab_size does not match the dataset tokenizer size"
        )

    max_example_length = max(
        len(tokenizer.encode_example(example.prompt, example.response))
        for example in [*train_examples, *val_examples]
    )
    if max_example_length > resolved_model_config.block_size:
        raise ValueError(
            f"longest example has {max_example_length} tokens, but block_size is "
            f"{resolved_model_config.block_size}"
        )

    train_dataset = InstructionDataset(
        train_examples, tokenizer, resolved_model_config.block_size
    )
    val_dataset = InstructionDataset(
        val_examples, tokenizer, resolved_model_config.block_size
    )
    collate = lambda batch: collate_batch(batch, tokenizer.pad_id)
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=min(config.batch_size, len(train_dataset)),
        shuffle=True,
        collate_fn=collate,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=min(config.batch_size, len(val_dataset)),
        shuffle=False,
        collate_fn=collate,
    )

    model = MiniGPT(resolved_model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_path / "hello_world.pt"
    history_path = output_path / "history.json"
    loss_curve_path = output_path / "loss_curve.png"

    initial_val_loss = evaluate_loss(model, val_loader, device)
    history: list[dict[str, float | int | None]] = [
        {
            "step": 0,
            "train_loss": None,
            "val_loss": initial_val_loss,
            "learning_rate": 0.0,
        }
    ]
    best_val_loss = initial_val_loss
    best_state = copy.deepcopy(model.state_dict())
    best_step = 0

    print(f"device: {device}")
    print(
        f"tokenizer: {len(tokenizer)} tokens | "
        f"parameters: {model.parameter_count():,} | "
        f"max length: {max_example_length}"
    )
    print(
        f"train examples: {len(train_examples)} | "
        f"validation examples: {len(val_examples)}"
    )
    print(f"initial validation loss: {initial_val_loss:.4f}")

    model.train()
    loader_iterator = iter(train_loader)
    running_loss = 0.0
    running_steps = 0

    for step in range(1, config.max_steps + 1):
        try:
            x_batch, y_batch = next(loader_iterator)
        except StopIteration:
            loader_iterator = iter(train_loader)
            x_batch, y_batch = next(loader_iterator)

        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        learning_rate = learning_rate_at_step(config, step)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate

        _, loss = model(x_batch, y_batch)
        if loss is None:
            raise RuntimeError("model did not return a loss")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

        running_loss += float(loss.item())
        running_steps += 1

        should_evaluate = step % config.eval_interval == 0 or step == config.max_steps
        if not should_evaluate:
            continue

        train_loss = running_loss / max(1, running_steps)
        val_loss = evaluate_loss(model, val_loader, device)
        history.append(
            {
                "step": step,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "learning_rate": learning_rate,
            }
        )
        print(
            f"step {step:4d}/{config.max_steps} | "
            f"train {train_loss:.4f} | val {val_loss:.4f} | "
            f"lr {learning_rate:.2e}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_step = step
            best_state = copy.deepcopy(model.state_dict())
            save_checkpoint(
                checkpoint_path,
                model,
                resolved_model_config,
                config,
                tokenizer,
                step,
                val_loss,
            )

        running_loss = 0.0
        running_steps = 0

    model.load_state_dict(best_state)
    model.eval()
    best_checkpoint_val_loss = evaluate_loss(model, val_loader, device)
    train_correct, _ = evaluate_answers(model, tokenizer, train_examples)
    val_correct, val_rows = evaluate_answers(model, tokenizer, val_examples)

    # Save the exact best state after training too, in case the initial model
    # happened to be the best checkpoint.
    save_checkpoint(
        checkpoint_path,
        model,
        resolved_model_config,
        config,
        tokenizer,
        best_step,
        best_checkpoint_val_loss,
    )

    with history_path.open("w", encoding="utf-8") as file:
        json.dump(history, file, ensure_ascii=False, indent=2)
    plot_loss_curve(history, loss_curve_path)

    print(f"best step: {best_step}")
    print(f"best validation loss: {best_checkpoint_val_loss:.4f}")
    print(
        f"exact match: train {train_correct}/{len(train_examples)} | "
        f"validation {val_correct}/{len(val_examples)}"
    )
    print("validation predictions:")
    for prompt, answer in val_rows:
        marker = "OK" if answer == "hello world" else "FAIL"
        print(f"  [{marker}] {prompt!r} -> {answer!r}")
    print(f"checkpoint: {checkpoint_path}")
    print(f"history: {history_path}")
    print(f"loss curve: {loss_curve_path}")

    return {
        "checkpoint": str(checkpoint_path),
        "history": str(history_path),
        "loss_curve": str(loss_curve_path),
        "train_exact_match": train_correct,
        "val_exact_match": val_correct,
        "best_step": best_step,
        "best_val_loss": best_checkpoint_val_loss,
    }
