from __future__ import annotations

import json
import string
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import torch
from torch.utils.data import Dataset

from .tokenizer import CharTokenizer


@dataclass(frozen=True)
class Example:
    prompt: str
    response: str


def load_examples(path: str | Path) -> list[Example]:
    examples: list[Example] = []
    with Path(path).open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                examples.append(
                    Example(prompt=str(row["prompt"]), response=str(row["response"]))
                )
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise ValueError(f"invalid JSONL row at {path}:{line_number}") from exc
    if not examples:
        raise ValueError(f"no examples found in {path}")
    return examples


def build_tokenizer(examples: Iterable[Example]) -> CharTokenizer:
    materialized = list(examples)
    texts = [item.prompt for item in materialized] + [
        item.response for item in materialized
    ]
    # Printable ASCII makes common out-of-distribution English prompts usable;
    # unseen Unicode characters still fall back to <unk>.
    return CharTokenizer.from_texts(texts, extra_chars=string.printable)


class InstructionDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        examples: Sequence[Example],
        tokenizer: CharTokenizer,
        block_size: int,
    ) -> None:
        self.examples = list(examples)
        self.tokenizer = tokenizer
        self.block_size = block_size

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        example = self.examples[index]
        prompt_ids = self.tokenizer.encode_prompt(example.prompt)
        sequence = [*prompt_ids, *self.tokenizer.encode_response(example.response)]

        if len(sequence) > self.block_size:
            raise ValueError(
                f"example at index {index} has length {len(sequence)}, "
                f"which exceeds block_size={self.block_size}: {example.prompt!r}"
            )

        x = torch.tensor(sequence[:-1], dtype=torch.long)
        targets = torch.tensor(sequence[1:], dtype=torch.long)
        # The model may read the prompt, but it is only trained to predict the
        # assistant response and the end-of-sequence token.
        targets[: len(prompt_ids) - 1] = -100
        return x, targets


def collate_batch(
    batch: Sequence[tuple[torch.Tensor, torch.Tensor]],
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_length = max(x.numel() for x, _ in batch)
    batch_size = len(batch)
    x_batch = torch.full((batch_size, max_length), pad_id, dtype=torch.long)
    y_batch = torch.full((batch_size, max_length), -100, dtype=torch.long)

    for row, (x, targets) in enumerate(batch):
        length = x.numel()
        x_batch[row, :length] = x
        y_batch[row, :length] = targets

    return x_batch, y_batch
