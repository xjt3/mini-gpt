from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from mini_gpt.config import ModelConfig
from mini_gpt.data import Example, InstructionDataset, collate_batch
from mini_gpt.model import MiniGPT
from mini_gpt.tokenizer import CharTokenizer


class TokenizerTests(unittest.TestCase):
    def test_known_and_unknown_characters(self) -> None:
        tokenizer = CharTokenizer.from_texts(["abc", "hello world"])
        self.assertEqual(tokenizer.decode(tokenizer.encode_text("abc")), "abc")
        unknown_id = tokenizer.encode_text("z")[0]
        self.assertEqual(unknown_id, tokenizer.unk_id)
        self.assertEqual(
            tokenizer.decode(tokenizer.encode_prompt("abc")),
            "abc",
        )

    def test_serialization_round_trip(self) -> None:
        tokenizer = CharTokenizer.from_texts(["你好", "hello world"])
        restored = CharTokenizer.from_dict(tokenizer.to_dict())
        self.assertEqual(restored, tokenizer)


class DatasetTests(unittest.TestCase):
    def test_prompt_targets_are_masked(self) -> None:
        tokenizer = CharTokenizer.from_texts(["你好", "hello world"])
        dataset = InstructionDataset(
            [Example(prompt="你好", response="hello world")],
            tokenizer,
            block_size=32,
        )
        x, targets = dataset[0]
        prompt_length = len(tokenizer.encode_prompt("你好"))
        self.assertTrue(torch.all(targets[: prompt_length - 1] == -100))
        self.assertNotEqual(int(targets[prompt_length - 1]), -100)

    def test_batch_collation_pads_targets(self) -> None:
        tokenizer = CharTokenizer.from_texts(["hi", "hello world"])
        dataset = InstructionDataset(
            [
                Example(prompt="hi", response="hello world"),
                Example(prompt="a longer prompt", response="hello world"),
            ],
            tokenizer,
            block_size=64,
        )
        x_batch, y_batch = collate_batch([dataset[0], dataset[1]], tokenizer.pad_id)
        self.assertEqual(x_batch.shape, y_batch.shape)
        self.assertTrue(torch.all(x_batch[0, x_batch.shape[1] - 1] == tokenizer.pad_id))


class ModelTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.config = ModelConfig(
            vocab_size=40,
            block_size=16,
            n_layer=2,
            n_head=2,
            n_embd=32,
        )

    def test_forward_and_loss(self) -> None:
        model = MiniGPT(self.config)
        x = torch.randint(0, self.config.vocab_size, (2, 12))
        targets = torch.randint(0, self.config.vocab_size, (2, 12))
        logits, loss = model(x, targets)
        self.assertEqual(tuple(logits.shape), (2, 12, 40))
        self.assertIsNotNone(loss)
        self.assertTrue(torch.isfinite(loss).item())

    def test_future_tokens_do_not_change_past_logits(self) -> None:
        model = MiniGPT(self.config)
        model.eval()
        x = torch.randint(0, self.config.vocab_size, (1, 12))
        with torch.no_grad():
            full_logits, _ = model(x)
            prefix_logits, _ = model(x[:, :6])
        self.assertTrue(
            torch.allclose(full_logits[:, :6], prefix_logits, atol=1e-6)
        )

    def test_generation_extends_sequence(self) -> None:
        model = MiniGPT(self.config)
        x = torch.zeros((1, 3), dtype=torch.long)
        output = model.generate(x, max_new_tokens=5)
        self.assertEqual(tuple(output.shape), (1, 8))


if __name__ == "__main__":
    unittest.main()
