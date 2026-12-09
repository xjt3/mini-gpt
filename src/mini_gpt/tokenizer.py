from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


SPECIAL_TOKENS = ("<pad>", "<unk>", "<bos>", "<eos>", "<user>", "<assistant>")


@dataclass(frozen=True)
class CharTokenizer:
    """A small character-level tokenizer with a fixed set of control tokens.

    Unknown characters are mapped to ``<unk>``. The prompt is wrapped with
    structural tokens so the model can distinguish the user text from the
    assistant response without relying on English punctuation.
    """

    chars: tuple[str, ...]
    special_tokens: tuple[str, ...] = SPECIAL_TOKENS

    def __post_init__(self) -> None:
        if len(set(self.special_tokens)) != len(self.special_tokens):
            raise ValueError("special tokens must be unique")
        if set(self.chars) & set(self.special_tokens):
            raise ValueError("chars cannot overlap with special tokens")
        overlap = set(self.chars) & set(SPECIAL_TOKENS)
        if overlap:
            raise ValueError(f"chars contain reserved token fragments: {sorted(overlap)}")

    @classmethod
    def from_texts(
        cls,
        texts: Iterable[str],
        extra_chars: str = "",
    ) -> "CharTokenizer":
        chars = set(extra_chars)
        for text in texts:
            chars.update(text)
        # Keep the vocabulary deterministic across machines and runs.
        return cls(chars=tuple(sorted(chars)))

    @property
    def itos(self) -> list[str]:
        return [*self.special_tokens, *self.chars]

    @property
    def stoi(self) -> dict[str, int]:
        return {token: index for index, token in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.special_tokens) + len(self.chars)

    @property
    def pad_id(self) -> int:
        return self.token_id("<pad>")

    @property
    def unk_id(self) -> int:
        return self.token_id("<unk>")

    @property
    def bos_id(self) -> int:
        return self.token_id("<bos>")

    @property
    def eos_id(self) -> int:
        return self.token_id("<eos>")

    @property
    def user_id(self) -> int:
        return self.token_id("<user>")

    @property
    def assistant_id(self) -> int:
        return self.token_id("<assistant>")

    def token_id(self, token: str) -> int:
        try:
            return self.stoi[token]
        except KeyError as exc:
            raise KeyError(f"unknown token: {token!r}") from exc

    def encode_text(self, text: str) -> list[int]:
        mapping = self.stoi
        unk = self.unk_id
        return [mapping.get(char, unk) for char in text]

    def encode_prompt(self, prompt: str) -> list[int]:
        return [self.bos_id, self.user_id, *self.encode_text(prompt), self.assistant_id]

    def encode_response(self, response: str) -> list[int]:
        return [*self.encode_text(response), self.eos_id]

    def encode_example(self, prompt: str, response: str) -> list[int]:
        return [*self.encode_prompt(prompt), *self.encode_response(response)]

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        special = set(self.special_tokens)
        pieces: list[str] = []
        for token_id in ids:
            if not 0 <= token_id < len(self):
                continue
            token = self.itos[token_id]
            if skip_special_tokens and token in special:
                continue
            pieces.append(token)
        return "".join(pieces)

    def to_dict(self) -> dict[str, object]:
        return {
            "chars": list(self.chars),
            "special_tokens": list(self.special_tokens),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "CharTokenizer":
        return cls(
            chars=tuple(str(char) for char in data["chars"]),
            special_tokens=tuple(str(token) for token in data["special_tokens"]),
        )
