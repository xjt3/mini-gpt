from __future__ import annotations

import argparse
import sys
from dataclasses import replace

from .config import TrainConfig
from .data import load_examples
from .inference import choose_device, generate_response, load_checkpoint
from .train import train


def configure_output() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and use a tiny decoder-only Transformer from scratch."
    )
    subparsers = parser.add_subparsers(dest="command")

    train_parser = subparsers.add_parser(
        "train", help="Train the model from randomly initialized weights."
    )
    train_parser.add_argument("--train-file", default="data/train.jsonl")
    train_parser.add_argument("--val-file", default="data/val.jsonl")
    train_parser.add_argument("--output-dir", default="artifacts")
    train_parser.add_argument("--steps", type=int, default=800)
    train_parser.add_argument("--batch-size", type=int, default=16)
    train_parser.add_argument("--eval-interval", type=int, default=50)
    train_parser.add_argument("--learning-rate", type=float, default=3e-3)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--device", default="auto")

    chat_parser = subparsers.add_parser(
        "chat", help="Generate an answer with a trained checkpoint."
    )
    chat_parser.add_argument("--checkpoint", default="artifacts/hello_world.pt")
    chat_parser.add_argument("--prompt", help="Prompt to send to the model.")
    chat_parser.add_argument("--max-new-tokens", type=int, default=24)
    chat_parser.add_argument("--temperature", type=float, default=0.0)
    chat_parser.add_argument("--top-k", type=int)
    chat_parser.add_argument("--device", default="auto")

    eval_parser = subparsers.add_parser(
        "eval", help="Evaluate a checkpoint on the validation file."
    )
    eval_parser.add_argument("--checkpoint", default="artifacts/hello_world.pt")
    eval_parser.add_argument("--val-file", default="data/val.jsonl")
    eval_parser.add_argument("--device", default="auto")

    return parser


def run_train(args: argparse.Namespace) -> None:
    default = TrainConfig()
    config = replace(
        default,
        seed=args.seed,
        batch_size=args.batch_size,
        max_steps=args.steps,
        eval_interval=args.eval_interval,
        learning_rate=args.learning_rate,
        min_learning_rate=min(default.min_learning_rate, args.learning_rate),
        warmup_steps=min(default.warmup_steps, max(1, args.steps // 10)),
    )
    train(
        train_path=args.train_file,
        val_path=args.val_file,
        output_dir=args.output_dir,
        train_config=config,
        device_name=args.device,
    )


def run_chat(args: argparse.Namespace) -> None:
    device = choose_device(args.device)
    model, tokenizer, checkpoint = load_checkpoint(args.checkpoint, device)
    print(
        f"loaded step {checkpoint['step']} with validation loss "
        f"{float(checkpoint['val_loss']):.4f} on {device}"
    )

    def answer(prompt: str) -> str:
        return generate_response(
            model,
            tokenizer,
            prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )

    if args.prompt is not None:
        print(answer(args.prompt))
        return

    print("Enter a prompt. Type 'exit' or press Ctrl+C to quit.")
    while True:
        try:
            prompt = input("you> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if prompt.strip().lower() in {"exit", "quit"}:
            break
        print(f"model> {answer(prompt)}")


def run_eval(args: argparse.Namespace) -> None:
    device = choose_device(args.device)
    model, tokenizer, checkpoint = load_checkpoint(args.checkpoint, device)
    examples = load_examples(args.val_file)
    correct = 0
    for example in examples:
        prediction = generate_response(model, tokenizer, example.prompt)
        exact = prediction == example.response
        correct += int(exact)
        print(
            f"[{'OK' if exact else 'FAIL'}] {example.prompt!r} -> {prediction!r}"
        )
    print(
        f"exact match: {correct}/{len(examples)} | "
        f"step={checkpoint['step']} | "
        f"loss={float(checkpoint['val_loss']):.4f}"
    )


def main(argv: list[str] | None = None) -> None:
    configure_output()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return

    if args.command == "train":
        run_train(args)
    elif args.command == "chat":
        run_chat(args)
    elif args.command == "eval":
        run_eval(args)
    else:
        raise ValueError(f"unknown command: {args.command}")
