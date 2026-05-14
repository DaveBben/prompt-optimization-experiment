"""Compare local LLMs on intent classification."""

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, cast

from datasets import Dataset, load_dataset  # type: ignore[import-untyped]
from openai import OpenAI

MODELS = [
    {"name": "unsloth/gemma-3-4b-it-GGUF:Q8_0", "base_url": "http://localhost:8082/v1"},
    {"name": "mistralai/Ministral-3-8B-Instruct-2512-GGUF:Q8_0", "base_url": "http://localhost:8083/v1"},
]


def build_messages(intents: list[str], instruction: str) -> list[dict[str, str]]:
    system = (
        "You are an intent classifier for customer support messages. "
        "Classify the user's message into exactly one of these intents:\n\n"
        + "\n".join(f"- {i}" for i in intents)
        + "\n\nRespond with ONLY the intent label, nothing else."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": instruction},
    ]


def build_messages_optimized(
    intents: list[str], instruction: str, optimized_path: str = "optimized_classifier.json"
) -> list[dict[str, str]]:
    with Path(optimized_path).open() as f:
        opt = json.load(f)

    system = opt["signature"]["instructions"] + "\n\n"
    system += "Valid intents:\n" + "\n".join(f"- {i}" for i in intents)
    system += "\n\nRespond with ONLY the intent label, nothing else."

    messages: list[dict[str, str]] = [{"role": "system", "content": system}]
    for demo in opt["demos"]:
        messages.append({"role": "user", "content": demo["message"]})
        messages.append({"role": "assistant", "content": demo["intent"]})
    messages.append({"role": "user", "content": instruction})
    return messages


def fill_placeholders(text: str) -> str:
    return re.sub(r"\{\{.*?\}\}", "12345", text)


def extract_intent(response: str, intents: list[str]) -> str:
    cleaned = response.strip().lower()
    if cleaned in intents:
        return cleaned
    for intent in sorted(intents, key=len, reverse=True):
        if intent in cleaned:
            return intent
    return cleaned


def eval_model(
    client: OpenAI,
    model_name: str,
    prepared: list[dict[str, str]],
    intents: list[str],
) -> list[dict[str, str]]:
    print(f"\n{'=' * 60}", file=sys.stderr)
    print(f"Model: {model_name}", file=sys.stderr)
    print(f"{'=' * 60}", file=sys.stderr)

    n = len(prepared)
    predictions: list[dict[str, str]] = []

    for i, sample in enumerate(prepared):
        instruction = sample["instruction"]
        expected = sample["expected"]

        print(f"[{i + 1}/{n}] {instruction[:80]}...", file=sys.stderr)

        resp = client.chat.completions.create(
            model=model_name,
            messages=build_messages_optimized(intents, instruction),
        )
        generated = resp.choices[0].message.content or ""

        print(f"  raw: {generated[:120]}", file=sys.stderr)
        predicted = extract_intent(generated, intents)

        predictions.append(
            {"instruction": instruction, "expected": expected, "predicted": predicted}
        )

    return predictions


def print_results(results: dict[str, list[dict[str, str]]]) -> None:
    print(f"\n{'=' * 60}")
    print("Results")
    print(f"{'=' * 60}")
    for model_name, preds in results.items():
        correct = sum(1 for p in preds if p["predicted"] == p["expected"])
        total = len(preds)
        accuracy = correct / total if total else 0
        print(f"  {model_name}: {correct}/{total} ({accuracy:.1%})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--n", type=int, default=270, help="Number of samples to evaluate"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    random.seed(args.seed)

    print("Loading dataset...", file=sys.stderr)
    ds: Dataset = load_dataset(
        "bitext/Bitext-customer-support-llm-chatbot-training-dataset",
        split="train",
    )

    intents = sorted({i.strip().lower() for i in ds["intent"]})

    # Stratified sampling: equal samples per intent, then shuffle
    per_intent = max(1, args.n // len(intents))
    stratified_indices: list[int] = []
    for intent in intents:
        intent_indices = [
            i for i, row in enumerate(ds)
            if cast(dict[str, Any], row)["intent"].strip().lower() == intent
        ]
        random.shuffle(intent_indices)
        stratified_indices.extend(intent_indices[:per_intent])
    random.shuffle(stratified_indices)
    samples = ds.select(stratified_indices)
    print(f"Stratified: {len(samples)} samples ({per_intent} per intent)", file=sys.stderr)

    # Pre-fill placeholders once so both models see identical inputs
    prepared: list[dict[str, str]] = []
    for row in samples:
        record = cast(dict[str, Any], row)
        prepared.append({
            "instruction": fill_placeholders(record["instruction"]),
            "expected": record["intent"].strip().lower(),
        })

    results = {}
    for model in MODELS:
        client = OpenAI(base_url=model["base_url"], api_key="unused")
        results[model["name"]] = eval_model(client, model["name"], prepared, intents)

    print_results(results)


if __name__ == "__main__":
    main()
