"""Optimize intent classification using DSPy MIPROv2."""

import argparse
import random
import re
import sys
from typing import Any, Literal, cast

import dspy  # type: ignore[import-untyped]
from datasets import Dataset, load_dataset  # type: ignore[import-untyped]
from dspy.teleprompt import MIPROv2  # type: ignore[import-untyped]

INTENT_TYPE = Literal[
    "cancel_order", "change_order", "change_shipping_address",
    "check_cancellation_fee", "check_invoice", "check_payment_methods",
    "check_refund_policy", "complaint", "contact_customer_service",
    "contact_human_agent", "create_account", "delete_account",
    "delivery_options", "delivery_period", "edit_account",
    "get_invoice", "get_refund", "newsletter_subscription",
    "payment_issue", "place_order", "recover_password",
    "registration_problems", "review", "set_up_shipping_address",
    "switch_account", "track_order", "track_refund",
]


class IntentClassifier(dspy.Signature):
    """Classify a customer support message into one of the predefined intents."""

    message: str = dspy.InputField(desc="customer support message")
    intent: INTENT_TYPE = dspy.OutputField(desc="the intent label")


def fill_placeholders(text: str) -> str:
    return re.sub(r"\{\{.*?\}\}", lambda _: str(random.randint(10000, 99999)), text)


def load_examples(ds: Dataset, n: int, seed: int) -> list[dspy.Example]:
    samples = ds.shuffle(seed=seed).select(range(n))
    examples = []
    for row in samples:
        record = cast(dict[str, Any], row)
        examples.append(dspy.Example(
            message=fill_placeholders(record["instruction"]),
            intent=record["intent"].strip().lower(),
        ).with_inputs("message"))
    return examples


def metric(example: dspy.Example, prediction: dspy.Prediction, trace: object = None) -> bool:
    return prediction.intent.strip().lower() == example.intent.strip().lower()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-n", type=int, default=50, help="Training samples")
    parser.add_argument("--eval-n", type=int, default=100, help="Evaluation samples")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--auto", default="light", choices=["light", "medium", "heavy"],
                        help="MIPROv2 optimization level")
    parser.add_argument("--forward-model",
                        default="mistralai/Ministral-3-8B-Instruct-2512-GGUF:Q8_0",
                        help="Forward model name")
    parser.add_argument("--forward-url", default="http://localhost:8083/v1",
                        help="API base URL for forward model")
    parser.add_argument("--optimizer-model", default="gpt-oss-20b",
                        help="Optimizer model name")
    parser.add_argument("--optimizer-url", default="http://ai-server.local:8080/v1",
                        help="API base URL for optimizer model")
    args = parser.parse_args()

    random.seed(args.seed)

    # Configure LMs
    forward_lm = dspy.LM(
        f"openai/{args.forward_model}",
        api_base=args.forward_url,
        api_key="unused",
    )
    optimizer_lm = dspy.LM(
        f"openai/{args.optimizer_model}",
        api_base=args.optimizer_url,
        api_key="unused",
    )
    dspy.configure(lm=forward_lm)

    # Load dataset
    print("Loading dataset...", file=sys.stderr)
    ds: Dataset = load_dataset(
        "bitext/Bitext-customer-support-llm-chatbot-training-dataset",
        split="train",
    )
    intents = sorted(set(ds["intent"]))
    print(f"{len(ds)} samples, {len(intents)} intents", file=sys.stderr)

    # Build train/eval splits
    trainset = load_examples(ds, args.train_n, args.seed)
    evalset = load_examples(ds, args.eval_n, args.seed + 1)

    # Baseline
    classifier = dspy.Predict(IntentClassifier)
    correct = sum(metric(ex, classifier(message=ex.message)) for ex in evalset)
    print(f"\nBefore: {correct}/{len(evalset)} ({correct / len(evalset):.1%})", file=sys.stderr)

    # Optimize
    optimizer = MIPROv2(metric=metric, auto=args.auto, prompt_model=optimizer_lm)
    optimized = optimizer.compile(classifier, trainset=trainset, valset=evalset)

    # Evaluate optimized
    correct = sum(metric(ex, optimized(message=ex.message)) for ex in evalset)
    print(f"After:  {correct}/{len(evalset)} ({correct / len(evalset):.1%})", file=sys.stderr)

    # Save
    optimized.save("optimized_classifier.json")
    print("\nSaved to optimized_classifier.json")


if __name__ == "__main__":
    main()
