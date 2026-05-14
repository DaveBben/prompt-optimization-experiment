# Prompt Optimization Changes Everything

Demo code for the YouTube video **["Prompt Optimization Changes Everything"](https://youtu.be/gKts3gteyqE)**.

## The Experiment

A recent paper from SAP and Stanford, [*Optimization before Evaluation: Evaluation with Unoptimised Prompts Can be Misleading*](https://arxiv.org/abs/2604.27637), found that evaluating LLMs with a single fixed prompt is misleading. The prompt you write naturally "vibes" better with some models than others, so the benchmark is partly measuring prompt-model fit rather than model capability.

This repo reproduces that finding with a concrete example:

1. **Same prompt, two models** -- Gemma 3 4B and Ministral 8B are evaluated on intent classification (27 classes from the [Bitext customer support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)) using the same hand-written prompt. Result: both models score about the same, with Gemma slightly ahead.

2. **Optimize the prompt for Ministral** -- DSPy's MIPROv2 optimizer generates an optimized prompt (instructions + few-shot demos) tailored to Ministral.

3. **Re-run both models with the optimized prompt** -- Ministral pulls ahead by a wide margin. Gemma gets *worse*.

The takeaway: you can't fairly compare models until each one is running its own optimized prompt. Otherwise you're just testing which model happens to mesh with the prompt you wrote.

> This code is experimental demo code for the video and is not meant for production use.

## Setup

Tested on an M4 Mac Pro (64GB) using [llama.cpp](https://github.com/ggerganov/llama.cpp). Start each model in its own terminal:

```bash
# Gemma 3 4B on port 8082
llama-server -hf unsloth/gemma-3-4b-it-GGUF:Q8_0 --port 8082 -ngl 999 \
  --flash-attn on -c 32768 -ctk q8_0 -ctv q8_0 -ub 2048 -b 2048 \
  --jinja --host 0.0.0.0

# Ministral 8B on port 8083
llama-server -hf mistralai/Ministral-3-8B-Instruct-2512-GGUF:Q8_0 --port 8083 -ngl 999 \
  --flash-attn on -c 32768 -ctk q8_0 -ctv q8_0 -ub 2048 -b 2048 \
  --jinja --host 0.0.0.0 --temp 0.1
```

Then install dependencies:

```bash
uv sync
```

## Usage

### Step 1 -- Baseline (same prompt for both models)

In `__main__.py`, make sure `eval_model` calls `build_messages` (the hand-written prompt), then run:

```bash
uv run prompt-optimization            # 270 samples default
uv run prompt-optimization --n 200    # fewer samples
uv run prompt-optimization --seed 7   # different random split
```

### Step 2 -- Optimize the prompt for Ministral

```bash
uv run prompt-optimize-dspy
```

This runs MIPROv2 and saves the optimized prompt to `optimized_classifier.json`.

### Step 3 -- Re-run with the optimized prompt

In `__main__.py`, switch `eval_model` to call `build_messages_optimized` (which loads from `optimized_classifier.json`), then re-run:

```bash
uv run prompt-optimization
```

Compare the results from Step 1 and Step 3 to see how prompt optimization changes the ranking.
