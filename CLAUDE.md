# CLAUDE.md

## Project Overview

Demo code for a YouTube video showing that LLM evaluations with a single fixed prompt are misleading. Compares Gemma 3 4B vs Ministral 8B on intent classification (Bitext customer support dataset), then uses DSPy MIPROv2 to optimize the prompt for Ministral and re-runs. Based on the paper "Optimization before Evaluation" (SAP/Stanford).

## Run

```bash
uv sync
uv run prompt-optimization           # 270 samples default
uv run prompt-optimization --n 200   # fewer samples
uv run prompt-optimization --seed 7  # different split
uv run prompt-optimize-dspy          # optimize prompt for Ministral
```
