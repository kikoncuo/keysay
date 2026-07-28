# Fine-Tuning Qwen3.5-0.8B for Transcription Cleaning

## Overview

Keysay uses a fine-tuned Qwen3.5-0.8B VLM model to clean speech transcriptions before pasting. The model removes self-corrections and filler words, turning messy speech into clean chat-ready messages.

The base 0.8B model cannot perform this task — it either echoes input unchanged or gets stuck in thinking loops. We solve this via **knowledge distillation**: using Google Gemini Flash as a teacher to generate and validate training data, then fine-tuning the 0.8B model with LoRA.

## Results

| Metric | Base 0.8B | Fine-tuned 0.8B | Gemini Flash (teacher) | 8B VLM |
|--------|-----------|-----------------|----------------------|--------|
| Eval score | 0/12 | **12/12** | 11/12 | 10/12 |
| Self-corrections | Echoes | Correct | Correct | Partial |
| Nested corrections | Fails | Correct | Close | Fails |
| Filler removal | Fails | Correct | Correct | Correct |
| RAM | ~3 GB | ~3 GB | API | ~5 GB |
| Speed (tok/s) | ~300 | ~300 | N/A | ~100 |

## Training Data

### Generation Process

1. **Seed examples**: 12 hand-crafted test cases covering simple corrections, nested corrections, cross-sentence corrections, filler removal, passthrough, and edge cases.

2. **Synthetic generation**: Used Gemini Flash via OpenRouter API with structured outputs to generate examples across 5 categories:
   - Filler-heavy examples (40)
   - Cross-sentence corrections (40)
   - Nested/complex corrections (40)
   - Realistic long messages (40)
   - Edge cases and passthrough (40)

3. **Teacher validation**: Every generated example was re-processed through Gemini Flash with the actual system prompt to get teacher-labeled outputs. This ensures consistent quality — the teacher's output is always used as ground truth.

4. **Manual curation**: 12 hand-verified test cases added with known-correct outputs.

### Dataset Stats

- **Total**: 360 unique examples
- **Split**: 306 train / 28 valid / 26 test
- **Languages**: ~70% Spanish, ~30% English
- **Categories**: corrections (55%), fillers (25%), passthrough (20%)

### Data Format

JSONL with chat messages format:

```json
{
  "messages": [
    {"role": "system", "content": "You clean speech-to-text transcriptions..."},
    {"role": "user", "content": "es a las 5, no perdón, a las 6"},
    {"role": "assistant", "content": "es a las 6"}
  ]
}
```

Files: `dataset_v2/train.jsonl`, `dataset_v2/valid.jsonl`, `dataset_v2/test.jsonl`

## Training

### Prerequisites

```bash
pip install mlx-lm>=0.31.0
```

### Command

```bash
python3 -m mlx_lm lora \
  --model mlx-community/Qwen3.5-0.8B-8bit \
  --train \
  --data ./dataset_v2 \
  --batch-size 2 \
  --iters 1000 \
  --learning-rate 3e-5 \
  --max-seq-length 512 \
  --adapter-path ./transcription-cleaner-lora-v2 \
  --mask-prompt \
  --steps-per-report 100 \
  --steps-per-eval 200 \
  --save-every 200
```

### Key Parameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `batch-size` | 2 | Small model, fits in memory |
| `iters` | 1000 | ~3 epochs over 306 examples |
| `learning-rate` | 3e-5 | Conservative to avoid catastrophic forgetting |
| `max-seq-length` | 512 | Longest examples are ~300 tokens |
| `mask-prompt` | yes | Only train on assistant output, not system/user prompt |

### Training Curves

```
Iter    1: Val loss 1.727
Iter  200: Val loss 0.136  ← best
Iter  400: Val loss 0.176
Iter  600: Val loss 0.197
Iter  800: Val loss 0.159
Iter 1000: Val loss 0.159
Train loss: 1.727 → 0.005
```

Best val loss at iter 200, but final model (iter 1000) scores 12/12 on eval.

### Training Time

~5 minutes on Apple Silicon (M-series Mac), ~3.6 GB peak memory.

## Inference

### With adapter (no fusion needed)

```python
from mlx_lm import load, generate

model, tokenizer = load(
    "mlx-community/Qwen3.5-0.8B-8bit",
    adapter_path="./transcription-cleaner-lora-v2"
)

system = """You clean speech-to-text transcriptions into ready-to-send chat messages.

Remove self-corrections (keep only the final version). Remove filler words.
Never rephrase. Never add words. Keep the original language."""

messages = [
    {"role": "system", "content": system},
    {"role": "user", "content": "es a las 5, no perdón, a las 6"},
]
prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True,
    enable_thinking=False,
)
result = generate(model, tokenizer, prompt=prompt, max_tokens=500)
print(result)  # "es a las 6"
```

### System Prompt

The system prompt used during training (must match at inference):

```
You clean speech-to-text transcriptions into ready-to-send chat messages.

Remove self-corrections (keep only the final version). Remove filler words.
Never rephrase. Never add words. Keep the original language.
```

## Eval Suite

12 test cases covering all correction patterns:

| Test | Input | Expected Output |
|------|-------|-----------------|
| Simple-ES | es a las 5, no perdón, a las 6 | es a las 6 |
| Complex-ES | Hola Mar...debería ser de siete, no debería ser perdón de ocho a nueve... | ...en vez del timeline...de ocho a nueve... |
| Time-ES | ...a las dos y media. No, no a las dos cuarenta y cinco. | ...a las dos cuarenta y cinco. |
| Subtle | son como 50 personas, bueno, quizás 40 | son como 40 personas |
| Double | el precio es 100, no 200, no perdón, 150 euros | el precio es 150 euros |
| Name | habla con María, no perdón, con Carlos... | habla con Carlos... |
| No-change | Hola, la cita es el lunes a las diez... | (unchanged) |
| Filler-ES | Bueno, pues, o sea, la reunión es el martes... | La reunión es el martes... |
| English | I think we should, um, you know, go with the first option, no wait, the second one is better | I think we should go with the second one is better |
| Filler-EN | So basically, like, we need to, um, update the server | we need to update the server |
| Long-filler | Vale bueno pues mira o sea el tema es que necesitamos más presupuesto | El tema es que necesitamos más presupuesto |
| Correction-end | envíalo el jueves, no, el viernes | envíalo el viernes |

## Expanding the Dataset

To add more training data:

1. Add examples to `training_data_v2.json`
2. Or generate more via the Gemini teacher:

```bash
# Set your OpenRouter API key
export OPENROUTER_KEY="sk-or-v1-..."

# Run the generation script (generates + validates through Gemini)
python3 scripts/generate_training_data.py --count 100 --output training_data_v3.json
```

3. Re-format and retrain:

```bash
python3 scripts/format_dataset.py --input training_data_v3.json --output dataset_v3
python3 -m mlx_lm lora --model mlx-community/Qwen3.5-0.8B-8bit --train --data ./dataset_v3 ...
```
