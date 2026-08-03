# CLAUDE.md

## Git workflow

Never commit directly to `main`. All changes go through pull requests:

1. Create a feature branch from `main`
2. Make changes and commit to the branch
3. Push the branch and create a PR via `gh pr create`
4. Merge the PR via `gh pr merge --merge`

```bash
# Example workflow
git checkout main && git pull
git checkout -b fix/description
# ... make changes ...
git add <files> && git commit -m "description"
git push -u origin fix/description
gh pr create --base main --title "description" --body "summary"
gh pr merge --merge
```

## Project structure

- `keysay/` — Main app code (PyQt6 UI, ASR, VLM, hotkey, paste)
- `scripts/` — Training, data generation, benchmarking, and build scripts
- `vlm_training/` — Training data, adapters, and results (not in git)
- `dist/` — Built app bundle (not in git)

## Running and building

```bash
python -m keysay            # Run from source
bash scripts/build_app.sh   # Build .app bundle → dist/keysay.app
bash scripts/create_dmg.sh  # Create DMG installer → dist/keysay-installer.dmg
open dist/keysay.app        # Launch the built app
```

After any UI or code change, rebuild and test the app before pushing:

```bash
pkill -9 keysay                                  # see below — do not skip
rm -rf dist build && bash scripts/build_app.sh && open dist/keysay.app
```

**Kill the running instance first.** Only one keysay may run at a time
(`keysay/single_instance.py` — two hotkey listeners is what pasted every
dictation twice). `open dist/keysay.app` while a copy is running does not
launch the new build: the new process is refused the lock, brings the OLD one
to the front and exits, and the only evidence is one `duplicate launch refused`
line in `~/Library/Application Support/keysay/debug.log`. You would then be
testing the previous binary while believing otherwise.

Use `pkill -9`, not `kill`: a packaged keysay relaunches itself on SIGTERM
whenever a permission change is plausible (`keysay/relaunch.py`), and after a
rebuild it always is, because the new code signature invalidates the
Accessibility grant. `KEYSAY_ALLOW_MULTIPLE=1` deliberately runs a second copy
instead — for testing the lock, not for daily use.

## Releasing

```bash
# 1. Build from clean state
rm -rf dist build && bash scripts/build_app.sh

# 2. Create DMG and zip
bash scripts/create_dmg.sh
cd dist && zip -r keysay-macos-arm64.zip keysay.app && cd ..

# 3. Create GitHub release (bump version)
gh release create vX.Y.Z \
  --title "vX.Y.Z" \
  --notes "changelog here" \
  dist/keysay-installer.dmg \
  dist/keysay-macos-arm64.zip

# 4. Optionally copy to /Applications
cp -R dist/keysay.app /Applications/
```

## Key files

- `keysay/app.py` — Main orchestrator (hotkey → record → transcribe → paste)
- `keysay/llm/context_extractor.py` — VLM screen context extraction
- `keysay/llm/corrector.py` — Transcription correction
- `keysay/llm/_patches.py` — Transformers 5.x compatibility patches (must be imported before any model loading)
- `keysay/config.py` — Settings model and defaults

## Models

- **ASR:** Qwen3-ASR via `mlx-qwen3-asr` (MLX)
- **VLM:** Qwen3.5 via `mlx-vlm` (MLX). Uses base models, not instruct. 0.8B loops in thinking, 2B without thinking works best.
- **Correction:** two fine-tunes, selected per preset by `presets.preset_model()`
  - `Enriqueag26/keysay-transcription-cleaner-0.8B-v2` — deletion-only, default
  - `Enriqueag26/keysay-concise-0.8B` — rewrites rambling into a short message
  They cannot share weights: the corrector cannot rewrite, and the concise model
  does not honour the deletion-only contract. See `docs/corrector-report.md`.

## Training

- Text correction: `mlx_lm` LoRA, 5 min on Apple Silicon
- VLM context extraction: `transformers` + PEFT on MPS (not mlx-vlm — its LoRA breaks Qwen3.5's DeltaRNN)
- Data generation uses OpenRouter API (Gemini Flash). Key in `.env` as `OPENROUTER_KEY`

## Known constraints

- Don't use Shift keys as hotkey — causes double paste due to text selection interference
- `_patches.py` must be applied before importing any mlx-vlm or transformers model loading code
- mlx-vlm LoRA on Qwen3.5 corrupts generation (3 bugs filed: images discarded, wrong alpha scaling, DeltaRNN gate instability). Use PEFT instead.
- `mlx_lm lora --mask-prompt` corrupts MiniCPM5 generation: training reports an
  excellent val loss (0.012, better than Qwen's 0.050) while output is pure token
  soup. Drop the flag for non-Qwen models. A suspiciously LOW loss is the warning
  sign. Always generate 2-3 samples from a new adapter before trusting a loss curve.
- `enable_thinking=False` is Qwen-specific. Hardcoding it silently produces
  out-of-distribution prompts for other model families.

## Corrector data quality

Training labels must be **deletion-only**: the cleaned output has to be
obtainable from the raw input by deleting words. This is what the corrector's
system prompt promises ("Never rephrase. Never add words."), so a label that
reorders or introduces words trains against the instruction.

```bash
python3 scripts/audit_dataset.py dataset_v4/*.jsonl   # exits non-zero on violation
python3 scripts/eval_gate.py dataset_v4/*.jsonl       # gate recall must stay ~100%
python3 scripts/test_corrector_rules.py               # invariant + gate unit tests
python3 scripts/eval_corrector.py --model <id> [--adapter <dir>] --label <name>
python3 scripts/compare_runs.py                       # table across runs
```

`scripts/generate_training_data.py` enforces the invariant on the Gemini
teacher's output (one corrective retry, then drop the pair). Without it the
teacher paraphrases.

### Measurement caveats

- `dataset_v4/test.jsonl` has only 26 examples: 95% CI on exact match is ~29
  points wide. Differences under ~20pp are not resolvable. Do not read small
  deltas as improvement.
- Never benchmark latency while a training run is active — GPU contention
  changed identical measurements by 2x during this work.
- Corrector latency is ~185 ms, of which ~99 ms is a fixed per-call floor,
  ~12 ms prefill, ~36 ms decode (332 tok/s). Prompt caching has a 3 ms ceiling;
  the model is not the bottleneck.
