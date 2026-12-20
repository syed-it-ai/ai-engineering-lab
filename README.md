# AI Engineering Lab

A hands-on program for learning AI engineering by building: train a small language model from scratch, look inside it, fine-tune it for medicine, train it with reinforcement learning, see what that changed inside, extend it beyond text, put agents on top, and evaluate all of it. Every experiment is real, runs on free infrastructure, and ends up committed here.

**Start with [SETUP.md](SETUP.md).** Then work through the modules in order.

## How every experiment works

1. **Predict.** Write what you expect before running anything.
2. **Change one thing and measure.** Training-level changes: fine-tune it, reward it, cut a piece out of it. Not sampling knobs.
3. **Meet the concept.** The math arrives as the explanation for what you just saw, never as a prerequisite.
4. **Explain it simply.** One paragraph a smart non-engineer would follow. If you can't write it, the module isn't done.

The [AI Concept Atlas](atlas/AI_Concept_Atlas.pdf) covers 320 concepts from 1943 to today, each tagged with the module where you'll meet it.

## Modules

| | Module | What you build | Status |
|---|---|---|---|
| M0 | [Infrastructure](modules/m0_infra/) | Browser-only setup, and why AI runs on GPUs | in progress |
| M1 | [Train from scratch](modules/m1_from_scratch/) | A small GPT with nanochat: tokenizer, pretraining, SFT, RL | not started |
| M2 | [Look inside](modules/m2_inside/) | Switch off attention heads in GPT-2 and see what breaks | not started |
| M3 | [Fine-tune for medicine](modules/m3_finetune/) | LoRA and DoRA on MedMCQA, measured on held-out questions | not started |
| M4 | [Reinforcement learning](modules/m4_rl/) | GRPO with verifiable medical rewards, including reward hacking | not started |
| M5 | [What changed inside](modules/m5_interp/) | Sparse autoencoders and the circuit tracer on your models | not started |
| M6 | [Beyond text](modules/m6_multimodal/) | Vision, audio and video models on the same theme | not started |
| M7 | [Agents](modules/m7_agents/) | One medical agent built with Anthropic's and OpenAI's patterns | not started |
| M8 | [Evaluation](modules/m8_eval/) | One harness that scores every model you built | not started |

## The daily loop

Nothing lives on your laptop; any browser on any machine continues where you left off.

1. Write code in **Codespaces** (CPU, full VS Code in the browser).
2. Push to **GitHub**.
3. Train on a free **Kaggle** GPU, cloning this repo inside the notebook.
4. Save models to **Hugging Face**; Kaggle sessions are wiped when they end.
5. Commit results back to **GitHub**, where they stay.

## Layout

```
lab/          shared helpers: platform detection, secrets, results, Hugging Face, git sync
modules/      one folder per module, each with its own README, code and notebooks
results/      every experiment's output as JSON (with its full environment), plus charts
atlas/        the Concept Atlas PDF and the source that builds it
tests/        offline tests: python -m unittest discover tests
```

## Rules

- Tokens live only in platform secret stores, never in code, notebooks or chat. If one leaks, revoke it.
- Every result is a committed file that records where and how it ran.
- Medical models built here are learning artifacts, never for real clinical decisions.

## Rebuilding the atlas

```bash
python atlas/diagrams2.py   # renders the 60 diagrams
python atlas/build.py       # builds atlas/AI_Concept_Atlas.pdf
```
