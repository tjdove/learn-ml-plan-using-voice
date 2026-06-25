# learn-ml-plan-using-voice

A personal, hands-on plan for building real intuition about **how ML models are adapted and
customized** — using **voice** (text-to-speech voice cloning / fine-tuning of my own voice)
as the concrete vehicle.

The goal for this era of learning: **be able to confidently LoRA-fine-tune a model.**
Full from-scratch training is intentionally out of scope.

## The idea

Every customization technique sits on one axis — **how much of the model you actually change**:

```
   steer the INPUT                                  change the WEIGHTS
   <------------------------------------------------------------------------>
   Prompting   RAG   Soft-prompt  |  LoRA / PEFT   Full fine-tune  |  (Pretrain)
   (frozen)  (frozen)  (tiny add) |  (small add)    (everything)   |  out of scope
```

The honest answer to most "how do I customize a model?" questions is "less far right on this
axis than you think." The key insight the whole plan hangs on: **fine-tuning teaches behavior,
style, and form — not facts.** That's exactly why voice ("how I sound") is such a clean first
fine-tuning project: it's pure behavior, with no facts to leak.

## The two documents

This repo is built around two guidance docs in [`docs/`](docs/):

- **[`docs/01_model-adaptation-roadmap.md`](docs/01_model-adaptation-roadmap.md)** — the
  **concept map** ("what and why"). Puts every technique on the single axis above, explains
  what each is for, what it *can't* do, and when to reach for it.
- **[`docs/02_voice-finetuning-playbook.md`](docs/02_voice-finetuning-playbook.md)** — the
  **hands-on playbook** ("how"). Walks the ladder for real with my own voice: validate with a
  zero-shot clone → build a dataset from my video files → LoRA fine-tune the Qwen3-TTS base →
  evaluate against the baseline → serve. Each stage maps rung-by-rung to doc 1.

Read doc 1 first for the mental model, then work doc 2 as the execution guide.

## The progression

| Rung | Technique | What changes | Used for |
|---|---|---|---|
| 0 | **Prompting / ICL** | nothing (frozen) | first attempt; zero-shot voice clone lives here |
| 1 | **RAG** | nothing (frozen) | giving the model *facts/knowledge* |
| 2 | Soft prompts | tiny learned prefix | conceptual bridge to PEFT |
| 3 | **LoRA / PEFT** | small added adapter | *style/behavior* — **the destination for this era** |
| 4 | Full fine-tune | every weight | large behavioral shifts; run once for contrast |
| — | Pretraining | from scratch | **out of scope** — the horizon only |

**Heuristic ladder:** prompt it → if it lacks knowledge, RAG it → if it lacks *behavior*,
LoRA it → if LoRA can't reach, full fine-tune it. Stop at the first rung that works.

## Repo layout

```
.
├── README.md            # you are here
├── docs/                # the two guidance documents (the heart of the project)
├── scripts/             # data-prep / training helper scripts as the project grows
├── experiments/         # notes + configs from actual runs (NOT data, NOT checkpoints)
├── .gitignore
└── LICENSE              # MIT
```

## How to use this repo

1. Read [`docs/01_model-adaptation-roadmap.md`](docs/01_model-adaptation-roadmap.md) to build
   the mental model and hit milestones M0–M2 (articulate the axis, the RAG reflex, LoRA mechanics).
2. Execute [`docs/02_voice-finetuning-playbook.md`](docs/02_voice-finetuning-playbook.md)
   stage by stage (S0→S5), checking off the progress lists as you go.
3. Keep run notes and configs in [`experiments/`](experiments/); put reusable helpers in
   [`scripts/`](scripts/).

## ⚠️ Privacy

This repo is **public**, but my voice data and any trained voice model are **personal and
never committed** — a trained model is effectively a clone of my voice. Raw audio/video,
derived transcripts, and all model artifacts (checkpoints, LoRA adapters, `*.safetensors`,
etc.) are excluded by [`.gitignore`](.gitignore) and must never be staged or pushed.

**Voice data lives in `/home/dove/voice-data` and models in `/home/dove/models`** — both
intentionally **outside this repo and untracked**. Scripts reach them via
[`scripts/config.sh`](scripts/config.sh); no data or model paths are ever committed as files.

## Tooling philosophy

System-wide dependencies (ffmpeg, CUDA, drivers, Docker, broadly-used Python libs) belong to
the **local AI node / system stack**, not this repo — documented in a setup note, never
committed as binaries. Only tooling specific to *this* learning project lives here (e.g. a
project-scoped Python venv + `requirements.txt`). The venv stays gitignored; the
requirements file is committed.

See **[`SETUP.md`](SETUP.md)** to recreate the environment.
