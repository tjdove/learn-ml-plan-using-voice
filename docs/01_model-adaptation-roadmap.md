# The Model Adaptation Spectrum — A Learning Roadmap

> A personal learning plan for understanding how to adapt and customize ML models,
> organized as a progression. Scope for this era: **prompting → RAG → LoRA → fine-tuning.**
> Pretraining from scratch is noted only as the horizon, intentionally out of scope for now.

---

## The one idea that organizes everything

Put every technique on a single axis: **how much of the model you actually change.**

```
              steer the INPUT                          change the WEIGHTS
   <---------------------------------------------------------------------------->
   Prompting   RAG   Soft-prompt   |   LoRA / PEFT   Full fine-tune  |  (Pretrain)
   (frozen)  (frozen)  (tiny add)  |  (small add)     (everything)   |  out of scope
```

On the **left**, the model's weights never change — you get behavior by controlling what
goes *into* it. On the **right**, you're modifying the model's actual parameters. Almost
every "how do I customize an LLM?" question is really a question of *how far right on this
axis do I need to go*, and the honest answer is usually "less far than you think."

## The single most useful insight for a developer

**Fine-tuning teaches behavior, style, and form — not facts.**

- Want the model to *know new information*? That's a **RAG / prompting** problem. Trying to
  fine-tune facts in is the classic beginner mistake: expensive, leaky, and it degrades the
  model's general ability.
- Want the model to *behave a certain way* — adopt a format, a tone, a voice, a task
  structure, a domain's style? That's a **fine-tuning** problem, and it's where fine-tuning
  quietly outperforms expectations.

This is exactly why **voice** is such a clean first fine-tuning project: "how I sound" is
pure behavior/style. There are no facts to leak. The thing you're adapting is precisely the
thing fine-tuning is good at.

---

## Stage 0 — Prompting / In-context learning (ICL)

**What changes:** Nothing. Weights frozen. You shape behavior with the input only.

**Variants:** zero-shot (just ask), few-shot (show examples in the prompt), structured
prompting (roles, delimiters, output schemas).

**Good for:** Almost everything as a *first* attempt. Fast, free, no infrastructure.

**Can't do:** Permanently change behavior, scale beyond the context window, or guarantee
consistency run-to-run.

**Key insight / connection:** Zero-shot voice cloning *is* in-context learning. The
reference audio is tokenized and prepended to the generation context as few-shot examples
the model matches against — no training happens. That's why it's instant, and also why it
"drifts" between generations: nothing was learned, you're just conditioning each run. Hold
onto this — it makes the jump to LoRA much more intuitive.

**Worked example — what ICL captures vs. what it invents (timbre vs. prosody):**
The first zero-shot clone of my own voice made this distinction tangible, and it generalizes
to *every* ICL task, not just voice. There are two separable things in "sounds like me":

- **Timbre** — the acoustic color of the voice, the thing that makes it identifiably *mine*.
  This came through immediately at zero-shot. It's the property most directly present in the
  reference sample, so conditioning on the sample reproduces it well.
- **Prosody / cadence** — rhythm, pacing, stress, the melodic contour of how I actually move
  through a sentence. This was noticeably *off* — recognizably me, but with a different
  cadence.

Why the split? ICL conditions on a short reference; it doesn't *learn* a model of the
speaker. Timbre is a relatively static property the model can lift from the sample. Cadence
is a *generative pattern* that has to be produced fresh for every new sentence — and because
nothing was learned, the model fills that in from its own priors rather than from me. Same
root cause as the drift: re-generate a sentence and the cadence (and sometimes the timbre)
shifts, because each run re-improvises the parts the reference didn't pin down.

**The general principle:** in-context learning reliably transfers *static, present-in-the-
context properties* (a voice's color, a format you've shown, a tone you've exemplified) but
only *approximates the generative patterns* it has to produce anew each time (rhythm,
long-range consistency, style under novel inputs). It conditions; it does not internalize.
This is exactly the gap the right-hand side of the spectrum closes — **fine-tuning teaches
the generative pattern itself.** In voice terms: timbre you essentially get for free at
zero-shot, so the marginal value of a LoRA fine-tune (Stage 3) is teaching the model *your
prosody* — the cadence zero-shot can only guess at. Noticing this gap firsthand is the
clearest possible motivation for moving right on the axis.

**Rule of thumb:** Always exhaust prompting before moving right. Most problems die here.

---

## Stage 1 — RAG (Retrieval-Augmented Generation)

**What changes:** Still nothing in the weights. You retrieve relevant documents at query
time and inject them into the prompt.

**Pipeline:** chunk your data → embed chunks into vectors → store in a vector DB →
at query time, embed the question, retrieve nearest chunks, stuff them into the context →
generate.

**Good for:** Giving a model *knowledge* it didn't have — private docs, current facts,
large corpora. Updatable without retraining (change the data, not the model). Citable.

**Can't do:** Change *how* the model writes or behaves. Quality is bounded by retrieval
quality ("garbage retrieved → garbage answer").

**Key insight:** RAG and fine-tuning are **complements, not competitors.** Fine-tune for
*how* (style/format/behavior), RAG for *what* (facts/knowledge). Many production systems do
both: a fine-tuned model that answers in the right voice, grounded by RAG on current data.

**Tools:** an embedding model, a vector DB (Qdrant, pgvector, Chroma), an orchestration
layer.

---

## Stage 2 — Soft prompts / Prefix tuning (a short stop)

**What changes:** A small number of *continuous* vectors prepended to the input. The base
model stays frozen; you learn the "prompt" as trainable numbers instead of writing it as text.

**Why it's on the map:** It's the conceptual bridge between "steer the input" and "train
parameters." You're training — but only a tiny learned prefix, not the model.

**In practice:** Mostly superseded by LoRA for general adaptation, but worth understanding
because it makes the PEFT family click. Don't dwell here; know it exists and move on.

---

## Stage 3 — LoRA / PEFT (the center of gravity for this era)

**PEFT** = Parameter-Efficient Fine-Tuning, a family of methods that train a *small* number
of new parameters while freezing the base. **LoRA** (Low-Rank Adaptation) is the most
important member.

### The mechanism, concretely

A layer's weight is a matrix `W` of shape `d × k`. Full fine-tuning would learn a full-size
update `ΔW` of the *same* shape — millions of numbers per layer. LoRA's bet: **the update
you need for adaptation is low-rank** — it lives in a much smaller subspace. So instead of
learning `ΔW` directly, factor it:

```
ΔW = B · A      where  A is (r × k),  B is (d × r),  and r is small (8, 16, 32...)
```

Freeze `W`, train only `A` and `B`. Parameter count per layer drops from `d·k` to
`d·r + r·k` — often a **100–1000× reduction.**

At inference:

```
y = W·x + B·A·x = (W + B·A)·x
```

You can **merge** `B·A` back into `W` for zero added latency, or keep the adapter **separate**
and hot-swap different adapters on one frozen base.

### The knobs you'll actually tune

| Hyperparameter | What it controls | Starting point |
|---|---|---|
| **rank `r`** | Capacity of the update. Too low → underfit; too high → wasted params / overfit | 8–16 |
| **alpha** | Scaling on the update (often applied as `alpha/r`); acts like an LR on `B·A` | 16–32 |
| **target modules** | Which matrices get adapters (attention q/v classically; add k/o + MLP for more capacity) | q_proj, v_proj |
| **dropout** | Regularization on the adapter | 0.05–0.1 |
| LR / epochs / batch | Standard training knobs | small LR, few epochs |

### Why LoRA is the sweet spot

- **Tiny checkpoints** — megabytes, not gigabytes. Adapters are portable.
- **Fits consumer GPUs** — a 24GB card trains adapters on small/mid models comfortably.
- **Swappable** — many task adapters over one base model.
- **Less catastrophic forgetting** — you're not overwriting the base's general competence.

**QLoRA** extends this: quantize the frozen base to 4-bit, train the LoRA on top. This is how
people fine-tune *much larger* models on modest VRAM. It's the single biggest unlock for
hobbyist/individual fine-tuning.

**This is the destination for this learning era.** When you can confidently prep data, run a
LoRA fine-tune, and evaluate whether it beat the zero-shot baseline, you understand the
mechanics that transfer to nearly all model adaptation work.

---

## Stage 4 — Full fine-tuning

**What changes:** Every weight in the model updates.

**Reach for it when:** You have a lot of clean data, need a *large* behavioral shift, and
genuinely want to "own" the resulting weights as a standalone model.

**The honest costs:**
- High VRAM (full optimizer states for every parameter).
- Big checkpoints (full model size per save).
- More careful LR scheduling and more data to avoid degrading general performance.
- Higher **catastrophic forgetting** risk — it can get worse at things it used to do.

**The practical truth:** On most *adaptation* tasks, LoRA lands within a few percent of full
fine-tuning for a fraction of the cost. Do a full fine-tune at least once — to *feel* the
difference in cost, checkpoint size, and forgetting firsthand — but expect LoRA to be your
daily driver.

---

## The horizon (out of scope for now)

**Continued pretraining** (same objective, new domain corpus) and **pretraining from
scratch** sit past full fine-tuning. From-scratch at any serious scale is a different sport —
enormous data and compute. Flagged here for completeness only. The natural future on-ramp,
when/if you want it: full fine-tune a small model → continued pretraining → train a
*deliberately tiny* model from scratch as a pure learning exercise. Not this era.

---

## Decision framework: which do I reach for?

| If you need to... | Use | Why |
|---|---|---|
| Try the cheapest thing first | **Prompting** | Free, instant, often enough |
| Give the model *knowledge/facts* | **RAG** | Updatable, citable, no training |
| Permanently change *style/format/behavior* | **LoRA fine-tune** | Cheap, swappable, low forgetting |
| Adapt a specific *voice/persona/task form* | **LoRA fine-tune** | Pure behavior — fine-tuning's strength |
| Make a large behavioral shift + own the weights | **Full fine-tune** | When LoRA's capacity isn't enough |
| Learn deeply how a model is built | (Tiny from-scratch) | Horizon, not now |

**Heuristic ladder:** Prompt it → if it lacks knowledge, RAG it → if it lacks *behavior*,
LoRA it → if LoRA can't reach, full fine-tune it. Stop at the first rung that works.

---

## Learning milestones for this era

- [ ] **M0 — Articulate the axis.** Explain, from memory, what's frozen vs. trained at each
      stage, and why zero-shot cloning is really in-context learning.
- [ ] **M1 — RAG reflex.** Be able to say instantly whether a given problem is a facts
      problem (RAG) or a behavior problem (fine-tune).
- [ ] **M2 — LoRA mechanics.** Explain the `ΔW = B·A` factorization and what rank/alpha/
      target-modules each do, without notes.
- [ ] **M3 — First LoRA run.** Prep a dataset, run a LoRA fine-tune end-to-end, produce a
      working adapter.
- [ ] **M4 — Evaluation literacy.** Define a baseline and measure whether the fine-tune
      actually beat it (subjective + at least one objective metric).
- [ ] **M5 — QLoRA.** Run a LoRA on a quantized base; understand the VRAM tradeoff.
- [ ] **M6 — Full fine-tune once.** Feel the cost/forgetting difference firsthand.

---

## The transferable toolkit

Learn this stack once and it carries across nearly all adaptation work (text *and* the voice
project in the companion doc):

- **HuggingFace `transformers`** — models, tokenizers, the `Trainer` loop.
- **`peft`** — LoRA and the rest of the PEFT family.
- **`bitsandbytes`** — quantization, the engine behind QLoRA.
- **`accelerate`** — device/precision/distributed orchestration.
- **`trl`** — higher-level training (SFT and preference-tuning loops).
- **`datasets`** — data loading and train/val handling.

The companion document, `02_voice-finetuning-playbook.md`, walks the first real pass through
this ladder using voice as the concrete vehicle.
