# Voice Fine-Tuning Playbook — Walking the Ladder for Real

> The hands-on companion to `01_model-adaptation-roadmap.md`. This takes the abstract
> progression (prompting → LoRA → fine-tune) and executes it concretely using **your own
> voice** as the target. Each stage maps to a rung on the roadmap, so you build intuition
> *and* a usable voice model at the same time.
>
> **Hardware assumption:** local node with an NVIDIA GPU (3060 12GB now → 3090 24GB target).
> The 3090's 24GB comfortably handles LoRA on the Qwen3-TTS 1.7B base; QLoRA opens headroom.

---

## Why voice is the right first vehicle

- The feedback loop is **perceptual** — you can *hear* underfitting (doesn't sound like you),
  overfitting (it parrots your training clips' cadence / produces artifacts), and good
  convergence. Far tighter than squinting at a text loss curve.
- It forces you through the **entire real pipeline**: data collection → cleaning →
  transcription/alignment → train/val split → training loop → checkpointing → eval → serving.
  That pipeline *is* the transferable skill.
- It's pure **behavior/style** adaptation — fine-tuning's home turf — so you see the technique
  at its strongest.

**One caveat to keep in mind:** the *mechanics* you learn here (LoRA, the training loop,
hyperparameters, the HF/peft tooling) transfer directly to text LLMs. The *data engineering*
(tokenized audio, text↔audio alignment) is audio-specific and won't look like LLM data prep.
Learn the machinery here; don't over-generalize the data side.

---

## The asset you already have

Hours of MP4 of yourself talking. Important reframing:

- **Zero-shot cloning won't ingest the hours** — it takes a short reference clip (~10–30s)
  and conditions on it. The hours are still valuable two ways:
  1. **Curation** — cherry-pick the cleanest, most representative clips.
  2. **Fine-tuning data** — *this* is where hours become training material.

---

## Stage 0 — Zero-shot clone (validate before you invest)

**Roadmap rung:** Prompting / in-context learning.
**Goal:** Confirm the concept works and your reference audio actually sounds like you —
*before* spending hours on a fine-tune.

1. Extract a clean ~20s clip from one MP4 (commands in Stage 1).
2. Load it into Voicebox as a voice profile (Qwen3-TTS engine).
3. Generate a few test sentences. Listen critically.

**Exit criteria:** It's recognizably you on a good clip, but you notice the **drift** —
re-generate the same sentence and the timbre shifts slightly. That instability is your
motivation for fine-tuning, felt firsthand. Now you've earned the next stage.

---

## Stage 1 — Build the dataset (the real work is here)

**Roadmap rung:** data engineering for any fine-tune.
**Goal:** Turn raw MP4s into a clean, transcribed, segmented, split audio dataset.

> 80% of fine-tuning outcome quality is decided in this stage. Treat it as the main event.

### 1a. Extract audio from MP4 → mono 16-bit WAV at a model-appropriate rate

```bash
# Single file: stereo MP4 → mono, 24kHz, 16-bit PCM WAV
# (check the engine's expected sample rate — 22.05k/24k are common for TTS; resample to match)
ffmpeg -i input.mp4 -vn -ac 1 -ar 24000 -sample_fmt s16 output.wav

# Batch the whole folder
mkdir -p wav_raw
for f in *.mp4; do
  ffmpeg -i "$f" -vn -ac 1 -ar 24000 -sample_fmt s16 "wav_raw/${f%.mp4}.wav"
done
```

### 1b. Clean

- Keep **solo speech only** — no background music, no overlapping speakers, no long silences.
- Consistent mic distance / room is better than variety here (you want timbre, not noise).
- Optional: light denoise / loudness-normalize, but don't over-process — artifacts train in.

```bash
# Loudness normalize to a consistent target (EBU R128)
ffmpeg -i output.wav -af loudnorm=I=-23:LRA=7:TP=-2 -ar 24000 -ac 1 normalized.wav
```

### 1c. Segment into short utterances

TTS training wants many **short, clean clips** (think a few seconds to ~15s each), not one
long file. Split on silence:

```bash
# Split on silence into per-utterance chunks
ffmpeg -i normalized.wav -af silenceremove=stop_periods=-1:stop_duration=0.6:stop_threshold=-35dB \
  -f segment -segment_time 12 segments/clip_%04d.wav
```

(There are smarter VAD-based splitters — e.g. `silero-vad` — worth using once the naive split
proves too blunt.)

### 1d. Transcribe each clip (text↔audio pairing)

You already have Whisper via the local stack. Each clip needs an accurate transcript — this
is the supervision signal.

```bash
# Example with whisper.cpp or the openai-whisper CLI; produce one .txt per clip
whisper segments/clip_0001.wav --model medium --language en --output_format txt
```

Then assemble a manifest the training script can read (format depends on the trainer — a
common shape):

```jsonl
{"audio": "segments/clip_0001.wav", "text": "the exact words spoken in the clip"}
{"audio": "segments/clip_0002.wav", "text": "..."}
```

### 1e. Split train / validation

Hold out ~5–10% for validation. **Split by source recording, not random clips** — otherwise
near-duplicate adjacent clips leak across the split and your eval lies to you.

**Exit criteria:** a directory of clean, normalized, single-speaker WAV clips, each paired
with an accurate transcript, split into train/val with no leakage.

---

## Stage 2 — LoRA fine-tune the Qwen3-TTS base

**Roadmap rung:** LoRA / PEFT — the center of this learning era.
**Goal:** Train a LoRA adapter on the Qwen3-TTS **base** model (the cloning-capable one,
e.g. the 1.7B-Base; the CustomVoice variant is preset-only and does *not* clone).

> **Get the training entry point from the source of truth.** Pull the current official
> Qwen3-TTS repo / model card and use *its* fine-tuning script and data format — TTS training
> code moves fast, and you want the maintained path, not a hand-rolled loop. The scaffold
> below is for *understanding the shape* of what that script does, not a drop-in replacement.

### The conceptual scaffold (peft over a HF base)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model
import bitsandbytes as bnb  # for the QLoRA path

# 1) Load the base (use the official model id for the cloning base model)
base = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    load_in_4bit=True,         # QLoRA: quantize the frozen base to fit more headroom
    device_map="auto",
)

# 2) Define the LoRA adapter (the trainable part)
lora_cfg = LoraConfig(
    r=16,                       # rank — start 8-16
    lora_alpha=32,              # scaling
    target_modules=["q_proj", "v_proj"],  # extend to k/o + MLP for more capacity
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(base, lora_cfg)
model.print_trainable_parameters()   # sanity check: should be a tiny % of total

# 3) Train on your (audio-token, text) dataset using the official collator/loss.
#    The audio-specific tokenization + loss come from the Qwen3-TTS training code —
#    this is the part you take from the maintained repo rather than invent.
args = TrainingArguments(
    output_dir="out/voice-lora",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=1e-4,         # LoRA tolerates a higher LR than full FT
    num_train_epochs=3,         # watch val loss; stop when it stops improving
    fp16=True,                  # or bf16 on Ampere (the 3090 supports it)
    eval_strategy="steps",
    eval_steps=100,
    save_steps=100,
    logging_steps=10,
)
# trainer = Trainer(model=model, args=args, train_dataset=..., eval_dataset=...,
#                   data_collator=...)  # collator from the official TTS pipeline
# trainer.train()
# model.save_pretrained("out/voice-lora")   # the adapter — only megabytes
```

### Hyperparameters to actually start with

| Knob | Start | Then adjust by... |
|---|---|---|
| rank `r` | 8–16 | bump up if it underfits (doesn't capture you); down if it overfits |
| alpha | 16–32 | usually ~2× rank as a baseline |
| target_modules | q_proj, v_proj | add k/o_proj + MLP for more expressive capacity |
| learning_rate | 1e-4 | lower if loss is unstable |
| epochs | 3 | early-stop on validation; small datasets overfit fast |
| precision | bf16 | the 3090 (Ampere) supports bf16 cleanly |

### VRAM notes for your box

- **3060 (12GB):** likely QLoRA + small batch + gradient accumulation, or train the 0.6B base.
- **3090 (24GB):** comfortable LoRA on the 1.7B base; QLoRA gives extra headroom for bigger
  batches / longer context.
- If you hit OOM: lower batch size, raise `gradient_accumulation_steps`, enable gradient
  checkpointing, or drop to the 4-bit (QLoRA) path.

**Exit criteria:** a saved LoRA adapter (megabytes), and a validation loss curve that
improved and then plateaued (not still dropping → undertrained; diverging from train loss →
overfitting).

---

## Stage 3 — Evaluate against the baseline (don't skip this)

**Roadmap rung:** evaluation literacy.
**Goal:** Prove the fine-tune actually *beat* the Stage 0 zero-shot clone. A fine-tune you
can't measure is a fine-tune you can't trust.

**Define the baseline first:** the Stage 0 zero-shot clone on the same sentences.

**Subjective (the honest test for voice):**
- Generate the *same* held-out sentences from both baseline and fine-tune.
- Blind A/B yourself (and a friend): which is more *you*? More consistent across re-rolls?
- Specifically check the thing fine-tuning is *supposed* to fix: **drift** — generate each
  sentence 3× and compare timbre stability.

**Objective (at least one number):**
- **Speaker similarity** — cosine similarity of speaker embeddings (e.g. from a speaker-
  verification model) between generated audio and real held-out clips of you. Higher = closer.
- **Intelligibility / WER** — run the generated audio back through Whisper; compare the
  transcript to the intended text. Rising WER = the model is degrading words for timbre.

**Exit criteria:** a short written verdict — did fine-tuning improve similarity and/or
stability over zero-shot, by how much, and at what cost (your time + train compute)? That
write-up *is* milestone M4 from the roadmap.

---

## Stage 4 — Serve it and wire it into your stack

**Goal:** Use the model, and close the voice I/O loop in your local pipeline.

- **Inference:** load the base + your LoRA adapter (or merge the adapter into the weights for
  zero-latency serving). Expose a small generation endpoint.
- **Integration:** route it into the local stack — `/transcribe` (Whisper) for voice *in*,
  your fine-tuned model for voice *out*, orchestrated by n8n; agents can call it over MCP/REST.
- **Voicebox's role now:** stays useful as the quick-gen / dictation front-end and for fast
  zero-shot experiments, even though the fine-tuned checkpoint runs in your own serving path
  (Voicebox doesn't load custom fine-tuned checkpoints in its normal flow).

---

## Optional Stage 5 — One full fine-tune, for contrast

**Roadmap rung:** Stage 4 (full fine-tuning).
Once the LoRA path is solid, run a **full** fine-tune of the 0.6B base on the same data —
purely to *feel* the difference: VRAM pressure, checkpoint size (gigabytes vs. the LoRA's
megabytes), training time, and whether quality actually moved enough to justify the cost.
Most likely takeaway: LoRA got you ~there for a fraction of the cost. That lived comparison
is worth more than any blog post claiming the same.

---

## Progress checklist

- [ ] **S0** Zero-shot clone in Voicebox; felt the drift firsthand.
- [ ] **S1** Built a clean, transcribed, leak-free train/val dataset from the MP4s.
- [ ] **S2** Ran a LoRA fine-tune end-to-end; produced an adapter; read the loss curve.
- [ ] **S3** Evaluated vs. the zero-shot baseline (subjective A/B + one objective metric);
      wrote the verdict.
- [ ] **S4** Served the model and wired voice in/out into the local stack.
- [ ] **S5 (optional)** Ran one full fine-tune for the cost/quality contrast.

---

## Tooling recap (same stack as the roadmap)

`ffmpeg` (audio extraction/prep) · Whisper (transcription) · HuggingFace `transformers` ·
`peft` (LoRA) · `bitsandbytes` (QLoRA) · `accelerate` (orchestration) · `datasets`.
Plus the **official Qwen3-TTS repo/model card** for the maintained training script, data
format, and the correct base-model id — always prefer that over hand-rolled training code.
