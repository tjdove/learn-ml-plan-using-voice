# Setup

How to recreate the project-scoped Python environment for the voice fine-tuning experiments.

Per this project's tooling philosophy, **system-wide tools live in the local AI node / system
stack** (not committed here); only the **project-scoped venv** (`.venv/`, gitignored) and
[`requirements.txt`](requirements.txt) belong to this repo.

## System-stack prerequisites (install once, system-wide)

These are **not** project deps — they belong to the local AI node:

- **NVIDIA driver** — current box: driver `610.x`, RTX 3090 (24GB) + RTX 3060 (12GB).
- **ffmpeg** — audio extraction / normalization / segmentation (doc 02, Stage 1).
- **Whisper** — transcription (doc 02, Stage 1d), via the local stack.
- **uv** — Python/venv manager (Astral). Install: `curl -LsSf https://astral.sh/uv/install.sh | sh`

> System Python is 3.14, which the ML stack has no wheels for yet. We use a uv-managed
> **Python 3.12** for the venv instead.

## Create the venv

```bash
# 1. uv-managed Python 3.12 + venv (system Python 3.14 is too new for the ML stack)
uv python install 3.12
uv venv --python 3.12 .venv

# 2. PyTorch — installed separately, matched to the CUDA build (NOT in requirements.txt)
uv pip install --python .venv torch --index-url https://download.pytorch.org/whl/cu124

# 3. The rest of the stack
uv pip install --python .venv -r requirements.txt
```

Activate with `source .venv/bin/activate` (or prefix commands with `.venv/bin/`).

## Verify

```bash
.venv/bin/python - <<'PY'
import torch
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  GPU {i}: {p.name} {p.total_memory//1024**2} MiB")
PY
```

Expected: `CUDA: True` and both GPUs listed.

## Notes

- The **official Qwen3-TTS** training script, data collator, and correct base-model id come
  from the upstream repo/model card — add its TTS-specific deps per its instructions (doc 02,
  Stage 2), rather than guessing them in `requirements.txt`.
- Pinned versions of the installed environment can be captured anytime with
  `uv pip freeze --python .venv > requirements.lock` if you want a reproducible lockfile.
