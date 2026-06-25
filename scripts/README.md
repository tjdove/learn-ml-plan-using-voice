# scripts/

Reusable data-prep and training helper scripts as the project grows — e.g. audio
extraction/normalization, segmentation, transcription-to-manifest assembly, train/val
splitting, and training/eval launchers.

**Commit:** the scripts themselves (code, configs).
**Never commit:** their outputs — audio, transcripts, manifests, checkpoints, adapters.
Those are excluded by the repo `.gitignore`.
