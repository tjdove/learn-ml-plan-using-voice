"""Load scripts/config.sh into the environment so the Python scripts share the same
single source of truth as the shell scripts (no path strings duplicated in Python).

Each Python script calls `cfg = load_config()` and reads values from the returned dict
(or os.environ). Running `python scripts/03_transcribe.py` therefore sources config.sh
exactly like the shell scripts do.
"""
from __future__ import annotations

import os
import pathlib
import subprocess


def load_config() -> dict[str, str]:
    config_sh = pathlib.Path(__file__).resolve().parent / "config.sh"
    if not config_sh.exists():
        raise FileNotFoundError(f"config.sh not found at {config_sh}")
    # Source config.sh in bash and dump the resulting environment.
    out = subprocess.run(
        ["bash", "-c", f"set -a; source {config_sh!s}; env -0"],
        capture_output=True, text=True, check=True,
    ).stdout
    cfg: dict[str, str] = {}
    for pair in out.split("\0"):
        if "=" in pair:
            k, v = pair.split("=", 1)
            cfg[k] = v
            os.environ[k] = v  # propagate (e.g. CUDA_VISIBLE_DEVICES) to this process
    return cfg
